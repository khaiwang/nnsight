"""One worker per step for an edit installed with ``batched=True``.

An ordinary registered edit gets a worker per request, and each one narrows
its own span and runs its own operations, so a step of ``B`` requests runs the
block ``B`` times. A batched edit runs once per step for every request that
runs it alone: one `GroupMediator` over the requests' token spans, built fresh
for the step by ``Requests.scope`` and closed when the step is over. The block
sees the group's tokens as one tensor and reaches the per-request layout
through ``tracer.batch`` (a `BatchContext`), which is also how its values go
home: ``batch.save``/``append`` split a tensor into one value per request.

The group's tokens are one range of the step's slab when its requests sit next
to each other, which is served as a view like any request's span. Otherwise
the group's span is `Gathered`: its rows are copied out with ``index_select``
and anything the block writes into them in place is copied back with
``index_copy_`` once the block parks again (see `GroupMediator.switch`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch

from ...intervention.interleaver import Event, Mediator, Pending


class Gathered(tuple):
    """A group span that is not one range of the slab: ``(start, size)`` plus the token index.

    ``(start, size)`` is the first token and how many there are, which keys
    the group's replacement at a visit (`Batcher.gather_swap`) and orders it.
    ``index`` is every token's position in the slab. ``pending`` is what the
    last narrow copied out, ``(source, copy)``, to be written back.
    """

    def __new__(cls, start: int, size: int, index: torch.Tensor) -> "Gathered":
        group = super().__new__(cls, (start, size))
        group.index = index
        group.pending = None
        return group


def span_of(ranges: list[tuple[int, int]], device: Any) -> Any:
    """The batch group covering these ``(start, length)`` ranges of the slab, in order:
    one range when each starts where the last ended, else `Gathered`."""
    size = sum(length for _, length in ranges)
    if all(start + length == following for (start, length), (following, _) in zip(ranges, ranges[1:])):
        return [ranges[0][0], size]
    index = torch.cat([torch.arange(start, start + length) for start, length in ranges])
    return Gathered(ranges[0][0], size, index.to(device))


def scatter(source: Any, served: Any, group: Gathered, token_dim: Callable) -> None:
    """Write ``served`` (the gathered copy, maybe edited in place) back into ``source``'s rows."""
    if isinstance(source, torch.Tensor):
        dim = token_dim(source)
        if dim is not None and isinstance(served, torch.Tensor) and served is not source:
            source.index_copy_(dim, group.index, served)
    elif isinstance(source, (list, tuple)):
        for item, copied in zip(source, served):
            scatter(item, copied, group, token_dim)
    elif isinstance(source, dict):
        for key, item in source.items():
            scatter(item, served[key], group, token_dim)


class BatchContext:
    """``tracer.batch``: the requests a batched edit runs over this step, and where their values go.

    Attributes:
        size: How many requests, ``B_g``.
        req_ids: Their ids, in the order of the group's tokens.
        spans: ``(start, length)`` of each request's tokens within the group's ``T_g``.
        ends: ``[B_g]`` int64, each request's last token within the group, on the model's device.
        token_to_req: ``[T_g]`` int64, which request each token belongs to, on the model's device.
        state: Request id -> whatever the block keeps for it across steps;
            an entry goes when its request finishes.
    """

    def __init__(self, members: list, spans: list[tuple[int, int]], state: dict, device: Any) -> None:
        self._members = members
        self.size = len(members)
        self.req_ids = [request.id for request in members]
        self.spans = spans
        lengths = torch.tensor([length for _, length in spans], dtype=torch.int64)
        self.ends = (torch.tensor([start for start, _ in spans], dtype=torch.int64) + lengths - 1).to(device)
        self.token_to_req = torch.repeat_interleave(torch.arange(self.size), lengths).to(device)
        self.state = state
        # For a vectorized edit (see ``vectorized``): whether the engine may
        # run a prompt in pieces, and which requests' tokens this step reach
        # the end of their prompt (all of them, unless the runner says otherwise).
        self.pieces = False
        self.final = [True] * self.size
        # Each request's prompt tokens computed before this step and after it,
        # or None for a request past its prompt (the runner's `note_pieces`).
        self.progress: list = [None] * self.size

    def _rows(self, tensor: torch.Tensor, dim: int) -> tuple:
        if tensor.shape[dim] != self.size:
            raise ValueError(f"batch.save/append take one row per request along dim {dim} ({self.size}), got {tuple(tensor.shape)}")
        return tensor.unbind(dim)

    def _shelf(self, request: Any) -> dict:
        return request.shelf[self.registration]["saves"]

    def save(self, name: str, tensor: Any, dim: int = 0) -> None:
        """Send request ``i`` row ``i`` of ``tensor`` along ``dim`` as ``output.saves[name]``.

        ``tensor`` may instead be a dict of request id -> value (what `export` returns).
        """
        rows = [tensor[rid] for rid in self.req_ids] if isinstance(tensor, dict) else self._rows(tensor, dim)
        for request, row in zip(self._members, rows):
            self._shelf(request)[name] = row

    def append(self, name: str, tensor: torch.Tensor, dim: int = 0) -> None:
        """Append request ``i``'s row of ``tensor`` to its ``output.saves[name]`` list, once per step."""
        for request, row in zip(self._members, self._rows(tensor, dim)):
            self._shelf(request).setdefault(name, []).append(row)

    def save_spans(self, name: str, tensor: torch.Tensor, dim: int = 0) -> None:
        """Send each request its own tokens of ``tensor`` (``T_g`` along ``dim``) as ``output.saves[name]``."""
        lengths = [length for _, length in self.spans]
        if tensor.shape[dim] != sum(lengths):
            raise ValueError(f"batch.save_spans takes the group's {sum(lengths)} tokens along dim {dim}, got {tuple(tensor.shape)}")
        for request, piece in zip(self._members, tensor.split(lengths, dim)):
            self._shelf(request)[name] = piece

    def export(self, envoy: Any, select: Optional[Callable[[Any], Any]] = None, rows: str = "tokens") -> dict:
        """Write the module's output for the whole group at once; return request id -> its handle.

        The value (after ``select``) is one tensor whose dim 0 is the group's
        tokens (``rows="tokens"``) or one row per request (``rows="requests"``).
        A handle is a record of the request's own rows of that one write, read
        like any other (``store.read``).
        """
        if rows == "tokens":
            starts, lengths = [start for start, _ in self.spans], [length for _, length in self.spans]
        elif rows == "requests":
            starts, lengths = list(range(self.size)), [1] * self.size
        else:
            raise ValueError(f"rows= is 'tokens' or 'requests', got {rows!r}")
        def one_tensor(value: Any) -> torch.Tensor:
            # Checked where the value is: under pipeline parallelism only the
            # owning stage has it, and the handle is a key on every stage.
            value = value if select is None else select(value)
            if not isinstance(value, torch.Tensor):
                raise TypeError("batch.export takes one tensor; pass select= to pick it out of the module's output")
            return value

        handle = Mediator.current("batch.export").interleaver.export(envoy, one_tensor)
        if handle is None:  # a tensor-parallel rank that does not write
            return dict.fromkeys(self.req_ids)
        if "file" not in handle:  # a pipeline stage's handle names the write by key
            return {request_id: {**handle, "rows": [start, length]} for request_id, start, length in zip(self.req_ids, starts, lengths)}
        shape = handle["shape"]
        if shape[0] != starts[-1] + lengths[-1]:
            raise ValueError(f"batch.export(rows={rows!r}) wrote shape {shape}, for {self.size} requests of {sum(lengths)} tokens")
        row = math.prod(shape[1:]) * torch.empty(0, dtype=getattr(torch, handle["dtype"].removeprefix("torch."))).element_size()
        return {
            request_id: {**handle, "offset": handle["offset"] + start * row, "shape": [length, *shape[1:]]}
            for request_id, start, length in zip(self.req_ids, starts, lengths)
        }


class GroupMediator(Mediator):
    """The one worker of a batched edit for one step (see the module docstring).

    Attributes:
        batch: The `BatchContext` the block reaches as ``tracer.batch``.
        registration: The edit's registration id.
        members: The `Request`\\ s it runs for, in token order.
        rows: Its batch group over the step's sampled rows (``VLLM.logits``/``samples``).
        name: What a pipeline stage names it by; the same on every stage.
    """

    def __init__(self, template: Any, registration: str, members: list, batch: BatchContext, rows: Any, name: str) -> None:
        scope = {
            key: value.copy() if isinstance(value, (list, dict, set)) else value
            for key, value in template.lcls.items()
        }
        super().__init__(template.code, template.glbls, scope)
        self.presaved = set(template.presaved)
        self.registration = registration
        self.members = members
        self.batch = batch
        batch.registration = registration
        self.rows = rows
        self.name = name

    def handle(self, provider: str, value: Any) -> Any:
        if isinstance(self.batch_group, Gathered):
            self.batch_group.pending = None
        return super().handle(provider, value)

    def _resume(self, enter: Callable, *args: Any) -> Any:
        result = None
        try:
            result = super()._resume(enter, *args)
            return result
        finally:
            group = self.batch_group
            if isinstance(group, Gathered) and group.pending is not None:
                source, served = group.pending
                # Parked on a module call, the block is still inside the same
                # visit and may write the copy again once the call returns, so
                # the copy stays pending and is written back again then.
                if not (isinstance(result, Pending) and result.event is Event.CALL):
                    group.pending = None
                scatter(source, served, group, self.interleaver.batcher._token_dim)
