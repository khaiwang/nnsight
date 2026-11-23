"""Run one block for many requests at once: a *cohort*.

Requests that arrive in the same step carrying byte-identical blocks do the same
work on disjoint rows of the step's slab. Left alone, each gets a worker of its
own and the interleaver serves them one after another at every location: B
executions of the block's Python and B small kernel launches where one launch
over B rows would do.

A cohort runs the block **once**, in one worker, under a ``torch.vmap`` level
whose batch dimension is the cohort's members. The block is the one the user
wrote for a single request: a served value is a batched tensor whose logical
shape is one member's ``[tokens, hidden]`` and whose physical shape is
``[members, tokens, hidden]``. When the members' spans are adjacent in the slab
that physical tensor is a view of it, so an in-place edit lands where the model
reads; otherwise it is gathered and scattered back when the worker moves on.

The vmap level belongs to the worker, not to the thread. It is pushed onto
functorch's interpreter stack when the worker is switched into and popped when
it parks (`FusedMediator.switch`), so the model's own forward never runs under
it and a tensor the block holds from one location to the next stays valid.

What a cohort cannot run is a block whose Python depends on tensor *data*
(``if x.sum() > 0``, ``.item()``): vmap raises on it. The block's requests get
that error, and the block is remembered as unfusable so later requests carrying
it run as ordinary workers.

Enabled by ``NNSIGHT_VLLM_FUSE=1`` in the engine's environment.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch._C import _functorch as functorch

from ...intervention.interleaver import Event, Mediator
from ...intervention.serialization import loads

#: Env var: fuse same-step requests that carry identical blocks.
FUSE = "NNSIGHT_VLLM_FUSE"

#: Env var, for measurement: always serve a cohort a gathered copy and scatter it
#: back, never a view, which is the data path of an explicit group of prompts.
GATHER = "NNSIGHT_VLLM_FUSE_GATHER"

_FALSY = {"", "0", "false", "no", "off"}


def _always_gather() -> bool:
    value = os.environ.get(GATHER)
    return value is not None and value.strip().lower() not in _FALSY


def fuse_enabled() -> bool:
    """Read from the environment because the runner lives in the engine's worker process."""
    value = os.environ.get(FUSE)
    return value is not None and value.strip().lower() not in _FALSY


class Rows:
    """A cohort's ``batch_group``: where each member's rows sit in this step's value.

    Attributes:
        starts: Member index -> its first row, or ``None`` if the member is not
            in this step (finished, or preempted).
        size: Rows per member — a prompt's tokens on prefill, one on a decode
            step, one for logits and samples. The same for every member present.
        contiguous: Whether every member is present and their spans are adjacent
            and in member order, so the cohort's rows are one view of the value.
    """

    def __init__(self, starts: list, size: int) -> None:
        self.starts = starts
        self.size = size
        self.present = [index for index, start in enumerate(starts) if start is not None]
        self.contiguous = (
            not _always_gather()
            and len(self.present) == len(starts)
            and all(starts[index + 1] == starts[index] + size for index in range(len(starts) - 1))
        )
        self._indexes: dict = {}

    def index(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Row indices on ``device``: every member's (absent ones borrow a present
        member's rows, so the gathered value keeps one row block per member), then
        the present members and their rows for the write back."""
        cached = self._indexes.get(device)
        if cached is None:
            fill = self.starts[self.present[0]]
            span = torch.arange(self.size, device=device)
            starts = torch.tensor(
                [fill if start is None else start for start in self.starts], device=device
            )
            every = (starts[:, None] + span[None, :]).reshape(-1)
            members = torch.tensor(self.present, device=device)
            rows = (starts[members][:, None] + span[None, :]).reshape(-1)
            cached = self._indexes[device] = (every, members, rows)
        return cached


class FusedMediator(Mediator):
    """A worker that runs its block once for every member of a cohort, under vmap."""

    cohort: "Cohort"

    def switch(self, *args: Any) -> Any:
        # The level is the worker's: on the interpreter stack only while it runs.
        cohort = self.cohort
        functorch.push_dynamic_layer_stack(cohort.layer)
        try:
            return super().switch(*args)
        finally:
            cohort.layer = functorch.pop_dynamic_layer_stack()

    def handle(self, provider: str, value: Any) -> Any:
        """`Mediator.handle`, with a cohort's rows served batched and written back unbatched."""
        pending = self.pending
        if pending is None or pending.provider != provider:
            return value

        iteration = self.occurrence(provider)
        cohort, rows, total = self.cohort, self.batch_group, self.interleaver.batcher.total
        while (
            pending is not None
            and pending.provider == provider
            and pending.iteration == iteration
        ):
            if self.iteration:
                self.iteration = None
            if pending.event is Event.VALUE:
                physical = _gather(value, rows, total)
                self.pending = self.switch(cohort.wrap(value, physical, total))
                if not rows.contiguous:
                    # A gathered copy aliases nothing; put back what the block left in it.
                    value = _scatter(value, rows, total, physical)
            elif pending.event is Event.SWAP:
                value = _scatter(value, rows, total, cohort.unwrap(pending.value), replace=True)
                self.pending = self.switch()
            else:
                raise NotImplementedError("`.skip()` is not supported in a fused block")
            pending = self.pending
        return value

    def adhoc(self, module: Any, args: tuple, kwargs: dict) -> Any:
        """Run an ad-hoc module call on every member's rows in one call.

        The engine's modules take flat ``[rows, hidden]`` values and treat rows
        independently, so the members' rows are stacked along dim 0, the module
        runs once with the level popped (its kernels need no batching rules), and
        the result is re-batched.
        """
        cohort = self.cohort
        members = cohort.size
        found = []

        def flatten(value: Any) -> Any:
            if isinstance(value, torch.Tensor) and functorch.is_batchedtensor(value):
                physical = _physical(value)
                found.append(physical.shape[1])
                return physical.flatten(0, 1)
            if isinstance(value, (list, tuple)):
                return type(value)(flatten(item) for item in value)
            if isinstance(value, dict):
                return {key: flatten(item) for key, item in value.items()}
            return value

        args, kwargs = flatten(args), flatten(kwargs)
        if not found:
            return module(*args, **kwargs)
        size = found[0]
        if any(other != size for other in found):
            raise ValueError("An ad-hoc module call in a fused block mixes values with different row counts")

        def rebatch(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                if value.dim() and value.shape[0] == members * size:
                    return functorch._add_batch_dim(value.unflatten(0, (members, size)), 0, cohort.level)
                return value
            if isinstance(value, (list, tuple)):
                return type(value)(rebatch(item) for item in value)
            return value

        layer = functorch.pop_dynamic_layer_stack()
        try:
            result = module(*args, **kwargs)
        finally:
            functorch.push_dynamic_layer_stack(layer)
        return rebatch(result)


def _physical(tensor: torch.Tensor) -> torch.Tensor:
    """A batched tensor's storage with the members' dimension first."""
    return functorch.get_unwrapped(tensor).movedim(functorch.maybe_get_bdim(tensor), 0)


def _rowed(tensor: torch.Tensor, total: int) -> bool:
    return tensor.dim() > 0 and tensor.shape[0] == total


def _gather(value: Any, rows: Rows, total: int) -> Any:
    """Each row-carrying tensor in ``value`` as ``[members, size, ...]``; the rest untouched."""
    if isinstance(value, torch.Tensor):
        if not _rowed(value, total):
            return value
        members = len(rows.starts)
        if rows.contiguous:
            return value.narrow(0, rows.starts[0], members * rows.size).unflatten(0, (members, rows.size))
        every, _, _ = rows.index(value.device)
        return value.index_select(0, every).unflatten(0, (members, rows.size))
    if isinstance(value, (list, tuple)):
        gathered = [_gather(item, rows, total) for item in value]
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*gathered)
        return type(value)(gathered)
    if isinstance(value, dict):
        copied = value.copy()
        for key in value:
            copied[key] = _gather(value[key], rows, total)
        return copied
    return value


def _scatter(full: Any, rows: Rows, total: int, physical: Any, replace: bool = False) -> Any:
    """Write ``physical`` (``[members, size, ...]`` per tensor) over the cohort's rows of ``full``.

    ``replace`` is a block's assignment: the result is a new tensor, as
    `VLLMBatcher._widen_tensor` makes, since the assigned value may be a view of
    ``full``. Otherwise it is the write back of a gathered copy, done in place.
    """
    if isinstance(full, torch.Tensor):
        if not _rowed(full, total):
            return physical if replace else full
        members = len(rows.starts)
        flat = physical.flatten(0, 1)
        if rows.contiguous:
            start, count = rows.starts[0], members * rows.size
            if not replace:
                return full
            return torch.cat([full.narrow(0, 0, start), flat, full.narrow(0, start + count, total - start - count)])
        _, present, slab_rows = rows.index(full.device)
        if len(rows.present) != members:
            flat = physical.index_select(0, present).flatten(0, 1)
        if replace:
            return full.index_copy(0, slab_rows, flat)
        return full.index_copy_(0, slab_rows, flat)
    if isinstance(full, (list, tuple)):
        merged = [_scatter(f, rows, total, p, replace) for f, p in zip(full, physical)]
        if isinstance(full, tuple) and hasattr(full, "_fields"):
            return type(full)(*merged)
        return type(full)(merged)
    if isinstance(full, dict):
        merged = full.copy()
        for key in full:
            merged[key] = _scatter(full[key], rows, total, physical[key], replace)
        return merged
    return physical if replace else full


class Cohort:
    """What the engine carries for requests fused into one worker.

    Attributes:
        key: What made the requests fusable: the block's bytes, the edits they
            named and their prompt length.
        size: Members — the vmap batch size, fixed for the cohort's life.
        mediator: The one worker, a `FusedMediator`.
        level: Its vmap level.
        layer: That level's interpreter frame while it is off the stack.
        placed: Member index -> ``(start, tokens, row)`` for the step being laid out.
        left: Member indexes collected as finished.
    """

    def __init__(self, key: Any, payload: bytes, persistent_objects: dict, size: int) -> None:
        self.key = key
        self.size = size
        self.mediator = loads(payload, persistent_objects=persistent_objects)
        self.mediator.__class__ = FusedMediator
        self.mediator.cohort = self
        self.level = functorch._vmap_increment_nesting(size, "different")
        self.layer = functorch.pop_dynamic_layer_stack()
        self.placed: dict[int, tuple[int, int, int]] = {}
        self.left: set[int] = set()

    def wrap(self, value: Any, physical: Any, total: int) -> Any:
        """Batch what `_gather` gathered: the tensors of ``value`` that carry rows."""
        if isinstance(value, torch.Tensor):
            if not _rowed(value, total):
                return physical
            return functorch._add_batch_dim(physical, 0, self.level)
        if isinstance(value, (list, tuple)):
            wrapped = [self.wrap(v, p, total) for v, p in zip(value, physical)]
            if isinstance(value, tuple) and hasattr(value, "_fields"):
                return type(value)(*wrapped)
            return type(value)(wrapped)
        if isinstance(value, dict):
            wrapped = value.copy()
            for key in value:
                wrapped[key] = self.wrap(value[key], physical[key], total)
            return wrapped
        return physical

    def unwrap(self, value: Any) -> Any:
        """A block's value as ``[members, ...]`` per tensor; one the block built unbatched is every member's."""
        if isinstance(value, torch.Tensor):
            if functorch.is_batchedtensor(value):
                return _physical(value)
            return value.unsqueeze(0).expand(self.size, *value.shape)
        if isinstance(value, (list, tuple)):
            unwrapped = [self.unwrap(item) for item in value]
            if isinstance(value, tuple) and hasattr(value, "_fields"):
                return type(value)(*unwrapped)
            return type(value)(unwrapped)
        if isinstance(value, dict):
            unwrapped = value.copy()
            for key in value:
                unwrapped[key] = self.unwrap(value[key])
            return unwrapped
        return value

    def select(self, value: Any, member: int) -> Any:
        """One member's share of a saved value."""
        if isinstance(value, torch.Tensor):
            return _physical(value)[member] if functorch.is_batchedtensor(value) else value
        if isinstance(value, (list, tuple)):
            return type(value)(self.select(item, member) for item in value)
        if isinstance(value, dict):
            return {key: self.select(item, member) for key, item in value.items()}
        return value

    def settle(self) -> tuple[Rows, Rows] | None:
        """Close this step's placement: the members' token rows and logits rows, or ``None`` if none runs."""
        placed, self.placed = self.placed, {}
        if not placed:
            return None
        sizes = {tokens for _, tokens, _ in placed.values()}
        if len(sizes) != 1:
            raise RuntimeError(
                f"A fused block's members were scheduled {sorted(sizes)} tokens in one "
                "step (a preempted member being recomputed); a cohort needs one size."
            )
        tokens = Rows([placed[index][0] if index in placed else None for index in range(self.size)], sizes.pop())
        rows = Rows([placed[index][2] if index in placed else None for index in range(self.size)], 1)
        return tokens, rows

    @property
    def over(self) -> bool:
        return len(self.left) == self.size
