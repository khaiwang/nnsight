"""Run one block once for many invokes of a static batch: a *fused* worker.

A trace written as a loop of invokes ::

    with model.trace() as tracer:
        for prompt in prompts:
            with tracer.invoke(prompt):
                out.append(model.lm_head(model.model.norm(model.model.layers[5].output[:, -1])))

gives every invoke a worker of its own. At each location the interleaver serves
them one after another, each on its own rows of the padded batch: B runs of the
block's Python and B small kernel launches where one launch over B rows would do.

`plan` finds runs of adjacent invokes that carry the same block (the same compiled
code object, which a ``with`` site in a loop shares) over the same captured
values, and replaces each run with one `FusedMediator`. That worker runs the block
**once** under a ``torch.vmap`` level whose batch dimension is the run's members.
The block is the one written for a single invoke: a served value is a batched
tensor whose logical shape is one member's ``[rows, tokens, hidden]`` and whose
storage is a view ``[members, rows, tokens, hidden]`` of the model's own tensor, so
an in-place edit lands where the model reads it.

The vmap level belongs to the worker, not to the thread. It is pushed onto
functorch's interpreter stack when the worker is switched into and popped when it
parks (`FusedMediator.switch`), so the model's forward never runs under it and a
tensor the block holds from one location to the next stays valid.

Captured values that differ between members become batched inputs when they are
tensors of one shape or plain ``int``/``float`` numbers (`_lift`); any other
difference ends the run, and those invokes keep their own workers.

After the run, what the block left behind is split back per member (`settle`):
entries it appended to a captured list become one entry per member, in the order
the members' own workers would have appended them, and a name it bound is given
the last member's value, which is what the last of the per-invoke workers would
have left in it.

A block vmap cannot run (Python control flow on tensor data, ``.item()``) raises
inside the fused worker. The tracer catches that, restores the captured
containers, and runs the whole trace again with one worker per invoke
(`InterleavingTracer.execute`); the block is remembered in `UNFUSABLE` so later
traces do not try it again.

Off by default: ``CONFIG.APP.FUSE`` (or ``NNSIGHT_FUSE=1``).
"""

from __future__ import annotations

from types import CodeType
from typing import Any, Optional

import torch
from greenlet import GreenletExit
from torch._C import _functorch as functorch

from ..tracing.tracer import _saves
from ..tracing.util import Scope
from ..util import apply
from .batching import Batcher
from .cache import CacheView
from .interleaver import EarlyStopException, Event, Mediator

#: Blocks that failed fused and then ran with one worker per invoke.
UNFUSABLE: set[CodeType] = set()

#: A block naming any of these keeps one worker per invoke. ``print`` and
#: ``breakpoint`` run once under fusion where the per-invoke workers run them once
#: each; ``backward`` opens a gradient session, which vmap does not carry;
#: ``hook`` is `Envoy.__call__(hook=True)`, which serves other workers from inside
#: this one; the rest open a trace inside the block.
REFUSED_NAMES = frozenset(
    {"print", "breakpoint", "backward", "hook", "trace", "generate", "scan", "edit", "session", "invoke"}
)

#: Captured containers larger than this are not tracked, so a block that reaches
#: one is not fused: tracking copies a dict once per visit.
MAX_TRACKED = 4096

_NAMES: dict[CodeType, frozenset] = {}


def names(code: CodeType) -> frozenset:
    """Every name the block's code mentions, nested functions included.

    A superset of the variables it reads (attribute names are in it too), which
    errs toward comparing a captured value the block never touches.
    """
    known = _NAMES.get(code)
    if known is None:
        found = set(code.co_names)
        for const in code.co_consts:
            if isinstance(const, CodeType):
                found |= names(const)
        known = _NAMES[code] = frozenset(found)
    return known


class Rows:
    """A fused worker's ``batch_group``: its members' rows in the combined batch.

    Members are adjacent invokes, so their rows are one contiguous range.

    Attributes:
        start: The first member's first row.
        members: How many invokes the worker stands for (the vmap batch size).
        size: Rows per member (an invoke may hold a list of prompts).
    """

    __slots__ = ("start", "members", "size")

    def __init__(self, start: int, members: int, size: int) -> None:
        self.start = start
        self.members = members
        self.size = size

    @property
    def flat(self) -> list:
        """The whole range as an ordinary ``[start, size]`` group."""
        return [self.start, self.members * self.size]


def _physical(tensor: torch.Tensor) -> torch.Tensor:
    """A batched tensor's storage with the members' dimension first."""
    return functorch.get_unwrapped(tensor).movedim(functorch.maybe_get_bdim(tensor), 0)


def _batched(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and functorch.is_batchedtensor(value)


_PLAIN = (int, float, str, bytes, bool, type(None))


def _alike(first: Any, other: Any) -> Optional[bool]:
    """How a captured value compares between two members.

    ``True``: one value for both. ``False``: different, and liftable to a batched
    input. ``None``: different in a way a single block cannot stand for.
    """
    if first is other:
        return True
    if type(first) is not type(other):
        return None
    if isinstance(first, torch.Tensor):
        if first.shape == other.shape and first.dtype == other.dtype and first.device == other.device:
            return False
        return None
    if isinstance(first, _PLAIN):
        if first == other:
            return True
        return False if type(first) in (int, float) else None
    if isinstance(first, tuple) and len(first) == len(other):
        return True if all(_alike(a, b) is True for a, b in zip(first, other)) else None
    return None


def _join(run: list, mediator: Mediator, differing: set) -> bool:
    """Whether ``mediator`` can join ``run`` (same block, adjacent rows, compatible captures)."""
    first, last = run[0], run[-1]
    if (
        mediator.code is not first.code
        or mediator.glbls is not first.glbls
        or mediator.lcls.shared is not first.lcls.shared
        or mediator.batch_group[1] != first.batch_group[1]
        or mediator.batch_group[0] != last.batch_group[0] + last.batch_group[1]
    ):
        return False
    found = set()
    for name in names(first.code):
        if not dict.__contains__(first.lcls, name):
            if dict.__contains__(mediator.lcls, name):
                return False
            continue
        if not dict.__contains__(mediator.lcls, name):
            return False
        alike = _alike(dict.__getitem__(first.lcls, name), dict.__getitem__(mediator.lcls, name))
        if alike is None:
            return False
        if not alike:
            found.add(name)
    differing |= found
    return True


def _containers(mediators: list) -> Optional[list]:
    """The lists and dicts the blocks can reach by name, nested ones included.

    ``None`` when there are more than a fused run can afford to track.
    """
    found: dict[int, Any] = {}
    budget = MAX_TRACKED

    def walk(value: Any) -> bool:
        nonlocal budget
        if isinstance(value, (list, dict)):
            if id(value) in found:
                return True
            if len(value) > MAX_TRACKED:
                return False
            found[id(value)] = value
            items = value.values() if isinstance(value, dict) else value
        elif isinstance(value, tuple):
            items = value
        else:
            return True
        for item in items:
            budget -= 1
            if budget < 0 or not walk(item):
                return False
        return True

    for mediator in mediators:
        scope = mediator.lcls
        for name in names(mediator.code):
            try:
                value = scope[name]
            except KeyError:
                continue
            if not walk(value):
                return None
    return list(found.values())


class Attempt:
    """One fused run of a trace: its workers, and what undoes it.

    Attributes:
        mediators: The trace's workers, with each fused run replaced by its one worker.
        fused: The fused workers among them.
        snapshots: Every container the trace's blocks can reach by name, with a
            copy of its contents from before the run, for `rollback`.
    """

    def __init__(self, mediators: list, fused: list, snapshots: list) -> None:
        self.mediators = mediators
        self.fused = fused
        self.snapshots = snapshots

    def failed(self, exception: BaseException) -> bool:
        """Whether the run ended on an error one of the trace's blocks raised, or one from splitting a fused block's results.

        Any block's error, not only a fused one's: a block left to its own
        worker can fail because of what a fused block did differently (a name
        the fused block binds stays its own).
        """
        if isinstance(exception, (EarlyStopException, GreenletExit)):
            return False
        return any(mediator.failed for mediator in self.mediators)

    def rollback(self) -> None:
        """Put the captured containers back as they were before the run."""
        for container, before in self.snapshots:
            if isinstance(container, list):
                container[:] = before
            else:
                container.clear()
                container.update(before)

    def settle(self) -> None:
        """Split what each fused block left in captured containers back per member."""
        for mediator in self.fused:
            mediator.settle()

    def refuse(self) -> None:
        """Remember the fused blocks as ones to run with a worker per invoke."""
        UNFUSABLE.update(mediator.code for mediator in self.fused)


def plan(mediators: list, batcher: Batcher, device: Any) -> Optional[Attempt]:
    """Replace runs of adjacent invokes carrying one block with fused workers.

    Returns ``None`` when nothing fuses, leaving ``mediators`` as they are.
    """
    # Row scoping other than the plain dim-0 stack (diffusion's guidance doubling)
    # is not a view of adjacent rows.
    if not batcher.batching or type(batcher)._narrow_tensor is not Batcher._narrow_tensor:
        return None

    runs: list[tuple[list, set]] = []
    current: Optional[tuple[list, set]] = None
    for mediator in mediators:
        eligible = (
            type(mediator) is Mediator
            and mediator.batch_group is not None
            and not mediator.copy
            and mediator.code not in UNFUSABLE
            and not (names(mediator.code) & REFUSED_NAMES)
        )
        if eligible and current is not None and _join(current[0], mediator, current[1]):
            current[0].append(mediator)
            continue
        current = ([mediator], set()) if eligible else None
        runs.append(current if current is not None else ([mediator], set()))

    if all(len(run) == 1 for run, _ in runs):
        return None
    containers = _containers(mediators)
    if containers is None:
        return None
    tracked = {id(container) for container in containers}

    planned, fused = [], []
    for run, differing in runs:
        if len(run) == 1:
            planned.append(run[0])
            continue
        mediator = FusedMediator(run, differing, device, [c for c in _containers(run[:1]) if id(c) in tracked])
        planned.append(mediator)
        fused.append(mediator)
    snapshots = [(c, list(c) if isinstance(c, list) else dict(c)) for c in containers]
    return Attempt(planned, fused, snapshots)


class Private(Scope):
    """A fused block's scope: it reads the names its sibling blocks bind and keeps its own to itself.

    What it binds may be batched under its vmap level, which means nothing to
    another block. A block that needs one of those names raises `NameError`,
    which reruns the trace with a worker per invoke.
    """

    def __setitem__(self, key: str, value: Any) -> None:
        dict.__setitem__(self, key, value)
        self.written.add(key)

    def __delitem__(self, key: str) -> None:
        dict.__delitem__(self, key)
        self.written.discard(key)


class FusedMediator(Mediator):
    """A worker that runs its block once for a run of invokes, under vmap.

    Attributes:
        members: How many invokes it stands for.
        level: Its vmap level.
        layer: That level's interpreter frame while it is off the stack.
        lifted: ``id`` of a batched tensor made from per-member Python numbers ->
            those numbers, so a number that comes back out unchanged is a number.
        tracked: The captured lists and dicts its block can reach by name.
        spans: Per tracked list, the ``(start, stop)`` index ranges the block
            appended during one visit.
        written: Per tracked dict, the keys the block bound, with the values it bound.
    """

    def __init__(self, run: list, differing: set, device: Any, tracked: list) -> None:
        first = run[0]
        super().__init__(first.code, first.glbls, {}, node=first.node)
        self.lcls = Private(dict(first.lcls), first.lcls.shared, first.glbls)
        self.members = len(run)
        self.batch_group = Rows(first.batch_group[0], len(run), first.batch_group[1])
        self.level = functorch._vmap_increment_nesting(self.members, "different")
        self.layer = functorch.pop_dynamic_layer_stack()
        self.lifted: dict[int, tuple] = {}
        for name in differing:
            values = [dict.__getitem__(member.lcls, name) for member in run]
            dict.__setitem__(self.lcls, name, self._lift(values, device))

        self.tracked = tracked
        self.spans: list[list] = [[] for _ in tracked]
        self.written: list[dict] = [{} for _ in tracked]
        self._depth = 0
        self._marks: list = []
        self._settled = False
        self._shrunk = False
        self._results: Optional[dict] = None
        self._memo: dict[int, tuple] = {}

    def _lift(self, values: list, device: Any) -> torch.Tensor:
        """Per-member captured values as one batched input."""
        if isinstance(values[0], torch.Tensor):
            return functorch._add_batch_dim(torch.stack(values), 0, self.level)
        # float64 keeps a Python float's value; as a logical scalar it does not
        # widen the tensors it meets.
        dtype = torch.float64 if isinstance(values[0], float) else torch.int64
        stacked = torch.tensor(values, device=device, dtype=dtype)
        lifted = functorch._add_batch_dim(stacked, 0, self.level)
        self.lifted[id(lifted)] = (lifted, values)
        return lifted

    # -- the vmap level follows the worker -------------------------------------

    def _enter(self) -> None:
        """Note what the tracked containers hold before the block next runs."""
        self._depth += 1
        if self._depth == 1:
            self._mark()

    def _exit(self) -> None:
        """Record what the block added to the tracked containers while it ran."""
        self._depth -= 1
        if not self._depth:
            self._record()

    def _mark(self) -> None:
        self._marks = [len(c) if isinstance(c, list) else dict(c) for c in self.tracked]

    def _record(self) -> None:
        for index, (container, mark) in enumerate(zip(self.tracked, self._marks)):
            if isinstance(container, list):
                if len(container) > mark:
                    self.spans[index].append((mark, len(container)))
                elif len(container) < mark:
                    self._shrunk = True
            else:
                written = self.written[index]
                for key, value in container.items():
                    if key not in mark or mark[key] is not value:
                        written[key] = value

    def checkpoint(self) -> None:
        # Each member's own worker would park here, so what the block appended
        # before this point is every member's before anything after it is.
        self._record()
        self._mark()

    def switch(self, *args: Any) -> Any:
        self._enter()
        functorch.push_dynamic_layer_stack(self.layer)
        try:
            return super().switch(*args)
        finally:
            self.layer = functorch.pop_dynamic_layer_stack()
            self._exit()

    def throw(self, error: Any) -> Any:
        # The unwind runs the block's `finally` clauses, which may touch batched values.
        functorch.push_dynamic_layer_stack(self.layer)
        try:
            return super().throw(error)
        finally:
            self.layer = functorch.pop_dynamic_layer_stack()

    def release(self, other: Mediator) -> None:
        # Another block runs inside this worker's greenlet (a barrier): not under this level.
        layer = functorch.pop_dynamic_layer_stack()
        try:
            super().release(other)
        finally:
            functorch.push_dynamic_layer_stack(layer)

    # -- serving ---------------------------------------------------------------

    def handle(self, provider: str, value: Any) -> Any:
        """`Mediator.handle`, with the members' rows served batched and written back unbatched."""
        pending = self.pending
        if pending is None or pending.provider != provider:
            return value

        iteration = self.occurrence(provider)
        batcher = self.interleaver.batcher
        self._enter()
        try:
            while (
                pending is not None
                and pending.provider == provider
                and pending.iteration == iteration
            ):
                if self.iteration:
                    self.iteration = None
                if pending.event is Event.VALUE:
                    self.pending = self.switch(self.serve(value, batcher.total))
                elif pending.event is Event.SWAP:
                    value = self.splice(value, pending.value, batcher)
                    self.pending = self.switch()
                elif pending.event is Event.SKIP:
                    value = batcher.gather_skip(value, self.batch_group.flat, self.flat(pending.value))
                    self.pending = self.switch()
                pending = self.pending
        finally:
            self._exit()
        return value

    def narrow(self, value: Any) -> Any:
        """Every member's rows, unbatched: what a cache this block opened records."""
        return self.interleaver.batcher.narrow(value, self.batch_group.flat)

    def serve(self, value: Any, total: int) -> Any:
        """``value`` with each row-carrying tensor as a batched view of the members' rows."""
        rows, level = self.batch_group, self.level
        start, members, size = rows.start, rows.members, rows.size

        def wrap(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.dim() == 0 or tensor.shape[0] != total:
                return tensor
            view = tensor.narrow(0, start, members * size).unflatten(0, (members, size))
            return functorch._add_batch_dim(view, 0, level)

        return apply(value, wrap, torch.Tensor)

    def _rows(self, tensor: torch.Tensor) -> torch.Tensor:
        """A block's tensor as the members' rows stacked on dim 0.

        One the block built unbatched is every member's value.
        """
        if functorch.is_batchedtensor(tensor):
            return _physical(tensor).flatten(0, 1)
        return tensor.unsqueeze(0).expand(self.members, *tensor.shape).flatten(0, 1)

    def flat(self, value: Any) -> Any:
        """A ``.skip()`` replacement as the members' rows."""
        return apply(value, self._rows, torch.Tensor)

    def splice(self, full: Any, edited: Any, batcher: Batcher) -> Any:
        """A block's assignment written over the members' rows of ``full``."""
        group, total = self.batch_group.flat, batcher.total

        def merge(full_value: Any, edited_value: Any) -> Any:
            if isinstance(full_value, torch.Tensor):
                if not isinstance(edited_value, torch.Tensor):
                    return edited_value
                if full_value.dim() == 0 or full_value.shape[0] != total:
                    # Served whole to every member; the last member's assignment stands.
                    return _physical(edited_value)[-1] if functorch.is_batchedtensor(edited_value) else edited_value
                return batcher._widen_tensor(full_value, group, self._rows(edited_value))
            if isinstance(full_value, (list, tuple)):
                merged = [merge(f, e) for f, e in zip(full_value, edited_value)]
                if isinstance(full_value, tuple) and hasattr(full_value, "_fields"):
                    return type(full_value)(*merged)
                return type(full_value)(merged)
            if isinstance(full_value, dict):
                merged = full_value.copy()
                for key in full_value:
                    merged[key] = merge(full_value[key], edited_value[key])
                return merged
            return edited_value

        return merge(full, edited)

    # -- splitting results back per member -------------------------------------

    def split(self, value: Any) -> list:
        """A value the block left behind as one value per member.

        Containers are split column-wise, so the cost is one pass over the value
        rather than one per member. The same object always splits into the same
        per-member objects, and a saved object's shares are saved.
        """
        known = self._memo.get(id(value))
        if known is not None:
            return known[1]
        members = self.members
        if isinstance(value, torch.Tensor):
            if not functorch.is_batchedtensor(value):
                return [value] * members
            lifted = self.lifted.get(id(value))
            shares = list(lifted[1]) if lifted is not None else list(_physical(value).unbind(0))
        elif isinstance(value, list):
            columns = [self.split(item) for item in value]
            shares = [list(row) for row in zip(*columns)] if columns else [[] for _ in range(members)]
        elif isinstance(value, tuple):
            columns = [self.split(item) for item in value]
            rows = zip(*columns) if columns else [()] * members
            if hasattr(value, "_fields"):
                shares = [type(value)(*row) for row in rows]
            else:
                shares = [type(value)(row) for row in rows]
        elif isinstance(value, dict):
            keys = [self._keys(key) for key in value]
            columns = [self.split(item) for item in value.values()]
            if any(_batched(key) for key in value):
                shares = [
                    {key[member]: column[member] for key, column in zip(keys, columns)} for member in range(members)
                ]
            else:
                shares = []
                for member in range(members):
                    # Copied, not rebuilt, to keep the exact type (a HF ModelOutput).
                    share = value.copy()
                    for key, column in zip(value, columns):
                        share[key] = column[member]
                    shares.append(share)
        elif isinstance(value, CacheView):
            shares = value._split(members, self.batch_group.size)
        else:
            return [value] * members
        # The original is kept alongside so its id cannot be reused within the split.
        self._memo[id(value)] = (value, shares)
        saves = _saves()
        if id(value) in saves:
            saves.update(id(share) for share in shares)
        return shares

    def _keys(self, key: Any) -> list:
        """A dict key per member: a batched scalar key is each member's own number."""
        if not _batched(key):
            return [key] * self.members
        return [
            share.item() if isinstance(share, torch.Tensor) and share.dim() == 0 else share
            for share in self.split(key)
        ]

    def settle(self) -> None:
        """Expand what the block put in captured containers into one entry per member.

        The per-invoke workers run one after another at each visit, each from the
        location it was served to the next one it parks on. So the entries the
        block appended to a list during one visit become, per member in order,
        that member's share of each. A key the block bound in a dict is bound per
        member when the key itself differs per member, and otherwise holds the
        last member's value, as the last worker's binding would.
        """
        if self._settled:
            return
        self._settled = True
        members = range(self.members)
        # A captured container keeps its identity wherever it is referenced.
        self._memo = {id(c): (c, [c] * self.members) for c in self.tracked}
        try:
            if self._shrunk:
                raise RuntimeError(
                    "A fused block removed entries from a captured list, so what it "
                    "appended cannot be split per invoke."
                )
            for container, spans, written in zip(self.tracked, self.spans, self.written):
                if isinstance(container, list):
                    for start, stop in reversed(spans):
                        columns = [self.split(entry) for entry in container[start:stop]]
                        container[start:stop] = [column[member] for member in members for column in columns]
                    continue
                for key, value in written.items():
                    if key not in container or container[key] is not value:
                        continue
                    shares = self.split(value)
                    if _batched(key):
                        del container[key]
                        for member_key, share in zip(self._keys(key), shares):
                            container[member_key] = share
                    else:
                        container[key] = shares[-1]
            self._results = {name: self.split(value)[-1] for name, value in self.lcls.writes().items()}
        except BaseException:
            self.failed = True
            raise
        finally:
            self._memo = {}

    def writes(self) -> dict:
        self.settle()
        return self._results
