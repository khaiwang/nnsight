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

A fused worker runs the block once, so a block is fused only when one run can
stand in for a run per invoke. `Uses` reads the block's source, and these keep a
worker per invoke: assigning an attribute of a captured object that is not an
envoy (``tally.count += 1``), calling a mutating method other than ``append`` on
a captured list, dict or set, turning a per-invoke number into text, and any
block of the trace reading a captured container that a fused block appends to
or assigns into. A function the block calls is not inspected: one that changes
state outside the block is run once.

Off by default: ``CONFIG.APP.FUSE`` (or ``NNSIGHT_FUSE=1``). The tracer records
the switch where the trace is written and is pickled with it, so a remote trace
is fused in the process that runs it when its client set the switch.

That process may hold no model. NDIF's sandbox runner runs the blocks and
reaches the model in another process, which hands each worker a copy of its
rows (`Interleaver.copies`). A fused worker there is one worker to that
process: it receives all its members' rows in one exchange and batches them
itself (`FusedMediator.receive`), sends an assignment back as those rows
(`FusedMediator.send`), and a module it calls is run once for all members by
the model's process (`Lifted`, `call`). Blocks naming anything in
`REFUSED_COPIES` keep a worker per invoke there.

``with loss.backward():`` in a fused block runs one backward of the members'
summed losses and serves each member its gradient (intervention/backward.py).
The traces of a session loop are run as the invokes of one trace by
intervention/loops.py.

Values can differ from the per-invoke run in the last bits: a module the block
calls (``lm_head``) is called on all the invokes' rows at once, and a batched
matrix product does not round like the row-by-row ones.
"""

from __future__ import annotations

import ast
import weakref
from types import CodeType
from typing import Any, Optional

import torch
from greenlet import GreenletExit
from torch._C import _functorch as functorch

from ..tracing.tracer import _saves
from ..tracing.util import Scope
from ..util import apply
from .batching import Batcher
from .padding import PaddedBatcher, Span
from .cache import CacheView
from .interleaver import EarlyStopException, Event, Mediator, Pending

#: Blocks that failed fused and then ran with one worker per invoke. Held weakly,
#: like the two caches below: a server compiles a new block for every request.
UNFUSABLE: weakref.WeakSet = weakref.WeakSet()

#: A block naming any of these keeps one worker per invoke. ``print`` and
#: ``breakpoint`` run once under fusion where the per-invoke workers run them once
#: each; ``hook`` is `Envoy.__call__(hook=True)`, which serves other workers from
#: inside this one; the rest open a trace inside the block. ``backward`` is not
#: here: a fused block's loss is one number per invoke, and one backward of
#: their sum serves every invoke its gradient (see intervention/backward.py).
REFUSED_NAMES = frozenset(
    {"print", "breakpoint", "hook", "trace", "generate", "scan", "edit", "session", "invoke"}
)

#: Captured containers larger than this are not tracked, so a block that reaches
#: one is not fused: tracking copies a dict once per visit.
MAX_TRACKED = 4096

_NAMES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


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


#: Methods that change a list, dict or set in place. ``append`` is not here: what
#: a block appends to a captured list is split per member afterwards (`settle`).
MUTATING = frozenset(
    {"add", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "popitem", "sort", "reverse", "discard"}
)


class Uses(ast.NodeVisitor):
    """How a block's source uses the names it mentions.

    A fused worker runs the block once, so anything the block does besides tensor
    math, ``captured_list.append(...)`` and ``captured_dict[key] = ...`` happens
    once where the per-invoke workers do it once each. `plan` reads this to keep
    such blocks on a worker per invoke.

    Attributes:
        written: Names appended to or assigned into by subscript.
        read: Names loaded for any other reason.
        bound: Names the block binds itself (so not captured ones).
        stored: Names at the root of an attribute the block assigns (``x.n = ...``).
        mutated: Names a `MUTATING` method is called on.
        formats: Whether the block turns anything into text (an f-string,
            ``str``, ``repr``, ``format``): a per-invoke number lifted to a
            batched tensor would print as the batch.
    """

    def __init__(self, node: ast.AST) -> None:
        self.written: set[str] = set()
        self.read: set[str] = set()
        self.bound: set[str] = set()
        self.stored: set[str] = set()
        self.mutated: set[str] = set()
        self.formats = False
        self.repeated: set[str] = set()
        self._sites: dict[str, int] = {}
        self._loops = 0
        for statement in node.body:
            self.visit(statement)

    def _write(self, name: str) -> None:
        """Note one place the block writes into ``name``.

        A name written at two places, or inside a loop, gets more than one
        entry per run of the block (`repeated`).
        """
        self.written.add(name)
        self._sites[name] = self._sites.get(name, 0) + 1
        if self._loops or self._sites[name] > 1:
            self.repeated.add(name)

    def _loop(self, node: ast.AST) -> None:
        self._loops += 1
        self.generic_visit(node)
        self._loops -= 1

    visit_For = visit_While = visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _loop

    @staticmethod
    def root(node: ast.AST) -> Optional[str]:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    def visit_Name(self, node: ast.Name) -> None:
        (self.read if isinstance(node.ctx, ast.Load) else self.bound).add(node.id)

    def visit_arg(self, node: ast.arg) -> None:
        self.bound.add(node.arg)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.formats = True
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            return self.generic_visit(node)
        self.visit(node.slice)
        if isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Store):
            self._write(node.value.id)
        else:
            # ``del x[k]`` or ``x[i][j] = v``: reads what it writes.
            name = self.root(node)
            if name is not None:
                self._write(name)
            self.visit(node.value)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.ctx, ast.Load):
            name = self.root(node)
            if name is not None:
                self.stored.add(name)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        # ``x[k] += v`` reads the entry it writes.
        name = self.root(node.target)
        if name is not None and not isinstance(node.target, ast.Name):
            self.read.add(name)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("str", "repr", "format"):
            self.formats = True
        if isinstance(func, ast.Attribute):
            if func.attr == "format":
                self.formats = True
            if isinstance(func.value, ast.Name):
                if func.attr == "append":
                    self._write(func.value.id)
                    for child in [*node.args, *node.keywords]:
                        self.visit(child)
                    return
                if func.attr in MUTATING:
                    self.mutated.add(func.value.id)
        self.generic_visit(node)


_USES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _captured(mediator: Mediator, name: str, uses: Uses) -> Any:
    """What ``name`` is bound to outside the block, or `_ABSENT` (unbound, or the block binds it)."""
    if name in uses.bound:
        return _ABSENT
    try:
        return mediator.lcls[name]
    except KeyError:
        return _ABSENT


_ABSENT = object()


def _runs_once(mediator: Mediator) -> bool:
    """Whether the block's own source does only what one run can stand in for."""
    if mediator.node is None:
        return False
    uses = _USES.get(mediator.code)
    if uses is None:
        uses = _USES[mediator.code] = Uses(mediator.node)
    from .envoy import Envoy

    for name in uses.stored:
        value = _captured(mediator, name, uses)
        if value is not _ABSENT and not isinstance(value, Envoy):
            return False
    return not any(
        isinstance(_captured(mediator, name, uses), (list, dict, set)) for name in uses.mutated
    )


def _reads_what_is_written(mediators: list, fused: list) -> bool:
    """Whether any block of the trace reads a container a fused block writes.

    Until the run is over such a container holds one batched entry where each
    invoke's worker would have left its own.
    """
    written = set()
    for mediator in fused:
        uses = _USES[mediator.code]
        for name in uses.written:
            value = _captured(mediator, name, uses)
            if isinstance(value, (list, dict)):
                written.add(id(value))
    for mediator in mediators:
        if mediator.node is None:
            # Not a block with source to inspect (the trace's own body run as one
            # invoke never shares a trace with fused invokes).
            continue
        uses = _USES.get(mediator.code)
        if uses is None:
            uses = _USES[mediator.code] = Uses(mediator.node)
        if any(id(_captured(mediator, name, uses)) in written for name in uses.read):
            return True
    return False


class Rows(Span):
    """A fused worker's ``batch_group``: its members' rows in the combined batch.

    Members are adjacent invokes, so their rows are one contiguous range. As a
    list it is that range, ``[start, members * size]``: the ordinary group of a
    worker that reads all of those rows, which is how a process that only
    holds the worker's model side scopes it (NDIF's sandbox host).

    Attributes:
        start: The first member's first row.
        members: How many invokes the worker stands for (the vmap batch size).
        size: Rows per member (an invoke may hold a list of prompts).
    """

    def __init__(self, start: int, members: int, size: int, tokens: int = 0, side: str = "left") -> None:
        # Members of one run have inputs of one length (`_join`), so under a
        # `PaddedBatcher` they are one `Span`.
        super().__init__(start, members * size, tokens, side)
        self.start = start
        self.members = members
        self.size = size

    @property
    def flat(self) -> list:
        """The whole range as an ordinary ``[start, size]`` group."""
        return self


def _physical(tensor: torch.Tensor) -> torch.Tensor:
    """A batched tensor's storage with the members' dimension first."""
    return functorch.get_unwrapped(tensor).movedim(functorch.maybe_get_bdim(tensor), 0)


def _batched(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and functorch.is_batchedtensor(value)


class Lifted:
    """A fused block's batched tensor on its way to another process.

    A batched tensor means nothing outside the vmap level it was made under, so
    what crosses is its storage with the members' dimension first.
    """

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


def call(fn: Any, args: tuple, kwargs: dict) -> Any:
    """Call ``fn`` on arguments a fused block sent from another process.

    `Lifted` arguments are batched over the block's members again, under a vmap
    level of this process, so ``fn`` runs once for all of them as it does when
    the block and the model share a process. Batched results go back `Lifted`.
    """
    found: list = []
    apply((args, kwargs), found.append, Lifted)
    if not found:
        return fn(*args, **kwargs)
    members = found[0].tensor.shape[0]
    level = functorch._vmap_increment_nesting(members, "different")
    try:
        args, kwargs = apply(
            (args, kwargs), lambda lifted: functorch._add_batch_dim(lifted.tensor, 0, level), Lifted
        )
        result = fn(*args, **kwargs)
        return apply(
            result,
            lambda tensor: Lifted(_physical(tensor)) if functorch.is_batchedtensor(tensor) else tensor,
            torch.Tensor,
        )
    finally:
        functorch._vmap_decrement_nesting()


#: Names a block cannot use when it is fused in a process that holds no model
#: (`plan` with ``copies``): each asks the model's process for something on
#: behalf of one invoke.
REFUSED_COPIES = frozenset({"cache", "barrier", "source", "skip", "backward"})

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
        or type(mediator.batch_group) is not type(first.batch_group)
        or (isinstance(first.batch_group, Span) and mediator.batch_group.tokens != first.batch_group.tokens)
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
            if not isinstance(dict.__getitem__(first.lcls, name), torch.Tensor) and _USES[first.code].formats:
                return False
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


def plan(mediators: list, batcher: Batcher, device: Any, copies: bool = False) -> Optional[Attempt]:
    """Replace runs of adjacent invokes carrying one block with fused workers.

    Returns ``None`` when nothing fuses, leaving ``mediators`` as they are.

    ``copies`` says the model runs in another process, which hands a worker
    copies of its rows and takes edits back over a channel
    (`Interleaver.copies`).
    """
    # Row scoping other than the plain dim-0 stack (diffusion's guidance doubling)
    # is not a view of adjacent rows.
    if not batcher.batching or type(batcher) not in (Batcher, PaddedBatcher):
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
            and not (copies and names(mediator.code) & REFUSED_COPIES)
            and _runs_once(mediator)
        )
        if eligible and current is not None and _join(current[0], mediator, current[1]):
            current[0].append(mediator)
            continue
        current = ([mediator], set()) if eligible else None
        runs.append(current if current is not None else ([mediator], set()))

    if all(len(run) == 1 for run, _ in runs):
        return None
    if _reads_what_is_written(mediators, [run[0] for run, _ in runs if len(run) > 1]):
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
        mediator = FusedMediator(
            run, differing, device, [c for c in _containers(run[:1]) if id(c) in tracked], copies
        )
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


class Leveled(Mediator):
    """A worker whose block runs under a vmap level that is otherwise off the stack.

    The body of a fused block's ``with loss.backward():`` : the backward is the
    model's, so the fused block's level is taken off for it and put back
    whenever the body runs.

    Attributes:
        layer: The level's interpreter frame while the body is not running.
    """

    def __init__(self, code: Any, glbls: dict, lcls: dict, layer: Any) -> None:
        super().__init__(code, glbls, lcls)
        self.layer = layer

    def switch(self, *args: Any) -> Any:
        functorch.push_dynamic_layer_stack(self.layer)
        try:
            return super().switch(*args)
        finally:
            self.layer = functorch.pop_dynamic_layer_stack()

    def throw(self, error: Any) -> Any:
        functorch.push_dynamic_layer_stack(self.layer)
        try:
            return super().throw(error)
        finally:
            self.layer = functorch.pop_dynamic_layer_stack()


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

    def __init__(self, run: list, differing: set, device: Any, tracked: list, copies: bool = False) -> None:
        first = run[0]
        super().__init__(first.code, first.glbls, {}, node=first.node)
        self.lcls = Private(dict(first.lcls), first.lcls.shared, first.glbls)
        # What the block's names held before it ran: a name still holding the
        # same object afterwards is not a result to split.
        self._held = dict(first.lcls)
        self.members = len(run)
        own = first.batch_group
        self.batch_group = Rows(own[0], len(run), own[1], *((own.tokens, own.side) if isinstance(own, Span) else ()))
        self.level = functorch._vmap_increment_nesting(self.members, "different")
        self.layer = functorch.pop_dynamic_layer_stack()
        self.lifted: dict[int, tuple] = {}
        self.copies = copies
        # Per-member numbers, kept so they can be lifted again on the device the
        # model's values arrive on (`receive`).
        self._numbers: dict[str, list] = {}
        self._parked: Any = None
        for name in differing:
            values = [dict.__getitem__(member.lcls, name) for member in run]
            if not isinstance(values[0], torch.Tensor):
                self._numbers[name] = values
            dict.__setitem__(self.lcls, name, self._lift(values, device))

        self.tracked = tracked
        self.spans: list[list] = [[] for _ in tracked]
        self.written: list[dict] = [{} for _ in tracked]
        self._depth = 0
        self._marks: list = []
        self._settled = False
        self._shrunk = False
        self._results: Optional[dict] = None
        self._shares: dict = {}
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
            if not self.copies:
                return super().switch(*args)
            if args:
                args = (self.receive(args[0]), *args[1:])
            self._parked = super().switch(*args)
            return self.send(self._parked)
        finally:
            self.layer = functorch.pop_dynamic_layer_stack()
            self._exit()

    # -- a model in another process --------------------------------------------

    def receive(self, value: Any) -> Any:
        """What the model's process sent, as the block is to see it.

        The answer to a read is this worker's rows, all members', which become a
        batched view of the tensors that arrived: an in-place edit by the block
        lands in them, and the channel sends an edited value back. The answer to
        anything else (a module call) holds `Lifted` tensors.
        """
        if not (isinstance(self._parked, Pending) and self._parked.event is Event.VALUE):
            return apply(value, lambda lifted: functorch._add_batch_dim(lifted.tensor, 0, self.level), Lifted)
        rows = self.batch_group
        if self._numbers:
            found: list = []
            apply(value, found.append, torch.Tensor)
            if found:
                # The first value says which device the model's rows are on.
                for name, values in self._numbers.items():
                    dict.__setitem__(self.lcls, name, self._lift(values, found[0].device))
                self._numbers = {}
        return self.serve(value, rows.members * rows.size, 0)

    def send(self, park: Any) -> Any:
        """A park, with what it carries in a form that crosses to the model's process."""
        if park is None:
            return None
        if isinstance(park, Pending):
            if park.event in (Event.SWAP, Event.SKIP):
                return park._replace(value=self.flat(park.value))
            return park

        def lift(tensor: torch.Tensor) -> Any:
            return Lifted(_physical(tensor)) if functorch.is_batchedtensor(tensor) else tensor

        # A request to the model's process (a module call): its fields are plain data.
        for name, field in vars(park).items():
            setattr(park, name, apply(field, lift, torch.Tensor))
        return park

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

    def serve(self, value: Any, total: int, start: Optional[int] = None) -> Any:
        """``value`` with each row-carrying tensor as a batched view of the members' rows.

        ``total`` is the leading dimension of a tensor that carries rows, and
        ``start`` the first member's row in it (this worker's own, by default).
        """
        rows, level = self.batch_group, self.level
        members, size = rows.members, rows.size
        own = start is None
        if own:
            start = rows.start

        def wrap(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.dim() == 0 or tensor.shape[0] != total:
                return tensor
            if own:
                # The run's batcher cuts the members' rows, and their tokens
                # when the batch was padded.
                view = self.interleaver.batcher._narrow_tensor(tensor, rows)
            else:
                view = tensor.narrow(0, start, members * size)
            view = view.unflatten(0, (members, size))
            # Marked as `Batcher._narrow_tensor` marks an invoke's rows: a view
            # the model does not compute on, whose gradient is read off the
            # model's tensor (see intervention/backward.py).
            view._nnsight_batch = True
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
            self._shares = {
                name: [value] * self.members if self._held.get(name, _ABSENT) is value else self.split(value)
                for name, value in self.lcls.writes().items()
            }
            self._results = {name: shares[-1] for name, shares in self._shares.items()}
        except BaseException:
            self.failed = True
            raise
        finally:
            self._memo = {}

    def writes(self) -> dict:
        self.settle()
        return self._results

    def member_writes(self) -> list:
        """The names the block bound, with each member's own value: one dict per member."""
        self.settle()
        return [{name: shares[member] for name, shares in self._shares.items()} for member in range(self.members)]
