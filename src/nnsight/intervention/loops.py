"""Run the traces of a session loop together: one forward for many iterations.

A session written as a loop of traces ::

    with model.session():
        for prompt in prompts:
            with model.trace(prompt):
                hidden = model.transformer.h[5].output[0][:, -1]
            kept.append(hidden)

runs one forward per iteration, each at batch size one. The iterations are the
same block over different inputs, which is what the invokes of one trace are
(see intervention/fusion.py), so they can share a forward: the trace of every
iteration is collected first, the ones whose inputs have the same shape are run
as the invokes of one trace, and each iteration then goes on from its own
results.

`rewrite` finds such loops in a session body and replaces each with a call into
`Driver`, which runs every iteration in a greenlet of its own (`Iteration`)
against a copy of the session's names. An iteration runs until its trace is
about to execute and parks there (`park`). When all of a chunk have parked,
`Driver` runs their blocks together (`merge`) and resumes the iterations in
order; each finishes its body, and the names it bound are written to the
session in that order.

Inputs that differ only in length share a forward too: the model pads the
shorter ones, and each block is served its values with the padding cut away
(`nnsight.intervention.padding.PaddedBatcher`), so it sees the tensors it sees alone
and its position indices mean what they mean alone.

A loop is run this way only when its source shows that an iteration does not
depend on the one before it (`Loop`): no name is read before the iteration
binds it, and what comes before the trace neither reads nor changes what the
block and the rest of the body change. A function the body calls is not
inspected. Whatever fails while iterations run together (a block's error, a
model that cannot batch its input, memory) puts the containers the blocks can
reach back as they were, and the iterations run one after another instead,
which raises a real error at the iteration it belongs to.

On by the same switch as fusion, ``CONFIG.APP.FUSE``, read where the session
is written.
"""

from __future__ import annotations

import ast
import builtins
import copy
import threading
import weakref
from types import CodeType
from typing import Any, Optional

import torch
from greenlet import GreenletExit, getcurrent, greenlet

from ..tracing.tracer import Tracer, push_result
from ..tracing.util import Scope
from . import fusion
from .batching import Batcher
from .padding import PaddedBatcher
from .interleaver import Mediator
from .tracer import InterleavingTracer

#: The name a rewritten session body calls its `Driver` by.
DRIVER = "__nnsight_loops__"
#: The name an iteration's item is bound to while the loop target is assigned.
ITEM = "__nnsight_item__"



class _Requests(threading.local):
    """How many sessions that asked for fusion are running their bodies on this thread."""

    depth = 0


#: Read by a trace opened inside such a session: it is built where the session
#: runs, which for a remote session is not where the switch was set.
requests = _Requests()

#: What an iteration is resumed with: its trace ran with the others, or it is
#: to run its trace itself.
DONE, ALONE = object(), object()

#: Statements a loop body cannot hold outside its trace block: another ``with``
#: could open a second trace, and the rest leave the iteration or reach past it.
_REFUSED = (ast.With, ast.AsyncWith, ast.Break, ast.Continue, ast.Global, ast.Nonlocal, ast.Delete, ast.Return)

#: A block naming any of these runs one iteration at a time: each either opens
#: a trace of its own, ends the model's run for every row, or is ordered
#: between iterations (``print``).
_ALONE = frozenset(
    {"print", "breakpoint", "stop", "hook", "barrier", "trace", "generate", "scan", "edit", "session", "invoke"}
)

#: What a loop may iterate over: something with a length whose items exist
#: before the first iteration runs.
_SEQUENCES = (list, tuple, range, zip, enumerate)

_SCOPES = (
    ast.Lambda,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _names(node: Any) -> tuple[set, set]:
    """The names ``node`` (a node or a list of them) reads and binds in the scope it sits in.

    A name bound inside a nested function or comprehension stays there.
    """
    reads: set[str] = set()
    binds: set[str] = set()

    def visit(node: ast.AST, local: frozenset) -> None:
        if isinstance(node, ast.Name):
            if node.id not in local:
                (reads if isinstance(node.ctx, ast.Load) else binds).add(node.id)
            return
        if isinstance(node, _SCOPES):
            inner = set(local)
            for child in ast.walk(node):
                if isinstance(child, ast.arg):
                    inner.add(child.arg)
                elif isinstance(child, ast.Name) and not isinstance(child.ctx, ast.Load):
                    inner.add(child.id)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                binds.add(node.name)
            local = frozenset(inner)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            reads.add(node.target.id)
        for child in ast.iter_child_nodes(node):
            visit(child, local)

    for item in node if isinstance(node, list) else [node]:
        visit(item, frozenset())
    return reads, binds


class Carried(Exception):
    """A loop body reads a name before the iteration has bound it."""


def _flow(statements: list, definite: set, every: set) -> set:
    """Walk ``statements`` in order; return the names bound for certain after them.

    Raises `Carried` when one reads a name the loop binds (``every``) at a point
    where this iteration may not have bound it yet: the value would be the
    previous iteration's.
    """

    def need(node: Any) -> None:
        if (_names(node)[0] & every) - definite:
            raise Carried()

    for statement in statements:
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            need(statement.iter)
            _flow(statement.body, definite | _names(statement.target)[1], every)
            _flow(statement.orelse, set(definite), every)
        elif isinstance(statement, ast.While):
            need(statement.test)
            _flow(statement.body, set(definite), every)
            _flow(statement.orelse, set(definite), every)
        elif isinstance(statement, ast.If):
            need(statement.test)
            definite = _flow(statement.body, set(definite), every) & _flow(statement.orelse, set(definite), every)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                need(item.context_expr)
                if item.optional_vars is not None:
                    definite = definite | _names(item.optional_vars)[1]
            definite = _flow(statement.body, set(definite), every)
        elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            _flow(statement.body, set(definite), every)
            for handler in statement.handlers:
                _flow(handler.body, set(definite), every)
            _flow(statement.orelse, set(definite), every)
            definite = _flow(statement.finalbody, set(definite), every)
        else:
            reads, binds = _names(statement)
            if (reads & every) - definite:
                raise Carried()
            definite = definite | binds
    return definite


def _is_trace(statement: ast.stmt) -> bool:
    """Whether ``statement`` is ``with <something>.trace(...)`` run in this process."""
    if not isinstance(statement, ast.With) or len(statement.items) != 1:
        return False
    call = statement.items[0].context_expr
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "trace"
        and not any(keyword.arg in ("remote", "backend", None) for keyword in call.keywords)
    )


class Loop:
    """One ``for`` loop of a session body whose iterations can run together.

    Attributes:
        target: Code that binds the loop target from `ITEM`.
        code: The loop body, compiled on its own, with the line numbers it has
            in the session's source.
        before: The names read, and the names written into, by what an
            iteration runs before its block: the statements above the trace and
            the trace's own arguments.
        after: The same for the block and the statements below the trace.
        bound: Every name the body binds.
    """

    def __init__(self, node: ast.For, filename: str, name: str) -> None:
        index = next(i for i, statement in enumerate(node.body) if _is_trace(statement))
        trace = node.body[index]
        above, below = node.body[:index], node.body[index + 1 :]
        self.bound = _names([node.target, *node.body])[1]

        def uses(statements: list) -> tuple[set, set]:
            found = fusion.Uses(ast.Module(body=statements, type_ignores=[]))
            return _names(statements)[0], found.written | found.mutated | found.stored

        self.before = uses([*above, ast.Expr(trace.items[0].context_expr)])
        self.block = uses(trace.body)
        self.below = uses(below)

        assign = ast.Module(
            body=[ast.Assign(targets=[node.target], value=ast.Name(id=ITEM, ctx=ast.Load()))], type_ignores=[]
        )
        ast.copy_location(assign.body[0], node)
        ast.fix_missing_locations(assign)
        self.target = builtins.compile(assign, filename, "exec").replace(co_name=name)
        body = ast.Module(body=node.body, type_ignores=[])
        self.code = builtins.compile(body, filename, "exec").replace(co_name=name)

    @staticmethod
    def fits(node: ast.AST) -> bool:
        """Whether the source of ``node`` shows a loop whose iterations are independent."""
        if not isinstance(node, ast.For) or node.orelse:
            return False
        traces = [statement for statement in node.body if _is_trace(statement)]
        if len(traces) != 1:
            return False
        for statement in node.body:
            if statement is traces[0]:
                continue
            if any(isinstance(inner, _REFUSED) for inner in ast.walk(statement)):
                return False
        try:
            _flow(node.body, _names(node.target)[1], _names([node.target, *node.body])[1])
        except Carried:
            return False
        return True

    def independent(self, scope: Scope) -> bool:
        """Whether running what is above every trace first changes nothing.

        Above the trace, iteration ``i + 1`` runs before the block and the rest
        of iteration ``i``. So neither side may write into what the other reads
        or writes, and the block may not write into what the statements below
        it use, nor read what they write: those are in order within one
        iteration and out of order across two. Compared by name and, for names
        bound before the loop, by the object they name.
        """

        from .envoy import Envoy

        def held(found: set) -> dict:
            """The names of ``found`` bound before the loop, with what they name."""
            values = {}
            for name in found - self.bound:
                try:
                    values[name] = scope[name]
                except KeyError:
                    pass  # a builtin, or a name nothing has bound yet
            return values

        def clash(writes: set, others: set) -> bool:
            # Writing into a model value (``model.layer.output[:] = 0``) changes
            # the forward it is written in and nothing an iteration keeps.
            written = {name: value for name, value in held(writes).items() if not isinstance(value, Envoy)}
            unbound = (writes - self.bound) - set(held(writes))
            used = held(others)
            return (
                bool(unbound & others)
                or bool(written.keys() & others)
                or bool({id(value) for value in written.values()} & {id(value) for value in used.values()})
            )

        (read_a, write_a), (read_k, write_k), (read_b, write_b) = self.before, self.block, self.below
        return not (
            clash(write_a, read_k | write_k | read_b | write_b)
            or clash(write_k | write_b, read_a)
            or clash(write_k, read_b | write_b)
            or clash(write_b, read_k)
        )


class _Rewriter(ast.NodeTransformer):
    """Replaces each loop that `Loop.fits` with a call of the session's `Driver`."""

    def __init__(self, filename: str, name: str) -> None:
        self.filename = filename
        self.name = name
        self.loops: list[Loop] = []

    def skip(self, node: ast.AST) -> ast.AST:
        # A function's names are not in the session's scope, and a `with` body
        # may be a block that is compiled from its own source.
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = skip
    visit_With = visit_AsyncWith = skip

    def visit_For(self, node: ast.For) -> ast.AST:
        if not Loop.fits(node):
            return self.generic_visit(node)
        self.loops.append(Loop(node, self.filename, self.name))
        call = ast.Expr(
            ast.Call(
                func=ast.Name(id=DRIVER, ctx=ast.Load()),
                args=[ast.Constant(len(self.loops) - 1), node.iter],
                keywords=[],
            )
        )
        return ast.copy_location(call, node)


_REWRITES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def rewrite(code: CodeType, statements: list) -> Optional[tuple]:
    """A session body with its independent loops handed to a `Driver`.

    Returns ``(code, loops)``, or ``None`` when the body has no such loop.
    ``statements`` is the body's source, parsed; ``code`` what it compiled to.
    """
    if code in _REWRITES:
        return _REWRITES[code]
    rewriter = _Rewriter(code.co_filename, code.co_name)
    # Copied: the nodes belong to a cache of parsed blocks.
    module = rewriter.visit(ast.Module(body=copy.deepcopy(statements), type_ignores=[]))
    result = None
    if rewriter.loops:
        ast.fix_missing_locations(module)
        compiled = builtins.compile(module, code.co_filename, "exec").replace(co_name=code.co_name)
        result = (compiled, rewriter.loops)
    _REWRITES[code] = result
    return result


class Iteration(greenlet):
    """One iteration of a loop, run until its trace is about to execute.

    Attributes:
        loop: The loop it is an iteration of.
        scope: Its names: a copy of the session's, which it binds into.
        tracer: Its trace, once it has parked on it.
    """

    def __init__(self, loop: Loop, scope: Scope, item: Any) -> None:
        super().__init__(run=self.body)
        self.loop = loop
        self.scope = scope
        self.item = item
        self.tracer: Any = None

    def body(self) -> None:
        once(self.loop, self.scope, self.item)


def once(loop: Loop, scope: Scope, item: Any) -> None:
    """Run one iteration of ``loop`` over ``item`` against ``scope``."""
    dict.__setitem__(scope, ITEM, item)
    try:
        exec(loop.target, scope)
    finally:
        dict.__delitem__(scope, ITEM)
    exec(loop.code, scope)


def park(tracer: Any) -> bool:
    """Hand a trace to the loop it is an iteration of, and wait for the loop's word.

    Returns ``True`` when the loop ran the trace's block with the others, and
    ``False`` when the trace is to run itself: there is no loop, or the loop
    sent it back.
    """
    iteration = getcurrent()
    if (
        not isinstance(iteration, Iteration)
        or iteration.tracer is not None
        or tracer.info.frame.f_code is not iteration.loop.code
    ):
        return False
    iteration.tracer = tracer
    return iteration.parent.switch(tracer) is DONE


def signature(tracer: Any) -> Optional[tuple]:
    """What two traces must share for one forward to run both, or ``None`` for a trace that runs alone.

    ``(key, padding)``. The key is the model, the method, the block, and the
    shape of every tensor of the input as the model prepares it, leaving out
    the number of tokens when the model says how it pads (`Envoy._padding`,
    returned as ``padding``): inputs that differ only there share a forward,
    the shorter ones padded. A prompt still in text has no known length where
    the model's tokenizer is in another process, and runs alone there.
    """
    envoy = tracer.envoy
    if type(tracer) is not InterleavingTracer or not envoy._batch_size(*tracer.args, **tracer.kwargs):
        return None
    try:
        prepared = envoy._batch([(tracer.args, tracer.kwargs)], tracer.fn)
        padding = envoy._padding(*prepared)
    except Exception:
        prepared, padding = (tracer.args, tracer.kwargs), None
    tokens = None if padding is None else padding[0]

    def shape(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            sizes = tuple(value.shape)
            if tokens is not None and len(sizes) > 1 and sizes[1] == tokens:
                sizes = (sizes[0], None, *sizes[2:])
            return (sizes, value.dtype)
        if isinstance(value, str):
            raise ValueError("text of unknown length")
        if isinstance(value, (list, tuple)):
            return tuple(shape(item) for item in value)
        if hasattr(value, "items"):
            return tuple((key, shape(item)) for key, item in value.items())
        return repr(value)

    try:
        # A bound method equals another of the same object and function.
        return (id(envoy), tracer.fn, tracer.info.code, shape(prepared)), padding
    except ValueError:
        return None


_SIZES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _sizes(module: Any) -> frozenset:
    """Every dimension of every parameter and buffer of ``module``: the lengths a padded input must not have."""
    known = _SIZES.get(module)
    if known is None:
        known = _SIZES[module] = frozenset(
            size for tensor in [*module.parameters(), *module.buffers()] for size in tensor.shape
        )
    return known


def _outside(tracer: Any) -> Optional[bool]:
    """What a trace's block writes into besides its own names and the model.

    ``False``: nothing. ``True``: lists or dicts made outside the block, one
    entry per run of the block. ``None``: something the iterations cannot share
    a forward over (a tensor or other object changed in place, a list given
    several entries per run, a name in `_ALONE`).
    """
    from .envoy import Envoy

    if tracer.node is None or fusion.names(tracer.info.code) & _ALONE:
        return None
    uses = fusion._USES.get(tracer.info.code)
    if uses is None:
        uses = fusion._USES[tracer.info.code] = fusion.Uses(tracer.node)
    scope = tracer.info.frame.f_locals
    found = False
    for name in uses.written | uses.mutated | uses.stored:
        if name in uses.bound:
            continue
        try:
            value = scope[name]
        except KeyError:
            continue
        if isinstance(value, Envoy):
            continue
        if not isinstance(value, (list, dict)) or name in uses.repeated or name in uses.mutated:
            return None
        found = True
    return found


def merge(tracers: list, fuse: bool, paddings: list) -> bool:
    """Run the blocks of ``tracers`` as the invokes of one trace; say whether that worked.

    Each block's results are pushed to its own iteration. On any failure the
    containers the blocks can reach are put back and nothing is pushed.

    ``paddings`` holds each trace's ``(tokens, side)`` (`signature`). When the
    traces differ in length the model pads the shorter inputs, and each block
    is served its values without the padding (`Span`).
    """
    lead = tracers[0]
    envoy = lead.envoy
    interleaver = envoy.interleaver
    glbls = lead.info.frame.f_locals.glbls
    padded = None
    if len({padding for padding in paddings}) > 1:
        padded = max(tokens for tokens, _ in paddings)
        # A value's token dimensions are told from its others by their length,
        # so that length cannot be one the model's own dimensions have.
        if padded in _sizes(envoy._module) or envoy._batcher_class is not Batcher:
            return False
    for fused in (True, False) if fuse else (False,):
        batcher = envoy._batcher_class(envoy, {}) if padded is None else PaddedBatcher(envoy, {})
        shared: dict = {}
        mediators = []
        snapshots: list = []
        attempt = None
        try:
            for tracer in tracers:
                # One tracer for every block: the one that runs them.
                lcls = {
                    name: lead if value is tracer else value for name, value in tracer.info.frame.f_locals.items()
                }
                mediator = Mediator(tracer.info.code, glbls, lcls, node=tracer.node, shared=shared)
                mediator.batch_group = batcher.add(*tracer.args, **tracer.kwargs)
                mediators.append(mediator)
            if padded is not None:
                for mediator, (tokens, side) in zip(mediators, paddings):
                    mediator.batch_group = batcher.span(mediator.batch_group, tokens, side)
            containers = fusion._containers(mediators)
            if containers is None:
                return False
            snapshots = [(c, list(c) if isinstance(c, list) else dict(c)) for c in containers]
            planned = mediators
            if fused:
                attempt = fusion.plan(mediators, batcher, envoy.device, interleaver.copies)
                if attempt is None:
                    continue
                planned = attempt.mediators
            interleaver.mediators = list(planned)
            envoy.interleave(lead.fn, batcher=batcher)
            writes: list = []
            for mediator in planned:
                if isinstance(mediator, fusion.FusedMediator):
                    writes.extend(mediator.member_writes())
                else:
                    writes.append(mediator.writes())
        except (GreenletExit, KeyboardInterrupt):
            raise
        except Exception as exception:
            fusion.Attempt(mediators, [], snapshots).rollback()
            if attempt is not None and attempt.failed(exception):
                attempt.refuse()
            continue
        finally:
            interleaver.cancel()
        for tracer, own in zip(tracers, writes):
            push_result(tracer.info.frame, own)
        return True
    return False


class Driver:
    """Runs the loops of one session body that `rewrite` handed over.

    Attributes:
        scope: The session's names.
        loops: Its loops, by the index the rewritten body calls them with.
        limit: The most iterations collected before their traces run.
    """

    def __init__(self, scope: Scope, loops: list, limit: int) -> None:
        self.scope = scope
        self.loops = loops
        self.limit = limit

    def __call__(self, index: int, iterable: Any) -> None:
        loop = self.loops[index]
        if not (self.limit > 1 and type(iterable) in _SEQUENCES and loop.independent(self.scope)):
            for item in iterable:
                once(loop, self.scope, item)
            return
        items = list(iterable)
        start = 0
        while len(items) - start > 1:
            together = self.chunk(loop, items[start : start + self.limit])
            start += self.limit
            if not together:
                break
        for item in items[start:]:
            once(loop, self.scope, item)

    def chunk(self, loop: Loop, items: list) -> bool:
        """Run ``items``' iterations: every one up to its trace, the traces together, then the rest in order.

        Returns ``False`` when the loop's trace does not come back here to be
        run (it has a backend of its own): the items are done, and the rest of
        the loop is to run one iteration after another.
        """
        iterations: list[Iteration] = []
        finished = 0
        try:
            failure = None
            for position, item in enumerate(items):
                iteration = Iteration(loop, self.scope.copy(), item)
                try:
                    parked = iteration.switch() is not None
                except Exception as exception:
                    # What came before this iteration's trace raised. The ones
                    # before it run to their ends first, as they would have.
                    failure = exception
                    break
                if not parked:
                    if iterations:
                        raise RuntimeError(
                            "An iteration of a session loop ended without reaching its trace, "
                            "after earlier ones had. Set CONFIG.APP.FUSE to False for this session."
                        )
                    for name, value in iteration.scope.writes().items():
                        self.scope[name] = value
                    for rest in items[position + 1 :]:
                        once(loop, self.scope, rest)
                    return False
                iterations.append(iteration)

            tracers = [iteration.tracer for iteration in iterations]
            ran = [False] * len(iterations)
            if failure is None:
                outside = _outside(tracers[0])
                if outside is not None:
                    keys = [signature(tracer) for tracer in tracers]
                    for group in self.groups(keys, ordered=outside):
                        if outside:
                            # The blocks write into lists the session holds: run
                            # the traces and finish the iterations in order.
                            for position in range(finished, group[0]):
                                self.finish(iterations[position], ran[position])
                            finished = max(finished, group[0])
                        if len(group) > 1 and merge(
                            [tracers[position] for position in group], True, [keys[position][1] for position in group]
                        ):
                            for position in group:
                                ran[position] = True
            for position in range(finished, len(iterations)):
                finished = position + 1
                self.finish(iterations[position], ran[position])
            if failure is not None:
                raise failure
            return True
        finally:
            for iteration in iterations[finished:]:
                if not iteration.dead:
                    iteration.throw(GreenletExit)

    @staticmethod
    def groups(keys: list, ordered: bool) -> list:
        """Positions of traces that can share a forward, from the `signature` of each.

        Adjacent ones only when ``ordered``. Otherwise each group is put in
        order of length, so that traces of one length are neighbours in the
        batch and their blocks can run as one worker.
        """
        found: list[list] = []
        index: dict[Any, list] = {}
        previous = None
        for position, key in enumerate(keys):
            if key is None:
                found.append([position])
                previous = None
            elif ordered:
                if key[0] == previous:
                    found[-1].append(position)
                else:
                    found.append([position])
                previous = key[0]
            elif key[0] in index:
                index[key[0]].append(position)
            else:
                index[key[0]] = [position]
                found.append(index[key[0]])
        if not ordered:
            for group in found:
                if len(group) > 1 and keys[group[0]][1] is not None:
                    group.sort(key=lambda position: keys[position][1][0])
        return found

    def finish(self, iteration: Iteration, ran: bool) -> None:
        """Resume an iteration past its trace, to its end, and write what it bound to the session."""
        iteration.switch(DONE if ran else ALONE)
        for name, value in iteration.scope.writes().items():
            self.scope[name] = value


class Session(Tracer):
    """The tracer behind ``with model.session():``.

    A plain `Tracer` runs the body as Python, its traces as it reaches them.
    With ``CONFIG.APP.FUSE`` set where the session was written, the body's
    independent loops of traces are run by a `Driver` instead.

    Attributes:
        fuse: The switch as set where the session was written; pickled with
            the tracer, so a remote session carries it.
        limit: ``CONFIG.APP.FUSE_BATCH`` from the same place.
    """

    def __init__(self, backend: Any = None) -> None:
        super().__init__(backend=backend)
        from ..schema.config import CONFIG

        self.fuse = CONFIG.APP.FUSE
        self.limit = CONFIG.APP.FUSE_BATCH

    def execute(self, code: CodeType) -> None:
        from ..schema.config import CONFIG

        if not (self.fuse or CONFIG.APP.FUSE):
            return super().execute(code)
        requests.depth += 1
        try:
            self.together(code)
        finally:
            requests.depth -= 1

    def together(self, code: CodeType) -> None:
        """Run the body with its independent loops handed to a `Driver`."""
        frame = self.info.frame
        if self.node is not None:
            statements = self.node.body
        else:
            # Rebuilt from a request: the body is the source registered for it.
            import linecache

            statements = ast.parse("".join(linecache.getlines(frame.f_code.co_filename))).body
        rewritten = rewrite(code, statements)
        if rewritten is None:
            return super().execute(code)
        code, loops = rewritten
        scope = Scope(dict(frame.f_locals), {}, frame.f_globals)
        dict.__setitem__(scope, DRIVER, Driver(scope, loops, self.limit))
        try:
            exec(code, scope)
        finally:
            dict.__delitem__(scope, DRIVER)
        push_result(frame, scope)
