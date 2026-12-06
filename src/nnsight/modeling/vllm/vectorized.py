"""A block written for one request, in a fixed form that runs once per step for every request.

``model.edit(vectorized=True)`` installs a block that reads as an ordinary
single-request edit and runs as a batched one (see ``batched``): one worker
per engine step over every request running the edit, whatever step of its own
generation each is at. The form is fixed, and a block outside it is refused
(`NotVectorizable`) the first time it runs; the same block without
``vectorized=True`` runs once per request and accepts any Python.

What the block holds stands for one request's value and is one tensor for all:

* `Tokens`: every request's rows of the step back to back, ``[T, ...]``,
  where one request has ``[n_i, ...]``. Requests have different ``n_i``;
  nothing is padded or grouped by length.
* `Requests`: one entry per request, ``[G, ...]``, where one request has
  ``[...]``.

The calls a block may make, and how each runs once for the group:

* On `Requests` alone, any call ``torch.vmap`` has a rule for.
* On `Tokens`, a call that treats each row alone, run on the flat rows as it
  is: one PyTorch tags ``pointwise``; a dtype or device conversion; a
  reduction over dimensions other than the tokens'; ``x @ constant``;
  ``softmax`` along another dimension; ``torch.cat`` along another dimension;
  a view that keeps each row in place (``unsqueeze(-1)``).
* ``x[0]``, ``x[-1]``, ``x[:1]``, ``x[-1:]`` on `Tokens`: the first or last
  token of each request, a `Requests`. Every request has one, so the result
  has the same shape for all. No other position is accepted.
* ``sum``/``mean``/``amax``/``amin`` over the tokens: one segment reduction,
  a `Requests`.
* A call of a module declared token-wise (see ``coalesce.tokenwise``).

What the form leaves out, because it has no one answer for the group:

* A Python branch on a request's value (``if x:``, ``float(x)``, ``.item()``).
  A choice per request is written ``torch.where(condition, a, b)``.
* Python state kept from one step to the next. The block runs afresh each
  step: only a saved list, which each request collects, lives across steps.
  The step number is a value per request, usable in arithmetic and
  ``torch.where``.

A block of these calls is straight-line code, so one run visits every call
any run will, and each value in it is computed from its own request's values
alone. ``Registration.check`` uses the first: when the edit is installed it
runs the block on the engine for three short prompts of different lengths, and
a block outside the form is refused there, before any request of the user's.
The edit is then installed without ``vectorized=True`` (``Registration._fall_back``).

A value leaves the block at three places, each of which turns it back into
tensors or per-request parts: what the block parks on (`VectorMediator._lower`),
the export store (`exported`), and the saves a step delivers (`split`). A
module value that is not one row per token is refused where it is read
(`VectorMediator._lift`), and ``tracer.cache`` is refused.
"""

from __future__ import annotations

import functools
import math
import operator
from typing import Any, Callable, Iterator, Optional

import torch
from greenlet import getcurrent
from torch import vmap

from ...intervention.interleaver import Call, Event, Pending
from ...intervention.iterator import Iterations
from ...tracing.tracer import Tracer
from ...tracing.tracer import save as mark_saved
from .batched import GroupMediator


class NotVectorizable(TypeError):
    """The block is outside the fixed form of a vectorized edit (see the module docstring)."""


def _refused(what: str) -> NotVectorizable:
    return NotVectorizable(f"{what}; a vectorized edit does not accept it. Run this edit without vectorized=True, once per request.")


class NeedsWholePrompt(NotVectorizable):
    """The block is in the fixed form, and needs a request's whole prompt in one step.

    Raised only on an engine that may run a prompt in pieces, for an edit not
    yet marked to get whole prompts. The install check answers it by marking
    the edit (`Registration.check`), after which its requests skip the prefix
    cache and are not split (see ``..scheduler``).
    """


def _pieces(what: str) -> NotVectorizable:
    """A refusal that holds only for an edit whose prompts may run in pieces."""
    return NeedsWholePrompt(
        f"{what}, on an engine with chunked prefill or prefix caching: a prompt may pass a layer in pieces, "
        "and a vectorized edit there has each token alone and the last prompt token. "
        "This edit needs whole prompts: install it with model.edit(vectorized=True, cache=False)."
    )


# Operator methods under the names PyTorch tags.
_OPERATORS = {
    "__add__": "add", "__radd__": "add", "__iadd__": "add_",
    "__sub__": "sub", "__rsub__": "sub", "__isub__": "sub_",
    "__mul__": "mul", "__rmul__": "mul", "__imul__": "mul_",
    "__truediv__": "div", "__rtruediv__": "div", "__itruediv__": "div_",
    "__pow__": "pow", "__neg__": "neg", "__abs__": "abs",
    "__gt__": "gt", "__lt__": "lt", "__ge__": "ge", "__le__": "le", "__eq__": "eq", "__ne__": "ne",
    "__and__": "bitwise_and", "__or__": "bitwise_or", "__invert__": "bitwise_not",
    "__matmul__": "matmul",
}
# Calls that change how each element is stored and nothing else.
_CONVERSIONS = {"to", "type", "float", "double", "half", "bfloat16", "int", "long", "bool", "cpu", "cuda", "clone", "detach", "contiguous"}
# Reductions over the token axis that have a segment form.
_SEGMENT = {"sum", "mean", "amax", "amin"}
# Calls over one dimension that treat each row alone when that dimension is not the tokens'.
_ALONG = {"softmax", "log_softmax"}


@functools.cache
def _tokenwise() -> Callable[[Call], bool]:
    from .coalesce import tokenwise

    return tokenwise()


def _is_sampled_provider(provider: Optional[str], interleaver: Any) -> bool:
    """Whether ``provider`` is one of the sampler's per-request locations (`<root>.logits`, `<root>.samples`).

    Needed in addition to `self.batch_group is self.rows` for two paths where
    `Requests.unflatten()` has not run: (1) a swap on `model.logits` /
    `model.samples` before sampling, and (2) non-last PP stages receiving or
    replacing `model.logits` / `model.samples` via `PPInterleaver`.
    """
    if not provider:
        return False
    root_ref = getattr(interleaver, "root", None)
    root = root_ref() if callable(root_ref) else None
    prefix = f"{root.path}." if root is not None and getattr(root, "path", None) else "model."
    return provider.startswith(prefix) and provider[len(prefix) :] in ("logits", "samples")


@functools.cache
def _tagged(tag: torch.Tag) -> frozenset:
    """The operator names PyTorch tags with ``tag`` on any overload."""
    aten = torch.ops.aten
    return frozenset(
        name
        for name in dir(aten)
        if hasattr(packet := getattr(aten, name), "overloads") and any(tag in getattr(packet, overload).tags for overload in packet.overloads())
    )


@functools.cache
def _attribute(name: str) -> Callable:
    """Reading a tensor's attribute ``name`` (``.T``), as one function per name."""
    read = lambda tensor: getattr(tensor, name)
    read.__name__ = name
    return read


def _operation(name: str) -> Callable:
    """The operator ``name`` (``__radd__``) as a function of its operands."""
    stem = name.strip("_")
    if stem.startswith("r"):  # reflected (none of the forward names here starts with r): the operands the other way round
        function = getattr(operator, f"__{stem[1:]}__")
        run = lambda value, other: function(other, value)
    else:
        function = getattr(operator, f"__{stem}__")
        run = lambda *operands: function(*operands)
    run.__name__ = name
    return run


def _map(value: Any, fn: Callable[["Value"], Any]) -> Any:
    """``value`` with every `Value` in it replaced by ``fn`` of it."""
    if isinstance(value, Value):
        return fn(value)
    if isinstance(value, _StepItems):
        raise _refused("Reading a saved list back inside the block (it holds only this step's items; each request collects its own)")
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_map(item, fn) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_map(item, fn) for item in value)
    if isinstance(value, dict):
        return {key: _map(item, fn) for key, item in value.items()}
    return value


def _tensors(value: Any) -> list:
    """Every tensor in a nest of lists, tuples and dicts."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in _tensors(item)]
    return []


def _values(value: Any) -> list:
    found: list = []
    _map(value, found.append)
    return found


def _over(mask: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """A tensor along ``tensor``'s first dimension, shaped to broadcast over the rest."""
    return mask.view(-1, *[1] * (tensor.dim() - 1))


class Value:
    """A value every request of the group has, held as one tensor (see the module docstring).

    Attributes:
        physical: The tensor holding every request's value.
        batch: The step's `BatchContext`.
    """

    def __init__(self, physical: Optional[torch.Tensor], batch: Any) -> None:
        self._held = physical
        self.batch = batch
        # A `Requests` that is a selection of the model's rows (``x[-1:]``) is
        # a view for one request and a gather here: it is read again on each
        # use (``_read``) and an in-place call on it is written back
        # (``_write``). One with ``_read`` alone is a view of a selection.
        self._read: Optional[Callable[[], torch.Tensor]] = None
        self._write: Optional[Callable[[torch.Tensor], None]] = None
        self.origin: Optional[tuple] = None  # ``(rows, index)`` of a selection, for `Tokens.__setitem__`

    @property
    def physical(self) -> torch.Tensor:
        return self._held if self._read is None else self._read()

    dtype = property(lambda self: self.physical.dtype)
    device = property(lambda self: self.physical.device)

    @classmethod
    def __torch_function__(cls, func: Callable, types: Any, args: tuple = (), kwargs: Optional[dict] = None) -> Any:
        return apply(func, args, kwargs or {})

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)  # Python's own protocols (copying, pickling) are not tensor calls
        member = getattr(torch.Tensor, name)  # AttributeError for a name a tensor does not have
        if callable(member):
            return lambda *args, **kwargs: apply(member, (self, *args), kwargs)
        return apply(_attribute(name), (self,), {})

    def save(self) -> "Value":
        """Send each request its own part of this value (see `split`)."""
        return mark_saved(self)

    def _refuse(self, *args: Any) -> Any:
        raise _refused("A Python value of a request's data (`if x:`, `float(x)`, a loop over it); write a choice per request as torch.where(condition, a, b)")

    __bool__ = __int__ = __float__ = __index__ = __iter__ = _refuse


for _name in (*_OPERATORS, "__rmatmul__"):
    def _operator(self: Value, *args: Any, _run: Callable = _operation(_name)) -> Any:
        return apply(_run, (self, *args), {})
    setattr(Value, _name, _operator)


class Requests(Value):
    """One entry per request: ``physical`` is ``[G, *shape]`` and one request has ``shape``."""

    shape = property(lambda self: self.physical.shape[1:])
    ndim = property(lambda self: self.physical.dim() - 1)
    #: Whether the value was computed from the request's tokens (its last
    #: token, a module's rows), as every `Requests` but the step number is.
    #: When a prompt runs in pieces, such a value is the request's only on
    #: the piece that holds its last prompt token (see `_pieces`).
    from_tokens = True

    def __len__(self) -> int:
        return self.shape[0]

    def size(self, dim: Optional[int] = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def dim(self) -> int:
        return self.ndim

    def __getitem__(self, index: Any) -> "Requests":
        return _each(lambda tensor: tensor[index], "getitem", (self,), {})

    def __setitem__(self, index: Any, value: Any) -> None:
        def assign(tensor: torch.Tensor, value: Any) -> torch.Tensor:
            tensor[index] = value
            return tensor

        _each(assign, "setitem_", (self, value), {})

    def item(self) -> "Requests":
        """The one element each request has, still one per request: it compares, and has no Python value."""
        if math.prod(self.shape) != 1:
            raise RuntimeError(f"a Tensor with {math.prod(self.shape)} elements cannot be converted to Scalar")
        return Requests(self.physical.reshape(len(self.physical)), self.batch)


class Tokens(Value):
    """Every request's rows of the step back to back: ``physical`` is ``[T, *shape]`` and one request has ``[n_i, *shape]``."""

    ndim = property(lambda self: self.physical.dim())

    def dim(self) -> int:
        return self.ndim

    @property
    def shape(self) -> tuple:
        """One request's shape. Its first entry, the request's number of tokens, is a value per request."""
        if self.batch.pieces:
            raise _pieces("The number of a request's tokens (`.shape`)")
        lengths = torch.tensor([length for _, length in self.batch.spans], device=self.physical.device)
        return (Requests(lengths, self.batch), *self.physical.shape[1:])

    def size(self, dim: Optional[int] = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def __len__(self) -> int:
        raise _refused("len() of a request's tokens (requests have different numbers; `.shape[0]` is a value per request)")

    def _positions(self, first: Any) -> torch.Tensor:
        """Where each request's first or last token is in the group's rows: ``[G]`` for ``0``/``-1``, ``[G, 1]`` for ``[:1]``/``[-1:]``."""
        if first in (0, -1) and not isinstance(first, bool):
            last, keep = first == -1, False
        elif isinstance(first, slice) and (first.start, first.stop, first.step) in ((-1, None, None), (None, 1, None), (0, 1, None)):
            last, keep = first.start == -1, True
        else:
            raise _refused(
                "A position among a request's tokens other than the first or the last (`x[0]`, `x[-1]`, `x[:1]`, `x[-1:]`): "
                "requests have different numbers of tokens, so any other is a different number of rows, or none, for some"
            )
        if not last and self.batch.pieces:
            raise _pieces("A request's first token (`x[0]`, `x[:1]`)")
        rows = self.batch.ends if last else self.batch.ends - torch.tensor([length - 1 for _, length in self.batch.spans], device=self.batch.ends.device)
        return rows[:, None] if keep else rows

    def _put(self, rows: torch.Tensor, where: tuple, new: Any, each: bool) -> None:
        """Write ``new`` to one token of each request (``where``), for the requests whose last prompt token this step holds.

        On a piece that stops short of a prompt's end, the row at the end of
        the piece is not the request's last token, and is left as it is.
        ``each`` says ``new`` has an entry per request.
        """
        final = self.batch.final
        if all(final):
            rows[where] = new
            return
        keep = torch.tensor(final, device=rows.device)
        rows[(where[0][keep], *where[1:])] = new[keep] if each else new

    def __getitem__(self, index: Any) -> Value:
        first, rest = (index[0], index[1:]) if isinstance(index, tuple) else (index, ())
        if _values(index):
            raise _refused("Indexing a request's tokens with a value computed from them")
        if _all_tokens(first):
            return Tokens(self.physical[index], self.batch)
        rows, where = self.physical, (self._positions(first), *rest)
        selected = Requests(None, self.batch)
        selected._read, selected._write = (lambda: rows[where]), (lambda new: self._put(rows, where, new, each=True))
        selected.origin = (rows, repr(index))
        return selected

    def __setitem__(self, index: Any, value: Any) -> None:
        first, rest = (index[0], index[1:]) if isinstance(index, tuple) else (index, ())
        if _values(index):
            raise _refused("Indexing a request's tokens with a value computed from them")
        if isinstance(value, Requests) and value.origin is not None and value.origin[0] is self.physical and value.origin[1] == repr(index):
            return  # ``x[-1:] += y`` stores back the selection it already wrote through
        if _all_tokens(first):
            target = self.physical[index]
            if isinstance(value, Tokens) and value.physical.data_ptr() == target.data_ptr() and value.physical.shape == target.shape:
                return  # ``x[:] += y`` stores back what it wrote in place
            self.physical[index] = _rows(value, target.dim(), self.batch)
            return
        if isinstance(value, Tokens):
            raise _refused("Storing a value per token into one token of each request")
        each = isinstance(value, Requests)
        self._put(self.physical, (self._positions(first), *rest), value.physical if each else value, each)


def _all_tokens(first: Any) -> bool:
    """Whether an index's first component leaves the token axis whole."""
    return first is Ellipsis or (isinstance(first, slice) and first == slice(None))


def _rows(value: Any, rank: int, batch: Any) -> Any:
    """``value`` as an operand of a call on the flat rows of a `Tokens` of ``rank`` dimensions.

    One request lines operands up from the last dimension and the flat rows
    from the first, which agree only in these cases: a `Tokens` of the same
    rank; a `Requests`, repeated to each request's rows, when it has no
    dimension to meet the tokens' or a single entry along it; a constant
    under the same condition.
    """
    if isinstance(value, Tokens):
        if value.physical.dim() != rank:
            raise _refused("Combining per-token values of different numbers of dimensions (one request would line them up from the last dimension)")
        return value.physical
    if isinstance(value, Requests):
        if batch.pieces and value.from_tokens:
            # The tokens of an earlier piece have left the layer before the
            # value exists, and on an earlier piece it is not yet the request's.
            raise _pieces("Combining a request's tokens with a value computed from its last token or from a module (use a constant measured beforehand)")
        own = value.physical.dim() - 1
        if own > rank or (own == rank and value.physical.shape[1] != 1):
            raise _refused(f"Combining a request's tokens with a per-request value of shape {tuple(value.shape)}, which has a token axis of its own")
        rows = value.physical.index_select(0, batch.token_to_req)
        if own == rank:
            return rows.squeeze(1)
        return rows.view(len(rows), *[1] * (rank - 1 - own), *rows.shape[1:])
    if isinstance(value, torch.Tensor) and (value.dim() > rank or (value.dim() == rank and value.shape[0] != 1)):
        raise _refused(f"Combining a request's tokens with a constant of shape {tuple(value.shape)}, which has a token axis of its own")
    return value


def _aligned(value: Any, rows: int) -> bool:
    """Whether every tensor in ``value`` has ``rows`` entries along dim 0."""
    if isinstance(value, torch.Tensor):
        return value.dim() > 0 and value.shape[0] == rows
    if isinstance(value, (list, tuple)):
        return all(_aligned(item, rows) for item in value)
    return False


def _wrap(value: Any, batch: Any, rows: int, kind: type) -> Any:
    """``value`` with the tensors that have ``rows`` entries along dim 0 made ``kind``."""
    if isinstance(value, torch.Tensor):
        return kind(value, batch) if value.dim() and value.shape[0] == rows else value
    if isinstance(value, (list, tuple)):
        made = [_wrap(item, batch, rows, kind) for item in value]
        return type(value)(*made) if hasattr(value, "_fields") else type(value)(made)
    if isinstance(value, dict):
        return {key: _wrap(item, batch, rows, kind) for key, item in value.items()}
    return value


def apply(func: Callable, args: tuple, kwargs: dict) -> Any:
    """``func(*args, **kwargs)`` once, for every request, by the rule for that call (see the module docstring)."""
    name = getattr(func, "__name__", "")
    name = _OPERATORS.get(name, name)
    found = _values((args, kwargs))
    batch = found[0].batch
    if not any(isinstance(value, Tokens) for value in found):
        return _each(func, name, args, kwargs)
    alone = bool(args) and isinstance(args[0], Tokens) and len(found) == 1
    rank = args[0].physical.dim() if alone else None
    # A name with a reducing overload too (``max``) is taken as the reduction.
    pointwise = name in _tagged(torch.Tag.pointwise) and name not in _tagged(torch.Tag.reduction)
    if (
        pointwise
        or name in _CONVERSIONS
        # A product with a vector or matrix constant on the right contracts each row's last dimension.
        or (name in ("matmul", "linear") and alone and rank > 1 and len(args) > 1 and isinstance(args[1], torch.Tensor) and args[1].dim() <= 2)
        # Normalizing along a dimension other than the tokens' treats each row alone.
        or (name in _ALONG and alone and kwargs.get("dim", args[1] if len(args) > 1 else None) not in (None, 0, -rank))
        # A reduction that gives one entry for each row did not reduce over the rows.
        or (name in _tagged(torch.Tag.reduction) and alone and _keeps_tokens(func, args, kwargs))
    ):
        return _flat(func, name, args, kwargs, batch, check=pointwise)
    if name in _tagged(torch.Tag.reduction) and alone:
        reduced = _segment(name, args, kwargs, batch)
        if reduced is not None:
            return reduced
    if name in ("cat", "concat", "concatenate") and all(isinstance(value, Tokens) for value in found):
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
        ranks = {value.physical.dim() for value in found}
        if len(ranks) == 1 and dim not in (0, -ranks.pop()):  # side by side along another dimension
            return Tokens(torch.cat([value.physical for value in args[0]], dim=dim), batch)
    if alone and not _inplace(name) and _keeps_tokens(func, args, kwargs):
        # Maybe a view of the rows that leaves the token axis alone
        # (``unsqueeze(-1)``). Whether it is one is read off the result.
        rows = args[0].physical
        out = func(rows, *args[1:], **kwargs)
        if _row_view(out, rows):
            return Tokens(out, batch)
    raise _refused(f"`{name}` on a request's tokens with these arguments")


def _row_view(out: Any, rows: torch.Tensor) -> bool:
    """Whether ``out`` is a view of ``rows`` whose entry ``i`` lies inside row ``i``, for every ``i``.

    A view computes nothing, so this is a statement about memory: the same
    storage, the same step from one row to the next, and every element of an
    entry within that step of the entry's start.
    """
    if not isinstance(out, torch.Tensor) or out.dim() == 0 or rows.dim() == 0 or out.shape[0] != rows.shape[0]:
        return False
    if out.untyped_storage().data_ptr() != rows.untyped_storage().data_ptr() or not rows.is_contiguous():
        return False
    step = rows.stride(0)
    start = out.storage_offset() - rows.storage_offset()
    reach = sum((size - 1) * stride for size, stride in zip(out.shape[1:], out.stride()[1:]) if size)
    return out.stride(0) == step and min(out.stride()[1:], default=0) >= 0 and 0 <= start and start + reach < step


def _inplace(name: str) -> bool:
    return name.endswith("_") and not name.endswith("__")


def _each(func: Callable, name: str, args: tuple, kwargs: dict) -> Any:
    """A call on `Requests` values: ``torch.vmap`` of it over the requests."""
    found = _values((args, kwargs))
    batch, target = found[0].batch, found[0]
    slots = iter(range(len(found)))
    args, kwargs = _map((args, kwargs), lambda value: _Slot(next(slots)))

    def run(tensors: list) -> Any:
        try:
            return vmap(lambda *given: func(*_fill(args, given), **_fill(kwargs, given)))(*tensors)
        except Exception as error:
            raise _refused(f"`{name}` on per-request values has no batched form ({type(error).__name__}: {str(error)[:120]})") from error

    tensors = [value.physical for value in found]
    if _inplace(name):
        if not isinstance(target, Value) or (target._read is not None and target._write is None):
            raise _refused("An in-place write to a view of a selection of tokens (write the selection itself: `x[-1][:3] += y` as `x[-1, :3] += y`)")
        run(tensors)
        if target._write is not None:
            target._write(tensors[0])
        return target
    out = run(tensors)
    from_tokens = any(value.from_tokens for value in found if isinstance(value, Requests))
    if isinstance(out, torch.Tensor) and any(
        value._read is not None and out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for value, tensor in zip(found, tensors)
    ):  # a view of a selection: read again on each use, as the selection is
        again = Requests(None, batch)
        again._read = lambda: run([value.physical for value in found])
        return again

    def note(value: Value) -> Value:
        value.from_tokens = from_tokens
        return value

    return _map(_wrap(out, batch, len(tensors[0]), Requests), note)


class _Slot:
    def __init__(self, index: int) -> None:
        self.index = index


def _fill(value: Any, given: tuple) -> Any:
    if isinstance(value, _Slot):
        return given[value.index]
    if isinstance(value, (list, tuple)):
        return type(value)(_fill(item, given) for item in value)
    if isinstance(value, dict):
        return {key: _fill(item, given) for key, item in value.items()}
    return value


def _flat(func: Callable, name: str, args: tuple, kwargs: dict, batch: Any, check: bool) -> Any:
    """A call that treats each row alone, run on the flat rows as it is."""
    found = _values((args, kwargs))
    rank = max(value.physical.dim() for value in found if isinstance(value, Tokens))
    total = len(batch.token_to_req)

    def lower(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return type(value)(lower(item) for item in value)
        if isinstance(value, Value) or (check and isinstance(value, torch.Tensor)):
            return _rows(value, rank, batch)
        return value

    lowered = [lower(arg) for arg in args]
    kwargs = {key: lower(value) for key, value in kwargs.items()}
    if _inplace(name):
        if not isinstance(args[0], Tokens):
            raise _refused("Writing a value per token in place into a per-request value")
        func(*lowered, **kwargs)
        return args[0]
    out = func(*lowered, **kwargs)
    if not _aligned(out, total):
        raise _refused(f"`{name}` with these arguments does not give a row for each token")
    return _wrap(out, batch, total, Tokens)


_KEEPS: dict = {}


def _plain(value: Any) -> bool:
    """Whether an argument is a small Python value, one a cache key can hold."""
    if isinstance(value, (tuple, list)):
        return all(_plain(item) for item in value)
    return value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device))


def _keeps_tokens(func: Callable, args: tuple, kwargs: dict) -> bool:
    """Whether this call, of these arguments, gives one entry for each row it is given.

    Tried on zeros with one, two and three rows. This says nothing about how
    an entry is computed: the caller pairs it with a reason the call cannot
    compute across rows. For a reduction, that the first dimension survived,
    so it was not reduced over. For a view, `_row_view` on the result. Once
    per distinct call; a call with a tensor among its other arguments is not
    tried.
    """
    rows = args[0].physical
    if not _plain(args[1:]) or not _plain(list(kwargs.values())):
        return False
    key = (func, repr(args[1:]), repr(sorted(kwargs.items())), rows.shape[1:], rows.dtype)
    if key not in _KEEPS:
        def leading(count: int) -> Any:
            try:
                out = func(rows.new_zeros((count, *rows.shape[1:])), *args[1:], **kwargs)
            except Exception:  # the call does not take a tensor of this size: not one entry for each row
                return None
            return (count,) if _aligned(out, count) else None  # a tensor, or a tuple of them (``max`` along a dimension)

        _KEEPS[key] = all(leading(count) == (count,) for count in (1, 2, 3))
    return _KEEPS[key]


def _segment(name: str, args: tuple, kwargs: dict, batch: Any) -> Optional[Requests]:
    """``sum``/``mean``/``amax``/``amin`` over each request's tokens as one reduction, or ``None`` when this call is not one."""
    rows = args[0].physical
    dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
    if name not in _SEGMENT or len(args) > 2 or set(kwargs) - {"dim"} or dim not in (None, 0, -rows.dim()):
        return None
    if batch.pieces:
        raise _pieces(f"`{name}` over a request's tokens")
    lengths = torch.tensor([length for _, length in batch.spans], device=rows.device)
    # A half-precision reduction is accumulated in float32 and rounded once.
    dtype = rows.dtype
    if dtype in (torch.float16, torch.bfloat16):
        rows = rows.float()
    if dim is None:  # over all of a request's elements: each row's own first, then the rows
        rows = rows.reshape(len(rows), -1)
        rows = getattr(rows, "sum" if name == "mean" else name)(1)
        lengths = lengths * math.prod(args[0].physical.shape[1:])
    out = rows.new_zeros((batch.size, *rows.shape[1:]))
    if name in ("sum", "mean"):
        out.index_add_(0, batch.token_to_req, rows)
        if name == "mean":
            out = out / _over(lengths, out)
    else:
        out.index_reduce_(0, batch.token_to_req, rows, name, include_self=False)
    return Requests(out.to(dtype), batch)


def split(value: Any, batch: Any, mark: bool = False) -> list:
    """``value`` as one value per request.

    A `Requests` gives each request its entry, a `Tokens` its rows, a
    `Handles` its record; a list, tuple or dict gives each request the same
    container of its items' parts. Anything else is the same for all.

    With ``mark`` a request's rows of a per-token value come as `Rows`, so
    that the rows of a prompt's pieces can be joined (`joined`, `plain`).
    """
    if isinstance(value, Handles):
        records = value.records()
        return [Rows([record]) for record in records] if mark and value.per_token else records
    if isinstance(value, Requests):
        return list(value.physical.unbind(0))
    if isinstance(value, Tokens):
        parts = list(value.physical.split([length for _, length in batch.spans]))
        return [Rows([part]) for part in parts] if mark else parts
    if isinstance(value, (list, tuple)):
        items = [split(item, batch, mark) for item in (list.__iter__(value) if isinstance(value, list) else value)]
        return [type(value)(parts[index] for parts in items) if isinstance(value, tuple) else [parts[index] for parts in items] for index in range(batch.size)]
    if isinstance(value, dict):
        items = {key: split(item, batch, mark) for key, item in value.items()}
        return [{key: parts[index] for key, parts in items.items()} for index in range(batch.size)]
    return [value] * batch.size


class Rows:
    """One request's rows of a per-token value, as the tensors (or export records) of the pieces its prompt ran in."""

    def __init__(self, pieces: list) -> None:
        self.pieces = pieces


def has_rows(value: Any) -> bool:
    """Whether a request's part of a saved value holds its rows of a per-token value."""
    if isinstance(value, (list, tuple)):
        return any(has_rows(item) for item in value)
    if isinstance(value, dict):
        return any(has_rows(item) for item in value.values())
    return isinstance(value, Rows)


def _record_rows(record: dict, start: int, stop: int) -> dict:
    """An export record for rows ``start:stop`` of the rows ``record`` points at (see `Handles.records`)."""
    if "file" not in record:
        return {**record, "rows": [record["rows"][0] + start, stop - start]}
    shape = record["shape"]
    row = math.prod(shape[1:]) * torch.empty(0, dtype=getattr(torch, record["dtype"].removeprefix("torch."))).element_size()
    return {**record, "offset": record["offset"] + start * row, "shape": [stop - start, *shape[1:]]}


def cut(value: Any, start: int, stop: int) -> Any:
    """A request's part with each per-token value's rows ``start:stop`` and nothing else.

    The shape of the part is kept, so that `joined` lines the rows up with a
    later part's; what is not per-token is left out (`joined` takes it from
    the later part). Rows held as tensors are copied; rows an export wrote stay
    where they are, and the records are narrowed to point at them.
    """
    if isinstance(value, Rows):
        if isinstance(value.pieces[0], torch.Tensor):
            return Rows([torch.cat(value.pieces)[start:stop].clone()])
        out, first = [], 0
        for record in value.pieces:
            if record is None:  # a tensor-parallel rank that does not write
                return Rows([None])
            length = record["rows"][1] if "file" not in record else record["shape"][0]
            low, high = max(start, first), min(stop, first + length)
            if low < high:
                out.append(_record_rows(record, low - first, high - first))
            first += length
        return Rows(out)
    if isinstance(value, (list, tuple)):
        return type(value)(cut(item, start, stop) for item in value)
    if isinstance(value, dict):
        return {key: cut(item, start, stop) for key, item in value.items()}
    return None


def joined(earlier: Any, later: Any) -> Any:
    """What a request saved over two pieces of its prompt: its per-token rows from both, anything else from the later."""
    if isinstance(earlier, Rows) and isinstance(later, Rows):
        return Rows(earlier.pieces + later.pieces)
    if isinstance(later, (list, tuple)) and isinstance(earlier, type(later)) and len(earlier) == len(later):
        return type(later)(joined(a, b) for a, b in zip(earlier, later))
    if isinstance(later, dict) and isinstance(earlier, dict) and earlier.keys() == later.keys():
        return {key: joined(earlier[key], later[key]) for key in later}
    return later


def plain(value: Any) -> Any:
    """A request's part of a saved value with its `Rows` as one tensor, or as one export record (``parts`` when several)."""
    if isinstance(value, Rows):
        pieces = value.pieces
        if isinstance(pieces[0], torch.Tensor):
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        return pieces[0] if len(pieces) == 1 else {"parts": pieces}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(item) for item in value)
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return value


class Handles(Value):
    """Where each request's rows of one export are (see ``store``): one write for the group, one record per request."""

    def __init__(self, handle: Optional[dict], starts: list, lengths: list, batch: Any, per_token: bool = True) -> None:
        super().__init__(None, batch)
        self.handle, self.starts, self.lengths = handle, starts, lengths
        #: Whether the rows are the requests' tokens (joined over a prompt's pieces) or a per-request value's.
        self.per_token = per_token

    def records(self) -> list:
        handle = self.handle
        if handle is None:  # a tensor-parallel rank that does not write
            return [None] * len(self.starts)
        if "file" not in handle:  # a pipeline stage's handle names the write by key
            return [{**handle, "rows": [start, length]} for start, length in zip(self.starts, self.lengths)]
        shape = handle["shape"]
        row = math.prod(shape[1:]) * torch.empty(0, dtype=getattr(torch, handle["dtype"].removeprefix("torch."))).element_size()
        return [
            {**handle, "offset": handle["offset"] + start * row, "shape": [length, *shape[1:]]}
            for start, length in zip(self.starts, self.lengths)
        ]


class EverySteps(Iterations):
    """``tracer.iter`` in a vectorized edit: ``tracer.all()`` only.

    A worker runs one step for requests at different steps of their own, so
    the loop gives the step number as a value per request, lets the body run
    once, and parks. Before it parks it checks that the body kept nothing for
    the next step (see `_stateless`).
    """

    def __getitem__(self, key: Any) -> Iterations:
        if not (isinstance(key, slice) and key == slice(None)):
            raise _refused("A range of steps (`tracer.iter[a:b]`; the step number is a value per request: use it in torch.where)")
        return self

    def __iter__(self) -> Iterator[Any]:
        mediator = getcurrent().mediator()
        if mediator.reads:
            raise _refused("Reading a module's value above the step loop (it would be read again every step, where one request reads it once)")
        lcls = mediator.lcls
        for name, value in list(lcls.items()):
            if type(value) is list and id(value) in mediator.saves:
                lcls[name] = items = _StepItems(value)
                mediator.saves.add(id(items))
        before = {name: (value, _size(value), _version(value)) for name, value in lcls.items()}
        previous = mediator.iteration
        try:
            mediator.iteration = 0  # this worker's first visit of each location is this step's
            step = Requests(torch.tensor(mediator.steps, device=mediator.batch.token_to_req.device), mediator.batch)
            step.from_tokens = False  # known for every piece of a prompt
            yield step
            mediator.looped = True
            _stateless(mediator, before)
            mediator._iteration = 1  # no visit of this worker's: it parks until its step is closed
            yield None
        finally:
            mediator._iteration = previous

    def __enter__(self) -> Any:
        raise _refused("The `with tracer.all():` form of the step loop (write `for step in tracer.all():`)")


class BlockTracer:
    """The tracer a vectorized block holds: the step loop, and nothing else.

    A tracer's other methods (``cache``, ``batch``, ``stop``, ``barrier``,
    ``invoke``, ``result``, and any added later) act on the worker, which here
    is every request's at once. They are refused by not being here.
    """

    iter = property(lambda self: EverySteps())

    def all(self) -> EverySteps:
        return EverySteps()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise _refused(f"`tracer.{name}` (a vectorized edit's tracer gives the step loop only: `for step in tracer.all():`)")


class _StepItems(list):
    """A saved list in a looping vectorized edit: each request collects its items step by step, and the block holds this step's only, to append to."""

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise _refused("Reading a saved list back inside the block (it holds only this step's items; each request collects its own)")

    __iter__ = __getitem__ = __len__ = __contains__ = __reversed__ = pop = index = count = sort = reverse = _refuse


def _size(value: Any) -> Optional[int]:
    if isinstance(value, list):
        return list.__len__(value)
    return len(value) if isinstance(value, (dict, set)) else None


def _version(value: Any) -> Optional[int]:
    """A plain tensor's count of in-place writes; ``None`` for anything else, and for a tensor that keeps none."""
    try:
        return value._version if isinstance(value, torch.Tensor) else None
    except RuntimeError:
        return None


def _stateless(mediator: Any, before: dict) -> None:
    """Refuse a loop body that left Python state for the next step, which the next step's worker starts without.

    That is a name bound above the loop and rebound in it (a counter, a
    running total, a tensor moved to the device once), a container made above
    the loop and filled in it, or a tensor made outside the block and written
    in place. A saved list is none of these: each request collects its own.
    """
    for name, (old, size, version) in before.items():
        new = mediator.lcls.get(name)
        if isinstance(new, _StepItems):
            continue
        if new is not old or size != _size(new):
            raise _refused(f"Keeping `{name}` from one step to the next (the block runs afresh each step; compute it in the loop body, or collect it in a saved list)")
        if version is not None and _version(new) != version:
            raise _refused(f"Writing in place to `{name}`, a tensor made outside the block")


#: What a vectorized block may ask of the model: read a module's value, replace
#: it, skip the module, call a module. Anything else is refused (`VectorMediator._lower`).
_REQUESTS = frozenset({Event.VALUE, Event.SWAP, Event.SKIP, Event.CALL})


class VectorMediator(GroupMediator):
    """The one worker of a vectorized edit for one step (see the module docstring).

    It hands the block `Tokens` and `Requests` where a batched edit's block
    gets the group's tensors, and takes them back out of what the block sends
    the model: a replacement, and the inputs of a module call.

    Attributes:
        steps: The step of its own generation each request is at.
        looped: Whether the block looped over the steps (``tracer.all()``).
            One that did runs every step of a request; one that did not runs
            its first only, as the same block does on one request.
        reads: How many values the model has served it.
    """

    intercepts_calls: bool = True

    def __init__(self, *args: Any, steps: list, **kwargs: Any) -> None:
        self.looped = False
        self.steps = steps
        self.reads = 0
        self._returning: Optional[Callable] = None
        super().__init__(*args, **kwargs)
        # The block's tracer acts on its worker, which here is every request's
        # at once: it is handed one that has the step loop only.
        for name, value in self.lcls.items():
            if isinstance(value, Tracer):
                self.lcls[name] = BlockTracer()

    @property
    def iteration(self) -> Optional[int]:
        return self._iteration

    @iteration.setter
    def iteration(self, value: Optional[int]) -> None:
        # The base worker and `EverySteps` set "this step's first visit" (0)
        # and "any visit" (None). A later step is what an ordinary step loop
        # sets (`model.all()`, `with tracer.iter[...]:`), which would run the
        # body for steps this worker does not live to see.
        if value not in (0, None):
            raise _refused("A step loop other than `for step in tracer.all():`")
        self._iteration = value

    def switch(self, *args: Any) -> Any:
        if args and self._returning is not None:  # a module call's result
            args, self._returning = (self._returning(args[0]),), None
        elif args and self.pending is not None and self.pending.event is Event.VALUE:
            self.reads += 1
            try:
                args = (self._lift(args[0]),)
            except NotVectorizable as error:
                return self.throw(error)
        return self._lower(super().switch(*args))

    def throw(self, error: BaseException) -> Any:
        self._returning = None
        return self._lower(super().throw(error))

    def _lift(self, value: Any) -> Any:
        """A value the model served this worker, as the block holds it.

        Every tensor in it has a row for each of the group's tokens (or, of
        the step's sampled rows, one for each request). One that does not
        (a tensor with a batch dimension in front, a module's scalar) has no
        per-request form the block could hold, and handing it over whole would
        let the block compute across requests.
        """
        pending = getattr(self, "pending", None)
        sampled = self.batch_group is self.rows or _is_sampled_provider(
            pending.provider if pending is not None else None,
            getattr(self, "interleaver", None),
        )
        rows = self.batch.size if sampled else len(self.batch.token_to_req)
        for tensor in _tensors(value):
            if tensor.dim() == 0 or tensor.shape[0] != rows:
                what = "request" if sampled else "token"
                raise _refused(f"Reading a module value of shape {tuple(tensor.shape)}, which does not have one row per {what}")
        if sampled:
            # Sampled values (`model.logits` `[nrows, vocab]`, `model.samples`
            # `[nrows]`) give a per-request worker `[1, ...]` via
            # `batch_group = [row, 1]`. Preserve that leading 1 as dim 1 via a
            # zero-copy view so `logits[-1:]` and in-place edits match exactly.
            return _map(
                _wrap(value, self.batch, rows, Requests),
                lambda item: Requests(item.physical.unsqueeze(1), self.batch),
            )
        return _wrap(value, self.batch, rows, Tokens)

    def _lower(self, pending: Any) -> Any:
        """What the block parked on, with the values in it as the model takes them.

        The one place a block's request reaches the model. A request of a kind
        not listed in `_REQUESTS` is refused, whatever asked for it.
        """
        if not isinstance(pending, Pending):
            return pending
        if pending.event not in _REQUESTS:
            return self.throw(_refused(f"A {pending.event.value.lower()} request"))
        if self.caches:
            return self.throw(_refused("tracer.cache() (it keeps whole module values, which here are every request's as one)"))
        if not _values(pending.value):
            return pending
        try:
            if pending.event is Event.CALL:
                return pending._replace(value=self._call(pending.value))
            sampled = self.batch_group is self.rows or _is_sampled_provider(
                pending.provider, getattr(self, "interleaver", None)
            )
            return pending._replace(value=_map(pending.value, lambda item: self._whole(item, sampled=sampled)))
        except Exception as error:
            return self.throw(error)

    @staticmethod
    def _whole(value: Value, *, sampled: bool = False) -> torch.Tensor:
        if sampled:
            if not isinstance(value, Requests) or value.ndim == 0 or value.shape[0] != 1:
                raise _refused("Replacing a sampled module's value requires one row per request (shape `[1, ...]`)")
            return value.physical.squeeze(1)
        if not isinstance(value, Tokens):
            raise _refused("Replacing a module's value with a value that has one entry per request (it takes one per token)")
        return value.physical

    def _call(self, call: Call) -> Call:
        """A module call on the block's values as one call on tensors; `switch` lifts what it returns.

        Token-wise modules only: each output row is computed from the matching
        input row, so every request's rows go in one call. A `Requests` of
        several rows per request is flattened to rows for it.
        """
        found, batch = _values((call.args, call.kwargs)), self.batch
        coalescer = self.interleaver.coalescer
        if coalescer is not None:
            allowed = coalescer.shares(call) and not coalescer.spans(call)
        else:
            attached_tok = getattr(self.interleaver, "_tokenwise_attached", ())
            allowed = call.envoy._module in attached_tok or _tokenwise()(call)
        if not allowed:
            raise _refused(f"A call of {call.envoy.path}, which is not declared token-wise")
        if all(isinstance(value, Tokens) for value in found):
            self._returning = lambda out: _wrap(out, batch, len(batch.token_to_req), Tokens)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        if any(isinstance(value, Tokens) for value in found) or len({value.physical.shape[1:2] for value in found}) != 1:
            raise _refused("A module call whose inputs are not all per token, or all per request with the same number of rows")
        if found[0].ndim < 2:  # one row per request already
            self._returning = lambda out: _wrap(out, batch, batch.size, Requests)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        each = found[0].physical.shape[1]
        self._returning = lambda out: _map(
            _wrap(out, batch, batch.size * each, Requests),
            lambda value: Requests(value.physical.unflatten(0, (batch.size, each)), batch),
        )
        return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical.flatten(0, 1)))


def exported(value: Value, write: Callable[..., Optional[dict]], tags: dict) -> Handles:
    """The store's ``export``/``write`` of a vectorized edit's value: one write of every request's rows, a record for each.

    The one place a value leaves a block for the store, whichever way the
    store writes (with the engine's coalescer or on its own).
    """
    batch = value.batch
    if isinstance(value, Tokens):
        starts, lengths, rows = [start for start, _ in batch.spans], [length for _, length in batch.spans], value.physical
    elif isinstance(value, Requests) and value.ndim:
        each = value.shape[0]
        starts, lengths, rows = [member * each for member in range(batch.size)], [each] * batch.size, value.physical.flatten(0, 1)
    else:
        raise _refused("Exporting a value with no rows (export a tensor of at least one dimension per request)")
    return Handles(write(rows, **tags), starts, lengths, batch, per_token=isinstance(value, Tokens))
