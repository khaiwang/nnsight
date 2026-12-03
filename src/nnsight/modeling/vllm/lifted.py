"""A block written for one request, run once per step for every request that runs it.

``model.edit(lifted=True)`` installs a block that reads as an ordinary
single-request edit and runs as a batched one (see ``batched``): one worker
per step over the requests' tokens. What the block is handed stands for one
request's value and holds every request's:

* `Tokens` holds the step's rows of every request back to back,
  ``[T_g, ...]``, where one request has ``[n_i, ...]``. Requests have
  different ``n_i``, so nothing here pads or groups by length.
* `Requests` holds one entry per request, ``[G, ...]``, where one request has
  ``[...]``.

Each call on these is run once for the whole group, by a rule that depends on
the call and never on the data:

* On `Requests` alone: ``torch.vmap`` of that call, so the batching rules are
  PyTorch's.
* On `Tokens`: a call PyTorch tags ``pointwise``, a dtype or device
  conversion, or a ``reduction`` that leaves the token axis alone runs on the
  flat rows as it is. Indexing the token axis (``x[-1:]``, ``x[0]``) gathers
  one position per request and gives `Requests`. ``sum``/``mean``/``amax``/
  ``amin`` over the token axis are one segment reduction and give `Requests`.
* Any other call on `Tokens` is run for each request on its own rows and the
  results are joined, or kept one per request (`Ragged`) when they do not
  join: slower, and exact. A request whose own call raises there gets that
  error and leaves the group; the others go on.

The requests of one group are at the same step of their own generation, so
``for step in tracer.all()`` gives each the step it would see alone. Each step
runs the block afresh: a Python variable the loop body rebinds or a container
it fills is not there on the next step, and a block that relies on one is
refused (a saved list, which each request collects, is the exception).

A value that would need one Python truth value for all requests (``if x:``,
``float(x)``) raises. A per-request condition is written
``for _ in tracer.where(condition):``, which runs its body once for the
requests the condition holds for.
"""

from __future__ import annotations

import copy
import functools
import math
import operator
from typing import Any, Callable, Iterator, Optional

import torch
from torch import vmap

from ...intervention.interleaver import Call, Event, Pending
from greenlet import getcurrent

from ...intervention.iterator import Iterations
from ...tracing.tracer import save as mark_saved
from .batched import GroupMediator

#: A request a value does not exist for (it was made under a condition the request did not meet).
ABSENT = object()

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


def _map(value: Any, fn: Callable[["Lifted"], Any]) -> Any:
    """``value`` with every lifted value in it replaced by ``fn`` of it."""
    if isinstance(value, Lifted):
        return fn(value)
    if isinstance(value, _StepItems):
        value._refuse()
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_map(item, fn) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_map(item, fn) for item in value)
    if isinstance(value, dict):
        return {key: _map(item, fn) for key, item in value.items()}
    return value


def _lifted(value: Any) -> list:
    found: list = []
    _map(value, found.append)
    return found


def _over(mask: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """A mask along ``tensor``'s first dimension, shaped to broadcast over the rest."""
    return mask.view(-1, *[1] * (tensor.dim() - 1))


def _mask(batch: Any) -> Optional[torch.Tensor]:
    """``[G]`` bool, the requests a write reaches now: those the open ``tracer.where`` conditions hold for and that have not failed; ``None`` for all."""
    mask = batch.masks[-1] if batch.masks else None
    if batch.dead:
        alive = torch.ones(batch.size, dtype=torch.bool, device=batch.token_to_req.device)
        alive[list(batch.dead)] = False
        mask = alive if mask is None else mask & alive
    return mask


class Lifted:
    """A value every request of the group has, held as one tensor (see the module docstring).

    Attributes:
        physical: The tensor holding every request's value.
        batch: The step's `BatchContext`.
        mask: ``[G]`` bool, the requests this value exists for, when it was
            made under ``tracer.where``; ``None`` when it exists for all.
    """

    def __init__(
        self,
        physical: Optional[torch.Tensor],
        batch: Any,
        read: Optional[Callable[[], torch.Tensor]] = None,
        write: Optional[Callable[[torch.Tensor], None]] = None,
    ) -> None:
        self._held = physical
        # A selection of the model's rows (``x[-1:]``) is a view for one
        # request and a gather here, so it is read again on each use and an
        # in-place call on it is written back: ``read``, ``write``. One with
        # ``read`` and no ``write`` is a view of such a selection, and is not
        # written in place.
        self._read = read
        self._write = write
        # ``(rows, index)`` of the selection, for `Tokens.__setitem__`.
        self.origin: Optional[tuple] = None
        self.batch = batch
        self.mask = batch.masks[-1] if batch.masks else None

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

    def save(self) -> "Lifted":
        """Send each request its own part of this value (see `split`)."""
        return mark_saved(self)

    def _refuse(self, *args: Any) -> Any:
        raise TypeError(
            "this value differs between the requests of a lifted edit and has no single Python value; "
            "write a per-request condition as `for _ in tracer.where(condition):`"
        )

    __bool__ = __int__ = __float__ = __index__ = __iter__ = _refuse


def _operation(name: str) -> Callable:
    """The operator ``name`` (``__radd__``) as a function of its operands, whatever their types.

    Not ``torch.Tensor``'s method of that name: a per-request call may be
    handed a request's Python number (a token count), which has no such method.
    """
    stem = name.strip("_")
    if stem.startswith("r"):  # reflected (none of the forward names here starts with r): the operands the other way round
        function = getattr(operator, f"__{stem[1:]}__")
        run = lambda value, other: function(other, value)
    else:
        function = getattr(operator, f"__{stem}__")
        run = lambda *operands: function(*operands)
    run.__name__ = name
    return run


for _name in (*_OPERATORS, "__rmatmul__"):
    def _operator(self: Lifted, *args: Any, _run: Callable = _operation(_name)) -> Any:
        return apply(_run, (self, *args), {})
    setattr(Lifted, _name, _operator)


class Requests(Lifted):
    """One entry per request: ``physical`` is ``[G, *shape]`` and one request has ``shape``."""

    shape = property(lambda self: self.physical.shape[1:])
    ndim = property(lambda self: self.physical.dim() - 1)

    def __len__(self) -> int:
        return self.shape[0]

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


class Tokens(Lifted):
    """Every request's rows of the step back to back: ``physical`` is ``[T_g, *shape]`` and one request has ``[n_i, *shape]``."""

    ndim = property(lambda self: self.physical.dim())

    @property
    def shape(self) -> tuple:
        """One request's shape. Its first entry, the request's number of tokens, is a value per request."""
        lengths = torch.tensor([length for _, length in self.batch.spans], device=self.physical.device)
        return (Requests(lengths, self.batch), *self.physical.shape[1:])

    def __len__(self) -> int:
        raise TypeError("the requests of a lifted edit have different numbers of tokens; use `.shape[0]`, a value per request")

    def size(self, dim: Optional[int] = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def _positions(self, first: Any) -> Optional[torch.Tensor]:
        """Where ``x[first]`` reads in the group's rows: ``[G]`` for an int, ``[G, k]`` for a slice.

        ``None`` when the requests do not all select the same number of
        tokens, or the index is of another kind: the caller then selects for
        each request. A request an int index is out of range for fails alone.
        Built once per step for each distinct index.
        """
        batch = self.batch
        if not isinstance(first, (int, slice)) or isinstance(first, bool):
            return None
        key = (first.start, first.stop, first.step) if isinstance(first, slice) else first
        if key not in batch.positions:
            short = []  # the requests an int index is out of range for
            if isinstance(first, int):
                picked = []
                for member, (start, length) in enumerate(batch.spans):
                    if -length <= first < length:
                        picked.append([start + first % length])
                    else:
                        short.append((member, length))
                        picked.append([start])  # read for no one
            else:
                picked = [[start + offset for offset in range(*first.indices(length))] for start, length in batch.spans]
            if len({len(rows) for rows in picked}) != 1:
                batch.positions[key] = (None, short)
            else:
                positions = torch.tensor(picked, dtype=torch.int64, device=self.physical.device)
                batch.positions[key] = (positions[:, 0] if isinstance(first, int) else positions, short)
        positions, short = batch.positions[key]
        if short:  # they fail, unless an open ``tracer.where`` already leaves them out
            flagged = batch.masks[-1].tolist() if batch.masks else None
            for member, length in short:
                if flagged is None or flagged[member]:
                    batch.dead.setdefault(member, IndexError(f"index {first} is out of bounds for dimension 0 with size {length}"))
        return positions

    def __getitem__(self, index: Any) -> Lifted:
        first, rest = (index[0], index[1:]) if isinstance(index, tuple) else (index, ())
        if _all_tokens(first) and not _lifted(index):
            return Tokens(self.physical[index], self.batch)
        positions = None if _lifted(index) else self._positions(first)
        if positions is None:
            return _loop(lambda tensor, index: tensor[index], "getitem", (self, index), {}, self.batch)
        rows, where = self.physical, (positions, *rest)
        selected = Requests(None, self.batch, read=lambda: rows[where], write=lambda new: rows.__setitem__(where, new))
        selected.origin = (rows, repr(index))
        return selected

    def __setitem__(self, index: Any, value: Any) -> None:
        first, rest = (index[0], index[1:]) if isinstance(index, tuple) else (index, ())
        mask = _mask(self.batch)
        if isinstance(value, Requests) and value.origin is not None and value.origin[0] is self.physical and value.origin[1] == repr(index):
            return  # ``x[-1:] += y`` stores back the selection it already wrote through
        whole = _all_tokens(first) and not _lifted(index)
        if isinstance(value, Ragged) or (not whole and (_lifted(index) or self._positions(first) is None)):
            _loop(_assign, "setitem_", (self, index, value), {}, self.batch)
            return
        if whole:
            target = self.physical[index]
            if isinstance(value, Tokens) and value.physical.data_ptr() == target.data_ptr() and value.physical.shape == target.shape:
                return  # ``x[:] += y`` stores back what it wrote in place
            try:
                new = _rows(value, target.dim(), self.batch)
            except _NoGroupForm:
                _loop(_assign, "setitem_", (self, index, value), {}, self.batch)
                return
            if mask is None:
                self.physical[index] = new
            else:
                keep = _over(mask[self.batch.token_to_req], target)
                target.copy_(torch.where(keep, torch.as_tensor(new, dtype=target.dtype, device=target.device), target))
            return
        if isinstance(value, Tokens):
            _loop(_assign, "setitem_", (self, index, value), {}, self.batch)
            return
        positions = self._positions(first)
        new = value.physical if isinstance(value, Requests) else value
        mask = _mask(self.batch)  # again: the index may have failed a request
        if mask is not None:
            positions = positions[mask]
            new = new[mask] if isinstance(value, Requests) else new
        self.physical[(positions, *rest)] = new


class Ragged(Lifted):
    """One value per request, each held on its own: ``parts[i]`` is request ``i``'s, ``None`` for a request that has none.

    What a per-request call gives when its results do not join into one
    tensor: tensors of different shapes, views of each request's own rows
    (which stay views, so a write to one reaches the model), or Python values.
    Every call on one runs per request.
    """

    def __init__(self, parts: list, batch: Any) -> None:
        super().__init__(None, batch)
        self.parts = parts

    @property
    def physical(self) -> torch.Tensor:
        raise TypeError("this value is held per request in a lifted edit and has no form over the group")

    dtype = property(lambda self: next(part for part in self.parts if part is not None).dtype)
    device = property(lambda self: next(part for part in self.parts if part is not None).device)

    def __getitem__(self, index: Any) -> Any:
        return _loop(lambda part, index: part[index], "getitem", (self, index), {}, self.batch)

    def __setitem__(self, index: Any, value: Any) -> None:
        _loop(_assign, "setitem_", (self, index, value), {}, self.batch)


def _assign(target: Any, index: Any, value: Any) -> None:
    target[index] = value


def _all_tokens(first: Any) -> bool:
    """Whether an index's first component leaves the token axis whole."""
    return first is Ellipsis or (isinstance(first, slice) and first == slice(None))


def _rows(value: Any, rank: int, batch: Any) -> Any:
    """``value`` as an operand of a call on the flat rows of a `Tokens` of ``rank`` dimensions.

    A `Requests` value is repeated to each request's rows. A plain tensor is a
    constant every row sees whole, so it may not have a token axis of its own:
    on the flat rows it would line up with other requests' tokens.
    """
    if isinstance(value, Tokens):
        if value.physical.dim() != rank:
            # One request lines operands up from the last dimension, the flat
            # rows from the first: the same only when the ranks are.
            raise _NoGroupForm
        return value.physical
    if isinstance(value, Requests):
        own = value.physical.dim() - 1
        if own > rank or (own == rank and value.physical.shape[1] != 1):
            raise _NoGroupForm
        rows = value.physical.index_select(0, batch.token_to_req)
        if own == rank:
            return rows.squeeze(1)
        return rows.view(len(rows), *[1] * (rank - 1 - own), *rows.shape[1:])
    if isinstance(value, torch.Tensor) and (value.dim() > rank or (value.dim() == rank and value.shape[0] != 1)):
        raise _NoGroupForm
    return value


class _NoGroupForm(Exception):
    """An operand has a token axis of its own, which the flat rows cannot line up with: the call runs per request."""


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
        return type(value)(_wrap(item, batch, rows, kind) for item in value)
    if isinstance(value, dict):
        return {key: _wrap(item, batch, rows, kind) for key, item in value.items()}
    return value


def apply(func: Callable, args: tuple, kwargs: dict) -> Any:
    """``func(*args, **kwargs)`` once, for every request (see the module docstring)."""
    name = getattr(func, "__name__", "")
    name = _OPERATORS.get(name, name)
    found = _lifted((args, kwargs))
    batch = found[0].batch
    if any(isinstance(value, Ragged) for value in found):
        return _loop(func, name, args, kwargs, batch)
    if not any(isinstance(value, Tokens) for value in found):
        return _each(func, name, args, kwargs)
    whole = isinstance(args[0], Tokens) if args else False
    alone = whole and len(found) == 1
    # A name with a reducing overload too (``max``) is taken as the reduction.
    pointwise = name in _tagged(torch.Tag.pointwise) and name not in _tagged(torch.Tag.reduction)
    if (
        pointwise
        or name in _CONVERSIONS
        # A product with a vector or matrix constant on the right contracts each row's last dimension.
        or (name in ("matmul", "linear") and alone and args[0].physical.dim() > 1 and len(args) > 1 and isinstance(args[1], torch.Tensor) and args[1].dim() <= 2)
        # Normalizing along a dimension other than the tokens' treats each row alone.
        or (name in _ALONG and alone and kwargs.get("dim", args[1] if len(args) > 1 else None) not in (None, 0, -args[0].physical.dim()))
        or (name in _tagged(torch.Tag.reduction) and alone and _keeps_tokens(func, args, kwargs))
    ):
        try:
            return _flat(func, name, args, kwargs, batch, check=pointwise)
        except _NoGroupForm:
            return _loop(func, name, args, kwargs, batch)
    if name in _tagged(torch.Tag.reduction) and alone:
        reduced = _segment(name, args, kwargs, batch)
        if reduced is not None:
            return reduced
    if alone and not _inplace(name) and _keeps_tokens(func, args, kwargs):
        # Maybe a view of the rows that leaves the token axis alone
        # (``unsqueeze(-1)``). Whether it is one is read off the result.
        rows = args[0].physical
        out = func(rows, *args[1:], **kwargs)
        if _row_view(out, rows):
            return Tokens(out, batch)
    return _loop(func, name, args, kwargs, batch)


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
    found = _lifted((args, kwargs))
    batch, target = found[0].batch, found[0]
    slots = iter(range(len(found)))
    args, kwargs = _map((args, kwargs), lambda value: _Slot(next(slots)))
    fill = lambda value, given: _map_slots(value, given)

    def run(tensors: list) -> Any:
        return vmap(lambda *given: func(*fill(args, given), **fill(kwargs, given)))(*tensors)

    tensors = [value.physical for value in found]
    if _inplace(name):
        if target._read is not None and target._write is None:
            raise TypeError("a view of a selection of tokens is not written in place in a lifted edit; write the selection itself")
        held = tensors[0]
        mask = _mask(batch)
        if mask is not None:  # written on a copy, kept for the requests the condition holds for
            tensors[0] = held.clone()
            run(tensors)
            new = torch.where(_over(mask, held), tensors[0], held)
        else:
            run(tensors)
            new = held
        if target._write is not None:
            target._write(new)
        elif new is not held:
            held.copy_(new)
        return target
    try:
        out = run(tensors)
    except Exception:
        # No batched form (``vmap`` has none for this call, or it needs a
        # Python value of the data): each request's own call, which raises
        # for the requests it would raise for alone.
        return _loop(func, name, _map_slots(args, found), _map_slots(kwargs, found), batch)
    if isinstance(out, torch.Tensor) and any(
        value._read is not None and out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for value, tensor in zip(found, tensors)
    ):  # a view of a selection: read again on each use, as the selection is
        return Requests(None, batch, read=lambda: run([value.physical for value in found]))
    return _wrap(out, batch, len(tensors[0]), Requests)


def _merge(new: Any, old: Any, rows: torch.Tensor) -> Any:
    """``new`` on the rows ``rows`` flags and ``old`` on the others, through the same structure."""
    if isinstance(new, torch.Tensor):
        if not isinstance(old, torch.Tensor) or new.shape != old.shape:
            raise TypeError("a replacement for some of a lifted edit's requests must have the shape of the value it replaces")
        return torch.where(_over(rows, old), new.to(old.dtype), old)
    if isinstance(new, (list, tuple)) and isinstance(old, (list, tuple)) and len(new) == len(old):
        return type(new)(_merge(a, b, rows) for a, b in zip(new, old))
    return new


class _Slot:
    def __init__(self, index: int) -> None:
        self.index = index


def _map_slots(value: Any, given: tuple) -> Any:
    if isinstance(value, _Slot):
        return given[value.index]
    if isinstance(value, (list, tuple)):
        return type(value)(_map_slots(item, given) for item in value)
    if isinstance(value, dict):
        return {key: _map_slots(item, given) for key, item in value.items()}
    return value


def _flat(func: Callable, name: str, args: tuple, kwargs: dict, batch: Any, check: bool) -> Any:
    """A call that treats each row alone, run on the flat rows as it is."""
    found = _lifted((args, kwargs))
    rank = max(value.physical.dim() for value in found if isinstance(value, Tokens))
    total = len(batch.token_to_req)

    def lower(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return type(value)(lower(item) for item in value)
        if isinstance(value, Lifted) or (check and isinstance(value, torch.Tensor)):
            return _rows(value, rank, batch)
        return value

    lowered, target = [lower(arg) for arg in args], found[0]
    if not _inplace(name):
        out = func(*lowered, **{key: lower(value) for key, value in kwargs.items()})
        if not _aligned(out, total):
            raise _NoGroupForm  # not a row for each row: this call of that name is no row-wise one
        return _wrap(out, batch, total, Tokens)
    if not isinstance(args[0], Tokens):
        raise TypeError("a per-request value cannot be written in place with a value per token")
    kwargs = {key: lower(value) for key, value in kwargs.items()}
    mask = _mask(batch)
    if mask is not None:  # written on a copy, kept for the rows of the requests the condition holds for
        lowered[0] = target.physical.clone()
        func(*lowered, **kwargs)
        target.physical.copy_(torch.where(_over(mask[batch.token_to_req], lowered[0]), lowered[0], target.physical))
    else:
        func(*lowered, **kwargs)
    return target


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
    compute across rows (PyTorch tags it a reduction and the reduced
    dimensions exclude the first, as the kept count shows; or the result is
    checked to be a view, see `_row_view`). Once per distinct call; a call
    with a tensor among its other arguments is not tried.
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
            return out.shape[:1] if isinstance(out, torch.Tensor) else None

        _KEEPS[key] = all(leading(count) == (count,) for count in (1, 2, 3))
    return _KEEPS[key]


def _segment(name: str, args: tuple, kwargs: dict, batch: Any) -> Optional[Requests]:
    """``sum``/``mean``/``amax``/``amin`` over each request's tokens as one reduction, or ``None`` when this call is not one."""
    rows = args[0].physical
    dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
    if name not in _SEGMENT or len(args) > 2 or set(kwargs) - {"dim"} or dim not in (None, 0, -rows.dim()):
        return None
    lengths = torch.tensor([length for _, length in batch.spans], device=rows.device)
    # PyTorch accumulates a half-precision reduction in float32 and rounds once; so does this.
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


def _loop(func: Callable, name: str, args: tuple, kwargs: dict, batch: Any) -> Any:
    """A call with no form over the group: run for each request on its own values, and joined.

    A request the call raises for fails alone (``batch.dead``): it gets the
    error, and nothing more is written or saved for it.
    """
    found = _lifted((args, kwargs))
    inplace = _inplace(name)
    target = found[0]
    if inplace and isinstance(target, Requests) and target._read is not None and target._write is None:
        raise TypeError("a view of a selection of tokens is not written in place in a lifted edit; write the selection itself")
    mask = _mask(batch)
    flagged = [True] * batch.size if mask is None else mask.tolist()
    held = {id(value): value.physical for value in found if not isinstance(value, Ragged)}

    def own(value: Lifted, member: int, start: int, length: int) -> Any:
        if isinstance(value, Ragged):
            return value.parts[member]
        return held[id(value)][start : start + length] if isinstance(value, Tokens) else held[id(value)][member]

    outs: list = []
    for member, (start, length) in enumerate(batch.spans):
        out = None
        # A request an open ``tracer.where`` leaves out is not written, and
        # what the call gives or raises for it is no one's.
        if member not in batch.dead and (flagged[member] or not inplace):
            try:
                one_args, one_kwargs = _map((args, kwargs), lambda value: own(value, member, start, length))
                out = func(*one_args, **one_kwargs)
            except Exception as error:
                if flagged[member]:
                    batch.dead[member] = error
        outs.append(out)
    if inplace:
        if isinstance(target, Requests) and target._write is not None:
            target._write(held[id(target)])  # the selection's rows, written per request above
        return target
    return _join(outs, batch, list(held.values()))


def _join(outs: list, batch: Any, inputs: list) -> Any:
    """Per-request results as one value: `Tokens` or `Requests` when they fit one, `Ragged` otherwise."""
    live = [out for out in outs if out is not None]
    if not live:
        return Ragged(outs, batch)
    first = live[0]
    if isinstance(first, (list, tuple)) and all(type(out) is type(first) and len(out) == len(first) for out in live):
        columns = [[None if out is None else out[position] for out in outs] for position in range(len(first))]
        joined = [_join(column, batch, inputs) for column in columns]
        if isinstance(first, torch.Size):  # its entries may now be values per request
            return tuple(joined)
        return type(first)(*joined) if hasattr(first, "_fields") else type(first)(joined)
    if not all(isinstance(out, torch.Tensor) for out in live):
        try:
            if all(type(out) is type(first) and out == first for out in live):
                return first  # the same Python value for every request (``x.dim()``)
        except Exception:
            pass
        return Ragged(outs, batch)
    stores = {tensor.untyped_storage().data_ptr() for tensor in inputs}
    if len(live) < len(outs) or any(out.untyped_storage().data_ptr() in stores for out in live):
        # Views of the requests' own rows stay views; a failed request has no part.
        return Ragged(outs, batch)
    if all(out.dim() and len(out) == length for out, (_, length) in zip(outs, batch.spans)) and len({out.shape[1:] for out in outs}) == 1:
        return Tokens(torch.cat(outs), batch)
    if len({out.shape for out in outs}) == 1:
        return Requests(torch.stack(outs), batch)
    return Ragged(outs, batch)


def split(value: Any, batch: Any) -> list:
    """``value`` as one value per request, `ABSENT` for a request it does not exist for.

    A `Requests` gives each request its entry, a `Tokens` its rows. A list
    gives each request the list of its items' parts, leaving out the absent
    ones, so a list appended to under ``tracer.where`` grows only for the
    requests the condition held for. Anything else is the same for all.
    """
    if isinstance(value, Lifted):
        if isinstance(value, Ragged):
            parts = [ABSENT if part is None else part for part in value.parts]
        elif isinstance(value, Requests):
            parts = list(value.physical.unbind(0))
        else:
            parts = list(value.physical.split([length for _, length in batch.spans]))
        if value.mask is not None:
            parts = [part if kept else ABSENT for part, kept in zip(parts, value.mask.tolist())]
        return parts
    if isinstance(value, list):
        items = [split(item, batch) for item in list.__iter__(value)]
        return [[parts[index] for parts in items if parts[index] is not ABSENT] for index in range(batch.size)]
    if isinstance(value, tuple):
        items = [split(item, batch) for item in value]
        return [tuple(parts[index] for parts in items) for index in range(batch.size)]
    if isinstance(value, dict):
        items = {key: split(item, batch) for key, item in value.items()}
        return [{key: parts[index] for key, parts in items.items()} for index in range(batch.size)]
    return [value] * batch.size


class EverySteps(Iterations):
    """``tracer.iter`` in a lifted edit: ``tracer.all()`` only.

    A group is the requests at one step of their own, and a worker runs one
    step: the loop gives that step's number, lets the body run once, and
    parks. Before it parks it checks that the body left no Python state the
    next step would need (see `_carried`).
    ponytail: ranges refused; a range is a filter on the group's step once a workload needs one.
    """

    def __getitem__(self, key: Any) -> Iterations:
        if not (isinstance(key, slice) and key == slice(None)):
            raise NotImplementedError("a lifted edit loops over every step (tracer.all()) or none; tracer.iter ranges are not supported")
        return self

    def __iter__(self) -> Iterator[int]:
        mediator = getcurrent().mediator()
        lcls, store, step = mediator.lcls, mediator.batch.state, mediator.step
        for name, value in list(lcls.items()):
            if type(value) is list and id(value) in mediator.saves:
                lcls[name] = items = _StepItems(value)
                mediator.saves.add(id(items))
        # What the body left at the step before, on top of what the code above the loop just set.
        for name, value in store.get(("carried", step), {}).items():
            # A container is this worker's own from here: another group at this step starts from the same one.
            lcls[name] = copy.copy(value) if isinstance(value, (list, dict, set)) else value
        before = {name: (value, _size(value), _version(value)) for name, value in lcls.items()}
        previous = mediator.iteration
        try:
            mediator.iteration = 0  # this worker's first visit of each location is this step's
            yield step
            mediator.looped = True
            store[("carried", step + 1)] = _carried(mediator, before)
            mediator.iteration = 1  # no visit of this worker's: it parks until its step is closed
            yield step + 1
        finally:
            mediator.iteration = previous


class _StepItems(list):
    """A saved list in a looping lifted edit: each request collects its items step by step, and the block holds this step's only, to append to."""

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            "a saved list in a lifted edit is collected per request across steps; the block holds only "
            "this step's items and cannot read the list back"
        )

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


def _carried(mediator: Any, before: dict) -> dict:
    """The Python state a loop body left for the next step: name -> value, for the next step's worker to start its loop with.

    A worker runs one step, so what the body rebinds (a counter, a constant
    moved to the device once) or adds to a container made above the loop is
    handed on here. That is sound for a value that is the same for every
    request at this step, which a plain Python value is. One that holds a
    value per request (a running total of activations, the previous step's
    row) has no place to be kept and is refused, as is an in-place write to a
    tensor made outside the block, which every request would share. A saved
    list is neither: each request collects its own.
    """
    carried = {}
    for name, (old, size, version) in before.items():
        new = mediator.lcls.get(name)
        if isinstance(new, _StepItems):
            continue
        if new is old and size == _size(new):
            if version is not None and _version(new) != version:
                raise TypeError(f"`{name}` is a tensor made outside the block and written in place; a lifted edit does not keep it per request")
            continue
        if _lifted(new):
            raise TypeError(
                f"`{name}` holds a value per request and is carried from one step to the next, which a lifted edit "
                "does not keep; collect per-step values in a saved list, or run this edit without lifted=True"
            )
        carried[name] = new
    return carried


class LiftedMediator(GroupMediator):
    """The one worker of a lifted edit for one step (see the module docstring).

    It hands the block `Tokens` and `Requests` where a batched edit's block
    gets the group's tensors, and takes them back out of what the block sends
    the model: a replacement, and the inputs of a module call.

    Attributes:
        looped: Whether the block looped over the steps (``tracer.all()``).
            One that did runs every step of a request; one that did not runs
            its first only, as the same block does on one request.
    """

    def __init__(self, *args: Any, step: int = 0, **kwargs: Any) -> None:
        self.looped = False
        self.step = step  # the step of their own generation its requests are at
        self._returning: Optional[Callable] = None
        self._served: dict = {}  # location -> what the model served there this step
        super().__init__(*args, **kwargs)
        self.batch.masks = []
        self.batch.positions = {}
        self.batch.dead = {}  # member index -> the error that request alone raised

    def switch(self, *args: Any) -> Any:
        if args and self._returning is not None:  # a module call's result
            args, self._returning = (self._returning(args[0]),), None
        elif args and self.pending is not None and self.pending.event is Event.VALUE:
            self._served[self.pending.provider] = args[0]
            args = (self._lift(args[0]),)
        return self._lower(super().switch(*args))

    def throw(self, error: BaseException) -> Any:
        self._returning = None
        return self._lower(super().throw(error))

    def _lift(self, value: Any) -> Any:
        """A value the model served this worker, as the block holds it."""
        if self.batch_group is self.rows:  # the step's sampled rows: one per request
            return _wrap(value, self.batch, self.batch.size, Requests)
        return _wrap(value, self.batch, len(self.batch.token_to_req), Tokens)

    def _lower(self, pending: Any) -> Any:
        """What the block parked on, with the lifted values in it as the model takes them."""
        if not isinstance(pending, Pending) or not _lifted(pending.value):
            return pending
        try:
            if pending.event is Event.CALL:
                return pending._replace(value=self._call(pending.value))
            new, mask = _map(pending.value, self._whole), _mask(self.batch)
            if mask is not None:
                # A replacement reaches the requests the open conditions hold
                # for and that have not failed; the rest keep the model's own.
                if pending.provider not in self._served:
                    raise TypeError("a lifted edit replaces a module's value for some of its requests only after reading it")
                new = _merge(new, self._served[pending.provider], mask[self.batch.token_to_req])
            return pending._replace(value=new)
        except Exception as error:
            return self.throw(error)

    @staticmethod
    def _whole(value: Lifted) -> torch.Tensor:
        if not isinstance(value, Tokens):
            raise TypeError("a module's value is replaced with a value per token; this one has one entry per request")
        return value.physical

    def _call(self, call: Call) -> Call:
        """A module call on lifted inputs as one call on tensors; `switch` lifts what it returns.

        Token-wise modules only: each output row is computed from the matching
        input row, so every request's rows go in one call. A `Requests` of
        several rows per request is flattened to rows for it.
        """
        coalescer = self.interleaver.coalescer
        if coalescer is None or not coalescer.shares(call) or coalescer.spans(call):
            raise NotImplementedError(f"a lifted edit calls token-wise modules only; {call.envoy.path} is not declared token-wise")
        found, batch = _lifted((call.args, call.kwargs)), self.batch
        if all(isinstance(value, Tokens) for value in found):
            self._returning = lambda out: _wrap(out, batch, len(batch.token_to_req), Tokens)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        if any(isinstance(value, Tokens) for value in found) or len({value.physical.shape[1:2] for value in found}) != 1:
            raise TypeError("the inputs of a module call in a lifted edit are all per token, or all per request with the same number of rows")
        if found[0].ndim < 2:  # one row per request already
            self._returning = lambda out: _wrap(out, batch, batch.size, Requests)
            return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical))
        each = found[0].physical.shape[1]
        self._returning = lambda out: _map(
            _wrap(out, batch, batch.size * each, Requests),
            lambda value: Requests(value.physical.unflatten(0, (batch.size, each)), batch),
        )
        return Call(call.envoy, *_map((call.args, call.kwargs), lambda value: value.physical.flatten(0, 1)))

    def where(self, condition: Any) -> Iterator[None]:
        """``tracer.where``: run the body once, for the requests ``condition`` holds for."""
        if not isinstance(condition, Lifted):
            if condition:
                yield
            return
        masks = self.batch.masks
        if isinstance(condition, Ragged):  # a Python value per request
            condition = Requests(torch.tensor([bool(part) for part in condition.parts], device=self.batch.token_to_req.device), self.batch)
        if isinstance(condition, Tokens):
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        flags = condition.physical.reshape(self.batch.size, -1)
        if flags.shape[1] != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        flags = flags[:, 0] != 0
        alive = _mask(self.batch)
        if alive is not None:
            flags = flags & alive
        if not bool(flags.any()):  # the step's one wait for the GPU, whatever the number of requests
            return
        masks.append(flags)
        try:
            yield
        finally:
            masks.pop()
