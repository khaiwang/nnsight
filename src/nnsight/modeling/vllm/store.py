"""Bulk export of activations from a vLLM worker to disk.

A value kept with ``.save()`` stays on the GPU until its request finishes and
then returns to the client in the collect reply, which the engine waits on.
That suits values a trace computes with; it does not suit exporting every
token of many layers. `export` copies a tensor to pinned host memory where the
block reads it, hands it to a writer thread, and returns a small record of
where the bytes will be, so nothing is held on the GPU and the reply carries
no tensor::

    from nnsight.modeling.vllm.store import export, read

    model = VLLM("...", export_dir="/data/acts")
    with model.trace(prompt):
        where = nnsight.save([export(layer.output[0]) for layer in model.model.layers])
    model.export_flush()
    first = read(where[0])

The requests of an engine step export at the same points, each its own rows
of one layer output. On an engine with a coalescer (the default) those exports
are written as one: `export` parks the block as a module call does
(``intervention/coalesce.py``), and the coalescer hands `Exports` the rows of
every request, which go through the stages below once (`Store.put_batch`).
Each request's record points at its own rows of that write.

The stages follow DMI-Lib (arXiv 2605.11093): a copy on the device, an
asynchronous transfer to pinned host memory, and a writer. The device side
here is the allocator's own pool under a byte budget in place of a ring.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import threading
from collections import deque
from typing import Any, Callable, Optional

import torch

#: Directory the workers write to. Set by ``VLLM(..., export_dir=...)`` before
#: the engine starts; the worker processes inherit it.
EXPORT_DIR = "NNSIGHT_VLLM_EXPORT_DIR"
#: Bytes of pinned host memory between the copy and the writer (default 4 GiB).
EXPORT_BUFFER = "NNSIGHT_VLLM_EXPORT_BUFFER"

#: Bytes of device memory that may hold tensors waiting for their copy (default 2 GiB).
EXPORT_STAGING = "NNSIGHT_VLLM_EXPORT_STAGING"

#: Parallel shard files / writer threads per worker (default: 4-8 matched to RAID-0 NVMe).
EXPORT_SHARDS = "NNSIGHT_VLLM_EXPORT_SHARDS"

# Direct I/O needs the memory address, the length and the file offset of every
# write to be multiples of the device's block size.
_BLOCK = 4096


def _open_export_file(path: str) -> int:
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    except OSError:
        # A filesystem without direct I/O (tmpfs): through the page cache.
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)


def _parse_cpulist(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _gpu_numa_cpus() -> Optional[set[int]]:
    """CPUs on the current CUDA device's PCIe NUMA node, intersected with allowed CPUs."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        dev = torch.cuda.current_device()
        cudart = ctypes.CDLL("libcudart.so")
        buf = ctypes.create_string_buffer(32)
        if cudart.cudaDeviceGetPCIBusId(buf, 32, dev) != 0:
            return None
        bdf = buf.value.decode().lower()
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
            node = int(f.read().strip())
        if node < 0:
            return None
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            local = _parse_cpulist(f.read())
        allowed = os.sched_getaffinity(0)
        usable = local & allowed
        return usable or None
    except Exception:
        return None


def _bind_cpus(cpus: Optional[set[int]]) -> None:
    if cpus and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass


class Store:
    """One process's append-only export store (1 or more parallel shard files).

    Three stages, each bounded, so a slow stage slows the one before it
    instead of growing memory:

    1. `put` copies the tensor on its own device (a kernel the forward does
       not wait for), reserves a region of a pinned host ring and a shard
       file offset, and returns.
    2. A drain thread copies each staged tensor to its region on a stream of
       its own, so the forward's stream never carries the transfer.
    3. ``shards`` writer threads write the ring's regions to ``shards``
       independent files in parallel with direct I/O where the filesystem
       supports it, saturating multi-NVMe RAID arrays without per-inode
       ``i_rwsem`` serialization.
    """

    def __init__(
        self,
        directory: str,
        capacity: int = 4 << 30,
        staging: int = 2 << 30,
        shards: int = 1,
    ) -> None:
        os.makedirs(directory, exist_ok=True)
        self.shards = max(1, int(shards))
        pid = os.getpid()
        if self.shards == 1:
            self.paths = [os.path.join(directory, f"{pid}.bin")]
        else:
            self.paths = [os.path.join(directory, f"{pid}.{i}.bin") for i in range(self.shards)]
        self.path = self.paths[0]
        self.files = [_open_export_file(path) for path in self.paths]
        self.file = self.files[0]
        self.offsets = [-(-os.fstat(fd).st_size // _BLOCK) * _BLOCK for fd in self.files]
        # One line per tensor, appended once its bytes are written: what the
        # file holds is what the index lists, whatever happened to the process.
        self.indices = [open(path.removesuffix(".bin") + ".idx", "a") for path in self.paths]
        self.index = self.indices[0]
        self.capacity = capacity // _BLOCK * _BLOCK
        self.stream = None
        self._numa_cpus = _gpu_numa_cpus() if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            prev_aff = os.sched_getaffinity(0) if self._numa_cpus else None
            _bind_cpus(self._numa_cpus)
            try:
                # Allocate and fault pages directly on the GPU's local NUMA node so
                # PCIe D2H and O_DIRECT DMA never cross sockets.
                self.arena = torch.empty(self.capacity, dtype=torch.uint8, pin_memory=True)
                self.arena.zero_()
            finally:
                _bind_cpus(prev_aff)
            self.stream = torch.cuda.Stream()
        else:
            raw = torch.empty(self.capacity + _BLOCK, dtype=torch.uint8)
            pad = (-raw.data_ptr()) % _BLOCK
            self.arena = raw[pad : pad + self.capacity]
            self._arena_backing = raw
        self.bytes = memoryview(self.arena.numpy())
        self.head = 0
        self.next_shard = 0
        # Regions not yet reclaimed from the ring, oldest first:
        # [start, room, file offset, copied, records, shard, written].
        self.pending: deque[list] = deque()
        # Per-shard write queues preserving offset order within each file.
        self.shard_queues: list[deque[list]] = [deque() for _ in range(self.shards)]
        # Tensors copied on the device and waiting for the drain: (entry, tensor, event).
        self.staged: deque[tuple] = deque()
        self.staging, self.staged_bytes = staging, 0
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
        threading.Thread(target=self._guard, args=(self._drain,), daemon=True, name="nnsight-export_drain").start()
        for shard in range(self.shards):
            threading.Thread(
                target=self._guard,
                args=(lambda s=shard: self._write(s),),
                daemon=True,
                name=f"nnsight-export_write_{shard}",
            ).start()

    @property
    def offset(self) -> int:
        return self.offsets[0]

    @offset.setter
    def offset(self, value: int) -> None:
        self.offsets[0] = value

    def _reserve(self, room: int) -> Optional[int]:
        """Where ``room`` bytes fit in the ring now, or ``None`` while they do not."""
        if not self.pending:
            return 0
        tail = self.pending[0][0]
        if self.head > tail:
            if self.head + room <= self.capacity:
                return self.head
            return 0 if room <= tail else None
        return self.head if self.head + room <= tail else None

    def _wait(self, ready) -> None:
        """Wait, holding `changed`, until ``ready()`` or a stage has failed."""
        while not ready() and self.error is None:
            self.changed.wait()
        if self.error is not None:
            raise RuntimeError("the export store failed") from self.error

    def put(self, tensor: torch.Tensor, **tags: Any) -> dict:
        """Take ``tensor``; return its record. ``tags`` go into the record and
        so into the index, which is how a record is found by name (see `find`)."""
        return self.put_batch(tensor, [list(tensor.shape)], **tags)[0]

    def put_batch(
        self,
        packed: torch.Tensor,
        shapes: list[list[int]],
        _keys: Optional[list[Any]] = None,
        **tags: Any,
    ) -> list[dict]:
        """Take several tensors laid end to end in ``packed``; return one record each.

        ``shapes[i]`` is tensor ``i``'s shape, and its elements follow tensor
        ``i - 1``'s in ``packed``'s row-major order. The whole of ``packed``
        takes one region of the ring, one copy on the device, one transfer and
        one write; each record points at its own tensor's bytes inside the
        region, so `read` takes it like any other. ``tags`` go into every record.
        """
        item = packed.element_size()
        size = packed.numel() * item
        room = max(-(-size // _BLOCK) * _BLOCK, _BLOCK)
        if room > self.capacity:
            raise ValueError(f"a {size}-byte write does not fit the {self.capacity}-byte export buffer ({EXPORT_BUFFER})")
        dtype, counts = str(packed.dtype), [math.prod(shape) for shape in shapes]
        if sum(counts) != packed.numel():
            raise ValueError(f"shapes {shapes} hold {sum(counts)} elements and the tensor has {packed.numel()}")
        with self.changed:
            found: list = []
            self._wait(lambda: found.append(self._reserve(room)) or found[-1] is not None)
            shard = self.next_shard
            self.next_shard = (shard + 1) % self.shards
            path = self.paths[shard]
            base_offset = self.offsets[shard]
            records, offset = [], base_offset
            for i, (shape, count) in enumerate(zip(shapes, counts)):
                rec = {"file": path, "offset": offset, "shape": list(shape), "dtype": dtype, **tags}
                if _keys is not None:
                    rec["key"] = _keys[i]
                records.append(rec)
                offset += count * item
            entry = [found[-1], room, base_offset, False, records, shard, False]
            self.pending.append(entry)
            self.shard_queues[shard].append(entry)
            self.head = entry[0] + room
            # The ring is reused, and a region is written whole: without this the
            # bytes after the tensors would be an earlier request's.
            self.arena[entry[0] + size : entry[0] + room].zero_()
            self.offsets[shard] += room
            if packed.is_cuda:
                self._wait(lambda: self.staged_bytes == 0 or self.staged_bytes + size <= self.staging)
                self.staged_bytes += size
        if packed.is_cuda:
            # Row-major, whatever ``packed``'s strides: the records' offsets count on it.
            copy = packed.clone(memory_format=torch.contiguous_format)
            done = torch.cuda.Event()
            done.record()
            with self.changed:
                self.staged.append((entry, copy, done))
                self.changed.notify_all()
            return records
        self._region(entry, packed).copy_(packed)
        with self.changed:
            entry[3] = True
            self.changed.notify_all()
        return records

    def _region(self, entry: list, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.numel() * tensor.element_size()
        return self.arena[entry[0] : entry[0] + size].view(tensor.dtype).view(tensor.shape)

    def _guard(self, stage) -> None:
        try:
            stage()
        except BaseException as error:
            with self.changed:
                self.error = error
                self.changed.notify_all()

    def _drain(self) -> None:
        _bind_cpus(self._numa_cpus)
        while True:
            with self.changed:
                while not self.staged:
                    self.changed.wait()
                entry, copy, done = self.staged.popleft()
            # The transfer waits for the device copy and runs on this stream,
            # so nothing is queued on the forward's.
            with torch.cuda.stream(self.stream):
                done.wait(self.stream)
                self._region(entry, copy).copy_(copy, non_blocking=True)
            self.stream.synchronize()
            size = copy.numel() * copy.element_size()
            del copy
            with self.changed:
                entry[3] = True
                self.staged_bytes -= size
                self.changed.notify_all()

    def _write(self, shard: int = 0) -> None:
        _bind_cpus(self._numa_cpus)
        queue = self.shard_queues[shard]
        fd = self.files[shard]
        index = self.indices[shard]
        while True:
            with self.changed:
                while not (queue and queue[0][3]):
                    self.changed.wait()
                # Every copied region in this shard that is contiguous in both ring and file goes in one write.
                start, room, offset, _, _, _, _ = queue[0]
                count, end, file_end = 1, start + room, offset + room
                while (
                    count < len(queue)
                    and queue[count][3]
                    and queue[count][0] == end
                    and queue[count][2] == file_end
                ):
                    end += queue[count][1]
                    file_end += queue[count][1]
                    count += 1
            data = self.bytes[start:end]
            while data:
                written = os.pwrite(fd, data, offset)
                data, offset = data[written:], offset + written
            with self.changed:
                for _ in range(count):
                    entry = queue.popleft()
                    entry[6] = True
                    for record in entry[4]:
                        index.write(json.dumps(record) + "\n")
                while self.pending and self.pending[0][6]:
                    self.pending.popleft()
                self.changed.notify_all()

    def flush(self) -> None:
        """Return once every tensor handed to `put` is in the file(s)."""
        with self.changed:
            self._wait(lambda: not self.pending)
            for index in self.indices:
                index.flush()
        if self.shards == 1:
            os.fsync(self.files[0])
            os.fsync(self.indices[0].fileno())
            return
        errors: list[BaseException] = []

        def _sync(fd: int, idx_fd: int) -> None:
            try:
                os.fsync(fd)
                os.fsync(idx_fd)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_sync, args=(fd, idx.fileno()))
            for fd, idx in zip(self.files, self.indices)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]


_store: Optional[Store] = None
_put_seq: int = 0


def _get_store(tp_size: int = 1) -> Store:
    global _store
    if _store is None:
        tp_size = max(1, int(tp_size))
        # Size shards per active stage so all TP ranks jointly saturate an 8-NVMe array,
        # and split the default ring/staging budgets across TP ranks.
        default_shards = max(1, min(8, 8 // tp_size))
        default_buffer = max(1 << 30, (4 << 30) // tp_size)
        default_staging = max(1 << 30, (2 << 30) // tp_size)
        _store = Store(
            os.environ[EXPORT_DIR],
            int(os.environ.get(EXPORT_BUFFER, default_buffer)),
            int(os.environ.get(EXPORT_STAGING, default_staging)),
            shards=int(os.environ.get(EXPORT_SHARDS, default_shards)),
        )
    return _store


def put(packed: torch.Tensor, shapes: list[list[int]], **tags: Any) -> list[Optional[dict]]:
    """Write the tensors in ``packed`` to a worker's export file (`Store.put_batch`).

    Under tensor parallelism every rank runs the block in lockstep and holds the
    same replicated value. Round-robin striping across TP ranks distributes PCIe
    D2H transfers and direct I/O writes across all GPUs' links and NUMA nodes
    with zero extra collectives; rank 0 returns key-based handles for writes
    owned by peer TP ranks so ``read()`` resolves them across ``*.idx`` files.
    """
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    tp_rank = tp.rank_in_group
    tp_size = max(1, int(getattr(tp, "world_size", 1)))

    if tp_size == 1:
        if tp_rank != 0:
            return [None] * len(shapes)
        return _get_store(1).put_batch(packed, shapes, **tags)

    global _put_seq
    seq = _put_seq
    _put_seq += 1
    owner = seq % tp_size

    if "key" in tags:
        if tp_rank != owner:
            return [None] * len(shapes)
        return _get_store(tp_size).put_batch(packed, shapes, **tags)

    try:
        from vllm.distributed.parallel_state import get_pp_group

        pp_rank = get_pp_group().rank_in_group
    except Exception:
        pp_rank = 0
    keys = [["tp", pp_rank, seq]] if len(shapes) == 1 else [["tp", pp_rank, seq, i] for i in range(len(shapes))]
    if tp_rank == owner:
        recs = _get_store(tp_size).put_batch(packed, shapes, _keys=keys, **tags)
        return recs if tp_rank == 0 else [None] * len(shapes)
    if tp_rank != 0:
        return [None] * len(shapes)
    directory = os.environ[EXPORT_DIR]
    dtype = str(packed.dtype)
    return [
        {"key": key, "dir": directory, "shape": list(shape), "dtype": dtype, **tags}
        for key, shape in zip(keys, shapes)
    ]


class Exports:
    """The callee of an export that goes through the engine's coalescer.

    Registered with the coalescer as a ``rows="span"`` module (see
    ``intervention/coalesce.py``), which it stands in for: the coalescer gives
    `_run` the rows of every worker exporting at this point of the step as one
    tensor and each worker's row count, and resumes each worker with its item
    of the list returned. Every tensor-parallel rank's workers park on the
    call, so the ranks' workers stay in step; `put` writes on the first rank.
    """

    def __init__(self) -> None:
        # What the coalescer keys a call by and looks up in its registry.
        self._module = self

    def _run(self, rows: torch.Tensor, sizes: list[int], **tags: Any) -> list[Optional[dict]]:
        return put(rows, [[size, *rows.shape[1:]] for size in sizes], **tags)


#: The one callee of every coalesced export in this process.
EXPORTS = Exports()


def export(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """Write ``tensor`` to this worker's export file; return where it is, for `read`.

    Called inside a trace on an engine built with ``export_dir``. ``tags`` go
    into the record. Under tensor parallelism only the first rank writes, and
    the others return ``None`` (see `put`).

    On an engine with a coalescer (the default; see ``coalesce.COALESCE``) the
    block parks here until the other requests of the step have run as far, and
    the tensors they export at this point, when they agree in dtype and in the
    shape of a row, are written as one (`Store.put_batch`). The record returned
    is this request's own either way.
    """
    from ...intervention.interleaver import Mediator
    from .vectorized import Value, exported

    if isinstance(tensor, Value):  # a vectorized edit's value: one write for its requests
        return exported(tensor, export, tags)
    running = Mediator.running()
    if (
        running is not None
        and running.interleaver.interleaving
        and running.interleaver.coalescer is not None
        and tensor.ndim > 0
    ):
        return Mediator.call(EXPORTS, (tensor,), tags)
    return write(tensor, **tags)


def write(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """`export` without the coalescer: ``tensor`` is written on its own, now."""
    from .vectorized import Value, exported

    if isinstance(tensor, Value):
        return exported(tensor, write, tags)
    return put(tensor, [list(tensor.shape)], **tags)[0]


def export_value(value: Any, export: Callable[..., Optional[dict]] = export, **tags: Any) -> Any:
    """`export` for what a module returns: a tensor, or a tuple or list of tensors.

    A sequence gives one record per tensor, each tagged with its position
    (``leaf``), so a read by name returns them in order. ``export`` is what
    writes each tensor: `export`, or `write` to keep it out of the coalescer.
    """
    from .vectorized import Value

    tensor = (torch.Tensor, Value)  # a vectorized edit's value stands for one request's tensor
    if isinstance(value, tensor):
        return export(value, **tags)
    if not isinstance(value, (tuple, list)) or not all(isinstance(item, tensor) for item in value):
        raise TypeError(
            f"export takes a tensor or a sequence of tensors, got {type(value).__name__}; "
            "pass select= to pick the tensors out of the module's output"
        )
    return [export(item, leaf=leaf, **tags) for leaf, item in enumerate(value)]


def flush() -> None:
    """Wait for this process's exports to reach the file (the worker's side of ``export_flush``)."""
    if _store is not None:
        _store.flush()


def records(path: str) -> list[dict]:
    """Every tensor written to the export file at ``path``, in order, from its index."""
    with open(path.removesuffix(".bin") + ".idx") as index:
        return [json.loads(line) for line in index]


def find(key: list, directory: Optional[str] = None) -> list[dict]:
    """The records written under ``key``, in the order of their tensors.

    ``directory`` is the engine's ``export_dir`` (the default is the one this
    process's engine was built with). A record is in an index once its bytes
    are in the file, so this is for after ``export_flush``.
    """
    directory = directory or os.environ[EXPORT_DIR]
    found = []
    # ponytail: reads every index file per call; keep a key -> record map per directory if reads of many handles get slow.
    for name in os.listdir(directory):
        if name.endswith(".idx"):
            found += [record for record in records(os.path.join(directory, name.removesuffix(".idx"))) if record.get("key") == key]
    if not found:
        raise KeyError(f"no exported tensor under {key} in {directory}; call export_flush() before reading")
    return sorted(found, key=lambda record: record.get("leaf", 0))


def read(where: dict, directory: Optional[str] = None) -> Any:
    """The tensor an `export` record points at, read from its file.

    ``where`` is a record, or the handle ``module.export()`` returns under
    pipeline parallelism, which names the records by ``key``: that gives the
    tensor, or the list of tensors when the exported value was a sequence.
    """
    if "parts" in where:  # a vectorized edit's rows of a prompt that ran in pieces, one record per piece
        return torch.cat([read(part, directory) for part in where["parts"]])
    if "file" not in where:
        found = find(where["key"], directory or where.get("dir"))
        if "rows" in where:  # one request's rows of a batched edit's write (`BatchContext.export`)
            start, length = where["rows"]
            return read(found[0])[start : start + length]
        return [read(record) for record in found] if ("leaf" not in where and "leaf" in found[0]) else read(found[0])
    dtype = getattr(torch, where["dtype"].removeprefix("torch."))
    size = torch.empty(0, dtype=dtype).element_size()
    for extent in where["shape"]:
        size *= extent
    with open(where["file"], "rb") as file:
        file.seek(where["offset"])
        data = bytearray(file.read(size))
    return torch.frombuffer(data, dtype=dtype).view(where["shape"]) if size else torch.empty(where["shape"], dtype=dtype)
