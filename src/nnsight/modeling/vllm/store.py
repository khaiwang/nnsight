"""Bulk export of activations from a vLLM worker to disk.

A value kept with ``.save()`` stays on the GPU until its request finishes and
then returns to the client in the collect reply, which the engine waits on.
That suits values a trace computes with; it does not suit exporting every
token of many layers. `export` copies a tensor to pinned host memory where the
block reads it, hands it to a writer, and returns a small record of where the
bytes will be, so nothing is held on the GPU and the reply carries no tensor::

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

On GPU workers, `Store` runs direct-I/O file writes and ``fsync`` inside a
standalone stdlib writer subprocess over a NUMA-local, CUDA-pinned POSIX shared
memory ring, issuing asynchronous ``cudaMemcpyAsync`` transfers on a dedicated
copy stream with zero background Python threads inside the vLLM worker process.
That eliminates Python GIL and syscall contention across lockstep TP all-reduce
barriers while preserving full three-stage pipeline overlap.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import math
import mmap
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import weakref
from collections import deque
from typing import Any, Callable, Optional

import torch

from ._store_writer import (
    ShardFileWriter,
    bind_cpus as _bind_cpus,
    parse_cpulist as _parse_cpulist,
    recv_msg as _recv_msg,
    send_msg as _send_msg,
)

#: Directory the workers write to. Set by ``VLLM(..., export_dir=...)`` before
#: the engine starts; the worker processes inherit it.
EXPORT_DIR = "NNSIGHT_VLLM_EXPORT_DIR"
#: Bytes of pinned host memory between the copy and the writer (default 4 GiB).
EXPORT_BUFFER = "NNSIGHT_VLLM_EXPORT_BUFFER"
#: Bytes of device memory that may hold tensors waiting for their copy (default 2 GiB).
EXPORT_STAGING = "NNSIGHT_VLLM_EXPORT_STAGING"
#: Parallel shard files / writer threads per worker (default: sized to NVMe array).
EXPORT_SHARDS = "NNSIGHT_VLLM_EXPORT_SHARDS"
#: Set to "0" to force the in-process writer thread instead of the standalone OS writer.
EXPORT_STANDALONE = "NNSIGHT_VLLM_EXPORT_STANDALONE"

# Direct I/O needs the memory address, the length and the file offset of every
# write to be multiples of the device's block size.
_BLOCK = 4096
_WRITER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_store_writer.py")
_cudart: Any = None


def _get_cudart() -> Any:
    """Resolve the CUDA runtime library already loaded by PyTorch (or versioned fallback)."""
    global _cudart
    if _cudart is not None:
        return _cudart
    # Probe the current process symbols first (RTLD_DEFAULT) so we bind to the
    # exact libcudart PyTorch loaded rather than opening a second runtime or
    # failing on pip wheel installs that ship only versioned libcudart.so.N.
    candidates: tuple[Optional[str], ...] = (
        None,
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    )
    last_err: Optional[BaseException] = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            if not (
                hasattr(lib, "cudaHostRegister")
                and hasattr(lib, "cudaHostUnregister")
                and hasattr(lib, "cudaMemcpyAsync")
            ):
                continue
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            lib.cudaMemcpyAsync.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.cudaMemcpyAsync.restype = ctypes.c_int
            if hasattr(lib, "cudaDeviceGetPCIBusId"):
                lib.cudaDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
                lib.cudaDeviceGetPCIBusId.restype = ctypes.c_int
            _cudart = lib
            return _cudart
        except OSError as exc:
            last_err = exc
    raise OSError("could not locate libcudart symbols for CUDA export store") from last_err


def _cuda_host_register(ptr: int, size: int) -> None:
    rc = _get_cudart().cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(size), 0)
    if rc != 0:
        raise RuntimeError(f"cudaHostRegister failed with error code {rc}")


def _cuda_host_unregister(ptr: int) -> None:
    try:
        _get_cudart().cudaHostUnregister(ctypes.c_void_p(ptr))
    except Exception:
        pass


def _d2h_async(dst_ptr: int, src_ptr: int, nbytes: int, stream: torch.cuda.Stream) -> None:
    # cudaMemcpyDeviceToHost == 2
    rc = _get_cudart().cudaMemcpyAsync(
        ctypes.c_void_p(dst_ptr),
        ctypes.c_void_p(src_ptr),
        ctypes.c_size_t(nbytes),
        2,
        ctypes.c_void_p(stream.cuda_stream),
    )
    if rc != 0:
        raise RuntimeError(f"cudaMemcpyAsync failed with error code {rc}")


def _gpu_numa_cpus() -> Optional[set[int]]:
    """CPUs on the current CUDA device's PCIe NUMA node, intersected with allowed CPUs."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        dev = torch.cuda.current_device()
        cudart = _get_cudart()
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


def _aligned_existing_size(path: str) -> int:
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    return -(-size // _BLOCK) * _BLOCK


def _close_store_ref(ref: weakref.ref) -> None:
    store = ref()
    if store is not None:
        store.close()


class Store:
    """One process's append-only export store (1 or more parallel shard files).

    Three bounded stages:

    1. ``put_batch`` clones CUDA tensors on the forward stream, reserves a slot
       in a NUMA-local pinned host ring and a shard file offset, and enqueues an
       asynchronous ``cudaMemcpyAsync`` onto a dedicated copy stream.
    2. Completed D2H copies are reaped non-blockingly via ``Event.query()`` on
       subsequent ``put_batch`` calls (and synchronized in ``flush()``), freeing
       GPU staging memory and handing ready ring slots to the writer.
    3. When ``standalone=True`` (the default on CUDA), a separate stdlib OS
       writer process executes ``O_DIRECT`` ``os.pwrite``, ``.idx`` writes, and
       parallel ``os.fsync`` directly out of the shared-memory ring with zero
       worker-process Python threads or GIL contention. When ``standalone=False``
       (default for CPU-only unit tests), the same ``ShardFileWriter`` runs
       in-process.
    """

    def __init__(
        self,
        directory: str,
        capacity: int = 4 << 30,
        staging: int = 2 << 30,
        shards: int = 1,
        standalone: Optional[bool] = None,
    ) -> None:
        os.makedirs(directory, exist_ok=True)
        self.shards = max(1, int(shards))
        pid = os.getpid()
        if self.shards == 1:
            self.paths = [os.path.join(directory, f"{pid}.bin")]
        else:
            self.paths = [os.path.join(directory, f"{pid}.{i}.bin") for i in range(self.shards)]
        self.path = self.paths[0]
        self.offsets = [_aligned_existing_size(path) for path in self.paths]
        self.capacity = capacity // _BLOCK * _BLOCK
        self.staging = staging
        self.staged_bytes = 0
        self.head = 0
        self.next_shard = 0
        self._seq = 0
        self._closed = False
        self._cuda = torch.cuda.is_available()
        self._numa_cpus = _gpu_numa_cpus() if self._cuda else None
        auto_standalone = standalone is None
        if standalone is None:
            standalone = self._cuda and os.environ.get(EXPORT_STANDALONE, "1") != "0"
        self.standalone = bool(standalone)

        # Ring slots not yet written/reclaimed, oldest first:
        # [start, room, seq, written]
        self.pending: deque[list] = deque()
        self._pending_by_seq: dict[int, list] = {}
        # FIFO queue of writes waiting on D2H (or queued behind in-flight D2H
        # to preserve strict .idx/offset ordering): (seq, event_or_none, gpu_copy_or_none, nbytes, write_msg)
        self._inflight: deque[tuple[int, Any, Optional[torch.Tensor], int, tuple]] = deque()

        self._mem_fd: Optional[int] = None
        self._mmap: Optional[mmap.mmap] = None
        self._pinned_ptr: Optional[int] = None
        self._base_ptr: int = 0
        self._proc: Optional[subprocess.Popen] = None
        self._cmd_fd: Optional[int] = None
        self._ack_fd: Optional[int] = None
        self._ack_poller: Optional[Any] = None
        self._inproc_writer: Optional[ShardFileWriter] = None
        self.stream: Optional[torch.cuda.Stream] = None
        self._lock = threading.RLock()
        self.changed = threading.Condition()
        self.error: Optional[BaseException] = None
        self._atexit_cb: Optional[Callable[[], None]] = None

        if self.capacity == 0:
            # No slot can fit; leave uninitialized so put_batch raises ValueError cleanly.
            return

        if self.standalone:
            try:
                self._init_standalone()
            except Exception as exc:
                if not auto_standalone:
                    raise
                warnings.warn(
                    f"standalone export writer unavailable ({exc}); falling back to in-process writer",
                    RuntimeWarning,
                )
                self._closed = False
                self.standalone = False
                self._init_inprocess()
        else:
            self._init_inprocess()
        ref = weakref.ref(self)
        self._atexit_cb = lambda: _close_store_ref(ref)
        atexit.register(self._atexit_cb)

    def _init_standalone(self) -> None:
        alloc_size = self.capacity
        prev_aff = os.sched_getaffinity(0) if self._numa_cpus else None
        _bind_cpus(self._numa_cpus)
        try:
            # Anonymous shared memory fd: zero /dev/shm paths, zero resource_tracker
            # warnings, and kernel-guaranteed reclamation even on SIGKILL.
            if hasattr(os, "memfd_create"):
                flags = getattr(os, "MFD_CLOEXEC", 0)
                self._mem_fd = os.memfd_create("nnsight_export_ring", flags)
            else:
                tmp = tempfile.TemporaryFile()
                self._mem_fd = os.dup(tmp.fileno())
                tmp.close()
            os.ftruncate(self._mem_fd, alloc_size)
            self._mmap = mmap.mmap(self._mem_fd, alloc_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            # Fault shared pages on the GPU's local NUMA node before CUDA pinning.
            self.arena = torch.frombuffer(self._mmap, dtype=torch.uint8)[:alloc_size]
            self.arena.zero_()
            self._base_ptr = self.arena.data_ptr()
            if self._cuda:
                _cuda_host_register(self._base_ptr, alloc_size)
                self._pinned_ptr = self._base_ptr
                self.stream = torch.cuda.Stream()
        except BaseException:
            self.close()
            raise
        finally:
            _bind_cpus(prev_aff)

        self.bytes = memoryview(self._mmap)[:alloc_size]
        ack_r: Optional[int] = None
        ack_w: Optional[int] = None
        try:
            # Dedicated IPC ack pipe (never shares fd 1 / stdout with sitecustomize or C prints).
            ack_r, ack_w = os.pipe()
            self._proc = subprocess.Popen(
                [sys.executable, "-I", _WRITER_SCRIPT, str(ack_w)],
                stdin=subprocess.PIPE,
                pass_fds=(self._mem_fd, ack_w),
                close_fds=True,
                start_new_session=True,
            )
            os.close(ack_w)
            ack_w = None
            assert self._proc.stdin is not None
            self._cmd_fd = self._proc.stdin.fileno()
            self._ack_fd = ack_r
            ack_r = None
            self._ack_poller = select.poll()
            self._ack_poller.register(self._ack_fd, select.POLLIN)
            _send_msg(self._cmd_fd, ("INIT", self._mem_fd, alloc_size, self.paths, self._numa_cpus))
            reply = _recv_msg(self._ack_fd)
            if not reply or reply[0] != "READY":
                raise RuntimeError(f"export writer failed to initialize: {reply!r}")
        except BaseException:
            if ack_w is not None:
                try:
                    os.close(ack_w)
                except OSError:
                    pass
            if ack_r is not None:
                try:
                    os.close(ack_r)
                except OSError:
                    pass
            self.close()
            raise

    def _init_inprocess(self) -> None:
        alloc = self.capacity
        if self._cuda:
            prev_aff = os.sched_getaffinity(0) if self._numa_cpus else None
            _bind_cpus(self._numa_cpus)
            try:
                # PyTorch's CachingHostAllocator guarantees 512-byte alignment,
                # not 4096-byte O_DIRECT alignment; over-allocate by one block and slice.
                raw = torch.empty(alloc + _BLOCK, dtype=torch.uint8, pin_memory=True)
                pad = (-raw.data_ptr()) % _BLOCK
                self.arena = raw[pad : pad + alloc]
                self.arena.zero_()
                self._arena_backing = raw
            finally:
                _bind_cpus(prev_aff)
            self.stream = torch.cuda.Stream()
        else:
            raw = torch.empty(alloc + _BLOCK, dtype=torch.uint8)
            pad = (-raw.data_ptr()) % _BLOCK
            self.arena = raw[pad : pad + alloc]
            self._arena_backing = raw
        self._base_ptr = self.arena.data_ptr()
        self.bytes = memoryview(self.arena.numpy())
        self._inproc_writer = ShardFileWriter(
            self.paths,
            self.bytes,
            numa_cpus=self._numa_cpus,
            on_done=self._mark_done_inproc,
            on_error=self._mark_error_inproc,
        )

    def _mark_done_inproc(self, seqs: list[int]) -> None:
        with self.changed:
            for seq in seqs:
                entry = self._pending_by_seq.pop(seq, None)
                if entry is not None:
                    entry[3] = True
            while self.pending and self.pending[0][3]:
                self.pending.popleft()
            self.changed.notify_all()

    def _mark_error_inproc(self, exc: BaseException) -> None:
        with self.changed:
            if self.error is None:
                self.error = exc
            self.changed.notify_all()

    @property
    def offset(self) -> int:
        return self.offsets[0]

    @offset.setter
    def offset(self, value: int) -> None:
        self.offsets[0] = value

    def _check_error(self) -> None:
        if self.error is not None:
            raise RuntimeError("the export store failed") from self.error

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

    def _handle_ack(self, msg: Any) -> str:
        if msg is None:
            err = RuntimeError("the export store writer process exited unexpectedly")
            self.error = err
            raise err
        op = msg[0]
        if op == "DONE":
            for seq in msg[1]:
                entry = self._pending_by_seq.pop(seq, None)
                if entry is not None:
                    entry[3] = True
            while self.pending and self.pending[0][3]:
                self.pending.popleft()
            return "DONE"
        if op == "FLUSHED":
            return "FLUSHED"
        if op == "ERROR":
            err = RuntimeError(f"the export store failed: {msg[1]}")
            self.error = err
            raise err
        raise RuntimeError(f"unexpected export writer message: {msg!r}")

    def _ack_readable(self) -> bool:
        return self._ack_poller is not None and bool(self._ack_poller.poll(0))

    def _reap_acks(self, block: bool = False) -> None:
        self._check_error()
        if not self.standalone:
            return
        assert self._ack_fd is not None
        if block:
            self._handle_ack(_recv_msg(self._ack_fd))
        while self._ack_readable():
            self._handle_ack(_recv_msg(self._ack_fd))

    def _send_cmd(self, msg: tuple) -> None:
        assert self._cmd_fd is not None
        # Drain ready acks before writing to cmd_fd so the bidirectional pipes
        # can never fill and deadlock against an error or burst of DONE messages.
        self._reap_acks(block=False)
        try:
            _send_msg(self._cmd_fd, msg)
        except OSError as exc:
            # Surface the child's ERROR message (or unexpected exit) rather than a raw BrokenPipeError.
            try:
                self._reap_acks(block=False)
                if self._ack_fd is not None:
                    self._handle_ack(_recv_msg(self._ack_fd))
            except RuntimeError:
                raise
            err = RuntimeError("the export store writer process exited unexpectedly")
            self.error = err
            raise err from exc

    def _submit_write(self, write_msg: tuple) -> None:
        if self.standalone:
            self._send_cmd(write_msg)
        else:
            assert self._inproc_writer is not None
            _, seq, start, room, offset, shard, recs = write_msg
            self._inproc_writer.submit(seq, start, room, offset, shard, recs)

    def _reap_inflight(self, block_one: bool = False, block_all: bool = False) -> None:
        while self._inflight:
            seq, ev, copy, size, write_msg = self._inflight[0]
            if ev is not None:
                if block_all or block_one:
                    ev.synchronize()
                    block_one = False
                elif not ev.query():
                    break
            self._inflight.popleft()
            del copy
            self.staged_bytes -= size
            self._submit_write(write_msg)

    def _reserve_blocking(self, room: int) -> int:
        if self.standalone:
            while True:
                self._reap_inflight(block_one=False)
                self._reap_acks(block=False)
                start = self._reserve(room)
                if start is not None:
                    return start
                # If the oldest pending slot is still waiting on D2H, finish one D2H
                # so the writer can receive and drain it; otherwise wait for one ack.
                if self._inflight and self.pending and self._inflight[0][0] == self.pending[0][2]:
                    self._reap_inflight(block_one=True)
                else:
                    self._reap_acks(block=True)
        else:
            while True:
                self._reap_inflight(block_one=False)
                with self.changed:
                    self._check_error()
                    start = self._reserve(room)
                    if start is not None:
                        return start
                    need_d2h = bool(self._inflight and self.pending and self._inflight[0][0] == self.pending[0][2])
                    if not need_d2h:
                        self.changed.wait()
                if need_d2h:
                    self._reap_inflight(block_one=True)

    def _region(self, start: int, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.numel() * tensor.element_size()
        return self.arena[start : start + size].view(tensor.dtype).view(tensor.shape)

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
        """Take several tensors laid end to end in ``packed``; return one record each."""
        with self._lock:
            if self._closed:
                raise RuntimeError("the export store is closed")
            item = packed.element_size()
            size = packed.numel() * item
            room = max(-(-size // _BLOCK) * _BLOCK, _BLOCK)
            if room > self.capacity:
                raise ValueError(
                    f"a {size}-byte write does not fit the {self.capacity}-byte export buffer ({EXPORT_BUFFER})"
                )
            dtype, counts = str(packed.dtype), [math.prod(shape) for shape in shapes]
            if sum(counts) != packed.numel():
                raise ValueError(f"shapes {shapes} hold {sum(counts)} elements and the tensor has {packed.numel()}")

            # Perform fallible GPU staging/clone BEFORE reserving ring or offset state
            # so a CUDA OOM leaves the ring and offsets completely intact.
            gpu_copy: Optional[torch.Tensor] = None
            ev_fwd: Optional[torch.cuda.Event] = None
            if packed.is_cuda and size > 0:
                while self.staged_bytes > 0 and self.staged_bytes + size > self.staging:
                    self._reap_inflight(block_one=True)
                gpu_copy = packed.clone(memory_format=torch.contiguous_format)
                ev_fwd = torch.cuda.Event()
                ev_fwd.record(torch.cuda.current_stream(packed.device))

            start = self._reserve_blocking(room)
            shard = self.next_shard
            prev_head = self.head
            base_offset = self.offsets[shard]
            seq = self._seq
            recs, offset = [], base_offset
            for i, (shape, count) in enumerate(zip(shapes, counts)):
                rec = {"file": self.paths[shard], "offset": offset, "shape": list(shape), "dtype": dtype, **tags}
                if _keys is not None:
                    rec["key"] = _keys[i]
                recs.append(rec)
                offset += count * item

            # Zero padding bytes between tensors so reused ring slots never leak stale bytes.
            if room > size:
                self.arena[start + size : start + room].zero_()

            write_msg = ("WRITE", seq, start, room, base_offset, shard, recs)
            entry = [start, room, seq, False]

            if gpu_copy is not None:
                assert self.stream is not None and ev_fwd is not None
                if self.stream.device != gpu_copy.device:
                    self.stream = torch.cuda.Stream(device=gpu_copy.device)
                self.stream.wait_event(ev_fwd)
                _d2h_async(self._base_ptr + start, gpu_copy.data_ptr(), size, self.stream)
                ev_done = torch.cuda.Event()
                ev_done.record(self.stream)
                self._commit_slot(entry, start + room, shard, room)
                self.staged_bytes += size
                self._inflight.append((seq, ev_done, gpu_copy, size, write_msg))
                return recs

            if size > 0:
                self._region(start, packed).copy_(packed)
            self._commit_slot(entry, start + room, shard, room)
            # If earlier GPU transfers are still in flight, keep this write behind
            # them in _inflight so .idx and file offsets stay strictly ordered.
            if self._inflight:
                self._inflight.append((seq, None, None, 0, write_msg))
            else:
                try:
                    self._submit_write(write_msg)
                except BaseException:
                    self._rollback_slot(entry, prev_head, shard, base_offset)
                    raise
            return recs

    def _commit_slot(self, entry: list, new_head: int, shard: int, room: int) -> None:
        seq = entry[2]
        if self.standalone:
            self.pending.append(entry)
            self._pending_by_seq[seq] = entry
        else:
            with self.changed:
                self.pending.append(entry)
                self._pending_by_seq[seq] = entry
        self.head = new_head
        self.next_shard = (shard + 1) % self.shards
        self.offsets[shard] += room
        self._seq += 1

    def _rollback_slot(self, entry: list, prev_head: int, shard: int, prev_offset: int) -> None:
        seq = entry[2]
        if self.standalone:
            if self.pending and self.pending[-1] is entry:
                self.pending.pop()
            self._pending_by_seq.pop(seq, None)
        else:
            with self.changed:
                if self.pending and self.pending[-1] is entry:
                    self.pending.pop()
                self._pending_by_seq.pop(seq, None)
        self.head = prev_head
        self.next_shard = shard
        self.offsets[shard] = prev_offset
        self._seq -= 1

    def flush(self) -> None:
        """Return once every tensor handed to ``put`` is durably in the file(s)."""
        with self._lock:
            if self._closed or self.capacity == 0:
                return
            self._check_error()
            self._reap_inflight(block_all=True)
            if self.standalone:
                self._check_error()
                assert self._ack_fd is not None
                self._send_cmd(("FLUSH",))
                while True:
                    op = self._handle_ack(_recv_msg(self._ack_fd))
                    if op == "FLUSHED":
                        break
            elif self._inproc_writer is not None:
                self._inproc_writer.flush()
                with self.changed:
                    self._check_error()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        """Stop the writer and release pinned shared memory.

        Call ``flush()`` beforehand if queued writes must reach disk; closing
        without flushing waits for in-flight CUDA DMA to finish safely before
        unmapping the ring, but does not wait to submit un-reaped GPU transfers.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._atexit_cb is not None:
                try:
                    atexit.unregister(self._atexit_cb)
                except Exception:
                    pass
                self._atexit_cb = None

            # Wait for every in-flight D2H DMA event BEFORE unregistering CUDA
            # host memory or unmapping the ring (even if devices switched).
            for _, ev, _, _, _ in self._inflight:
                if ev is not None:
                    try:
                        ev.synchronize()
                    except Exception:
                        pass
            self._inflight.clear()
            self.staged_bytes = 0

            if self._proc is not None:
                # Signal EOF on cmd_fd first (non-blocking), drain ack_fd until
                # child exits so shard threads never block on a full ack pipe,
                # and only close ack_fd after the child terminates.
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except OSError:
                        pass
                self._cmd_fd = None
                if self._ack_fd is not None and self._ack_poller is not None:
                    t_end = time.monotonic() + 5.0
                    while True:
                        remaining = t_end - time.monotonic()
                        if remaining <= 0:
                            break
                        ready = self._ack_poller.poll(int(min(remaining, 0.1) * 1000))
                        if not ready:
                            if self._proc.poll() is not None:
                                break
                            continue
                        try:
                            if _recv_msg(self._ack_fd) is None:
                                break
                        except Exception:
                            break
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
                if self._ack_fd is not None:
                    try:
                        os.close(self._ack_fd)
                    except OSError:
                        pass
                self._proc = None
                self._ack_fd = None
                self._ack_poller = None

            if self._inproc_writer is not None:
                self._inproc_writer.close()
                self._inproc_writer = None
            if self._pinned_ptr is not None:
                _cuda_host_unregister(self._pinned_ptr)
                self._pinned_ptr = None
            if hasattr(self, "arena"):
                del self.arena
            if hasattr(self, "_arena_backing"):
                del self._arena_backing
            if hasattr(self, "bytes"):
                try:
                    self.bytes.release()
                except Exception:
                    pass
                del self.bytes
            if self._mmap is not None:
                try:
                    self._mmap.close()
                except Exception:
                    pass
                self._mmap = None
            if self._mem_fd is not None:
                try:
                    os.close(self._mem_fd)
                except OSError:
                    pass
                self._mem_fd = None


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
    call, so the ranks' workers stay in step; `put` writes on the owning rank.
    """

    def __init__(self) -> None:
        # What the coalescer keys a call by and looks up in its registry.
        self._module = self

    def _run(self, rows: torch.Tensor, sizes: list[int], **tags: Any) -> list[Optional[dict]]:
        return put(rows, [[size, *rows.shape[1:]] for size in sizes], **tags)


#: The one callee of every coalesced export in this process.
EXPORTS = Exports()


def export(tensor: torch.Tensor, **tags: Any) -> Optional[dict]:
    """Write ``tensor`` to this worker's export file; return where it is, for `read`."""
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
    """`export` for what a module returns: a tensor, or a tuple or list of tensors."""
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
    """The records written under ``key``, in the order of their tensors."""
    directory = directory or os.environ[EXPORT_DIR]
    found = []
    for name in os.listdir(directory):
        if name.endswith(".idx"):
            found += [record for record in records(os.path.join(directory, name.removesuffix(".idx"))) if record.get("key") == key]
    if not found:
        raise KeyError(f"no exported tensor under {key} in {directory}; call export_flush() before reading")
    return sorted(found, key=lambda record: record.get("leaf", 0))


def read(where: dict, directory: Optional[str] = None) -> Any:
    """The tensor an `export` record points at, read from its file."""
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
