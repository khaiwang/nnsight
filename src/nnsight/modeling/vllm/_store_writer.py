"""Standalone OS writer process (and reusable shard writer) for ``store.Store``.

Keeping direct-I/O ``os.pwrite``, JSON index appends, and ``os.fsync`` inside a
separate OS process removes Python GIL and syscall jitter from vLLM worker
processes (critical under tensor parallelism where every layer hits lockstep
NCCL all-reduce barriers).

This module uses only the Python standard library so spawning it takes ~30 ms
and ~15 MB RSS without importing ``torch`` or ``vllm``.
"""

from __future__ import annotations

import json
import mmap
import os
import pickle
import struct
import sys
import threading
from collections import deque
from typing import Any, Callable, Optional

_HDR = struct.Struct("<I")


def open_export_file(path: str) -> int:
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    except OSError:
        # A filesystem without direct I/O (tmpfs): through the page cache.
        return os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)


def parse_cpulist(spec: str) -> set[int]:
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


def bind_cpus(cpus: Optional[set[int]]) -> None:
    if cpus and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass


def read_exact(fd: int, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    write_all(fd, _HDR.pack(len(payload)) + payload)


def recv_msg(fd: int) -> Any:
    hdr = read_exact(fd, _HDR.size)
    if not hdr:
        return None
    (length,) = _HDR.unpack(hdr)
    payload = read_exact(fd, length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


class ShardFileWriter:
    """Multi-shard parallel ``O_DIRECT`` file and ``.idx`` writer over a shared byte buffer."""

    def __init__(
        self,
        paths: list[str],
        buf: memoryview,
        *,
        numa_cpus: Optional[set[int]] = None,
        on_done: Optional[Callable[[list[int]], None]] = None,
        on_error: Optional[Callable[[BaseException], None]] = None,
    ) -> None:
        self.paths = list(paths)
        self.shards = len(self.paths)
        self.buf = buf
        self.numa_cpus = numa_cpus
        self.on_done = on_done
        self.on_error = on_error
        self.files = [open_export_file(path) for path in self.paths]
        self.indices = [open(path.removesuffix(".bin") + ".idx", "a") for path in self.paths]
        self.queues: list[deque[tuple[int, int, int, int, list[dict]]]] = [deque() for _ in range(self.shards)]
        self.inflight = 0
        self.closed = False
        self.error: Optional[BaseException] = None
        self.changed = threading.Condition()
        self._threads: list[threading.Thread] = []
        for shard in range(self.shards):
            t = threading.Thread(
                target=self._guard,
                args=(shard,),
                daemon=True,
                name=f"nnsight-export_write_{shard}",
            )
            t.start()
            self._threads.append(t)

    def submit(self, seq: int, start: int, room: int, offset: int, shard: int, records: list[dict]) -> None:
        with self.changed:
            if self.error is not None:
                raise RuntimeError("the export store failed") from self.error
            self.queues[shard].append((seq, start, room, offset, records))
            self.inflight += 1
            self.changed.notify_all()

    def _guard(self, shard: int) -> None:
        try:
            self._run_shard(shard)
        except BaseException as exc:
            with self.changed:
                if self.error is None:
                    self.error = exc
                self.changed.notify_all()
            if self.on_error is not None:
                self.on_error(exc)

    def _run_shard(self, shard: int) -> None:
        bind_cpus(self.numa_cpus)
        queue = self.queues[shard]
        fd = self.files[shard]
        index = self.indices[shard]
        while True:
            with self.changed:
                while not queue and not self.closed and self.error is None:
                    self.changed.wait()
                if self.error is not None or (not queue and self.closed):
                    return
                # Coalesce consecutive writes that are contiguous in both ring and file.
                seq0, start, room, offset, _ = queue[0]
                count, end, file_end = 1, start + room, offset + room
                while (
                    count < len(queue)
                    and queue[count][1] == end
                    and queue[count][3] == file_end
                ):
                    end += queue[count][2]
                    file_end += queue[count][2]
                    count += 1
                batch = [queue.popleft() for _ in range(count)]
            data = self.buf[start:end]
            pos = offset
            while data:
                written = os.pwrite(fd, data, pos)
                data = data[written:]
                pos += written
            del data
            lines = "".join(json.dumps(rec) + "\n" for item in batch for rec in item[4])
            if lines:
                index.write(lines)
            seqs = [item[0] for item in batch]
            with self.changed:
                self.inflight -= len(batch)
                self.changed.notify_all()
            if self.on_done is not None:
                self.on_done(seqs)

    def flush(self) -> None:
        with self.changed:
            while self.inflight > 0 and self.error is None:
                self.changed.wait()
            if self.error is not None:
                raise RuntimeError("the export store failed") from self.error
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

    def close(self) -> None:
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        for t in self._threads:
            t.join(timeout=5.0)
        for index in self.indices:
            try:
                index.flush()
                index.close()
            except OSError:
                pass
        for fd in self.files:
            try:
                os.close(fd)
            except OSError:
                pass


def _serve_process() -> None:
    # Keep fd 1 dedicated to stderr so stray prints can never corrupt the IPC pipe.
    ack_fd = os.dup(1)
    os.dup2(2, 1)
    cmd_fd = 0
    ack_lock = threading.Lock()

    def reply(msg: Any) -> None:
        with ack_lock:
            send_msg(ack_fd, msg)

    mm: Optional[mmap.mmap] = None
    mem_fd: Optional[int] = None
    buf: Optional[memoryview] = None
    writer: Optional[ShardFileWriter] = None
    try:
        init = recv_msg(cmd_fd)
        if not init or init[0] != "INIT":
            return
        _, mem_fd, capacity, paths, numa_cpus = init
        bind_cpus(numa_cpus)
        mm = mmap.mmap(mem_fd, capacity, mmap.MAP_SHARED, mmap.PROT_READ)
        buf = memoryview(mm)[:capacity]
        writer = ShardFileWriter(
            paths,
            buf,
            numa_cpus=numa_cpus,
            on_done=lambda seqs: reply(("DONE", seqs)),
            on_error=lambda exc: reply(("ERROR", f"{type(exc).__name__}: {exc}")),
        )
        reply(("READY",))
        while True:
            msg = recv_msg(cmd_fd)
            if msg is None or msg[0] == "CLOSE":
                break
            op = msg[0]
            if op == "WRITE":
                _, seq, start, room, offset, shard, records = msg
                writer.submit(seq, start, room, offset, shard, records)
            elif op == "FLUSH":
                writer.flush()
                reply(("FLUSHED",))
    except BaseException as exc:
        try:
            reply(("ERROR", f"{type(exc).__name__}: {exc}"))
        except OSError:
            pass
    finally:
        if writer is not None:
            writer.close()
        if buf is not None:
            buf.release()
        if mm is not None:
            mm.close()
        if mem_fd is not None:
            try:
                os.close(mem_fd)
            except OSError:
                pass
        try:
            os.close(ack_fd)
        except OSError:
            pass


if __name__ == "__main__":
    _serve_process()
