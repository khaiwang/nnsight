"""The wire between pipeline stages.

A value a block reads on one stage reaches the others on the transfers vLLM
already makes every step. Forward, it rides the tensor dictionary each stage
hands the next (`pack` puts a step's entries into that dictionary, `unpack`
takes them out before vLLM sees it). Backward, from the last stage to earlier
stages that explicitly requested it via `WAITERS`, it travels asynchronously
over `BackwardChannel` (per-destination 2-rank Gloo groups fed by side-stream
pinned D2H copies and daemon sender threads), and earlier stages receive it
lazily at the top of `execute_model` when a scheduled step actually needs it.

Parameter and state reads are the one traffic a step cannot carry: a block
asks for them in the middle of a forward and needs the answer to go on. `Link`
answers those from the owner's modules by a thread that never touches the
forward, request and reply over a gloo group, one message each way.
"""

from __future__ import annotations

import os
import pickle
import queue
import threading
import time
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

# What a stage waits at most for a parameter or state reply; expiry turns a
# hang into an error naming the value and its owner.
TIMEOUT_S = float(os.environ.get("NNSIGHT_PP_TIMEOUT", 60.0))

_ALIGN = 64
_TAG = 0

VALUE = "value"  # a block's read, served on the owner
ERROR = "error"  # the owner's block failed, or never served this value
REQUEST = "request"  # a parameter or state read, answered from the module
REPLY = "reply"
STOP = "stop"

META = "nnsight.meta"  # the key a step's entries ride under in a tensor dictionary
WAITERS = "nnsight.waiters"  # earlier stages awaiting this step's backward payload
_TENSOR = "nnsight.t"  # prefix of the keys their tensors ride under


# ---------------------------------------------------------------- a step's entries


class _Ref:
    """Stands in for a tensor inside an entry while it rides as its own key."""

    def __init__(self, key: str) -> None:
        self.key = key


def pack(entries: list[tuple]) -> dict[str, Any]:
    """A tensor dictionary carrying ``entries``, for a transfer that takes one.

    Each entry is ``(kind, stage, req, ordinal, provider, payload)``: the
    value a stage served (``VALUE``, payload the value) or why one will not
    come (``ERROR``, payload the message). Every tensor in a payload becomes
    a key of its own, since the transfers send the dictionary's tensors
    directly and pickle everything else.
    """
    tensors: dict[str, torch.Tensor] = {}

    def to_ref(leaf: Any) -> Any:
        if not isinstance(leaf, torch.Tensor):
            return leaf
        key = f"{_TENSOR}{len(tensors)}"
        tensors[key] = leaf.detach().contiguous()
        return _Ref(key)

    meta = [(kind, stage, req, ordinal, provider, tree_map(to_ref, payload)) for kind, stage, req, ordinal, provider, payload in entries]
    return {META: meta, **tensors}


def unpack(tensor_dict: dict[str, Any]) -> list[tuple]:
    """The entries `pack` put in ``tensor_dict``, removed from it.

    Removed, so the dictionary is what its transfer's owner expects again:
    vLLM copies every key of an arrived dictionary into a buffer of its own.
    """
    meta = tensor_dict.pop(META, None)
    if meta is None:
        return []

    def from_ref(leaf: Any) -> Any:
        return tensor_dict.pop(leaf.key) if isinstance(leaf, _Ref) else leaf

    return [(kind, stage, req, ordinal, provider, tree_map(from_ref, payload)) for kind, stage, req, ordinal, provider, payload in meta]


def _cuda_device(value: Any) -> Optional[torch.device]:
    """The CUDA device of the first tensor in ``value`` that is on one, or None."""
    devices: list[torch.device] = []

    def note(leaf: Any) -> Any:
        if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
            devices.append(leaf.device)
        return leaf

    tree_map(note, value)
    return devices[0] if devices else None


def to_host(value: Any) -> Any:
    """``value`` with every tensor copied to the host, on the calling thread's stream."""
    return tree_map(lambda t: t.detach().to("cpu", copy=True) if isinstance(t, torch.Tensor) else t, value)


class BackwardChannel:
    """Point-to-point asynchronous backward channel from the last PP stage to earlier stages.

    Uses one dedicated 2-rank Gloo process group per ``(dst, last)`` pair, a
    daemon sender thread per destination on the last rank, and a daemon receiver
    thread on each earlier rank. Because the earlier rank's receiver thread is
    always posted in ``dist.recv``, the last rank's ``dist.send`` completes
    immediately even if the engine goes idle after a request finishes (avoiding
    Gloo send timeouts and retaining zero pinned buffers on the sender). Only
    the main thread's blocking ``recv()`` enforces ``TIMEOUT_S`` while actively
    waiting for an expected payload.
    """

    def __init__(
        self,
        cpu_groups: dict[int, Any],
        ranks: list[int],
        local_rank: int,
        device: torch.device,
        keepalive_s: float = 300.0,
    ) -> None:
        self.cpu_groups = dict(cpu_groups)
        self.ranks = list(ranks)
        self.local_rank = local_rank
        self.world = len(self.ranks)
        self.last = self.world - 1
        self.device = device
        self._keepalive_s = keepalive_s
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._queues: dict[int, queue.Queue] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._send_seq: dict[int, int] = {dst: 0 for dst in range(self.last)}
        self._recv_seq: int = 0
        self._inbox: queue.Queue = queue.Queue()
        self._recv_thread: Optional[threading.Thread] = None
        self._closed = threading.Event()
        self._err_lock = threading.Lock()
        self._error: Optional[BaseException] = None
        if self.world > 1:
            if self.local_rank == self.last:
                for dst in range(self.last):
                    group = self.cpu_groups.get(dst)
                    if group is None:
                        continue
                    q: queue.Queue = queue.Queue()
                    self._queues[dst] = q
                    thread = threading.Thread(
                        target=self._sender_loop,
                        args=(dst, group, q),
                        daemon=True,
                        name=f"nnsight-pp-bwd-send-{dst}",
                    )
                    thread.start()
                    self._threads[dst] = thread
            else:
                group = self.cpu_groups.get(self.local_rank)
                if group is not None:
                    self._recv_thread = threading.Thread(
                        target=self._receiver_loop,
                        args=(group,),
                        daemon=True,
                        name=f"nnsight-pp-bwd-recv-{self.local_rank}",
                    )
                    self._recv_thread.start()

    def _set_error(self, exc: BaseException) -> None:
        with self._err_lock:
            if self._error is None:
                self._error = exc

    def _sender_loop(self, dst_local: int, group: Any, q: queue.Queue) -> None:
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        dst_global = self.ranks[dst_local]
        keepalive_hdr = torch.tensor([-2, 0], dtype=torch.int64)
        stop_hdr = torch.tensor([-1, 0], dtype=torch.int64)
        while True:
            try:
                item = q.get(timeout=self._keepalive_s)
            except queue.Empty:
                # Periodic 16-byte heartbeat resets Gloo's per-op recv timeout
                # across arbitrarily long idle periods without waking recv().
                try:
                    dist.send(keepalive_hdr, dst=dst_global, group=group)
                except BaseException as exc:
                    self._set_error(exc)
                    return
                continue
            if item is None:
                try:
                    dist.send(stop_hdr, dst=dst_global, group=group)
                except BaseException:
                    pass
                return
            seq, event, payload = item
            try:
                if event is not None:
                    event.synchronize()
                header, blob = encode(payload)
            except BaseException as exc:
                self._set_error(exc)
                # Send an error sentinel so a waiting receiver wakes up and raises
                # instead of waiting until TIMEOUT_S.
                try:
                    err_hdr, err_blob = encode({"seq": seq, "error": f"{type(exc).__name__}: {exc}"})
                    dist.send(err_hdr, dst=dst_global, group=group)
                    dist.send(err_blob, dst=dst_global, group=group)
                except BaseException:
                    pass
                return
            try:
                dist.send(header, dst=dst_global, group=group)
                dist.send(blob, dst=dst_global, group=group)
            except BaseException as exc:
                self._set_error(exc)
                return

    def _receiver_loop(self, group: Any) -> None:
        src_global = self.ranks[self.last]
        while not self._closed.is_set():
            try:
                header = torch.empty(2, dtype=torch.int64)
                dist.recv(header, src=src_global, group=group)
                meta_nbytes, data_nbytes = int(header[0].item()), int(header[1].item())
                if meta_nbytes == -2:
                    continue
                if meta_nbytes < 0:
                    return
                blob = torch.empty(_aligned(meta_nbytes) + data_nbytes, dtype=torch.uint8)
                dist.recv(blob, src=src_global, group=group)
                self._inbox.put(("DATA", meta_nbytes, blob))
            except BaseException as exc:
                if not self._closed.is_set():
                    self._inbox.put(("ERR", exc, None))
                return

    def _check_error(self) -> None:
        with self._err_lock:
            err = self._error
        if err is not None:
            raise RuntimeError(f"PP backward sender failed: {err}") from err

    def send_many(self, dst_locals: list[int], entries: list[tuple]) -> None:
        """Stage CUDA tensors once on ``self.stream`` and enqueue non-blocking
        destination-filtered backward sends to every stage in ``dst_locals``."""
        self._check_error()
        if not dst_locals:
            return
        min_dst = min(dst_locals)
        # Only entries produced by stages strictly after the earliest waiter can
        # ever be consumed on the backward path.
        relevant = [entry for entry in entries if entry[1] > min_dst]

        has_cuda = False
        event: Optional[torch.cuda.Event] = None
        staged_entries: list[tuple[tuple, list[bool]]] = []

        def stage_payload(payload: Any) -> tuple[Any, list[bool]]:
            nonlocal has_cuda
            mask: list[bool] = []

            def stage(leaf: Any) -> Any:
                nonlocal has_cuda
                if not isinstance(leaf, torch.Tensor):
                    return leaf
                if leaf.is_cuda:
                    has_cuda = True
                    mask.append(True)
                    src = leaf.detach().contiguous()
                    if src.numel() == 0:
                        return torch.empty(src.shape, dtype=src.dtype)
                    host = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
                    host.copy_(src, non_blocking=True)
                    return host
                mask.append(False)
                return leaf.detach().clone()

            return tree_map(stage, payload), mask

        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                for kind, stg, req, ordinal, provider, payload in relevant:
                    s_payload, mask = stage_payload(payload)
                    staged_entries.append(((kind, stg, req, ordinal, provider, s_payload), mask))
                if has_cuda:
                    def mark(leaf: Any) -> Any:
                        if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
                            leaf.record_stream(self.stream)
                        return leaf

                    for _, _, _, _, _, payload in relevant:
                        tree_map(mark, payload)
                    event = torch.cuda.Event()
                    event.record(self.stream)
        else:
            for kind, stg, req, ordinal, provider, payload in relevant:
                s_payload, mask = stage_payload(payload)
                staged_entries.append(((kind, stg, req, ordinal, provider, s_payload), mask))

        for dst_local in dst_locals:
            # Filter per destination so intermediate stages never receive (or H2D-copy)
            # entries from themselves or stages earlier than them.
            dst_entries: list[tuple] = []
            dst_cuda: list[bool] = []
            for entry, mask in staged_entries:
                if entry[1] > dst_local:
                    dst_entries.append(entry)
                    dst_cuda.extend(mask)
            seq = self._send_seq[dst_local]
            self._send_seq[dst_local] = seq + 1
            self._queues[dst_local].put((seq, event, {"seq": seq, "entries": dst_entries, "cuda": dst_cuda}))

    def send(self, dst_local: int, entries: list[tuple]) -> None:
        """Stage and enqueue a non-blocking send of ``entries`` to ``dst_local``."""
        self.send_many([dst_local], entries)

    def _unpack_inbox_item(self, item: tuple, target_device: torch.device) -> list[tuple]:
        tag, first, second = item
        if tag == "ERR":
            raise RuntimeError(f"PP backward receiver failed: {first}") from first
        meta_nbytes, blob = first, second
        envelope = decode(blob, meta_nbytes)
        expected_seq = self._recv_seq
        actual_seq = envelope.get("seq")
        if actual_seq != expected_seq:
            raise RuntimeError(
                f"PP backward stream desync on stage {self.local_rank}: "
                f"expected seq {expected_seq}, got {actual_seq}"
            )
        self._recv_seq = expected_seq + 1
        if "error" in envelope:
            raise RuntimeError(f"PP backward sender failed: {envelope['error']}")
        staged = envelope["entries"]
        cuda_iter = iter(envelope["cuda"])

        def restore(leaf: Any) -> Any:
            if not isinstance(leaf, torch.Tensor):
                return leaf
            was_cuda = next(cuda_iter, False)
            if was_cuda and target_device.type == "cuda":
                return leaf.to(target_device, non_blocking=True)
            return leaf

        return [
            (kind, stg, req, ordinal, provider, tree_map(restore, payload))
            for kind, stg, req, ordinal, provider, payload in staged
        ]

    def recv(self, src_local: int, device: Optional[torch.device] = None, timeout: Optional[float] = None) -> list[tuple]:
        """Receive one deferred backward payload from ``src_local`` (bounded by ``TIMEOUT_S``)."""
        target_device = self.device if device is None else device
        wait_s = TIMEOUT_S if timeout is None else timeout
        try:
            item = self._inbox.get(timeout=wait_s)
        except queue.Empty as exc:
            raise TimeoutError(
                f"PP backward recv on stage {self.local_rank} timed out after {wait_s:.1f}s "
                f"waiting for seq {self._recv_seq} from stage {src_local}"
            ) from exc
        return self._unpack_inbox_item(item, target_device)

    def try_recv(self, device: Optional[torch.device] = None) -> Optional[list[tuple]]:
        """Non-blockingly pop one already-arrived backward payload, or ``None``."""
        try:
            item = self._inbox.get_nowait()
        except queue.Empty:
            return None
        target_device = self.device if device is None else device
        return self._unpack_inbox_item(item, target_device)

    def close(self) -> None:
        self._closed.set()
        if self.local_rank == self.last:
            # Enqueue stop sentinel so each sender thread itself sends [-1, 0]
            # (single-writer per Gloo pair) and then exits cleanly.
            for q in self._queues.values():
                q.put(None)
            for thread in self._threads.values():
                thread.join(timeout=2.0)
            self._queues.clear()
            self._threads.clear()
        elif self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
            self._recv_thread = None


# ------------------------------------------------------ parameter and state replies


class _Slot:
    """A tensor's dtype, shape and byte range in the blob, standing in for it
    inside the pickled envelope of a reply."""

    def __init__(self, dtype: torch.dtype, shape: tuple, offset: int, nbytes: int) -> None:
        self.dtype = dtype
        self.shape = shape
        self.offset = offset
        self.nbytes = nbytes


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


def encode(envelope: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """``(header, blob)`` for ``envelope``; every tensor in it must be on the host.

    A gloo receive needs its size first, so the header carries the two
    lengths; the blob is the pickled envelope with every tensor replaced by a
    `_Slot`, then the tensors' bytes at aligned offsets.
    """
    slots: list = []

    def to_slot(leaf: Any) -> Any:
        if not isinstance(leaf, torch.Tensor):
            return leaf
        tensor = leaf.detach().contiguous()
        offset = _aligned(slots[-1][0].offset + slots[-1][0].nbytes) if slots else 0
        slot = _Slot(tensor.dtype, tuple(tensor.shape), offset, tensor.numel() * tensor.element_size())
        slots.append((slot, tensor))
        return slot

    meta = pickle.dumps(tree_map(to_slot, envelope))
    data_start = _aligned(len(meta))
    data_nbytes = slots[-1][0].offset + slots[-1][0].nbytes if slots else 0
    blob = torch.empty(data_start + data_nbytes, dtype=torch.uint8)
    blob[: len(meta)] = torch.frombuffer(bytearray(meta), dtype=torch.uint8)
    for slot, tensor in slots:
        if slot.nbytes:
            start = data_start + slot.offset
            blob[start : start + slot.nbytes] = tensor.view(-1).view(torch.uint8)
    return torch.tensor([len(meta), data_nbytes], dtype=torch.int64), blob


def decode(blob: torch.Tensor, meta_nbytes: int) -> dict:
    """The envelope back, each tensor copied out of ``blob`` into storage of its own,
    so a value that is kept does not keep the whole message with it."""
    envelope = pickle.loads(blob[:meta_nbytes].numpy().tobytes())
    data = blob[_aligned(meta_nbytes) :]

    def from_slot(leaf: Any) -> Any:
        if not isinstance(leaf, _Slot):
            return leaf
        return data[leaf.offset : leaf.offset + leaf.nbytes].clone().view(leaf.dtype).reshape(leaf.shape)

    return tree_map(from_slot, envelope)


class RemoteError(RuntimeError):
    """A peer reported that a value will not come, and why."""


class Kept:
    """Values fetched from other stages and held on this one.

    A value fetched while a request's block runs is held while any request
    that used it runs and dropped when the last of them finishes
    (`release`); a value fetched outside any request, the head at load, is
    held for the engine's life.
    """

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.users: dict[str, set] = {}
        self.pinned: set = set()

    def __contains__(self, provider: str) -> bool:
        return provider in self.values

    def get(self, provider: str, req: Optional[str]) -> Any:
        """The kept value, now also used by ``req``."""
        if req is not None and provider not in self.pinned:
            self.users.setdefault(provider, set()).add(req)
        return self.values[provider]

    def put(self, provider: str, value: Any, req: Optional[str]) -> None:
        self.values[provider] = value
        if req is None:
            self.pinned.add(provider)
            self.users.pop(provider, None)
        else:
            self.users.setdefault(provider, set()).add(req)

    def release(self, req: str) -> None:
        """``req`` is over: drop what only it was using."""
        for provider in [provider for provider, reqs in self.users.items() if req in reqs]:
            self.users[provider].discard(req)
            if not self.users[provider]:
                del self.users[provider]
                del self.values[provider]


class Link:
    """This rank's end of the request-and-reply wire to every other stage.

    Args:
        group: The gloo process group the stages share; ranks are group ranks.
        rank: This rank in the group.
        world: The group's size.
        resolver: ``provider -> value`` answering parameter and state requests
            from this rank's own modules, or ``None`` on a rank that answers none.
        timeout: Seconds a request waits before raising.
    """

    def __init__(
        self,
        group: Any,
        rank: int,
        world: int,
        resolver: Optional[Callable[[str], Any]] = None,
        timeout: float = TIMEOUT_S,
    ) -> None:
        self.group = group
        self.rank = rank
        self.world = world
        self.peers = [peer for peer in range(world) if peer != rank]
        self.resolver = resolver
        self.timeout = timeout
        self._condition = threading.Condition()
        # Ids someone is still waiting for; a reply to any other id is dropped
        # as it arrives, so a waiter that gave up leaves nothing behind.
        self._waiting: set[int] = set()
        self._replies: dict[int, tuple[bool, Any]] = {}
        self._next_request = 0
        # Parameters and module states fetched from their owners (see Kept).
        self.kept = Kept()
        self._out: dict[int, queue.Queue] = {peer: queue.Queue() for peer in self.peers}
        self._threads = []
        for peer in self.peers:
            for target in (self._send_loop, self._recv_loop):
                thread = threading.Thread(target=target, args=(peer,), daemon=True, name=f"pp-{target.__name__}-{peer}")
                thread.start()
                self._threads.append(thread)

    # Each loop handles one message per call of a method, so what a message
    # referenced is released when the method returns, before the loop blocks
    # for the next one; a thread waiting for a message holds none.

    def _send_loop(self, peer: int) -> None:
        while not self._send_next(peer):
            pass

    def _send_next(self, peer: int) -> bool:
        envelope = self._out[peer].get()
        header, blob = encode(envelope)
        dist.send(header, group=self.group, group_dst=peer, tag=_TAG)
        dist.send(blob, group=self.group, group_dst=peer, tag=_TAG)
        return envelope["kind"] == STOP

    def _recv_loop(self, peer: int) -> None:
        while not self._recv_next(peer):
            pass

    def _recv_next(self, peer: int) -> bool:
        header = torch.empty(2, dtype=torch.int64)
        dist.recv(header, group=self.group, group_src=peer, tag=_TAG)
        meta_nbytes, data_nbytes = (int(n) for n in header)
        blob = torch.empty(_aligned(meta_nbytes) + data_nbytes, dtype=torch.uint8)
        dist.recv(blob, group=self.group, group_src=peer, tag=_TAG)
        envelope = decode(blob, meta_nbytes)
        kind = envelope["kind"]
        if kind == STOP:
            return True
        if kind == REQUEST:
            self._answer(peer, envelope)
        elif kind == REPLY:
            self._file_reply(envelope["id"], envelope["ok"], envelope["value"])
        return False

    def _file_reply(self, request_id: int, ok: bool, value: Any) -> None:
        """Hand a reply to its waiter, or drop it when nobody is waiting any more."""
        with self._condition:
            if request_id in self._waiting:
                self._replies[request_id] = (ok, value)
                self._condition.notify_all()

    def _answer(self, peer: int, envelope: dict) -> None:
        """Answer a parameter or state request from this rank's modules.

        Runs on the receive thread. The host copy goes on a stream of its own:
        on the forward's stream it would queue behind the forward's own work,
        which may be waiting on the peer whose forward is waiting on this reply.
        """
        reply = {"kind": REPLY, "id": envelope["id"]}
        try:
            if self.resolver is None:
                raise AttributeError(f"stage {self.rank} answers no parameter requests")
            value = self.resolver(envelope["provider"])
            device = _cuda_device(value)
            if device is not None:
                # The receive thread's current device is the process's first,
                # which need not be this stage's.
                with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device)):
                    value = to_host(value)
                    torch.cuda.current_stream().synchronize()
            else:
                value = to_host(value)
            reply.update(ok=True, value=value)
        except Exception as exception:
            reply.update(ok=False, value=f"{type(exception).__name__}: {exception}")
        self._out[peer].put(reply)

    def request(self, peer: int, provider: str, timeout: Optional[float] = None) -> Any:
        """Ask ``peer`` for ``provider`` (a parameter or a module's state) and wait for it."""
        with self._condition:
            request_id = self._next_request
            self._next_request += 1
            self._waiting.add(request_id)
        try:
            self._out[peer].put({"kind": REQUEST, "id": request_id, "provider": provider})
            deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
            with self._condition:
                while request_id not in self._replies:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RemoteError(f"stage {self.rank} waited {self.timeout:.0f}s for {provider!r} from stage {peer}")
                    self._condition.wait(remaining)
                ok, value = self._replies.pop(request_id)
        finally:
            with self._condition:
                self._waiting.discard(request_id)
                self._replies.pop(request_id, None)
        if not ok:
            raise RemoteError(f"stage {peer} could not answer {provider!r}: {value}")
        return value

    def drop(self, req: str) -> None:
        """Forget what was kept for a finished request."""
        self.kept.release(req)

    def close(self) -> None:
        """Stop the threads: each peer's receive loop is told to return, and the
        senders return after delivering that. For tests; an engine's worker
        process exits with its daemon threads."""
        for peer in self.peers:
            self._out[peer].put({"kind": STOP})
        for thread in self._threads:
            thread.join(timeout=self.timeout)
