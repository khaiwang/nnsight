"""The wire between pipeline stages.

One :class:`Link` per rank. A stage files what its block was served in a
serving buffer, and answers the other stages' requests for it: a request
names a worker, a location and which read of that location it is, and is
answered when the entry is there, held until it is filed, or refused once the
stage has finished the round the request belongs to without filing it.
Parameter and state reads are answered from the owner's modules by the same
thread. Nothing moves unasked.

Per peer there is one sender thread draining an outbound queue and one receive
thread answering requests and filing replies. Greenlets are switched only from
the forward thread, which blocks on a reply; that is safe because an answer
never waits on this rank's forward: an entry is filed before the forward
thread can block, and a request for an entry that will never be filed is
refused when the round ends.

A message is a header of two int64 (metadata bytes, tensor bytes) and one
uint8 blob: a pickle of the envelope with every tensor replaced by a
:class:`_Slot`, then the tensors' raw bytes at aligned offsets. Two messages
because a gloo receive needs its size first; the tensors are viewed in place
over the blob on arrival.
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

# What a stage waits at most for an answer; expiry turns a hang into an error
# naming the value and its owner.
TIMEOUT_S = float(os.environ.get("NNSIGHT_PP_TIMEOUT", 60.0))

_ALIGN = 64
_TAG = 0

PULL = "pull"  # a worker's read of a location: {id, req, ordinal, provider, k, step}
PARAM = "param"  # a parameter or state read: {id, provider}
CACHE = "cache"  # a worker's cache observations on the owner: {id, req, ordinal}
RELEASE = "release"  # the sender is done with a request: {req}
REPLY = "reply"  # {id, ok, value}
STOP = "stop"


class _Slot:
    """A tensor's dtype, shape and byte range in the blob, standing in for it
    inside the pickled envelope."""

    def __init__(self, dtype: torch.dtype, shape: tuple, offset: int, nbytes: int) -> None:
        self.dtype = dtype
        self.shape = shape
        self.offset = offset
        self.nbytes = nbytes


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


def encode(envelope: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """``(header, blob)`` for ``envelope``; every tensor in it must be on the host."""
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
    """The envelope back, its tensors viewed over ``blob`` in place."""
    envelope = pickle.loads(blob[:meta_nbytes].numpy().tobytes())
    data = blob[_aligned(meta_nbytes) :]

    def from_slot(leaf: Any) -> Any:
        if not isinstance(leaf, _Slot):
            return leaf
        return data[leaf.offset : leaf.offset + leaf.nbytes].view(leaf.dtype).reshape(leaf.shape)

    return tree_map(from_slot, envelope)


def to_host(value: Any) -> Any:
    """``value`` with every tensor copied to the host, on the calling thread's stream."""
    return tree_map(lambda t: t.detach().to("cpu", copy=True) if isinstance(t, torch.Tensor) else t, value)


class RemoteError(RuntimeError):
    """A peer refused a request, and why."""


class Link:
    """This rank's end of the wire to every other stage.

    Args:
        group: The gloo process group the stages share; ranks are group ranks.
        rank: This rank in the group.
        world: The group's size.
        resolver: ``provider -> value`` answering parameter and state requests
            from this rank's own modules, or ``None`` on a rank that answers none.
        timeout: Seconds a request waits for its answer before raising.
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
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        # The serving buffer: (request, worker ordinal, provider, read index)
        # -> the value and the peers that have not asked for it yet.
        self._buffer: dict[tuple, dict] = {}
        # (request, worker ordinal) -> the worker's cache observations, in order.
        self._cache: dict[tuple, list] = {}
        # A request held until its entry is filed: key -> [(peer, id, step)].
        self._held: dict[tuple, list] = {}
        # Request id -> rounds this stage has finished for it (see round_done).
        self._rounds: dict[str, int] = {}
        # (request, worker ordinal) -> why that worker failed here.
        self._failed: dict[tuple, str] = {}
        # Request id -> ranks done with it; entries are dropped when all are.
        self._released: dict[str, set] = {}
        self._replies: dict[int, tuple[bool, Any]] = {}
        self._next_request = 0
        # (request id, provider) -> a parameter or state kept for the request's life.
        self.kept: dict[tuple, Any] = {}
        self._out: dict[int, queue.Queue] = {peer: queue.Queue() for peer in self.peers}
        self._threads = []
        for peer in self.peers:
            for target in (self._send_loop, self._recv_loop):
                thread = threading.Thread(target=target, args=(peer,), daemon=True, name=f"pp-{target.__name__}-{peer}")
                thread.start()
                self._threads.append(thread)

    # ------------------------------------------------------------ the owner

    def file(self, req: str, ordinal: int, provider: str, k: int, value: Any) -> None:
        """File the worker's ``k``-th read of ``provider`` (value on the host) and
        answer the peers already waiting for it."""
        key = (req, ordinal, provider, k)
        with self._lock:
            self._buffer[key] = {"value": value, "peers": set(self.peers)}
            waiting = self._held.pop(key, [])
            for peer, request_id, _ in waiting:
                self._reply(peer, request_id, True, value)
                self._took(key, peer)

    def file_cache(self, req: str, ordinal: int, provider: str, selected: Any, value: Any) -> None:
        """File a cache observation of the worker's, for the peers to ask for at the end."""
        with self._lock:
            self._cache.setdefault((req, ordinal), []).append(
                {"provider": provider, "selected": selected, "value": value}
            )

    def round_done(self, req: str, rounds: int) -> None:
        """This stage has finished ``rounds`` rounds of the request: a held
        request for a value of an earlier round was never filed and is refused."""
        with self._lock:
            self._rounds[req] = rounds
            for key in [key for key in self._held if key[0] == req]:
                kept = []
                for peer, request_id, step in self._held[key]:
                    if step < rounds:
                        self._reply(peer, request_id, False, f"'{key[2]}.i{step}' was requested but the model already ran past it")
                    else:
                        kept.append((peer, request_id, step))
                if kept:
                    self._held[key] = kept
                else:
                    del self._held[key]

    def fail(self, req: str, ordinal: int, message: str) -> None:
        """A worker failed here: every request for its values, held or to come, is refused."""
        with self._lock:
            self._failed[(req, ordinal)] = message
            for key in [key for key in self._held if key[:2] == (req, ordinal)]:
                for peer, request_id, _ in self._held.pop(key):
                    self._reply(peer, request_id, False, message)

    def finish(self, req: str) -> None:
        """This stage is done with the request; tell the peers, and drop what was
        filed for it once every stage is."""
        for peer in self.peers:
            self._out[peer].put({"kind": RELEASE, "req": req})
        with self._lock:
            self._released.setdefault(req, set()).add(self.rank)
            self._maybe_drop(req)
        for key in [key for key in self.kept if key[0] == req]:
            del self.kept[key]

    def _took(self, key: tuple, peer: int) -> None:
        entry = self._buffer.get(key)
        if entry is not None:
            entry["peers"].discard(peer)
            if not entry["peers"]:
                del self._buffer[key]

    def _maybe_drop(self, req: str) -> None:
        if len(self._released.get(req, ())) < self.world:
            return
        for store in (self._buffer, self._held):
            for key in [key for key in store if key[0] == req]:
                del store[key]
        for key in [key for key in self._cache if key[0] == req]:
            del self._cache[key]
        self._rounds.pop(req, None)
        self._released.pop(req, None)
        for key in [key for key in self._failed if key[0] == req]:
            del self._failed[key]

    def _reply(self, peer: int, request_id: int, ok: bool, value: Any) -> None:
        self._out[peer].put({"kind": REPLY, "id": request_id, "ok": ok, "value": value})

    # ----------------------------------------------------------- the reader

    def _ask(self, peer: int, envelope: dict, what: str) -> Any:
        with self._lock:
            request_id = self._next_request
            self._next_request += 1
        self._out[peer].put({**envelope, "id": request_id})
        deadline = time.monotonic() + self.timeout
        with self._condition:
            while request_id not in self._replies:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RemoteError(f"stage {self.rank} waited {self.timeout:.0f}s for {what} from stage {peer}")
                self._condition.wait(remaining)
            ok, value = self._replies.pop(request_id)
        if not ok:
            raise RemoteError(value)
        return value

    def pull(self, owner: int, req: str, ordinal: int, provider: str, k: int, step: int) -> Any:
        """The worker's ``k``-th read of ``provider``, from its owner, waiting for it.

        Raises :class:`RemoteError` with the owner's reason when it refuses: the
        owner's worker failed, or the owner finished round ``step`` of the
        request without its worker reading that visit.
        """
        return self._ask(
            owner,
            {"kind": PULL, "req": req, "ordinal": ordinal, "provider": provider, "k": k, "step": step},
            f"{provider!r} of request {req!r}",
        )

    def request(self, peer: int, provider: str) -> Any:
        """Ask ``peer`` for ``provider`` (a parameter or a module's state) and wait for it."""
        return self._ask(peer, {"kind": PARAM, "provider": provider}, repr(provider))

    def pull_cache(self, owner: int, req: str, ordinal: int) -> list[dict]:
        """Every cache observation the owner filed for the worker, in order."""
        return self._ask(owner, {"kind": CACHE, "req": req, "ordinal": ordinal}, f"cache of request {req!r}")

    # ------------------------------------------------------------ the wire

    def _send_loop(self, peer: int) -> None:
        out = self._out[peer]
        while True:
            envelope = out.get()
            header, blob = encode(envelope)
            dist.send(header, group=self.group, group_dst=peer, tag=_TAG)
            dist.send(blob, group=self.group, group_dst=peer, tag=_TAG)
            if envelope["kind"] == STOP:
                return

    def _recv_loop(self, peer: int) -> None:
        while True:
            header = torch.empty(2, dtype=torch.int64)
            dist.recv(header, group=self.group, group_src=peer, tag=_TAG)
            meta_nbytes, data_nbytes = (int(n) for n in header)
            blob = torch.empty(_aligned(meta_nbytes) + data_nbytes, dtype=torch.uint8)
            dist.recv(blob, group=self.group, group_src=peer, tag=_TAG)
            envelope = decode(blob, meta_nbytes)
            kind = envelope["kind"]
            if kind == STOP:
                return
            if kind == PULL:
                self._answer_pull(peer, envelope)
            elif kind == PARAM:
                self._answer_param(peer, envelope)
            elif kind == CACHE:
                with self._lock:
                    items = list(self._cache.get((envelope["req"], envelope["ordinal"]), ()))
                self._reply(peer, envelope["id"], True, items)
            elif kind == RELEASE:
                with self._lock:
                    self._released.setdefault(envelope["req"], set()).add(peer)
                    self._maybe_drop(envelope["req"])
            elif kind == REPLY:
                with self._condition:
                    self._replies[envelope["id"]] = (envelope["ok"], envelope["value"])
                    self._condition.notify_all()

    def _answer_pull(self, peer: int, envelope: dict) -> None:
        """Answer from the buffer, refuse, or hold until the entry is filed."""
        req, ordinal, provider, k, step = (envelope[name] for name in ("req", "ordinal", "provider", "k", "step"))
        key = (req, ordinal, provider, k)
        with self._lock:
            entry = self._buffer.get(key)
            if entry is not None:
                self._reply(peer, envelope["id"], True, entry["value"])
                self._took(key, peer)
            elif (req, ordinal) in self._failed:
                self._reply(peer, envelope["id"], False, self._failed[(req, ordinal)])
            elif self._rounds.get(req, 0) > step:
                self._reply(peer, envelope["id"], False, f"'{provider}.i{step}' was requested but the model already ran past it")
            else:
                self._held.setdefault(key, []).append((peer, envelope["id"], step))

    def _answer_param(self, peer: int, envelope: dict) -> None:
        """Answer a parameter or state request from this rank's modules.

        The host copy goes on a stream of its own: on the forward's stream it
        would queue behind the forward's own sends, which wait on the peer whose
        forward is waiting on this reply.
        """
        try:
            if self.resolver is None:
                raise AttributeError(f"stage {self.rank} answers no parameter requests")
            value = self.resolver(envelope["provider"])
            if torch.cuda.is_available():
                with torch.cuda.stream(torch.cuda.Stream()):
                    value = to_host(value)
                    torch.cuda.current_stream().synchronize()
            else:
                value = to_host(value)
            self._reply(peer, envelope["id"], True, value)
        except Exception as exception:
            self._reply(peer, envelope["id"], False, f"stage {self.rank} could not answer {envelope['provider']!r}: {type(exception).__name__}: {exception}")

    def close(self) -> None:
        """Stop the threads: each peer's receive loop is told to return, and the
        senders return after delivering that. For tests; an engine's worker
        process exits with its daemon threads."""
        for peer in self.peers:
            self._out[peer].put({"kind": STOP})
        for thread in self._threads:
            thread.join(timeout=self.timeout)
