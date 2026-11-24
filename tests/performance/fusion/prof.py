"""Wall-clock buckets for one local trace.

Wraps nnsight methods at class level and accumulates the time spent in each. The
buckets nest: ``execute`` contains ``interleave``, which contains ``assemble``
(tokenize and pad) and the forward; the forward contains ``served`` (a worker's
visit at a site, `Mediator.handle`), which contains ``worker`` (time inside the
block's greenlet, `Mediator.switch`), ``narrow`` and ``widen``. `report` subtracts.

With ``SYNC_WORKERS`` every switch into a worker is bracketed by
``torch.cuda.synchronize()``, so ``worker`` holds the GPU time of the kernels the
block launched rather than only the time to launch them. That mode changes the
total, so totals are taken from runs without it.
"""

from __future__ import annotations

import time
from typing import Any

import torch

ACC: dict[str, float] = {}
CNT: dict[str, int] = {}
SYNC_WORKERS = False
_installed = False


def _wrap(cls: Any, name: str, bucket: str, sync: bool = False) -> None:
    inner = getattr(cls, name)

    def timed(*args: Any, **kwargs: Any) -> Any:
        if sync and SYNC_WORKERS:
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            if sync and SYNC_WORKERS:
                torch.cuda.synchronize()
            ACC[bucket] = ACC.get(bucket, 0.0) + time.perf_counter() - start
            CNT[bucket] = CNT.get(bucket, 0) + 1

    timed.__wrapped__ = inner
    setattr(cls, name, timed)


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True
    from nnsight.intervention.batching import Batcher
    from nnsight.intervention.envoy import Envoy
    from nnsight.intervention.interleaver import Interleaver, Mediator
    from nnsight.intervention.tracer import InterleavingTracer

    _wrap(InterleavingTracer, "execute", "execute")
    _wrap(Envoy, "interleave", "interleave")
    _wrap(Batcher, "assemble", "assemble")
    _wrap(Interleaver, "__enter__", "start")
    _wrap(Mediator, "handle", "served")
    _wrap(Mediator, "switch", "worker", sync=True)
    _wrap(Batcher, "narrow", "narrow")
    _wrap(Batcher, "widen", "widen")
    try:
        from nnsight.intervention.fusion import FusedMediator
    except ImportError:
        return
    # The fused worker replaces `handle` (its `switch` calls the base one, wrapped above).
    _wrap(FusedMediator, "handle", "served")


def reset() -> None:
    ACC.clear()
    CNT.clear()


def report(wall: float) -> dict:
    """One trace's buckets in ms, exclusive of what they contain."""
    get = lambda key: ACC.get(key, 0.0)
    worker_started = get("start")  # workers run to their first park inside __enter__
    served = get("served")
    row = {
        "wall": wall,
        # Running the trace body: one Invoker (capture, scope snapshot, row count) per invoke.
        "collect": get("execute") - get("interleave"),
        # Tokenizing every invoke and padding them into one batch.
        "assemble": get("assemble"),
        # Inside the blocks' greenlets: block Python and the kernels it launches
        # (and, with SYNC_WORKERS, the GPU time of those kernels).
        "worker": get("worker"),
        "narrow": get("narrow"),
        "widen": get("widen"),
        # Serving a visit, minus the above: matching, the switch itself, bookkeeping.
        "serve_other": served + worker_started - get("worker") - get("narrow") - get("widen"),
    }
    # Everything else: the model's own forward, including the wait for the GPU to
    # finish at the closing synchronize, and capture of the outer `with`.
    row["rest"] = wall - sum(value for key, value in row.items() if key != "wall")
    row = {key: round(1e3 * value, 2) for key, value in row.items()}
    row["switches"] = CNT.get("worker", 0)
    return row
