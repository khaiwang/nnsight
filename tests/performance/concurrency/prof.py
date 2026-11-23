"""Per-step wall-clock accounting for an in-process vLLM engine.

Wraps methods at class level and accumulates time into named buckets. A step is
``execute_model`` + ``sample_tokens``; each ends with a CUDA synchronize so the
step time includes the GPU work it launched. Buckets nest (worker time is inside
handle time), so the report subtracts.

Use with ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` so the runner lives in this process.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import torch

ACC: dict[str, float] = {}
CNT: dict[str, int] = {}
STEPS: list[dict] = []
#: Whole-trace buckets (client-side serialization, engine run, collection), seconds.
TRACE: dict[str, float] = {}
SYNC = True


def _wrap(cls: Any, name: str, bucket: str, acc: dict | None = None) -> None:
    inner = getattr(cls, name)
    into = ACC if acc is None else acc

    def timed(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            into[bucket] = into.get(bucket, 0.0) + time.perf_counter() - start
            CNT[bucket] = CNT.get(bucket, 0) + 1

    timed.__wrapped__ = inner
    static = isinstance(vars(cls).get(name), staticmethod)
    setattr(cls, name, staticmethod(timed) if static else timed)


def _wrap_step(cls: Any) -> None:
    execute, sample = cls.execute_model, cls.sample_tokens

    def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        ACC.clear()
        CNT.clear()
        if SYNC:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = execute(self, scheduler_output, *args, **kwargs)
        cpu = time.perf_counter()
        if SYNC:
            torch.cuda.synchronize()
        ACC["forward_cpu"] = cpu - start
        ACC["forward"] = time.perf_counter() - start
        tokens = scheduler_output.num_scheduled_tokens
        ACC["_rows"] = len(tokens)
        ACC["_tokens"] = sum(tokens.values())
        return out

    def sample_tokens(self: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        out = sample(self, *args, **kwargs)
        if SYNC:
            torch.cuda.synchronize()
        ACC["sample"] = time.perf_counter() - start
        if "_rows" in ACC:
            STEPS.append({**ACC, **{f"n_{k}": v for k, v in CNT.items()}})
        return out

    cls.execute_model, cls.sample_tokens = execute_model, sample_tokens


#: Runners built in this process (vLLM freezes the gc, so they cannot be found by a heap walk).
RUNNERS: list = []


def track(runner_cls: Any) -> None:
    load = runner_cls.load_model

    def load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        RUNNERS.append(self)
        return load(self, *args, **kwargs)

    runner_cls.load_model = load_model


def install(runner_cls: Any, nnsight: bool = True) -> None:
    track(runner_cls)
    _wrap_step(runner_cls)
    if not nnsight:
        return
    from nnsight.intervention.interleaver import Interleaver, Mediator
    from nnsight.modeling.vllm.batching import VLLMBatcher
    from nnsight.modeling.vllm.interleaver import VLLMInterleaver
    from nnsight.modeling.vllm.model_runners.GPUModelRunner import Requests

    inner = VLLMInterleaver.handle

    def handle(self: Any, provider: str, value: Any) -> Any:
        # Visits nobody waits on go to their own bucket: with any worker present
        # every module of the model makes one, and that cost is per module, not per request.
        bucket = "handle" if provider in self.parked or provider in self.observers else "handle_pass"
        start = time.perf_counter()
        try:
            return inner(self, provider, value)
        finally:
            ACC[bucket] = ACC.get(bucket, 0.0) + time.perf_counter() - start
            CNT[bucket] = CNT.get(bucket, 0) + 1

    VLLMInterleaver.handle = handle
    _wrap(Mediator, "switch", "worker")
    _wrap(VLLMBatcher, "narrow", "narrow")
    _wrap(VLLMBatcher, "widen", "widen")
    _wrap(Requests, "scope", "scope")
    _wrap(Requests, "add", "add")
    from vllm import LLM
    from nnsight.modeling.vllm.vllm import VLLM

    _wrap(VLLM, "_attach_mediators", "attach", TRACE)
    _wrap(VLLM, "_collect", "client_collect", TRACE)
    _wrap(LLM, "generate", "engine_generate", TRACE)
    _wrap(runner_cls, "collect_nnsight", "worker_collect", TRACE)


def summarize(steps: list[dict]) -> dict:
    """Median per-step milliseconds, prefill (first step) and decode steps apart."""
    def med(rows: list[dict], key: str) -> float:
        return round(1e3 * statistics.median(r.get(key, 0.0) for r in rows), 3) if rows else 0.0

    out = {}
    most = max(s["_rows"] for s in steps)
    groups = {
        "prefill": [s for s in steps if s["_tokens"] > s["_rows"]],
        "decode": [s for s in steps if s["_tokens"] == s["_rows"] and s["_rows"] == most],
    }
    for name, rows in groups.items():
        if not rows:
            continue
        out[name] = {
            "steps": len(rows),
            "rows": int(statistics.median(r["_rows"] for r in rows)),
            "tokens": int(statistics.median(r["_tokens"] for r in rows)),
            "step_ms": round(med(rows, "forward") + med(rows, "sample"), 3),
            "forward_ms": med(rows, "forward"),
            "forward_cpu_ms": med(rows, "forward_cpu"),
            "sample_ms": med(rows, "sample"),
            "handle_ms": med(rows, "handle"),
            "handle_pass_ms": med(rows, "handle_pass"),
            "n_handle": int(statistics.median(r.get("n_handle", 0) for r in rows)),
            "n_handle_pass": int(statistics.median(r.get("n_handle_pass", 0) for r in rows)),
            "worker_ms": med(rows, "worker"),
            "narrow_ms": med(rows, "narrow"),
            "widen_ms": med(rows, "widen"),
            "scope_ms": med(rows, "scope"),
            "add_ms": med(rows, "add"),
            "n_switch": int(statistics.median(r.get("n_worker", 0) for r in rows)),
        }
    return out
