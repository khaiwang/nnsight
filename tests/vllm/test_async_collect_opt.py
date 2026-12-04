"""CPU unit tests for AsyncLLM collect batching, CUDA-only sync, and zero-save fast path."""

from __future__ import annotations

import asyncio
import pickle
from types import SimpleNamespace

import pytest
import torch

from nnsight.modeling.vllm.registration import _code_uses_name
from nnsight.modeling.vllm.wire import pack, raw


def _make_reply(entries: dict[str, dict]) -> dict:
    meta, buffers = pack(entries)
    return {"meta": meta, "buffers": raw(buffers)}


class _FakeAsyncEngine:
    def __init__(self, delay: float = 0.0, fail_once: bool = False) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self.delay = delay
        self.fail_once = fail_once
        self.in_flight_started = asyncio.Event()
        self.release_first = asyncio.Event()
        self._first = True

    async def collective_rpc(self, method: str, args: tuple = ()) -> list:
        self.calls.append((method, args))
        if self._first and self.delay < 0:
            self._first = False
            self.in_flight_started.set()
            await self.release_first.wait()
        elif self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("boom")
        ids = args[0]
        payload = {
            rid: {
                "error": None,
                "saves": {"v": torch.tensor([int(rid.split("-")[1])])},
                "registered": {},
                "sequences": {0: {"saves": {"v": torch.tensor([int(rid.split("-")[1])])}, "registered": {}}},
            }
            for rid in ids
        }
        return [_make_reply(payload), None]


def _import_acollect():
    # engine.py imports vllm.v1.engine.llm_engine; provide a stub when running
    # on a CPU-only test environment without vLLM installed.
    import sys
    import types

    if "vllm" not in sys.modules:
        try:
            import vllm  # noqa: F401
        except ImportError:
            for mod_name in ("vllm", "vllm.v1", "vllm.v1.engine", "vllm.v1.engine.llm_engine"):
                mod = types.ModuleType(mod_name)
                if mod_name == "vllm.v1.engine.llm_engine":
                    mod.LLMEngine = type("LLMEngine", (), {})
                sys.modules[mod_name] = mod
    from nnsight.modeling.vllm.engines.engine import acollect

    return acollect


def test_acollect_coalesces_same_tick():
    acollect = _import_acollect()

    async def run():
        eng = _FakeAsyncEngine()
        results = await asyncio.gather(*(acollect(eng, f"req-{i}") for i in range(8)))
        assert len(eng.calls) == 1
        method, args = eng.calls[0]
        assert method == "collect_nnsight"
        assert len(args) == 2  # no pickled outputs when output=None
        assert args[0] == [f"req-{i}" for i in range(8)]
        for i, res in enumerate(results):
            assert res["saves"]["v"].item() == i

    asyncio.run(run())


def test_acollect_coalesces_in_flight_wave():
    acollect = _import_acollect()

    async def run():
        eng = _FakeAsyncEngine(delay=-1.0)
        first = asyncio.create_task(acollect(eng, "req-0"))
        await eng.in_flight_started.wait()
        # Submit 5 more while first RPC is in flight.
        wave2 = [asyncio.create_task(acollect(eng, f"req-{i}")) for i in range(1, 6)]
        await asyncio.sleep(0)
        eng.release_first.set()
        r0 = await first
        r_rest = await asyncio.gather(*wave2)
        assert len(eng.calls) == 2
        assert eng.calls[0][1][0] == ["req-0"]
        assert eng.calls[1][1][0] == [f"req-{i}" for i in range(1, 6)]
        assert r0["saves"]["v"].item() == 0
        assert [r["saves"]["v"].item() for r in r_rest] == [1, 2, 3, 4, 5]

    asyncio.run(run())


def test_acollect_passes_outputs_only_when_provided():
    acollect = _import_acollect()

    async def run():
        eng = _FakeAsyncEngine()
        r0, r1 = await asyncio.gather(
            acollect(eng, "req-0", output={"tok": 1}),
            acollect(eng, "req-1", output=None),
        )
        assert len(eng.calls) == 1
        args = eng.calls[0][1]
        assert len(args) == 3
        unpickled = pickle.loads(args[2])
        assert unpickled == {"req-0": {"tok": 1}}
        assert r0["saves"]["v"].item() == 0
        assert r1["saves"]["v"].item() == 1

    asyncio.run(run())


def test_acollect_error_propagation_and_recovery():
    acollect = _import_acollect()

    async def run():
        eng = _FakeAsyncEngine(fail_once=True)
        with pytest.raises(RuntimeError, match="boom"):
            await asyncio.gather(acollect(eng, "req-0"), acollect(eng, "req-1"))
        # Subsequent call recovers cleanly.
        res = await acollect(eng, "req-2")
        assert res["saves"]["v"].item() == 2

    asyncio.run(run())


def test_acollect_cancelled_waiter_does_not_break_peers():
    acollect = _import_acollect()

    async def run():
        eng = _FakeAsyncEngine(delay=0.01)
        t0 = asyncio.create_task(acollect(eng, "req-0"))
        t1 = asyncio.create_task(acollect(eng, "req-1"))
        await asyncio.sleep(0)
        t0.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t0
        res1 = await t1
        assert res1["saves"]["v"].item() == 1

    asyncio.run(run())


def test_code_uses_name_detects_iter():
    def with_all():
        for _ in tracer.all():  # noqa: F821
            pass

    def with_iter():
        for _ in tracer.iter[:3]:  # noqa: F821
            pass

    def with_nested_iter():
        def inner():
            return tracer.iter[0]  # noqa: F821
        return inner

    assert not _code_uses_name(with_all.__code__, "iter")
    assert _code_uses_name(with_iter.__code__, "iter")
    assert _code_uses_name(with_nested_iter.__code__, "iter")


def test_has_cuda_tensor():
    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="cuda")

    # Inline check matching GPUModelRunner._has_cuda_tensor without importing vLLM runner.
    def has_cuda(value):
        stack = [value]
        seen = set()
        while stack:
            item = stack.pop()
            if isinstance(item, torch.Tensor):
                if item.device.type != "cpu":
                    return True
                continue
            if isinstance(item, (str, bytes, int, float, bool, type(None))):
                continue
            ident = id(item)
            if ident in seen:
                continue
            seen.add(ident)
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, (list, tuple, set)):
                stack.extend(item)
            elif hasattr(item, "__dict__"):
                stack.extend(vars(item).values())
        return False

    cpu_tree = {"r0": {"saves": {"a": torch.zeros(4)}, "registered": {"b": [torch.ones(2)]}}}
    assert not has_cuda(cpu_tree)

    # Cyclic object safety
    cyc = {}
    cyc["self"] = cyc
    assert not has_cuda(cyc)

    cuda_leaf = torch.zeros(2).as_subclass(_FakeCudaTensor)
    assert has_cuda({"r0": {"saves": {"x": cuda_leaf}}})
    assert has_cuda(SimpleNamespace(inner=[cuda_leaf]))
