"""PPInterleaver + VectorMediator: multi-step looping vectorized edits under PP.

Regression tests for the bug where a looping vectorized edit (`for _ in tracer.all():`)
parks its single-step `VectorMediator` on its first read at `iteration == 1` after
finishing step 0. When a later stage closes step 0 (`rounds[group.name] = 1`) and
subsequently runs `serve([group])` before `close([group])`, `PPInterleaver._produced`
must not treat step 1 of a single-step `GroupMediator` as produced by earlier stages.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from nnsight import NNsight
from nnsight.intervention.coalesce import Coalescer
from nnsight.intervention.interleaver import Mediator
from nnsight.modeling.vllm.batching import VLLMBatcher
from nnsight.modeling.vllm.model_runners import GPUModelRunner as runner_module
from nnsight.modeling.vllm.model_runners.GPUModelRunner import Request, Requests
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver
from nnsight.modeling.vllm.tracer import VLLMTracer
from nnsight.tracing.tracer import _local, inc


class _TwoLayerModel(torch.nn.Module):
    def __init__(self, owns_early: bool, owns_late: bool):
        super().__init__()
        self.owns_early = owns_early
        self.owns_late = owns_late
        self.early = torch.nn.Identity()
        self.late = torch.nn.Identity()

    def forward(self, x):
        if self.owns_early:
            x = self.early(x)
        if self.owns_late:
            x = self.late(x)
        return x


class _FakePipeline:
    """Two-stage in-memory PP harness running identical Requests + PPInterleaver on stages 0 & 1."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(runner_module, "loads", lambda payload, persistent_objects: payload)
        module_map = PPModuleMap(2)
        module_map.set_derived_owners({"early": 0, "late": 1})
        self.stages = []
        for rank in (0, 1):
            link = SimpleNamespace(world=2, peers={1 - rank}, drop=lambda req: None)
            interleaver = PPInterleaver(module_map, link, local_rank=rank, device=torch.device("cpu"))
            raw = _TwoLayerModel(owns_early=(rank == 0), owns_late=(rank == 1))
            model = NNsight(raw, interleaver=interleaver)
            interleaver.batcher = VLLMBatcher(None)
            interleaver.shared = True
            interleaver.defer_exceptions = True
            interleaver.coalescer = Coalescer()
            requests = Requests(
                enrol=interleaver.enrol,
                release=interleaver.finished,
                serve=interleaver.serve,
                device=torch.device("cpu"),
            )
            self.stages.append((raw, model, interleaver, requests))

    def register(self, reg_id: str, source: str, extra_lcls: dict | None = None):
        code = compile(source, "<pp-vec-test>", "exec")
        for _, model, _, requests in self.stages:
            lcls = {"model": model, "torch": torch, "tracer": object.__new__(VLLMTracer)}
            if extra_lcls:
                lcls.update(extra_lcls)
            template = Mediator(code, {}, lcls)
            requests.register(reg_id, template, {}, vectorized=True)

    def add_request(self, req_id: str, reg_id: str):
        for _, _, _, requests in self.stages:
            req = Request(req_id)
            req.groups.append(reg_id)
            req.shelf[reg_id] = {"saves": {}, "error": None}
            requests.requests[req_id] = req

    def step(self, spans: list[tuple[str, int]], x: torch.Tensor) -> torch.Tensor:
        """Run one full 2-stage PP step: stage 0 forward -> forward payload -> stage 1 forward -> backward broadcast."""
        scheduled = [rid for rid, _ in spans]
        # Stage 0
        raw0, model0, il0, reqs0 = self.stages[0]
        il0.serve([m for rid in scheduled for m in reqs0.requests[rid].workers()] + list(reqs0.groups))
        il0.mediators = []
        with il0:
            reqs0.scope(model0, spans)
            h = raw0.forward(x.clone())
            sched0 = list(scheduled) + [g.name for g in reqs0.groups]
            for rid in sched0:
                il0.rounds[rid] = il0.rounds.get(rid, 0) + 1
            fwd = il0.flush_forward()

        # Stage 1
        raw1, model1, il1, reqs1 = self.stages[1]
        il1.receive(fwd, forward=True)
        il1.serve([m for rid in scheduled for m in reqs1.requests[rid].workers()] + list(reqs1.groups))
        il1.mediators = []
        with il1:
            reqs1.scope(model1, spans)
            out = raw1.forward(h)
            sched1 = list(scheduled) + [g.name for g in reqs1.groups]
        bwd = il1.flush_backward(sched1)
        for rid in sched1:
            il1.rounds[rid] = il1.rounds.get(rid, 0) + 1
        il0.receive(bwd, forward=False)
        return out

    def harvest(self, finished: set[str]):
        for _, _, _, reqs in self.stages:
            reqs.harvest(finished)


CROSS_STAGE_MONITOR = """\
for _ in tracer.all():
    h0 = model.early.output
    score = h0[-1:, 0]
    h1 = model.late.output
    delta = torch.full_like(h1[-1:], 10.0)
    h1[-1:] += torch.where(score.unsqueeze(-1) > 0.0, delta, torch.zeros_like(delta))
"""

STAGE0_ONLY_STEER = """\
for _ in tracer.all():
    h0 = model.early.output
    h0[:] += 5.0
"""


def test_pp_vectorized_cross_stage_monitor_multi_step(monkeypatch):
    """Cross-stage looping vectorized edit (stage 0 read -> stage 1 conditional edit) runs cleanly across steps."""
    if not getattr(_local, "depth", 0):
        inc()
    if True:
        pipe = _FakePipeline(monkeypatch)
        pipe.register("mon", CROSS_STAGE_MONITOR)
        pipe.add_request("r0", "mon")
        pipe.add_request("r1", "mon")

        # Step 0 (prefill: r0 has 2 tokens, r1 has 1 token; r0 last token > 0 triggers +10, r1 < 0 does not)
        x0 = torch.tensor([[0.0, 0.0], [1.0, 2.0], [-1.0, 3.0]])
        y0 = pipe.step([("r0", 2), ("r1", 1)], x0)
        assert torch.allclose(y0[1], torch.tensor([11.0, 12.0]))
        assert torch.allclose(y0[2], torch.tensor([-1.0, 3.0]))

        # Step 1 (decode: 1 token each; now r0 < 0, r1 > 0)
        x1 = torch.tensor([[-2.0, 1.0], [3.0, 4.0]])
        y1 = pipe.step([("r0", 1), ("r1", 1)], x1)
        assert torch.allclose(y1[0], torch.tensor([-2.0, 1.0]))
        assert torch.allclose(y1[1], torch.tensor([13.0, 14.0]))

        # Step 2 (decode: both > 0)
        x2 = torch.tensor([[0.5, 0.5], [1.5, 1.5]])
        y2 = pipe.step([("r0", 1), ("r1", 1)], x2)
        assert torch.allclose(y2[0], torch.tensor([10.5, 10.5]))
        assert torch.allclose(y2[1], torch.tensor([11.5, 11.5]))

        pipe.harvest({"r0", "r1"})

        for rank, (_, _, _, reqs) in enumerate(pipe.stages):
            assert reqs.vectorized["mon"] is True, f"stage {rank} failed to record looped=True"
            for rid in ("r0", "r1"):
                req = reqs.requests.get(rid)
                if req is not None:
                    err = req.harvested.get("mon", {}).get("error")
                    assert err is None, f"stage {rank} r0 had error: {err}"


def test_pp_vectorized_earlier_stage_only_multi_step(monkeypatch):
    """Looping vectorized edit touching only an earlier stage (like PP=4 layer 40 on stage 2 seen from stage 3)."""
    if not getattr(_local, "depth", 0):
        inc()
    if True:
        pipe = _FakePipeline(monkeypatch)
        pipe.register("steer0", STAGE0_ONLY_STEER)
        pipe.add_request("r0", "steer0")

        y0 = pipe.step([("r0", 2)], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        assert torch.allclose(y0, torch.tensor([[6.0, 7.0], [8.0, 9.0]]))

        y1 = pipe.step([("r0", 1)], torch.tensor([[10.0, 20.0]]))
        assert torch.allclose(y1, torch.tensor([[15.0, 25.0]]))

        pipe.harvest({"r0"})
        for rank, (_, _, _, reqs) in enumerate(pipe.stages):
            assert reqs.vectorized["steer0"] is True, f"stage {rank} failed to record looped=True"
            req = reqs.requests.get("r0")
            if req is not None:
                err = req.harvested.get("steer0", {}).get("error")
                assert err is None, f"stage {rank} r0 had error: {err}"
