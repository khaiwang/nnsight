"""Unit tests for selective WAITERS and deferred async backward PP exchange."""

from collections import deque
import linecache
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from nnsight import NNsight
from nnsight.intervention.coalesce import Coalescer
from nnsight.intervention.interleaver import Mediator
from nnsight.modeling.vllm.batching import VLLMBatcher
from nnsight.modeling.vllm.model_runners import GPUModelRunner as runner_module
from nnsight.modeling.vllm.model_runners.GPUModelRunner import (
    NNsightGPUModelRunner,
    Request,
    Requests,
)
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver
from nnsight.modeling.vllm.pp_transport import WAITERS, pack, unpack
from nnsight.modeling.vllm.tracer import VLLMTracer
from nnsight.tracing.tracer import _local, inc


class _FourStageModel(torch.nn.Module):
    def __init__(self, owned: int):
        super().__init__()
        self.owned = owned
        self.l0 = torch.nn.Identity()
        self.l1 = torch.nn.Identity()
        self.l2 = torch.nn.Identity()
        self.l3 = torch.nn.Identity()

    def forward(self, x):
        return getattr(self, f"l{self.owned}")(x)


class _InMemoryBwd:
    """In-memory stand-in for BackwardChannel recording every async send/recv."""

    def __init__(self, world: int):
        self.queues: dict[int, deque[list[tuple]]] = {dst: deque() for dst in range(world - 1)}
        self.send_counts: dict[int, int] = {dst: 0 for dst in range(world - 1)}
        self.reap_calls = 0

    def send(self, dst_local: int, entries: list[tuple]) -> None:
        # Round-trip through pack/unpack to verify serialization fidelity.
        self.queues[dst_local].append(unpack(pack(entries)))
        self.send_counts[dst_local] += 1

    def recv(self, src_local: int, device=None, *, dst_local: int) -> list[tuple]:
        assert self.queues[dst_local], f"no pending backward message for stage {dst_local}"
        return self.queues[dst_local].popleft()

    def reap(self) -> None:
        self.reap_calls += 1


class _StageProxy:
    """Minimal harness driving NNsightGPUModelRunner's PP helper methods on CPU."""

    def __init__(self, rank: int, world: int, module_map: PPModuleMap, bwd: _InMemoryBwd):
        self.rank = rank
        self.world = world
        self.device = torch.device("cpu")
        self.nnsight_pp = True
        link = SimpleNamespace(world=world, peers={r for r in range(world) if r != rank}, drop=lambda req: None)
        self.interleaver = PPInterleaver(module_map, link, local_rank=rank, device=self.device)
        self.raw = _FourStageModel(rank)
        self.nnsight_model = NNsight(self.raw, interleaver=self.interleaver)
        self.interleaver.batcher = VLLMBatcher(None)
        self.interleaver.shared = True
        self.interleaver.defer_exceptions = True
        self.interleaver.coalescer = Coalescer()
        self.nnsight_requests = Requests(
            enrol=self.interleaver.enrol,
            release=self.interleaver.finished,
            serve=self.interleaver.serve,
            reports=self._reports_saves,
            device=self.device,
        )
        self._pipeline_scheduled: list = []
        self._pipeline_waiters_queue: deque[set[int]] = deque()
        self._pipeline_pending_bwd: deque[set[str]] = deque()
        self._bwd = bwd
        self._pipeline_bwd = SimpleNamespace(
            send=bwd.send,
            recv=lambda src, dev=None: bwd.recv(src, dev, dst_local=rank),
            _check_error=lambda: None,
        )

    def _reports_saves(self, mediator):
        return self.rank == self.world - 1 or self.interleaver.workers[mediator].reports

    def _parked_on_later_stage(self, mediator):
        if self.rank == self.world - 1:
            return False
        pending = mediator.pending
        if pending is None or pending.provider is None:
            return False
        owner = self.interleaver.owner(pending.provider)
        if owner is None:
            return self.interleaver.module_map.is_shared(pending.provider)
        return owner > self.interleaver.local_rank

    _stage_needs_backward = NNsightGPUModelRunner._stage_needs_backward
    _drain_pending_backward = NNsightGPUModelRunner._drain_pending_backward
    _pipeline_workers = NNsightGPUModelRunner._pipeline_workers
    _close_step = NNsightGPUModelRunner._close_step


class _FourStagePipe:
    def __init__(self, monkeypatch, world: int = 4):
        if not getattr(_local, "depth", 0):
            inc()
        monkeypatch.setattr(runner_module, "loads", lambda payload, persistent_objects: payload)
        self.world = world
        self.monkeypatch = monkeypatch
        module_map = PPModuleMap(world)
        module_map.set_derived_owners({f"l{r}": r for r in range(world)})
        self.bwd = _InMemoryBwd(world)
        self.stages = [_StageProxy(r, world, module_map, self.bwd) for r in range(world)]

    def register_vectorized(self, reg_id: str, source: str):
        code = compile(source, "<pp-sel-test>", "exec")
        for s in self.stages:
            lcls = {"model": s.nnsight_model, "torch": torch, "tracer": object.__new__(VLLMTracer)}
            s.nnsight_requests.register(reg_id, Mediator(code, {}, lcls), {}, vectorized=True)

    def add_group_request(self, req_id: str, reg_id: str):
        for s in self.stages:
            req = Request(req_id)
            req.groups.append(reg_id)
            req.shelf[reg_id] = {"saves": {}, "error": None}
            s.nnsight_requests.requests[req_id] = req

    def add_trace_request(self, req_id: str, source: str):
        fname = f"<pp-trace-{req_id}-{len(linecache.cache)}>"
        linecache.cache[fname] = (len(source), None, source.splitlines(keepends=True), fname)
        code = compile(source, fname, "exec")
        for s in self.stages:
            lcls = {"model": s.nnsight_model, "torch": torch, "tracer": object.__new__(VLLMTracer)}
            req = Request(req_id)
            req.mediator = Mediator(code, {}, lcls)
            s.interleaver.enrol(req.mediator, req_id, 0)
            s.nnsight_requests.requests[req_id] = req

    def run_stage_forward(self, rank: int, spans: list[tuple[str, int]], x: torch.Tensor, fwd_dict=None, finished=None):
        s = self.stages[rank]
        pp_stub = SimpleNamespace(world_size=self.world, rank_in_group=rank, is_last_rank=(rank == self.world - 1))
        self.monkeypatch.setattr(runner_module, "get_pp_group", lambda: pp_stub)

        scheduled = [rid for rid, _ in spans]
        finished_ids = set(finished or ())
        if rank < self.world - 1 and s._pipeline_pending_bwd:
            from nnsight.modeling.vllm.vectorized import VectorMediator

            unlearned = {
                g.name
                for g in s.nnsight_requests.groups
                if isinstance(g, VectorMediator) and g.registration not in s.nnsight_requests.vectorized_known
            }
            s._drain_pending_backward(set(scheduled) | unlearned, max_inflight=self.world + 1)
        if finished_ids:
            s.nnsight_requests.harvest(finished_ids)

        incoming_waiters: set[int] = set()
        if fwd_dict is not None:
            incoming_waiters = set(fwd_dict.pop(WAITERS, ()))
            s.interleaver.receive(unpack(fwd_dict), forward=True)
            if rank == self.world - 1:
                s._pipeline_waiters_queue.append(incoming_waiters)
        s.interleaver.serve(s._pipeline_workers(scheduled))
        s.interleaver.mediators = []
        with s.interleaver:
            s.nnsight_requests.scope(s.nnsight_model, spans)
            out = s.raw.forward(x.clone())
            s._pipeline_scheduled = list(scheduled) + [g.name for g in s.nnsight_requests.groups]
            if rank < self.world - 1:
                step_reqs = list(s._pipeline_scheduled)
                s._close_step()
                need = s._stage_needs_backward(scheduled)
                waiters = incoming_waiters | ({rank} if need else set())
                sent = pack(s.interleaver.flush_forward())
                if waiters:
                    sent[WAITERS] = sorted(waiters)
                if need:
                    s._pipeline_pending_bwd.append(set(step_reqs))
                else:
                    for rid in step_reqs:
                        s.interleaver.arrived[rid] = s.interleaver.rounds.get(rid, 0)
                return out, sent
        return out, None

    def run_last_sample(self):
        s = self.stages[self.world - 1]
        pp_stub = SimpleNamespace(world_size=self.world, rank_in_group=self.world - 1, is_last_rank=True)
        self.monkeypatch.setattr(runner_module, "get_pp_group", lambda: pp_stub)
        entries = s.interleaver.flush_backward(s._pipeline_scheduled)
        waiters = s._pipeline_waiters_queue.popleft() if s._pipeline_waiters_queue else set()
        for dst in sorted(waiters):
            s._pipeline_bwd.send(dst, entries)
        s._close_step()

    def step_all(self, spans: list[tuple[str, int]], x: torch.Tensor, finished=None) -> torch.Tensor:
        h, fwd = x, None
        for r in range(self.world):
            h, fwd = self.run_stage_forward(r, spans, h, fwd, finished=finished)
        self.run_last_sample()
        return h


def test_vectorized_cross_stage_sends_backward_only_on_step0(monkeypatch):
    """After step 0 learns looped=True, vectorized W5 skips all backward comms across 4 stages."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    pipe.register_vectorized(
        "w5",
        """\
for _ in tracer.all():
    h0 = model.l0.output
    h2 = model.l2.output
    h2[-1:] += torch.where(h0[-1:, :1] > 0, torch.full_like(h2[-1:], 5.0), torch.zeros_like(h2[-1:]))
""",
    )
    pipe.add_group_request("r0", "w5")

    # Step 0 learns looped=True on stages 0 and 1 (stage 2 owns l2, so stage 2 never waits).
    y0 = pipe.step_all([("r0", 1)], torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(y0, torch.tensor([[6.0, 7.0]]))
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 0}

    # Steps 1..5: zero additional backward sends to ANY stage!
    for step in range(1, 6):
        val = 1.0 if step % 2 == 1 else -1.0
        y = pipe.step_all([("r0", 1)], torch.tensor([[val, 0.0]]))
        expected = torch.tensor([[val + 5.0, 5.0]] if val > 0 else [[val, 0.0]])
        assert torch.allclose(y, expected)
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 0}


def test_per_request_backward_dependency_pipelined_across_microbatches(monkeypatch):
    """Stage 0 reads stage 3 at step 0 and steers stage 0 at step 1 while MB2 runs in between."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    block = """\
with model.iter[0]:
    late_val = model.l3.output
with model.iter[1]:
    model.l0.output[:] += late_val
"""
    pipe.add_trace_request("mb1", block)
    pipe.add_trace_request("mb2", block)

    # Interleaved pipeline: stage 0 runs MB1 step 0, then IMMEDIATELY runs MB2 step 0
    # BEFORE stage 3 finishes MB1 step 0!
    h1, fwd1 = pipe.run_stage_forward(0, [("mb1", 1)], torch.tensor([[2.0, 3.0]]))
    h2, fwd2 = pipe.run_stage_forward(0, [("mb2", 1)], torch.tensor([[10.0, 20.0]]))
    assert len(pipe.stages[0]._pipeline_pending_bwd) == 2

    # Finish MB1 through stages 1..3 + sample (posts async backward send for MB1).
    for r in (1, 2, 3):
        h1, fwd1 = pipe.run_stage_forward(r, [("mb1", 1)], h1, fwd1)
    pipe.run_last_sample()

    # Now MB1 returns to stage 0 for step 1: stage 0 lazily drains ONLY MB1's backward
    # payload (NOT MB2's, which hasn't even finished stage 3 yet!) and adds late_val!
    h1_s1, fwd1_s1 = pipe.run_stage_forward(0, [("mb1", 1)], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(h1_s1, torch.tensor([[3.0, 4.0]]))
    assert len(pipe.stages[0]._pipeline_pending_bwd) == 1  # MB2 still pending!

    # Finish MB2 step 0 through stages 1..3 + sample, then run MB2 step 1 on stage 0.
    for r in (1, 2, 3):
        h2, fwd2 = pipe.run_stage_forward(r, [("mb2", 1)], h2, fwd2)
    pipe.run_last_sample()
    h2_s1, _ = pipe.run_stage_forward(0, [("mb2", 1)], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(h2_s1, torch.tensor([[11.0, 21.0]]))
    assert len(pipe.stages[0]._pipeline_pending_bwd) == 0


def test_skipped_step_then_waiting_step_keeps_arrived_aligned(monkeypatch):
    """A request that skips backward on step 0 and reads stage 3 on step 1 stays round-aligned."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    block = """\
with model.iter[0]:
    model.l0.output[:] += 1.0
with model.iter[1]:
    late = model.l3.output
with model.iter[2]:
    model.l0.output[:] += late
"""
    pipe.add_trace_request("r0", block)

    y0 = pipe.step_all([("r0", 1)], torch.tensor([[2.0, 3.0]]))
    assert torch.allclose(y0, torch.tensor([[3.0, 4.0]]))
    # Step 0 only touched l0: zero backward sends!
    assert pipe.bwd.send_counts == {0: 0, 1: 0, 2: 0}

    y1 = pipe.step_all([("r0", 1)], torch.tensor([[5.0, 6.0]]))
    assert torch.allclose(y1, torch.tensor([[5.0, 6.0]]))
    # Step 1 read l3 on stages 0, 1, 2.
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 1}

    y2 = pipe.step_all([("r0", 1)], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(y2, torch.tensor([[6.0, 7.0]]))
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 1}
