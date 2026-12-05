"""Unit tests for selective WAITERS and deferred async backward PP exchange."""

from collections import deque
import linecache
import multiprocessing as mp
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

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
from nnsight.modeling.vllm.pp_transport import VALUE, WAITERS, BackwardChannel, pack, unpack
from nnsight.modeling.vllm.tracer import VLLMTracer
from nnsight.modeling.vllm.vectorized import VectorMediator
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

    def send_many(self, dst_locals: list[int], entries: list[tuple]) -> None:
        for dst in dst_locals:
            filtered = [e for e in entries if e[1] > dst]
            self.queues[dst].append(unpack(pack(filtered)))
            self.send_counts[dst] += 1

    def recv(self, src_local: int, device=None, *, dst_local: int) -> list[tuple]:
        assert self.queues[dst_local], f"no pending backward message for stage {dst_local}"
        return self.queues[dst_local].popleft()

    def _check_error(self) -> None:
        pass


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
            serve_group=self._group_needs_backward,
            device=self.device,
        )
        self._pipeline_scheduled: list = []
        self._pipeline_waiters_queue: deque[set[int]] = deque()
        self._pipeline_pending_bwd: deque[set[str]] = deque()
        self._pipeline_has_step: bool = False
        self._bwd = bwd
        self._pipeline_bwd = SimpleNamespace(
            send_many=bwd.send_many,
            recv=lambda src, dev=None: bwd.recv(src, dev, dst_local=rank),
            _check_error=bwd._check_error,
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

    _group_needs_backward = NNsightGPUModelRunner._group_needs_backward
    _stage_needs_backward = NNsightGPUModelRunner._stage_needs_backward
    _drain_pending_backward = NNsightGPUModelRunner._drain_pending_backward
    _pipeline_workers = NNsightGPUModelRunner._pipeline_workers
    _close_step = NNsightGPUModelRunner._close_step
    _pipeline_exchange_after_sampling = NNsightGPUModelRunner._pipeline_exchange_after_sampling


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

    def _pp_stub(self, rank: int):
        return SimpleNamespace(world_size=self.world, rank_in_group=rank, is_last_rank=(rank == self.world - 1))

    def register_group(self, reg_id: str, source: str, *, batched: bool = False, vectorized: bool = False):
        code = compile(source, "<pp-sel-test>", "exec")
        for s in self.stages:
            lcls = {"model": s.nnsight_model, "torch": torch, "tracer": object.__new__(VLLMTracer)}
            s.nnsight_requests.register(reg_id, Mediator(code, {}, lcls), {}, batched=batched, vectorized=vectorized)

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
        self.monkeypatch.setattr(runner_module, "get_pp_group", lambda: self._pp_stub(rank))

        scheduled = [rid for rid, _ in spans]
        finished_ids = set(finished or ())
        if rank < self.world - 1 and s._pipeline_pending_bwd:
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
        s.interleaver.serve(s._pipeline_workers(scheduled))
        s.interleaver.mediators = []
        with s.interleaver:
            s.nnsight_requests.scope(s.nnsight_model, spans)
            out = s.raw.forward(x.clone())
            if rank < self.world - 1:
                s._pipeline_scheduled = list(scheduled) + [g.name for g in s.nnsight_requests.groups]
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
                    for rid in scheduled:
                        s.interleaver.arrived[rid] = s.interleaver.rounds.get(rid, 0)
                return out, sent
            s._pipeline_scheduled = list(scheduled) + [g.name for g in s.nnsight_requests.groups]
            s._pipeline_waiters_queue.append(incoming_waiters)
            s._pipeline_has_step = True
        return out, None

    def run_last_sample(self):
        s = self.stages[self.world - 1]
        self.monkeypatch.setattr(runner_module, "get_pp_group", lambda: self._pp_stub(self.world - 1))
        if s._pipeline_has_step:
            s._pipeline_has_step = False
            s._pipeline_exchange_after_sampling()
            s._close_step()

    def collect_finished(self, finished: set[str]):
        """Mirror collect_nnsight's unlearned-group drain + harvest across all stages."""
        for rank, s in enumerate(self.stages):
            self.monkeypatch.setattr(runner_module, "get_pp_group", lambda: self._pp_stub(rank))
            if rank < self.world - 1 and finished and s._pipeline_pending_bwd:
                fin_unlearned = {
                    g.name
                    for g in s.nnsight_requests.groups
                    if isinstance(g, VectorMediator)
                    and g.registration not in s.nnsight_requests.vectorized_known
                    and any(r.named(finished) for r in g.members)
                }
                if fin_unlearned:
                    s._drain_pending_backward(fin_unlearned)
            s.nnsight_requests.harvest(finished)

    def step_all(self, spans: list[tuple[str, int]], x: torch.Tensor, finished=None) -> torch.Tensor:
        h, fwd = x, None
        for r in range(self.world):
            h, fwd = self.run_stage_forward(r, spans, h, fwd, finished=finished)
        self.run_last_sample()
        return h

    def assert_no_errors(self, reg_id: str, req_ids: list[str]):
        for rank, s in enumerate(self.stages):
            for rid in req_ids:
                req = s.nnsight_requests.requests.get(rid)
                if req is None:
                    continue
                shelf_err = req.shelf.get(reg_id, {}).get("error")
                harv_err = req.harvested.get(reg_id, {}).get("error")
                assert shelf_err is None, f"stage {rank} {rid} shelf error: {shelf_err}"
                assert harv_err is None, f"stage {rank} {rid} harvested error: {harv_err}"


def test_vectorized_cross_stage_sends_backward_only_on_step0_with_zero_errors(monkeypatch):
    """After step 0 learns looped=True, a vectorized cross-stage edit skips backward comms with zero errors on all stages."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    pipe.register_group(
        "monitor",
        """\
for _ in tracer.all():
    h0 = model.l0.output
    model.l0.output[:] += 1.0
    h2 = model.l2.output
    h2[-1:] += torch.where(h0[-1:, :1] > 0, torch.full_like(h2[-1:], 5.0), torch.zeros_like(h2[-1:]))
""",
        vectorized=True,
    )
    pipe.add_group_request("req0", "monitor")

    # Step 0 learns looped=True on stages 0 and 1 (stage 2 owns l2, so stage 2 never waits).
    y0 = pipe.step_all([("req0", 1)], torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(y0, torch.tensor([[7.0, 8.0]]))
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 0}

    # Steps 1..5: zero additional backward sends and zero errors on ANY stage.
    for step in range(1, 6):
        val = 1.0 if step % 2 == 1 else -1.0
        y = pipe.step_all([("req0", 1)], torch.tensor([[val, 0.0]]))
        expected = torch.tensor([[val + 6.0, 6.0]] if val > 0 else [[val + 1.0, 1.0]])
        assert torch.allclose(y, expected)
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 0}
    pipe.collect_finished({"req0"})
    pipe.assert_no_errors("monitor", ["req0"])
    for rank, s in enumerate(pipe.stages):
        assert s.nnsight_requests.vectorized["monitor"] is True, f"stage {rank} did not learn looped=True"


def test_batched_group_cross_stage_zero_backward_and_zero_errors(monkeypatch):
    """Non-vectorized batched=True group edits reading a later stage send zero backward and record zero errors."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    pipe.register_group(
        "batched_cross",
        """\
model.l0.output[:] += 1.0
h3 = model.l3.output
h3[:] += 2.0
""",
        batched=True,
        vectorized=False,
    )
    pipe.add_group_request("req0", "batched_cross")

    for _ in range(3):
        y = pipe.step_all([("req0", 1)], torch.tensor([[4.0, 5.0]]))
        assert torch.allclose(y, torch.tensor([[7.0, 8.0]]))
    assert pipe.bwd.send_counts == {0: 0, 1: 0, 2: 0}
    pipe.collect_finished({"req0"})
    pipe.assert_no_errors("batched_cross", ["req0"])


def test_single_step_vectorized_collect_learns_looped_across_all_stages(monkeypatch):
    """A 1-step request collected on an idle engine still drains step 0 so every stage learns looped=True."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    pipe.register_group(
        "looped_edit",
        """\
for _ in tracer.all():
    model.l0.output[:] += 1.0
    h2 = model.l2.output
    h2[:] += 0.0
""",
        vectorized=True,
    )
    pipe.add_group_request("short_req", "looped_edit")
    y0 = pipe.step_all([("short_req", 1)], torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(y0, torch.tensor([[2.0, 3.0]]))
    # Collect immediately with no following execute_model step.
    pipe.collect_finished({"short_req"})
    pipe.assert_no_errors("looped_edit", ["short_req"])
    for rank, s in enumerate(pipe.stages):
        assert s.nnsight_requests.vectorized["looped_edit"] is True, f"stage {rank} learned wrong looped flag"
        assert "looped_edit" in s.nnsight_requests.vectorized_known

    # Follow-up multi-step request must run stage 0's edit on every step with zero errors.
    pipe.add_group_request("long_req", "looped_edit")
    for _ in range(3):
        y = pipe.step_all([("long_req", 1)], torch.tensor([[1.0, 2.0]]))
        assert torch.allclose(y, torch.tensor([[2.0, 3.0]]))
    pipe.collect_finished({"long_req"})
    pipe.assert_no_errors("looped_edit", ["long_req"])
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 0}


def test_per_request_backward_dependency_pipelined_across_microbatches(monkeypatch):
    """Stage 0 reads stage 3 at step 0 and steers stage 0 at step 1 while a second microbatch overlaps."""
    pipe = _FourStagePipe(monkeypatch, world=4)
    block = """\
with model.iter[0]:
    late_val = model.l3.output
with model.iter[1]:
    model.l0.output[:] += late_val
"""
    pipe.add_trace_request("batch_a", block)
    pipe.add_trace_request("batch_b", block)

    # Stage 0 runs batch_a step 0, then immediately runs batch_b step 0 before stage 3 finishes batch_a.
    h1, fwd1 = pipe.run_stage_forward(0, [("batch_a", 1)], torch.tensor([[2.0, 3.0]]))
    h2, fwd2 = pipe.run_stage_forward(0, [("batch_b", 1)], torch.tensor([[10.0, 20.0]]))
    assert len(pipe.stages[0]._pipeline_pending_bwd) == 2

    # Complete batch_a step 0 through stages 1..3 + sample (posts async backward send).
    for r in (1, 2, 3):
        h1, fwd1 = pipe.run_stage_forward(r, [("batch_a", 1)], h1, fwd1)
    pipe.run_last_sample()

    # batch_a returns to stage 0 for step 1: stage 0 drains only batch_a's backward payload.
    h1_s1, _ = pipe.run_stage_forward(0, [("batch_a", 1)], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(h1_s1, torch.tensor([[3.0, 4.0]]))
    assert len(pipe.stages[0]._pipeline_pending_bwd) == 1

    # Complete batch_b step 0 through stages 1..3 + sample, then run batch_b step 1 on stage 0.
    for r in (1, 2, 3):
        h2, fwd2 = pipe.run_stage_forward(r, [("batch_b", 1)], h2, fwd2)
    pipe.run_last_sample()
    h2_s1, _ = pipe.run_stage_forward(0, [("batch_b", 1)], torch.tensor([[1.0, 1.0]]))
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
    pipe.add_trace_request("req0", block)

    y0 = pipe.step_all([("req0", 1)], torch.tensor([[2.0, 3.0]]))
    assert torch.allclose(y0, torch.tensor([[3.0, 4.0]]))
    assert pipe.bwd.send_counts == {0: 0, 1: 0, 2: 0}

    y1 = pipe.step_all([("req0", 1)], torch.tensor([[5.0, 6.0]]))
    assert torch.allclose(y1, torch.tensor([[5.0, 6.0]]))
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 1}

    y2 = pipe.step_all([("req0", 1)], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(y2, torch.tensor([[6.0, 7.0]]))
    assert pipe.bwd.send_counts == {0: 1, 1: 1, 2: 1}


def _gloo_bwd_worker(rank: int, port: int, result_q: mp.Queue):
    from datetime import timedelta
    import time

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        # Use a short 2s Gloo group timeout with 0.5s keepalive and a 3.5s idle
        # gap (longer than the Gloo timeout) to prove the channel survives idle.
        pair_group = dist.new_group(ranks=[0, 1], backend="gloo", timeout=timedelta(seconds=2.0))
        ch = BackwardChannel({0: pair_group}, [0, 1], local_rank=rank, device=torch.device("cpu"), keepalive_s=0.5)
        if rank == 1:
            # Message 0: includes an entry from stage 0 (must be filtered out) and stage 1.
            t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            ch.send_many(
                [0],
                [
                    (VALUE, 0, "req0", 0, "l0.output", torch.zeros(1)),
                    (VALUE, 1, "req0", 0, "l1.output", t),
                ],
            )
            # Message 1: trailing payload sent before an idle gap exceeding the 2s Gloo timeout.
            ch.send_many([0], [(VALUE, 1, "req_idle", 0, "l1.output", torch.ones(4))])
            time.sleep(3.5)
            # Message 2: normal post-idle payload must succeed cleanly.
            ch.send_many([0], [(VALUE, 1, "req_after_idle", 0, "l1.output", torch.full((4,), 7.0))])
            # Message 3: unpicklable object triggers sender error sentinel so receiver wakes instead of hanging.
            ch.send_many([0], [(VALUE, 1, "req0", 0, "l1.output", lambda x: x)])
            dist.barrier()
            # Error must remain latched permanently across subsequent checks.
            latched = False
            try:
                ch._check_error()
            except RuntimeError:
                latched = True
            latched_twice = False
            try:
                ch._check_error()
            except RuntimeError:
                latched_twice = True
            ch.close()
            result_q.put((rank, latched and latched_twice))
        else:
            got0 = ch.recv(1, torch.device("cpu"), timeout=5.0)
            assert len(got0) == 1 and got0[0][1] == 1 and got0[0][4] == "l1.output"
            assert torch.equal(got0[0][5], torch.arange(6, dtype=torch.float32).reshape(2, 3))
            # Sleep longer than the 2s Gloo group timeout; keepalive keeps the pair alive
            # and background receiver thread already absorbed Message 1.
            time.sleep(3.5)
            got1 = ch.try_recv(torch.device("cpu"))
            assert got1 is not None and len(got1) == 1 and torch.equal(got1[0][5], torch.ones(4))
            # Message 2: post-idle payload arrives cleanly.
            got2 = ch.recv(1, torch.device("cpu"), timeout=5.0)
            assert len(got2) == 1 and torch.equal(got2[0][5], torch.full((4,), 7.0))
            # Message 3: error sentinel wakes recv promptly.
            err_msg = None
            try:
                ch.recv(1, torch.device("cpu"), timeout=5.0)
            except RuntimeError as exc:
                err_msg = str(exc)
            # Bounded timeout when no further message is sent.
            timed_out = False
            try:
                ch.recv(1, torch.device("cpu"), timeout=0.15)
            except TimeoutError:
                timed_out = True
            dist.barrier()
            ch.close()
            result_q.put((rank, (err_msg, timed_out)))
    finally:
        dist.destroy_process_group()


def test_backward_channel_real_gloo_transfer_and_error_sentinel():
    """Real 2-process Gloo BackwardChannel filters per-stage entries, absorbs idle sends, enforces timeout, and propagates errors."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=_gloo_bwd_worker, args=(r, port, q)) for r in (0, 1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30.0)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"
    results = dict([q.get(timeout=5.0), q.get(timeout=5.0)])
    assert results[1] is True
    err_msg, timed_out = results[0]
    assert err_msg is not None and "PP backward sender failed" in err_msg
    assert timed_out is True


def test_backward_channel_detects_seq_mismatch():
    """Out-of-order sequence number raises a clear stream desync error."""
    from nnsight.modeling.vllm.pp_transport import encode

    ch = BackwardChannel({}, [0, 1], local_rank=0, device=torch.device("cpu"))
    hdr, blob = encode({"seq": 7, "entries": [], "cuda": []})
    ch._inbox.put(("DATA", int(hdr[0].item()), blob))
    with pytest.raises(RuntimeError, match="stream desync"):
        ch.recv(1, torch.device("cpu"), timeout=1.0)


def test_execute_model_does_not_mutate_cached_intermediate_tensors(monkeypatch):
    """Under piecewise CUDA graphs, vLLM returns the same cached IntermediateTensors
    object across replays of a batch size. execute_model must never mutate
    output.tensors in place (which would leak WAITERS or nnsight.t* keys into
    later steps)."""
    from vllm.sequence import IntermediateTensors

    cached_out = IntermediateTensors({"hidden_states": torch.zeros(1, 2)})
    need_flag = [True]

    monkeypatch.setattr(runner_module.GPUModelRunner, "execute_model", lambda self, *a, **kw: cached_out)
    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0, is_last_rank=False),
    )

    module_map = PPModuleMap(2)
    module_map.set_derived_owners({"l0": 0, "l1": 1})
    bwd = _InMemoryBwd(2)
    proxy = _StageProxy(0, 2, module_map, bwd)

    runner = object.__new__(NNsightGPUModelRunner)
    runner.nnsight_pp = True
    runner.is_pooling_model = False
    runner.device = torch.device("cpu")
    runner.nnsight_model = proxy.nnsight_model
    runner.nnsight_requests = proxy.nnsight_requests
    runner._pipeline_bwd = proxy._pipeline_bwd
    runner._pipeline_scheduled = []
    runner._pipeline_sent = {}
    runner._pipeline_waiters_queue = deque()
    runner._pipeline_pending_bwd = deque()
    runner._pipeline_has_step = False
    runner._stage_needs_backward = lambda scheduled: need_flag[0]

    sched = SimpleNamespace(num_scheduled_tokens={"req0": 1}, finished_req_ids=set())

    # Step 0: stage needs backward + has an outbox tensor -> must return a fresh
    # IntermediateTensors with WAITERS and nnsight.t0, without mutating cached_out.
    proxy.interleaver.outbox.append((VALUE, 0, "req0", 0, "model.l0.output", torch.ones(1, 2)))
    out0 = runner.execute_model(sched)
    assert out0 is not cached_out
    assert list(cached_out.tensors.keys()) == ["hidden_states"]
    assert WAITERS in out0.tensors and out0.tensors[WAITERS] == [0]
    assert "nnsight.meta" in out0.tensors

    # Step 1: stage does NOT need backward and outbox is empty -> must NOT inherit
    # WAITERS or stale nnsight.* keys from step 0's replay of cached_out.
    runner._pipeline_pending_bwd.clear()
    need_flag[0] = False
    out1 = runner.execute_model(sched)
    assert list(cached_out.tensors.keys()) == ["hidden_states"]
    assert WAITERS not in out1.tensors
    assert "nnsight.meta" not in out1.tensors
    assert list(out1.tensors.keys()) == ["hidden_states"]
