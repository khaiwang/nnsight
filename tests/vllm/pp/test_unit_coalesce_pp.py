"""PPInterleaver + Coalescer: coalesced module calls on remote-value paths.

Covers two pipeline-stage interactions:
1. ``settle()`` chasing remote reads/writes exposed when a worker resumes from a
   coalesced call (e.g. step 0 on stage 1 after ``Requests.scope``).
2. ``serve()`` coalescing module calls made after resuming workers on later
   steps' remote values (outside ``with interleaver:``).
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from nnsight import NNsight
from nnsight.intervention.coalesce import Coalescer
from nnsight.intervention.interleaver import Mediator
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_transport import VALUE


class _Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return x[:, 0] > 0.0


class _Steer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return x + 10.0


class _Stage1Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.early = torch.nn.Identity()
        self.late = torch.nn.Identity()
        self.tail = torch.nn.Identity()
        self.probe = _Probe()
        self.steer = _Steer()

    def forward(self, x):
        return self.tail(x)


def _build_stage1():
    module_map = PPModuleMap(2)
    module_map.set_derived_owners({"early": 0, "late": 0, "tail": 1})
    link = SimpleNamespace(world=2, peers={0}, drop=lambda req: None)
    coalescer = Coalescer()
    interleaver = PPInterleaver(module_map, link, local_rank=1, device=torch.device("cpu"))
    interleaver.coalescer = coalescer
    raw = _Stage1Model()
    coalescer.register(raw.probe, rows="token")
    coalescer.register(raw.steer, rows="token")
    model = NNsight(raw, interleaver=interleaver)
    return model, raw, interleaver


def _make_worker(model, interleaver, req_id, code_str):
    glbls = {"model": model, "Mediator": Mediator}
    lcls = {"seen": []}
    m = Mediator(compile(code_str, "<pp-coalesce-test>", "exec"), glbls, lcls)
    m.saves = set()
    interleaver.enrol(m, req_id, 0)
    return m, lcls


BLOCK = """\
for step in range(2):
    Mediator.current("step").iteration = step
    h0 = model.early.output
    fired = bool(model.probe(h0)[0])
    if fired:
        h1 = model.late.output
        steered = model.steer(h1)
        seen.append(("fired", step, float(steered[0, 0])))
    else:
        seen.append(("skip", step, float(h0[0, 0])))
    t = model.tail.output
    seen.append(("tail", step, float(t[0, 0])))
"""


def test_pp_settle_chases_remote_reads_and_serve_coalesces():
    """Step 0 exercises ``settle() -> chase() -> settle()`` inside ``with interleaver:``;
    Step 1 exercises ``serve()`` outside ``with interleaver:`` coalescing across both workers."""
    model, raw, interleaver = _build_stage1()

    # Step 0: stage 0 sent early.output for both requests, and late.output for req-a (fired).
    interleaver.receive(
        [
            (VALUE, 0, "req-a", 0, "model.early.output", torch.tensor([[1.0, 2.0]])),
            (VALUE, 0, "req-a", 0, "model.late.output", torch.tensor([[3.0, 4.0]])),
            (VALUE, 0, "req-b", 0, "model.early.output", torch.tensor([[-1.0, 2.0]])),
        ],
        forward=True,
    )

    m_a, lcls_a = _make_worker(model, interleaver, "req-a", BLOCK)
    m_b, lcls_b = _make_worker(model, interleaver, "req-b", BLOCK)
    workers = [m_a, m_b]

    # Step 0: start workers inside interleaver (mirrors Requests.scope).
    interleaver.mediators = []
    with interleaver:
        for m in workers:
            m.start(interleaver)
            interleaver.started(m)
        interleaver.mediators = workers
        interleaver.reindex()
        interleaver.settle(workers)

        # Both workers must have chased through remote early/late and parked on local tail!
        assert m_a.pending is not None and m_a.pending.provider == "model.tail.output"
        assert m_b.pending is not None and m_b.pending.provider == "model.tail.output"
        assert raw.probe.calls == [2]  # coalesced into 1 call of 2 rows!
        assert raw.steer.calls == [1]

        # Stage 1 runs local tail.
        raw.forward(torch.tensor([[7.0, 0.0]]))

    # Close step 0 on stage 1.
    interleaver.rounds["req-a"] = 1
    interleaver.rounds["req-b"] = 1

    # Both workers looped to step 1 and are parked on stage 0's early.output.
    assert m_a.pending is not None and m_a.pending.provider == "model.early.output"
    assert m_b.pending is not None and m_b.pending.provider == "model.early.output"

    # Step 1: stage 0 sends step-1 values; both requests fire on step 1!
    interleaver.receive(
        [
            (VALUE, 0, "req-a", 0, "model.early.output", torch.tensor([[2.0, 0.0]])),
            (VALUE, 0, "req-a", 0, "model.late.output", torch.tensor([[5.0, 0.0]])),
            (VALUE, 0, "req-b", 0, "model.early.output", torch.tensor([[4.0, 0.0]])),
            (VALUE, 0, "req-b", 0, "model.late.output", torch.tensor([[6.0, 0.0]])),
        ],
        forward=True,
    )

    # Mirrors GPUModelRunner.execute_model: serve() runs BEFORE `with interleaver:`.
    assert not interleaver.interleaving
    interleaver.serve(workers)
    assert not interleaver.interleaving

    # Both workers' probe AND steer calls must have been coalesced into 1 call of 2 rows each!
    assert raw.probe.calls == [2, 2]
    assert raw.steer.calls == [1, 2]
    assert m_a.pending is not None and m_a.pending.provider == "model.tail.output"
    assert m_b.pending is not None and m_b.pending.provider == "model.tail.output"

    interleaver.mediators = workers
    with interleaver:
        raw.forward(torch.tensor([[9.0, 0.0]]))

    assert not m_a.alive and not m_b.alive
    assert lcls_a["seen"] == [
        ("fired", 0, 13.0),
        ("tail", 0, 7.0),
        ("fired", 1, 15.0),
        ("tail", 1, 9.0),
    ]
    assert lcls_b["seen"] == [
        ("skip", 0, -1.0),
        ("tail", 0, 7.0),
        ("fired", 1, 16.0),
        ("tail", 1, 9.0),
    ]
