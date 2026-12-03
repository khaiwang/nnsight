"""``model.edit(lifted=True)``: one block, run per request and lifted, gives every request the same.

Each test installs the same source twice on the engine of
``test_batched_edit``: once as an ordinary edit (a worker per request) and once
lifted (one worker per step). Prompts have different lengths, one request
finishes early, and one schedule admits a request mid-way.
"""

import pytest
import torch

import nnsight
from nnsight.intervention.interleaver import Mediator

from test_batched_edit import DECODE, PREFILL, D, Engine, registered  # noqa: E402

from nnsight.modeling.vllm import lifted as lifted_module
from nnsight.modeling.vllm.lifted import Requests, Tokens

# "d" arrives when "a" and "b" are decoding, so one step holds a prefill and decodes.
STAGGERED = [[("a", 3), ("b", 5)], [("a", 1), ("b", 1), ("d", 4)], [("a", 1), ("b", 1), ("d", 1)], [("b", 1), ("d", 1)]]


def run(monkeypatch, source, schedule=None, modes=(False, True), inputs=None, without=(), failing=(), **lcls):
    """Run ``schedule`` with ``source`` installed per request, then lifted; return both ``(outputs, saves)``.

    Requests in ``without`` do not run the edit. Those in ``failing`` are expected to end with an error,
    which is returned in place of their saves.
    """
    schedule = schedule or [PREFILL, *DECODE]
    torch.manual_seed(1)
    inputs = inputs or [torch.randn(sum(n for _, n in spans), D) for spans in schedule]
    results = []
    for is_lifted in modes:
        engine = Engine(monkeypatch)
        block = Mediator(compile(source, "<edit>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": engine.model, "tracer": engine.tracer, **lcls})
        engine.requests.register("edit", block, {}, lifted=is_lifted)
        seen, outputs = [], []
        for spans, x in zip(schedule, inputs):
            for req_id, _ in spans:
                if req_id not in seen:
                    seen.append(req_id)
                    engine.arrive(req_id, edits=[] if req_id in without else ["edit"])
            outputs.append(engine.step(spans, x.clone()))
        finished = {}
        for req_id in seen:
            finished.update(engine.finish(req_id))
        saves = {}
        for rid, request in finished.items():
            if rid in failing:
                (taken,) = request.harvested.values()
                saves[rid] = taken["error"]["type_name"]
            else:
                saves[rid] = registered(request)
        results.append((outputs, saves))
    return results


def rows_of(schedule, outputs, rid):
    """Request ``rid``'s rows of each step's model output."""
    rows = []
    for spans, out in zip(schedule, outputs):
        start = 0
        for req_id, n in spans:
            if req_id == rid:
                rows.append(out[start : start + n])
            start += n
    return rows


def assert_close(left, right):
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype, (left.shape, right.shape, left.dtype, right.dtype)
        assert torch.allclose(left.float(), right.float(), atol=1e-5), (left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), (len(left), len(right))
        for a, b in zip(left, right):
            assert_close(a, b)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), (left.keys(), right.keys())
        for key in left:
            assert_close(left[key], right[key])
    else:
        assert left == right


def same(monkeypatch, source, schedule=None, **lcls):
    (ref_out, ref_saves), (out, saves) = run(monkeypatch, source, schedule, **lcls)
    assert_close(ref_out, out)
    assert_close(ref_saves, saves)
    return out, saves


TOKEN_NORM_STEERING = """
for step in tracer.all():
    h = model.decoder_blocks[1].output
    h[:] += 0.5 * h.norm(dim=-1, keepdim=True) * direction
"""

MEAN_NORM_STEERING = """
for step in tracer.all():
    h = model.decoder_blocks[1].output
    scale = h.norm(dim=-1).mean()
    h[:] += (0.5 * scale) * direction
"""

LOGIT_LENS = """
lens = nnsight.save(list())
for step in tracer.all():
    rows = [model.decoder_blocks[i].output[-1:] for i in range(4)]
    lens.append(torch.cat([model.output_projection(torch.cat(rows[c:c + 2])) for c in (0, 2)]).argmax(-1, keepdim=True))
"""

PREFILL_READOUT = """
last = nnsight.save(model.decoder_blocks[2].output[-1])
first = nnsight.save(model.decoder_blocks[3].output[0].float())
"""

HARVEST = """
acts = [(model.decoder_blocks[i].output * 2).cpu() for i in range(4)]
acts = nnsight.save(acts)
"""

MONITOR = """
log = nnsight.save(list())
for step in tracer.all():
    h = model.decoder_blocks[1].output
    score = (h[-1:].float() @ probe).item()
    for _ in tracer.where(score > 0):
        late = model.decoder_blocks[3].output
        late[-1:] += 2.0 * late[-1:].norm(dim=-1, keepdim=True) * direction
        log.append(late[-1:].clone())
"""

NESTED_WHERE = """
kept = nnsight.save(list())
for step in tracer.all():
    h = model.decoder_blocks[0].output
    for _ in tracer.where(h[-1].sum() > 0):
        h[:] *= 2
        for _ in tracer.where(h[0, 0] > 0):
            h[0] = h[-1] + 1
            kept.append(h[0].clone())
"""

SELECTION_IS_A_VIEW = """
seen = nnsight.save(list())
for step in tracer.all():
    h = model.decoder_blocks[1].output
    last = h[-1]
    head = last[:3]
    h[:] += 1
    seen.append(last.clone())   # reads what was written after it was selected
    seen.append(head.clone())
    last += 2                   # and writes through to the model
    last.mul_(0.5)
"""

STEP_STATE = """
count = 0
scaled = None
for step in tracer.all():
    h = model.decoder_blocks[1].output
    count += 1
    if scaled is None:
        scaled = direction * 2
    if step >= 1:
        h[:] += (step + count) * scaled
"""

TOKEN_POSITIONS = """
for step in tracer.all():
    h = model.decoder_blocks[1].output
    h[1:] += direction                                    # a different number of tokens from each request
    h[:] -= (h @ direction).unsqueeze(-1) * direction     # a view of the rows
    for _ in tracer.where(h.shape[0] > 2):
        h[2] = h[:2].mean(0)
    h[h > 2] = 2.0
"""

LOOPED_OPERATION = """
for step in tracer.all():
    h = model.decoder_blocks[1].output
    running = h.cumsum(dim=0)
    h[:] = running / (running.norm(dim=-1, keepdim=True) + 1)
"""


@torch.no_grad()
@pytest.mark.parametrize(
    "source",
    [TOKEN_NORM_STEERING, MEAN_NORM_STEERING, LOGIT_LENS, PREFILL_READOUT, HARVEST, MONITOR, NESTED_WHERE, SELECTION_IS_A_VIEW, STEP_STATE, TOKEN_POSITIONS, LOOPED_OPERATION],
    ids=["token_norm_steering", "mean_norm_steering", "logit_lens", "prefill_readout", "harvest", "monitor", "nested_where", "selection_is_a_view", "step_state", "token_positions", "looped_operation"],
)
@pytest.mark.parametrize("schedule", [None, STAGGERED], ids=["together", "staggered"])
def test_a_block_gives_each_request_the_same_lifted_as_alone(monkeypatch, source, schedule):
    torch.manual_seed(3)
    out, saves = same(monkeypatch, source, schedule, direction=torch.randn(D), probe=torch.randn(D))
    if source is MONITOR:
        taken = [len(saves[rid].get("log", [])) for rid in saves]
        assert 0 < sum(taken) < sum(len(spans) for spans in (schedule or [PREFILL, *DECODE]))  # some steps flagged, some not


@torch.no_grad()
def test_a_block_without_a_loop_runs_a_requests_first_step_only(monkeypatch):
    source = """
seen = nnsight.save(list())
seen.append(model.decoder_blocks[0].output[-1].clone())
"""
    _, saves = same(monkeypatch, source, STAGGERED)
    assert [len(saves[rid]["seen"]) for rid in "abd"] == [1, 1, 1]


@torch.no_grad()
@pytest.mark.parametrize("source", [TOKEN_NORM_STEERING, MEAN_NORM_STEERING, LOGIT_LENS, HARVEST, MONITOR], ids=["token_norm_steering", "mean_norm_steering", "logit_lens", "harvest", "monitor"])
def test_these_blocks_never_run_a_call_once_per_request(monkeypatch, source):
    def refuse(func, name, *rest):
        raise AssertionError(f"`{name}` ran once per request")

    monkeypatch.setattr(lifted_module, "_loop", refuse)
    torch.manual_seed(3)
    same(monkeypatch, source, direction=torch.randn(D), probe=torch.randn(D))


@torch.no_grad()
def test_the_lifted_block_runs_once_per_step(monkeypatch):
    runs = []
    monkeypatch.setattr(lifted_module.LiftedMediator, "_lift", lambda self, value, lift=lifted_module.LiftedMediator._lift: runs.append(self.batch.size) or lift(self, value))
    run(monkeypatch, TOKEN_NORM_STEERING, direction=torch.randn(D))
    assert runs == [3, 3, 2]  # one read per step, over that step's requests


@torch.no_grad()
@pytest.mark.parametrize(
    "source, message",
    [
        ("h = model.decoder_blocks[1].output\nif h[-1].sum() > 0:\n    h[:] += 1\n", "tracer.where"),
        ("h = model.decoder_blocks[1].output\nx = float(h[-1].sum())\n", "tracer.where"),
        ("total = 0\nfor step in tracer.all():\n    total = total + model.decoder_blocks[1].output[-1]\n", "carried from one step to the next"),
        ("xs = nnsight.save(list())\nfor step in tracer.all():\n    xs.append(model.decoder_blocks[1].output[-1])\n    y = torch.stack(xs)\n", "cannot read the list back"),
        ("for step in tracer.all():\n    table.add_(1.0)\n    h = model.decoder_blocks[1].output\n", "written in place"),
        ("h = model.decoder_blocks[1].output\nx = model.decoder_blocks[2](h[-1])\n", "token-wise modules only"),
        ("h = model.decoder_blocks[1].output\nx = h[-1][:3]\nx += 1\n", "view of a selection"),
        ("for step in tracer.iter[:2]:\n    h = model.decoder_blocks[1].output\n", "tracer.iter ranges"),
    ],
    ids=["python_if", "python_float", "per_request_state_across_steps", "saved_list_read_back", "captured_tensor_written", "module_not_tokenwise", "write_to_a_view_of_a_selection", "step_range"],
)
def test_what_has_no_form_for_the_group_raises_for_its_requests(monkeypatch, source, message):
    engine = Engine(monkeypatch)
    block = Mediator(compile(source, "<edit>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": engine.model, "tracer": engine.tracer, "table": torch.randn(10, D)})
    engine.requests.register("edit", block, {}, lifted=True)
    for req_id, _ in PREFILL:
        engine.arrive(req_id, edits=["edit"])
    engine.step(PREFILL, torch.randn(10, D))
    for req_id, request in engine.finish(*[req_id for req_id, _ in PREFILL]).items():
        (taken,) = request.harvested.values()
        assert message in taken["error"]["message"], taken["error"]


ISOLATION_SOURCES = {
    "steering": TOKEN_NORM_STEERING,
    "monitor": MONITOR,
    "per_request_fallback": LOOPED_OPERATION,
    "token_positions": TOKEN_POSITIONS,
    "lens": LOGIT_LENS,
}


@torch.no_grad()
@pytest.mark.parametrize("source", ISOLATION_SOURCES.values(), ids=ISOLATION_SOURCES.keys())
def test_one_requests_tokens_do_not_reach_another_requests_results(monkeypatch, source):
    schedule = [PREFILL, *DECODE]
    torch.manual_seed(5)
    lcls = dict(direction=torch.randn(D), probe=torch.randn(D))
    inputs = [torch.randn(sum(n for _, n in spans), D) for spans in schedule]
    changed = [x.clone() for x in inputs]
    changed[0][3:8] += 1.0  # request "b"'s prompt rows
    ((out, saves),) = run(monkeypatch, source, modes=(True,), inputs=inputs, **lcls)
    ((out2, saves2),) = run(monkeypatch, source, modes=(True,), inputs=changed, **lcls)
    for rid in "ac":
        assert_close(rows_of(schedule, out, rid), rows_of(schedule, out2, rid))
        assert_close(saves.get(rid, {}), saves2.get(rid, {}))
    assert not torch.equal(out[0][3:8], out2[0][3:8])


@torch.no_grad()
def test_a_request_the_block_fails_for_fails_alone(monkeypatch):
    # "c" has two tokens, so its third does not exist; "a" and "b" have one.
    source = """
h = model.decoder_blocks[1].output
h[2] += direction
x = nnsight.save(h[2].clone())
"""
    (ref_out, ref_saves), (out, saves) = run(monkeypatch, source, failing=("c",), direction=torch.randn(D))
    assert ref_saves["c"] == saves["c"] == "IndexError"
    for rid in "ab":
        assert_close(rows_of([PREFILL, *DECODE], ref_out, rid), rows_of([PREFILL, *DECODE], out, rid))
        assert_close(ref_saves[rid], saves[rid])
    clean = run(monkeypatch, "pass", modes=(True,))[0][0]
    assert_close(rows_of([PREFILL], clean, "c"), rows_of([PREFILL], out, "c"))  # nothing was written for it


@torch.no_grad()
def test_a_request_without_the_edit_is_untouched(monkeypatch):
    direction = torch.randn(D)
    ((out, _),) = run(monkeypatch, TOKEN_POSITIONS, modes=(True,), without=("b",), direction=direction)
    ((clean, _),) = run(monkeypatch, "pass", modes=(True,))
    schedule = [PREFILL, *DECODE]
    assert_close(rows_of(schedule, clean, "b"), rows_of(schedule, out, "b"))
    assert not torch.equal(rows_of(schedule, clean, "a")[0], rows_of(schedule, out, "a")[0])


def test_the_contract_entries_treat_each_row_alone():
    """Every kind of call the flat path takes, against the same call on each request's own rows."""
    torch.manual_seed(0)
    from types import SimpleNamespace

    spans, total = [(0, 3), (3, 1), (4, 5)], 9
    batch = SimpleNamespace(
        size=3, spans=spans, masks=[], positions={}, dead={},
        token_to_req=torch.repeat_interleave(torch.arange(3), torch.tensor([n for _, n in spans])),
    )
    x, y, w = torch.randn(total, D), torch.randn(total, D), torch.randn(D, 4)
    each = lambda fn: [fn(x[s : s + n], y[s : s + n]) for s, n in spans]
    calls = {
        "add": lambda a, b: a + b,
        "scale by a constant": lambda a, b: a * 2.5 - 1,
        "where": lambda a, b: torch.where(a > 0, a, b),
        "norm over the last dim": lambda a, b: a.norm(dim=-1, keepdim=True),
        "argmax over the last dim": lambda a, b: a.argmax(-1),
        "product with a constant": lambda a, b: a @ w,
        "conversion": lambda a, b: a.double(),
        "last token": lambda a, b: a[-1:],
        "first token": lambda a, b: a[0],
        "mean over tokens": lambda a, b: a.mean(dim=0),
        "sum of everything": lambda a, b: a.sum(),
        "largest over tokens": lambda a, b: a.amax(0),
        "per-request value over tokens": lambda a, b: a - a.mean(dim=0),
        "cumulative sum over tokens": lambda a, b: a.cumsum(0),
        "sorted over tokens": lambda a, b: a.sort(dim=0).values,
        "largest over tokens, by the name that is also element-wise": lambda a, b: a.max(dim=0).values,
        "element-wise largest": lambda a, b: torch.maximum(a, b),
        "softmax over the last dim": lambda a, b: a.softmax(dim=-1),
        "softmax over tokens": lambda a, b: a.softmax(dim=0),
    }
    for name, fn in calls.items():
        got = fn(Tokens(x.clone(), batch), Tokens(y.clone(), batch))
        ref = each(fn)
        if isinstance(got, Tokens):
            assert torch.allclose(got.physical, torch.cat(ref), atol=1e-5), name
        else:
            assert isinstance(got, Requests) and torch.allclose(got.physical, torch.stack(ref), atol=1e-5), name
