"""Fused workers (``CONFIG.APP.FUSE``): adjacent invokes carrying one block run it
once under vmap, and the trace returns what one worker per invoke returns.

Every test runs the same trace with the switch off and on and compares.
"""

import pytest
import torch
import torch.nn as nn

from nnsight import CONFIG
from nnsight.intervention import fusion
from nnsight.intervention.envoy import Envoy


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        return x + torch.tanh(self.mix(x))


class _Paired(nn.Module):
    """A block that returns a tuple, like a decoder layer returning ``(hidden, extra)``."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        x = x[0] if isinstance(x, tuple) else x
        return x + torch.tanh(self.mix(x)), x.sum(-1)


class _Tower(nn.Module):
    """``[rows, tokens, width]`` through a stack of blocks and a readout, under given names."""

    def __init__(self, stack_name, head_name, block, width, depth, vocab):
        super().__init__()
        self.stack_name, self.head_name = stack_name, head_name
        setattr(self, stack_name, nn.ModuleList(block(width) for _ in range(depth)))
        setattr(self, head_name, nn.Linear(width, vocab))

    def forward(self, x):
        for block in getattr(self, self.stack_name):
            x = block(x)
        x = x[0] if isinstance(x, tuple) else x
        return getattr(self, self.head_name)(x)


class _Stacking(Envoy):
    """Stacks each invoke's tensor into one batch."""

    def _batch_size(self, *inputs, **kwargs):
        return inputs[0].shape[0] if inputs else 0

    def _batch(self, invokes, fn):
        return (torch.cat([inputs[0] for inputs, _ in invokes]),), {}


@pytest.fixture(
    params=[
        ("decoder_blocks", "output_projection", _Residual, 12, 3, 17),
        ("stages", "readout", _Paired, 6, 5, 9),
    ],
    ids=["tensor-blocks", "tuple-blocks"],
)
def tower(request):
    torch.manual_seed(0)
    stack_name, head_name, block, width, depth, vocab = request.param
    model = _Stacking(_Tower(stack_name, head_name, block, width, depth, vocab))
    model.blocks = [child for child in getattr(model, stack_name)]
    model.head = getattr(model, head_name)
    model.width = width
    return model


def hidden(value):
    return value[0] if isinstance(value, tuple) else value


def inputs(model, count, rows=1):
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(rows, 4, model.width, generator=generator) for _ in range(count)]


@pytest.fixture
def both(monkeypatch):
    """Run a trace function with the switch off, then on; return both results and the fused workers."""

    def run(fn):
        made = []
        plan = fusion.plan

        def recording(*args, **kwargs):
            attempt = plan(*args, **kwargs)
            if attempt is not None:
                made.extend(attempt.fused)
            return attempt

        monkeypatch.setattr(fusion, "plan", recording)
        monkeypatch.setattr(CONFIG.APP, "FUSE", False)
        plain = fn()
        assert not made
        monkeypatch.setattr(CONFIG.APP, "FUSE", True)
        fused = fn()
        monkeypatch.setattr(CONFIG.APP, "FUSE", False)
        return plain, fused, made

    return run


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.allclose(a, b, atol=1e-6)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


@torch.no_grad()
def test_reads_come_back_one_per_invoke(tower, both):
    xs = inputs(tower, 5)

    def fn():
        out = []
        with tower.trace() as tracer:
            for x in xs:
                with tracer.invoke(x):
                    for block in tower.blocks:
                        out.append(tower.head(hidden(block.output)[:, -1]).save())
        return out

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [5]
    assert len(fused) == 5 * len(tower.blocks) and same(plain, fused)


@torch.no_grad()
def test_in_place_write_and_assignment_land_on_each_invokes_rows(tower, both):
    xs = inputs(tower, 4, rows=2)  # an invoke holding two rows

    def fn():
        out = []
        with tower.trace() as tracer:
            for x in xs:
                with tracer.invoke(x):
                    hidden(tower.blocks[0].output)[:, -1] += 1.5
                    tower.blocks[1].mix.output = tower.blocks[1].mix.output * 0.5
                    out.append(tower.output.save())
        return out

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [4]
    assert fused[0].shape[0] == 2 and same(plain, fused)


@torch.no_grad()
def test_captured_values_that_differ_per_invoke_are_batched_inputs(tower, both):
    xs = inputs(tower, 4)
    vectors = [torch.full((tower.width,), float(i)) for i in range(4)]

    def fn():
        logits, norms = [], {}
        with tower.trace() as tracer:
            for index, (x, vector) in enumerate(zip(xs, vectors)):
                position = index % 3
                with tracer.invoke(x):
                    states = hidden(tower.blocks[1].output)
                    states[:, position] += vector * 0.25
                    norms[index] = states[:, position].norm().save()
                    logits.append((index, tower.output.save()))
        return logits, norms

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [4]
    assert list(fused[1]) == [0, 1, 2, 3] and same(plain, fused)


@torch.no_grad()
def test_block_vmap_cannot_run_falls_back_to_a_worker_per_invoke(tower, both):
    xs = inputs(tower, 4)

    def fn():
        out = []
        with tower.trace() as tracer:
            for x in xs:
                with tracer.invoke(x):
                    states = hidden(tower.blocks[0].output)
                    out.append(states[:, 0].clone())
                    if states.sum() > 0:  # Python control flow on tensor data
                        states[:] = 0
                    out.append(tower.output.save())
        return out

    plain, fused, made = both(fn)
    assert [m.failed for m in made] == [True]
    assert made[0].code in fusion.UNFUSABLE
    assert len(fused) == 8 and same(plain, fused)  # nothing the fused attempt appended is left
    fusion.UNFUSABLE.discard(made[0].code)


@torch.no_grad()
def test_barrier_counts_a_fused_worker_as_its_invokes(tower, both):
    xs = inputs(tower, 4)

    def fn():
        out = []
        with tower.trace() as tracer:
            barrier = tracer.barrier(len(xs))
            with tracer.invoke(xs[0]):
                donor = hidden(tower.blocks[1].output)[:, -1].clone()
                barrier()
            for x in xs[1:]:
                with tracer.invoke(x):
                    barrier()
                    hidden(tower.blocks[1].output)[:, -1] = donor
                    out.append(tower.output.save())
        return out

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [3]
    assert same(plain, fused)


@torch.no_grad()
def test_cache_and_empty_invoke(tower, both):
    xs = inputs(tower, 3)
    paths = [block.path for block in tower.blocks[:2]]

    def fn():
        caches = []
        with tower.trace() as tracer:
            for x in xs:
                with tracer.invoke(x):
                    caches.append(tracer.cache(modules=tower.blocks[:2]))
                    hidden(tower.blocks[0].output)[:] *= 2
            with tracer.invoke():
                whole = tower.output.save()
        return [[cache[path].output for path in paths] for cache in caches], whole

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [3]
    assert fused[1].shape[0] == 3 and same(plain, fused)


@torch.no_grad()
def test_padded_prompts_and_generation_steps(gpt2, both):
    prompts = ["The Eiffel Tower is in the city of", "Hello", "Madison Square Garden is located in"]
    blocks = [child for child in gpt2.transformer.h]

    def fn():
        last, steps = [], []
        with gpt2.trace() as tracer:
            for prompt in prompts:
                with tracer.invoke(prompt):
                    last.append(gpt2.lm_head(gpt2.transformer.ln_f(hidden(blocks[3].output)[:, -1])).save())
        with gpt2.generate(max_new_tokens=3, min_new_tokens=3, do_sample=False) as tracer:
            for prompt in prompts:
                with tracer.invoke(prompt):
                    rows = []
                    steps.append(rows)
                    for _ in tracer.iter[:3]:
                        hidden(blocks[2].output)[:, -1] += 0.1
                        rows.append(hidden(blocks[5].output)[:, -1].clone())
                    steps.append(tracer.result.save())
        return last, steps

    plain, fused, made = both(fn)
    assert [m.members for m in made] == [3, 3]
    assert len(fused[1][0]) == 3 and same(plain[1][1::2], fused[1][1::2])
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(plain[0], fused[0]))
    assert all(torch.allclose(a, b, atol=1e-4) for p, f in zip(plain[1][::2], fused[1][::2]) for a, b in zip(p, f))


def test_off_by_default(tower, monkeypatch):
    from nnsight.schema.config import AppConfig

    assert AppConfig().FUSE is False
    monkeypatch.setattr(CONFIG.APP, "FUSE", False)
    called = []
    monkeypatch.setattr(fusion, "plan", lambda *args, **kwargs: called.append(args))
    xs = inputs(tower, 2)
    with tower.trace() as tracer:
        for x in xs:
            with tracer.invoke(x):
                out = tower.output.save()
    assert not called and out.shape[0] == 1
