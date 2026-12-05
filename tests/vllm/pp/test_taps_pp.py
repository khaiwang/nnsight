"""Pipeline-parallel regression tests under piecewise CUDA graphs (`taps`)."""

import nnsight
import pytest
import torch

from _support import EARLY, LATE, MODEL

pytestmark = pytest.mark.gpu


def test_taps_vectorized_edit_switch_with_logits():
    """Switching vectorized edits under PP=2 + piecewise CUDA graphs (`taps`) must
    not leak WAITERS across cached IntermediateTensors replays or desync
    BackwardChannel sequence numbers."""
    if torch.cuda.device_count() < 2:
        pytest.skip("PP=2 needs 2 GPUs")

    from nnsight.modeling.vllm import VLLM

    model = VLLM(
        MODEL,
        pipeline_parallel_size=2,
        tensor_parallel_size=1,
        taps=[f"model.layers.{EARLY}.output", f"model.layers.{LATE}.output"],
        gpu_memory_utilization=0.35,
        max_model_len=256,
        dispatch=True,
    )
    try:
        early = model.model.layers[EARLY]
        late = model.model.layers[LATE]
        hidden = model.model.config.hidden_size
        probe = torch.randn(hidden)
        unit = torch.randn(hidden)

        # First vectorized edit: step 0 learns looped=True via WAITERS on batch size 1;
        # subsequent batch-size-1 decode steps must NOT resend WAITERS on graph replay.
        with model.edit(name="e1", vectorized=True) as (tracer, _):
            for _ in tracer.all():
                out = early.output
                row = out[0][-1:] + out[1][-1:]
                score = (row.float() @ probe.to(device=row.device))[0]
                o = late.output
                direction = unit.to(device=o[0].device, dtype=o[0].dtype)
                stream = o[0][-1:] + o[1][-1:]
                delta = stream.norm(dim=-1, keepdim=True) * direction
                o[0][-1:] += torch.where(score > 0.0, delta, torch.zeros_like(delta))

        out1 = model.generate(["Hello world"], max_tokens=6, temperature=0.0, edits=["e1"])
        assert len(out1) == 1
        model.clear_edits()

        # Second vectorized edit also saves per-step model.logits; registration.check()
        # and multi-prompt generation must both succeed without RemoteError or stream desync.
        with model.edit(name="e2", vectorized=True) as (tracer, _):
            rows = nnsight.save([])
            for _ in tracer.all():
                out = early.output
                row = out[0][-1:] + out[1][-1:]
                score = (row.float() @ probe.to(device=row.device))[0]
                o = late.output
                direction = unit.to(device=o[0].device, dtype=o[0].dtype)
                stream = o[0][-1:] + o[1][-1:]
                delta = stream.norm(dim=-1, keepdim=True) * direction
                o[0][-1:] += torch.where(score > 0.0, delta, torch.zeros_like(delta))
                rows.append(model.logits[-1:].cpu())

        out2 = model.generate(
            ["Hello world", "The capital of France is"],
            max_tokens=4,
            temperature=0.0,
            edits=["e2"],
        )
        assert len(out2) == 2
        for o in out2:
            assert len(o.saves["rows"]) == 4
    finally:
        model.clear_edits()
