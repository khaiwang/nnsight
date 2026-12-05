"""Pipeline-parallel regression tests under piecewise CUDA graphs (`taps`)."""

import nnsight
import pytest
import torch

from _support import EARLY, LATE, MODEL

pytestmark = pytest.mark.gpu


def test_taps_vectorized_edit_switch_with_logits():
    """Switching vectorized edits under PP=2 + piecewise CUDA graphs (`taps`) must
    not leak WAITERS across IntermediateTensors replays or desync Link backward
    deliveries."""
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

        # Third check: skipped early steps followed by a later-stage read (`tracer.iter[3]`)
        # verifies `arrived[req]` catches up cleanly and delivers real stage-1 values to stage-0.
        with model.trace("The capital of France is", max_tokens=6, temperature=0.0) as tracer:
            with tracer.iter[3]:
                late_step3 = nnsight.save(late.output[0][-1:].clone())
            with tracer.iter[4]:
                # Carry real non-zero stage-1 tensor back to stage-0 and verify its value.
                carried_sum = nnsight.save(late_step3.float().sum())
                early.output[0][-1:] += late_step3.to(early.output[0].device) * 1e-4
                early_step4 = nnsight.save(early.output[0][-1:].clone())
        assert late_step3 is not None and late_step3.numel() > 0
        assert early_step4 is not None and early_step4.numel() > 0
        assert torch.allclose(carried_sum.cpu(), late_step3.float().sum().cpu(), atol=1e-4)

        # Fourth check: stateful `batched=True` GroupMediator carrying a stage-1 tensor
        # via `tracer.batch.state[rid]` back to stage-0 on the next step.
        model.clear_edits()
        with model.edit(name="stateful_batched", batched=True) as (tracer, _):
            b = tracer.batch
            prevs = [b.state.get(rid) for rid in b.req_ids]
            if any(p is not None for p in prevs):
                # Touch early layer using real stage-1 state from the prior step.
                early_out = early.output[0]
                for i, p in enumerate(prevs):
                    if p is not None:
                        s, n = b.spans[i]
                        early_out[s + n - 1] = early_out[s + n - 1] + p.to(early_out.device) * 1e-4
            late_out = late.output[0]
            prev_norms = []
            for i, rid in enumerate(b.req_ids):
                s, n = b.spans[i]
                prev_norms.append(float(prevs[i].float().norm().item()) if prevs[i] is not None else -1.0)
                b.state[rid] = late_out[s + n - 1].detach().clone()
            b.append("prev_norm", torch.tensor(prev_norms, dtype=torch.float32))

        out3 = model.generate(
            ["Hello world", "The capital of France is"],
            max_tokens=4,
            temperature=0.0,
            edits=["stateful_batched"],
        )
        assert len(out3) == 2
        for o in out3:
            norms = [float(x.item()) for x in o.saves["prev_norm"]]
            # Step 0 had no previous state (-1); steps 1..3 carried real non-zero stage-1 tensors!
            assert norms[0] < 0.0 and all(v > 0.0 for v in norms[1:]), norms
    finally:
        model.clear_edits()
