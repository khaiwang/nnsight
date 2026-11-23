"""Fused execution returns what per-request workers return.

Runs each block over B prompts twice on one in-process engine, with fusion off
and on (toggled on the runner), and compares every saved value per request.
"""
import argparse
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch


def read_block(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                rows = list().save()
                toks = list().save()
                for _ in tracer.iter[:T]:
                    o = layers[L].output
                    rows.append((o[0][-1] + o[1][-1]).float().cpu())
                    toks.append(model.samples.clone().cpu())
    return {"rows": rows, "toks": toks}


def steer_block(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                after = list().save()
                logits = list().save()
                for _ in tracer.iter[:T]:
                    h = layers[L].output[0]
                    h[-1] += 8 * v.to(h.device, h.dtype)
                    o = layers[L + 2].output
                    after.append((o[0][-1] + o[1][-1]).float().cpu())
                    logits.append(model.logits.float().cpu().clone())
    return {"after": after, "logits": logits}


def swap_block(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                logits = list().save()
                for _ in tracer.iter[:T]:
                    out = layers[L].mlp.output
                    layers[L].mlp.output = out * 0.5
                    logits.append(model.logits.float().cpu().clone())
    return {"logits": logits}


def lens_block(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                preds = list().save()
                for _ in tracer.iter[:T]:
                    step = []
                    for i in range(0, len(layers), 4):
                        o = layers[i].output
                        r = o[0][-1:] + o[1][-1:]
                        step.append(model.logits_processor(model.lm_head, model.model.norm(r)).float().cpu())
                    preds.append(torch.cat(step))
    return {"preds": preds}


def cond_block(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                fired = list().save()
                for _ in tracer.iter[:T]:
                    o = layers[L].output
                    fired.append(bool((o[0][-1] + o[1][-1]).float().sum() > 0))
    return {"fired": fired}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--ragged", action="store_true", help="two prompt lengths, interleaved")
    ap.add_argument("--taps", action="store_true", help="CUDA graphs on, layer outputs as taps")
    args = ap.parse_args()

    import prof
    import workloads as W
    from nnsight.modeling.vllm import VLLM
    from nnsight.modeling.vllm.model_runners.GPUModelRunner import NNsightGPUModelRunner

    prof.track(NNsightGPUModelRunner)
    extra = {"taps": ["model.layers.*.output"]} if args.taps else {}
    model = VLLM(args.model, dispatch=True, gpu_memory_utilization=0.5, max_model_len=1024, **extra)
    runner = prof.RUNNERS[0]
    config = model.vllm_entrypoint.llm_engine.model_config.hf_config
    L = config.num_hidden_layers // 2
    v = torch.randn(config.hidden_size, generator=torch.Generator().manual_seed(0))
    prompts = W.make_prompts(model.tokenizer, args.B, 48)
    if args.ragged:
        prompts = [p[: 48 - 7 * (i % 2)] for i, p in enumerate(prompts)]

    blocks = (read_block, steer_block, swap_block, lens_block, cond_block)
    if args.taps:  # `mlp.output` is not a tap
        blocks = (read_block, steer_block, lens_block, cond_block)
    for block in blocks:
        results = {}
        for fuse in (False, True):
            runner.nnsight_requests.fuse = fuse
            before = len(runner.nnsight_requests.unfusable)
            try:
                results[fuse] = block(model, prompts, args.T, L, v)
            except Exception as error:
                results[fuse] = f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
            marked = len(runner.nnsight_requests.unfusable) - before
        plain, fused = results[False], results[True]
        if isinstance(fused, str) or isinstance(plain, str):
            print(f"{block.__name__}: unfused={plain if isinstance(plain, str) else 'ok'} | fused={fused if isinstance(fused, str) else 'ok'} | newly marked unfusable: {marked}")
            if marked:
                runner.nnsight_requests.fuse = True
                again = block(model, prompts, args.T, L, v)
                same = all(a == b for name in plain for a, b in zip(plain[name], again[name]))
                print(f"{block.__name__}: rerun with fusion on now runs unfused, equal to fusion off: {same}")
            continue
        for name in plain:
            worst, exact, count = 0.0, True, 0
            for request in range(args.B):
                for a, b in zip(plain[name][request], fused[name][request]):
                    count += 1
                    exact &= a.shape == b.shape and bool((a == b).all())
                    if a.is_floating_point():
                        worst = max(worst, float((a - b).abs().max() / (a.abs().max() + 1e-9)))
            print(f"{block.__name__}.{name}: {count} values, shapes+values identical={exact}, max relative difference={worst:.2e}")
    assert not runner.nnsight_requests.cohorts, "cohorts left behind"
    print("requests still tracked:", runner.nnsight_request_count())


if __name__ == "__main__":
    main()
