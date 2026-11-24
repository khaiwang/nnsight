"""Fused and per-invoke execution return the same values.

    python check.py --model Qwen/Qwen3-8B --B 16 --prompt-tokens 300 --T 0 4

Runs every workload of `workloads.py` (plus a logit lens that keeps logit values
rather than token ids) with ``CONFIG.APP.FUSE`` off and on over prompts of
different lengths, and prints per workload: whether a fused worker ran, whether
it failed and the trace was rerun, the largest absolute and relative difference,
how many elements differ, and whether every value is bit-identical. The
hand-vectorized form is compared against the per-invoke form and against the
fused run the same way. For workloads that return token ids (``lens`` and every
``T > 0`` workload but ``read``) the differences are differences of ids, so read
``differing_elements``; ``lens_values`` gives the size of the underlying
difference in logits.
"""

from __future__ import annotations

import argparse
import json

import torch


def lensv_per_invoke(model, s, prompts, T, L, v):
    import workloads as W

    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                values = []
                out.append(values)
                for _ in W.steps(tracer, T):
                    for i in range(s.n):
                        h = W.hid(s.layers[i].output)[:, -1]
                        values.append(s.head(s.norm(h)).float().topk(5).values)
    return [torch.stack(values, 1)[0] for values in out]


def lensv_vectorized(model, s, prompts, T, L, v):
    import workloads as W

    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            values = list().save()
            for _ in W.steps(tracer, T):
                for i in range(s.n):
                    h = W.hid(s.layers[i].output)[:, -1]
                    values.append(s.head(s.norm(h)).float().topk(5).values)
    return list(torch.stack(values, 1))


def compare(a: list, b: list) -> dict:
    assert len(a) == len(b), (len(a), len(b))
    worst_abs, worst_rel, identical, differing, total = 0.0, 0.0, True, 0, 0
    for x, y in zip(a, b):
        assert x.shape == y.shape, (x.shape, y.shape)
        identical = identical and torch.equal(x, y)
        differing += (x != y).sum().item()
        total += x.numel()
        x, y = x.double(), y.double()
        diff = (x - y).abs()
        if diff.numel():
            worst_abs = max(worst_abs, diff.max().item())
            worst_rel = max(worst_rel, (diff / torch.maximum(x.abs(), y.abs()).clamp(min=1e-12)).max().item())
    return {
        "max_abs": worst_abs, "max_rel": worst_rel, "bit_identical": identical,
        "differing_elements": differing, "elements": total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--B", type=int, nargs="+", default=[16])
    ap.add_argument("--T", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import nnsight
    from nnsight import CONFIG, LanguageModel
    from nnsight.intervention import fusion

    import workloads as W

    print("nnsight from", nnsight.__file__, flush=True)
    model = LanguageModel(args.model, device_map="cuda", dtype=getattr(torch, args.dtype), dispatch=True)
    model._module.requires_grad_(False)
    sites = W.Sites(model)
    L = sites.n // 2
    v = (torch.randn(sites.hidden, generator=torch.Generator().manual_seed(0)) * 0.1).to(model.device, getattr(torch, args.dtype))

    made = []
    plan = fusion.plan

    def recording(*a, **k):
        attempt = plan(*a, **k)
        if attempt is not None:
            made.extend(attempt.fused)
        return attempt

    fusion.plan = recording
    workloads = {**W.WORKLOADS, "lens_values": (lensv_per_invoke, lensv_vectorized)}
    for B in args.B:
        prompts = W.make_prompts(model.tokenizer, B, args.prompt_tokens)
        lengths = [len(model.tokenizer(p).input_ids) for p in prompts]
        for T in args.T:
            for name, (per_invoke, vectorized) in workloads.items():
                if name == "none":
                    continue
                CONFIG.APP.FUSE = False
                plain = per_invoke(model, sites, prompts, T, L, v)
                by_hand = vectorized(model, sites, prompts, T, L, v)
                CONFIG.APP.FUSE = True
                made.clear()
                fused = per_invoke(model, sites, prompts, T, L, v)
                CONFIG.APP.FUSE = False
                row = {
                    "model": args.model, "workload": name, "B": B, "T": T,
                    "prompt_tokens": [min(lengths), max(lengths)],
                    "fused_members": [m.members for m in made],
                    "fused_failed": [m.failed for m in made],
                    "fused_vs_per_invoke": compare(plain, fused),
                    "vectorized_vs_per_invoke": compare(plain, by_hand),
                    "fused_vs_vectorized": compare(by_hand, fused),
                }
                print(json.dumps(row), flush=True)
                if args.out:
                    with open(args.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                del plain, by_hand, fused
                torch.cuda.empty_cache()
            # A block that failed fused is remembered; forget it so the next T tries again.
            fusion.UNFUSABLE.clear()


if __name__ == "__main__":
    main()
