"""Time intervention workloads over a static batch on the transformers backend.

    python bench.py --model Qwen/Qwen3-8B --B 1 16 64 256 --prompt-tokens 300 \
        --workloads read steer lens --forms per_invoke vectorized control \
        --T 0 --out results/baseline_qwen3_8b.jsonl

Forms: ``per_invoke`` (one invoke per prompt), ``vectorized`` (one invoke holding
every prompt, block written for the batch), ``control`` (the plain HF forward or
``generate`` on the same padded batch, no nnsight). ``--fuse`` turns on
``CONFIG.APP.FUSE`` for the per-invoke form. ``--sync-workers`` synchronizes CUDA
around every switch into a block so the worker bucket holds its GPU time.
Every wall time is taken between two ``torch.cuda.synchronize()`` calls.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--B", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--workloads", nargs="+", default=["none", "read", "steer", "lens", "condw", "cond", "patch", "pervec", "perpos"])
    ap.add_argument("--forms", nargs="+", default=["control", "per_invoke", "vectorized"])
    ap.add_argument("--T", type=int, default=0, help="0: model.trace; N: model.generate for N new tokens")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--sync-workers", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import nnsight
    from nnsight import CONFIG, LanguageModel
    from nnsight.modeling import processing

    import prof
    import workloads as W

    print("nnsight from", nnsight.__file__, flush=True)
    if args.fuse:
        CONFIG.APP.FUSE = True
    prof.install()
    prof.SYNC_WORKERS = args.sync_workers
    tag = args.tag or (("fused" if args.fuse else "per_invoke_workers") + ("+sync" if args.sync_workers else ""))

    model = LanguageModel(args.model, device_map="cuda", dtype=getattr(torch, args.dtype), dispatch=True)
    model._module.requires_grad_(False)
    sites = W.Sites(model)
    L = args.layer if args.layer is not None else sites.n // 2
    device = model.device
    v = (torch.randn(sites.hidden, generator=torch.Generator().manual_seed(0)) * 0.1).to(device, getattr(torch, args.dtype))

    def control(prompts):
        _, encoding = processing.batch_forward(model, [((p,), {}) for p in prompts])
        encoding = {k: t.to(device) for k, t in encoding.items()}
        if args.T == 0:
            model._module(**encoding)
        else:
            model._module.generate(**encoding, max_new_tokens=args.T, min_new_tokens=args.T, do_sample=False)

    for B in args.B:
        prompts = W.make_prompts(model.tokenizer, B, args.prompt_tokens)
        lengths = [len(model.tokenizer(p).input_ids) for p in prompts]
        for name in ["control"] + args.workloads if "control" in args.forms else args.workloads:
            forms = ["control"] if name == "control" else [f for f in args.forms if f != "control"]
            for form in forms:
                if form == "control":
                    fn = lambda: control(prompts)
                else:
                    workload = W.WORKLOADS[name][0 if form == "per_invoke" else 1]
                    fn = lambda: workload(model, sites, prompts, args.T, L, v)
                try:
                    # Warmup. Under --fuse this is also where a block vmap cannot
                    # run fails fused and is rerun, so its time is kept.
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    first = round(1e3 * (time.perf_counter() - start), 2)
                    rows = []
                    for _ in range(args.repeats):
                        prof.reset()
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        fn()
                        torch.cuda.synchronize()
                        rows.append(prof.report(time.perf_counter() - start))
                except torch.OutOfMemoryError as error:
                    rows = None
                    note = str(error).splitlines()[0][:120]
                    torch.cuda.empty_cache()
                if rows is None:
                    row = {"error": note}
                else:
                    row = {key: round(statistics.median(r[key] for r in rows), 2) for key in rows[0]}
                    row["first_wall"] = first
                    row["wall_min"] = min(r["wall"] for r in rows)
                    row["wall_all"] = [r["wall"] for r in rows]
                row = {
                    "tag": "control" if form == "control" else ("vectorized" if form == "vectorized" else tag),
                    "model": args.model, "workload": name, "B": B, "T": args.T,
                    "prompt_tokens": [min(lengths), max(lengths)], **row,
                }
                print(json.dumps(row), flush=True)
                if args.out:
                    with open(args.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
