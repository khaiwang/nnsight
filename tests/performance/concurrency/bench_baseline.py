"""Per-step profile of the existing greenlet path (or stock vLLM) at several batch sizes.

    python bench_baseline.py --model Qwen/Qwen3-8B --B 1 16 64 256 \
        --workloads none read steer lens cond --out results/baseline.jsonl

``--stock`` builds a plain ``vllm.LLM`` (no nnsight worker class) and runs the same
prompts through ``generate`` for the control; ``--graphs`` drops ``enforce_eager``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--B", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--workloads", nargs="+", default=["none", "read", "steer", "lens", "cond"])
    ap.add_argument("--T", type=int, default=8, help="generation steps per request")
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--no-sync", action="store_true", help="no per-step synchronize; end-to-end only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="greenlet")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--fuse", action="store_true", help="fuse same-step requests with identical blocks")
    args = ap.parse_args()

    import prof
    import workloads as W

    prof.SYNC = not args.no_sync
    engine_kwargs = dict(
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2048,
        max_num_seqs=256,
        max_num_batched_tokens=max(args.B) * args.prompt_tokens + 1024,
    )
    if args.stock:
        from vllm import LLM, SamplingParams
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        prof.install(GPUModelRunner, nnsight=False)
        llm = LLM(
            args.model,
            enforce_eager=not args.graphs,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            **engine_kwargs,
        )
        tokenizer = llm.get_tokenizer()
        model = None
    else:
        import nnsight
        from nnsight.modeling.vllm import VLLM
        from nnsight.modeling.vllm.model_runners.GPUModelRunner import NNsightGPUModelRunner

        print("nnsight from", nnsight.__file__, flush=True)
        prof.install(NNsightGPUModelRunner)
        model = VLLM(args.model, dispatch=True, **engine_kwargs)
        prof.RUNNERS[0].nnsight_requests.fuse = args.fuse
        if args.fuse and args.tag == "greenlet":
            args.tag = "fused"
        tokenizer = model.tokenizer
        llm = model.vllm_entrypoint

    hidden = llm.llm_engine.model_config.hf_config.hidden_size
    nlayers = llm.llm_engine.model_config.hf_config.num_hidden_layers
    L = args.layer if args.layer is not None else nlayers // 2
    v = torch.randn(hidden, generator=torch.Generator().manual_seed(0))

    def stock_generate(prompts):
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=args.T, ignore_eos=True)
        llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)

    names = ["stock"] if args.stock else ["generate"] + args.workloads
    for B in args.B:
        prompts = W.make_prompts(tokenizer, B, args.prompt_tokens)
        for name in names:
            if name in ("stock", "generate"):
                run = lambda: stock_generate(prompts)
            else:
                run = lambda: W.WORKLOADS[name](model, prompts, args.T, L, v)
            try:
                run()  # warmup
            except Exception as error:
                # A block vmap cannot run fails once under fusion and is then run unfused.
                print(json.dumps({"workload": name, "B": B, "warmup_error": str(error).splitlines()[0][:200]}), flush=True)
                run()
            walls, summaries = [], []
            for _ in range(args.repeats):
                prof.STEPS.clear()
                prof.TRACE.clear()
                start = time.perf_counter()
                run()
                walls.append(time.perf_counter() - start)
                summaries.append({
                    **prof.summarize(prof.STEPS),
                    "trace_ms": {k: round(1e3 * v, 1) for k, v in prof.TRACE.items()},
                    "steps_total_ms": round(1e3 * sum(s["forward"] + s["sample"] for s in prof.STEPS), 1),
                })
            best = min(range(len(walls)), key=walls.__getitem__)
            row = {
                "tag": args.tag + ("+graphs" if args.graphs else ""),
                "model": args.model,
                "workload": name,
                "B": B,
                "T": args.T,
                "prompt_tokens": args.prompt_tokens,
                "e2e_ms": round(1e3 * walls[best], 1),
                "e2e_all_ms": [round(1e3 * w, 1) for w in walls],
                **summaries[best],
            }
            print(json.dumps(row), flush=True)
            if args.out:
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
