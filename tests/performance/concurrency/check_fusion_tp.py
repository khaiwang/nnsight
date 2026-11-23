"""Fused against per-request execution on a tensor-parallel engine (separate processes).

The engine's workers are other processes, so fusion is set by NNSIGHT_VLLM_FUSE in
the environment and the two modes are two runs:

    NNSIGHT_VLLM_FUSE=0 GPU=2,3 ./run.sh check_fusion_tp.py --dump /path/plain.pt
    NNSIGHT_VLLM_FUSE=1 GPU=2,3 ./run.sh check_fusion_tp.py --dump /path/fused.pt
    ./run.sh check_fusion_tp.py --compare /path/plain.pt /path/fused.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--dump")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()

    if args.compare:
        plain, fused = (torch.load(path) for path in args.compare)
        for block in plain:
            for name in plain[block]:
                worst, count = 0.0, 0
                for a_list, b_list in zip(plain[block][name], fused[block][name]):
                    for a, b in zip(a_list, b_list):
                        count += 1
                        assert a.shape == b.shape, (block, name, a.shape, b.shape)
                        worst = max(worst, float((a.float() - b.float()).abs().max() / (a.float().abs().max() + 1e-9)))
                print(f"{block}.{name}: {count} values, max relative difference={worst:.2e}")
        return

    import check_fusion as C
    import workloads as W
    from nnsight.modeling.vllm import VLLM

    model = VLLM(args.model, dispatch=True, tensor_parallel_size=args.tp, gpu_memory_utilization=0.3, max_model_len=1024)
    config = model.vllm_entrypoint.llm_engine.model_config.hf_config
    L = config.num_hidden_layers // 2
    v = torch.randn(config.hidden_size, generator=torch.Generator().manual_seed(0))
    prompts = W.make_prompts(model.tokenizer, args.B, 48)
    out = {}
    for block in (C.read_block, C.steer_block, C.swap_block, C.lens_block):
        out[block.__name__] = block(model, prompts, args.T, L, v)
        print(block.__name__, "done", flush=True)
    torch.save(out, args.dump)


if __name__ == "__main__":
    main()
