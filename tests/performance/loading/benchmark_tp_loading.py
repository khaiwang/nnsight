"""Benchmark: TP model loading — our pread loader vs HF from_pretrained.

Compares wall-clock time for loading a model with tensor parallelism using:
  hf       — from_pretrained with tp_plan="auto" (safetensors mmap + HF TP)
  pread    — our async pread loader with TP-aware partial reads + gloo scatter
  pread_gd — same as pread but with gpu_direct placement

Launched via torchrun for multi-process distributed:
  torchrun --nproc_per_node=2 benchmark_tp_loading.py --model Qwen/Qwen3-0.6B
  torchrun --nproc_per_node=4 benchmark_tp_loading.py --model Qwen/Qwen2.5-3B
"""

import argparse
import gc
import os
import time

import torch
import torch.distributed as dist


def get_rank():
    return dist.get_rank()

def get_world_size():
    return dist.get_world_size()

def is_main():
    return get_rank() == 0

def log(msg):
    if is_main():
        print(msg, flush=True)


def evict_model_pages(model_id: str, revision: str = "main"):
    """Drop page cache for model shard files via FADV_DONTNEED."""
    from huggingface_hub import snapshot_download
    from pathlib import Path

    model_dir = snapshot_download(model_id, revision=revision, local_files_only=True)
    shard_paths = sorted(Path(model_dir).glob("*.safetensors"))
    total = 0
    for path in shard_paths:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
            total += size
        finally:
            os.close(fd)
    log(f"  [cache] Evicted {total / 1e9:.1f} GB via FADV_DONTNEED")


def resolve_model_size_gb(model_id: str, revision: str = "main") -> float:
    from huggingface_hub import snapshot_download
    from pathlib import Path

    model_dir = snapshot_download(model_id, revision=revision, local_files_only=True)
    paths = list(Path(model_dir).glob("*.safetensors"))
    return sum(p.stat().st_size for p in paths) / 1e9


def unload(model):
    if model is not None:
        del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_hf_tp(model_id: str, revision: str = "main") -> float:
    """Load with vanilla HF from_pretrained + tp_plan='auto'."""
    from transformers import AutoModelForCausalLM

    rank = get_rank()
    torch.cuda.reset_peak_memory_stats(rank)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision,
        tp_plan="auto", torch_dtype=torch.bfloat16,
    )

    torch.cuda.synchronize()
    dist.barrier()
    wall = time.perf_counter() - t0

    peak_alloc = torch.cuda.max_memory_allocated(rank) / 1e6
    log(f"  rank={rank} peak_alloc={peak_alloc:.0f} MB")

    unload(model)
    return wall


def run_pread_tp(model_id: str, revision: str = "main",
                 gpu_direct: bool = False) -> float:
    """Load with our pread-based lazy state dict + tp_plan='auto'."""
    from nnsight import LanguageModel

    rank = get_rank()
    torch.cuda.reset_peak_memory_stats(rank)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()

    model = LanguageModel(
        model_id, revision=revision,
        tp_plan="auto", torch_dtype=torch.bfloat16,
        gpu_direct=gpu_direct,
        dispatch=True,
    )

    torch.cuda.synchronize()
    dist.barrier()
    wall = time.perf_counter() - t0

    peak_alloc = torch.cuda.max_memory_allocated(rank) / 1e6
    log(f"  rank={rank} peak_alloc={peak_alloc:.0f} MB")

    unload(model)
    return wall


def run_pread_tp_gd(model_id: str, revision: str = "main") -> float:
    """Our pread loader with gpu_direct=True."""
    return run_pread_tp(model_id, revision=revision, gpu_direct=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    "hf": run_hf_tp,
    "pread": run_pread_tp,
    "pread_gd": run_pread_tp_gd,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--experiments", nargs="+",
                        default=list(EXPERIMENTS.keys()),
                        choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-drop-caches", action="store_true")
    args = parser.parse_args()

    # torch.distributed should already be initialized by torchrun
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = get_rank()
    world_size = get_world_size()
    torch.cuda.set_device(rank)

    model_size_gb = resolve_model_size_gb(args.model, args.revision)

    log(f"Model:      {args.model}")
    log(f"Size:       {model_size_gb:.1f} GB")
    log(f"TP:         {world_size} GPUs")
    log(f"Experiments: {args.experiments}")
    log(f"Repeats:    {args.repeats}")
    log("")

    results = []

    for exp_name in args.experiments:
        runner = EXPERIMENTS[exp_name]

        for rep in range(args.repeats):
            # Cache eviction (all ranks, so page cache is cold for everyone)
            if not args.no_drop_caches:
                evict_model_pages(args.model, args.revision)
            dist.barrier()

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            log(f"--- {exp_name} (repeat {rep + 1}/{args.repeats}) ---")
            try:
                wall = runner(args.model, revision=args.revision)
                bw = model_size_gb / wall if wall > 0 else 0
                # Collect all ranks' wall times
                wall_tensor = torch.tensor([wall], device=f"cuda:{rank}")
                all_walls = [torch.zeros(1, device=f"cuda:{rank}") for _ in range(world_size)]
                dist.all_gather(all_walls, wall_tensor)
                if is_main():
                    walls = [t.item() for t in all_walls]
                    max_wall = max(walls)
                    bw_eff = model_size_gb / max_wall if max_wall > 0 else 0
                    results.append((exp_name, rep, max_wall, bw_eff))
                    log(f"  wall={max_wall:.2f}s  bw={bw_eff:.2f} GB/s  "
                        f"(per-rank: {['%.2f' % w for w in walls]})")
            except Exception as e:
                log(f"  [ERROR] {exp_name}: {e}")
                import traceback
                traceback.print_exc()
                results.append((exp_name, rep, 0, 0))

            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()

    # Summary
    if is_main():
        log(f"\n{'='*60}")
        log(f"SUMMARY — {args.model} TP={world_size}")
        log(f"{'='*60}")
        log(f"{'Experiment':<12} {'Rep':<5} {'Wall (s)':<10} {'BW (GB/s)':<10}")
        log(f"{'-'*47}")
        for exp_name, rep, wall, bw in results:
            log(f"{exp_name:<12} {rep:<5} {wall:<10.2f} {bw:<10.2f}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
