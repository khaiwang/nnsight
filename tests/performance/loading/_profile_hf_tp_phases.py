"""Profile HF's own TP loading for comparison. Run with torchrun --nproc_per_node=2."""
import os, sys, time, torch, torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank)

from transformers import AutoModelForCausalLM

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"

dist.barrier()
t0 = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(
    repo, tp_plan="auto", torch_dtype=torch.bfloat16,
)
torch.cuda.synchronize()
dist.barrier()
t1 = time.perf_counter()

if rank == 0:
    print(f"\nHF from_pretrained ({repo}, TP={dist.get_world_size()}): {t1-t0:.3f}s")
    sys.stdout.flush()

del model
dist.destroy_process_group()
