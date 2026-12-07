"""Profile individual phases of TP loading. Run with torchrun --nproc_per_node=2."""
import os, sys, time, torch, torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank)

from nnsight.modeling.loader import (
    resolve_shard_paths, SafetensorsIndex, IOPlanBuilder, AsyncShardReader,
    resolve_tp_plan, LazyAsyncTensor,
)
from transformers import AutoConfig, AutoModelForCausalLM

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
shard_paths = resolve_shard_paths(repo)
config = AutoConfig.from_pretrained(repo)
model_class = AutoModelForCausalLM._model_mapping[type(config)]
tp_plan = resolve_tp_plan(config, model_class)

dist.barrier()
t0 = time.perf_counter()

index = SafetensorsIndex.from_shard_paths(shard_paths)
t1 = time.perf_counter()

io_plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=rank, world_size=dist.get_world_size())
t2 = time.perf_counter()

gloo_group = dist.new_group(backend="gloo")
t3 = time.perf_counter()

reader = AsyncShardReader(index, io_plan, gloo_group=gloo_group, rank=rank, world_size=dist.get_world_size())
lazy_sd = {
    name: LazyAsyncTensor(name, reader, meta.shape, meta.dtype_str)
    for name, meta in index.tensors.items()
}
t4 = time.perf_counter()

dist.barrier()
t5 = time.perf_counter()

model = model_class.from_pretrained(
    None, config=config, state_dict=lazy_sd,
    tp_plan="auto", torch_dtype=torch.bfloat16,
)

torch.cuda.synchronize()
dist.barrier()
t6 = time.perf_counter()

if rank == 0:
    print(f"\nPROFILE BREAKDOWN ({repo}, TP={dist.get_world_size()}):")
    print(f"  index parse:     {t1-t0:.3f}s")
    print(f"  IO plan build:   {t2-t1:.3f}s")
    print(f"  gloo group:      {t3-t2:.3f}s")
    print(f"  lazy state_dict: {t4-t3:.3f}s")
    print(f"  from_pretrained: {t6-t5:.3f}s  ← HF model init + weight loading")
    print(f"  TOTAL:           {t6-t0:.3f}s")
    sys.stdout.flush()

del model
dist.destroy_process_group()
