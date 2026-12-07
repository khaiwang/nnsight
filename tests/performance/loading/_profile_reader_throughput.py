"""Measure raw pread throughput for the async reader vs safe_open. Single process."""
import os, sys, time, torch
from safetensors.torch import safe_open

from nnsight.modeling.loader import (
    resolve_shard_paths, SafetensorsIndex, IOPlanBuilder, AsyncShardReader,
)

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
shard_paths = resolve_shard_paths(repo)
total_bytes = sum(os.path.getsize(p) for p in shard_paths)

# 1. Our async reader (non-TP, full reads)
index = SafetensorsIndex.from_shard_paths(shard_paths)
io_plan = IOPlanBuilder.build(index, tp_plan=None, rank=0, world_size=1)
reader = AsyncShardReader(index, io_plan)

t0 = time.perf_counter()
for name in index.tensors:
    result = reader.get(name)
t1 = time.perf_counter()

pread_time = t1 - t0
pread_bw = total_bytes / 1e9 / pread_time
print(f"async reader (pread): {pread_time:.3f}s  ({pread_bw:.1f} GB/s)")

# 2. safe_open for comparison
t0 = time.perf_counter()
for path in shard_paths:
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            t = f.get_tensor(name)
t1 = time.perf_counter()

safe_time = t1 - t0
safe_bw = total_bytes / 1e9 / safe_time
print(f"safe_open:            {safe_time:.3f}s  ({safe_bw:.1f} GB/s)")

# 3. Raw pread (no tensor creation)
t0 = time.perf_counter()
for path in shard_paths:
    fd = os.open(path, os.O_RDONLY)
    for name in index.offset_ordered_keys(path):
        meta = index.tensors[name]
        buf = os.pread(fd, meta.byte_end - meta.byte_start, meta.byte_start)
    os.close(fd)
t1 = time.perf_counter()

raw_time = t1 - t0
raw_bw = total_bytes / 1e9 / raw_time
print(f"raw pread (no clone): {raw_time:.3f}s  ({raw_bw:.1f} GB/s)")

# 4. Raw pread + frombuffer + clone
t0 = time.perf_counter()
from nnsight.modeling.loader import _SAFETENSORS_DTYPE
for path in shard_paths:
    fd = os.open(path, os.O_RDONLY)
    for name in index.offset_ordered_keys(path):
        meta = index.tensors[name]
        buf = bytearray(os.pread(fd, meta.byte_end - meta.byte_start, meta.byte_start))
        t = torch.frombuffer(buf, dtype=_SAFETENSORS_DTYPE[meta.dtype_str]).reshape(meta.shape).clone()
    os.close(fd)
t1 = time.perf_counter()

clone_time = t1 - t0
clone_bw = total_bytes / 1e9 / clone_time
print(f"pread+frombuf+clone:  {clone_time:.3f}s  ({clone_bw:.1f} GB/s)")
