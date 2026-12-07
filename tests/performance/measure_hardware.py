#!/usr/bin/env python3
"""Measure fundamental hardware transfer rates for model loading optimization.

Run with: python measure_hardware.py [--gpu 0] [--sizes 1,4,16,64,256]

Measures:
  1. CPU tensor clone (pageable memory)
  2. CPU→GPU transfer from unpinned (pageable) memory
  3. CPU→GPU transfer from pinned memory
  4. pin_memory() cost
  5. Sequential disk read bandwidth (single thread, dd-style)
  6. RunAI streamer bandwidth (if available)
  7. CUDA malloc/free cycle time

All results are median of N trials to avoid outlier noise.
"""

import argparse
import os
import statistics
import tempfile
import time

import torch


def measure_cpu_clone(sizes_mb, trials=20, warmup=3, dtype=torch.bfloat16):
    """Measure CPU tensor.clone() throughput."""
    results = {}
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / bytes_per_elem)
        src = torch.randn(numel, dtype=dtype)
        for _ in range(warmup):
            _ = src.clone()
        times = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _ = src.clone()
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        bw = sz_mb / 1024 / med if med > 0 else 0
        results[sz_mb] = {"median_ms": med * 1000, "bw_gb_s": bw}
    return results


def measure_cpu_to_gpu_unpinned(sizes_mb, device, trials=20, warmup=3, dtype=torch.bfloat16):
    """Measure .to(cuda) from pageable (unpinned) CPU memory."""
    results = {}
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / bytes_per_elem)
        src = torch.randn(numel, dtype=dtype)
        for _ in range(warmup):
            _ = src.to(device)
            torch.cuda.synchronize(device)
        times = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _ = src.to(device)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        bw = sz_mb / 1024 / med if med > 0 else 0
        results[sz_mb] = {"median_ms": med * 1000, "bw_gb_s": bw}
    return results


def measure_cpu_to_gpu_pinned(sizes_mb, device, trials=20, warmup=3, dtype=torch.bfloat16):
    """Measure .to(cuda) from pinned CPU memory."""
    results = {}
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / bytes_per_elem)
        src = torch.randn(numel, dtype=dtype).pin_memory()
        for _ in range(warmup):
            _ = src.to(device)
            torch.cuda.synchronize(device)
        times = []
        for _ in range(trials):
            t0 = time.perf_counter()
            _ = src.to(device)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        bw = sz_mb / 1024 / med if med > 0 else 0
        results[sz_mb] = {"median_ms": med * 1000, "bw_gb_s": bw}
    return results


def measure_pin_memory(sizes_mb, trials=20, warmup=3, dtype=torch.bfloat16):
    """Measure tensor.pin_memory() cost."""
    results = {}
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / bytes_per_elem)
        for _ in range(warmup):
            src = torch.randn(numel, dtype=dtype)
            _ = src.pin_memory()
        times = []
        for _ in range(trials):
            src = torch.randn(numel, dtype=dtype)
            t0 = time.perf_counter()
            _ = src.pin_memory()
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        bw = sz_mb / 1024 / med if med > 0 else 0
        results[sz_mb] = {"median_ms": med * 1000, "bw_gb_s": bw}
    return results


def measure_disk_read_bw(size_gb=2.0, block_mb=16):
    """Measure sequential disk read bandwidth using a temp file."""
    size_bytes = int(size_gb * 1024**3)
    block_bytes = int(block_mb * 1024**2)

    tmpdir = tempfile.gettempdir()
    tmpfile = os.path.join(tmpdir, "bench_disk_read.bin")

    # Write test file
    print(f"  Writing {size_gb:.1f} GB test file to {tmpdir}...")
    with open(tmpfile, "wb") as f:
        remaining = size_bytes
        chunk = b"\x00" * block_bytes
        while remaining > 0:
            to_write = min(remaining, block_bytes)
            f.write(chunk[:to_write])
            remaining -= to_write
    os.sync()

    # Evict from page cache
    fd = os.open(tmpfile, os.O_RDONLY)
    os.posix_fadvise(fd, 0, size_bytes, os.POSIX_FADV_DONTNEED)
    os.close(fd)

    # Sequential read
    t0 = time.perf_counter()
    with open(tmpfile, "rb") as f:
        while f.read(block_bytes):
            pass
    elapsed = time.perf_counter() - t0

    os.unlink(tmpfile)
    bw = size_gb / elapsed if elapsed > 0 else 0
    return {"elapsed_s": elapsed, "bw_gb_s": bw, "size_gb": size_gb}


def measure_cuda_malloc_free(sizes_mb, device, trials=50, warmup=5):
    """Measure CUDA memory allocation + free cycle time."""
    results = {}
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / 2)  # bf16
        for _ in range(warmup):
            t = torch.empty(numel, dtype=torch.bfloat16, device=device)
            del t
            torch.cuda.synchronize(device)
        times = []
        for _ in range(trials):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            t = torch.empty(numel, dtype=torch.bfloat16, device=device)
            torch.cuda.synchronize(device)
            dt_alloc = time.perf_counter() - t0
            t1 = time.perf_counter()
            del t
            torch.cuda.synchronize(device)
            dt_free = time.perf_counter() - t1
            times.append((dt_alloc, dt_free))
        med_alloc = statistics.median(t[0] for t in times)
        med_free = statistics.median(t[1] for t in times)
        results[sz_mb] = {
            "alloc_ms": med_alloc * 1000,
            "free_ms": med_free * 1000,
        }
    return results


def measure_clone_plus_to_gpu(sizes_mb, device, trials=20, warmup=3, dtype=torch.bfloat16):
    """Measure combined clone() + .to(cuda) — the deferred path end-to-end."""
    results = {}
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    for sz_mb in sizes_mb:
        numel = int(sz_mb * 1024 * 1024 / bytes_per_elem)
        src = torch.randn(numel, dtype=dtype)
        for _ in range(warmup):
            cloned = src.clone()
            _ = cloned.to(device)
            torch.cuda.synchronize(device)
        times = []
        for _ in range(trials):
            t0 = time.perf_counter()
            cloned = src.clone()
            _ = cloned.to(device)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        bw = sz_mb / 1024 / med if med > 0 else 0
        results[sz_mb] = {"median_ms": med * 1000, "bw_gb_s": bw}
    return results


def measure_concurrent_to_gpu(size_mb, device, n_threads=4, tensors_per_thread=100,
                               dtype=torch.bfloat16):
    """Measure CPU→GPU throughput with multiple threads competing.

    Simulates HF worker threads each doing .to(cuda) on their own tensors.
    """
    import threading

    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    numel = int(size_mb * 1024 * 1024 / bytes_per_elem)

    # Pre-allocate source tensors
    all_srcs = [[torch.randn(numel, dtype=dtype) for _ in range(tensors_per_thread)]
                for _ in range(n_threads)]
    thread_times = [0.0] * n_threads
    barrier = threading.Barrier(n_threads)

    def worker(tid):
        barrier.wait()
        t0 = time.perf_counter()
        for src in all_srcs[tid]:
            _ = src.to(device)
        torch.cuda.synchronize(device)
        thread_times[tid] = time.perf_counter() - t0

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    wall = max(thread_times)
    total_mb = size_mb * tensors_per_thread * n_threads
    bw = total_mb / 1024 / wall if wall > 0 else 0
    per_tensor = wall / tensors_per_thread * 1000  # ms, per thread
    return {
        "wall_s": wall,
        "total_mb": total_mb,
        "bw_gb_s": bw,
        "per_tensor_ms": per_tensor,
        "n_threads": n_threads,
    }


def main():
    parser = argparse.ArgumentParser(description="Measure hardware transfer rates")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--sizes", default="1,4,16,64,256",
                        help="Comma-separated tensor sizes in MB")
    parser.add_argument("--skip-disk", action="store_true",
                        help="Skip disk bandwidth test")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    sizes = [float(x) for x in args.sizes.split(",")]

    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Tensor sizes: {sizes} MB")
    print(f"dtype: bfloat16 (2 bytes/elem)")
    print()

    # 1. CPU clone
    print("=" * 70)
    print("1. CPU tensor.clone() (pageable memory)")
    print("=" * 70)
    r = measure_cpu_clone(sizes)
    print(f"  {'Size(MB)':<10} {'Median(ms)':<12} {'BW(GB/s)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['median_ms']:<12.3f} {v['bw_gb_s']:<10.2f}")

    # 2. CPU→GPU unpinned
    print()
    print("=" * 70)
    print("2. CPU→GPU .to(cuda) from UNPINNED memory")
    print("=" * 70)
    r = measure_cpu_to_gpu_unpinned(sizes, device)
    print(f"  {'Size(MB)':<10} {'Median(ms)':<12} {'BW(GB/s)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['median_ms']:<12.3f} {v['bw_gb_s']:<10.2f}")

    # 3. CPU→GPU pinned
    print()
    print("=" * 70)
    print("3. CPU→GPU .to(cuda) from PINNED memory")
    print("=" * 70)
    r = measure_cpu_to_gpu_pinned(sizes, device)
    print(f"  {'Size(MB)':<10} {'Median(ms)':<12} {'BW(GB/s)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['median_ms']:<12.3f} {v['bw_gb_s']:<10.2f}")

    # 4. pin_memory() cost
    print()
    print("=" * 70)
    print("4. tensor.pin_memory() cost")
    print("=" * 70)
    r = measure_pin_memory(sizes)
    print(f"  {'Size(MB)':<10} {'Median(ms)':<12} {'BW(GB/s)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['median_ms']:<12.3f} {v['bw_gb_s']:<10.2f}")

    # 5. Clone + to(cuda) combined (deferred path)
    print()
    print("=" * 70)
    print("5. clone() + .to(cuda) combined (deferred path end-to-end)")
    print("=" * 70)
    r = measure_clone_plus_to_gpu(sizes, device)
    print(f"  {'Size(MB)':<10} {'Median(ms)':<12} {'BW(GB/s)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['median_ms']:<12.3f} {v['bw_gb_s']:<10.2f}")

    # 6. CUDA malloc/free
    print()
    print("=" * 70)
    print("6. CUDA malloc + free cycle time")
    print("=" * 70)
    r = measure_cuda_malloc_free(sizes, device)
    print(f"  {'Size(MB)':<10} {'Alloc(ms)':<12} {'Free(ms)':<10}")
    for sz, v in r.items():
        print(f"  {sz:<10.0f} {v['alloc_ms']:<12.4f} {v['free_ms']:<10.4f}")

    # 7. Concurrent CPU→GPU (simulates HF worker contention)
    print()
    print("=" * 70)
    print("7. Concurrent CPU→GPU (4 threads, 3MB tensors, 100 each)")
    print("=" * 70)
    r = measure_concurrent_to_gpu(3.0, device, n_threads=4, tensors_per_thread=100)
    print(f"  Wall time:      {r['wall_s']:.2f}s")
    print(f"  Total data:     {r['total_mb']:.0f} MB")
    print(f"  Aggregate BW:   {r['bw_gb_s']:.2f} GB/s")
    print(f"  Per-tensor/thr: {r['per_tensor_ms']:.3f} ms")

    # 8. Disk read bandwidth
    if not args.skip_disk:
        print()
        print("=" * 70)
        print("8. Sequential disk read bandwidth (2 GB, cold cache)")
        print("=" * 70)
        r = measure_disk_read_bw(size_gb=2.0)
        print(f"  Read {r['size_gb']:.1f} GB in {r['elapsed_s']:.2f}s")
        print(f"  Bandwidth: {r['bw_gb_s']:.2f} GB/s")


if __name__ == "__main__":
    main()
