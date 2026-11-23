"""One site, B requests: how the B per-request intervention bodies can be executed.

Standalone torch (no vLLM, no nnsight), so it runs under any interpreter,
including a free-threaded one. The slab is one decode step of a Qwen3-8B-sized
model: ``[B, 4096]`` bf16 hidden and residual, a ``[151936, 4096]`` unembedding.

Modes
  seq         a Python loop over the B row views on one thread (what the greenlet
              loop does, minus nnsight's own bookkeeping)
  threads     K OS threads, each looping over B/K row views, all on the caller's stream
  streams     the same with one CUDA stream per thread
  vectorized  the body written by hand over all rows
  vmap        torch.vmap of the per-request body over the rows

For each: ``cpu_ms`` is the wall time until Python has issued everything,
``total_ms`` adds a synchronize, so ``total - cpu`` is GPU work still queued.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

D, V = 4096, 151936


def body_read(a, b, v, W, g):
    return a[-1].clone()


def body_steer(a, b, v, W, g):
    a[-1] += v
    return a


def body_lens(a, b, v, W, g):
    r = a[-1:] + b[-1:]
    return F.linear(F.rms_norm(r, (D,), g), W).argmax(-1)


def body_cond(a, b, v, W, g):
    if bool(((a[-1] + b[-1]).float() @ v.float()) > 0):
        a[-1] += v


BODIES = {"read": body_read, "steer": body_steer, "lens": body_lens, "cond": body_cond}


def vec_read(A, Bm, v, W, g):
    return A.clone()


def vec_steer(A, Bm, v, W, g):
    A += v


def vec_lens(A, Bm, v, W, g):
    return F.linear(F.rms_norm(A + Bm, (D,), g), W).argmax(-1)


def vec_cond(A, Bm, v, W, g):
    hit = ((A + Bm).float() @ v.float()) > 0
    A += torch.where(hit[:, None], v, torch.zeros_like(v))


VECS = {"read": vec_read, "steer": vec_steer, "lens": vec_lens, "cond": vec_cond}


def run_seq(body, A, Bm, v, W, g, lo, hi):
    for i in range(lo, hi):
        body(A.narrow(0, i, 1), Bm.narrow(0, i, 1), v, W, g)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--bodies", nargs="+", default=["read", "steer", "lens", "cond"])
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gil = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    dev = torch.device("cuda")
    torch.manual_seed(0)
    W = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * 0.02
    g = torch.ones(D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(D, device=dev, dtype=torch.bfloat16)
    rows = []

    def measure(fn, streams=()):
        cpu, total = [], []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn()
            mid = time.perf_counter()
            for stream in streams:
                stream.synchronize()
            torch.cuda.synchronize()
            end = time.perf_counter()
            cpu.append(mid - start)
            total.append(end - start)
        return round(1e3 * statistics.median(cpu), 3), round(1e3 * statistics.median(total), 3)

    with torch.inference_mode():
        for B in args.B:
            A = torch.randn(B, D, device=dev, dtype=torch.bfloat16)
            Bm = torch.randn(B, D, device=dev, dtype=torch.bfloat16)
            for name in args.bodies:
                body, vec = BODIES[name], VECS[name]
                modes = {"seq": (lambda: run_seq(body, A, Bm, v, W, g, 0, B), ())}
                for K in args.threads:
                    if K > B:
                        continue
                    pool = ThreadPoolExecutor(K)
                    bounds = [(B * k // K, B * (k + 1) // K) for k in range(K)]
                    main_stream = torch.cuda.current_stream()
                    own = [torch.cuda.Stream() for _ in range(K)]

                    def shared(lo, hi):
                        # inference_mode and the current stream are per thread
                        with torch.inference_mode(), torch.cuda.stream(main_stream):
                            run_seq(body, A, Bm, v, W, g, lo, hi)

                    def separate(k, lo, hi):
                        with torch.inference_mode(), torch.cuda.stream(own[k]):
                            run_seq(body, A, Bm, v, W, g, lo, hi)

                    def go_shared(pool=pool, bounds=bounds, shared=shared):
                        list(pool.map(lambda b: shared(*b), bounds))

                    def go_separate(pool=pool, bounds=bounds, separate=separate):
                        list(pool.map(lambda kb: separate(kb[0], *kb[1]), enumerate(bounds)))

                    modes[f"threads{K}"] = (go_shared, ())
                    modes[f"streams{K}"] = (go_separate, tuple(own))
                modes["vectorized"] = (lambda: vec(A, Bm, v, W, g), ())
                if name != "cond":
                    def vm(body=body):
                        return torch.vmap(lambda a, b: body(a, b, v, W, g))(A.unsqueeze(1), Bm.unsqueeze(1))
                    modes["vmap"] = (vm, ())
                for mode, (fn, streams) in modes.items():
                    for _ in range(3):
                        fn()
                    cpu, total = measure(fn, streams)
                    row = {"gil": gil, "py": sys.version.split()[0], "body": name, "B": B, "mode": mode,
                           "cpu_ms": cpu, "total_ms": total}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
