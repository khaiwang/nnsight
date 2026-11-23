"""Per-request body time split: inside torch calls vs. interpreter between them.

Each torch call in the body is bracketed with perf_counter by hand, so "torch"
is binding + dispatcher + CUDA launch and "python" is everything else in the
loop iteration. B=64 row views of a [64, 4096] bf16 slab, median of 200 loops.
"""
import json
import statistics
import time

import torch
import torch.nn.functional as F

import bench_options as O

pc = time.perf_counter
B = 64


def read(A, Bm, v, W, g):
    torch_t = 0.0
    for i in range(B):
        t = pc(); a = A.narrow(0, i, 1); torch_t += pc() - t
        t = pc(); x = a[-1]; torch_t += pc() - t
        t = pc(); x.clone(); torch_t += pc() - t
    return torch_t


def steer(A, Bm, v, W, g):
    torch_t = 0.0
    for i in range(B):
        t = pc(); a = A.narrow(0, i, 1); torch_t += pc() - t
        t = pc(); x = a[-1]; torch_t += pc() - t
        t = pc(); x += v; torch_t += pc() - t
        t = pc(); a[-1] = x; torch_t += pc() - t
    return torch_t


def lens(A, Bm, v, W, g):
    torch_t = 0.0
    for i in range(B):
        t = pc(); a = A.narrow(0, i, 1); b = Bm.narrow(0, i, 1); torch_t += pc() - t
        t = pc(); r = a[-1:] + b[-1:]; torch_t += pc() - t
        t = pc(); n = F.rms_norm(r, (O.D,), g); torch_t += pc() - t
        t = pc(); l = F.linear(n, W); torch_t += pc() - t
        t = pc(); l.argmax(-1); torch_t += pc() - t
    return torch_t


def main():
    dev = torch.device("cuda")
    W = torch.randn(O.V, O.D, device=dev, dtype=torch.bfloat16) * 0.02
    g = torch.ones(O.D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(O.D, device=dev, dtype=torch.bfloat16)
    A = torch.randn(B, O.D, device=dev, dtype=torch.bfloat16)
    Bm = torch.randn(B, O.D, device=dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        for fn in (read, steer, lens):
            walls, torches = [], []
            for rep in range(205):
                torch.cuda.synchronize()
                start = pc()
                inside = fn(A, Bm, v, W, g)
                wall = pc() - start
                if rep >= 5:
                    walls.append(wall); torches.append(inside)
            wall, inside = statistics.median(walls), statistics.median(torches)
            print(json.dumps({"body": fn.__name__, "B": B,
                              "loop_us_per_request": round(1e6 * wall / B, 2),
                              "inside_torch_calls_us_per_request": round(1e6 * inside / B, 2),
                              "interpreter_us_per_request": round(1e6 * (wall - inside) / B, 2)}), flush=True)


if __name__ == "__main__":
    main()
