"""Cost of running a request's site work in another process or subinterpreter.

Process: the parent sends a row view of a CUDA slab to a spawned child over a
torch.multiprocessing queue (CUDA IPC), the child adds a vector in place and
acknowledges. Reports the round trip per message, the first-message cost, and the
child's GPU memory. Subinterpreter: whether ``import torch`` works in one.
"""
import json
import statistics
import subprocess
import sys
import time

import torch
import torch.multiprocessing as mp

D = 4096


def child(inbox, outbox):
    v = None
    while True:
        item = inbox.get()
        if item is None:
            return
        if v is None:
            v = torch.ones(D, device=item.device, dtype=item.dtype)
        item[-1] += v
        torch.cuda.synchronize()
        outbox.put(1)


def subinterpreter() -> str:
    code = (
        "import _xxsubinterpreters as si\n"
        "i = si.create()\n"
        "try:\n"
        "    r = si.run_string(i, 'import torch')\n"
        "    print('ok' if r is None else repr(r))\n"
        "except Exception as e:\n"
        "    print(type(e).__name__, str(e)[:300])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    return (out.stdout + out.stderr).strip()[-400:]


def main():
    print(json.dumps({"subinterpreter_import_torch": subinterpreter()}), flush=True)
    ctx = mp.get_context("spawn")
    inbox, outbox = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=child, args=(inbox, outbox), daemon=True)
    proc.start()
    for B in (16, 256):
        slab = torch.zeros(B, D, device="cuda", dtype=torch.bfloat16)
        start = time.perf_counter()
        inbox.put(slab.narrow(0, 0, 1)); outbox.get()
        first = time.perf_counter() - start
        times = []
        for rep in range(5):
            for i in range(B):
                start = time.perf_counter()
                inbox.put(slab.narrow(0, i, 1))
                outbox.get()
                times.append(time.perf_counter() - start)
        torch.cuda.synchronize()
        ok = bool((slab[1:].float().sum(-1) == 5 * D).all())
        mem = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        child_mem = [l for l in mem.splitlines() if l.startswith(str(proc.pid))]
        print(json.dumps({"B": B, "first_ms": round(1e3 * first, 2),
                          "roundtrip_ms_median": round(1e3 * statistics.median(times), 3),
                          "site_ms_for_B": round(1e3 * statistics.median(times) * B, 1),
                          "writes_visible_in_parent": ok, "child_gpu_mem": child_mem}), flush=True)
    inbox.put(None)
    proc.join(10)


if __name__ == "__main__":
    main()
