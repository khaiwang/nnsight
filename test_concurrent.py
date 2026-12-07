"""Test concurrent inter-request batching via nnsight-serve.

Two test scenarios:

Case 1 (nnsight multi-invoke batch):
    One client sends multiple invokes in a single trace. Already covered
    by test_serve.py::TestBatching. Included here for completeness.

Case 2 (vLLM inter-request batch):
    Two separate client PROCESSES send independent requests simultaneously.
    vLLM's scheduler may batch them into the same forward pass. Tests that
    mediators from different traces don't interfere with each other.

Requires a running nnsight-serve:
    CUDA_VISIBLE_DEVICES=1 python -m nnsight.modeling.vllm.serve.cli \
        Qwen/Qwen2.5-0.5B-Instruct --port 6679 --gpu-memory-utilization 0.3
"""

import os
import subprocess
import sys
import tempfile
import time

import torch

PYTHON = os.environ.get("NNSIGHT_PYTHON", sys.executable)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SERVE_URL = "http://127.0.0.1:6679"
# Use a different GPU than the server for meta model init.
CLIENT_GPU = os.environ.get("CLIENT_GPU", "2")


def make_client_script(name, prompt, layer, intervention=None, save_path=None):
    """Generate a standalone client script."""
    intervention_line = ""
    if intervention == "zero_mlp":
        intervention_line = (
            f"    model.model.layers[{layer}].mlp.output = torch.zeros_like("
            f"model.model.layers[{layer}].mlp.output)\n"
        )

    return f'''
import os, torch, time
os.environ["CUDA_VISIBLE_DEVICES"] = "{CLIENT_GPU}"

from nnsight.modeling.vllm import VLLM

model = VLLM("{MODEL}")
start = time.time()

with model.trace("{prompt}", temperature=0.0, top_p=1, serve="{SERVE_URL}"):
{intervention_line}    hidden = model.model.layers[{layer}].output[0].save()
    logits = model.logits.output.save()

elapsed = time.time() - start
token = model.tokenizer.decode(logits.argmax(dim=-1))
all_zero = torch.all(hidden == 0).item()

result = {{
    "name": "{name}",
    "token": token,
    "shape": list(hidden.shape),
    "all_zero": all_zero,
    "elapsed": elapsed,
}}
torch.save(result, "{save_path}")
print(f"[{name}] token={{token!r}}, all_zero={{all_zero}}, elapsed={{elapsed:.2f}}s")
'''


def run_client(name, prompt, layer, intervention=None):
    """Launch a client as a separate subprocess, return result path."""
    save_path = os.path.join(tempfile.gettempdir(), f"nnsight_client_{name}.pt")
    script = make_client_script(name, prompt, layer, intervention, save_path)

    proc = subprocess.Popen(
        [PYTHON, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc, save_path


def collect(proc, save_path, timeout=120):
    """Wait for subprocess and load result."""
    stdout, stderr = proc.communicate(timeout=timeout)
    if proc.returncode != 0:
        # Print last 1000 chars of stderr for debugging.
        err = stderr.decode()[-1000:]
        raise RuntimeError(f"Client failed (exit {proc.returncode}):\n{err}")
    result = torch.load(save_path, weights_only=False)
    os.remove(save_path)
    print(stdout.decode().strip())
    return result


# =============================================================================
# Case 2: vLLM inter-request batching (separate processes)
# =============================================================================


def test_inter_request_capture():
    """Two separate clients capture from different prompts simultaneously.
    vLLM may batch them in the same forward pass."""

    print("=" * 60)
    print("Case 2a: Two separate clients, different prompts, both capturing")
    print("=" * 60)

    # Launch both clients at the same time.
    proc_a, path_a = run_client(
        "client_A", "The Eiffel Tower is located in the city of", layer=5
    )
    proc_b, path_b = run_client(
        "client_B", "Madison Square Garden is located in the city of", layer=5
    )

    result_a = collect(proc_a, path_a)
    result_b = collect(proc_b, path_b)

    assert "Paris" in result_a["token"], f"Client A: expected Paris, got {result_a['token']}"
    assert "New" in result_b["token"], f"Client B: expected New, got {result_b['token']}"
    assert result_a["shape"][1] == 896
    assert result_b["shape"][1] == 896
    print("PASSED\n")


def test_inter_request_intervention_isolation():
    """One client intervenes (zeros MLP), the other captures cleanly.
    The intervention must NOT leak across requests."""

    print("=" * 60)
    print("Case 2b: One client intervenes, one captures cleanly")
    print("=" * 60)

    proc_clean, path_clean = run_client(
        "clean", "The Eiffel Tower is located in the city of", layer=-2
    )
    proc_corrupt, path_corrupt = run_client(
        "corrupt", "The Eiffel Tower is located in the city of", layer=-2,
        intervention="zero_mlp"
    )

    result_clean = collect(proc_clean, path_clean)
    result_corrupt = collect(proc_corrupt, path_corrupt)

    print(f"  Clean:     token={result_clean['token']!r}")
    print(f"  Corrupted: token={result_corrupt['token']!r}")

    # Clean client should NOT be affected by the corrupted client's intervention.
    assert "Paris" in result_clean["token"], (
        f"ISOLATION FAILURE: clean client predicted {result_clean['token']!r}, expected Paris"
    )

    # Corrupted client's intervention should change the prediction.
    assert "Paris" not in result_corrupt["token"], (
        f"Intervention didn't take effect: corrupted client still predicted {result_corrupt['token']!r}"
    )

    print("PASSED\n")


def test_inter_request_stress():
    """Launch 6 clients simultaneously with different prompts and layers."""

    print("=" * 60)
    print("Case 2c: 6 simultaneous clients, different prompts and layers")
    print("=" * 60)

    tasks = [
        ("s0", "The capital of France is", 0, None),
        ("s1", "The capital of Japan is", 5, None),
        ("s2", "The capital of Germany is", 10, None),
        ("s3", "The capital of Italy is", 15, None),
        ("s4", "The capital of Spain is", 20, None),
        ("s5", "The capital of France is", 0, "zero_mlp"),  # Same prompt as s0 but with intervention.
    ]

    procs = []
    for name, prompt, layer, interv in tasks:
        proc, path = run_client(name, prompt, layer, interv)
        procs.append((name, proc, path))

    results = {}
    for name, proc, path in procs:
        results[name] = collect(proc, path)

    # All should have valid shapes.
    for name, r in results.items():
        assert r["shape"][1] == 896, f"{name}: wrong hidden dim {r['shape']}"
        print(f"  {name}: token={r['token']!r}, all_zero={r['all_zero']}, elapsed={r['elapsed']:.1f}s")

    # s0 and s5 have the same prompt but s5 has intervention — predictions should differ.
    assert results["s0"]["token"] != results["s5"]["token"], (
        f"s0 and s5 have the same prompt but s5 has intervention — "
        f"predictions should differ: s0={results['s0']['token']!r}, s5={results['s5']['token']!r}"
    )

    print("PASSED\n")


if __name__ == "__main__":
    test_inter_request_capture()
    test_inter_request_intervention_isolation()
    test_inter_request_stress()
    print("All concurrency tests passed!")
