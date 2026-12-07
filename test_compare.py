"""Compare serve= results with local (one-shot) execution.

Runs as two separate subprocess invocations to avoid GPU contention:
1. serve= against running nnsight-serve (GPU 1)
2. Local programmatic execution (GPU 2)

Both save tensors to disk, then the parent process compares.
"""

import os
import subprocess
import sys
import torch

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SERVE_URL = "http://127.0.0.1:6679"
PROMPT = "The Eiffel Tower is in the city of"
LAYER = 5
PYTHON = sys.executable

SERVE_SCRIPT = f'''
import os, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from nnsight.modeling.vllm import VLLM
model = VLLM("{MODEL}")

with model.trace("{PROMPT}", serve="{SERVE_URL}"):
    hidden = model.model.layers[{LAYER}].output[0].save()

torch.save(hidden.cpu(), "/tmp/nnsight_serve_result.pt")
print(f"Serve result: shape={{hidden.shape}}, dtype={{hidden.dtype}}")
'''

LOCAL_SCRIPT = f'''
import os, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from nnsight.modeling.vllm import VLLM
model = VLLM("{MODEL}", dispatch=True, gpu_memory_utilization=0.3)

with model.trace("{PROMPT}"):
    hidden = model.model.layers[{LAYER}].output[0].save()

torch.save(hidden.cpu(), "/tmp/nnsight_local_result.pt")
print(f"Local result: shape={{hidden.shape}}, dtype={{hidden.dtype}}")
'''


def run_script(name, script, env_override=None):
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    print(f"Running {name}...")
    result = subprocess.run(
        [PYTHON, "-c", script],
        capture_output=True, text=True, timeout=180, env=env,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    if result.returncode != 0:
        print(f"  STDERR:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"{name} failed with exit code {result.returncode}")
    print(f"  {result.stdout.strip()}")


def main():
    print(f"Model: {MODEL}")
    print(f"Prompt: {PROMPT!r}")
    print(f"Layer: {LAYER}\n")

    run_script("serve", SERVE_SCRIPT)
    run_script("local", LOCAL_SCRIPT)

    serve_result = torch.load("/tmp/nnsight_serve_result.pt", weights_only=True)
    local_result = torch.load("/tmp/nnsight_local_result.pt", weights_only=True)

    print(f"\nServe: {serve_result.shape} {serve_result.dtype}")
    print(f"Local: {local_result.shape} {local_result.dtype}")

    assert serve_result.shape == local_result.shape, (
        f"Shape mismatch: serve={serve_result.shape} vs local={local_result.shape}"
    )

    if torch.equal(serve_result, local_result):
        print("\nEXACT MATCH: bitwise identical results")
    else:
        diff = (serve_result.float() - local_result.float()).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        print(f"\nMax abs diff:  {max_diff:.6e}")
        print(f"Mean abs diff: {mean_diff:.6e}")
        if max_diff < 1e-3:
            print("Close enough (within 1e-3)")
        else:
            raise AssertionError(f"Significant mismatch: max_diff={max_diff}")

    print("\nAll checks passed!")

    # Cleanup.
    os.remove("/tmp/nnsight_serve_result.pt")
    os.remove("/tmp/nnsight_local_result.pt")


if __name__ == "__main__":
    main()
