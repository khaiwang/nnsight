"""Probe: does the fast-lane op set survive vLLM 0.19.1's compile stack?

Op set under test, installed as a forward hook on one Qwen2 decoder layer
inside the Worker.load_model window (before any forward, so before dynamo):
  - index_select gather by a per-token slot map (req_map)
  - index_copy_ scatter into a persistent capture buffer
  - split-blend affine on the (hidden, residual) tuple

Pass criteria:
  1. Boot with default compilation (FULL_AND_PIECEWISE cudagraphs) succeeds.
  2. Identity spec reproduces normal output.
  3. Swapping buffer CONTENTS (no recompile) changes output -> captured
     graphs read live buffer contents.
  4. Swapping req_map back to the identity slot restores baseline output
     -> the gather index itself is live per-request routing.
  5. Capture buffer is populated by the scatter.
"""

import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from vllm.v1.worker.gpu_worker import Worker

MAX_TOKENS = 8192
MAX_SLOTS = 8
HOOK_LAYER = 12
state = {}


def _hook(module, args, output):
    h, r = output
    n = h.shape[0]
    rm = module.fl_req_map[:n]
    idx = module.fl_cap_idx[:n]
    module.fl_capture.index_copy_(0, idx, h + r)
    s = module.fl_scale.index_select(0, rm)
    a = module.fl_add.index_select(0, rm)
    return h * s + a, r * s


_orig_load = Worker.load_model


def load_model_patched(self, **kw):
    _orig_load(self, **kw)
    model = self.model_runner.model
    layer = model.model.layers[HOOK_LAYER]
    p = next(model.parameters())
    hidden = model.config.hidden_size
    dev, dt = p.device, p.dtype
    layer.register_buffer(
        "fl_scale", torch.ones(MAX_SLOTS, hidden, device=dev, dtype=dt), persistent=False
    )
    layer.register_buffer(
        "fl_add", torch.zeros(MAX_SLOTS, hidden, device=dev, dtype=dt), persistent=False
    )
    layer.register_buffer(
        "fl_req_map",
        torch.zeros(MAX_TOKENS, device=dev, dtype=torch.int64),
        persistent=False,
    )
    layer.register_buffer(
        "fl_capture",
        torch.zeros(MAX_TOKENS, hidden, device=dev, dtype=dt),
        persistent=False,
    )
    layer.register_buffer(
        "fl_cap_idx", torch.arange(MAX_TOKENS, device=dev), persistent=False
    )
    layer.register_forward_hook(_hook)
    state["layer"] = layer
    print(f"[probe] hook installed on layer {HOOK_LAYER}", flush=True)


Worker.load_model = load_model_patched

from vllm import LLM, SamplingParams

llm = LLM(
    "Qwen/Qwen2.5-0.5B-Instruct",
    gpu_memory_utilization=0.35,
    max_model_len=1024,
    max_num_seqs=8,
)
cc = llm.llm_engine.vllm_config.compilation_config
print(f"[probe] cudagraph_mode={cc.cudagraph_mode} mode={cc.mode}", flush=True)
assert "layer" in state, "hook never installed: worker not in-process?"
layer = state["layer"]

sp = SamplingParams(temperature=0, max_tokens=16)
prompt = "The capital of France is"

out_identity = llm.generate([prompt], sp)[0].outputs[0].text
cap_norm = layer.fl_capture[:8].float().norm().item()
print(f"[probe] identity: {out_identity!r}  capture_norm={cap_norm:.3f}", flush=True)
assert cap_norm > 0, "capture buffer empty: index_copy_ scatter did not run"

# content swap: put a steering vector in slot 1, route all tokens to slot 1
layer.fl_add[1] = torch.randn_like(layer.fl_add[1]) * 6.0
layer.fl_req_map.fill_(1)
out_steered = llm.generate([prompt], sp)[0].outputs[0].text
print(f"[probe] steered:  {out_steered!r}", flush=True)
assert out_steered != out_identity, (
    "steer had no effect: captured graphs baked buffer contents as constants"
)

# route back to the untouched identity slot; steer row still hot in slot 1
layer.fl_req_map.zero_()
out_back = llm.generate([prompt], sp)[0].outputs[0].text
print(f"[probe] rerouted: {out_back!r}", flush=True)
assert out_back == out_identity, (
    "identity not restored: req_map gather is not live per-request routing"
)

print("[probe] PASS: gather/scatter/split-blend survive the compile stack", flush=True)
