---
title: "Fast-lane vLLM (section draft for the NDIF batch-processing design)"
status: draft
date: 2026-08-04
---

# Fast-lane vLLM

Section draft for the batch-processing design's "Fast-lane vLLM" heading.
The full fast-lane design (execution mechanism, KV cache policy, probe
results, validation plan) is in [fast-lane-vllm.md](fast-lane-vllm.md).

## What it is

vLLM's optimizations (CUDA graphs, torch.compile, fused kernels, prefix
caching, continuous batching) exclude arbitrary per-request hooks: no Python
runs inside a captured graph. Interventions that are declared before the
engine boots can instead be compiled into the graph. The fast lane is that
deployment mode: the engine boots with an **allowlist** of (site,
op-family) pairs, the intervention ops are compiled in as identity
operations, and each request activates them with its own parameters. All
engine optimizations stay enabled. Per-request semantics under continuous
batching and multi-token generation is what this adds over vllm-hooks,
vllm-lens, and TransformerLens's vLLM driver, which share the compile-time
approach but apply one intervention globally per forward.

Batch processing supplies the allowlist naturally: the workload of a batch
is known before the engine starts. Batch mode does not depend on the fast
lane; jobs whose workload the fast lane cannot express run on the general
lane (arbitrary per-request Python under `enforce_eager`), on transformers,
at general-lane cost.

## Expected workloads

Fast-lane expressible:

- **Activation capture** at module boundaries: per-layer block output,
  attention output, MLP output, embedding, final norm, logits. Covers logit
  lens, activation dumps for SAE and probe training, and representation
  datasets over large corpora.
- **Affine writes** at the same sites: `ablate` (zero), `scale`, `steer`
  (add a vector), `patch` (set to a stored tensor), optionally
  position-scoped. Covers steering sweeps, zero and mean ablation, and
  activation patching with precomputed donor activations.
- **Per-request parameters**: each request in a continuous batch selects its
  own vectors, scales, layer subsets, and positions. Interventions persist
  across decode steps, so steered multi-token generation works.
- **Sweeps**: many requests sharing one spec (a vector grid crossed with a
  prompt dataset). Requests with byte-identical specs reuse KV across the
  sweep.

Requiring the general lane:

- computed interventions (read a value, apply a function, write the result),
- gradients and backward passes,
- `.source` access (operations inside a module's forward),
- cross-invoke reads and any other arbitrary Python.

Scope limit in both lanes: attention patterns, per-head values, and anything
inside fused kernels are unobservable in every vLLM-based system.

## Interface

The deployer (here, NDIF when it brings up the instance) passes the
allowlist at boot. Users write the same restricted nnsight trace in either
submission path:

```python
with model.trace(prompt, fast_lane=True):
    h = model.layers[40].output.save()
    model.layers[40].output += 4.0 * steer_vec
```

A client-side compiler pattern-matches the trace body into a data-only spec
(`{op, site, positions?, param_ref?}` entries; vectors are uploaded once and
referenced by content hash). The match is exact and closed: a trace that
does not match fails at submission with the specific construct named (for
example "a computed intervention at layers.40"), which is also the signal
for routing that job to the general lane. Only spec dicts and tensor ids
cross the wire, so there is no user code to sandbox on the fast lane.

Saved values come back under their trace variable names (`h` above), plus
generated tokens. Capture volume is layers times tokens times hidden per
request, which fits the store-then-download result path.

## Properties relevant to batch operation

- Boot pays weight load, dynamo trace, and CUDA-graph capture once;
  everything after runs on the captured graphs.
- No vLLM version pin: after graph capture the engine self-checks that
  interventions are live (a canary read must fill the capture buffer, a
  canary steer must change the logits and restore bit-exactly on reset). A
  vLLM upgrade that breaks the compile-time contract fails at boot; it
  never silently corrupts a batch.
- A fast-lane job's compute cost is computable from its spec and dataset
  size at submission, since specs are static data.
