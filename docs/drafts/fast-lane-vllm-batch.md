---
title: "Fast-lane vLLM for NDIF batch processing (summary)"
status: draft
date: 2026-08-04
---

# Fast-lane vLLM in NDIF batch mode

Companion to [fast-lane-vllm.md](fast-lane-vllm.md), which holds the full
design: execution mechanism, KV cache policy, probe results, validation plan.
This summary describes what the fast lane runs and how batch users reach it.

## Fit with batch processing

NDIF batch mode groups submitted jobs into buckets keyed by (model, workload
class) and boots one engine per bucket when the bucket justifies a startup.
The fast lane is the vLLM deployment mode for buckets whose workload class is
one of the declared intervention classes: the bucket tag maps directly to the
fast lane's **allowlist**, the set of (site, op-family) pairs the engine
compiles in at boot. Batch mode removes the main cost of boot-time
declaration: the whole workload is known before the engine starts, so the
allowlist is derived from the bucket contents and users declare nothing.

With the allowlist compiled in, the engine keeps every vLLM optimization:
CUDA graphs, torch.compile, fused kernels, prefix caching, continuous
batching. The general lane (arbitrary per-request Python under
`enforce_eager`) stays available as its own bucket class for jobs the fast
lane cannot express.

## Expected workloads

Fast-lane expressible, and therefore batchable under full engine
optimization:

- **Activation capture** at module boundaries: per-layer block output,
  attention output, MLP output, embedding, final norm, logits. Covers logit
  lens, activation dumps for SAE and probe training, and representation
  datasets over large corpora.
- **Affine writes** at the same sites: `ablate` (zero), `scale`, `steer`
  (add a vector), `patch` (set to a stored tensor), optionally
  position-scoped. Covers steering sweeps, zero and mean ablation, and
  activation patching with precomputed donor activations.
- **Per-request parameters under continuous batching**: each request in the
  batch selects its own vectors, scales, layer subsets, and positions.
  Interventions persist across decode steps, so steered multi-token
  generation works.
- **Sweeps**: many requests sharing one spec (a vector grid crossed with a
  prompt dataset). Requests with byte-identical specs reuse KV across the
  sweep.

Classified to a general-lane bucket at submission:

- computed interventions (read a value, apply a function, write the result),
- gradients and backward passes,
- `.source` access (operations inside a module's forward),
- cross-invoke reads and any other arbitrary Python.

Scope limit inherited from vLLM itself: attention patterns, per-head values,
and anything inside fused kernels are unobservable in every vLLM-based
system, in both lanes.

## Interface

Both submission paths from the batch-processing design are served by one
classifier.

**Batch script path.** The user designates dataset, model, and config, and
writes the interp function as a normal restricted nnsight trace (API sketch,
names not final):

```python
job = ndif.batch(model="meta-llama/Llama-3.1-405B", dataset=prompts)

@job.trace
def interp(model, prompt):
    h = model.layers[40].output.save()
    model.layers[40].output += 4.0 * steer_vec

handle = job.submit()   # returns a results handle immediately
```

**Normal path with classification.** A job submitted through the normal
interface is compiled the same way; if it is fast-lane expressible the user
is told it entered the batch-processing list and which bucket.

At submission, the client-side compiler pattern-matches the trace body into
a data-only spec (`{op, site, positions?, param_ref?}` entries plus uploaded
vectors referenced by content hash). Three outcomes:

- expressible: the job enters the fast-lane bucket for its (model,
  allowlist) tag, carrying the compiled spec;
- expressible by the general lane only: the job enters a general-lane
  bucket, and the user is told which construct forced that (for example "a
  computed intervention at layers.40");
- malformed: rejected at submission with the reason.

Classification is static and happens before anything is queued, so buckets
stay homogeneous and the startup-estimation model can size a bucket from
spec-known cost (sites, layers, positions, dataset length) without running
anything.

Results are written to the batch result store keyed by the handle: saved
activations under their trace variable names (`h` above), generated tokens,
and per-request status. Capture volume is layers times tokens times hidden
per request, which is the reason results are stored for download.

## Operational properties relevant to NDIF

- **Startup amortization includes compile.** Boot pays weight load, dynamo
  trace, and CUDA-graph capture once per bucket; every job in the batch runs
  on the captured graphs.
- **No vLLM version pin.** After graph capture and before the batch is
  consumed, the engine runs a self-check (a canary read must fill the
  capture buffer, a canary steer must change the logits and restore
  bit-exactly on reset). A vLLM upgrade that breaks the compile-window
  contract fails at boot; it never silently corrupts a batch.
- **Two throughput numbers for cost modeling.** Clean traffic runs with
  prefix caching; intervention traffic runs without clean-prefix reuse,
  except sweep cohorts, which reuse KV among byte-identical specs. The KV
  policy is applied automatically per request type.
- **Metering unit for the cost strategy.** A fast-lane job's cost is
  computable at submission from its spec and dataset size, and the spec hash
  identifies repeated workloads. Fast-lane batch jobs are also cheaper to
  serve than general-lane jobs at equal workload, so pricing that follows
  serving cost makes batch mode the cheapest place for simple workloads.
