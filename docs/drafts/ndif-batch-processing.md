---
title: "NDIF batch processing (draft design)"
status: draft
date: 2026-08-04
---

# Batch processing in NDIF

## Motivation

Some interpretability workloads run a very large model (hundreds of billions
to trillions of parameters) over a large dataset. Models at that scale are
too large to be ephemeral: they cannot be hot-swapped, so serving them
interactively means either keeping them resident or paying the full startup
cost per session. Neither fits a shared cluster.

Batch mode is the alternative: users submit jobs that are not
time-sensitive, and NDIF accumulates jobs targeting the same model and
workload class, then brings up one engine for the whole batch when the
cluster is idle or when on-demand nodes can be allocated. Startup cost (node
allocation, weight download and load, engine boot) is amortized across the
batch. Jobs complete within a maximum time window of [time] (value
undecided).

## User interface

Two submission options (pending design):

1. **Batch script.** The user designates dataset, model, and
   config, writes the interp functions, and submits. Submission returns a
   results handle immediately; the user polls or waits on it. Datasets are
   referenced (not uploaded) and pulled at run time. Sketch (names not
   final):

   ```python
   import nnsight

   job = nnsight.batch(
       model="meta-llama/Llama-3.1-405B",
       dataset="hf://my-org/prompts",      # referenced, pulled at run time
       config={"max_new_tokens": 16},
   )

   @job.trace
   def interp(model, prompt):
       h = model.layers[40].output.save()
       model.layers[40].output += 4.0 * steer_vec

   handle = job.submit()     # validated here (dry run), then bucketed
   handle.status()           # queued (bucket fill) / scheduled / running / done
   results = handle.download()   # after completion; skipped requests reported
   ```

2. **Normal path with notification.** A job submitted through the normal
   interface is routed to batch processing when its model requires it; the
   classifier is model-based (size, and whether the model is labeled
   hot-swappable). Routing happens only for models and workloads where
   batch is the only serving option, so it is a notification: the user is
   told the job entered the batch queue and which bucket. Sketch:

   ```python
   model = nnsight.TransformersModel("meta-llama/Llama-3.1-405B")

   with model.trace(prompt, remote=True, blocking=False) as tracer:
       h = model.layers[40].output.save()

   # submission notice: model is batch-only (not hot-swappable);
   # job routed to batch queue, bucket (llama-3.1-405B, general)
   handle = tracer.handle    # same handle type as the batch-script path
   ```

### Submission validation (dry run)

A user must not wait days to discover a small bug. Every job is validated
at submission, before it enters a bucket:

- fast-lane jobs compile to their spec at submission; a trace that does not
  match the fast-lane pattern fails immediately with the construct named;
- general-lane functions run against the model's meta instantiation
  (nnsight scan): wrong module paths, shape mismatches, and dtype errors
  surface without loading weights or using a GPU.

These static checks are free. How much further validation goes (for
example, a small live smoke run on a resident model, which would catch
value-dependent bugs the static checks cannot) is undecided.

## Scheduling: buckets and triggering

A persistent bucket store holds pending jobs, keyed by (model, lane). Both
key components are fixed at config time:

- the model key includes NDIF's serving configuration for that model; dtype
  is one of its parameters. Parallelism is NDIF's choice per model, so
  users do not set it and it does not vary within a bucket;
- the lane is the workload class: `general` (user-defined functions) or a
  fast-lane class. For a fast-lane bucket, the concrete allowlist is the
  spec set determined by the batch contents.

A bucket is ready for instance startup when its total estimated batch
compute is large enough that the startup cost is relatively small: it is
not economic to download and load a model for hours and then run workloads
for minutes. Fast-lane job compute is computable at submission from the
spec and dataset size; general-lane compute is estimated from model,
dataset size, and config.

When a ready bucket actually starts (cluster idleness, on-demand
allocation) is the scheduler's decision; this design does not constrain it.

## Instance startup

The bucket tag tells NDIF everything before boot: which engine to bring up
(transformers, vLLM) and which lane it runs, so the instance enables every
engine optimization valid for that lane. A fast-lane bucket boots vLLM with
the allowlist derived from the bucket's specs (see
[fast-lane-vllm-batch.md](fast-lane-vllm-batch.md)); a general-lane bucket
boots with per-request Python enabled at the corresponding cost.

A started batch instance runs to completion; it is not preempted by
interactive demand.

## Results

Batched results are large: activation capture is layers times tokens times
hidden per request. Results are written per job under the results handle to
a result store, and users download them afterward. Each user has a storage
quota of [quota], and results expire after [expiry] (values undecided).

Per-request failures inside a batch (a bad prompt, an out-of-memory chunk)
are skipped and reported in the job's result; they do not fail the batch.

## Cost strategy

Two goals, mechanism to be worked out with the team:

- users must not start a large batch only to get their workloads processed
  faster;
- batching is cheaper, which makes batch mode the natural place to run
  simpler workloads.

Pricing units and enforcement are left open here. A force-trigger option
(a user pays to run an unfilled bucket) is explicitly not offered for now.

## NNsight side

### transformers (general lane)

No change to the execution model: interleaving works in batch mode as it
does today. Batching runs with proper memory headroom under a per-model
batch config; the engine's configured batch size for each model bounds
per-step memory, including capture volume.

Multi-node parallelism is in scope on the nnsight side (nnsight will
support multi-node execution); whether NDIF can allocate and operate
multi-node instances is a separate question for the NDIF deployment.

### Fast-lane vLLM

vLLM's optimizations exclude arbitrary per-request hooks (no Python runs
inside a captured CUDA graph), and interventions declared before boot can
instead be compiled into the graph; recent interp tooling (vllm-hooks,
vllm-lens, TransformerLens's vLLM driver) verifies the compile-time
approach, and the fast lane adds per-request semantics under continuous
batching. Batch mode supplies the boot-time declaration naturally, since
the bucket's workload is known before the engine starts. Section content:
[fast-lane-vllm-batch.md](fast-lane-vllm-batch.md); full design:
[fast-lane-vllm.md](fast-lane-vllm.md).

## Open questions

- The maximum completion window [time], the storage quota [quota], and the
  result expiry [expiry].
- Buckets that never fill: what happens to jobs in a bucket that does not
  reach the compute threshold. Possibly resolved together with a future
  force-trigger mechanism; skipped for now.
- Depth of submission validation beyond the free static checks (live smoke
  run or other forms of dry run).
- Cost strategy mechanism and pricing units (team discussion).
- NDIF-side feasibility of multi-node batch instances.
