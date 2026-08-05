---
title: "Workload-class lanes for NDIF batch processing (draft design)"
status: draft
date: 2026-08-04
---

# Lane refinement for NDIF batch processing

Companion to [ndif-batch-processing.md](ndif-batch-processing.md). Batch
mode does not depend on anything on this page: with lanes absent, every
batch instance boots the standard engine and runs user-defined functions.
This page is the optimization layer: when a bucket's workload class is
known, the instance can enable engine optimizations that arbitrary
per-request Python excludes.

## Lanes

A lane is a workload class, fixed at config time:

- `general`: user-defined functions. The engine runs with per-request
  Python enabled (transformers, or vLLM under `enforce_eager`).
- fast-lane classes (`activation-read-only`, `steer-only`, ...): jobs
  expressible as data-only specs over a declared set of (site, op-family)
  pairs.

With lanes enabled, the bucket key refines from model to (model, lane), so
one model's batch traffic separates by what the engine must support. For a
fast-lane bucket, the concrete allowlist is the spec set determined by the
batch contents.

## Classification and validation

Fast-lane membership is decided by the same compiler that validates: a job
whose trace pattern-matches to a spec enters the fast-lane bucket for its
class, carrying the compiled spec; a trace that does not match is named
the failing construct and enters the general bucket. This adds a
validation tier on top of the core design's meta-scan dry run: a fast-lane
job is fully checked at submission, since its spec is static data.

## Instance startup per lane

A general bucket boots as in the core design. A fast-lane bucket boots
vLLM with the allowlist derived from the bucket's specs and keeps CUDA
graphs, compilation, and prefix caching; each request in the batch still
carries its own parameters under continuous batching. The motivation and
mechanism summary is in
[fast-lane-vllm-batch.md](fast-lane-vllm-batch.md); the full design
(execution mechanism, KV cache policy, probe results) is in
[fast-lane-vllm.md](fast-lane-vllm.md).

## Effect on readiness estimation

A fast-lane job's compute is computable at submission from its spec and
dataset size, since specs are static data. This sharpens the
bucket-readiness estimate for fast-lane buckets; general buckets keep the
core design's rough estimate.
