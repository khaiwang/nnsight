---
title: "Fast-lane vLLM serving (draft design)"
status: draft
date: 2026-07-30
---

# Fast-lane nnsight-vllm

A deployment mode for nnsight's vLLM serving in which the deployer declares the
intervention workload up front (which sites, which operation families). With
the workload declared, every engine optimization stays enabled: CUDA graphs,
fused kernels, prefix caching, continuous batching. Implemented against
vLLM's supported extension points, with no fork, no monkey-patch, and no
version pin; the one fragile piece, reliance on an undocumented
boot-ordering contract, is verified by a self-check at every boot
(sections 5 and 8).

All vLLM citations below refer to vLLM 0.19.1 (the `nnsight-vllm` env) and
were verified in its source.

## 1. Positioning: two lanes

nnsight-vllm today is the general lane: arbitrary Python is serialized per
request and executed interleaved with the forward pass. That expressivity
requires `enforce_eager` (arbitrary Python cannot run inside a captured CUDA
graph) and creates the code-shipping sandboxing problem.

The fast lane restricts the intervention workload at deploy time and keeps
the engine optimizations:

- The deployer boots the engine with an **allowlist**: a set of
  (site, op-family) pairs. Sites are post-all-reduce module boundaries
  (per-layer block output, attention output, MLP output, embedding, final
  norm, logits). Op families are `read` (capture) and the affine writes
  (`ablate`, `scale`, `steer`/add, `patch`/set), optionally position-scoped.
- Requests select from the allowlist and fill in parameters (vector ids,
  scales, layer subsets, positions). Nothing outside the allowlist runs; a
  non-conforming trace is rejected with "not fast-lane expressible" or routed
  to a general-lane instance.
- Requests carry only data (spec dicts and tensor ids), so there is nothing
  to sandbox.

The supported feature set is deliberately as narrow as vllm-lens or
TransformerLens's v4 vLLM driver. What this design adds over those systems is
per-request semantics under continuous batching and multi-token generation,
which neither of them has.

## 2. Prior art and what is borrowed from each

Three systems were analyzed for this design (see the comparison work of
2026-07-24..29):

**TransformerLens v4 vLLM driver** (`transformer_lens/model_bridge/sources/vllm/`
on their `dev-4.x` branch):

- The install window: forward hooks registered after weight load and before
  `compile_or_warm_up_model` are traced by dynamo into the compiled graph
  (their `plugin.py` patches `Worker.load_model` for this window).
- Buffer-content swap: the compiled graph holds references to fixed-address
  scale/bias/capture tensors; semantics change between forwards by writing
  buffer contents over RPC, with no recompilation. Identity contents make
  every op a numerical no-op.
- The limits this design removes: their compiled path is batch_size=1,
  `max_new_tokens=1`, interventions global per forward.

**mini-sglang buffer+mask intervention system**
(github.com/khaiwang/mini-sglang, `python/minisgl/intervention/`):

- `req_map: [total_tokens] -> request_slot` gathers per-request mask rows to
  per-token values, so different requests in one batched forward carry
  different interventions with no control flow in the hot path.
- Masks indexed `[site, request_slot, hidden]` persist across decode steps, so
  steered generation works and prefill/decode share one code path.
- Capture via `index_copy_` into flat pre-allocated buffers with precomputed
  offsets (CUDA-graph safe), and a three-stage async read-back pipeline with
  ping-pong pinned CPU buffers so overlap scheduling never corrupts the
  previous step's observations.

**nnsight**: the client API and the wire format. A restricted compiler pattern-matches
a normal trace body into a spec (section 4). `SamplingParams.extra_args` is the
existing per-request channel to the workers (the general lane already sends
code through it; the fast lane sends spec dicts).

## 3. Deployment model

```python
# deployer, at boot
allowlist = FastLaneAllowlist(
    sites=["layers.{i}.output", "layers.{i}.mlp.output", "logits"],
    ops=["read", "steer", "ablate", "patch"],
    layers=range(0, 32),
    max_running_requests=256,
)
serve(model="meta-llama/Llama-3.1-8B", fast_lane=allowlist,
      tensor_parallel_size=2)
```

Boot allocates, per site in the allowlist:

- a capture buffer `[max_tokens_slot, hidden]` (flat, `index_copy_` target),
- mask buffers `scale`/`add` shaped `[n_sites, max_running_requests, hidden]`,
- a `req_map` buffer and precomputed offset/index buffers.

All are fixed-address GPU tensors referenced by the compiled graph. Vectors
(steering directions, SAE decoder rows, patch values) are uploaded once via RPC
and referenced by **content-addressed ids** (id = hash of the tensor bytes).
Ids are immutable by construction: changed bytes produce a new id. The cache
policy in section 6 depends on this.

## 4. Request model

A fast-lane request is `(prompt tokens, spec)` where the spec is a list of
`{op, site, positions?, param_ref?}` entries. The client-side compiler produces
it from a restricted nnsight trace:

```python
with model.trace(prompt, fast_lane=True):
    h = model.layers[8].output.save()          # -> read @ layers.8.output
    model.layers[8].output += 4.0 * steer_vec  # -> steer @ layers.8.output
```

Pattern-matching is exact and closed: `.save()` on an allowlist site, `+=`, `*=`,
`[:] =` with a constant or registered vector, position slicing. Anything else
(computed values, conditionals, `.source`, gradients, cross-invoke reads)
fails at compile time with the reason, before submission.

Sweep workloads construct many requests from one spec object:
`session = fastlane.session(spec)`; every request in the session shares the
spec hash (section 6).

## 5. Execution mechanism

Inside the graph, each allowlist site runs two fixed data-driven ops,
following mini-sglang:

```python
# inserted at each site, always executes, identity by default
observe(x, site_idx, capture_buf, obs_mask, req_map, offsets)   # index_copy_
x = x * scale[site_idx, req_map] + add[site_idx, req_map]       # blend
```

Fused-residual families need the split-blend form (`scale` applied to both
tensors of the (hidden, residual) pair, `add` applied to the hidden tensor),
which equals the affine on the full hidden state without materializing the
sum.

The vLLM integration uses four extension points, all supported engine
configuration:

1. **Entry-point plugin** (`vllm.general_plugins`) for registration, as
   vllm-lens does.
2. **`worker_extension_cls`** for the RPC surface: upload vectors, set specs,
   read capture buffers, reset. TransformerLens's `tl_*` worker extension is
   the template.
3. **The KV-connector API** for per-step host code and tensor transfer.
   Connectors receive scheduler-side and worker-side callbacks every step
   with batch metadata; vLLM's own `ExampleHiddenStatesConnector` already
   transfers hidden states through it. The connector refills `req_map` and
   the slot table before each forward as requests enter and leave slots, and
   runs the async capture read-back.
4. **`worker_cls`** (`config/parallel.py:226`) for the compile-window hook
   install: a `Worker` subclass whose `load_model` calls the base
   implementation and then installs the site hooks, before the first forward
   triggers the dynamo trace. nnsight's general lane already runs its own
   worker through this argument (`NNsightGPUWorker`), so the fast lane
   extends an existing subclass. TransformerLens reaches the same window by
   monkey-patching `Worker.load_model` from its plugin because it does not
   control engine construction; the serve path here does, so the subclass
   suffices.

The version-dependent part of the integration is the contract the fourth
point relies on, which vLLM does not document: `load_model` finishes before
the first forward, the first forward triggers the single dynamo trace, dynamo
traces module forward hooks into the graph, and fixed buffer addresses stay
visible to captured graphs. A change to any of these produces silent no-op
interventions. vLLM is not version-pinned; instead, boot verifies the
contract directly with a self-check and refuses to serve if it fails
(section 8).

Per-batch graph-mode routing is unnecessary: the op set passes
`FULL` graph capture (probed, section 8), so fast-lane batches run under the
same graphs as clean (no-intervention) batches.
`CudagraphDispatcher.dispatch(valid_modes=...)` remains available if a future
op family fails `FULL` capture.

## 6. KV cache policy

KV reuse is valid exactly when the cached KV was produced by the same function
the new request would apply. Clean vLLM's function is the bare model; an
intervention request's function is the model composed with its spec. Everything
below follows from that one rule, and every mechanism already exists in vLLM
0.19.1:

| Request type | Setting | Effect |
|---|---|---|
| No intervention | nothing | normal shared-pool hits and inserts |
| Read-only spec | `skip_reading_prefix_cache=True`, no salt | full recompute (captures complete); computed KV is clean and inserts under shared keys, so read traffic **warms** the shared pool |
| Any write op | `cache_salt=<nonce>` + skip flag | never hits, inserts under keys nothing will match |
| Write, sweep cohort | `cache_salt=hash(spec)` | reuse allowed exactly among byte-identical specs |

Mechanism citations, verified in source:

- `SamplingParams.skip_reading_prefix_cache` (`sampling_params.py:287`) gates
  only lookup (`v1/core/kv_cache_manager.py:192`); insertion
  (`kv_cache_manager.py:426`) is gated by neither the flag nor the salt.
  vLLM built this flag for `prompt_logprobs`, which has the same requirement
  as our reads: a read that is only complete if the compute runs.
- `cache_salt` enters the block hash at block 0 only
  (`v1/core/kv_cache_utils.py:518`) and propagates through the chained parent
  hashes, so it namespaces the entire prefix chain. vLLM still performs
  prompt matching inside a namespace, per block; the salt is independent of
  prompt content.

Cohort reuse conditions (all statically checkable by the spec compiler):

1. the salt hash covers every compute-affecting parameter, with vectors by
   content-addressed id;
2. the spec has no read op over the prompt region (a hit would silently
   truncate captures);
3. position-scoped masks are keyed by absolute position, so the boundary
   token that vLLM always recomputes is processed identically.

Hash equality needs to be sound and does not need to be complete: hash-equal implies
function-equal by construction; semantically-equal-but-differently-written
specs miss reuse, which costs a recompute and never corrupts.

**Residency policy: salted blocks should be reclaimed first.** Correctness
requires no eviction: a nonce-salted block is unreachable, since no future
request can produce its block hash, so it can never be returned as a prefix
hit. The open problem is residency. In vLLM, reclaim order determines cache
retention: allocation pops blocks from the head of the
free queue and removes the popped block's hash entry
(`block_pool.py:320` `get_new_blocks` → `_maybe_evict_cached_block`), and
freeing appends at the tail (`kv_cache_utils.py:300`), so the queue is
strictly LRU by free time. A salted request's blocks therefore enter at the
tail as unreachable garbage and sit behind the older blocks that hold the
clean shared cache. Allocations pop clean entries from the head while the
garbage remains until the queue reaches it. For D consecutive
allocations with G garbage blocks resident, head placement of the garbage
saves min(D, G) clean entries; tail placement saves zero. Since every
write-op request is salted, the resident-garbage fraction tracks the
intervention share of traffic, and the effective clean-cache capacity shrinks
by that share. This is a first-order throughput cost on the clean lane.

vLLM already applies this principle within a single request: a freed
request's blocks are deliberately reversed
(`single_type_kv_cache_manager.py:288`) so tail-of-chain blocks, the least
likely to be re-hit, are reclaimed first. Evict-first placement for salted
blocks is the same principle at request granularity, for blocks that are
provably never reusable.

Two existing mechanisms do not implement this policy:

- `KVConnectorOutput.invalid_block_ids`: the scheduler handler
  (`scheduler.py:2243`) scans only running and async-KV-loading requests, so
  a finished request's blocks match no scanned request and the handler
  returns before its `evict_blocks` call (`scheduler.py:2284`). Reporting
  during the finishing step marks the still-running request as a KV-load
  failure, which fails or recomputes it per `kv_load_failure_policy`. The
  path exists for load-failure recovery. When it runs,
  `BlockPool.evict_blocks` (`block_pool.py:425`) removes hash-table entries
  and never moves a block in the free queue; salting already makes those
  entries unmatchable, so the displacement problem remains.
- `skip_writing_prefix_cache` (a write-side counterpart of the existing read
  flag) would keep nonce entries out of the hash table. A popped garbage
  block then has no entry to remove; queue position, and with it the
  clean-cache displacement, is unchanged.

The primary upstream proposal is the residency change: an evict-first free,
a per-request flag on the free path that inserts the request's blocks at the
head of the free queue instead of the tail. The free queue is a doubly-linked
list that supports O(1) splicing at any position (`kv_cache_utils.py:158`;
`remove` performs mid-queue extraction), so head insertion is the counterpart
of the existing `append_n` and takes a few lines. The API already contains the
precedent: `free_blocks` documents its argument as "ordered by their eviction
priority" within a call; this extends the same contract across requests.
Until it is merged, either accept the displacement and quantify it
(section 9), or splice a tagged request's blocks to the queue head at free
time from a scheduler subclass (`scheduler_cls`, `config/scheduler.py:126`,
is a supported engine argument like `worker_cls`).

Cohort (spec-hash) blocks keep normal tail placement while their session is
open, since byte-identical specs may validly reuse them under the reuse rule
at the top of this section; at session close they become garbage like nonce
blocks and are freed evict-first.

Lower-priority upstream proposals:

- `skip_writing_prefix_cache`, which keeps nonce entries out of the hash
  table (no residency effect, above);
- a per-request partial-hit cap, which would let a position-scoped write
  reuse the clean prefix strictly before its first affected position. Today
  salting is all-or-nothing from block 0.

## 7. Scope limits

- Sites are module-boundary tensors only. Attention patterns, per-head values,
  and anything inside fused kernels (PagedAttention, fused QKV+RoPE) are
  unobservable in every system of this kind, including this one.
- No computed interventions (read, then a function, then write) in the fast
  lane. Computed interventions run on the general lane; the
  piecewise-boundary callback design would add them here if adopted.
- No gradients: vLLM workers run under inference mode.
- Speculative decoding is out of scope for v1; draft-token invalidation makes
  per-step capture semantics ambiguous.
- Intervention traffic cannot reuse clean-pool prefixes (section 6). The SLA
  quotes two throughput numbers: clean traffic with prefix caching,
  intervention traffic without it (or with cohort reuse where a sweep permits).

## 8. Probe results and remaining risks

The two blockers that gated the design are resolved (probed 2026-07-31 on
vLLM 0.19.1, env `nnsight-vllm`, Qwen2.5-0.5B-Instruct, one A100):

1. **The compile stack accepts the op set, including FULL graph capture.**
   `fast-lane-probes/probe_compile_ops.py` installs the full hook (per-token
   `req_map` gather via `index_select`, `index_copy_` scatter into a
   persistent capture buffer, split-blend affine on the `(hidden, residual)`
   tuple) on one decoder layer inside the `Worker.load_model` window, then
   boots with default compilation (`FULL_AND_PIECEWISE`). Dynamo traces the
   hook into the single compiled graph (one compile range `(1, 8192)`, no
   graph breaks), and both graph families are captured: mixed prefill-decode
   PIECEWISE and decode FULL. Under the captured graphs, writing a steering
   vector into an `add` slot and routing tokens to it changes generation, and
   routing `req_map` back to the identity slot restores the baseline output
   exactly while the steering row still holds the vector. The captured
   graphs read buffer contents and the gather index at every replay, which
   gives per-request routing under fixed graphs. Restricting fast-lane
   batches to piecewise graphs is unnecessary (section 5).
2. **`invalid_block_ids` cannot evict a finished request's blocks.** Resolved
   by source reading (section 6). The path removes hash-table entries, which
   salting already makes unmatchable; the open cost is residency: until the
   evict-first free exists, salted traffic displaces clean cache under LRU,
   and section 9 measures that displacement.

Remaining, ranked:

3. **Per-step slot updates.** Slot assignments change every scheduler step,
   so the connector must refill `req_map` before each forward. The connector API
   provides the callback; whether its worker-side timing is strictly before
   the forward on every executor topology needs verification.
4. **Read-back at throughput.** Layers x tokens x hidden per request per step
   over D2H without stalling the engine loop. Mini-sglang's ping-pong pipeline
   is the template; most of the remaining engineering effort is here.
5. **The compile-window contract is undocumented.** The `worker_cls`
   subclass is supported configuration; the ordering and tracing behavior it
   relies on (section 5) can change across vLLM versions, and a change
   produces silent no-ops. vLLM stays unpinned; the mitigation is a boot-time
   self-check that verifies the contract end-to-end after graph capture,
   before the server accepts traffic: one internal canary request at one
   allowlist site runs a read (the capture buffer must contain the site
   activations) and a write (a sentinel steering vector must change the
   logits; resetting it must restore them bit-exactly), covering both graph
   families (prefill PIECEWISE, decode FULL). Any mismatch raises at boot
   with the failing contract point named. The compile probe (section 8,
   item 1) is this check; the self-check is its productized form. The
   remaining failure modes are already loud: a renamed or resignatured
   `Worker` API breaks the subclass at import, and a `load_model` rename
   leaves the hooks uninstalled, which the canary catches. Once the
   self-check passes, the graphs are fixed for the process lifetime, so a
   per-boot check covers all serving.

## 9. Validation plan

Reuse the nnbench infrastructure (`/disk/u/zikai/interp-serve-bench`):

- **Correctness**: oracle-score fast-lane cells against the HF control per
  family (top-1 agreement + total-variation), with the effect-size guard on
  the control so a silent no-op cannot pass trivially. Add
  TransformerLens-style activation parity checks: fp32 boots to isolate
  mapping bugs from kernel noise, scale-aware tolerance bands with a measured
  discrimination margin.
- **Cache policy**: dedicated probes for each row of the section 6 table,
  including the poisoning cases (write KV must never be observable from a
  clean request; cohort reuse must be bit-identical to cold compute up to
  batch-composition kernel noise). Also measure the residency displacement:
  run mixed clean/salted traffic at fixed pool size, sweep the intervention
  share, and measure clean-lane prefix-hit rate against a clean-only
  baseline. The gap quantifies the LRU displacement from section 6 and
  provides the evidence for the evict-first upstream proposal; rerun with the
  evict-first patch to confirm the hit rate recovers.
- **Performance**: a fast-lane column in the perf microbench
  (`isb/perf/systems/`), compared with pure vLLM, vllm-lens, vllm-hook, and
  general-lane nnsight on read/steer. The primary metric is overhead versus
  pure vLLM **with CUDA graphs on**, a configuration no current intervention
  system in the table can report.
