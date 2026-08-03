---
title: "Fast-lane vLLM serving (draft design)"
status: draft
date: 2026-07-30
---

# Fast-lane nnsight-vllm

A deployment mode for nnsight's vLLM serving in which the deployer declares the
intervention workload up front (which sites, which operation families) and in
exchange keeps every engine optimization: CUDA graphs, fused kernels, prefix
caching, continuous batching. Implemented plugin-style against vLLM's public
extension seams, with no fork and one small documented monkey-patch.

All vLLM citations below are against vLLM 0.19.1 (the `nnsight-vllm` env);
they were read from source, not from docs.

## 1. Positioning: two lanes

nnsight-vllm today is the general lane: arbitrary Python is serialized per
request and executed interleaved with the forward pass. That expressivity costs
`enforce_eager` (hooks cannot live inside CUDA graphs) and creates the
code-shipping sandboxing problem.

The fast lane is the opposite trade, made explicit at deploy time:

- The deployer boots the engine with a **menu**: a set of (site, op-family)
  pairs. Sites are post-all-reduce module boundaries (per-layer block output,
  attention output, MLP output, embedding, final norm, logits). Op families are
  `read` (capture) and the affine writes (`ablate`, `scale`, `steer`/add,
  `patch`/set), optionally position-scoped.
- Requests select from the menu and fill in parameters (vector ids, scales,
  layer subsets, positions). Nothing outside the menu runs; a non-conforming
  trace is rejected with "not fast-lane expressible" or routed to a
  general-lane instance.
- Because only data crosses the wire (spec dicts and tensor ids, never code),
  there is nothing to sandbox.

The supported feature set is deliberately as narrow as vllm-lens or
TransformerLens's v4 vLLM driver. The value over those systems is keeping
per-request semantics under continuous batching and multi-token generation,
which neither of them has.

## 2. Prior art and what is borrowed from each

Three systems were dissected for this design (see the comparison work of
2026-07-24..29):

**TransformerLens v4 vLLM driver** (`transformer_lens/model_bridge/sources/vllm/`
on their `dev-4.x` branch):

- The install window: forward hooks registered after weight load and before
  `compile_or_warm_up_model` get traced by dynamo into the compiled graph
  (their `plugin.py` patches `Worker.load_model` for exactly this window).
- The buffer-content-swap trick: the compiled graph holds references to
  fixed-address scale/bias/capture tensors; semantics change between forwards
  by writing buffer contents over RPC, never by recompiling. Identity contents
  make every op a numerical no-op.
- Their limits are the anti-goals here: compiled path is batch_size=1,
  `max_new_tokens=1`, interventions global per forward.

**mini-sglang buffer+mask intervention system**
(github.com/khaiwang/mini-sglang, `python/minisgl/intervention/`):

- `req_map: [total_tokens] -> request_slot` gathers per-request mask rows to
  per-token values, so different requests in one batched forward carry
  different interventions with zero control flow in the hot path.
- Masks indexed `[site, request_slot, hidden]` persist across decode steps, so
  steered generation works and prefill/decode share one code path.
- Capture via `index_copy_` into flat pre-allocated buffers with precomputed
  offsets (CUDA-graph safe), and a three-stage async read-back pipeline with
  ping-pong pinned CPU buffers so overlap scheduling never corrupts the
  previous step's observations.

**nnsight**: the client API and the wire. A restricted compiler pattern-matches
a normal trace body into a spec (section 4). `SamplingParams.extra_args` is the
proven per-request channel to the workers (the general lane already ships code
through it; the fast lane ships spec dicts).

## 3. Deployment model

```python
# deployer, at boot
menu = FastLaneMenu(
    sites=["layers.{i}.output", "layers.{i}.mlp.output", "logits"],
    ops=["read", "steer", "ablate", "patch"],
    layers=range(0, 32),
    max_running_requests=256,
)
serve(model="meta-llama/Llama-3.1-8B", fast_lane=menu, tensor_parallel_size=2)
```

Boot allocates, per site in the menu:

- a capture buffer `[max_tokens_slot, hidden]` (flat, `index_copy_` target),
- mask buffers `scale`/`add` shaped `[n_sites, max_running_requests, hidden]`,
- a `req_map` buffer and precomputed offset/index buffers.

All are fixed-address GPU tensors referenced by the compiled graph. Vectors
(steering directions, SAE decoder rows, patch values) are uploaded once via RPC
and referenced by **content-addressed ids** (id = hash of the tensor bytes).
Ids are immutable by construction: changed bytes produce a new id. This is
load-bearing for the cache policy in section 6.

## 4. Request model

A fast-lane request is `(prompt tokens, spec)` where the spec is a list of
`{op, site, positions?, param_ref?}` entries. The client-side compiler produces
it from a restricted nnsight trace:

```python
with model.trace(prompt, fast_lane=True):
    h = model.layers[8].output.save()          # -> read @ layers.8.output
    model.layers[8].output += 4.0 * steer_vec  # -> steer @ layers.8.output
```

Pattern-matching is exact and closed: `.save()` on a menu site, `+=`, `*=`,
`[:] =` with a constant or registered vector, position slicing. Anything else
(computed values, conditionals, `.source`, gradients, cross-invoke reads)
fails at compile time with the reason, before submission. Rejection is a
feature: the general lane exists.

Sweep workloads construct many requests from one spec object:
`session = fastlane.session(spec)`; every request in the session shares the
spec hash (section 6).

## 5. Execution mechanism

In-graph, each menu site runs two fixed data-driven ops, mini-sglang style:

```python
# inserted at each site, always executes, identity by default
observe(x, site_idx, capture_buf, obs_mask, req_map, offsets)   # index_copy_
x = x * scale[site_idx, req_map] + add[site_idx, req_map]       # blend
```

Fused-residual families need the split-blend form (`scale` on both halves,
`add` on the delta half), which is algebraically the full-hidden-state affine
without materializing the sum.

The vLLM integration uses three sanctioned seams and one patch:

1. **Entry-point plugin** (`vllm.general_plugins`) for registration, as
   vllm-lens does.
2. **`worker_extension_cls`** for the RPC surface: upload vectors, set specs,
   read capture buffers, reset. TransformerLens's `tl_*` worker extension is
   the template.
3. **The KV-connector API** for per-step host code and tensor shipping.
   Connectors get scheduler-side and worker-side callbacks every step with
   batch metadata; vLLM's own `ExampleHiddenStatesConnector` already ships
   hidden states through it. The connector refills `req_map` and the slot
   table before each forward as requests enter and leave slots, runs the
   async capture read-back.
4. **The one unsanctioned piece**: patching `Worker.load_model` to install the
   site hooks inside the compile window. About ten lines, version-pinned, and
   the reason TransformerLens pins one vLLM version. Fragility lives here and
   nowhere else.

Per-batch graph-mode routing turns out to be unnecessary: the op set survives
`FULL` graph capture (probed, section 8), so fast-lane batches run under the
same graphs as clean batches. `CudagraphDispatcher.dispatch(valid_modes=...)`
remains available if a future op family breaks `FULL` capture.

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
  vLLM built this flag for `prompt_logprobs`, which is the same problem shape
  as our reads: a read that is only complete if the compute runs.
- `cache_salt` enters the block hash at block 0 only
  (`v1/core/kv_cache_utils.py:518`) and propagates through the chained parent
  hashes, so it namespaces the entire prefix chain. Prompt matching inside a
  namespace stays vLLM's job, per block; the salt never needs to know prompts.

Cohort reuse conditions (all statically checkable by the spec compiler):

1. the salt hash covers every compute-affecting parameter, with vectors by
   content-addressed id;
2. the spec has no read op over the prompt region (a hit would silently
   truncate captures);
3. position-scoped masks key on absolute position, so the boundary token vLLM
   always recomputes behaves identically.

Hash equality only needs to be sound, never complete: hash-equal implies
function-equal by construction; semantically-equal-but-differently-written
specs miss reuse, which costs a recompute and never corrupts.

**Residency policy: salted blocks should be reclaimed first.** Correctness
needs no eviction at all: a nonce-salted block is unreachable, since no future
request can produce its block hash, so it can never be returned as a prefix
hit. The open problem is residency. In vLLM, reclaim order and cache
retention are the same thing: allocation pops blocks from the head of the
free queue and strips the popped block's hash entry
(`block_pool.py:320` `get_new_blocks` → `_maybe_evict_cached_block`), and
freeing appends at the tail (`kv_cache_utils.py:300`), so the queue is
strictly LRU by free time. A salted request's blocks therefore enter at the
tail as unreachable garbage and sit *behind* the older blocks that hold the
clean, actually-reusable shared cache. Every allocation wave pops clean
entries at the head while the garbage survives until the queue cycles. Per
wave of D allocations with G garbage blocks resident, head placement of the
garbage would save min(D, G) clean entries; tail placement saves zero. Since
every write-op request is salted, the resident-garbage fraction tracks the
intervention share of traffic, and the effective clean-cache capacity shrinks
by that share. This is a first-order throughput cost on the clean lane, not
hygiene.

vLLM already applies the underlying principle one level down: a freed
request's blocks are deliberately reversed
(`single_type_kv_cache_manager.py:288`) so tail-of-chain blocks, the least
likely to be re-hit, are reclaimed first. Evict-first placement for salted
blocks is the same principle at request granularity, for blocks that are
provably never reusable.

Two paths that do not work, so nothing rediscovers them:

- `KVConnectorOutput.invalid_block_ids` cannot do it. The scheduler handler
  (`scheduler.py:2243`) scans only running and async-KV-loading requests, so
  a finished request's blocks match nothing and the handler returns before
  its `evict_blocks` call (`scheduler.py:2284`); reporting during the
  finishing step instead marks the still-running request as a KV-load
  failure, which fails or recomputes it per `kv_load_failure_policy`. The
  path exists for load-failure recovery. And even where it fires,
  `BlockPool.evict_blocks` (`block_pool.py:425`) only removes hash-table
  entries; it never moves a block in the free queue, so it operates on
  reachability, which salting already handles, and not on residency.
- `skip_writing_prefix_cache` (a symmetric write-side twin of the existing
  read flag) would keep nonce entries out of the hash table, which is
  cosmetic: a popped garbage block simply has no entry to strip. Queue
  position, and therefore the clean-cache displacement, is unchanged.

The primary upstream ask is the residency one: an evict-first free, i.e. a
per-request flag on the free path that inserts the request's blocks at the
head of the free queue instead of the tail. The free queue is a doubly-linked
list built for O(1) splicing anywhere (`kv_cache_utils.py:158`; `remove`
exists precisely for mid-queue extraction), so head insertion is symmetric to
the existing `append_n` and a few lines. Precedent is already in the API:
`free_blocks` documents its argument as "ordered by their eviction priority"
within a call; this extends the same contract across requests. Until it
lands, either accept the displacement and quantify it (section 9), or add a
second small scheduler-side patch next to `load_model` that splices a tagged
request's blocks to the queue head at free time.

Cohort (spec-hash) blocks keep normal tail placement while their session is
live, since byte-identical specs may validly reuse them under the purity
rule; at session close they become garbage like nonce blocks and take the
evict-first path.

Remaining upstream asks, lower priority:

- `skip_writing_prefix_cache` for hash-table hygiene (cosmetic, above);
- a per-request partial-hit cap, which would let a position-scoped write
  reuse the clean prefix strictly before its first affected position. Today
  salting is all-or-nothing from block 0.

## 7. Scope limits (by construction, not bugs)

- Sites are module-boundary tensors only. Attention patterns, per-head values,
  and anything inside fused kernels (PagedAttention, fused QKV+RoPE) are
  unobservable in every system in this space, including this one.
- No computed interventions (read, then a function, then write) in the fast
  lane. That is the general lane's job, or the piecewise-boundary callback
  design if it graduates from the discussion stage.
- No gradients: vLLM workers run under inference mode.
- Speculative decoding is out of scope for v1; draft-token invalidation makes
  per-step capture semantics ambiguous.
- Intervention traffic inherently forfeits clean-pool prefix reuse. The SLA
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
   graph breaks), and both graph families capture: mixed prefill-decode
   PIECEWISE and decode FULL. Under the captured graphs, writing a steering
   vector into an `add` slot and routing tokens to it changes generation, and
   routing `req_map` back to the identity slot restores the baseline output
   exactly while the steering row stays hot. Buffer contents and the gather
   index are read live at every replay, which is per-request routing under
   fixed graphs. The piecewise-pinning fallback in section 5 is not needed.
2. **`invalid_block_ids` cannot evict a finished request's blocks.** Resolved
   negatively by source reading; it also addresses the wrong axis
   (reachability, which salting already handles) rather than the real one
   (residency). The residency policy and its upstream ask are in section 6;
   until the evict-first free exists, salted traffic displaces clean cache
   under LRU, and section 9 measures that displacement.

Remaining, ranked:

3. **The per-step seam.** Slot assignments change every scheduler step, so the
   connector must refill `req_map` before each forward. The connector API
   provides the callback; whether its worker-side timing is strictly before
   the forward on every executor topology needs verification.
4. **Read-back at throughput.** Layers x tokens x hidden per request per step
   over D2H without stalling the engine loop. Mini-sglang's ping-pong pipeline
   is the template; this is where the serving-grade engineering time goes.
5. **The `load_model` patch is version-glued.** Accepted cost; isolate it in
   one module with a version assertion so a vLLM bump fails loudly at boot.

## 9. Validation plan

Reuse the nnbench machinery (`/disk/u/zikai/interp-serve-bench`):

- **Correctness**: oracle-score fast-lane cells against the HF control per
  family (top-1 agreement + total-variation), with the effect-size guard on
  the control so a silent no-op cannot pass trivially. Add the
  TransformerLens-style parity discipline for activations: fp32 boots to
  isolate mapping bugs from kernel noise, scale-aware tolerance bands with a
  measured discrimination margin.
- **Cache policy**: dedicated probes for each row of the section 6 table,
  including the poisoning cases (write KV must never be observable from a
  clean request; cohort reuse must be bit-identical to cold compute up to
  batch-composition kernel noise). Plus the residency displacement: run mixed
  clean/salted traffic at fixed pool size, sweep the intervention share, and
  measure clean-lane prefix-hit rate against a clean-only baseline. The gap
  quantifies the LRU displacement from section 6 and is the evidence for the
  evict-first upstream PR; rerun with the evict-first patch to show the hit
  rate recover.
- **Performance**: a fast-lane column in the perf microbench
  (`isb/perf/systems/`), head-to-head with pure vLLM, vllm-lens, vllm-hook,
  and general-lane nnsight on read/steer. The headline number is overhead vs
  pure vLLM **with CUDA graphs on**, which no current intervention system in
  the table can report.
