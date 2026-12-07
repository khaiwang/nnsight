# Bridging the Gap: Neural Network Intervention on Optimized Inference Engines

## Paper Sketch v2 — Sharpened Taxonomy + Full Picture

---

### Abstract

Interpretability tools assume eager PyTorch execution on HuggingFace models — a setting
increasingly divorced from how LLMs are actually served. Production inference engines employ
continuous batching, CUDA graphs, fused kernels, and multi-dimensional parallelism — optimizations
that break hook-based intervention in structurally different ways. We present a taxonomy of these
gaps organized along three axes: representational gaps (the same abstractions mean different things),
visibility gaps (optimizations that hide computation from hooks), and distribution gaps (computation
spread across processes, devices, and nodes). For each, we analyze whether the gap is a fundamental
trade-off or an engineering artifact — and find that the answer determines the design space.
Representational gaps are artifacts solvable with compatibility layers. Visibility gaps are
fundamentally zero-sum: observing computation requires disabling the optimization that hides it.
Distribution gaps span a spectrum from solved (TP) to open research (cross-stage pipeline
parallelism, expert parallelism with dynamic routing). We ground this analysis in our experience
building general-purpose intervention for vLLM within NNsight, and contrast with narrower approaches
(vllm-lens, engine forks). We surface a validity concern for safety evaluation: disabling
optimizations to enable inspection means the system under inspection is not the system in production.

---

### 1. Introduction

The interpretability community has built powerful tools for inspecting and modifying neural network
internals. NNsight [Fiotto-Kaufman+ 2025], TransformerLens [Nanda 2022], and pyvene [Wu+ 2024]
let researchers read activations, patch hidden states, and compute gradients through clean Python
APIs. These tools share a common implicit contract with the execution environment:

  (a) The model is a DAG of Python-callable modules
  (b) Each module call is visible and interceptable via hooks
  (c) Inputs and outputs have stable, predictable shapes and semantics
  (d) All computation happens in a single process
  (e) The forward pass executes completely for every input

Optimized inference engines violate every one of these assumptions. vLLM [Kwon+ 2023] and SGLang
[Zheng+ 2024] employ CUDA graphs (violates b), fused kernels (violates a, b), continuous batching
(violates c, e), prefix caching (violates e), and multi-dimensional parallelism — TP, PP, CP, EP
(violates d). These are not optional luxuries; they are what make serving 70B+ models economically
viable.

As interpretability moves from research curiosity to safety requirement — with the UK AI Safety
Institute building vllm-lens for model inspection, and Goodfire [Anderson+ 2026] forking SGLang to
harvest activations from a trillion-parameter MoE, explicitly stating "we cannot simply hook the
model and save the tensors" — the tools must meet the models where they actually run.

We present three contributions:
1. A taxonomy of gaps organized along three axes (representational, visibility, distribution), with
   a fundamental-vs-artifact analysis for each gap that determines the solution space
2. Architectural solutions for the solvable gaps, grounded in our implementation of general-purpose
   vLLM intervention within NNsight (cross-process mediator transport, three-phase interleaving,
   TP-aware hooking)
3. An honest characterization of the fundamental gaps — including a validity concern: when you
   disable optimizations to enable hooks, are you inspecting the production system or a degraded
   surrogate?

---

### 2. Background

**Hook-based intervention.** PyTorch's `register_forward_hook` / `register_forward_pre_hook` enable
intercepting module I/O during eager execution. NNsight extends this with a thread-per-invoke model:
user intervention code runs in worker threads that block-wait for values as the model's forward pass
fires hooks. This enables natural Python syntax (real tensors, real control flow) synchronized with
model execution. The fundamental assumption: hooks fire synchronously, in module execution order,
with full tensors.

**Optimized inference engines.** vLLM separates engine (scheduling, batching) from workers (GPU
execution). Workers run in separate processes, flatten batches into `[total_tokens, hidden]` tensors,
and employ CUDA graphs for decode. Continuous batching recomposes the batch between iterations.
Modern deployments use multi-dimensional parallelism: TP (shard weights), PP (partition layers),
CP (split sequence), EP (route tokens to experts) — often simultaneously ("4D+ parallelism").

---

### 3. A Taxonomy of Gaps

We organize the gaps between hook-based intervention and optimized inference along three axes,
distinguished by the nature of the mismatch and the solution it admits.

#### 3.1 Representational Gaps: Translation Problems

These gaps arise because the same abstraction (batch, layer output, request) has different concrete
representations. They are **artifacts** — solvable with compatibility layers at the cost of code
complexity and cross-version maintenance.

**Tensor layout.** HF: `[batch, seq_len, hidden]`. Engine: `[total_tokens, hidden]` (flat
concatenation). Intervention code indexing by batch dimension silently accesses wrong data. Solution:
two-phase batch group scheme — token-level boundaries during forward pass (from scheduler metadata),
switching to prompt-level after logits.

**Output semantics.** HF decoder layers emit a single hidden-state tensor. vLLM emits
`(mlp_out, residual)` tuples — an architecture-specific optimization. Identical intervention code
produces silently different results across backends. Solution: compatibility layer detecting and
transforming engine-native formats to HF semantics at hook boundaries.

**Request identity.** HF: `batch[i]` = i-th input, fixed for the forward pass. Engine: request IDs,
dynamic slot assignment, batch composition changes every generation step. Solution: per-step batch
group recomputation from scheduler's `num_scheduled_tokens` and `req_ids`.

**Assessment.** These are pure software engineering. No performance trade-off, no fundamental
tension. But: the reason they exist is that engines reimplemented models for performance, not as
HF-compatible drop-ins. Every engine version bump can introduce new divergences. The maintenance
burden is ongoing, not one-time.

#### 3.2 Visibility Gaps: Observation vs. Optimization Trade-offs

These gaps arise because optimizations that improve performance do so by hiding, fusing, or skipping
computation — exactly the computation hooks need to observe. They represent **fundamental tensions**
where enabling intervention requires sacrificing the optimization.

**CUDA graphs.** Graph capture records a fixed kernel sequence and replays it without CPU
involvement. Hooks are CPU-side callbacks. You cannot fire a Python callback inside a CUDA graph
replay — this is not a software limitation but a hardware execution model constraint. Both nnsight
and vllm-lens force `enforce_eager=True`, disabling CUDA graphs entirely. vLLM V1's piecewise graph
design (eager attention between captured segments) offers inspection at segment boundaries, but
arbitrary mid-layer intervention breaks segment captures.

**Fused kernels.** Fused CUDA kernels (attention, gated MLP) eliminate intermediate tensor
materialization. Hooks capture a reference to a tensor; the fused kernel then overwrites its
contents in-place — producing silently corrupted activations. The intermediate states (Q, K, V,
attention weights within fused attention) literally do not exist as separate tensors in memory.
Defensive cloning (`.clone()` before hooks) fixes corruption at memory + compute cost. Accessing
internal states of fused ops requires either unfusing (losing the optimization) or kernel-level
modifications to emit checkpoints.

**Prefix caching.** Cached prefixes skip the forward pass entirely — hooks never fire for those
tokens. You cannot observe computation that does not happen. Disabling prefix caching per-request
(both nnsight and vllm-lens do this) sacrifices shared-prefix efficiency. An alternative — caching
hook outputs alongside KV cache — requires knowing what to capture a priori, which is antithetical
to general-purpose intervention.

**torch.compile.** `fullgraph=True` traces through module boundaries, eliminating hook dispatch
points. Currently an artifact (PyTorch is adding hook support in TorchDynamo), but today hooks
cause graph breaks that degrade compilation quality. The trajectory suggests this gap is closing,
unlike CUDA graphs and fused kernels which are structural.

**Speculative decoding.** Accepted draft tokens never execute through the target model — hooks
would observe the draft model's computation, not the model being inspected. For verified (rejected)
tokens this is fine, but the distinction is invisible to the hook framework.

**Assessment.** Visibility and optimization are zero-sum at the kernel level. Every intermediate
state you want to observe is one the compiler/runtime wants to eliminate. Current solutions fall on
a spectrum: disable everything (nnsight), disable selectively (vllm-lens), or bypass hooks entirely
(Goodfire's engine fork).

#### 3.3 Distribution Gaps: Coordination Across Boundaries

These gaps arise because computation is spread across processes, devices, and stages. They are
**orthogonal dimensions** — not a hierarchy — and each introduces qualitatively different
intervention challenges, ranging from solved to open.

**Process isolation.** [SOLVED] Engine runs model execution in worker processes. Intervention code
(Python closures with captured state) cannot cross process boundaries by reference. Solution:
serialize compiled mediator objects into `SamplingParams.extra_args`, piggybacking on the engine's
request pipeline. Cross-invoke shared state is merged by reference in the worker. Cost: serialization
overhead (small) + engineering complexity (large).

**Tensor parallelism (TP).** [SOLVED, ~3% overhead] Weights sharded across GPUs via
`ColumnParallelLinear` / `RowParallelLinear`. Every GPU sees every token but with partial weights.
Intervention must see gathered (full) tensors. Solution: automatic gather before hooks, re-shard
after. But: NCCL collectives assume a synchronized compute stream; hooks introduce variable CPU
delays that break this assumption, causing non-deterministic hangs. Fix: explicit CUDA stream
synchronization before TP modules. Key property: static distribution, all data present (sharded).

**Pipeline parallelism (PP).** [PARTIALLY OPEN] Layers partitioned across stages on different GPUs.
No single process sees the full model. Within-stage intervention is straightforward (same as
single-GPU). Cross-stage intervention — "read layer 5 output on stage 0, inject into layer 20 input
on stage 1" — requires a side-channel for value transport between stages. The engine's inter-stage
communication only passes activation tensors at stage boundaries, not arbitrary user-defined values.
vllm-lens sidesteps this by forbidding cross-partition values entirely. Key property: static
distribution, but model is partitioned.

**Context parallelism (CP).** [OPEN] Sequence positions split across GPUs. Each GPU processes a
chunk of positions; attention is computed via ring attention, passing KV chunks around a ring. The
full attention matrix is **never materialized on any single GPU**. Reading hidden states is
straightforward (gather across CP ranks, similar to TP). But attention intervention — inspecting or
modifying attention patterns — requires intercepting values mid-ring-communication, during the
streaming of KV chunks between GPUs. Uniquely, local modifications have non-local effects: changing
hidden states on CP rank 0 alters attention scores computed on CP rank 1 when rank 1's queries
attend to rank 0's keys. Key property: distributed computation (attention), not just distributed
data.

**Expert parallelism (EP).** [OPEN] Tokens routed to experts by a learned router; experts
distributed across GPUs via all-to-all communication. Qualitatively different from all other
parallelism dimensions because the distribution is **dynamic and data-dependent** — which GPU
processes which tokens changes every forward pass based on the router's decision.
Within-expert intervention (hook an expert, observe routed tokens) is an artifact — track routing
metadata, similar to batch groups. But cross-expert intervention (compare all experts' outputs for
the same token) is fundamental — those computations don't happen by design (MoE intentionally
avoids computing all experts). Router modification is possible (it's just a module), but cascades
into the all-to-all communication pattern: the engine pre-allocates buffers based on expected
capacity, and routing changes can overflow or underflow them. Token dropping adds a visibility gap
within the distribution gap — dropped tokens produce no activations.

**The combinatorial explosion.** Frontier models use 4D+ parallelism simultaneously (Kimi K2:
EP+TP+PP, DeepSeek V3: EP+TP, Llama 405B: TP+PP). A single intervention — "read layer 15,
expert 3, position 500" — may require: (1) identify the PP stage, (2) identify the CP rank,
(3) wait for router to assign the token, (4) gather across TP ranks, (5) return across process/node
boundaries. The intervention protocol for combined parallelism is the *product* of individual
protocols, not the sum.

---

### 4. Architecture: Solutions for the Solvable Gaps

Grounded in our implementation of NNsight's vLLM integration (vLLM 0.15.1, ~8 source files).

**Cross-process mediator transport.** Compiled intervention functions (mediators) are serialized
into `SamplingParams.extra_args`, surviving msgpack serialization across process boundaries. Each
mediator carries a trace ID (grouping invokes from one trace), saved variable names (for cross-invoke
sharing), and the compiled code object. In the worker, the first mediator's `__globals__` become
canonical; subsequent mediators' shared variables are replaced with references to the canonical copy,
ensuring all invoke threads mutate the same Python objects.

**Three-phase interleaving.** vLLM architecturally separates forward pass, sampling, and output
collection — unlike HF where these are a single call stack. We hook each phase:
(1) Forward: interleaver context wraps `execute_model()`, PyTorch hooks fire as layers execute,
mediator threads interleave. After forward, batch groups switch from token-level to prompt-level.
(2) Sampling: separate interleaver wraps `_sample()`, sampled token IDs exposed via hookable
wrappers. (3) Collection: saves extracted from mediator frames for finished/streaming requests.

**TP-aware hooking.** Hooks registered on every `ColumnParallelLinear` / `RowParallelLinear` track
sharding state. `check_gathered()` transparently gathers sharded tensors via
`tensor_model_parallel_all_gather` or `all_reduce` before intervention code sees them; post-hooks
re-shard. CUDA sync hooks prepended to each TP module synchronize the compute stream before NCCL
collectives (~3% overhead, only during traced execution).

---

### 5. The Validity Question

The standard approach to visibility gaps — disable the optimization, run in eager mode — has an
underexamined consequence for safety evaluation.

When you disable CUDA graphs, prefix caching, and torch.compile to enable hooks, the system you
are inspecting is **not the system running in production**. The execution path differs: different
kernel sequences, different memory layouts, different numerical behavior (fused vs unfused kernels
may produce slightly different floating-point results). For interpretability research — where the
goal is understanding model behavior in the abstract — this is acceptable. But for safety
evaluation — where the goal is certifying the behavior of the *deployed* system — it is a validity
threat.

This concern is not hypothetical. Speculative decoding means accepted tokens were generated by a
different model than the one hooks observe. Fused kernels may exhibit different numerical behavior
than their unfused equivalents. CUDA graph replay follows different execution ordering than eager
mode.

Three possible responses: (1) Accept the gap and bound it — measure how much behavior diverges
between production and inspection configurations. (2) Move intervention into the optimization — the
piecewise CUDA graph approach, compile-aware hooks, kernel-level checkpoints. (3) Reframe the
question — instead of "inspect the production system," ask "inspect a system that is equivalent up
to specified tolerances."

---

### 6. Design Space

Three points on the flexibility-performance Pareto frontier:

**General-purpose hooks (NNsight).** Any module, any operation, arbitrary Python intervention.
Requires disabling all graph-level optimizations. Best for: research, debugging, safety evaluation
where flexibility > throughput.

**Narrow plugins (vllm-lens).** ~600 lines, residual stream + steering vectors only. Uses vLLM's
plugin API. Same CUDA graph penalty but lower per-intervention overhead, and supports PP by
restricting to within-stage capture. Best for: production deployment with known patterns.

**Engine forks (Goodfire).** Intervention logic compiled into the engine. No hooks, no
synchronization. Maximum throughput (14k tok/s on 8 GPUs). But zero flexibility: every new
intervention requires re-engineering. Scoped to prefill only, skipping CUDA graphs entirely.
Best for: bulk data collection at frontier scale.

The deeper lesson: **either you pay the performance cost of generality (hooks) or the engineering
cost of specificity (forks)**. The community needs all three. The question is whether inference
engines can close the gap by exposing first-class intervention APIs as a core abstraction
alongside batching and scheduling — so that observation doesn't require disabling optimization.

---

### 7. Open Problems

- **Partial CUDA graphs.** Can piecewise graph capture preserve decode-phase optimization while
  allowing intervention at designated inspection points between segments?
- **Cross-stage intervention (PP).** How to transport arbitrary user-defined values between pipeline
  stages? Piggyback on inter-stage tensors, NCCL side-channels, or restrict to within-stage?
- **Expert parallelism.** How to target interventions when routing is dynamic? How to handle
  router modification cascading into communication buffers?
- **Context parallelism.** How to intervene on attention patterns when the attention matrix is
  distributed across a ring? Can ring attention be made hook-aware?
- **4D+ parallelism.** The combinatorial intervention protocol for TP+PP+CP+EP simultaneously.
  Is there a composable abstraction, or must each combination be engineered individually?
- **Quantitative characterization.** Systematic measurement of the compound throughput impact of
  disabling CUDA graphs + torch.compile + prefix caching + adding per-hook synchronization.
- **Validity bounds.** How much does model behavior diverge between production (optimized) and
  inspection (eager) configurations? Can this divergence be bounded formally?
- **First-class engine APIs.** Should engines expose intervention as a native abstraction? What
  granularity (per-layer, per-op, per-tensor) and what consistency guarantees?

---

### 8. Related Work

**Intervention frameworks.** NNsight [Fiotto-Kaufman+ 2025] provides intervention graphs with NDIF
remote execution. TransformerLens [Nanda 2022] re-implements transformers with built-in hooks.
pyvene [Wu+ 2024] offers configurable intervention schemes. baukit [Bau] provides lightweight hook
utilities. All assume eager PyTorch on HuggingFace models.

**Engine-level interpretability.** vllm-lens [Cooney 2025] provides narrow vLLM support (residual
stream + steering) via plugin API, with PP support but no cross-partition values. Goodfire
[Anderson+ 2026] forked SGLang for frontier-scale activation harvesting on Kimi K2 (1T MoE),
with async three-stage pipeline at 14k tok/s on 8 GPUs.

**Inference engines.** vLLM [Kwon+ 2023], SGLang [Zheng+ 2024], TensorRT-LLM [NVIDIA].
All provide black-box inference APIs without intervention support. vLLM's plugin system and
`collective_rpc` provide limited extensibility leveraged by vllm-lens.

---

### Paper Format Assessment

**As a short/position paper (4-6 pages, workshop).** The taxonomy (Section 3) with
fundamental-vs-artifact analysis is the core contribution. The three-axis organization
(representation / visibility / distribution) with the 5-dimension distribution analysis (TP, PP,
CP, EP, process) and the validity concern (Section 5) are novel framing. Architecture and
measurements can be abbreviated. Target: NeurIPS/ICML workshop on interpretability or systems.

**As a full paper (8-10 pages).** Add quantitative performance characterization (throughput impact
of disabling each optimization individually and combined), expand PP/CP/EP gap analysis with
prototype solutions, include case studies showing experiments only possible with engine-level
intervention. Target: MLSys, or ICLR/NeurIPS main.

**Strongest angle.** The fundamental-vs-artifact distinction across the taxonomy IS the
contribution. It tells engine developers what to build (close the artifacts), tells tool developers
what to accept (work around the fundamentals), and tells safety evaluators what to worry about
(the validity gap). The 4D+ parallelism combinatorial argument + the validity concern are the
sharpest novel claims.
