# Taxonomy Deep Analysis: Gaps Between Hook-Based Intervention and Optimized Inference

## Core Insight

The root assumption of hook-based intervention:
  (a) Model is a DAG of Python-callable modules
  (b) Each module call is visible and interceptable
  (c) Inputs/outputs have stable, predictable shapes and semantics
  (d) All computation happens in a single process
  (e) The forward pass executes completely for every input

Each optimization violates specific assumptions. The taxonomy organizes violations by their NATURE
(what kind of mismatch) which determines the SOLUTION SPACE (what kind of fix is possible).

---

## Axis I: Representational Gaps (Translation Problems)

**Nature**: Same abstraction, different concrete representation.
**Solution class**: Compatibility layers, format translation.
**Cost**: Code complexity + maintenance across engine versions. NO performance trade-off.

| Gap | HF | Engine | Solution | Status |
|-----|-----|--------|----------|--------|
| Tensor layout | `[B, S, H]` | `[total_tokens, H]` flat | Two-phase batch groups | Solved |
| Output semantics | Single hidden state | `(mlp_out, residual)` tuple | Compat layer at hook boundary | Solved (PR #642) |
| Request identity | `batch[i]` fixed | Request IDs, dynamic slots | Per-step batch group recomputation | Solved |

**Key insight**: These exist because engines reimplemented models for performance, not as HF
drop-ins. The compat layer fights intentional design divergence. Every engine version bump can
introduce new differences → ongoing maintenance, not one-time fix.

---

## Axis II: Visibility Gaps (Observation vs. Optimization)

**Nature**: Optimizations hide, fuse, or skip computation that hooks need to see.
**Solution class**: Disable the optimization OR narrow observation scope.
**Cost**: PERFORMANCE REGRESSION. This is where the fundamental trade-offs live.

### Fundamental (structural constraint, no software fix)

| Gap | Why fundamental | Current solution | Cost |
|-----|----------------|-----------------|------|
| CUDA graphs | Hardware execution model: graph replay is CPU-free, hooks are CPU callbacks | `enforce_eager=True` | Decode throughput regression |
| Fused kernels | Intermediate tensors don't exist in memory | `.clone()` before hook / unfuse | Memory + compute per intervention |
| Prefix caching | Can't observe computation that doesn't happen | Disable per-request | Redundant computation for shared prefixes |
| Speculative decoding | Accepted draft tokens never run through target model | None (unaddressed) | Inspecting wrong model |

### Trending toward artifact (solvable with software evolution)

| Gap | Current state | Trajectory |
|-----|--------------|-----------|
| torch.compile | `fullgraph=True` eliminates hooks; graph breaks degrade optimization | PyTorch adding hook support in TorchDynamo; partial compilation improves |

### The zero-sum principle

Visibility and optimization are zero-sum at the kernel level. Every intermediate state you want to
observe is one the compiler/runtime wants to eliminate. The only escape is to move intervention
INTO the optimization (compile-aware hooks, kernel-level checkpoints, piecewise CUDA graphs) —
which requires engine-level support, not framework-level workarounds.

---

## Axis III: Distribution Gaps (Coordination Across Boundaries)

**Nature**: Computation spread across processes, devices, stages.
**Solution class**: Serialization, gathering, side-channels.
**Cost**: Synchronization overhead + engineering complexity. Progressive difficulty.

### The 5 dimensions (orthogonal, not hierarchical)

| Dimension | What's distributed | Static/Dynamic | Challenge | Status |
|-----------|-------------------|----------------|-----------|--------|
| Process | Execution context | Static | Serialize intervention code | **Solved** |
| TP | Weights (col/row split) | Static | Gather/re-shard + CUDA sync | **Solved** (~3%) |
| PP | Layers (stage split) | Static | Cross-stage value transport | **Partially open** |
| CP | Sequence positions | Static per request | Distributed attention | **Open** |
| EP | Token-to-expert routing | **Dynamic per fwd pass** | Data-dependent targeting | **Open** |

### Why each is qualitatively different

**TP**: Every GPU sees every token. Data is present (sharded). Gather is well-defined (all-gather
or all-reduce). A single intervention thread can see all layers.

**PP**: Model is partitioned. No single process sees the full model. Within-stage = easy.
Cross-stage = hard: need side-channel for arbitrary values. The engine's inter-stage communication
only passes activation tensors at boundaries.

  - Within-stage read/write: Same as single-GPU → ARTIFACT
  - Cross-stage read: Need collection protocol → ARTIFACT (engineering)
  - Cross-stage intervention (read layer 5, inject layer 20): Need value transport between
    stages → ARTIFACT for correctness, potentially FUNDAMENTAL for performance (pipeline
    bubble sensitivity)

**CP**: Sequence split. Hidden state gathering is straightforward (like TP). But attention is
DISTRIBUTED — the full attention matrix never exists on one GPU (ring attention passes KV chunks).

  - Reading hidden states: Gather across CP ranks → ARTIFACT
  - Reading attention patterns: Reconstruct from ring → expensive but possible
  - Modifying attention: Must intercept mid-ring-communication → FUNDAMENTAL (breaks
    streaming protocol, affects distributed softmax normalization)
  - Unique property: LOCAL modifications have NON-LOCAL effects (changing rank 0's hidden
    states changes rank 1's attention scores when rank 1 queries attend to rank 0 keys)

**EP**: Data-dependent dynamic routing. Qualitatively different from everything else.

  - Within-expert intervention: Track routing metadata → ARTIFACT
  - Cross-expert comparison: Counterfactual computations don't happen → FUNDAMENTAL (by MoE design)
  - Router modification: Module hook works, but cascades into all-to-all communication pattern.
    Engine pre-allocates buffers based on expected capacity → overflow/underflow risk
  - Token dropping: Dropped tokens produce no activations → visibility gap nested inside
    distribution gap
  - Unique property: Can't pre-plan intervention targets. Must inspect router output first.

### The combinatorial explosion (4D+ parallelism)

Frontier models: Kimi K2 (EP+TP+PP), DeepSeek V3 (EP+TP), Llama 405B (TP+PP).

A single intervention "read layer 15, expert 3, position 500":
  1. Which PP stage has layer 15?
  2. Which CP rank has position 500?
  3. Wait for router to assign token → which GPU has expert 3?
  4. Gather across TP ranks for full hidden state
  5. Return across process/node boundaries

The protocol is the PRODUCT of individual protocols, not the sum.
This is not "just engineering" — the combinatorial space is the research problem.

---

## The Validity Concern (Cross-Cutting)

Disabling optimizations to enable hooks means inspecting a different system than production.

| Optimization disabled | What changes |
|----------------------|-------------|
| CUDA graphs | Different kernel sequences, different execution ordering |
| Fused kernels (unfused) | Different numerical behavior (FP rounding) |
| Prefix caching | Different memory access patterns, redundant computation |
| torch.compile | Different optimization passes, different kernel selection |

For research: acceptable (studying model behavior in the abstract).
For safety evaluation: validity threat (certifying behavior of the deployed system).
For production monitoring: the degraded system may exhibit different failure modes.

This is not a gap to solve but a **meta-concern about the entire approach**. Three responses:
1. Accept and bound: measure behavioral divergence between configs
2. Move intervention into optimization: kernel checkpoints, compile-aware hooks
3. Reframe: "equivalent up to specified tolerances" instead of "identical"

---

## What's NOT in the taxonomy (and why)

- **Quantization** (INT4/FP8 weights): Activations are typically computed in higher precision
  even with quantized weights. Hook-captured values are in the computation dtype, not storage
  dtype. May warrant investigation but not clearly a gap.
- **Multi-modal inputs**: Different tokenizers/encoders are representational but handled at
  input preparation, not at the hook level.
- **Scheduling policies**: Fair scheduling, priority queues, etc. don't affect hook semantics.
- **Chunked prefill**: Subsumed by continuous batching — hooks fire on whatever chunk is
  currently executing. The "sequence" abstraction is already broken by CP; chunked prefill
  is a weaker form of the same issue.
