# Systems Paper: General-Purpose Intervention on Optimized Inference Engines

## Venue Targets
MLSys, OSDI, SOSP, EuroSys, or ICLR/NeurIPS main (systems-leaning)

## Timeline
Needs measurements + case study. Estimate: 4-8 weeks of experimental work. 8-10 pages.

---

## Thesis
General-purpose intervention on optimized inference engines is achievable, and through building
it we discovered that the gaps decompose into three structurally different kinds — a decomposition
that is predictive and determined our design choices.

## Narrative Shape
Shape 2: "We built X, and through building it discovered Y."
- X = NNsight-on-vLLM (general-purpose intervention system)
- Y = Three-axis taxonomy with fundamental/artifact distinction that generalizes beyond our system

---

## Storyline

### ACT 1: WHY THIS SYSTEM EXISTS (Introduction, ~1.5 pages)

Interpretability needs to work on production inference engines.
- Safety orgs (UK AISI) building narrow tools (vllm-lens)
- Companies (Goodfire) forking engines for one-off data collection
- Researchers stuck on HF eager mode, divorced from production reality

The gap in the design space:
| | General-purpose | Narrow |
|---|---|---|
| **HF/eager** | NNsight, TransformerLens, pyvene | baukit |
| **Inference engine** | ??? (this paper) | vllm-lens, engine forks |

We built the missing quadrant: general-purpose intervention on vLLM.

But the real contribution isn't the system — it's what we learned building it.

**Transition**: Building this system forced us to confront challenges that decompose into
three structurally different kinds.

### ACT 2: PROBLEM ANALYSIS (Taxonomy as problem formulation, ~2 pages)

The five assumptions of hook-based intervention (a-e) and how engines violate each.

Three categories of violation, each requiring a different design response:

**I. Representational Gaps** → Translation layers
- Tensor layout, output semantics, request identity
- ARTIFACT: solvable, no performance cost, ongoing maintenance cost
- Design implication: build compat layers at hook boundaries

**II. Visibility Gaps** → Accept and disable selectively
- CUDA graphs (fundamental), fused kernels (fundamental), prefix caching (fundamental),
  torch.compile (trending artifact), speculative decoding (fundamental)
- Zero-sum: observation requires disabling the optimization
- Design implication: disable the MINIMUM set; identify what's truly necessary

**III. Distribution Gaps** → Coordinate across boundaries
- Process (solved), TP (solved), PP (partially open), CP (open), EP (open)
- Five orthogonal dimensions with qualitatively different challenges
- Design implication: solution per dimension; 4D+ parallelism is combinatorial
- EP is qualitatively different (dynamic routing) — not just "harder TP"

**Key claim**: The fundamental/artifact distinction is not post-hoc rationalization — it
PREDICTED our design choices. We invested engineering in artifacts (compat layers, batch
groups, mediator serialization, TP gather) and accepted fundamentals (enforce_eager,
disable prefix caching, clone before fused kernels).

**Transition**: This analysis led to five design principles.

### ACT 3: SYSTEM DESIGN (Architecture, ~2 pages)

Five design principles derived from the taxonomy:

**Principle 1: Translate, don't replicate.**
Representational gaps → compat layers at hook boundaries.
NOT reimplementing the model (TransformerLens approach).
- HF compat layer: dual-defense detection (init heuristics + runtime format guards)
- VLLMBatcher: two-phase batch groups (token-level → prompt-level)

**Principle 2: Piggyback, don't replace.**
Process isolation → serialize into the engine's existing request pipeline.
NOT building a parallel communication channel.
- Mediators into SamplingParams.extra_args (survives msgpack)
- Cross-invoke shared state via canonical __globals__ merging

**Principle 3: Disable only what you must.**
Visibility gaps → enforce_eager (unavoidable), disable prefix caching per-request
(unavoidable), BUT preserve continuous batching, scheduling, TP.
- Quantify what's disabled vs preserved

**Principle 4: Phase-aligned interleaving.**
vLLM separates forward/sampling/collection architecturally →
hook each phase independently.
- Phase 1: Forward — interleaver wraps execute_model(), hooks fire as layers execute
- Phase 2: Sampling — separate interleaver wraps _sample(), token IDs via hookable wrappers
- Phase 3: Collection — saves extracted from mediator frames for finished/streaming requests

**Principle 5: Gather-hook-reshard for TP.**
Intervention code sees full tensors; engine sees sharded tensors →
transparent boundary at hook dispatch.
- Automatic gather/re-shard on ColumnParallelLinear/RowParallelLinear
- CUDA stream sync before NCCL collectives to prevent non-deterministic hangs

### ACT 4: IMPLEMENTATION (~1 page)

Key details for reproducibility and cost understanding:

- Two-instance architecture (user-process VLLM wrapper vs worker-process NNsight model)
- Mediator serialization: trace_id, trace_idx, saved_names, compiled code objects
- Engine resilience: exception isolation (PR #642) — user errors don't kill the engine
- One-prompt-per-invoke constraint (architectural: each prompt = independent vLLM request)
- Async path: AsyncVLLMBackend streams per-token activations via collective_rpc
- Version coupling: pinned to vLLM 0.15.1 with hard version check
- Ray workaround: LazyRayWorkerWrapper defers imports to avoid actor crashes

~8 source files, integrates via subclassing (GPUModelRunner, GPUWorker, Engine, Executor).

### ACT 5: EVALUATION (~2-3 pages)

**Experiment 1: Cost Decomposition**

Throughput (tok/s) on Llama-8B (1 GPU) and Llama-70B (TP=4, TP=8):

| Config | tok/s | Δ from vanilla |
|--------|-------|----------------|
| Vanilla vLLM (all optimizations) | ??? | baseline |
| + enforce_eager | ??? | cost of disabling CUDA graphs |
| + hooks registered (no-op) | ??? | cost of hook dispatch overhead |
| + activation reading (save) | ??? | cost of thread sync + value save |
| + activation patching | ??? | cost of intervention |
| + defensive cloning | ??? | cost of fused kernel safety |

Across batch sizes: 1, 8, 32, 128.

This decomposition EMPIRICALLY reveals the fundamental/artifact boundary:
the enforce_eager cost is structural; the incremental hook costs are marginal.

**Experiment 2: Comparison with vllm-lens**

On shared workloads (residual stream extraction + steering):
- Throughput: nnsight vs vllm-lens vs vanilla
- What nnsight can do that vllm-lens can't (arbitrary module access, gradients, source tracing)
- What vllm-lens preserves that nnsight doesn't (PP merge across ranks)
- Lines of code / complexity comparison

**Experiment 3: Scaling Analysis**

- Overhead vs number of hooked layers (1, 4, 16, all layers)
- Overhead vs TP degree (1, 2, 4, 8)
- Overhead vs batch size
- Memory overhead from saved activations (per layer, across generation steps)
- TP CUDA sync cost in isolation (verify ~3% claim)

**Experiment 4: Case Study**

One compelling experiment only possible on vLLM, not on HF eager mode.

Candidates (pick one):

(a) Continuous batching effect on activation patching
    - Does the presence of concurrent requests in the batch change
      intervention results vs isolated single-request mode?
    - If yes: HF-based research results may not transfer to production
    - If no: validates that continuous batching is transparent to interventions

(b) TP numerical divergence
    - Do attention patterns / activations differ between TP=1 and TP=8
      due to all-reduce ordering and floating-point non-associativity?
    - Measure divergence across layers and model sizes
    - Implications for reproducing research results at different TP configs

(c) Production-realistic ablation study
    - Run a standard interpretability experiment (e.g., logit lens, activation
      patching, causal tracing) at production batch sizes (32-128)
    - Compare results with single-request (research mode) execution
    - Quantify whether batch size affects interpretability conclusions

(d) KV cache intervention
    - Modify cached KV entries for specific tokens and observe downstream
      effects on generation
    - Only possible with PagedAttention — HF's simple past_key_values
      doesn't have the same structure

### ACT 6: DISCUSSION (~1 page)

**The validity question (empirically grounded).**
Cost decomposition (Exp 1) quantifies exactly how much the inspected system
diverges from production. Frame as: "the validity gap has a measurable size."
- enforce_eager changes kernel sequences → measure numerical divergence
- disabled prefix caching changes memory patterns → measure if outputs differ

**Lessons for engine developers.**
Actionable recommendations derived from our experience:
- Expose stable output formats (close representational gaps cheaply)
- Provide inspection points between CUDA graph segments (partial visibility)
- Design TP sync points that tolerate hook-induced CPU delays
- Consider intervention as a scheduling concern (priority, isolation)

**What we deliberately didn't build (and why).**
- PP cross-stage: requires engine-side value transport we can't inject
- EP dynamic routing: combinatorial targeting without router cooperation
- CP attention intervention: would break ring protocol
- These define the research frontier, not missing features

**Limitations.**
- Pinned to vLLM 0.15.1 — fragile across versions
- No multi-tenant isolation (process-global state)
- One-prompt-per-invoke limits batch-level experimentation
- Empty invokes not working in vLLM path

### ACT 7: RELATED WORK (~0.5 page)

**Intervention frameworks**: NNsight, TransformerLens, pyvene, baukit — all HF/eager only.
**Engine-level interpretability**: vllm-lens (narrow plugin), Goodfire (SGLang fork).
**Inference engines**: vLLM, SGLang, TRT-LLM — black-box APIs, no intervention support.
**Hook compatibility**: PyTorch torch.compile hook support (ongoing), CUDA graph limitations.

---

## What Needs To Happen (Work Items)

### Required for submission
1. [ ] Throughput benchmarks (Exp 1) — Llama-8B and Llama-70B, 4 configs × 4 batch sizes
2. [ ] vllm-lens comparison (Exp 2) — install vllm-lens, run on same hardware/model
3. [ ] Scaling analysis (Exp 3) — vary layers, TP degree, batch size
4. [ ] Case study (Exp 4) — pick one, design experiment, run
5. [ ] Write up design principles section with diagrams
6. [ ] Figures: system architecture diagram, cost decomposition chart, scaling plots

### Nice to have
7. [ ] Async streaming latency measurements
8. [ ] Memory profiling under intervention
9. [ ] Multi-model comparison (GPT-2, Llama-8B, Llama-70B, Mixtral for EP discussion)
10. [ ] Numerical divergence measurement (eager vs CUDA graph outputs)

### Already done (from this analysis)
- [x] Taxonomy with fundamental/artifact analysis
- [x] Five design principles identified
- [x] Distribution dimension analysis (5D)
- [x] Validity concern framed
- [x] Design space comparison (nnsight vs vllm-lens vs Goodfire)
- [x] Related work surveyed

---

## Potential Weaknesses (and responses)

| Reviewer concern | Response |
|-----------------|----------|
| "Single-system evaluation" | Taxonomy validated by independent evidence (vllm-lens, Goodfire reach same fundamental/artifact boundary) |
| "Pinned to one vLLM version" | Design principles are general; version coupling is a known limitation we discuss |
| "No PP/CP/EP implementation" | We analyze these as open problems; the contribution is the solvable gaps + the framework for understanding unsolvable ones |
| "Overhead too high for production" | We quantify the cost decomposition and show which costs are fundamental (CUDA graphs) vs incremental (hooks). The design space section acknowledges that narrower tools are better for known patterns |
| "Just engineering, no novelty" | The five design principles + taxonomy + validity argument are generalizable insights, not implementation details. The cost decomposition is a new empirical contribution |
| "Why not just fork the engine?" | We compare with Goodfire (fork) and show the flexibility-performance trade-off explicitly. Different use cases need different points on the Pareto frontier |

---

## Relationship to Position Paper

These two papers are complementary, not competing:

| | Position Paper | Systems Paper |
|---|---|---|
| **Core contribution** | The taxonomy + validity argument | The system + evaluation |
| **Evidence** | Implementation experience (qualitative) | Measurements (quantitative) |
| **Audience** | Interpretability + safety community | Systems + ML community |
| **Timeline** | Ready now | 4-8 weeks |
| **Dependency** | Standalone | Stronger if position paper establishes the framework first |

Option A: Submit position paper to workshop NOW, systems paper to conference LATER.
Option B: Merge into one full paper (systems paper absorbs the position paper's analysis).
Option C: Position paper standalone; systems paper as a separate, more focused contribution
          (e.g., just the cost decomposition + case study, citing the position paper for taxonomy).
