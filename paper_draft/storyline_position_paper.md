# Position Paper: "You Can't Inspect What You Optimize Away"

## Venue Targets
NeurIPS/ICML workshop (SafeAI, MI, Systems for ML), SaTML, COLM position track, or standalone short paper

## Timeline
Writable now. No measurements required. 4-6 pages.

---

## Thesis
The gap between interpretability tools and inference engines is not a single problem but three
structurally different problems — and the hardest one (visibility) is a fundamental trade-off
that no amount of engineering can bridge without engine-level support.

## Narrative Shape
Conceptual contribution: taxonomy + analysis + validity argument.
Evidence from implementation experience (nnsight, vllm-lens, Goodfire) but the contribution
is the framework for thinking about the problem, not any particular system.

---

## Storyline

### ACT 1: THE COLLISION (Introduction, ~1 page)

Two communities building in opposite directions:
- Interpretability tools → maximize visibility (hooks on everything)
- Inference engines → maximize throughput (eliminate everything hooks need)

Now colliding because safety evaluation demands both simultaneously.
- UK AISI built vllm-lens for model inspection
- Goodfire forked SGLang: "we cannot simply hook the model and save the tensors"
- EU AI Act may require model inspection capabilities

The five implicit assumptions of hook-based intervention (a-e) that engines violate.

**Transition**: To understand this collision, we need to recognize that not all gaps are alike.

### ACT 2: THE ANATOMY (Taxonomy, ~2-3 pages — core contribution)

Three structurally different kinds of gaps, each admitting a different class of solution:

**I. Representational Gaps (Translation Problems)**
- Tensor layout: `[B, S, H]` vs `[total_tokens, H]`
- Output semantics: single tensor vs (mlp_out, residual) tuple
- Request identity: batch index vs request ID

Nature: ARTIFACT. Solvable with compatibility layers.
Cost: Code complexity + maintenance across engine versions. No performance trade-off.
Status: Solved (in nnsight, in vllm-lens via different approach).

**II. Visibility Gaps (Observation vs. Optimization)**
- CUDA graphs: FUNDAMENTAL (hardware execution model)
- Fused kernels: FUNDAMENTAL (intermediates don't exist in memory)
- Prefix caching: FUNDAMENTAL (can't observe computation that doesn't happen)
- torch.compile: TRENDING ARTIFACT (PyTorch improving hook support)
- Speculative decoding: FUNDAMENTAL (inspecting wrong model)

Nature: Zero-sum trade-off between observation and optimization.
Cost: Must disable the optimization to enable hooks.
Status: Understood but unsolvable without engine cooperation.

**III. Distribution Gaps (Coordination Problems)**
Five orthogonal dimensions, each qualitatively different:

| Dimension | Distribution | Static/Dynamic | Status |
|-----------|-------------|----------------|--------|
| Process | Execution context | Static | Solved |
| TP | Weights sharded | Static | Solved (~3%) |
| PP | Layers partitioned | Static | Partially open |
| CP | Sequence positions | Static/request | Open |
| EP | Token-to-expert routing | Dynamic/forward pass | Open |

The combinatorial explosion: 4D+ parallelism means the intervention protocol is the
PRODUCT of individual protocols, not the sum.

**Key analytical claim**: The fundamental/artifact distinction is PREDICTIVE. Given a new
optimization technique, you can classify which axis it falls on and therefore what class
of solution (if any) it admits.

**Transition**: The visibility gaps have an underexamined consequence.

### ACT 3: THE UNCOMFORTABLE TRUTH (Validity, ~0.5-1 page)

Disabling optimizations to enable hooks means inspecting a different system than production.
- Different kernel sequences (CUDA graphs vs eager)
- Different numerical behavior (fused vs unfused kernels)
- Different execution ordering
- Speculative decoding: hooks see draft model, not target model

For research: acceptable (studying model behavior in the abstract).
For safety evaluation: validity threat (certifying a surrogate system).
For production monitoring: different failure modes possible.

This is STRUCTURAL to hook-based intervention, not a bug in one tool.

Three responses:
1. Accept and bound (measure behavioral divergence)
2. Move intervention into optimization (kernel checkpoints, compile-aware hooks)
3. Reframe (equivalence up to tolerances)

### ACT 4: THE DESIGN SPACE (~0.5 page)

Three points on the flexibility-performance Pareto frontier:
- General hooks (nnsight): max flexibility, disable all optimizations
- Narrow plugins (vllm-lens): selective flexibility, selective disabling
- Engine forks (Goodfire): max performance, zero flexibility

Either you pay the performance cost of generality or the engineering cost of specificity.

### ACT 5: THE WAY FORWARD (~0.5 page)

Not a list of open problems — a directed argument:

Closing the gap requires BOTH sides to move:
- Engines: expose intervention as first-class abstraction (inspection points between
  CUDA graph segments, hook-aware compilation, structured observation APIs)
- Tools: design intervention protocols that compose WITH optimization rather than replacing it

The 4D+ parallelism coordination problem is the research frontier.
The validity question is the safety-critical open question.

### Related Work (~0.5 page)
Standard section. Intervention tools (NNsight, TransformerLens, pyvene, baukit).
Engine-level interpretability (vllm-lens, Goodfire). Inference engines (vLLM, SGLang, TRT-LLM).

---

## What Makes This Paper Work Without Measurements

The contribution is the ANALYSIS, not a system. The evidence is:
1. Implementation experience from nnsight-on-vLLM (battle-tested solutions for artifact gaps)
2. vllm-lens design choices (confirms the same fundamental/artifact boundary independently)
3. Goodfire's decision to fork (confirms hooks are insufficient for production scale)
4. The taxonomy's predictive power (can classify new optimizations before encountering them)

The validity concern is novel — no one else is stating it clearly. This alone could carry a
workshop paper.

---

## Potential Weaknesses (and responses)

| Reviewer concern | Response |
|-----------------|----------|
| "No evaluation" | Position paper — contribution is the framework, not a system |
| "Just a survey" | The fundamental/artifact analysis and validity concern are novel claims, not summaries |
| "Too broad" | The taxonomy organizes a space that IS broad; the analysis sharpens it |
| "NNsight-centric" | vllm-lens and Goodfire provide independent evidence for the same taxonomy |
| "Obvious that hooks break on CUDA graphs" | Individual gaps may be known; the taxonomy, the distribution dimension analysis, and the validity argument are not |
