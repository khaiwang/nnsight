# Research Notes: Intervention on Optimized Inference Engines

## Surveyed Sources

### Primary Sources
1. **NNsight paper** (ICLR 2025, arXiv:2407.14561) — Intervention graphs + deferred execution + NDIF remote infrastructure
2. **NNsight vLLM codebase** — 8 files under `src/nnsight/modeling/vllm/`, ~thousands of lines
3. **NNsight core architecture** — Interleaver, Envoy, thread-based synchronization
4. **NNsight GitHub issues/PRs** — Evolution from Oct 2024 through Mar 2026

### External Comparisons
5. **Goodfire blog** (Feb 2025) — "Interpretability Infrastructure at Frontier Scale" — forked SGLang for Kimi K2 (1T MoE)
6. **vllm-lens** (UK AI Safety Institute) — ~600-line vLLM plugin for residual stream extraction + steering
7. **TransformerLens, pyvene, baukit** — All standard PyTorch only, no inference engine support

---

## Part 1: Fundamental Semantic Gaps

### 1.1 Batch Tensor Format
- **HF transformers**: `[batch, seq_len, hidden]` — clean, indexable by batch dimension
- **vLLM**: `[total_tokens, hidden]` — flat concatenation of all tokens from all requests
- **Impact**: Intervention code that indexes `output[0]` (first batch element) silently does wrong thing. Need per-request token boundary tracking via `query_start_loc` / `num_scheduled_tokens`
- **NNsight solution**: `VLLMBatcher` with two-phase batch groups: token-level during forward pass, prompt-level after (for logits/samples)

### 1.2 Continuous Batching
- **HF**: Static batch — all inputs processed together, batch composition fixed
- **vLLM**: Dynamic scheduling — requests arrive/depart mid-generation, batch changes every step
- **Impact**: Can't assume batch[i] corresponds to same request across steps. Batch groups must be recomputed every generation step
- **NNsight solution**: Per-step batch group recomputation from scheduler metadata

### 1.3 KV Cache and Prefix Caching
- **HF**: No KV cache in standard forward pass (or simple past_key_values)
- **vLLM**: PagedAttention fragments KV across non-contiguous memory blocks; prefix caching skips forward pass entirely for cached tokens
- **Impact**: Hooks never fire for prefix-cached tokens. Any intervention on early layers is silently skipped
- **NNsight/vllm-lens solution**: Disable prefix caching for hooked requests (`skip_reading_prefix_cache=True`)

### 1.4 Fused Kernels and In-Place Mutations
- **HF**: Clean Python-level forward methods, each op visible as separate module
- **vLLM**: Fused CUDA kernels (e.g., fused attention, fused MLP) that mutate tensors in-place after hook capture
- **Impact**: Silent data corruption — hooks capture a tensor reference, then the fused kernel mutates it (issue #630)
- **Partial fix**: `.clone().save()` to snapshot before mutation. But this adds memory + compute overhead

### 1.5 Dual Residual Stream Architecture
- **HF**: Decoder layers output single hidden state tensor
- **vLLM**: Decoder layers output 2-tuple `(mlp_out, residual)` — architecture-specific optimization
- **Impact**: Identical intervention code breaks across backends. `model.layers[5].output[0]` means different things
- **NNsight solution**: PR #642 HF-compatibility layer that transparently transforms vLLM-native values to HF semantics

### 1.6 Process Boundaries
- **HF**: Single-process, model in same address space as user code
- **vLLM**: Worker processes (via multiprocessing or Ray) run model execution
- **Impact**: Can't pass Python closures or live tensor references across process boundary
- **NNsight solution**: Serialize `Mediator` objects (compiled intervention code) into `SamplingParams.extra_args`, which survives msgpack serialization. Cross-invoke shared state via canonical `__globals__` reference merging

### 1.7 Tensor Parallelism
- **HF**: Typically single-GPU or `device_map="auto"` (model parallelism via accelerate)
- **vLLM**: NCCL-based tensor parallelism with `ColumnParallelLinear`/`RowParallelLinear`
- **Impact**: Sharded tensors exposed to hooks; NCCL collectives assume synchronized compute stream but hooks introduce variable CPU delays
- **NNsight solution**: Automatic gather before intervention, re-shard after; CUDA sync hooks on TP modules (~3% overhead)

### 1.8 Independent Request Scheduling
- **HF**: Batch-level API — all inputs processed together
- **vLLM**: Each prompt is an independent request with own scheduling, sampling params, finish condition
- **Impact**: "One invoke = multiple prompts" pattern from LanguageModel doesn't work. Each invoke must be exactly one prompt
- **NNsight solution**: Enforce one-prompt-per-invoke, map invokes to vLLM requests

---

## Part 2: Performance Penalties

### 2.1 CUDA Graphs (Must Disable)
- Both nnsight and vllm-lens force `enforce_eager=True`
- CUDA graphs freeze computation graph; hooks can't fire inside captured graph
- vLLM V1's piecewise graph design (eager attention between graph-captured segments) is a potential partial solution, but arbitrary layer interventions would break captures
- **Quantification**: Unknown. vLLM reports significant throughput gains from CUDA graphs especially for decode (small batch, memory-bound)

### 2.2 torch.compile (Must Limit)
- `fullgraph=True` traces through module boundaries, eliminating hook dispatch points
- NNsight patches `generation_config.compile_config.fullgraph = False`
- Graph breaks at every hook degrade torch.compile benefits
- **Quantification**: Unknown. torch.compile can provide 1.5-2x speedup for some workloads

### 2.3 Prefix Caching (Must Disable)
- Prefix-cached tokens skip forward pass entirely → hooks never fire
- Must disable per-request for intervention correctness
- **Cost**: Redundant computation for shared prefixes (e.g., system prompts)

### 2.4 Thread Synchronization Overhead
- Blocking at every hook point: main thread waits for worker thread to process
- ~0.03-0.2ms per hook invocation (from nnsight benchmarks)
- For a 32-layer model with 2 hooks/layer: ~2-13ms per forward pass
- **Relative cost**: Depends on model size and batch. Small for large models, non-trivial for small

### 2.5 TP Synchronization
- CUDA sync before NCCL collectives: ~3% overhead during traced execution
- Only incurred when tracing is active

### 2.6 Memory Overhead
- `.clone()` needed to avoid in-place mutation corruption → extra memory
- Saved activations accumulate across generation steps
- Batch group metadata tracking

### 2.7 The Unknown: Compound Effect
- No published benchmarks measuring total throughput impact of intervention on vLLM
- Individual costs are small, but compound effect of disabling CUDA graphs + torch.compile + prefix caching is potentially significant
- Goodfire chose to fork SGLang directly rather than use hooks, suggesting they judged the hook overhead unacceptable for production
- This is an open research question worth measuring

---

## Design Space Comparison

| | NNsight | vllm-lens | Goodfire (SGLang fork) |
|---|---------|-----------|----------------------|
| **Approach** | General-purpose hook framework | Narrow vLLM plugin | Direct engine fork |
| **Scope** | Any module, any operation | Residual stream + steering only | Activation harvesting (prefill only) |
| **Flexibility** | High (arbitrary intervention) | Low (edit source for more) | Medium (custom per use case) |
| **Complexity** | ~thousands of lines | ~600 lines | Unknown (custom per project) |
| **CUDA graphs** | Disabled | Disabled | Avoided (prefill only) |
| **torch.compile** | Patched to non-fullgraph | N/A | N/A |
| **TP** | Gather/re-shard with sync | Capture rank 0, steer all | Capture at TP sync points |
| **PP** | Not supported | Merge across ranks | N/A |
| **Performance target** | Research flexibility | Production serving | Bulk data collection |
| **Throughput** | Unknown | Unknown | 14k tok/s (8 GPUs) |

---

## Potential Paper Contributions

### Strong (Paper-Ready)
1. **Taxonomy of semantic gaps**: First systematic enumeration of why HF intervention code can't "just work" on inference engines
2. **Cross-process intervention transport**: Novel serialization scheme piggybacking on vLLM's request pipeline
3. **Three-phase interleaving**: Forward → sampling → collection architecture for full-lifecycle intervention
4. **TP synchronization protocol**: Automatic gather/re-shard with minimal sync overhead

### Medium (Needs More Work)
5. **HF-compatibility layer**: Transparent value transformation (PR #642, in progress)
6. **Performance characterization**: Systematic measurement of intervention overhead (not yet done)

### Speculative (Open Questions)
7. **Partial CUDA graph**: Can piecewise graphs preserve some optimization while allowing intervention?
8. **Compile-aware hooks**: Can torch.compile be made to preserve hook semantics without graph breaks?
9. **Production multi-tenancy**: How to isolate interventions across concurrent users on shared engines?

---

## Key References

- Fiotto-Kaufman et al. (2025). "NNsight and NDIF: Democratizing Access to Foundation Model Internals." ICLR 2025.
- Kwon et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023.
- Anderson, Fross, Byun (2026). "Interpretability Infrastructure at Frontier Scale." Goodfire blog.
- Cooney (2025). "vllm-lens." UK AI Safety Institute. GitHub.
- Wu et al. (2024). "pyvene: A Library for Understanding and Improving PyTorch Models via Interventions."
- Nanda (2022). TransformerLens.
