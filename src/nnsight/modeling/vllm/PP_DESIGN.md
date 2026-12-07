# Pipeline Parallelism Support for NNsight vLLM

## Goal

User writes single-GPU-style intervention code. The system handles PP transparently:

```python
model = VLLM("meta-llama/Llama-3.1-405B", tensor_parallel_size=8, pipeline_parallel_size=2)

with model.trace("Hello"):
    hidden_5 = model.layers[5].output[0]           # stage 0
    model.layers[50].output[0][:] = hidden_5 * 2   # stage 1, cross-stage dependency
    logits = model.logits.output.save()
```

## How vLLM PP Works

With PP=2 on an 80-layer model:

```
Stage 0 (rank 0)                         Stage 1 (rank 1)
model.layers = [                         model.layers = [
  [0]:  RealLayer                          [0]:  PPMissingLayer
  [1]:  RealLayer                          [1]:  PPMissingLayer
  ...                                      ...
  [39]: RealLayer                          [39]: PPMissingLayer
  [40]: PPMissingLayer                     [40]: RealLayer
  ...                                      ...
  [79]: PPMissingLayer                     [79]: RealLayer
]                                        ]

Forward: stage 0 runs layers 0-39 → IntermediateTensors via NCCL → stage 1 runs layers 40-79
```

Each stage has its own `NNsightGPUModelRunner` with its own `NNsight(self.model)` wrapper.

## Current State

- Same mediator code is deserialized on ALL PP ranks
- Each rank wraps its LOCAL model (including PPMissingLayer stubs)
- Hooks on PPMissingLayer never fire → mediator deadlocks if it accesses a remote module
- `collect_nnsight` only returns saves from `get_pp_group().rank == 0`
- Documented as unsupported in README.md, DISCUSSION.md, IDEAS.md

## Problem Decomposition

### 1. PPMissingLayer Detection

**Problem**: Mediator accesses `model.layers[5].output` on stage 1 where layer 5 is a `PPMissingLayer`. The hook never fires. Mediator blocks forever.

**Solution**: When the interleaver encounters a module backed by `PPMissingLayer`, it must recognize this and handle it differently from a real module. Two cases:

- **The value was captured on another stage** (cross-stage read): pull it via RPC
- **The value hasn't been computed yet / can't be written** (cross-stage write to earlier stage): impossible by PP execution order, should error

Detection approach: check `isinstance(module._module, PPMissingLayer)` in the interleaver's hook dispatch or envoy attribute access.

### 2. Cross-Stage Variable Pulling

**Problem**: Stage 1's mediator needs `hidden_5` which was assigned on stage 0.

**Mechanism**: Pull-based, using mediator frame locals as the buffer.

```
Stage 0 mediator runs:
    hidden_5 = model.layers[5].output[0]     # captured in frame locals
    (skips layers 40-79, they're PPMissingLayer)
    mediator finishes, frame locals persist

Stage 1 mediator runs:
    (skips layers 0-39, they're PPMissingLayer)
    accesses hidden_5 → not in local scope
    → pull_variable(trace_id, "hidden_5") via RPC to stage 0
    → stage 0 looks up mediator by trace_id, reads from frame locals, returns tensor
    model.layers[50].output[0][:] = hidden_5 * 2    # now works
```

**Why pull-based, not push-all**: Most interventions don't have cross-stage dependencies. Pushing all variables at stage boundaries wastes bandwidth. Only pull what's actually needed.

**Where values live**: Mediator frame locals on the originating rank. No new buffer structure needed — frame locals already persist until `cleanup_finished()`.

**How to detect a pull is needed**: When stage 1's mediator references a variable not in its local scope. Options:
- Extend globals grafting to lazily resolve from remote ranks
- NameError catch → try pulling from earlier stages
- The existing `saved_names` + canonical globals mechanism could be extended

### 3. Non-Blocking Pull via Interleaver Yield Types

**Problem**: If the pull RPC blocks synchronously, the interleaver stalls. No other mediators can run. The forward pass can't advance.

**Solution**: Two yield types in the interleaver.

**Yield type 1** — "I need the next hook value" (existing behavior):
- Mediator is done with the current hook
- Interleaver does NOT revisit until the next hook fires
- Forward pass can advance to the next module

**Yield type 2** — "I'm waiting on an RPC" (new):
- Mediator is NOT done with the current hook
- Interleaver parks this mediator, services other mediators for the SAME hook
- When the RPC completes, interleaver re-enters this mediator
- Forward pass does NOT advance past this hook until ALL mediators (including parked ones) are done

```
Layer 50 hook fires
    │
    ├→ Mediator A: needs hidden_5 from stage 0
    │     issues async RPC
    │     yields type 2 (parked)
    │
    ├→ Mediator B: processes layer 50, done
    │     yields type 1
    │
    ├→ Mediator C: processes layer 50, done
    │     yields type 1
    │
    ├→ Mediator A's RPC completes
    │     re-entered, modifies layer 50 output, done
    │     yields type 1
    │
    All mediators done with layer 50 → forward pass continues
```

This ensures:
- The forward pass doesn't skip past a hook that has pending work
- Other mediators aren't blocked by one mediator's RPC
- Cross-stage pulls don't serialize all mediator execution

### 4. Execution Ordering Constraint

**Stage 0 always completes before stage 1 starts.** This is vLLM's PP scheduling, not our choice.

Consequence: **cross-stage writes to earlier stages are physically impossible.** If the user writes `model.layers[5].output[:] = X` on stage 1, layer 5 already ran on stage 0 and its output was consumed by layers 6-39. The write would have no effect on the model's actual computation.

This should be detected and raised as an error:
```
ValueError: Cannot write to model.layers[5] from PP stage 1.
Layer 5 is on stage 0 which has already completed.
Cross-stage writes to earlier stages have no effect.
```

Cross-stage reads are fine — the value was computed and is sitting in stage 0's frame locals.

### 5. Save Collection from All PP Ranks

**Current**: `if get_pp_group().rank != 0: return None`

**Required**: All ranks contribute saves.

Changes:
- Remove the `pp_rank != 0` guard in `collect_nnsight`
- `NNsightLLMEngine.step()` already uses `collective_rpc` which calls all workers — just stop discarding non-rank-0 results
- Merge saves from all ranks: `{**rank0_saves, **rank1_saves, ...}`

For shared variables (e.g., `list().save()` that multiple stages append to): each stage has its own copy (separate mediator instances). Merge by concatenating lists in stage order. For unique saves (each stage saves different variables), simple dict merge suffices.

### 6. Lifecycle and Cleanup

**Current**: `cleanup_finished()` frees mediator state when a request completes on that rank.

**With PP**: Earlier stages must keep frame locals alive until later stages are done pulling. The cleanup sequence:

```
1. All PP stages finish their forward passes
2. Last stage signals "all pulls complete"
3. collect_nnsight from all ranks (collective_rpc)
4. cleanup_finished on all ranks (can now free frame locals)
```

In practice, `collect_nnsight` is already called after the request finishes (all stages done). The change: don't call `cleanup_finished` on earlier stages until `collect_nnsight` has run on all stages. Since `collective_rpc` is synchronous across all workers, this ordering is naturally guaranteed — all workers reach `collect_nnsight` after all stages have completed.

### 7. Multi-Token Generation

Each generation step runs through ALL PP stages:

```
Step 0: stage 0 forward → stage 1 forward → sample
Step 1: stage 0 forward → stage 1 forward → sample
...
```

With `tracer.iter[:]`, the mediator loops over steps. On each step:
- Stage 0's mediator captures new values (overwriting previous step's)
- Stage 1's mediator pulls fresh values from stage 0

This works naturally because:
- Frame locals update each iteration (mediator re-executes loop body)
- Pulls are per-access, not cached — each pull gets the latest value
- Both stages' mediators iterate in lockstep (same number of generation steps)

### 8. PP + TP Combined

Real deployments: e.g., TP=8, PP=2 → 16 GPUs total.

- **Within a PP stage**: TP ranks run in lockstep (existing behavior, VLLMBatcher handles gather/split)
- **Across PP stages**: sequential execution, cross-stage pulls as described above

Pull routing: TP rank 0 on stage 1 pulls from TP rank 0 on stage 0. The pull targets a specific (pp_rank, tp_rank) pair.

Save collection: from TP rank 0 on each PP stage, then merge across PP stages.

NCCL process groups: TP uses TP groups, PP uses PP groups. These are separate and don't interfere. The pull RPC uses `collective_rpc` (Python-level), not NCCL, so no collision.

## Implementation Phases

### Phase 1: Basic PP (independent per-stage interventions)

Each stage reads/writes only its own modules. No cross-stage dependencies.

```python
# This works in phase 1:
with model.trace("Hello") as tracer:
    if tracer.pp_rank == 0:
        out_5 = model.layers[5].output.save()
    if tracer.pp_rank == 1:
        out_50 = model.layers[50].output.save()
```

Changes:
- [ ] Detect PPMissingLayer, skip module accesses on stubs (don't deadlock)
- [ ] Expose `tracer.pp_rank` (inject into mediator globals during deserialization)
- [ ] Remove `pp_rank != 0` guard in `collect_nnsight`
- [ ] Merge saves from all PP ranks
- [ ] Coordinate cleanup across stages

### Phase 2: Cross-stage reads (pull-based)

Stage 1 can read values captured on stage 0.

```python
# This works in phase 2:
with model.trace("Hello"):
    hidden_5 = model.layers[5].output[0]           # stage 0 captures
    model.layers[50].output[0][:] = hidden_5 * 2   # stage 1 pulls hidden_5
```

Changes:
- [ ] Add yield type 2 to interleaver (park on RPC, service others)
- [ ] Implement `pull_variable(trace_id, var_name)` RPC
- [ ] Variable resolution: detect when a variable needs remote pull
- [ ] Error on cross-stage writes to earlier stages

### Phase 3: Generation + shared state

```python
# This works in phase 3:
with model.trace("Hello", max_tokens=5) as tracer:
    for step in tracer.iter[:]:
        h = model.layers[5].output[0]
        model.layers[50].output[0][:] = h
        logits.append(model.logits.output)
```

Changes:
- [ ] Verify per-step pull works (frame locals refresh each step)
- [ ] Shared saves across stages (list merge strategy)

### Phase 4: PP + TP

- [ ] Route pulls to matching TP rank on target PP stage
- [ ] Save collection: TP rank 0 per PP stage, then merge across PP
- [ ] Integration test: TP=2, PP=2

## Open Questions

1. **Variable resolution mechanism**: How exactly does stage 1's mediator discover that `hidden_5` needs to be pulled? Best candidate: extend globals grafting — when a variable isn't in local scope, the grafting mechanism tries remote ranks before raising NameError.

2. **Pull target determination**: When pulling `hidden_5`, how to know it's on stage 0? The variable was assigned from `model.layers[5].output` — layer 5 maps to stage 0 via PP config. But the mapping from variable name → module access → PP rank requires either static analysis or runtime tracking of which stage assigned each variable.

3. **Async RPC implementation**: What transport to use for pulls? `collective_rpc` is synchronous (all workers participate). Point-to-point RPC (e.g., Ray object refs, or a side channel) might be more appropriate for targeted pulls.
