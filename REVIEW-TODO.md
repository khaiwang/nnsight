# Review TODO — `ndif-integration` branch

Consolidated punch list from three parallel code-review passes (vLLM serve, HF serve, NDIF `worker_context`) plus user-found findings. Sorted by priority. For each item:

- **Where**: file:line references
- **What this code is**: the surrounding architecture and original intention
- **The issue**: what's broken / wrong
- **Structural fix**: a deep fix targeting the root cause, not a band-aid

---

## Disputed (skipped)

### NOT-A-BUG: `manager.py:188` calls `self._generation_step()` without batch_processor arg

User flagged that the inherited `transformers` signature is `_generation_step(self, batch_processor)`. Verified against `transformers==5.5.0` (the installed env): the actual signature is `_generation_step(self) -> None` (continuous_api.py:996), which reads `self.batch_processor` from instance state. The `_generation_step(self, model, logit_processor)` at line 485 of the same file is on the *different* class `ContinuousBatchProcessor`. The Manager's no-arg call is correct. **No action needed.**

---

## Critical — block external use

### C1. Pickle deserialization on both HTTP servers with no auth by default

**Where:**
- vLLM: `src/nnsight/modeling/vllm/serve/server.py:90-95`, `cli.py:32-34, 100-118`
- HF: `src/nnsight/modeling/hf_serve/api/server.py:97-103`, `api/cli.py:32, 60-62, 98-116`
- Custom unpickler: `src/nnsight/intervention/serialization.py` (`CustomCloudUnpickler`)

**What this code is:** The serve architecture is "client compiles a trace locally, ships the compiled `RequestModel` over HTTP, server runs it." `RequestModel.serialize()` produces pickled bytes containing the user's intervention function and tracer state. The server's `RequestModel.deserialize(body, persistent_objects, compress)` runs `pickle.Unpickler(...).load()` to reconstruct it. Pickle is the obvious transport because interventions can be arbitrary Python with closures, lambdas, etc. The CLI exposes `--api-key` as an OPTIONAL flag and defaults `--host` to `127.0.0.1`. Reasoning was "loopback means localhost-only, so safe." Auth middleware is only installed when `--api-key` is provided.

**The issue:** Pickle deserialization of attacker-controlled bytes is the textbook RCE primitive. On a shared multi-user GPU box (which this server will run on), `127.0.0.1` is shared across every logged-in user — any of them can POST arbitrary pickle bytes to your serve port and get RCE as your UID. Even on single-user boxes, browser CSRF / IDE plugins / containers all reach loopback. Even with `--api-key` set, the comparison is `key != expected_key` (timing-attack vulnerable).

**Structural fix:** Two layers, not one.

1. **Make auth a hard requirement.** `--api-key` becomes mandatory; `--allow-unauthenticated-localhost` flag must be explicitly passed to skip it (and prints a loud security warning at startup). Replace `key != expected_key` with `hmac.compare_digest`.

2. **Limit deserialization blast radius.** The current `CustomCloudUnpickler` extends `pickle.Unpickler` with a custom `persistent_load` but does NOT restrict `find_class` — any class importable on the server can be reconstructed. Override `find_class` to permit only nnsight types + tensors + standard containers + persistent_objects keys; anything else raises `pickle.UnpicklingError`. This shifts the threat surface from "RCE if auth fails" to "DoS if auth fails."

The two layers compose: layer 1 keeps honest users out, layer 2 limits what dishonest authenticated users (or auth bypass) can do. The band-aid alternative ("default-deny when host is non-loopback") is wrong because loopback ≠ trusted on shared boxes, and leaves the unpickler unrestricted regardless.

---

### C2. Both HTTP serve paths silently drop user-code exceptions

**Where:**
- HF drop site: `src/nnsight/modeling/hf_serve/api/server.py:133-139`
- vLLM drop site: `src/nnsight/modeling/vllm/serve/server.py:171-183`
- Client receiver (HF): `src/nnsight/intervention/backends/local_serve.py:100-136`
- Working comparison (local vLLM): `src/nnsight/modeling/vllm/vllm.py:434-462`

**What this code is:** The defer-by-default architecture (commit `7c90fe3` for HF, `75b8cbf` for vLLM) exists precisely so a single failing intervention doesn't crash the engine or kill co-batched siblings. User-code exceptions get stored on `mediator._deferred_exception` instead of escaping the hook. The server is then responsible for **surfacing** those exceptions back to each client — that's the entire point of deferring. The local vLLM trace path (`vllm.py:434-462`) does this correctly: extracts `__nnsight_exceptions__` from saves, filters `EarlyStopException`, reconstructs the original exception type, and re-raises with `[vLLM worker] {message}`. The user sees a real Python exception with the right type.

**The issue:** Both serve paths strip the error and return success.

- `api/server.py:136`: `if result and "__error__" not in result: all_saves.update(result)` — failing invokes' `__error__` payloads are EXCLUDED from the response. Other invokes' saves are included. HTTP 200 returned.
- `serve/server.py:177-178`: `saves, gen_output = result; all_saves.update(saves)` — `__nnsight_exceptions__` (vLLM) gets bundled into `all_saves` like a normal save. Client's `tracer.push(saves)` filters it out (it's not a frame variable name). Silent corruption.
- `local_serve.py:131-136`: client just returns `result.get("saves", {})`. No knowledge of `__error__` or `__nnsight_exceptions__` keys.

Net: NDIF sandbox failures look like silent success or missing saves. Defeats the entire point of deferring.

**Structural fix:** Make error surfacing a first-class part of the server↔client protocol, not a piece of metadata smuggled through the saves dict.

1. **Wire format changes.** Server response becomes a typed envelope: `{"saves": {...}, "errors": [{"req_id": ..., "type": ..., "message": ..., "traceback": ...}, ...]}`. Both server paths populate `errors` from `__error__`/`__nnsight_exceptions__`. Backwards-incompatible with old clients — version the endpoint (`/v1/nnsight/generate` → keep, but document protocol; or jump to `/v2/nnsight/generate`).

2. **Client raises on errors.** `local_serve.py:_send` checks `errors`; if non-empty, reconstructs the first real (non-`EarlyStopException`) error using the same logic as `vllm.py:447-462` and raises. Saves from non-failing invokes are still pushed before the raise (so partial successes are preserved — this matches local trace semantics where saves up to the error point survive).

3. **Single shared "surface deferred exceptions" helper.** Today the local vLLM path has the type-reconstruction logic inline at `vllm.py:447-462`. Extract to `intervention/serialization.py::raise_deferred_or_skip(deferred_dict)` and call from all three sites (local vLLM, vLLM serve client, HF serve client). Eliminates drift.

The band-aid would be "log the error server-side and return 500." That's worse — clients lose the exception type, and the contract becomes "errors may or may not be surfaced depending on which path you took."

---

### C3. `VanillaBatchServer` ignores generation kwargs — not behaviorally equivalent to `LanguageModel.generate()`

**Where:**
- `src/nnsight/modeling/hf_serve/vanilla_server.py:225` (only `max_new_tokens` carried)
- `vanilla_server.py:262` (only `max_new_tokens` in `gen_kwargs`)
- `vanilla_server.py:336-340` (EOS from model config, not request)
- `vanilla_server.py:594-616` (always argmax sampling)

**What this code is:** `VanillaBatchServer` is the NDIF default backend, marketed as "internal operations are identical to `model.generate()`" (per the module docstring at line 7-9). `build_entries` (line 203-269) constructs `VanillaRequest`s from a compiled trace's `batched_kwargs`. `_activate_request` (line 334-359) creates an `ActiveRequest` from a `VanillaRequest`. `_step` (line 456+) runs one forward pass and samples next tokens for all scheduled requests.

The original intent of "vanilla" is precisely behavioral equivalence to `model.generate()` — no paged attention, no prefix sharing, no exotic batching tricks; just standard HF inference with continuous batching layered on top. Users invoking `with model.trace("Hello", max_new_tokens=10, temperature=0.8, do_sample=True):` should get the same generation behavior they would from `model.generate(...)`.

**The issue:** Almost no generation settings actually flow through.

- `build_entries:225` does `max_new_tokens = batched_kwargs.pop("max_new_tokens", 20)` and ignores everything else. `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `pad_token_id`, custom `eos_token_id`, `stop_sequences`, `logits_processor` — all silently dropped.
- `_activate_request:336-340` reads EOS from `model._model.config.eos_token_id` at request-activation time, ignoring per-request EOS overrides.
- `_step:595` does `next_token = logits[i].argmax(dim=-1).item()` — always argmax, never sampling. So `temperature` and `top_p` are doubly-dead.

Result: a user who tests their intervention locally with `with model.trace("Hello", max_new_tokens=20, temperature=0.7, do_sample=True):` and then submits the same code via NDIF gets a deterministic argmax run. The HTTP and vanilla server paths produce different generations than `model.generate()` for the same kwargs. This is a silent behavioral divergence that will manifest as "my logits don't look right" without any visible error.

**Structural fix:** Make `VanillaBatchServer` consume HuggingFace's actual `GenerationConfig`, not a hardcoded subset.

1. **Per-request `GenerationConfig`.** `VanillaRequest` carries a `generation_config: GenerationConfig` (HF's class), not a `gen_kwargs: dict`. `build_entries` constructs it from `batched_kwargs` via `GenerationConfig.from_dict({...})` or `GenerationConfig.from_pretrained(...).update(**kwargs)`. EOS, max_new_tokens, sampling params, etc. all live on the config.

2. **Use HF's sampling primitives.** Replace the bespoke `argmax(dim=-1)` at `_step:595` with `LogitsProcessorList(...)(logits)` followed by `torch.multinomial(probs, 1)` when `do_sample=True`, falling back to argmax when `do_sample=False`. The `LogitsProcessorList` is built from `GenerationConfig` via HF's existing helper (`GenerationConfig._get_logits_processor` or similar). This gets you free `temperature`, `top_p`, `top_k`, `repetition_penalty`, etc.

3. **Per-request EOS.** `_activate_request` reads `req.generation_config.eos_token_id` first, falls back to model config. Same for `pad_token_id`.

4. **Stopping criteria.** Build `StoppingCriteriaList` from the config in the same way; check it at `_step` before the next-token-sample. Today the only stopping criteria are `num_generated >= max_new_tokens` and `next_token == eos_token_id`. HF's `MaxLengthCriteria`, `StopStringCriteria`, etc. should plug in here.

The band-aid is "add do_sample/temperature/top_p as explicit fields on `VanillaRequest`." That doesn't compose — every new HF generation kwarg requires a new field, and you'll always be behind upstream. Adopting `GenerationConfig` directly closes the gap permanently.

**Validation requirement:** This needs a regression test that passes the same prompt + kwargs through both `model.generate()` and `VanillaBatchServer`, then asserts generated tokens match (with `do_sample=False`) or distributions are equivalent (with `do_sample=True` + fixed seed).

---

### C4. vLLM serve `_setup_interleaver` race + dispatch TOCTOU

**Where:** `src/nnsight/modeling/vllm/serve/server.py:100-127`

**What this code is:** Each FastAPI `async def` handler that hits `/v1/nnsight/generate` calls `_setup_interleaver(fn, init_interleaver=False)` to compile the trace and extract mediators, then `_serialize_mediators(*args, mediators=tracer.mediators, **kwargs)` to pack them into vLLM's `extra_args`. The `init_interleaver=False` was added by commit `0bd5b80` to prevent the bg vLLM worker thread from racing with the handler on `Interleaver.current` (the bg-vs-handler race fix).

There's also a "just in case" dispatch at lines 111-113: `if not _model.dispatched: _model.dispatch()`. The CLI always passes `dispatch=True` at startup, but the server checks defensively.

**The issue:** Two FastAPI handlers running concurrently can both reach `_setup_interleaver` between awaits — the bg-thread fix doesn't address handler-vs-handler. They both mutate `tracer.mediators` (clear at line 122) and then `_serialize_mediators` reads it. If thread A's `clear()` runs between thread B's `_setup_interleaver` and `build_entries`, B's mediators are lost. Also: the dispatch check is a TOCTOU — if two requests hit before initial dispatch completes, both call `dispatch()`. Looking at `meta.py:82-95`, `dispatch()` has no idempotency guard; a second concurrent call would re-load the model.

**Structural fix:**

1. **`asyncio.Lock` around the compile-and-serialize block.** It's a fast operation (millisecond), so contention is fine. Wrap lines 109-127 in `async with self._compile_lock: ...`.

2. **Drop the "just in case" dispatch.** Make dispatch a startup invariant: if `_model.dispatched` is False at handler entry, return 503 "Engine not ready." Force CLI to pass `dispatch=True` (already does). Add a startup probe in `cli.py` that asserts `_model.dispatched` is True before `uvicorn.run`. This eliminates the TOCTOU surface entirely instead of trying to lock around it.

3. **Per-request `tracer` instance.** The current pattern reuses module-level `_model` (which is fine) but the tracer state is per-request. Verify that `_setup_interleaver(fn, init_interleaver=False)` creates a *new* tracer scoped to this request, not a shared one. If it shares, the lock from #1 isn't enough — you also need per-handler tracer isolation.

The band-aid is just adding the lock. The deeper fix removes the TOCTOU and ensures tracer state is per-request, so future async additions can't reintroduce the race.

---

### C5. HF vanilla `_generation_loop` catch-all + `_step` no-rollback

**Where:**
- Catch-all: `src/nnsight/modeling/hf_serve/vanilla_server.py:317-323`
- Mutation site: `vanilla_server.py:537-583`

**What this code is:** `_generation_loop` is the bg generation thread's main loop:
```python
while not self._stop.is_set():
    self._drain_queue()
    if not self._active and not self._pending:
        ...wait for work...
    try:
        scheduled = self._schedule()
        if scheduled:
            self._step(scheduled)
    except Exception as e:
        for req_id in list(self._active.keys()):
            self._finish_request(req_id, {"__error__": str(e)})
```

The catch-all exists because the bg thread MUST NOT die — if it does, every active and future request hangs forever. Pre-defer-by-default, this catch-all also handled user-code exceptions (which is what created the original error-isolation bug). After commit `7c90fe3`, user-code exceptions are deferred per-mediator and handled in `_step`'s per-request finalization. The catch-all should now ONLY fire for true infrastructure failures (CUDA OOM, cache shape mismatch in `_merge_caches`, etc.).

**The issue:** Two related problems.

1. **Catch-all still tanks innocent siblings.** A CUDA OOM during forward affects only the current step's batch, but the catch-all finalizes EVERY request in `_active`, including ones that just got admitted from `_pending` and haven't started any work. Worse: it doesn't reset `self._pending` either, so on the next loop those pending requests get re-admitted into a possibly-broken state.

2. **`_step` mutates a lot of shared state with no rollback.** Before the forward call (`model._model(...)` at line 551), `_step` writes:
   - `mediator.batch_group` for every mediator (via `helper.process_batch_groups`)
   - `model._interleaver.mediators = mediators` (replaced)
   - `model._interleaver.batcher.last_batch_group`, `batcher.needs_batching`
   - `model._interleaver.mediator_timeout`
   - `helper._batch_req_ids`, `helper._num_scheduled_tokens`
   - `Globals.enter()` (matched by `finally`)
   - `model._interleaver._raise_at_exit = False` (matched by `finally`)
   - Started mediator workers (via `Interleaver.__enter__`'s auto-start loop)

If `model._model(...)` raises, the `finally` block restores `_raise_at_exit` and exits Globals, but everything else leaks: `_interleaver.mediators` still references this step's mediators, `helper.mediators` still has the entries, started worker threads are stranded. The next step's `_schedule` sees polluted helper state and may double-process or fail.

**Structural fix:**

1. **Per-request scoping of `_step` failures.** Wrap `model._model(...)` in a tighter try/except inside `_step`. On exception, identify which requests are provably affected (the entire `scheduled` batch in the OOM case, just the failing item if you can determine it) and finalize only those with `__error__`. Don't touch the catch-all in `_generation_loop` — that becomes a true "should never fire" safety net.

2. **`_cleanup_step(scheduled, succeeded: bool)` helper.** Idempotently clears `helper.mediators` for the failing requests, calls `mediator.cancel()` on stranded workers, resets `_interleaver.mediators` and `helper._batch_req_ids` to a known-empty state. Called from the new try/except in `_step` AND from the catch-all in `_generation_loop` for the scheduled batch (whatever `_schedule` last returned).

3. **State ownership doc.** Add a comment block on `Interleaver` listing: "fields owned by bg generation thread (writes only): `mediators`, `current`, `batcher.last_batch_group`, `batcher.needs_batching`, `_raise_at_exit`, `mediator_timeout`. Anything else is concurrent-unsafe." This makes future contributions less likely to introduce new races.

4. **Consider per-step interleaver state.** Long-term: stop reusing the single `model._interleaver` across requests. Each `_step` could construct a transient `StepContext` holding the per-step mediator list, batch group, etc., and the interleaver becomes stateless. This is a larger refactor but eliminates the entire class of "shared state across steps" bugs.

The band-aid is "wrap the forward call in try/except and add `__error__` for the batch." That doesn't address the leaked helper state or the bg-loop's polluted-state replay.

---

### C6. Trace-shared variables can be lost on the vLLM serve path

**Where:**
- Collector: `src/nnsight/modeling/common/request_helper.py:357-378` (`collect_saves`)
- Server gather: `src/nnsight/modeling/vllm/serve/server.py:178`
- Trace ID assignment: `src/nnsight/modeling/vllm/vllm.py:389` (`_serialize_mediators`)

**What this code is:** A "shared" variable in nnsight is one declared at the trace scope and modified inside multiple invokes — e.g., `out_ids = [list() for _ in range(len(prompts))].save()` followed by per-invoke appends. The shared list is shared by IDENTITY across the invokes' worker frames; after the trace, the saved list contains the union of contributions. `request_helper.collect_saves` (line 357-378) implements this: trace-shared saves are collected only when ALL mediators of the trace finish AND `received_count == expected_count`. The trace_id at `vllm.py:389` is shared across all invokes; each invoke's mediator carries the same `trace_id`.

In serve mode, each invoke is a separate `engine.generate(...)` call with its own `request_id`. They go to `collect_nnsight` independently as they finish.

**The issue:** Under concurrent vLLM scheduling, invokes don't finish at the same tick. The first invoke completes, calls `collect_saves`, sees `pending_req_ids` not yet empty (other invokes still active), DOES NOT collect the shared list yet. Last invoke completes, sees `received_count == expected_count`, collects. So far so good.

But `serve/server.py:178` does `all_saves.update(saves)` per result. The shared list value from each invoke's `collect_saves` call is the SAME object (shared by identity), so this is technically idempotent. Where it breaks:

If invoke A's worker code mutated the list (`out_ids[0].append(...)`) but invoke B's worker code mutated it too (`out_ids[1].append(...)`), and they finalize on different ticks of `collect_nnsight`, the FIRST `all_saves.update(saves)` may include the list at a state where only A's mutations are visible. The LAST update overwrites with the list at full state. Net result is correct for shared-by-identity lists where every mutation is visible by reference, BUT: if the user's intervention does `out_ids[0] = some_new_list` (rebind, not mutate), only the LAST writer's binding survives.

The current `test_serve.py:test_shared_list_across_invokes` happens to pass because both invokes finish on the same tick (small prompts, GPT-2) and only checks `len(out_ids[0]) == 1`, not contents. Larger models or staggered finishes would expose the inconsistency.

**Structural fix:**

1. **Finalize all invokes of a trace together.** Server tracks pending invokes by `trace_id` (which is in the request's `extra_args`). When the LAST invoke of a trace finishes, server calls `collect_nnsight` ONCE with all `request_id`s of that trace. This guarantees `collect_saves` sees the complete picture. Requires per-trace bookkeeping in the server (a `_pending_traces: dict[trace_id, set[req_id]]`).

2. **Make the shared-save semantics explicit in the wire format.** Add a `__trace_shared__` flag (or equivalent) on saves that came from canonical_globals (versus per-invoke frame locals). Client merges by name with "later writes win for invoke-local saves; trace-shared saves merge by reference (which is identity-stable)." Today the distinction is implicit and only request_helper knows about it.

3. **Test coverage.** Add a test that mutates a shared list from two invokes with different finish times (e.g., different `max_new_tokens`), asserts both contributions present.

---

### C7. Hardcoded `num_tokens_map = {req_id: 1}` in HF vanilla `_step` — INVESTIGATED: NOT A BUG

**Original claim:** Vanilla hardcoded `num_tokens_map = 1` per request, and the review argued this was wrong for prefill steps because "the batcher computes mediator slice offsets as if every request contributed one token." Cited `mean_cos > 0` in `test_concurrent_results_nontrivially_correlated_with_sequential` as evidence.

**Why it's not a bug (empirically verified):**

1. **Vanilla's layout is ``[batch_size, max_input_len, hidden]`` — one row per request, regardless of prompt length.** The base ``Batcher`` narrows on dim 0 (per-row). ``mediator.batch_group = [row_idx, 1]`` is the correct slice descriptor because each request IS one row. Changing to ``item.num_tokens`` would break the narrow check (``acts.shape[0] == total_batch_size``) — ``total_batch_size`` would become the sum of per-request token counts (e.g. 11 for two prompts of 5+6 tokens), but ``acts.shape[0]`` is still ``batch_size=2``. Narrow would silently skip, and invokes would get un-narrowed full-batch tensors.

2. **vLLM and HF paged already use real token counts** (``scheduler_output.num_scheduled_tokens`` / ``cu_seq_lens`` respectively), because their packed ``[total_tokens, hidden]`` / ``[1, total_seq, hidden]`` layouts DO need per-request token offsets. The review doc conflated these layouts with vanilla's row-based layout.

3. **The integration test's ``mean_cos > 0`` weakness was misattributed.** Empirical finding:
   - ``max_new_tokens=1`` → save shape ``(1, 7, 50257)`` (prefill forward's full sequence)
   - ``max_new_tokens=20`` → save shape ``(1, 1, 50257)`` (last decode step overwrites the save)
   
   The ``(1, 1, vocab)`` observation is because ``.save()`` fires on every forward pass (prefill + N-1 decodes) and overwrites the stored value. Nothing to do with ``num_tokens_map``. This is standard nnsight save-on-generate semantics and matches local ``model.generate()`` behavior.

**Actions taken:**
- ``vanilla_server.py``: added an explanatory comment at the hardcoded ``num_tokens_map`` site so the next reviewer doesn't re-flag it.
- ``test_hf_serve_integration.py``: rewrote the docstring and the weak-assertion comment to attribute the looseness correctly (save-overwrite-across-decodes), not the phantom ``num_tokens_map`` bug.
- This section retained in REVIEW-TODO.md as documentation of the investigation.

---

## Important — fix before stable use

### I1. vLLM serve has no `mediator_timeout` set

**Where:** `src/nnsight/modeling/vllm/serve/cli.py` (no setter), `interleaver.py:139-144` (default `None`)

**What this code is:** `mediator_timeout` is a per-Interleaver setting that bounds how long the bg thread will wait for a mediator's worker to emit its first event. Default `None` means "wait forever," which is correct for local `model.trace()` (you want to debug a hung intervention with breakpoints, not have it killed by a timeout). For server contexts, the comment at interleaver.py:140-144 explicitly says servers MUST set a finite value because a hung user intervention wedges the shared forward thread.

**The issue:** HF vanilla CLI sets `mediator_timeout=30.0` (vanilla_server.py:138). vLLM CLI does NOT. So a malicious user can submit a trace with `time.sleep(99999)` and lock the vLLM forward thread forever, starving every other request.

**Structural fix:** vLLM `cli.py` adds `--mediator-timeout` (default 60s for production, configurable for debugging) and applies it to `model._interleaver.mediator_timeout` after `set_model(model)`. The TimeoutError surfaces via the same path as TODO C2's exception-surfacing fix.

### I2. Pickle deserialize exception messages echoed verbatim to client

**Where:** `vllm/serve/server.py:90-95`, `hf_serve/api/server.py:99-103`

**What this code is:** Both servers wrap `RequestModel.deserialize(...)` in try/except and on failure return `HTTPException(status_code=400, detail=f"Deserialization failed: {e}")`. Honest clients see useful errors; that's the intent.

**The issue:** The error message is interpolated into the HTTP response verbatim. A malicious client crafting unusual pickle payloads can probe for server internals (installed module names, file paths, class signatures) by intentionally triggering different deserialize errors and reading the response. Information leak.

**Structural fix:** Log the full exception server-side via `logger.exception(...)`, return a generic `400 Invalid request payload` to the client. Log includes a request-id so you can correlate the user-visible error to the server log entry. Same change in both server.py files (extract to a shared error helper while you're there).

### I3. HF `_register_mediator` cleanup contract is fragile — INVESTIGATED, DEFERRED

**Where:** `src/nnsight/modeling/common/request_helper.py:108-110, 380-403`

**What this code is:** The trace_context tracks pending requests via `pending_req_ids: set[req_id]` and `received_count: int`. `_register_mediator` increments `received_count` and adds to `pending_req_ids`. `collect_saves` discards from `pending_req_ids`. `cleanup_finished` deletes the trace_context when fully done.

**The issue (as filed):** `received_count` is only ever incremented, never decremented. The "fully done" check works only if EVERY registered mediator eventually reaches `collect_saves`. A future refactor that skips `collect_saves` on error paths would silently leak trace contexts forever (memory leak, not a crash).

**Empirical investigation:** Traced every registration and failure path. Findings:

| Path | Reaches `collect_saves`? | Why |
|---|---|---|
| OOM / shape mismatch / any error inside `_step` | Yes | C5's `_fail_scheduled` (commit `8f92bd8`) calls `helper.collect_saves` then `cleanup_finished` for the scheduled batch (`vanilla_server.py:685-691`) with a fallback that drops `helper.mediators` directly if cleanup itself raises. |
| vLLM `_start_mediator_now` raises after `_register_mediator` succeeds | No (latent) | Narrow case: requires `mediator.start()` to fail (rare — thread spawn). Even then, vLLM workers don't recover well from `_update_states` exceptions, so the worker likely dies and the process is restarted — memory freed via process exit. |
| `_activate_request` exception between register and append-to-`scheduled` | Effectively impossible | Only an arithmetic line and a dataclass init sit between them. |
| Server `stop()` with active requests | Process-bounded | `stop()` joins the bg thread; helper retains state. Next `start()` cycle inherits stale `_active` too, so they're consistent orphans. Memory freed on process exit. |
| vLLM scheduler preempt / abort | Yes (engine-driven) | Engine signals `finished_req_ids` via `collect_nnsight`, which calls `collect_saves`. |

**Decision:** Skip. No realistic real-world leak path under normal operation; the C5 commit already closed the OOM/forward-failure window. Adding `_drop_request` + contract doc speculatively creates code the test suite has to maintain without a corresponding present bug. If a future failure path is added that genuinely bypasses `_step`, the right time to introduce the helper is then — at that point the contract is no longer hypothetical.

### I4. HF vanilla path writes `unflatten` state but never calls `unflatten`

**Where:** `vanilla_server.py:545-546`, `request_helper.py:31-37` (comment), `request_helper.py:244-269` (`unflatten`)

**What this code is:** `unflatten()` re-assigns `mediator.batch_group` from token-level (offsets within a packed batch) to prompt-level (one row per request, post-sampling). It's needed by vLLM and HF paged because their post-forward state has one row per scheduled request. It reads `_batch_req_ids` and `_num_scheduled_tokens`, both set by the engine driver before forward.

**The issue:** Vanilla _step samples directly from `outputs.logits` at line 605 — never calls `unflatten`. But it still writes `helper._batch_req_ids` and `helper._num_scheduled_tokens` at line 545-546 for no reason. The comment at request_helper.py:31-37 lists "vanilla `_step`" as a writer, falsely implying `unflatten` is used in vanilla. Misleading.

**Structural fix:** Delete lines 545-546. Update the comment in request_helper.py to list only "vLLM `GPUModelRunner._update_states` and HF paged `_assign_batch_groups`." If you want defensive consistency (in case some future sampling hook calls `unflatten` on the vanilla path), keep them but add a comment "set defensively; vanilla path doesn't currently call unflatten but a future logits-hook on the sampling path may."

### I5. HF race-fix scope is necessary but not provably sufficient

**Where:** `vanilla_server.py:541-554`, `interleaver.py:initialize`

**What this code is:** Commit `0bd5b80` added `init_interleaver=False` to `_setup_interleaver` so the HTTP handler doesn't reset `Interleaver.current` mid-`Mediator.start()`. The bg thread also writes `mediator_timeout`, `_raise_at_exit`, and `mediators` on the shared interleaver every step.

**The issue:** Today only the bg thread writes those fields. But the architecture exposes the shared interleaver to other threads (handler, future async tasks). The race-fix closes the OBSERVED race; it doesn't enforce the invariant "bg thread is the sole writer." A future contributor adding a second handler that touches `_raise_at_exit` would silently reintroduce the race.

**Structural fix:** Either (a) add a comment block + assertion documenting "bg thread is sole writer of these fields" with debug-mode `assert threading.current_thread().name == 'vanilla-cb-server'` guards, or (b) move the per-step settings off `Interleaver` and onto a per-step `StepContext` object that lives only on the bg thread (this is the long-term right answer; combine with TODO C5's per-step-state refactor).

### I6. HF `__exit__` skip list missing `MediatorTimeout`

**Where:** `interleaver.py:480-499` (the `__exit__` scan)

**What this code is:** When `Interleaver.__exit__` scans mediators for deferred exceptions, it skips `(Cancelation, EarlyStopException, TimeoutError)` — control-flow signals that shouldn't be re-raised. `MediatorTimeout` (the framework type defined in interleaver.py:57-68) gets converted to `TimeoutError` by `__enter__`'s mediator-timeout handler before being stored on `_deferred_exception`.

**The issue:** Today the conversion always happens, so `MediatorTimeout` never reaches `_deferred_exception`. But if any future code path stores `MediatorTimeout` directly on `_deferred_exception` (e.g., a different timeout site), the skip list won't catch it and the local trace path would re-raise it — confusing because the user already saw a warning.

**Structural fix:** Add `MediatorTimeout` to the skip set as a defensive measure. One-line change. Costs nothing. Eliminates a category of future bugs.

### I7. HF `_finish_request` swallows cross-thread asyncio errors silently

**Where:** `vanilla_server.py:361-381`

**What this code is:** `_finish_request` is called from the bg thread to signal completion to whichever thread submitted the request. For sync callers (threading.Event), it does `signal.set()`. For async callers (asyncio.Future), it does `signal.get_loop().call_soon_threadsafe(signal.set_result, saves)` because Futures can only be set from their owning loop's thread.

**The issue:** `call_soon_threadsafe` raises `RuntimeError` if the loop is closed (e.g., handler was cancelled, client disconnected). `signal.set_result` inside the callback raises `InvalidStateError` if the future is already done. Both raise into the bg thread → caught by `_generation_loop`'s catch-all → tanks every other in-flight request. A single client disconnect kills the whole batch.

**Structural fix:** Wrap the `call_soon_threadsafe` call in `try/except RuntimeError: logger.warning(...)`. Inside the scheduled callback, wrap `signal.set_result(...)` in `try/except InvalidStateError: pass`. Both fail-soft: client gone, nothing to do, log and move on.

### I8. HF `_merge_caches` assumes 4D KV layout — REFRAMED, REPLACED BY I8'

**Original framing:** `_merge_caches` does `_, num_heads, _, head_dim = ref_layer.keys.shape` and the review claimed GQA / MQA / MLA / quantized caches produce non-4D shapes, causing cryptic ValueError on the unpack.

**Empirical investigation:** Read `transformers/cache_utils.py` directly. Findings:

- `DynamicLayer.keys` is contractually 4D `[batch, num_heads, seq, head_dim]` per the class docstring; only growth method is `torch.cat(..., dim=-2)`.
- `DynamicSlidingWindowLayer` and `QuantizedLayer` inherit `.keys` from `DynamicLayer` without changing the shape. `QuantizedLayer` keeps the quantized half in a separate `_quantized_keys` attribute; `.keys` itself stays 4D.
- The architectures the review pointed at (Mamba/RWKV/MLA-style) don't produce a non-4D `DynamicLayer`. They use a different cache class entirely. `LinearAttentionLayer` (Mamba/RWKV/Jamba SSM half) has no `.keys` attribute at all.

So the actual failure mode for unsupported models is **cache-class mismatch**, not cache-shape mismatch. A user pointing vanilla at a Mamba checkpoint sees the model's forward fail with an opaque AttributeError because vanilla forced a `DynamicCache` into a model that wanted a `LinearAttentionLayer`-based cache. The crash happens BEFORE `_merge_caches` ever runs — a dim guard there is defending against a state that doesn't occur on this path.

**Decision:** Replaced by I8' (cache-compatibility probe at server startup). See below.

### I8'. Vanilla cache-compatibility probe at server startup — FIXED

**Where:** `vanilla_server.py::VanillaBatchServer.start()` and new `_probe_cache_compatibility()` method.

**What this addresses:** Vanilla hardcodes `DynamicCache()` in `_activate_request`. Models with non-standard cache layouts (Mamba/RWKV via `LinearAttentionLayer`; T5/BART via `EncoderDecoderCache`; compile-targeted setups via `StaticCache`) crash deep in the model forward with cryptic errors that don't point at the actual cause.

**Fix:** `start()` runs a 1-token forward with a fresh `DynamicCache` against the wrapped HF model before launching the bg thread. On failure, raises `RuntimeError` whose message names the model class, the underlying probe error, and the three alternative backends (HF paged via `NNsightCBManager`, vLLM serve, local `model.generate()` workflow). Probe runs once per `VanillaBatchServer` instance, cached across stop/restart cycles.

**NDIF-side requirements (separate workstream, doc at `docs/NDIF-vanilla-cache-compat.md`):**

NDIF supports two backends: vanilla and generate. The probe gives a clean signal for which to use:

- Backend selection per model (binary): if `VanillaBatchServer` probe passes → vanilla, else → generate.
- Single-shot generate fallback backend: ~100 lines, wraps the existing local `model.generate()` workflow as a queue-driven actor. Required for architectures vanilla can't handle (Mamba/RWKV/encoder-decoder/etc.).

### I9. NDIF factory failures cause silent 30-second timeouts

**Where:** `interleaver.py:825-838` (`_worker_target`)

**What this code is:** The worker thread runs `with _worker_context(_intervention.__globals__): _intervention(*_args)`. The compiled intervention has its own try/except wrapper (from `invoker.py:57`) that catches user-code exceptions and converts them to `Events.EXCEPTION`. The `_worker_context(...)` call sits OUTSIDE that wrapper.

**The issue:** If the factory itself raises (e.g., NDIF's `Protector.__init__` fails because globals shape is unexpected, or `__enter__` blows up), the worker thread dies with an unhandled exception. `event_queue` is never put-to. Bg thread waits at `event_queue.wait(timeout=mediator_timeout)` (line 857). After 30 seconds (vanilla default), `MediatorTimeout` fires, attributed to "user code timeout" in logs — even though the bug was in the factory, not the user code.

**Structural fix:** Wrap the factory invocation and CM enter/exit in try/except inside `_worker_target`, calling `self.exception(exc)` (which puts `Events.EXCEPTION`) on failure. This surfaces factory bugs immediately as deferred exceptions, with the original traceback. Add a comment distinguishing factory failures from user-code failures.

### I10. NDIF multi-server / paged-path sandbox gap

**Where:** `vanilla_server.py:182` (`start()` overwrite), `manager.py:174-176` (no install)

**What this code is:** `VanillaBatchServer.start()` does `self.model._interleaver.worker_context = self.worker_context` unconditionally. The comment says this is intentional (pick up stop/restart cycles). `NNsightCBManager` (paged HF CB path) does NOT install `worker_context` anywhere.

**The issue:** Two `VanillaBatchServer`s on the same model overwrite each other's policy silently. If a deployment runs vanilla AND paged paths against the same model, paged is unsandboxed entirely. No error, no warning.

**Structural fix:** (a) On `VanillaBatchServer.start()`, if `self.model._interleaver.worker_context is not None and is not self.worker_context`, raise `RuntimeError("policy conflict: model already has a different worker_context installed")`. (b) `NNsightCBManager.__init__` accepts a `worker_context` kwarg and installs it the same way `VanillaBatchServer.start()` does. Either both paths support sandboxing or document the gap explicitly.

### I11. NDIF stale-policy window during stop/restart

**Where:** `interleaver.py:823` (capture-at-spawn pattern)

**What this code is:** `_worker_context = self.interleaver.worker_context` is captured per-worker at spawn time. Comment in commit `a324af7` explains this is intentional: the policy stays stable across the worker's lifetime even if the interleaver is later rebound.

**The issue:** Combined with `start()`'s unconditional overwrite, this creates an opaque semantic: server A spawns mediator M with A's policy captured; A stops, B starts and overwrites; M continues running with A's policy. Whether that's "correct" depends on intent — usually you want in-flight requests to finish under their original policy (current behavior is right). But if hot-reload of policy is a goal, current code can't deliver it.

**Structural fix:** Document the chosen semantics explicitly in the docstring: "policy is captured at trace submission time, not at execution; in-flight requests finish under their original policy; restart only affects newly-spawned workers." This is a docs change, not code.

### I12. NDIF `threading.Thread` sandbox bypass

**Where:** Architectural — `worker_context` only wraps the direct call

**What this code is:** TLS-keyed Protector: `_tls.active = self` is set on the worker thread by `__enter__`. Per-thread storage; child threads start with empty TLS.

**The issue:** User intervention code that does `threading.Thread(target=lambda: __import__('os'))` spawns a child thread with no `_tls.active` → no sandbox check → arbitrary import succeeds. This is a real bypass.

**Structural fix:** Multi-layer mitigation, NDIF policy:

1. Allowlist excludes `threading`, `_thread`, `concurrent.futures`, `asyncio.run_in_executor` — prevents user code from spawning new threads in the first place.
2. Sanity check at deserialization: scan the unpickled intervention bytecode for `LOAD_GLOBAL threading` / `LOAD_GLOBAL Thread` and reject. (Belt + suspenders; static check before dynamic check.)
3. Long-term: replace `threading.local()` with a `ContextVar`, which IS inherited by `asyncio` tasks (though still not by `threading.Thread`). For thread-spawn coverage you need to monkeypatch `threading.Thread.start` in the Protector __enter__ to inherit parent TLS — heavy but possible.

Document this gap in the `worker_context` docstring as a known limitation.

### I13. vLLM `LocalServeBackend` connection pool leak

**Where:** `src/nnsight/intervention/backends/local_serve.py:38, 72-82`

**What this code is:** `LocalServeBackend` creates an `httpx.Client(...)` per instance. The instance is created per-trace (vllm.py:467-470) and stored on `self._client`. A module-level `_pool = ThreadPoolExecutor(max_workers=16)` runs the non-blocking case.

**The issue:** Every `with model.trace(serve=...)` creates a new `httpx.Client` and never closes it. Stress test (`tests/serve_clients/client_10_stress.py:` 20 rapid-fire requests) creates 20 connection pools. They're garbage-collected eventually but each holds open sockets to the server until then.

**Structural fix:** Module-level singleton `_client = httpx.Client(...)` (httpx is thread-safe), reuse across all `LocalServeBackend` instances. Or attach to the `model` once: `model._serve_client = ...` lazily on first trace. Add a `User-Agent` header that identifies the client (helps server logs).

### I14. vLLM fire-and-forget non-blocking traces lose errors silently

**Where:** `local_serve.py:104-105`, `tracing/tracer.py:497-503`

**What this code is:** Non-blocking serve mode submits the request to a thread pool and returns a `Future` stored on `tracer._serve_future`. The user is expected to call `.collect()` to await.

**The issue:** If the user forgets `.collect()`, the future is never awaited. The HTTP request still runs (consuming engine resources), but if the response is an error, the executor logs it silently and the user sees nothing. Plus the engine continues processing the request — no cancellation.

**Structural fix:** Track outstanding non-blocking futures on the model: `model._pending_serves: list[(future, trace_info)]`. On `model.__del__` or via an explicit `model.flush_pending()` call, log any uncollected futures with their error state. Optionally: `future.add_done_callback(lambda f: log if f.exception() else None)` to surface immediately. Long-term: also support cancellation by sending an HTTP DELETE that the server propagates to vLLM.

### I15. `test_serve_async.py:36` aborts pytest collection on missing server

**Where:** `tests/test_serve_async.py:36`

**What this code is:** Module-level skip check: `if not httpx.get(f"{SERVE_URL}/health", timeout=5.0).status_code == 200: pytest.skip(...)`.

**The issue:** Operator precedence — `not x.status_code == 200` parses as `(not x.status_code) == 200`, which is `True == 200 → False`. Skip never fires. AND there's no try/except around the `httpx.get`, so a `httpx.ConnectError` propagates as an uncaught exception during pytest collection — aborts the whole pytest run, not just this file.

**Structural fix:** Use the working pattern from `test_serve.py:42-55` — wrap the probe in a function, try/except `httpx.ConnectError`, call `pytest.skip(allow_module_level=True)`. Fix the parens: `if httpx.get(...).status_code != 200:`.

### I16. vLLM intervention-gap test files break pytest collection

**Where:** `src/nnsight/modeling/vllm/intervention-gaps/test_*.py`

**What this code is:** 14 standalone scripts that take CLI args (`--backend`, `--vllm-gpu`, etc.) and emit JSON. Run via `run_all.py`. Not pytest tests.

**The issue:** Filename `test_*.py` will be globbed by pytest. They have no fixtures, no `def test_*`, parse `sys.argv`. `pytest tests/` from any rootdir that includes `src/` will try to collect them and fail/error.

**Structural fix:** Move directory to `tests/manual/intervention_gaps/` or `docs/intervention_gaps/`. Rename scripts `gap_*.py`. Add `norecursedirs = ["src/nnsight/modeling/vllm/intervention-gaps"]` in `pyproject.toml` as belt-and-suspenders. Documentation files (REPORT.md, VLLM_GUIDE.md) should not ship inside `src/` — they end up in the wheel.

### I17. Backward-batching fix is fragile, only tested for the pattern it was written for

**Where:** `src/nnsight/intervention/tracing/backwards.py::_get_batch_narrow_info`, `tests/test_backward_batching.py`

**What this code is:** Commit `823858b` fixes a bug where `tensor.grad` accessed via a batched narrow view (`output[0]` slicing the batch dim) returned the wrong gradient. The fix detects narrow views and remaps the gradient access.

**The issue:** The TODO inside `_get_batch_narrow_info` admits the fix breaks for `output[0][:, -1, :].grad` (secondary narrow on the slice) and for views-of-views. The test suite only exercises the exact pattern the fix was written for. Silent wrong gradients are the worst possible failure mode.

**Structural fix:** Either implement the module-level `register_full_backward_hook` approach mentioned in the second TODO (cleanly captures gradients at the module boundary regardless of how the user later slices), or add stricter validation in `_get_batch_narrow_info` that REJECTS unsupported view patterns with a clear error message. At minimum, add tests for `output[0][:, -1, :].grad` and `output[0].view(...).grad` and assert correctness or clear failure.

---

## Suggestions — defer-acceptable

### S1. Stray `print(...)` in `vanilla_server.py:468-476`
Currently sitting uncommitted in worktree as user's debug print. Move to `logger.debug(...)` before commit.

### S2. Tests don't actually verify concurrency
`test_concurrent_nonblocking` (test_serve.py:291) doesn't measure overlap. `test_concurrent_faster_than_sequential` (test_serve_async.py:54) uses identical prompts; vLLM's prefix cache wins without true concurrency. Use distinct prompts of varied lengths and `time.perf_counter()` snapshots.

### S3. Client examples in `tests/serve_clients/` should be in `examples/`
Per their own README, "10 standalone client scripts for testing nnsight-serve manually." User-facing examples, not pytest tests. Move to `examples/serve_clients/`.

### S4. `_register_mediator` discard-via-`pending_req_ids` semantics fragile
Today the discard happens during `collect_saves`. If a future change splits these (e.g., skipping `collect_saves` on error to save time), the trace context will leak. Combine with TODO I3's `_drop_request` helper.

### S5. `_finish_request` `signal.done()` race
`if not signal.done(): signal.get_loop().call_soon_threadsafe(signal.set_result, ...)` — between the check and the set, another path could complete the future. Use `try/except InvalidStateError: pass` inside the callback (this overlaps with TODO I7's fix).

### S6. `submit`/`submit_async` TOCTOU on `_result_signals`
Two callers submitting with the same `req_id` (caller-controlled) — second `_result_signals[...] = ...` clobbers first, orphans first caller's signal. Use `setdefault` and reject duplicates.

### S7. `VanillaBatchServer._layer_devices_cached` never invalidated
Stale if model is re-dispatched (e.g., manual `accelerate` shuffle). One-line warning comment, or a reset hook.

### S8. `_create_batch_processor` (manager.py:131-178) reimplements base-class logic
Manually constructs `PagedAttentionCache` + scheduler instead of calling `super()._create_batch_processor()` and swapping the processor. Will diverge silently if HF changes init.

### S9. Unused `partial` import in `batching.py:11`
Trivial cleanup.

### S10. `cu_seq_lens_q` read via `.item()` per request per step
`manager.py:233-236` does two `.item()` calls per scheduled request. Single `.tolist()` upfront is cleaner.

### S11. NDIF: `__import__` swap restoration not robust to interpreter signals
Test at `test_hf_serve.py:1490, 1535` modifies `builtins.__import__` and restores in finally. Robust to normal exceptions; not robust to SIGINT. Use `unittest.mock.patch.object(builtins, "__import__", dispatching_import)` for context-manager-based restore.

### S12. NDIF: `__test_allowlist__`-via-frame-locals is undocumented contract
Test relies on `backends/base.py:85`'s `{**frame.f_globals, **frame.f_locals}` fold. Document this on `worker_context`'s docstring as a public contract, OR add a separate `worker_context` invocation arg for per-request state.

### S13. NDIF: exception-safety test only checks `__exit__` fired, not that it saw the exception
`test_context_exit_runs_even_on_intervention_exception` — assert `exits[0] is not None` to confirm `exc_type` was non-None.

### S14. NDIF: `if _worker_context is None` branch could use `contextlib.nullcontext`
Style only. Current branch is more obvious; `nullcontext()` allocates per-call. Leave as-is unless someone measures otherwise.

### S15. NDIF: docstrings need usage example
`Interleaver.worker_context` and `VanillaBatchServer(worker_context=...)` — add a 4-line example pointing at `tests/test_hf_serve.py::TestWorkerContext` as the canonical reference.

---

## Enhancements — separate workstreams

### V1. Switch HF vanilla forward layout from padded to packed

**Where:** `vanilla_server.py:_step` (entire batch construction), `request_helper.py` (`process_batch_groups` consumers), `_merge_caches`/`_get_layer_devices` (KV splicing).

**Motivation:** Mixed-batch throughput. Current vanilla lays the forward batch out as `[batch_size, max_input_len, hidden]` with left-padding. When the schedule mixes prefill and decode (the steady-state case in continuous batching), each decode row wastes `max_input_len - 1` slots on padding and each shorter-prefill row wastes `max_input_len - prompt_len` slots. A `[5 decodes + 1 prefill of 200 tokens]` step builds a `[6, 200]` tensor — 1200 slots, only 205 useful.

A packed layout (`[1, total_q, hidden]` with `cu_seq_lens` segment markers and a 4D block-diagonal attention mask) eliminates this padding. The same step becomes `[1, 205]` — about 6× fewer FLOPs for identical useful work in that example. The exact win scales with the decode/prefill mix ratio.

**Why it doesn't already work this way:** The original vanilla design promised "internal operations are identical to `model.generate()`." `model.generate()` uses padded batching, so vanilla mirrored it. C3 (commit `e3996a1`) already widened the gap (continuous batching, multi-EOS, GenerationConfig delegation); packing widens it further but in the same direction. Numerical fidelity is preserved either way — transformers' attention math is bit-equivalent under a correctly-constructed block-diagonal mask, so per-token logits match `model.generate()` exactly.

**Shape of the change:**

| Subsystem | Current (padded) | Packed |
|---|---|---|
| `input_ids` | `[batch, max_input_len]`, left-padded | `[1, total_q]`, segments concatenated |
| `position_ids` | `[batch, max_input_len]`, per-row absolute | `[1, total_q]`, restart-from-cache-len per segment |
| `attention_mask` | 2D `[batch, total_len]` | 4D `[1, 1, total_q, total_kv]`, block-diagonal |
| KV cache | Per-request `DynamicCache`, dim-0 stacked in `_merge_caches` | Per-request `DynamicCache`, but spliced along seq dim from a packed forward result |
| Sampling | `outputs.logits[:, -1]` per row | `outputs.logits[0, cu_seq_lens_q[i+1] - 1]` per request |
| Mediator `batch_group` | `[row_idx, 1]` throughout (no transition) | Token-level during forward; `unflatten()` rewrites to `[row_idx, 1]` for the post-sampling logits accessor |

This is essentially "HF paged minus paged attention." Vanilla's value prop becomes: continuous-batched packed forward for any HF model, no paged-kernel dependency.

**Cost:** ~300–600 lines across `vanilla_server.py`; smaller updates in `request_helper.py` and the cache utilities. Parity test suite needs rework — every existing `test_vanilla_parity.py` greedy test should still pass bit-for-bit, plus new tests should verify mixed-batch throughput (timing-based) and logits-equivalence between padded-mode and packed-mode runs on the same prompts.

**Sequencing:** Treat as its own commit series, not folded into the current bug-fix branch. Suggested split:

1. **Scheduler + input build:** packed `input_ids`/`position_ids`/4D attention mask; KV splicing scaffolding; vanilla-only switch (no behavioral change yet because `process_batch_groups` still produces token-level batch_groups).
2. **Mediator unflatten:** vanilla calls `unflatten()` post-forward (mirroring vLLM); request_helper comment updated.
3. **Sampling routing:** logits indexed via `cu_seq_lens` for next-token sampling.
4. **Parity tests:** end-to-end greedy/sampling parity vs `model.generate()` and vs the prior padded vanilla, plus throughput micro-benchmark for mixed batches.

**Pre-requisites already in place:** I8 (cache layout dim guard) catches non-4D KV before the splicing code path; if I8 ships first, V1's KV splicing has a clear contract.

**Decision:** Captured here as a future workstream. Not in scope for the current Cat A/B/C/D review-fix branch.
