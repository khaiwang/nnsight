# nnsight-serve: Lightweight single-model server with vLLM backend

## Summary

Adds `nnsight-serve` — a persistent single-model server backed by vLLM that accepts nnsight intervention requests over HTTP. vLLM does all the heavy lifting (continuous batching, paged KV cache, request scheduling); nnsight injects intervention hooks on top. Reuses NDIF's client-server protocol so the client side just works.

Users who only need one model get a persistent server with intervention support, no vLLM restart per request, and none of NDIF's cluster management complexity.

**Client usage:**
```python
model = VLLM("Qwen/Qwen3-30B-A3B")  # meta model, no GPU needed

# Blocking (default) — same UX as local execution
with model.trace("The Eiffel Tower is in", serve="http://localhost:6677"):
    logits = model.logits.output.save()
print(logits.argmax(dim=-1))

# Non-blocking — concurrent requests, 3x+ speedup
with model.trace("prompt1", serve=url, blocking=False) as t1:
    out1 = model.logits.output.save()
with model.trace("prompt2", serve=url, blocking=False) as t2:
    out2 = model.logits.output.save()
saves1 = t1.collect()  # blocks until response
saves2 = t2.collect()
```

**Server:**
```bash
nnsight-serve Qwen/Qwen3-30B-A3B --port 6677 --gpu-memory-utilization 0.8
```

## What's included

### Server (`src/nnsight/modeling/vllm/serve/`)
- FastAPI app with `/v1/nnsight/generate` endpoint (binary transport via torch.save)
- CLI entry point: `nnsight-serve <model> [--host] [--port] [vllm args...]`
- Structured request/response logging

### Client (`src/nnsight/intervention/backends/local_serve.py`)
- `LocalServeBackend` — serializes traces, POSTs to server, pushes saves back
- Blocking mode: identical UX to local execution (saves pushed into caller's frame)
- Non-blocking mode: fires HTTP in background thread, `tracer.collect()` returns saves dict

### Integration (`src/nnsight/modeling/vllm/vllm.py`)
- `VLLM.trace()` intercepts `serve=` and `blocking=` kwargs
- `InterleavingTracer.collect()` method for non-blocking result retrieval

### Robustness (merged from `vllm-intervention-gaps`)
- Deferred exception handling prevents intervention errors from killing vLLM's engine
- Bad user code surfaces as clean errors; engine stays alive for subsequent requests

### pyproject.toml
- Added `serve` optional extra (`nnsight[serve]` = vllm + fastapi + uvicorn)
- Added `nnsight-serve` console script entry point
- Dropped stale `triton==3.5.0` pin (torch manages its own triton dependency)

### Tests
- `tests/test_serve.py` — 17 tests: basic inference, interventions, batching, cross-invoke state, token inputs, non-blocking, numerical match vs local
- `tests/test_serve_async.py` — 8 tests: timing overlap (3.1x speedup verified), result isolation with same variable names, multi-process clients, error handling
- `tests/serve_clients/` — 10 standalone scripts for manual testing with Qwen3-30B-A3B (basic logits, multi-layer capture, interventions, multi-invoke, shared lists, non-blocking concurrency, activation patching, attention outputs, MoE expert outputs, 20-request stress test)
- All tests include `_assert_not_dispatched()` to verify requests actually go to the server
- Server reachability guard — tests skip cleanly when no server is running

## Key design decisions

- **vLLM only** — no transformers serve path. Transformers 5.3 has `ContinuousBatchingManager` but integrating it is a separate effort.
- **Non-blocking returns saves as a dict** from `.collect()`, not injected into the caller's frame. This is a fundamental limitation: the frame has moved past the `with` block by the time the response arrives.
- **Cross-trace tensor references crash** — passing a saved tensor from one serve trace into another is not supported (the tensor doesn't exist on the server). With the deferred exception handling, this produces a clean error instead of killing the engine.

## Test plan

- [x] 17/17 `test_serve.py` pass against live server
- [x] 8/8 `test_serve_async.py` pass
- [x] 10/10 client scripts verified on both ndif-dev and fresh env
- [x] 18/18 `test_tiny.py` pass on fresh env (no regressions)
- [x] `nnsight-serve` CLI entry point works on fresh `pip install -e ".[serve]"`
- [x] Server logs confirm requests go through HTTP (not local execution)
- [x] Non-blocking timing: 4 concurrent requests in 0.54s vs 1.71s sequential (3.1x speedup)

🤖 Generated with [Claude Code](https://claude.com/claude-code)