# NNSight-Serve -- Serving Interpretability Requests With A Standalone vLLM Engine
> What's it: nnsight-serve is a FastAPI server that owns the GPU and a single dispatched vLLM engine, so any client can do `model.trace(..., serve=url)` from anywhere without dispatching the model locally.
## Preliminaries 
### The User-facing API
Users can use the serve mode almost the same as local mode:
```python
model = VLLM("Qwen/Qwen3-30B-A3B")  # meta model, no GPU on the client

with model.trace("The Eiffel Tower is in", serve="http://localhost:6677"):
    hidden = model.model.layers[24].output[0].save()
    logits = model.logits.output.save()

print(model.tokenizer.decode(logits.argmax(dim=-1)))  # Paris
```
The only new keyword is serve=url. Everything else (.save(), the
with block, model.layers[i].output[0], intervention syntax, multi-invoke)
is unchanged. That equivalence is the entire user-facing contract.

See src/nnsight/modeling/vllm/serve/README.md:55-83 for blocking + non-blocking examples.
### 3-Tier Intervention Supports:
* Pure local vLLM: Every user dispatches their own engine every time they run requests
* NDIF: a remote server hosted by our NDIF team, it assumes a cluster and a job queue, more complex than a simgle model instance deployment. [TODO: polish this]
* *NNSight-Serve*: A running nnsight server, users can send request to the server without paying for a startup cost. It's lighter than NDIF by having only one running deployment. [TODO: polish this]

## Server Side
### The entry point: `cli.py`
The same usage as vllm serve:
```shell
nnsight-serve Qwen/Qwen3-30B-A3B --port 6677 --tensor-parallel-size 4
```
Some deliberate decisions we have for now:
* The server binds to `127.0.0.1` by default. It deserializes pickled Python code from the client, which can be dangerous on an open port. Bind it to open network by explicitly pass `--host 0.0.0.0`. > We are applying sandbox and authentication to the server side to protect the server.
* Optional API key (`_add_api_key_middleware`): minimal middleware that checks the `ndif-api-key` header. Reuses the same header name as NDIF so the client side can be shared.

### The FastAPI Server: `server.py`

The generate flow of nnsight-serve:
1. Read body bytes, decompress if `nnsight-compress: True`, deserialize via `RequestModel.deserialize`.
2. Compile the trace into mediators.
3. For each invoke: spawn an `asyncio.Task` that calls `engine.generate(...)` and then `engine.collective_rpc("collect_nnsight", ...)` to pull saves back from the worker.
4. `asyncio.gather` all invokes, merge saves, `torch.save` them into the response body.

## Client Side
### LocalServeBackend
It is the client side backend, which supports two modes:
##### Blocking
```python
saves = self._send(data, compress)
tracer.push(saves)
```
POST, wait for response, and push saves into the caller's frame using nnsights' normal frame-injection path. UX is identical to local execution.

##### Non-blocking
```python
future = _pool.submit(self._send, data, compress)
tracer._serve_future = future
```

It's backed by a shared `ThreadPoolExecutor` and maintain the `Future` on the tracer. *It doesn't keep the frame locally*. By the time the response arrives the caller's frame is gone. Users need to call tracer.collect() to get a dict back.

### ServeInterleaverTracer
It inherits the RemoteInterleaverTracer to implement serve-specific states.


## Packaging
pyproject.toml:
```toml
serve = [
    "nnsight[vllm]",
    "fastapi>=0.100",
    "uvicorn[standard]>=0.24",
]

[project.scripts]
nnsight-serve = "nnsight.modeling.vllm.serve.cli:main"
```

`fastapi` and `uvicorn` are not in the base install, so users who never serve don't carry the deps.
