# Returning saved values from a vLLM server

A trace's saved values are produced in the vLLM worker process and read by a client
that is usually in another process, often on another machine. This note records what
that path does today, what it costs the server, which part of it has to happen while
the model is running, and a design that moves the rest off the engine's step loop.
It covers nnsight's vLLM integration only; NDIF's result path is described for
comparison and is not changed here.

## The path today

**Collection runs inside the engine's step.** `NNsightLLMEngine.step`
(`modeling/vllm/engines/engine.py:109`):

```python
outputs = super().step()
by_id = {output.request_id: output for output in outputs if output.finished}
if not by_id:
    return outputs
collected = merge_collected(
    self.engine_core.collective_rpc(
        "collect_nnsight", args=(finished, finished, pickle.dumps(by_id))))
```

Any step in which a request finishes issues a blocking call to every worker before the
next step starts. No forward runs while it is in flight, for any request in the engine.

**What that call does with one saved tensor, under `nnsight-vllm-serve`:**

| step | where it runs |
|---|---|
| `pickle.dumps(collected)` (`GPUModelRunner.py:849`); the tensor is on the GPU, so this copies it to pageable host memory and then into the pickle bytes | worker, inside the step |
| vLLM's reply queue pickles the returned `bytes` again and sends it | worker to engine core, inside the step |
| `pickle.loads(payload)` in `merge_collected` (`engines/engine.py:40`), which restores the tensor to `cuda:0` | engine, inside the step |
| `torch.save` of the saves in `_payload` (`serve/server.py:46`), copying the tensor to host again | HTTP request handler |
| the response body, read whole, then `torch.load(..., map_location="cpu")` (`serve/backend.py:63`) | client |

The payload crosses PCIe three times and is copied in host memory at least four times,
and the first three rows are on the loop every other request is waiting on.

**NDIF, for comparison.** The model actor runs `execute` on a thread
(`asyncio.to_thread`) and then calls `post` directly on its event loop. `post` runs
`torch.save` into a `BytesIO`, optionally zstd, then `upload_fileobj` to an
S3-compatible store (MinIO in NDIF's compose file), and sends the client a presigned
URL (`generate_presigned_url`, two hours). The client streams a GET of that URL straight
from the store (`intervention/backends/remote.py:188`). Neither the API server nor the
model actor is on the read path, which is the property this design borrows. Nothing in
NDIF deletes stored results; the URL expires and the object stays.

## What it costs

Measured on one idle A100 80GB with `Qwen/Qwen2.5-7B-Instruct` in bfloat16, nnsight
built from the `pp-push` branch, whose collection path is the same as `dev`'s in every
respect above. Payload: one 272 MB float32 tensor unless stated.

**Each stage, timed inside the worker through `collective_rpc`:**

| stage | ms |
|---|---|
| device to pageable host (`t.cpu()`) | 179 to 255 |
| device to pinned host (`pinned.copy_(t)`) | 21.7 |
| `pickle.dumps` of the host tensor | 346 |
| `pickle.loads` | 344 |
| whole round trip, engine core in the client's process | 1,103 |
| whole round trip, engine core in its own process (how a server runs) | 1,512 |

**Effect on other requests.** Nine requests in one trace: eight decode 64 tokens and
save nothing, one finishes on its first step and saves a tensor.

| size saved by the one request | wall time |
|---|---|
| nothing | 1,230 ms |
| 68 MB | 1,446 ms |
| 272 MB | 2,011 ms |

One request's 272 MB adds 781 ms to work belonging to eight requests that saved
nothing. This is engine time, so it lowers a server's throughput, not only the tracing
user's latency.

**Where the value arrives.** A saved CUDA tensor comes back to the client on `cuda:0`
in both process layouts, because `pickle` preserves a CUDA tensor's device.

**Compression, when a request asks for it** (NDIF's `stream_writer` path, zstd level 3,
a real layer-14 output at 512 tokens repeated to 269 MB):

| payload | after compression | time |
|---|---|---|
| activation, bfloat16 | 78.1% | 786 ms |
| activation, float32 | 46.0% | 2,536 ms |

The float32 row compresses by half because the model computes in bfloat16 and every
upcast value carries sixteen zero bits; a trace that writes `.float()` doubles its
payload on the server. Single-threaded zstd is the default; `threads=-1` took 1,395 ms
against 2,890 ms for the same output on a 48-core host.

## What has to happen while the model runs

A read of a block's output is a view into the tensor that holds every token of the
step. vLLM's next decoder layer calls `fused_add_rms_norm`, which writes into that
tensor in place, microseconds later in the same forward. Saving
`model.model.layers[14].output[0]` without a clone on Qwen2.5-7B returned a tensor at
cosine 0.236 (max absolute difference 31.7) from the value the block read; with
`.clone()`, or with `NNSIGHT_VLLM_CLONE_READS=1`, the two are identical. This is the rule
in `docs/models/vllm.md` ("`.clone()` makes a read a read").

So one copy is tied to the forward, and it has to happen at the line that reads the
value, not at the end of the step. A device-to-device clone of 272 MB took 0.4 ms.
Nothing after that has an ordering requirement against the model.

## Design

1. **At the read:** the value is cloned, as it already must be to be correct.
2. **When the request finishes:** the worker issues an async copy of each saved
   tensor into pinned host memory on a side stream and hands the host buffers to a
   sender thread. `collect_nnsight` returns descriptors (name, dtype, shape, where the
   bytes are), so what crosses the engine is proportional to the number of saved
   values, not their size, and `step` returns without waiting for any payload.
3. **The sender thread** writes the bytes to a sink and marks the descriptor ready.
4. **The client** fetches the bytes by handle and rebuilds the tensors on CPU.

The sink is a choice per deployment, with the same sender in front of it:

| sink | suits | cost |
|---|---|---|
| stream to a connected client | a blocking request whose client stays attached | one network transfer; a slow reader holds server memory |
| file in `/dev/shm`, served by the server's own HTTP route | `nnsight-vllm-serve` on one machine | no extra service; bounded by that machine |
| S3-compatible object store | clients that disconnect, non-blocking jobs, multi-node | two network transfers, a deletion policy |

For `nnsight-vllm-serve` the file sink mirrors NDIF's read without a separate store:
the handle is `GET /v1/nnsight/results/<token>` with an unguessable token in place of
the presigned signature; the route streams the file and unlinks it after the last
byte, and a timed sweep removes handles nobody fetches. `ServeBackend._send` then uses
the same streaming download NDIF's client uses instead of loading a whole response
body, so both remote paths share one client.

**Wire format.** Descriptors plus raw buffers, rebuilt with `torch.frombuffer`, instead
of one pickle of the tensors. vLLM's reply queue already carries this: `MessageQueue.enqueue`
pickles with protocol 5 and a `buffer_callback` that sends any buffer of 1 MiB or more
out of band with `send_multipart(..., copy=False)`, while a torch tensor pickled
directly produces no out-of-band buffers (checked: an 8 MB tensor pickles to 8 MB
in-band; the same bytes wrapped in `pickle.PickleBuffer` pickle to 45 bytes plus one
8 MB buffer). Prior art: `29a079c3` on branch `vllm-save-transport` (pre-0.8 base,
173 ms to 80 ms per 30 MB), and the cross-stage envelope in `pp_transport.py` on
`pp-push`.

Values come back on CPU in every sink, since what crosses is host bytes.

## Steps

1. **The serve process writes the result from a thread** and the handler returns a
   handle; the client streams it. Values still reach the serve process through the
   engine, but `_payload` leaves the request handler. Contained to `modeling/vllm/serve/`.
2. **The worker writes the result itself**, and `collect_nnsight` returns descriptors.
   This takes the payload off the step loop, which is where the 781 ms above comes from.
3. **No collection call for a finished request with nothing to collect:** no traced
   worker and no registered block installed.

Not in scope: NDIF's `post`, and an engine core running in the client's process,
which a server does not use.

## Open decisions

- **Where the offline API resolves.** `model.trace()` on a local engine returns
  materialized tensors today. Resolving the descriptors before `trace()` returns keeps
  that; handing every caller a handle changes the local API.
- **Whether a request's response waits for its write.** Waiting keeps a write failure
  attributable to its request at the cost of that request's latency only; the step
  loop does not wait either way. Not waiting moves write failures to fetch time.
- **Retention.** Delete on read plus a time limit for the file sink; the object-store
  sink needs a bucket policy, which NDIF does not have.
- **The bound on outstanding host buffers,** and what happens at the bound: blocking
  the collection is today's behavior, so it is the worst case rather than a regression.
- **Multi-node.** `/dev/shm` belongs to one machine. A worker on another node cannot
  write into the serve node's directory, so step 2 across nodes needs a shared
  filesystem or the object-store sink.
