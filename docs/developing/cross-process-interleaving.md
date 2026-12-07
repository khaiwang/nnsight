# Moving cross-process interleaving from NDIF into nnsight

Status: proposal, 2026-11-21. Nothing in this worktree implements it yet.

Update 2026-11-22: ndif `dev` moved to `e39625c3` after this was written, and the
inventory below describes `92e08fb3`. Two merged pull requests change it:

- ndif #370 writes a read's in-place edits into the host's own tensors
  (`controls.write_back`). The in-place edit problem under "Evidence" is fixed
  upstream, and the ndif branch `fix/sandbox-inplace-writeback` is superseded.
- ndif #373 splits the sandbox into `protocol.py`, `messages.py`, `link.py`,
  `driver.py`, `controls.py`, `worker.py`, `adapters.py`, `meta.py`, `execute.py`.
  `adapters.install()` replaces the import-time patches. Its description lists
  "the nnsight side" as not done: the replacements in `adapters.py` could delegate
  to the interleaver once nnsight changes. Redo the inventory against that layout
  before step 1.

## Goal

nnsight owns the protocol that runs a trace's intervention code in one process
and the model's forward in another. NDIF starts the worker process, locks it
down, hands nnsight a connection, and decides which requests take that path.

Today NDIF contains the protocol. Every nnsight behavior that crosses the
process boundary is implemented a second time there, and the two
implementations drift.

## What exists today

All of it is in `ndif/src/ndif/services/ray/sandbox/` (ndif `dev`, commit
`92e08fb3`). Line counts are from that commit.

| File | Lines | Contents |
|---|---|---|
| `protocol.py` | 405 | Framing (`send_frame`, `recv_frame`), codec (`encode`, `decode`, `pack`, `unpack`, all through `torch.save`/`torch.load`), `Channel`, `Fanout` (one runner driving several tensor-parallel ranks), and the message catalog in the module docstring. |
| `nns.py` | 710 | Runner side. `IPCInterleaver(Interleaver)` with `pump`, `writeback`, `throw`; `IPCEnvoy(Envoy)`; `IPCCloudUnpickler`; `IPCSource`; `ipc_cache`; `run` (deserialize the request and execute it). |
| `driver.py` | 688 | Host side. `MediatorProxy(Mediator)`, one per worker, with `adopt`, `settle_control`, `release`, `switch`; `ShippingCache(Cache)`; `SandboxDriver` with `pump`, `interleave`, `barrier_arrival`, `install_source`, `serve_recursive_source`, `run_module`, `check_dangling`. |
| `host.py` | 292 | `spawn`, `Sandbox`, `Pool`, `Connection`, `FollowerConnection`, the environment a runner inherits. |
| `runner.py` | 212 | The runner process entry point: binds a Unix socket, serves one request per connection, forwards stdout. Its docstring states that the process is not hardened (no namespaces, seccomp, rlimits, or filesystem jail). |
| `model.py` | 237 | `SandboxHost`, `SandboxModelDeployment`, `SandboxModelActor`: the Ray actor that sends trusted requests in-process and untrusted ones to a runner. |

The first three files, 1,803 lines, are nnsight semantics. They import
these nnsight internals: `Interleaver`, `Mediator`, `Event`, `Pending`, `Envoy`,
`SourceEnvoy`, `SourceNotAvailable`, `Batcher`, `Barrier`, `Cache`,
`InterleavingTracer`, `CustomCloudUnpickler`, `Remotable`, `block_scope`.

The runner side also replaces nnsight attributes at import time
(`nns.py`):

| Patched | Replacement | Reason |
|---|---|---|
| `Mediator.event` | `ipc_event` | a worker's park is sent to the host with its `tracer.iter` pin, the host resolves the occurrence |
| `Barrier.__call__` | `ipc_barrier` | every barrier arrival is sent to the host, which counts and releases the round |
| `Envoy.source`, `SourceEnvoy.source` | `ipc_module_source`, `ipc_recursive_source` | the runner has a model without weights, so the host instruments the forward and describes it |
| `InterleavingTracer.cache` | `ipc_cache` | the host observes and ships cache hits |
| `torch.Tensor.backward`, `torch.autograd.backward`, `torch.autograd.grad` | `refusal()` | untrusted requests have no graph in the runner |

Other NDIF code that depends on the sandbox directory:

- `ray/tp/shard.py` imports `SandboxDriver` and `FollowerConnection`; each
  tensor-parallel rank runs a driver for the same runner (`protocol.Fanout`).
- `ray/tp/model.py` imports `SandboxHost`; `ray/tp/common.py` imports `Channel`.
- Tests: eight `tests/test_sandbox_*.py` files, 1,474 lines. Seven of them need
  no server and no Ray: they load gpt2 on CPU, spawn a runner over a Unix socket,
  drive it with `SandboxDriver`, and compare against the in-process run
  (`run_sandboxed` in `tests/test_sandbox_iter_pins.py`). `test_sandbox_conformance.py`
  needs a running server.
- Docs: `sandbox/ARCHITECTURE.md` (373 lines) and
  `docs/developing/sandbox-internals.md` (426 lines).

## Evidence that the split costs something

- The commit history of the sandbox directory is a sequence of nnsight
  behaviors fixed for the socket: barriers (#294), `tracer.iter` pins (#296,
  #303), ad hoc module calls (#295), recursive `.source` (#281, #312), error
  attribution (#280), autocast numerics.
- In-place edits (found 2026-11-20 on production): the runner sent every read
  back whole and the host substituted it at that one call. A forward that holds
  the tensor it passed (gpt2's residual beside `ln_1`; a looped model's state
  passed to every layer) did not see the edit. Steering on
  `thinkingmachines/Inkling-2-Mini` gave TV 0.13 untrusted against 0.74
  trusted, with no error. The in-process path was correct the whole time.
- The fix for that had to be designed across the two repositories at once:
  nnsight branch `fix/one-device-view` and ndif branch
  `fix/sandbox-inplace-writeback` (both uncommitted on 2026-11-21). The ndif
  host check depends on how nnsight hands a weight over at a location.
- nnsight's own tests cannot detect that a refactor broke the cross-process
  path, because the code is not in nnsight.

## Proposed boundary

### nnsight owns

1. The runner-side classes: the interleaver whose workers park over a
   connection, the envoy that asks the host to interleave, the unpickler that
   resolves persistent ids against a model without weights.
2. The host-side classes: one proxy per worker, the driver that runs the
   forward and serves reads, swaps, barriers, iteration, `.source`, ad hoc
   calls and caches.
3. The message catalog and the codec.
4. The entry point a worker process calls: given a connection and a request
   payload, deserialize and run it (today `nns.run`).
5. The entry point the model process calls: given a connection, a loaded model
   and its dtype, drive one request to completion and return the saved values
   (today `SandboxDriver.pump`).
6. The tests that compare in-process against cross-process on the same trace.

The five patches in the table above become ordinary extension points in
nnsight: the split interleaver is a subclass or a collaborator selected when
the trace is deserialized, with no assignment to `Mediator.event` or
`Barrier.__call__` at import time.

### NDIF owns

1. Starting and stopping worker processes, the pool, the environment a worker
   inherits (`host.py`, `runner.py` minus the call into nnsight).
2. Hardening the worker process.
3. The transport: NDIF gives nnsight an object with `send` and `recv`. nnsight
   states what it requires of it (ordered, reliable, message-framed).
4. Trust: which requests run in-process and which go to a worker (`model.py`).
5. Timeouts, kills, error formatting for the client, telemetry.
6. Tensor-parallel fan-out, as long as it can be expressed as a transport that
   multiplexes ranks. See open questions.

### Policy stays with the host application

What a worker may not do is a decision of whoever runs it. Today these are
hard-coded in the sandbox:

- no backward pass (`nns.refusal`);
- no parameter values (the runner's model has no weights);
- no in-place edit of a tensor the model keeps between requests
  (`SandboxDriver.apply_edits` on the ndif fix branch).

nnsight exposes these as settings of the host-side driver. NDIF sets them for
untrusted requests. A local user who wants process isolation for another reason
can leave them off.

## Interface sketch

Names are placeholders. The shape is what matters: two calls, one per process.

```python
# worker process (NDIF's runner.py calls this)
nnsight.remote_worker.run(connection, payload)

# model process (NDIF's actor calls this)
saved = nnsight.remote_worker.drive(connection, model, dtype, policy=policy, on_log=...)
```

`connection` is NDIF's. `payload` is the tuple the host sends first today:
`(blob, compress, dtype, seed, env)`.

## Suggested order of work

1. Move `protocol.py`, `nns.py`, `driver.py` into nnsight unchanged, under one
   package, with the seven server-free tests. NDIF imports them from nnsight.
   Behavior does not change. This step alone makes nnsight's CI cover the path.
2. Replace the import-time patches with extension points in `Mediator`,
   `Barrier`, `Envoy.source` and `InterleavingTracer.cache`.
3. Extract the policy settings.
4. Reduce the duplicated logic: where the host proxy re-implements what
   `Mediator.handle` does in-process, make one code path serve both. In-place
   edits are the first candidate, because nnsight will already carry an
   in-place edit from a copy back to the model's tensor for models spread over
   devices (`intervention/devices.py` on `fix/one-device-view`).
5. Move the two architecture documents and rewrite them as one nnsight
   developer doc.

## Work in flight that touches the same code

| Branch | Repository | State on 2026-11-21 | Relation |
|---|---|---|---|
| `fix/one-device-view` | nnsight, worktree `.claude/worktrees/one-device-view` | uncommitted, reviewed, tests pass | Independent of this move. Adds `intervention/devices.py`, which copies values to one device and writes in-place edits back. |
| `fix/sandbox-inplace-writeback` | ndif, worktree `/disk/u/zikai/ndif-inkling` | uncommitted, reviewed, tests pass | Changes `protocol.py`, `nns.py`, `driver.py`: an `EDITS` message, content comparison in the runner, `apply_edits` with host checks. It moves with the files in step 1. |

If the ndif fix lands before step 1, step 1 moves it. If step 1 goes first, the
fix is re-applied in nnsight.

## Open questions

1. **Tensor parallelism.** `tp/shard.py` runs one `SandboxDriver` per rank and
   `protocol.Fanout` checks that the ranks agree. Does `Fanout` move to nnsight
   with the protocol, or stay in NDIF as a transport? nnsight already has
   tensor-parallel fragments (`modeling/huggingface.py`, `TPFragments`), which
   argues for moving it.
2. **Codec.** Messages are `torch.save` pickles loaded with
   `weights_only=False` on the host (`protocol.decode`). A worker that writes
   its own pickle is not limited by any check the host makes on message
   contents. Hardening this is separate from the move and should be decided by
   whoever owns the trust boundary.
3. **Versioning.** Both ends must speak the same protocol. Today both are the
   same NDIF checkout. After the move, both are the same nnsight install inside
   one NDIF environment, so the constraint is unchanged. A protocol version in
   the first message would make a mismatch fail with a clear error.
4. **vLLM.** nnsight's vLLM integration has its own cross-process transport
   for saved values. Whether it should share the codec is not examined here.
5. **Ownership.** The sandbox directory has 41 commits, 38 by one author. The
   move needs that author's agreement on the target layout before step 1.
