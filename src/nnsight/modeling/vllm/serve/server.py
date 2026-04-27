"""nnsight-vllm-serve: local HTTP server for nnsight interventions on vLLM.

Design choices:
- Synchronous request/response: client blocks until generation + saves collection
  completes. No WebSocket or polling needed. This differs from NDIF's async
  job-based API because the server is local and single-model.
- Server-side trace compilation: the client sends a serialized RequestModel
  (same format as NDIF). The server deserializes, compiles the trace, creates
  mediators, and submits to the vLLM engine. This means the client does NOT
  need a GPU or a dispatched model — only a meta model for envoy proxies.
- Binary transport: request and response bodies are serialized with
  CustomCloudPickler / torch.save. No JSON encoding of tensors.
- Single model per server instance: different models run on different ports.
"""

from __future__ import annotations

import asyncio
import io
import logging
import pickle
import uuid
from typing import TYPE_CHECKING, Any, Optional

import torch
from fastapi import FastAPI, HTTPException, Request, Response

from ....intervention.backends.base import Backend
from ....intervention.tracing.globals import Globals
from ....schema.request import RequestModel

if TYPE_CHECKING:
    from ..vllm import VLLM

logger = logging.getLogger("nnsight.serve")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[nnsight-serve] %(message)s"))
    logger.addHandler(_handler)

app = FastAPI(title="nnsight-vllm-serve")

# Set by cli.py after engine initialization.
_model: Optional["VLLM"] = None
_persistent_objects: Optional[dict] = None


def set_model(model: "VLLM") -> None:
    global _model, _persistent_objects
    _model = model
    _persistent_objects = model._remoteable_persistent_objects()


@app.get("/health")
async def health():
    if _model is None or _model.vllm_entrypoint is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    return {"status": "ok"}


@app.post("/v1/nnsight/generate")
async def generate(request: Request):
    """Execute an nnsight trace on the vLLM engine.

    Accepts a serialized RequestModel (same format as NDIF's POST /request).
    Deserializes, compiles the trace into mediators, submits to the engine,
    collects saves, and returns them synchronously.

    Request body: RequestModel.serialize() bytes (optionally zstd-compressed).
    Headers:
        nnsight-compress: "True" or "False" (default "False")

    Response body: torch.save-serialized dict with keys:
        saves: dict of saved variable names → values
        outputs: list of generation output dicts (text, token_ids, etc.)
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Engine not ready")

    body = await request.body()
    compress = request.headers.get("nnsight-compress", "False").lower() == "true"

    request_id = str(uuid.uuid4())
    client_host = request.client.host if request.client else "unknown"
    logger.info(
        "Received request: id=%s, %d bytes, compress=%s, client=%s",
        request_id, len(body), compress, client_host,
    )
    try:
        request_model = RequestModel.deserialize(
            body, _persistent_objects, compress
        )
    except Exception as e:
        # Generic 400 to avoid leaking pickle internals; full traceback is
        # in the server log under this request_id. See I2 / errors.py.
        from ....intervention.errors import log_invalid_payload
        raise HTTPException(
            status_code=400,
            detail=log_invalid_payload(logger, request_id, e),
        )

    fn = request_model.interventions
    tracer = request_model.tracer

    # Engine must be dispatched before we can compile a trace against it.
    # The CLI asserts this at startup (``cli.py``), so hitting this branch
    # at handler entry indicates an inconsistent server state — return
    # 503 rather than silently calling ``dispatch()`` from an HTTP handler.
    # The prior defensive dispatch was a TOCTOU hazard: two concurrent
    # first-requests could both see ``dispatched=False`` and race into
    # ``dispatch()``, leaving the Envoy tree in whichever order the last
    # ``_update`` happened to finish. ``MetaMixin.dispatch`` now has its
    # own idempotency lock so that race is closed at the source as well,
    # but the right place to gate engine readiness is still at startup.
    if not _model.dispatched:
        raise HTTPException(
            status_code=503,
            detail="Engine not dispatched. Server startup should have "
                   "ensured dispatch before accepting requests.",
        )

    # NOTE: The compile block below (Globals.enter → _run_user_fn →
    # _serialize_mediators → clear → Globals.exit) must remain
    # synchronous. Tracers are per-request (fresh from
    # ``RequestModel.deserialize``), so two concurrent handlers don't
    # corrupt each other's tracer state — but ``Globals.cache`` is
    # process-wide. Under asyncio's single-loop scheduling the block is
    # atomic today because there's no ``await`` inside it. Adding an
    # ``await`` here (without also adding an ``asyncio.Lock``) would
    # open a check-while-mutating window on the shared cache. Extract
    # any async work outside this block.
    try:
        Globals.enter()

        # Set up mediators from the compiled intervention function.
        # We deliberately do NOT call ``_init_shared_interleaver()``: the
        # vLLM worker runs on a separate thread / process and owns
        # ``model._interleaver`` state via ``process_new_reqs_serialized``
        # → ``_start_mediator_now``. Calling ``initialize`` here would
        # reset ``interleaver.current`` to ``None`` and race with a
        # concurrent ``Mediator.start()``. ``Interleaver.initialize`` now
        # asserts this invariant in code, so a future handler that forgets
        # fails loudly.
        args, kwargs = tracer._run_user_fn(fn)

        # Serialize mediators into SamplingParams.extra_args.
        # Pass tracer.mediators explicitly because we skipped initialize()
        # above, so self._interleaver.mediators is stale from prior traffic.
        prompts, params, lora_requests = _model._serialize_mediators(
            *args, mediators=tracer.mediators, **kwargs
        )

        tracer.mediators.clear()
    except Exception as e:
        logger.exception("Failed to compile trace")
        raise HTTPException(status_code=400, detail=f"Trace compilation failed: {e}")
    finally:
        Globals.exit()

    # Submit all invokes concurrently and collect saves.
    engine = _model.vllm_entrypoint
    all_saves = {}
    generation_outputs = []

    async def run_invoke(prompt, param, lora_request):
        request_id = str(uuid.uuid4())
        last_output = None

        async for output in engine.generate(
            prompt, param, request_id, lora_request=lora_request
        ):
            last_output = output

        # Collect saves from workers.
        finished = [request_id]
        results = await engine.collective_rpc(
            "collect_nnsight",
            args=([request_id], finished),
        )
        saves = {}
        for r in results:
            if r is not None:
                saves.update(pickle.loads(r))

        gen_output = {}
        if last_output is not None:
            out = last_output.outputs[0] if last_output.outputs else None
            gen_output = {
                "text": out.text if out else "",
                "token_ids": list(out.token_ids) if out else [],
            }

        return saves, gen_output

    tasks = []
    for i, (prompt, param) in enumerate(zip(prompts, params)):
        lora_req = lora_requests[i] if lora_requests else None
        tasks.append(run_invoke(prompt, param, lora_req))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Typed envelope: ``errors`` are carried as a sibling list so the
    # client can re-raise at the trace boundary without rifling through
    # the saves dict. ``__nnsight_exceptions__`` (populated by
    # ``collect_nnsight``) is a single reserved key per-result holding a
    # ``{req_id: DeferredError}`` mapping — we pop it out here before
    # merging the real saves.
    errors = []
    for result in results:
        if isinstance(result, Exception):
            logger.exception("Generation failed", exc_info=result)
            raise HTTPException(
                status_code=500, detail=f"Generation failed: {result}"
            )
        saves, gen_output = result
        nnsight_exceptions = saves.pop("__nnsight_exceptions__", None) if saves else None
        if nnsight_exceptions:
            # ``nnsight_exceptions`` is {req_id: DeferredError}. Flatten to a list.
            for req_id, entry in nnsight_exceptions.items():
                if not isinstance(entry, dict):
                    # Defensive: legacy {type, message} shape → upgrade.
                    entry = {
                        "type_name": entry.get("type", "Exception") if isinstance(entry, dict) else "Exception",
                        "message": entry.get("message", "") if isinstance(entry, dict) else str(entry),
                        "traceback": "",
                        "is_control_flow": False,
                    }
                entry.setdefault("req_id", req_id)
                errors.append(entry)
        all_saves.update(saves)
        generation_outputs.append(gen_output)

    # Serialize response using torch.save (handles tensors correctly).
    response_data = {"saves": all_saves, "errors": errors, "outputs": generation_outputs}
    buf = io.BytesIO()
    torch.save(response_data, buf)
    resp_bytes = buf.getvalue()

    logger.info(
        "Completed request: %d invokes, %d saves (%s), %d errors, %d bytes response",
        len(generation_outputs),
        len(all_saves),
        ", ".join(all_saves.keys()) if all_saves else "none",
        len(errors),
        len(resp_bytes),
    )
    return Response(content=resp_bytes, media_type="application/octet-stream")
