"""Continuous batching server with vanilla HF inference (no paged attention).

This is the NDIF default backend. It provides true continuous batching —
requests enter and leave the batch dynamically, mixed prefill and decode
in the same step — using a token-budget scheduler with chunked prefill.

Uses standard attention and a single server-owned ``DynamicCache``
(persistent across forward passes). No paged attention, no prefix
sharing, no block allocation. Internal operations are identical to
``model.generate()``.

The server wraps any ``LanguageModel`` externally — users write
interventions against ``LanguageModel`` as usual, and the server
manages batching behind the scenes.

Scheduling (each step)::

    1. Drain new requests from queue into pending list
    2. Schedule under token budget (decode-first, then prefill/chunked):
       - All decoding requests: 1 token each
       - Continuing chunked prefills: up to remaining budget
       - New prefills from pending: up to remaining budget, chunk if needed
    3. Build inputs at ``len(active)`` dense rows (row i = i-th active)
    4. One forward pass with interleaver hooks, mutating the
       persistent cache in place
    5. Sample for decode + completed prefills; skip for partial chunks
    6. Remove finished requests (drop their cache rows on next step), loop

Dense-row / persistent-cache model:
    The server owns one ``DynamicCache`` whose batch dim equals the
    number of active requests. Each request's row is its position in
    ``self._active``. Each step writes only the new positions into the
    cache — there is no per-step merge or split. The cache is reconciled
    to the active set on churn (admission/finish) via
    ``_reconcile_cache`` — a no-op in steady-state decode.

    Padding still exists across rows whose ``real_seq_len`` differs
    (HF's ``DynamicCache`` keeps a shared T across all rows), but it
    is paid once at cache growth, not rebuilt per step. Each request
    carries a ``cache_mask`` that records which of its persistent-
    cache positions hold real (vs pad) K/V — same role as before.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass, field
from queue import Queue, Empty
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from ...intervention.tracing.globals import Globals
from ..common.request_helper import NNsightRequestHelper


# HF ``config.model_type`` strings for architectures we've validated
# compose with vanilla's batching protocol (decoder-only, returns
# ``DynamicCache`` without internal eviction). The CB server is an
# opt-in accelerator for hot model families, not a universal backend —
# unlisted models fall back to plain ``model.trace`` / ``generate``
# instead of being silently corrupted by a protocol mismatch.
#
# Extend via PR after a parity check against ``model.generate(batch_size>1)``,
# or pass ``extra_allowed_model_types=`` to ``VanillaBatchServer`` to
# admit one without a code change.
_VANILLA_SUPPORTED_MODEL_TYPES: frozenset = frozenset({
    "gpt2",                                  # test fixture
    "llama",                                 # Llama 1/2/3.x, CodeLlama, Tulu, SmolLM2 (model_type=llama)
    "qwen2", "qwen3", "qwen2_moe", "qwen3_moe",
    "mistral",                               # sliding-window enforced via attn mask, no DynamicCache eviction
    "mixtral",                               # MoE, dense K/V per layer
    "gemma", "gemma2",                       # Gemma 2 sliding-window confirmed empirically
    "gpt_neox",                              # GPT-NeoX, Pythia
    "olmo", "olmo2", "olmoe",
    "phi", "phi3",
    "falcon",
    "starcoder2",
    "deepseek_v2", "deepseek_v3",
})

if TYPE_CHECKING:
    from ..language import LanguageModel


@dataclass
class VanillaRequest:
    """A pending request submitted to the server."""
    req_id: str
    token_ids: List[int]
    gen_kwargs: Dict[str, Any]
    mediator: Any
    trace_id: str
    saved_names: List[str]
    expected_count: int


@dataclass
class ActiveRequest:
    """An in-flight request being generated.

    Tracks both prefill progress (``prefilled_len``) and decode state.
    The request's row in the server's persistent ``DynamicCache`` is its
    position in ``self._active`` (dense, reconciled on churn) — not stored
    here. ``cache_mask`` records which positions of that row hold real K/V
    (1) vs pad-token K/V (0).
    """
    req_id: str
    prompt_ids: List[int]
    generated_ids: List[int]
    max_new_tokens: int
    eos_token_id: int
    prefilled_len: int = 0
    cache_mask: List[int] = field(default_factory=list)
    finished: bool = False

    @property
    def is_decoding(self) -> bool:
        return self.prefilled_len >= len(self.prompt_ids)

    @property
    def remaining_prompt(self) -> List[int]:
        return self.prompt_ids[self.prefilled_len:]

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def real_seq_len(self) -> int:
        """Number of real tokens processed so far (prefilled + generated)."""
        return self.prefilled_len + len(self.generated_ids)


@dataclass
class ScheduledItem:
    """One entry in the scheduled batch for a step."""
    request: ActiveRequest
    num_tokens: int
    is_prefill: bool
    token_ids: List[int]  # actual token IDs to feed this step


class VanillaBatchServer:
    """Continuous batching server using vanilla HF inference.

    Wraps a ``LanguageModel`` externally — the model's public API is
    unchanged. Uses a token-budget scheduler: each step processes at
    most ``token_budget`` tokens across all requests. Decode requests
    (1 token each) are scheduled first, remaining budget goes to
    prefill (chunked if needed).

    All requests run in a single forward pass per step via
    pad-and-mask: KV caches are left-padded to the same length and
    the attention mask handles the rest.

    Args:
        model: A ``LanguageModel`` instance.
        token_budget: Max tokens per step (prefill + decode combined).
        max_batch_size: Max concurrent requests.
    """

    def __init__(
        self,
        model: "LanguageModel",
        token_budget: int = 512,
        max_batch_size: int = 64,
        mediator_timeout: float = 30.0,
        extra_allowed_model_types: Optional[Any] = None,
    ):
        self.model = model
        self.request_helper = NNsightRequestHelper()
        self.token_budget = token_budget
        self.max_batch_size = max_batch_size
        # Max seconds a single mediator's worker thread may block the
        # forward pass. Hung user intervention code (infinite loop,
        # blocking I/O) would otherwise wedge the entire batch. The
        # interleaver aborts the offending mediator and continues.
        self.mediator_timeout = mediator_timeout
        # Union the default-supported set with any operator-provided
        # additions. Operators pass an iterable of HF ``model_type``
        # strings they've validated; they cannot remove entries from
        # the default (forking the module-level set is the way to do
        # that — explicit is better than implicit subtraction).
        self.allowed_model_types: frozenset = frozenset(
            _VANILLA_SUPPORTED_MODEL_TYPES
            | (set(extra_allowed_model_types) if extra_allowed_model_types else set())
        )

        self._request_queue: Queue[VanillaRequest] = Queue()
        self._pending: List[VanillaRequest] = []
        self._active: Dict[str, ActiveRequest] = {}
        self._results: Dict[str, dict] = {}

        # Server-owned persistent KV cache. Batch dim equals the number
        # of currently-active requests (dense). HF grows it in T via
        # ``cat`` each forward; the server reconciles its rows to the
        # active set on churn (admission/finish) via ``_reconcile_cache``
        # — a no-op in steady-state decode, so the steady path pays no
        # per-step cache copy. ``_cache_req_order`` records the req_ids
        # the cache currently has rows for, in row order.
        self._persistent_cache: Optional[DynamicCache] = None
        self._cache_req_order: List[str] = []
        # Per-request signaling — either a sync Event (for non-async callers)
        # or an asyncio.Future (for FastAPI handlers). Futures are set via
        # loop.call_soon_threadsafe from the background generation thread.
        self._result_signals: Dict[str, Union[threading.Event, asyncio.Future]] = {}

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        # Refuse to start on models we haven't validated. The CB server
        # is opt-in acceleration for hot families, not a universal
        # backend; unlisted models should use ``model.trace`` /
        # ``model.generate`` directly rather than risk a protocol
        # mismatch silently corrupting output. Idempotent across
        # stop()/start() cycles (just a set membership check).
        self._check_model_type_supported()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._generation_loop, daemon=True,
            name="vanilla-cb-server",
        )
        self._thread.start()

    def _check_model_type_supported(self) -> None:
        """Refuse to start unless ``model_type`` is in the validated allowlist.

        The CB server is an opt-in accelerator for hot model families,
        not a universal backend. Architectures vary along too many axes
        (attention variants, cache layouts, multimodal inputs,
        encoder-decoder topologies, SSM state schemas, …) to characterise
        "supported" by introspection — any negative test we could write
        would be incomplete in the direction that hurts users
        (silent-corruption false negative). So instead we ship a
        positive list of HF ``model_type`` strings we've validated,
        and everything else falls back to the always-correct slow path
        (``with model.trace(...)`` / ``model.generate(...)``).

        Sources of truth:
          * :data:`_VANILLA_SUPPORTED_MODEL_TYPES` — module-level
            default, grown by PR as new families are validated against
            ``model.generate(batch_size > 1)``.
          * Constructor kwarg ``extra_allowed_model_types`` — operator
            extension for in-house / pre-release models they've
            validated themselves; unioned with the default.

        The runtime invariant in :meth:`_step` is a defense-in-depth
        backstop against drift *within* the allowlist (e.g. a future
        HF release that changes a listed family's cache class, or a
        custom subclass whose internals diverged). The allowlist gates
        entry; the invariant catches drift.
        """
        cfg = self.model._model.config
        model_type = cfg.model_type
        if model_type in self.allowed_model_types:
            return
        model_class = type(self.model._model).__name__
        raise RuntimeError(
            f"VanillaBatchServer does not support this model.\n"
            f"\n"
            f"  Model class: {model_class}\n"
            f"  model_type:  {model_type!r}\n"
            f"\n"
            f"This server is an opt-in continuous-batching accelerator for "
            f"validated model families. Only ``model_type`` strings we've "
            f"checked against ``model.generate(batch_size > 1)`` are admitted; "
            f"unlisted models would risk silent output corruption from "
            f"protocol mismatches (multimodal inputs dropped, encoder pass "
            f"never issued, non-DynamicCache state, …).\n"
            f"\n"
            f"  Currently supported: {sorted(self.allowed_model_types)}\n"
            f"\n"
            f"Options:\n"
            f"  - Use ``with model.trace(...)`` or ``model.generate(...)`` "
            f"directly (no continuous batching) — works for any model HF "
            f"supports.\n"
            f"  - If you've validated this architecture composes with "
            f"vanilla's protocol (decoder-only, returns DynamicCache, no "
            f"internal cache eviction), pass "
            f"``extra_allowed_model_types={{{model_type!r}}}`` to the "
            f"server constructor.\n"
            f"  - For paged/optimized paths: HF paged (NNsightCBManager) "
            f"or vLLM serve."
        )

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Build entries from compiled trace
    # ------------------------------------------------------------------

    def build_entries(
        self,
        batched_kwargs: dict,
        mediators: Optional[List[Any]] = None,
    ) -> List[VanillaRequest]:
        """Build request entries from a compiled trace's batched output.

        Extracts per-invoke token IDs from the batched ``input_ids``
        tensor, filters for input mediators (those with ``batch_group``),
        and creates one ``VanillaRequest`` per invoke.

        Args:
            mediators: Explicit mediator list. The HTTP handler passes
                ``tracer.mediators`` because it calls
                ``_setup_interleaver(init_interleaver=False)`` to avoid
                racing with the bg thread on ``model.interleaver``;
                that path cannot rely on ``model.interleaver.mediators``
                being current. When ``None``, falls back to the shared
                interleaver's list (for callers that own it exclusively).
        """
        input_ids = batched_kwargs.get("input_ids")
        attention_mask = batched_kwargs.get("attention_mask")
        max_new_tokens = batched_kwargs.pop("max_new_tokens", 20)

        prompts = []
        if input_ids is not None:
            for i in range(input_ids.shape[0]):
                if attention_mask is not None:
                    mask = attention_mask[i].bool()
                    ids = input_ids[i][mask].tolist()
                else:
                    ids = input_ids[i].tolist()
                prompts.append(ids)

        source_mediators = (
            mediators if mediators is not None else self.model.interleaver.mediators
        )
        input_mediators = [
            m for m in source_mediators
            if m.batch_group is not None
        ]

        saved_names = []
        if input_mediators:
            frame_globals = input_mediators[0].intervention.__globals__
            saved_names = [
                name for name, val in frame_globals.items()
                if id(val) in Globals.saves
            ]

        trace_id = str(uuid.uuid4())
        expected_count = len(input_mediators)

        entries = []
        for idx, mediator in enumerate(input_mediators):
            req_id = f"nns_{trace_id}_{idx}"
            entries.append(VanillaRequest(
                req_id=req_id,
                token_ids=prompts[idx] if idx < len(prompts) else [],
                gen_kwargs={"max_new_tokens": max_new_tokens},
                mediator=mediator,
                trace_id=trace_id,
                saved_names=saved_names,
                expected_count=expected_count,
            ))

        return entries

    # ------------------------------------------------------------------
    # Submit and collect
    # ------------------------------------------------------------------

    def submit(self, request: VanillaRequest) -> threading.Event:
        """Sync submission — returns a threading.Event.

        For callers outside an asyncio event loop (Ray actors, sync tests).
        Blocks the calling thread only; the caller waits via ``event.wait()``.
        """
        event = threading.Event()
        self._result_signals[request.req_id] = event
        self._request_queue.put(request)
        return event

    def submit_async(self, request: VanillaRequest) -> asyncio.Future:
        """Async submission — returns an asyncio.Future bound to the caller's loop.

        The future is resolved by the background generation thread via
        ``loop.call_soon_threadsafe``. Does not block — the caller awaits
        the future with ``await`` or ``asyncio.gather``.
        """
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._result_signals[request.req_id] = future
        self._request_queue.put(request)
        return future

    def get_result(self, req_id: str) -> Optional[dict]:
        return self._results.pop(req_id, None)

    # ------------------------------------------------------------------
    # Generation loop
    # ------------------------------------------------------------------

    def _generation_loop(self):
        while not self._stop.is_set():
            self._drain_queue()

            if not self._active and not self._pending:
                try:
                    req = self._request_queue.get(timeout=0.1)
                    self._pending.append(req)
                except Empty:
                    continue

            try:
                scheduled = self._schedule()
                if scheduled:
                    self._step(scheduled)
            except Exception as e:
                for req_id in list(self._active.keys()):
                    self._finish_request(req_id, {"__error__": str(e)})

    def _drain_queue(self):
        """Move submitted requests from queue into pending list."""
        while True:
            try:
                req = self._request_queue.get_nowait()
                self._pending.append(req)
            except Empty:
                break

    def _activate_request(self, req: VanillaRequest) -> ActiveRequest:
        """Create an ActiveRequest from a pending VanillaRequest.

        The request is appended to ``self._active``; its cache row is
        created by the next ``_reconcile_cache`` (a zero row padded to
        the current cache T). The new request's ``cache_mask`` is
        initialised to all-zero with length equal to the current
        persistent-cache T — none of the cache's existing positions hold
        this request's K/V.
        """
        eos_id = getattr(self.model._model.config, "eos_token_id", None)
        if isinstance(eos_id, list):
            eos_id = eos_id[0]
        if eos_id is None:
            eos_id = -1

        T_cache = (
            self._persistent_cache.get_seq_length()
            if self._persistent_cache is not None else 0
        )

        active = ActiveRequest(
            req_id=req.req_id,
            prompt_ids=req.token_ids,
            generated_ids=[],
            max_new_tokens=req.gen_kwargs.get("max_new_tokens", 20),
            eos_token_id=eos_id,
            prefilled_len=0,
            cache_mask=[0] * T_cache,
        )
        self._active[req.req_id] = active

        self.request_helper.process_new_reqs_direct(
            [(req.req_id, req.mediator, req.trace_id,
              req.saved_names, req.expected_count)],
            self.model,
        )
        return active

    def _finish_request(self, req_id: str, saves: dict):
        """Move a request from active to results and signal the caller.

        Called from the background generation thread. Handles both sync
        threading.Event signals and asyncio.Future signals (the latter
        requires ``call_soon_threadsafe`` because futures can only be
        set from their owning event loop's thread).

        Popping from ``self._active`` leaves a stale row in the
        persistent cache; the next ``_reconcile_cache`` (start of the
        following step) drops it and compacts the survivors.
        """
        self._active.pop(req_id, None)
        self._results[req_id] = saves
        signal = self._result_signals.pop(req_id, None)
        if signal is None:
            return
        if isinstance(signal, asyncio.Future):
            # Cross-thread: schedule set_result on the owning loop
            if not signal.done():
                signal.get_loop().call_soon_threadsafe(
                    signal.set_result, saves,
                )
        else:
            signal.set()

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------

    def _schedule(self) -> List[ScheduledItem]:
        """Schedule requests under the token budget.

        Priority order:
        1. Decode requests (1 token each) — users are already waiting
        2. Continuing chunked prefills — finish what we started
        3. New prefills from pending — chunk if they exceed budget

        Returns:
            List of ``ScheduledItem`` for this step, or empty if nothing
            to do.
        """
        budget = self.token_budget
        scheduled: List[ScheduledItem] = []

        # 1. Decode-first: all active requests that finished prefill
        for req in list(self._active.values()):
            if not req.is_decoding:
                continue
            if budget <= 0:
                break
            token_id = req.generated_ids[-1] if req.generated_ids else req.prompt_ids[-1]
            scheduled.append(ScheduledItem(
                request=req,
                num_tokens=1,
                is_prefill=False,
                token_ids=[token_id],
            ))
            budget -= 1

        # 2. Continuing chunked prefills (active but not fully prefilled)
        for req in list(self._active.values()):
            if req.is_decoding:
                continue
            if budget <= 0:
                break
            remaining = req.remaining_prompt
            chunk_size = min(budget, len(remaining))
            scheduled.append(ScheduledItem(
                request=req,
                num_tokens=chunk_size,
                is_prefill=True,
                token_ids=remaining[:chunk_size],
            ))
            budget -= chunk_size

        # 3. New requests from pending
        admitted = 0
        while budget > 0 and self._pending and len(self._active) + admitted < self.max_batch_size:
            req = self._pending[0]
            active = self._activate_request(req)
            self._pending.pop(0)
            admitted += 1

            chunk_size = min(budget, len(active.prompt_ids))
            scheduled.append(ScheduledItem(
                request=active,
                num_tokens=chunk_size,
                is_prefill=True,
                token_ids=active.prompt_ids[:chunk_size],
            ))
            budget -= chunk_size

        return scheduled

    # ------------------------------------------------------------------
    # Single step: persistent cache + slot-indexed rows
    # ------------------------------------------------------------------

    def _reconcile_cache(self) -> None:
        """Make the persistent cache's rows match the active set, in order.

        No-op when the active set is unchanged since the last step
        (steady-state decode) — that is the whole point of the persistent
        cache: the steady path pays no per-step cache copy. On churn
        (admission and/or finish), the cache is rebuilt once: surviving
        rows are copied to their new dense positions, finished rows are
        dropped, and newly-admitted requests get a zero row padded to the
        current cache length T (their ``cache_mask`` is all-zero for those
        positions, so the pad K/V is masked out of attention).

        Per-layer device placement is preserved: each new zero row is
        allocated on the same device as that layer's existing K/V, so
        ``device_map="auto"`` shards keep working.
        """
        desired = list(self._active.keys())
        if self._persistent_cache is None:
            # First forward will build the cache from scratch (all rows
            # are fresh prefills at T=0); nothing to reconcile.
            self._cache_req_order = desired
            return
        if desired == self._cache_req_order:
            return

        old_pos = {rid: i for i, rid in enumerate(self._cache_req_order)}

        # If no surviving request shares the current cache (e.g. every
        # prior request finished and an all-new batch arrived), drop it
        # entirely so the next forward rebuilds at T=0 — otherwise the
        # cache's T would grow without bound across request batches.
        if not any(rid in old_pos for rid in desired):
            self._persistent_cache = None
            self._cache_req_order = desired
            # The new cache rebuilds at T=0, so no active row has any
            # cached K/V. Their ``cache_mask`` must reset to empty too —
            # otherwise a request admitted while the dropped cache still
            # held T positions keeps a length-T mask that never matches
            # the rebuilt cache, eventually overrunning the per-step
            # attention_mask slice (``attention_mask[row, :len(cm)]``).
            for rid in desired:
                self._active[rid].cache_mask = []
            return

        T = self._persistent_cache.get_seq_length()
        new_cache = DynamicCache()
        for layer in self._persistent_cache.layers:
            K, V = layer.keys, layer.values  # [old_B, H, T, D]
            _, H, _, D = K.shape
            krows, vrows = [], []
            for rid in desired:
                if rid in old_pos:
                    r = old_pos[rid]
                    krows.append(K[r:r + 1])
                    vrows.append(V[r:r + 1])
                else:
                    z = torch.zeros(1, H, T, D, dtype=K.dtype, device=K.device)
                    krows.append(z)
                    vrows.append(torch.zeros_like(z))
            new_layer = DynamicLayer()
            new_layer.update(torch.cat(krows, dim=0), torch.cat(vrows, dim=0))
            new_cache.layers.append(new_layer)

        self._persistent_cache = new_cache
        self._cache_req_order = desired

    def _step(self, scheduled: List[ScheduledItem]):
        """Run one forward pass over all active requests (dense rows).

        The forward batch dim equals the number of active requests; row
        ``i`` is the i-th entry of ``self._active``. Requests scheduled
        this step contribute real input tokens; any active request not
        scheduled (only possible if the token budget is exhausted)
        contributes a pad token whose K/V is masked out of all future
        attention via its ``cache_mask``.

        The persistent cache is reconciled to the active set first (a
        no-op in steady-state decode), then passed to HF as-is and
        reassigned after the forward — HF's ``DynamicCache.update`` cats
        new K/V onto the stored tensors in place; we never merge or split
        rows per step.
        """
        model = self.model
        helper = self.request_helper
        device = model.device
        pad_token_id = model.tokenizer.pad_token_id or 0

        # Bring the cache's rows in line with the active set before this
        # step (drops finished rows, appends zero rows for new requests).
        self._reconcile_cache()

        # Dense row order == self._active order == _cache_req_order.
        active_reqs = list(self._active.values())
        B = len(active_reqs)
        row_of = {req.req_id: i for i, req in enumerate(active_reqs)}

        max_input_len = max(item.num_tokens for item in scheduled)
        T_cache = (
            self._persistent_cache.get_seq_length()
            if self._persistent_cache is not None else 0
        )
        T_total = T_cache + max_input_len

        # -- Build inputs at B = num_active rows, dense-indexed --
        input_ids = torch.full(
            (B, max_input_len), pad_token_id,
            dtype=torch.long, device=device,
        )
        attention_mask = torch.zeros(
            (B, T_total), dtype=torch.long, device=device,
        )
        position_ids = torch.zeros(
            (B, max_input_len), dtype=torch.long, device=device,
        )

        # Cache visibility for every active row (carries from prior steps).
        # Each active request's ``cache_mask`` has length T_cache by the
        # invariant maintained at the end of every step.
        for req in active_reqs:
            cm = req.cache_mask
            if cm:
                attention_mask[row_of[req.req_id], :len(cm)] = torch.tensor(
                    cm, dtype=torch.long, device=device,
                )

        # Per-scheduled-row inputs (writes only into rows we're advancing).
        scheduled_by_row: Dict[int, ScheduledItem] = {}
        for item in scheduled:
            req = item.request
            row = row_of[req.req_id]
            n_tok = item.num_tokens
            scheduled_by_row[row] = item

            # Left-pad input_ids
            input_ids[row, max_input_len - n_tok:] = torch.tensor(
                item.token_ids, dtype=torch.long, device=device,
            )
            # Input portion of attention mask
            attention_mask[row, T_cache + max_input_len - n_tok:] = 1
            # Position IDs
            seq_start = req.real_seq_len
            for j in range(n_tok):
                position_ids[row, max_input_len - n_tok + j] = seq_start + j

        # -- Forward pass --
        has_mediators = any(
            helper.mediators.get(item.request.req_id) is not None
            for item in scheduled
        )

        if has_mediators:
            # Row-ordered batch_req_ids so each mediator's
            # ``batch_group = [row, 1]`` matches its row in the
            # ``[B, max_input_len, hidden]`` tensor. ``num_tokens = 1``
            # per row is intentional for vanilla's padded layout — the
            # base ``Batcher`` narrows on dim 0 (per-row).
            batch_req_ids = [req.req_id for req in active_reqs]
            num_tokens_map = {rid: 1 for rid in batch_req_ids}
            helper.process_batch_groups(num_tokens_map, batch_req_ids, model)
            model.interleaver.batcher.needs_batching = B > 1
            # The forward tensor has B rows, so the batcher's narrow/swap
            # shape check (``acts.shape[0] == total_batch_size``) must see
            # ``total_batch_size == B``. ``total_batch_size`` is
            # ``sum(last_batch_group)``; force it to span the full batch
            # so every mediator's ``[row, 1]`` group narrows correctly.
            model.interleaver.batcher.last_batch_group = [B - 1, 1]
            helper._batch_req_ids = batch_req_ids
            helper._num_scheduled_tokens = num_tokens_map

            # Per-request error isolation: read each mediator's
            # ``deferred_exception`` after the forward pass and finalize
            # only the failing requests below. Raising from ``__exit__``
            # would escape ``_step`` and trip ``_generation_loop``'s
            # catch-all, tanking every co-batched sibling.
            model.interleaver.defer_exceptions = True
            try:
                with model.interleaver:
                    outputs = model._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=self._persistent_cache,
                        use_cache=True,
                    )
            finally:
                model.interleaver.defer_exceptions = False
            # NOTE: intentionally skipping handle("result")/check_cache_full/
            # check_dangling_mediators/cancel here. Those finalize the
            # mediator and null interleaver state (batcher, mediators,
            # tracer) — appropriate for a one-shot trace, but wrong for
            # continuous batching where the interleaver is reused across
            # forward passes. Per-request finalization happens below in
            # `helper.finalize_mediators` when max_new_tokens/EOS hits.
        else:
            # Plain forward pass — no nnsight interventions
            with torch.no_grad():
                outputs = model._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=self._persistent_cache,
                    use_cache=True,
                )

        # Persistent cache was mutated by HF in place. Reassign in case
        # HF returned a different wrapper object (it shouldn't, but be
        # defensive — the returned reference is authoritative).
        self._persistent_cache = outputs.past_key_values

        # -- Runtime protocol invariant --
        # Architecture-agnostic backstop to the allowlist gate in
        # ``_check_model_type_supported``: catches drift *within* the
        # allowed set — e.g. a future HF release that changes a listed
        # family's cache class, or a custom subclass whose internals
        # diverged. The allowlist controls entry; these two checks
        # guard the contract itself (cache class identity, T grows by
        # exactly max_input_len). Cost: one isinstance + one int
        # compare per step. Fails loudly *before* the cache_mask
        # update would corrupt the invariant.
        if not isinstance(self._persistent_cache, DynamicCache):
            raise RuntimeError(
                f"VanillaBatchServer protocol violation: model returned "
                f"past_key_values of type "
                f"{type(self._persistent_cache).__name__}, but vanilla's "
                f"persistent-cache protocol requires ``DynamicCache``. "
                f"This model substitutes its own cache class internally "
                f"(e.g. ``HybridCache`` / ``MambaCache`` / ``StaticCache``). "
                f"Use ``model.generate(...)`` locally, the HF paged path "
                f"(NNsightCBManager), or vLLM serve instead."
            )
        T_returned = self._persistent_cache.get_seq_length()
        if T_returned != T_cache + max_input_len:
            raise RuntimeError(
                f"VanillaBatchServer protocol violation: persistent cache "
                f"T went from {T_cache} to {T_returned}, expected "
                f"{T_cache + max_input_len} (grew by max_input_len="
                f"{max_input_len}). The model is mutating cache positions "
                f"in ways our protocol doesn't support (eviction, block-"
                f"rounding, sliding-window kv compaction, etc.) — the "
                f"``len(cache_mask) == T`` invariant would break on the "
                f"next step. Use ``model.generate(...)`` locally instead."
            )

        # -- Update cache_mask for ALL active rows --
        # The persistent cache grew by max_input_len positions on every
        # row uniformly (HF cat). For each active row, the new entries
        # are real (1) for its scheduled tokens and pad (0) for the
        # left-padding positions. Non-scheduled active rows get
        # max_input_len pad entries — their K/V at those positions
        # comes from pad_token_id projected through W_k/W_v and must
        # never be attended to.
        for req in active_reqs:
            item = scheduled_by_row.get(row_of[req.req_id])
            n_tok = item.num_tokens if item is not None else 0
            req.cache_mask = (
                req.cache_mask + [0] * (max_input_len - n_tok) + [1] * n_tok
            )

        # -- Detect per-mediator deferred exceptions --
        failed_req_ids: Dict[str, str] = {}
        for item in scheduled:
            req_id = item.request.req_id
            med = helper.mediators.get(req_id)
            if med is None:
                continue
            exc = med.deferred_exception
            if exc is not None:
                failed_req_ids[req_id] = str(exc)
                # Clear so a re-used mediator doesn't re-trigger.
                med.deferred_exception = None

        # -- Sample and update state --
        # logits has shape (B, vocab). Index by dense row.
        logits = outputs.logits[:, -1, :]

        finished_ids = set()
        for item in scheduled:
            req = item.request
            if req.req_id in failed_req_ids:
                continue

            if item.is_prefill:
                req.prefilled_len += item.num_tokens
                if not req.is_decoding:
                    # Chunked — don't sample yet
                    continue
                # Prefill just completed — sample first decode token

            next_token = logits[row_of[req.req_id]].argmax(dim=-1).item()
            req.generated_ids.append(next_token)

            if req.num_generated >= req.max_new_tokens:
                finished_ids.add(req.req_id)
            elif next_token == req.eos_token_id:
                finished_ids.add(req.req_id)

        # -- 7b. Finalize failed requests with __error__ --
        for req_id, err in failed_req_ids.items():
            # Clean up helper state (matches normal finalize path) so the
            # mediator doesn't linger in ``helper.mediators``.
            matched = helper.match_req_ids({req_id}, strip_suffix=False)
            finished_keys = helper.finalize_mediators(matched, {req_id}, model)
            _, removals = helper.collect_saves(matched, finished_keys)
            helper.cleanup_finished(finished_keys, removals)
            self._finish_request(req_id, {"__error__": err})

        # -- 8. Finalize finished requests --
        # Collect saves per-request (not across all finished at once) so each
        # client gets its own saves dict. Collating into a single dict
        # would alias same-named variables (e.g. every trace saves
        # ``logits``) and hand the last-writer's value to every caller.
        if finished_ids:
            matched = helper.match_req_ids(finished_ids, strip_suffix=False)
            finished_keys = helper.finalize_mediators(
                matched, finished_ids, model,
            )
            per_req = {}
            for base_id, mediator, internal_key in matched:
                if base_id not in finished_ids:
                    continue
                one_matched = [(base_id, mediator, internal_key)]
                one_keys = {internal_key}
                one_saves, one_removals = helper.collect_saves(
                    one_matched, one_keys,
                )
                helper.cleanup_finished(one_keys, one_removals)
                per_req[base_id] = one_saves

            for req_id in finished_ids:
                self._finish_request(req_id, per_req.get(req_id, {}))

