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
    3. Build inputs at ``max_batch_size`` rows, indexed by slot
    4. One forward pass with interleaver hooks, mutating the
       persistent cache in place
    5. Sample for decode + completed prefills; skip for partial chunks
    6. Remove finished requests (free their slots), loop

Slot / persistent-cache model:
    The server owns one ``DynamicCache`` whose batch dim equals
    ``max_batch_size``. Each request is assigned a slot index at
    admission and holds it until finish. Each step writes only the
    new positions into the cache — there is no per-step merge or
    split. Inactive slots are masked out of attention via
    ``attention_mask=0``.

    Padding still exists across slots whose ``real_seq_len`` differs
    (HF's ``DynamicCache`` keeps a shared T across all rows), but it
    is paid once at cache growth, not rebuilt per step. Each slot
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

from ...intervention.tracing.globals import Globals
from ..common.request_helper import NNsightRequestHelper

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
    ``slot_idx`` is the row in the server's persistent ``DynamicCache``
    assigned at admission and freed at finish. ``cache_mask`` records
    which positions of that row hold real K/V (1) vs pad-token K/V (0).
    """
    req_id: str
    slot_idx: int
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

        self._request_queue: Queue[VanillaRequest] = Queue()
        self._pending: List[VanillaRequest] = []
        self._active: Dict[str, ActiveRequest] = {}
        self._results: Dict[str, dict] = {}

        # Server-owned persistent KV cache. Allocated lazily on the first
        # forward (HF instantiates it from the wrapped model's first
        # ``.update()`` call). Batch dim = ``max_batch_size``; rows are
        # indexed by request slot. We never replace this object except
        # via HF's own ``cat``-based growth in T — see ``_step``.
        self._persistent_cache: Optional[DynamicCache] = None
        # Free-list of slot indices. Pop on admission, append on finish.
        # No bytes-zeroing needed on free: there is no prefix cache, so
        # a freed slot's K/V rows are unreferenced garbage that gets
        # ignored by the next occupant's ``cache_mask`` (all zeros for
        # positions written before its admission).
        self._free_slots: List[int] = list(range(self.max_batch_size))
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
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._generation_loop, daemon=True,
            name="vanilla-cb-server",
        )
        self._thread.start()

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

        Assigns a slot from the free list. The new request's
        ``cache_mask`` is initialised to all-zero with length equal to
        the current persistent-cache T — i.e. none of the cache's
        existing positions hold this request's K/V (they hold whatever
        the previous slot occupant or other rows wrote).
        """
        eos_id = getattr(self.model._model.config, "eos_token_id", None)
        if isinstance(eos_id, list):
            eos_id = eos_id[0]
        if eos_id is None:
            eos_id = -1

        slot = self._free_slots.pop(0)
        T_cache = (
            self._persistent_cache.get_seq_length()
            if self._persistent_cache is not None else 0
        )

        active = ActiveRequest(
            req_id=req.req_id,
            slot_idx=slot,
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

        Frees the request's slot in the persistent cache. No bytes need
        to be cleared: the next admission to this slot starts with an
        all-zero ``cache_mask`` so any leftover K/V from the previous
        occupant is masked out of attention.
        """
        active = self._active.pop(req_id, None)
        if active is not None:
            self._free_slots.append(active.slot_idx)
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

    def _step(self, scheduled: List[ScheduledItem]):
        """Run one forward pass for all scheduled requests.

        Inputs are built at ``max_batch_size`` rows, indexed by slot.
        Active slots that weren't scheduled this step contribute zero
        input_ids and a zero attention mask on the new positions —
        their K/V rows in the persistent cache still grow by
        ``max_input_len`` positions of pad-token K/V, which are masked
        out of all future attention via the per-slot ``cache_mask``.

        The persistent cache is passed to HF as-is and reassigned
        after the forward — HF's ``DynamicCache.update`` cats new K/V
        onto the stored tensors in place; we never explicitly merge
        or split rows.
        """
        model = self.model
        helper = self.request_helper
        device = model.device
        pad_token_id = model.tokenizer.pad_token_id or 0

        B = self.max_batch_size
        max_input_len = max(item.num_tokens for item in scheduled)
        T_cache = (
            self._persistent_cache.get_seq_length()
            if self._persistent_cache is not None else 0
        )
        T_total = T_cache + max_input_len

        # -- Build inputs at max_batch_size rows, slot-indexed --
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

        # Cache visibility for every active slot (carries from prior steps).
        # Each active request's ``cache_mask`` has length T_cache by the
        # invariant maintained at the end of every step.
        for req in self._active.values():
            cm = req.cache_mask
            if cm:
                attention_mask[req.slot_idx, :len(cm)] = torch.tensor(
                    cm, dtype=torch.long, device=device,
                )

        # Per-scheduled-row inputs (writes only into rows we're advancing).
        scheduled_by_slot: Dict[int, ScheduledItem] = {}
        for item in scheduled:
            req = item.request
            slot = req.slot_idx
            n_tok = item.num_tokens
            scheduled_by_slot[slot] = item

            # Left-pad input_ids
            input_ids[slot, max_input_len - n_tok:] = torch.tensor(
                item.token_ids, dtype=torch.long, device=device,
            )
            # Input portion of attention mask
            attention_mask[slot, T_cache + max_input_len - n_tok:] = 1
            # Position IDs
            seq_start = req.real_seq_len
            for j in range(n_tok):
                position_ids[slot, max_input_len - n_tok + j] = seq_start + j

        # -- Forward pass --
        has_mediators = any(
            helper.mediators.get(item.request.req_id) is not None
            for item in scheduled
        )

        if has_mediators:
            # Slot-ordered batch_req_ids so each mediator's
            # ``batch_group = [slot_idx, 1]`` matches its row in the
            # (max_batch_size, seq, hidden) tensor. Empty slots get a
            # placeholder req_id that won't be in ``helper.mediators``
            # — process_batch_groups skips the mediator assignment but
            # still increments ``batch_start`` so row indices stay
            # aligned with slot indices.
            slot_to_req = {
                req.slot_idx: req.req_id for req in self._active.values()
            }
            batch_req_ids = [
                slot_to_req.get(s, f"__empty_slot_{s}__") for s in range(B)
            ]
            num_tokens_map = {rid: 1 for rid in batch_req_ids}
            helper.process_batch_groups(num_tokens_map, batch_req_ids, model)
            model.interleaver.batcher.needs_batching = B > 1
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

        # -- Update cache_mask for ALL active slots --
        # The persistent cache grew by max_input_len positions on every
        # row uniformly (HF cat). For each active slot, the new entries
        # are real (1) for its scheduled tokens and pad (0) for the
        # left-padding positions. Non-scheduled active slots get
        # max_input_len pad entries — their K/V at those positions
        # comes from pad_token_id projected through W_k/W_v and must
        # never be attended to.
        for req in self._active.values():
            item = scheduled_by_slot.get(req.slot_idx)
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
        # logits has shape (max_batch_size, vocab). Index by slot_idx.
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

            next_token = logits[req.slot_idx].argmax(dim=-1).item()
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

