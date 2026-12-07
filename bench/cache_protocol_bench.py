"""Cache-protocol benchmark — merge/split vs persistent-batched.

Drives an HF model through identical continuous-batching workloads under two
KV-cache management protocols and reports per-step cache-plumbing bytes,
forward time, and total wallclock. Asserts parity of generated tokens.

Run:
    /disk/u/zikai/anaconda3/envs/hf-serve/bin/python tests/performance/cache_protocol_bench.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --batch 8 --prompt 256 --gen 256

Design:
    Both protocols use HF's standard DynamicCache + decoder-only forward;
    they differ only in how the per-step batched cache is constructed.

    Protocol A — merge/split (matches current VanillaBatchServer):
      - Per request: own DynamicCache that grows step by step.
      - Per step: allocate (B, H, T_max, D) buffers per layer, copy each
        request's history in (left-padded), forward, slice out per request
        and .contiguous() into fresh DynamicCaches.

    Protocol B — persistent batched cache:
      - Server owns one DynamicCache sized to max_batch_size.
      - Each request holds a slot index; inactive slots are zero rows
        masked out via attention_mask.
      - No merge, no split. HF's own cat reallocates T but never B.

    Both protocols decode-only (no chunked prefill) — the cache-plumbing
    cost is independent of scheduling policy and the benchmark is cleaner
    with a fixed homogeneous batch.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer


# ----------------------------------------------------------------------
# Stats
# ----------------------------------------------------------------------


@dataclass
class TrafficStats:
    """Cumulative cache-plumbing counters for a single run."""
    merge_alloc_bytes: int = 0
    merge_copy_bytes: int = 0
    split_copy_bytes: int = 0
    forward_time_s: float = 0.0
    plumbing_time_s: float = 0.0
    total_time_s: float = 0.0
    num_steps: int = 0

    @property
    def total_bytes(self) -> int:
        return self.merge_alloc_bytes + self.merge_copy_bytes + self.split_copy_bytes


# ----------------------------------------------------------------------
# Protocol A — merge/split (baseline)
# ----------------------------------------------------------------------


@dataclass
class RequestA:
    """Per-request state for the merge/split protocol."""
    req_id: int
    prompt_ids: List[int]
    generated_ids: List[int] = field(default_factory=list)
    past_key_values: DynamicCache = field(default_factory=DynamicCache)
    prefilled: bool = False

    @property
    def real_seq_len(self) -> int:
        return len(self.prompt_ids) + len(self.generated_ids)


def _merge_caches(requests: List[RequestA], num_layers: int, num_heads: int,
                  head_dim: int, dtype: torch.dtype, device: torch.device,
                  stats: TrafficStats) -> Optional[DynamicCache]:
    """Reproduces VanillaBatchServer._merge_caches with byte counting."""
    max_cache_len = max(r.past_key_values.get_seq_length() for r in requests)
    if max_cache_len == 0:
        return None

    batch = len(requests)
    elem = torch.tensor([], dtype=dtype).element_size()
    merged = DynamicCache()

    for layer_idx in range(num_layers):
        keys = torch.zeros(batch, num_heads, max_cache_len, head_dim,
                           dtype=dtype, device=device)
        vals = torch.zeros_like(keys)
        # Alloc: 2 (k+v) tensors of shape (B, H, T, D)
        stats.merge_alloc_bytes += 2 * batch * num_heads * max_cache_len * head_dim * elem

        for i, req in enumerate(requests):
            seq_len = req.past_key_values.get_seq_length()
            if seq_len > 0:
                rk = req.past_key_values.layers[layer_idx].keys
                rv = req.past_key_values.layers[layer_idx].values
                keys[i, :, max_cache_len - seq_len:, :] = rk[0]
                vals[i, :, max_cache_len - seq_len:, :] = rv[0]
                # Copy: 2 × heads × seq_len × head_dim
                stats.merge_copy_bytes += 2 * num_heads * seq_len * head_dim * elem

        layer = DynamicLayer()
        layer.update(keys, vals)
        merged.layers.append(layer)

    return merged


def _split_cache(requests: List[RequestA], output_cache: DynamicCache,
                 stats: TrafficStats) -> None:
    """Reproduces VanillaBatchServer._split_cache with byte counting."""
    num_layers = len(output_cache.layers)
    for i, req in enumerate(requests):
        per_req = DynamicCache()
        for layer_idx in range(num_layers):
            out_layer = output_cache.layers[layer_idx]
            k = out_layer.keys[i:i+1].contiguous()
            v = out_layer.values[i:i+1].contiguous()
            _, num_heads, T_full, head_dim = k.shape
            elem = k.element_size()
            stats.split_copy_bytes += 2 * num_heads * T_full * head_dim * elem
            new_layer = DynamicLayer()
            new_layer.update(k, v)
            per_req.layers.append(new_layer)
        req.past_key_values = per_req


def run_merge_split(model, tokenizer, prompts: List[List[int]],
                    gen_tokens: int, device: torch.device) -> tuple[List[List[int]], TrafficStats]:
    """Drive a batch of prompts through gen_tokens decode steps using merge/split."""
    stats = TrafficStats()

    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    dtype = next(model.parameters()).dtype

    requests = [RequestA(req_id=i, prompt_ids=p) for i, p in enumerate(prompts)]
    pad_id = tokenizer.pad_token_id or 0

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # --- Prefill step (all requests, full prompts in one shot) ---
    max_p = max(len(r.prompt_ids) for r in requests)
    input_ids = torch.full((len(requests), max_p), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(requests), max_p), dtype=torch.long, device=device)
    pos = torch.zeros((len(requests), max_p), dtype=torch.long, device=device)
    for i, r in enumerate(requests):
        L = len(r.prompt_ids)
        input_ids[i, max_p - L:] = torch.tensor(r.prompt_ids, dtype=torch.long, device=device)
        attn[i, max_p - L:] = 1
        for j in range(L):
            pos[i, max_p - L + j] = j

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                    past_key_values=DynamicCache(), use_cache=True)
    torch.cuda.synchronize()
    stats.forward_time_s += time.perf_counter() - t0

    # Split prefill output to per-request
    t0 = time.perf_counter()
    _split_cache(requests, out.past_key_values, stats)
    torch.cuda.synchronize()
    stats.plumbing_time_s += time.perf_counter() - t0
    stats.num_steps += 1

    # Sample first decode token
    next_tokens = out.logits[:, -1, :].argmax(dim=-1)
    for i, r in enumerate(requests):
        r.generated_ids.append(int(next_tokens[i].item()))

    # --- Decode loop ---
    for step in range(gen_tokens - 1):
        # Merge per-request caches
        t0 = time.perf_counter()
        past = _merge_caches(requests, num_layers, num_kv_heads, head_dim, dtype, device, stats)
        torch.cuda.synchronize()
        stats.plumbing_time_s += time.perf_counter() - t0

        # Build inputs — 1 token per request
        B = len(requests)
        T_cache = past.get_seq_length() if past is not None else 0
        input_ids = torch.zeros((B, 1), dtype=torch.long, device=device)
        attn = torch.zeros((B, T_cache + 1), dtype=torch.long, device=device)
        pos = torch.zeros((B, 1), dtype=torch.long, device=device)
        for i, r in enumerate(requests):
            input_ids[i, 0] = r.generated_ids[-1]
            seq_len = r.past_key_values.get_seq_length()
            attn[i, T_cache - seq_len:T_cache] = 1
            attn[i, T_cache] = 1
            pos[i, 0] = r.real_seq_len - 1  # position of the new token

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                        past_key_values=past, use_cache=True)
        torch.cuda.synchronize()
        stats.forward_time_s += time.perf_counter() - t0

        # Split back
        t0 = time.perf_counter()
        _split_cache(requests, out.past_key_values, stats)
        torch.cuda.synchronize()
        stats.plumbing_time_s += time.perf_counter() - t0
        stats.num_steps += 1

        next_tokens = out.logits[:, -1, :].argmax(dim=-1)
        for i, r in enumerate(requests):
            r.generated_ids.append(int(next_tokens[i].item()))

    torch.cuda.synchronize()
    stats.total_time_s = time.perf_counter() - t_start

    return [r.generated_ids for r in requests], stats


# ----------------------------------------------------------------------
# Protocol B — persistent batched cache
# ----------------------------------------------------------------------


@dataclass
class RequestB:
    req_id: int
    slot: int
    prompt_ids: List[int]
    generated_ids: List[int] = field(default_factory=list)

    @property
    def real_seq_len(self) -> int:
        return len(self.prompt_ids) + len(self.generated_ids)


def run_persistent(model, tokenizer, prompts: List[List[int]],
                   gen_tokens: int, device: torch.device) -> tuple[List[List[int]], TrafficStats]:
    """Drive identical workload using a persistent batched cache.

    All max_batch_size = len(prompts) slots stay populated for the whole
    run (no churn — this is the steady-state case the design optimizes for).
    """
    stats = TrafficStats()
    B = len(prompts)
    requests = [RequestB(req_id=i, slot=i, prompt_ids=p) for i, p in enumerate(prompts)]
    pad_id = tokenizer.pad_token_id or 0

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # --- Prefill — same as merge/split because all slots prefill together ---
    max_p = max(len(r.prompt_ids) for r in requests)
    input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, max_p), dtype=torch.long, device=device)
    pos = torch.zeros((B, max_p), dtype=torch.long, device=device)
    for i, r in enumerate(requests):
        L = len(r.prompt_ids)
        input_ids[i, max_p - L:] = torch.tensor(r.prompt_ids, dtype=torch.long, device=device)
        attn[i, max_p - L:] = 1
        for j in range(L):
            pos[i, max_p - L + j] = j

    persistent_cache = DynamicCache()

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                    past_key_values=persistent_cache, use_cache=True)
    torch.cuda.synchronize()
    stats.forward_time_s += time.perf_counter() - t0

    persistent_cache = out.past_key_values  # HF returns the (now-updated) cache
    stats.num_steps += 1

    next_tokens = out.logits[:, -1, :].argmax(dim=-1)
    for i, r in enumerate(requests):
        r.generated_ids.append(int(next_tokens[i].item()))

    # --- Decode loop ---
    for step in range(gen_tokens - 1):
        T_cache = persistent_cache.get_seq_length()

        input_ids = torch.zeros((B, 1), dtype=torch.long, device=device)
        attn = torch.zeros((B, T_cache + 1), dtype=torch.long, device=device)
        pos = torch.zeros((B, 1), dtype=torch.long, device=device)
        for i, r in enumerate(requests):
            input_ids[i, 0] = r.generated_ids[-1]
            # Cache slice for this row: real history started at T_cache - real_seq_len
            real = r.real_seq_len - 1  # cache contains real-1 tokens before this step
            attn[i, T_cache - real:T_cache] = 1
            attn[i, T_cache] = 1
            pos[i, 0] = real

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                        past_key_values=persistent_cache, use_cache=True)
        torch.cuda.synchronize()
        stats.forward_time_s += time.perf_counter() - t0

        persistent_cache = out.past_key_values
        stats.num_steps += 1

        next_tokens = out.logits[:, -1, :].argmax(dim=-1)
        for i, r in enumerate(requests):
            r.generated_ids.append(int(next_tokens[i].item()))

    torch.cuda.synchronize()
    stats.total_time_s = time.perf_counter() - t_start

    return [r.generated_ids for r in requests], stats


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


def fmt_mb(b: int) -> str:
    return f"{b / (1024 * 1024):.1f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=256, help="prompt length per request")
    ap.add_argument("--gen", type=int, default=256, help="tokens to generate")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--warmup", type=int, default=1, help="warmup runs before measurement")
    args = ap.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device = torch.device(args.device)

    print(f"Loading {args.model} on {device} ({args.dtype}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="eager",
    ).to(device).eval()

    # Build a uniform prompt batch with mild variation so requests don't have
    # identical caches (which would trivially hide the merge/split cost).
    base = tokenizer("The quick brown fox jumps over the lazy dog. " * 50,
                     return_tensors="pt").input_ids[0].tolist()
    prompts = []
    for i in range(args.batch):
        # Stagger lengths around `prompt` to exercise padding waste
        L = args.prompt + (i % 5) - 2  # ±2 token jitter
        prompts.append(base[:L])

    print(f"Batch: {args.batch} requests, prompt~{args.prompt} tok, gen={args.gen} tok")
    print(f"Model: layers={model.config.num_hidden_layers} "
          f"kv_heads={getattr(model.config, 'num_key_value_heads', model.config.num_attention_heads)} "
          f"head_dim={model.config.hidden_size // model.config.num_attention_heads}")
    print()

    # --- Warmup runs (discarded) ---
    for w in range(args.warmup):
        print(f"warmup {w+1}/{args.warmup} ...", flush=True)
        run_merge_split(model, tokenizer, prompts, gen_tokens=16, device=device)
        run_persistent(model, tokenizer, prompts, gen_tokens=16, device=device)
    torch.cuda.empty_cache()

    # --- Measured run: merge/split ---
    print("Running protocol A — merge/split ...", flush=True)
    tokens_a, stats_a = run_merge_split(model, tokenizer, prompts, args.gen, device)
    torch.cuda.empty_cache()

    # --- Measured run: persistent ---
    print("Running protocol B — persistent ...", flush=True)
    tokens_b, stats_b = run_persistent(model, tokenizer, prompts, args.gen, device)

    # --- Parity check ---
    print("\nParity check:", end=" ")
    mismatches = []
    for i, (a, b) in enumerate(zip(tokens_a, tokens_b)):
        if a != b:
            # Find first divergence
            for j, (ta, tb) in enumerate(zip(a, b)):
                if ta != tb:
                    mismatches.append((i, j, ta, tb))
                    break
            else:
                mismatches.append((i, len(a), -1, -1))  # length differs
    if not mismatches:
        print("OK (all sequences identical)")
    else:
        print(f"DIVERGED on {len(mismatches)} requests")
        for i, j, ta, tb in mismatches[:5]:
            print(f"  req {i}: first diff at step {j}: A={ta} B={tb}")
        if len(mismatches) > 5:
            print(f"  ... and {len(mismatches) - 5} more")

    # --- Report ---
    print()
    print("=" * 72)
    print(f"{'metric':<32} {'merge/split':>18} {'persistent':>18}")
    print("-" * 72)
    print(f"{'steps':<32} {stats_a.num_steps:>18} {stats_b.num_steps:>18}")
    print(f"{'forward time (s)':<32} {stats_a.forward_time_s:>18.3f} {stats_b.forward_time_s:>18.3f}")
    print(f"{'plumbing time (s)':<32} {stats_a.plumbing_time_s:>18.3f} {stats_b.plumbing_time_s:>18.3f}")
    print(f"{'total wallclock (s)':<32} {stats_a.total_time_s:>18.3f} {stats_b.total_time_s:>18.3f}")
    print(f"{'merge alloc bytes':<32} {fmt_mb(stats_a.merge_alloc_bytes):>18} {'—':>18}")
    print(f"{'merge copy bytes':<32} {fmt_mb(stats_a.merge_copy_bytes):>18} {'—':>18}")
    print(f"{'split copy bytes':<32} {fmt_mb(stats_a.split_copy_bytes):>18} {'—':>18}")
    print(f"{'TOTAL plumbing bytes':<32} {fmt_mb(stats_a.total_bytes):>18} {fmt_mb(0):>18}")
    print("=" * 72)

    # Headline ratio
    if stats_a.total_time_s > 0:
        speedup = stats_a.total_time_s / stats_b.total_time_s
        print(f"\nspeedup (persistent vs merge/split): {speedup:.2f}×")
    if stats_a.plumbing_time_s > 0:
        print(f"plumbing/forward ratio (merge/split): "
              f"{stats_a.plumbing_time_s / stats_a.forward_time_s:.1%}")


if __name__ == "__main__":
    main()
