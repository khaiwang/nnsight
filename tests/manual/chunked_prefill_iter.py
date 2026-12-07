"""Empirically confirm how chunked prefill maps onto nnsight `tracer.iter[]` slots.

Run twice with different token budgets:
    python chunked_prefill_iter.py <max_num_batched_tokens>

For each `iter[]` step we record the number of token-rows that layer-0's
narrowed output actually contains. A non-chunked prefill is ONE forward, so
the first slot holds all `P` prompt tokens. A chunked prefill is K forwards,
so the prompt is spread across K consecutive `iter[]` slots before any
decode step (1 row) appears.
"""
import sys
import math


def main():
    import nnsight  # noqa: F401
    from nnsight.modeling.vllm import VLLM

    BUDGET = int(sys.argv[1])           # max_num_batched_tokens
    PROMPT = ("The history of the Roman Empire spans many centuries and includes "
              "the rise and fall of countless emperors generals and senators who")
    MAX_TOKENS = 3

    # enable_chunked_prefill must be on for V1 to split; the integration forces
    # enforce_eager=True itself. Pass budget straight through to EngineArgs.
    model = VLLM(
        "openai-community/gpt2",
        enable_chunked_prefill=True,
        max_num_batched_tokens=BUDGET,
        gpu_memory_utilization=0.3,
        dispatch=True,
    )

    # token length of the prompt -------------------------------------------------
    P = len(model.tokenizer(PROMPT)["input_ids"])
    expected_chunks = math.ceil(P / BUDGET)
    total_forwards = expected_chunks + (MAX_TOKENS - 1)
    print(f"\n[cfg] budget(max_num_batched_tokens)={BUDGET}  prompt_tokens={P}  "
          f"max_tokens={MAX_TOKENS}", flush=True)
    print(f"[cfg] expected prefill chunks = ceil({P}/{BUDGET}) = {expected_chunks} "
          f"-> total forwards = {total_forwards}", flush=True)

    layer0 = model.transformer.h[0]

    with model.trace(PROMPT, temperature=0.0, max_tokens=MAX_TOKENS) as tracer:
        rows = list().save()
        idxs = list().save()
        for step in tracer.iter[:total_forwards]:
            out = layer0.output
            t = out[0] if isinstance(out, tuple) else out
            rows.append(int(t.shape[0]))
            idxs.append(step)

    print(f"\n[result] per-iter token-row counts (budget={BUDGET}):", flush=True)
    for i, r in zip(idxs, rows):
        kind = "decode" if r == 1 else "prefill-chunk"
        print(f"   iter[{i}] -> {r:>3d} rows   ({kind})", flush=True)
    print(f"[result] row sequence = {rows}", flush=True)
    n_prefill = sum(1 for r in rows if r > 1)
    first_decode = next((i for i, r in enumerate(rows) if r == 1), None)
    print(f"[result] prefill consumed {n_prefill} iter slot(s); "
          f"first decode token at iter[{first_decode}]", flush=True)

    # --- footgun: a user bounds the loop by the token count they expect ---
    # "I asked for 3 tokens, so I iterate 3 steps: step 0 prefill, steps 1-2 decode."
    # Under chunking those 3 slots are eaten by prefill chunks -> zero decode seen.
    with model.trace(PROMPT, temperature=0.0, max_tokens=MAX_TOKENS) as tracer:
        rows2 = list().save()
        for step in tracer.iter[:MAX_TOKENS]:       # bounded by #tokens, not #forwards
            out = layer0.output
            t = out[0] if isinstance(out, tuple) else out
            rows2.append(int(t.shape[0]))

    n_dec = sum(1 for r in rows2 if r == 1)
    print(f"\n[footgun] `for step in tracer.iter[:{MAX_TOKENS}]` (bounded by token count) "
          f"captured row sequence = {rows2}", flush=True)
    print(f"[footgun] -> {n_dec} of the {MAX_TOKENS} expected decode tokens were reached; "
          f"the slots were eaten by prefill chunks", flush=True)


if __name__ == "__main__":
    main()
