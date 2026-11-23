"""Tables for the report from results/*.jsonl (Qwen3-8B, 256-token prompts, 8 steps)."""
import json


def load(path):
    try:
        return {(r["tag"], r["workload"], r["B"]): r for r in map(json.loads, open(path)) if "workload" in r and "e2e_ms" in r}
    except FileNotFoundError:
        return {}


R = {}
for name in ("stock", "baseline", "baseline_condw", "baseline_swap_mixed", "baseline_dedupe", "fused", "fused_swap_mixed",
             "fused_dedupe", "fused_gather"):
    R.update(load(f"results/{name}_qwen3_8b.jsonl"))


def cell(tag, workload, B, phase, field):
    row = R.get((tag, workload, B))
    if row is None:
        return "     -"
    if phase is None:
        value = row[field] if field in row else row.get("trace_ms", {}).get(field, 0.0)
    else:
        value = row[phase][field]
    return f"{value:9.1f}" if value >= 100 else f"{value:9.2f}"


print("decode step, ms (median of 7 steps): control | per-request workers | fused")
print("workload    B | stock+graphs stock-eager nnsight-idle | step  site  in-worker narrow | step  site")
for workload in ("read", "steer", "swap", "lens", "cond", "condw", "mixed"):
    for B in (1, 16, 64, 256):
        print(f"{workload:8s} {B:4d} |", cell("stock+graphs", "stock", B, "decode", "step_ms"), cell("stock-eager", "stock", B, "decode", "step_ms"),
              cell("greenlet", "generate", B, "decode", "step_ms"), "|",
              cell("greenlet", workload, B, "decode", "step_ms"), cell("greenlet", workload, B, "decode", "handle_ms"),
              cell("greenlet", workload, B, "decode", "worker_ms"), cell("greenlet", workload, B, "decode", "narrow_ms"), "|",
              cell("fused", workload, B, "decode", "step_ms"), cell("fused", workload, B, "decode", "handle_ms"))
print()
print("prefill step, ms: nnsight-idle | per-request workers: step, site, deserialize | fused: step, site, deserialize")
for workload in ("read", "steer", "swap", "lens", "cond", "condw", "mixed"):
    for B in (1, 16, 64, 256):
        print(f"{workload:8s} {B:4d} |", cell("greenlet", "generate", B, "prefill", "step_ms"), "|",
              cell("greenlet", workload, B, "prefill", "step_ms"), cell("greenlet", workload, B, "prefill", "handle_ms"),
              cell("greenlet", workload, B, "prefill", "add_ms"), "|",
              cell("fused", workload, B, "prefill", "step_ms"), cell("fused", workload, B, "prefill", "handle_ms"),
              cell("fused", workload, B, "prefill", "add_ms"))
print()
print("end to end, ms (best of 3): idle generate | workers | workers+client-dedupe | fused | fused+client-dedupe | client serialize (workers, fused+dedupe)")
for workload in ("read", "steer", "lens", "condw"):
    for B in (1, 16, 64, 256):
        print(f"{workload:8s} {B:4d} |", cell("greenlet", "generate", B, None, "e2e_ms"), "|", cell("greenlet", workload, B, None, "e2e_ms"),
              cell("greenlet+client-dedupe", workload, B, None, "e2e_ms"), cell("fused", workload, B, None, "e2e_ms"),
              cell("fused+client-dedupe", workload, B, None, "e2e_ms"), "|",
              cell("greenlet", workload, B, None, "attach"), cell("fused+client-dedupe", workload, B, None, "attach"))
print()
print("always-gather fused (decode step, prefill step) against view fused")
for workload in ("read", "steer", "lens"):
    for B in (64, 256):
        print(f"{workload:8s} {B:4d} |", cell("fused+always-gather", workload, B, "decode", "step_ms"), cell("fused", workload, B, "decode", "step_ms"), "|",
              cell("fused+always-gather", workload, B, "prefill", "step_ms"), cell("fused", workload, B, "prefill", "step_ms"))
