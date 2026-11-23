import json, sys
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        for ph in ("prefill", "decode"):
            p = r.get(ph)
            if not p: continue
            print(f"{r['tag']:14s} {r['workload']:9s} B={r['B']:<4d} {ph:7s} steps={p['steps']} rows={p['rows']:<4d} tok={p['tokens']:<6d} step={p['step_ms']:9.2f} fwd_cpu={p['forward_cpu_ms']:8.2f} handle={p['handle_ms']:8.2f} pass={p['handle_pass_ms']:5.2f} worker={p['worker_ms']:8.2f} narrow={p['narrow_ms']:6.2f} scope={p['scope_ms']:5.2f} add={p['add_ms']:6.2f} nsw={p['n_switch']}")
        print("   e2e_ms", r['e2e_ms'], r.get('trace_ms'), "steps_total", r.get('steps_total_ms'))
