import sys, json
for l in sys.stdin:
    try: r=json.loads(l)
    except Exception: print(l.rstrip()[:300]); continue
    print(f"gil={r['gil']!s:5s} {r['body']:6s} B={r['B']:<4d} {r['mode']:11s} cpu={r['cpu_ms']:9.3f} total={r['total_ms']:9.3f}")
