"""Print result tables from bench.py JSONL files.

    python summarize.py results/baseline_trace_qwen3_8b.jsonl [more.jsonl ...]

One line per (workload, T, B): wall ms of each tag present, and for the
per-invoke rows the buckets `prof.report` defines.
"""

from __future__ import annotations

import json
import sys

rows = [json.loads(line) for path in sys.argv[1:] for line in open(path) if line.strip()]
tags = list(dict.fromkeys(row["tag"] for row in rows))
cells: dict = {}
for row in rows:
    cells[(row["workload"], row["T"], row["B"], row["tag"])] = row
control = {(T, B): cells[("control", T, B, "control")]["wall"] for (w, T, B, tag) in cells if tag == "control"}

print("| workload | T | B | " + " | ".join(f"{tag} wall ms" for tag in tags if tag != "control") + " | control ms |")
print("|---|---|---|" + "---|" * len(tags))
for workload, T, B in dict.fromkeys((w, T, B) for (w, T, B, _) in cells if w != "control"):
    walls = []
    for tag in tags:
        if tag == "control":
            continue
        row = cells.get((workload, T, B, tag))
        walls.append("-" if row is None else str(row.get("wall", row.get("error"))))
    print(f"| {workload} | {T} | {B} | " + " | ".join(walls) + f" | {control.get((T, B), '-')} |")

print()
keys = ("wall", "collect", "assemble", "worker", "narrow", "widen", "serve_other", "rest", "switches")
print("| tag | workload | T | B | " + " | ".join(keys) + " |")
print("|---|---|---|---|" + "---|" * len(keys))
for (workload, T, B, tag), row in cells.items():
    if "wall" in row:
        print(f"| {tag} | {workload} | {T} | {B} | " + " | ".join(str(row[key]) for key in keys) + " |")
