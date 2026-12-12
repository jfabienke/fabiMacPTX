"""Summarize complete matched rounds of run.py output in microseconds."""
import json
from statistics import median
import sys

rows = [json.loads(line) for line in sys.stdin if line.strip()]
paths = {r["path"] for r in rows}
if paths not in ({"kir", "metal"}, {"kir", "metal", "iogpu"}):
    sys.exit("expected matched compiler and device records")

keys = {(r["round"], r["workload"], r["path"]) for r in rows}
rounds = {r["round"] for r in rows}
workloads = list(dict.fromkeys(r["workload"] for r in rows))
expected = {(i, w, p) for i in rounds for w in workloads for p in paths}
if keys != expected or len(keys) != len(rows) or not all(r["verified"] for r in rows):
    sys.exit("partial, duplicate or unverified records")
if len({r["reps"] for r in rows if "reps" in r}) != 1:
    sys.exit("mixed iteration counts")

print("Workload    Path      First     Repeat   GPU p50   GPU p90   Wall p50  (us)")
for work in workloads:
    group = [r for r in rows if r["workload"] == work]
    if len({r["n"] for r in group}) != 1:
        sys.exit("unmatched problem sizes")
    for path in ["kir", "metal", "iogpu"]:
        samples = [r for r in group if r["path"] == path]
        if not samples:
            continue
        def timing(key):
            if key not in samples[0]:
                return "—"
            return f"{median(r[key] for r in samples)/1000:.2f}"
        fields = ["first_ns", "compile_ns", "gpu_ns", "gpu_p90_ns", "wall_ns"]
        print(f"{work:11} {path:6}", *(f"{timing(f):>9}" for f in fields))
