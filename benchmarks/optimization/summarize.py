"""Verify and summarize a complete offline compare_metal --bench-builds run."""
import json
import sys
from statistics import median

workloads = ("residual", "luma", "momentum", "distance")
tiers = ("O1", "O2", "O3")
rows = [json.loads(line) for line in sys.stdin if line.strip()]
expected = {(w, t, i) for w in workloads for t in tiers for i in range(1, 6)}
if len(rows) != len(expected) or {
    (r["workload"], r["tier"], r["round"]) for r in rows
} != expected:
    sys.exit("expected five matched rounds across three tiers and four workloads")

verified = {}
for path in sys.argv[1:]:
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            key = row["workload"], row["tier"]
            if row["path"] != "kir" or row["verified"] is not True or key in verified:
                sys.exit(f"invalid or duplicate verification for {key}")
            verified[key] = row["hash"]

print("Workload    Tier  First us   p50 us   p90 us   Bytes  GPRs  Waits  Est.cycles")
for w in workloads:
    for t in tiers:
        group = [r for r in rows if (r["workload"], r["tier"]) == (w, t)]
        if len({r["hash"] for r in group}) != 1:
            sys.exit(f"inconsistent code for {w} {t}")
        if sys.argv[1:] and verified.get((w, t)) != group[0]["hash"]:
            sys.exit(f"missing or mismatched verification for {w} {t}")
        samples = [sorted(r["build_ns"]) for r in group]
        if any(len(s) != 21 or s[0] <= 0 for s in samples):
            sys.exit(f"invalid samples for {w} {t}")
        first = median(r["first_ns"] for r in group) / 1000
        # Nearest ranks 11 and 19 of 21 per round.
        p50, p90 = (median(s[i] for s in samples) / 1000 for i in (10, 18))
        metrics = (group[0][k] for k in ("bytes", "gprs", "waits", "cycles"))
        print(f"{w:11} {t:4} {first:9.2f} {p50:8.2f} {p90:8.2f}",
              *(f"{value:6}" for value in metrics))
