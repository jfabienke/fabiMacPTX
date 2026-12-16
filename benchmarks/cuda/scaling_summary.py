"""Validate all paired rounds before reporting median latency and effective throughput."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import guarded
import scaling
from fixture_runner import digest, encode


def work(label, n):
    """Return logical bytes or FP32 operations per dispatch. Count an FMA as two."""
    if label == "VecAdd_kernel":
        return 12*(n-scaling.run.TAIL), "GB/s"
    if label in ("row_sum", "batch_sum", "warp_rows"):
        return 4*(n + (1 if label == "row_sum" else n//256)), "GB/s"
    if label in ("gemm", "gemm4"):
        return 2*n**3, "GFLOP/s"
    if label in ("fma_serial", "fma_four"):
        return n*(256 if label == "fma_serial" else 259), "GFLOP/s"
    raise ValueError(label)


def summarize(rows, pins, *, optimized=False):
    if digest(encode(pins)) != scaling.REVIEWED:
        raise ValueError("unreviewed inputs")
    if optimized:
        pins = scaling.optimized_pins(pins)
    plan = [(label, n) for label, sizes in scaling.CASES.items() for n in sizes]
    return summarize_pairs(rows, pins, plan)


def summarize_pairs(rows, pins, plan):
    """Validate paired timings against a caller's reviewed pins and case order."""
    groups = {key: {} for key in plan}
    for row in rows:
        key = label, n = row["label"], row["size"]
        i = row["round"]
        if key not in groups or i not in (1, 2, 3) or i in groups[key]:
            raise ValueError("unexpected trial")
        blocks = dict(gemm=n*n//256, gemm4=n*n//1024, row_sum=1).get(label, n//256)
        width = dict(batch_sum=256, VecAdd_kernel=n-scaling.run.TAIL).get(label, n)
        m = row["metal"]
        if (row["blocks"] != blocks or row["width"] != width
                or row["metal_first"] != ((plan.index(key) + i - 1) % 2 == 0)
                or row["pin_sha256"] != digest(encode(pins[f"{label}-{n}"]))
                or not guarded.valid_live(row["g13"], 101)
                or m["dev"] != "Apple M1 Ultra" or m["verified"] is not True
                or m["iters"] != 101 or not 0 < m["p50_ns"] <= m["p90_ns"] <= m["p99_ns"]):
            raise ValueError(f"unverified {key} round {i}")
        groups[key][i] = row
    if any(len(group) != 3 for group in groups.values()):
        raise ValueError("incomplete trial set")
    summary = []
    for (label, n), group in groups.items():
        amount, unit = work(label, n)
        result = dict(label=label, size=n, unit=unit)
        for backend in ("g13", "metal"):
            for p in (50, 90, 99):
                ns = median(r[backend][f"p{p}_ns"] for r in group.values())
                result[f"{backend}_p{p}_us"] = ns/1000
                if p == 50:
                    result[f"{backend}_rate"] = round(amount/ns, 2)
        result["metal_over_g13"] = round(result["metal_p50_us"]/result["g13_p50_us"], 3)
        summary.append(result)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("pins", type=Path)
    parser.add_argument("--optimized", action="store_true", help="use final O3 region pins over the reference pins")
    args = parser.parse_args()
    table = summarize(map(json.loads, args.rows.read_text().splitlines()),
                      json.loads(args.pins.read_bytes()), optimized=args.optimized)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
