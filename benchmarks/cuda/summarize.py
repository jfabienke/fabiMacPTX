"""Summarize complete timing runs and optionally compare matched CUDA and G13 trials."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(rows):
    groups = defaultdict(dict)
    run = None
    for row in rows:
        gpu = row["gpu"]
        backend = row["backend"]
        signature = (backend, gpu["dev"], gpu.get("driver"), gpu["iters"],
                     row["rounds"], row["cases"], row.get("g13", {}).get("tier"))
        if run is None:
            run = signature
        if signature != run or backend not in ("iogpu", "cuda"):
            raise ValueError("mixed runs")
        if not (gpu["ok"] and gpu["guards"] and gpu["mismatches"] == 0
                and 0 < gpu["p50_ns"] <= gpu["p90_ns"] <= gpu["p99_ns"]):
            raise ValueError("invalid GPU measurement")
        if backend == "iogpu" and (gpu["rc_delta"] or gpu["live_ulp"]
                                   or row["g13"]["sim_ulp"] or row["g13"]["max_ulp"]):
            raise ValueError("unverified G13 measurement")
        key = (row["kernel"], row["lanes"], row["active"], row["block"], row["ptx_sha256"],
               row["case_sha256"], row["bytes_per_lane"], row["flops_per_lane"])
        if row["round"] in groups[key]:
            raise ValueError("duplicate round")
        groups[key][row["round"]] = gpu
    if not run or len(groups) != run[5] or run[4] <= 0:
        raise ValueError("missing cases")
    results = {}
    for key, group in groups.items():
        if set(group) != set(range(1, run[4]+1)):
            raise ValueError("incomplete rounds")
        results[key] = [median(gpu[f"p{p}_ns"] for gpu in group.values()) for p in (50, 90, 99)]
    return run, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--cuda", type=Path, help="NVIDIA baseline for CUDA time / G13 time")
    args = parser.parse_args()
    run, rows = summarize(map(json.loads, args.file.read_text().splitlines()))
    if args.cuda:
        other, baseline = summarize(map(json.loads, args.cuda.read_text().splitlines()))
        if (run[0], other[0]) != ("iogpu", "cuda") or rows.keys() != baseline.keys() or run[3:6] != other[3:6]:
            raise ValueError("need matching G13 and CUDA runs")
    print("kernel lanes p50_ns p90_ns p99_ns GB/s GFLOP/s" + (" CUDA/G13" if args.cuda else ""))
    for key, times in rows.items():
        name, lanes, active, _, _, _, traffic, flops = key
        per_ns = active / times[0]
        ratio = f" {baseline[key][0]/times[0]:.3f}x" if args.cuda else ""
        print(name, lanes, *times, f"{traffic*per_ns:.2f} {flops*per_ns:.2f}{ratio}")


if __name__ == "__main__":
    main()
