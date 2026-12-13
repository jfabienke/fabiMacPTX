"""Matched native G13 and public Metal runs on a qualified dedicated Mac."""
import argparse
import json
from statistics import median
import subprocess
import sys

CASES = [
    ("residual", 32768), ("luma", 1920 * 1080), ("momentum", 1048576),
    ("distance", 1048576), ("repeat", 1024), ("forward", 1024),
    ("chain", 1024), ("chain", 262144),
]
PATHS = ("metal", "kir_msl", "iogpu")


def check(rows, name, size, reps, rc):
    by_path = {r["path"]: r for r in rows}
    if len(rows) != 4 or set(by_path) != {"kir", *PATHS}:
        raise ValueError("incomplete or duplicate comparison")
    for r in rows:
        if not r["verified"] or r["workload"] != name or r["n"] != size:
            raise ValueError("mismatched fixture or failed verification")
        if r["path"] in PATHS and (r["reps"] != reps or r["gpu_ns"] <= 0):
            raise ValueError("invalid timed sample set")
    for p in PATHS[:2]:
        if not by_path[p]["reset_each"] or by_path[p]["dispatches"] != 1:
            raise ValueError("unmatched Metal replay")
    d = by_path["iogpu"]
    if not d["guards"] or d["rc_before"] != d["rc"] or (rc is not None and d["rc"] != rc):
        raise ValueError("GPU recovery or damaged guard")
    if by_path["kir"]["tier"] != "O3" or d["tier"] != "O3":
        raise ValueError("unexpected tier")
    return by_path


def run(rounds, reps):
    rc = None
    for i in range(rounds):
        for j in range(len(CASES)):
            index = (i + j) % len(CASES)
            name, size = CASES[index]
            cmd = ["target/release/examples/compare_metal", "--O3", "--workload", name,
                   "--live", "--metal", "target/metal-bench", "--iters", str(reps),
                   "--compare-msl", "first" if (index + i // 2) % 2 else "last"]
            if (i + index) % 2:
                cmd.append("--direct-first")
            if name in ("repeat", "forward", "chain"):
                cmd.extend(["--step-size", str(size)])
            out = subprocess.check_output(cmd, text=True, timeout=60)
            rows = list(map(json.loads, out.splitlines()))
            checked = check(rows, name, size, reps, rc)
            rc = checked["iogpu"]["rc"]
            for row in rows:
                print(json.dumps(dict(round=i+1, rounds=rounds, **row), separators=(",", ":")), flush=True)


def summarize(rows):
    rounds, = {r["rounds"] for r in rows}
    reps, = {r["reps"] for r in rows if "reps" in r}
    device, = {r["device"] for r in rows if "device" in r}
    rc, = {r["rc"] for r in rows if r["path"] == "iogpu"}
    if len(rows) != rounds * len(CASES) * 4:
        raise ValueError("partial result")
    print(device, rounds, "rounds,", reps, "replays, recovery count", rc)
    print("GPU us in Metal, KIR-MSL, direct order. Ratio = Metal / direct.")
    for name, n in CASES:
        groups = [check([r for r in rows if (r["round"], r["workload"], r["n"]) == (i, name, n)],
                        name, n, reps, rc) for i in range(1, rounds+1)]
        if len({g["kir"]["hash"] for g in groups}) != 1:
            raise ValueError("G13 code changed between rounds")
        p50, p90 = [[median(g[p][field] for g in groups)/1000 for p in PATHS]
                    for field in ("gpu_ns", "gpu_p90_ns")]
        ratios = [g["metal"]["gpu_ns"] / g["iogpu"]["gpu_ns"] for g in groups]
        print(f"{name:10} {n:8}", " ".join(f"{v:7.2f}" for v in p50),
              f"{p50[0]/p50[2]:.3f}x ({min(ratios):.2f}–{max(ratios):.2f}x)",
              "p90", " ".join(f"{v:7.2f}" for v in p90))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--rounds", default=6, type=int)
    parser.add_argument("--iters", default=65, type=int)
    args = parser.parse_args()
    if args.summarize:
        summarize([json.loads(line) for line in sys.stdin if line.strip()])
    elif 1 <= args.rounds <= 100 and 1 <= args.iters <= 128:
        run(args.rounds, args.iters)
    else:
        parser.error("expected 1..100 rounds and 1..128 iterations")
