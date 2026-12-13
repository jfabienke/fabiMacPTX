"""Compare G13 build tiers and two Metal shader sources. No direct submissions."""
import argparse
import json
from statistics import median
import subprocess
import sys

CASES = [
    ("residual", 32768), ("luma", 1920 * 1080), ("momentum", 1048576),
    ("distance", 1048576), ("repeat", 1024), ("forward", 1024),
    ("separate", 1024), ("chain", 1024), ("separate", 262144), ("chain", 262144),
]
TIERS = ["O1", "O2", "O3"]
PATHS = TIERS + ["metal", "kir_msl"]


def validate(rows, name, n, reps):
    by_path = {}
    for r in rows:
        key = r["tier"] if r["path"] == "kir" else r["path"]
        if ((key in TIERS) != (r["path"] == "kir")
                or key in by_path or not r["verified"] or r["workload"] != name or r["n"] != n
                or r["dispatches"] != (4 if name == "separate" else 1)
                or (key not in TIERS and r["reps"] != reps)):
            raise ValueError(f"duplicate or mismatched {name} result")
        by_path[key] = r
    if set(by_path) != set(PATHS) or by_path["metal"]["device"] != by_path["kir_msl"]["device"]:
        raise ValueError("incomplete or unmatched comparison")
    return by_path


def run(rounds, reps):
    for i in range(rounds):
        cases = CASES[i % len(CASES):] + CASES[:i % len(CASES)]
        if i % 2:
            cases.reverse()
        for j, (name, n) in enumerate(cases):
            rows = []
            shift = (i + j) % len(TIERS)
            order = "first" if (i + CASES.index((name, n))) % 2 else "last"
            for tier in TIERS[shift:] + TIERS[:shift]:
                cmd = ["target/release/examples/compare_metal", "--" + tier, "--workload", name]
                if name in ("repeat", "forward", "separate", "chain"):
                    cmd.extend(["--step-size", str(n)])
                if tier == "O3":
                    cmd.extend(["--metal", "target/metal-bench", "--compare-msl", order,
                                "--iters", str(reps)])
                output = subprocess.check_output(cmd, text=True)
                rows.extend(map(json.loads, output.splitlines()))
            validate(rows, name, n, reps)
            for row in rows:
                print(json.dumps(dict(round=i + 1, **row), separators=(",", ":")), flush=True)


def summarize(rows):
    rounds = {r["round"] for r in rows}
    if not rounds or rounds != set(range(1, len(rounds) + 1)) or len(rows) != len(rounds) * len(CASES) * len(PATHS):
        raise ValueError("expected complete rounds")
    reps, = {r["reps"] for r in rows if "reps" in r}
    device, = {r["device"] for r in rows if "device" in r}
    print(device, len(rounds), "rounds,", reps, "timed command buffers per shader per round")
    print("Times in us. First and repeat builds in O1 O2 O3 Metal order. GPU in Metal KIR-MSL order.")
    print("Workload          n | First | Repeat | GPU p50 | p90 | Metal/KIR-MSL p50")
    medians = {}
    for name, n in CASES:
        groups = [validate([r for r in rows if (r["round"], r["workload"], r["n"]) == (i, name, n)],
                           name, n, reps) for i in sorted(rounds)]

        for path in TIERS:
            if len({g[path]["hash"] for g in groups}) != 1:
                raise ValueError(f"unstable {path} binary for {name}")

        def times(field, paths):
            return [median(g[p][field] for g in groups) / 1000 for p in paths]

        first = times("first_ns", PATHS[:4])
        repeat = times("compile_ns", PATHS[:4])
        gpu = times("gpu_ns", PATHS[3:])
        medians[name, n] = gpu
        tail = times("gpu_p90_ns", PATHS[3:])
        ratios = [g["metal"]["gpu_ns"] / g["kir_msl"]["gpu_ns"] for g in groups]
        print(f"{name:10} {n:8}", *(" | " + " ".join(f"{v:.2f}" for v in group)
                                     for group in (first, repeat, gpu, tail)), f" | {gpu[0]/gpu[1]:.3f}x",
              f"({min(ratios):.2f}–{max(ratios):.2f}x)")

    for name, n in CASES:
        if name == "separate":
            speedups = [s / f for s, f in zip(medians[name, n], medians["chain", n])]
            print(f"Fusion at {n} lanes: Metal {speedups[0]:.3f}x, KIR-MSL {speedups[1]:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=6, type=int)
    parser.add_argument("--iters", default=65, type=int)
    parser.add_argument("--summarize", action="store_true", help="read JSONL from stdin")
    args = parser.parse_args()
    if args.summarize:
        summarize([json.loads(line) for line in sys.stdin if line.strip()])
    elif 1 <= args.rounds <= 100 and 1 <= args.iters <= 128:
        run(args.rounds, args.iters)
    else:
        parser.error("expected 1..100 rounds and 1..128 iterations")
