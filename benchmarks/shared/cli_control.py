"""Uninstrumented release CLI smoke timings including process startup and JSON output."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from bench import TARGETS, digest


def measure(cli, trials):
    cases = [(t, k) for k in ("vec_add", "saxpy") for t in TARGETS]
    info = {}
    for step in range(trials + 1):
        for target, name in (cases if step % 2 == 0 else cases[::-1]):
            common = [f"examples/kir/{name}.kir", "--case", f"examples/kir/{name}.case.json"]
            args = (["eval", *common, "--O2", "--g13"] if target == "g13" else
                    ["amd", "eval", *common, "--target", target, "--reusable"])
            start = time.perf_counter_ns()
            raw = subprocess.check_output([cli, *args])
            elapsed = time.perf_counter_ns() - start
            row = json.loads(raw)
            identity = row.get("hash", row.get("hsaco_fnv1a64"))
            item = info.setdefault(f"{target}/{name}", dict(hash=identity, ns=[]))
            if not (row["ok"] and row.get("sim_ok", row.get("simulated"))
                    and identity and identity == item["hash"]):
                raise ValueError(f"failed or unstable {target}/{name}")
            if step:
                item["ns"].append(elapsed)
    return dict(cli=digest(cli), cases=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=31)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("expected positive --trials")
    run = measure(args.cli, args.trials)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run) + "\n")
    print({k: round(statistics.median(v["ns"])/1000, 1) for k, v in run["cases"].items()})


if __name__ == "__main__":
    main()
