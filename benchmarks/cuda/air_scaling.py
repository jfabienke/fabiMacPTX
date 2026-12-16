"""Check AIR from workloads/scaling.metal against the existing guarded scaling cases."""
import argparse
import json
from pathlib import Path
import tempfile

import run
import scaling
import silicon
from fixture_runner import digest, encode


def check(cli, source, label, n, metal_dir=None):
    entry = "row_sum" if label == "batch_sum" else label
    case, _ = scaling.fixture(label, n)
    mem, ranges, expected = silicon.arena(case)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.json"
        path.write_bytes(encode(dict(case, buffer_guards=True)))
        row = run.execute([cli, "eval", source, "--kernel", entry, "--case", path,
                           "--g13", "--O3", "--fp", "strict", "--cpu-output-hex",
                           "--device-output-hex", "--hex"])
    shader = bytes.fromhex(row["si_hex"])
    if not (row["ok"] and row["kernel"] == entry and len(shader) == row["si_b"] > 0 and row["sim_ok"]
            and row["max_ulp"] == row["sim_ulp"] == 0
            and bytes.fromhex(row["cpu_output_hex"]) == expected
            and bytes.fromhex(row["sim_output_hex"]) == expected):
        raise ValueError(f"{label}-{n} failed full arena validation")
    result = dict(label=label, n=n, entry=entry, arena_sha256=digest(expected),
                  cpu_ulp=row["max_ulp"], sim_ulp=row["sim_ulp"], si_bytes=len(shader),
                  si_sha256=digest(shader))
    if metal_dir:
        control = scaling.metal(metal_dir, entry, case, mem, ranges, expected, 1)
        result["metal_verified"] = control["verified"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("source", type=Path, help="scaling.air or its llvm-dis text")
    parser.add_argument("--smoke", action="store_true", help="only the smallest input per workload")
    parser.add_argument("--metal-dir", type=Path, help="also check the public Metal control on M1 Ultra")
    args = parser.parse_args()
    module = run.execute([args.cli, "check", args.source])
    entries = set(scaling.CASES) - {"batch_sum"}
    if module["in"] != "air" or {k["name"] for k in module["kernels"]} != entries:
        raise ValueError("expected AIR for workloads/scaling.metal")
    source_hash = digest(args.source.read_bytes())
    for label, sizes in scaling.CASES.items():
        for n in (sizes[:1] if args.smoke else sizes):
            result = check(args.cli, args.source, label, n, args.metal_dir)
            result["air_sha256"] = source_hash
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
