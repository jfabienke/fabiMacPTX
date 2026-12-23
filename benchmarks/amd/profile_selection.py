#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Time fresh CLI processes using synthetic evidence and real decoded SAXPY."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def measure(args, folder):
    cmd = ["amd", "eval", "examples/kir/saxpy.kir", "--target", "gfx950", "--reusable",
           "--case", "examples/kir/saxpy.case.json"]
    fixture = folder / "fixture"
    compared = json.loads(subprocess.check_output(
        [args.exporter, *cmd, "--compose", "compare", "--hardware-fixture", fixture]))
    if compared["composition"]["status"] != "decoded_pass":
        raise ValueError("fixture failed decoded comparison")
    objects = [(d/"program.hsaco").read_bytes().hex()
               for d in (fixture, fixture/"candidate-0", fixture/"candidate-1")]
    ordered = [1200, 1100, 1000, 1000, 1100, 1200]

    def sweep(i):
        return dict(run_id=str(i), input_id=str(i), device_stack="synthetic", objective="resident",
                    objects_hex=objects, domain=compared["composition"]["domain"],
                    medians_ns=[[n, n] for n in ordered[:3]], warmup_ns=ordered, p95_ns=ordered,
                    samples_ns=[[n]*11 for n in ordered], outputs_ok=True, inputs_ok=True, guards_ok=True)

    raw, store = folder/"test.json", folder/"test.bin"
    raw.write_text(json.dumps(dict(schema=1, pairs=[[sweep(1), sweep(2)]])))
    subprocess.check_output([args.cli, "amd", "profile", "import", raw, "--out", store])
    stack = ["--device-stack", "synthetic"]
    jobs = [
        ("off", args.cli, ["--compose", "off"]),
        ("compare", args.cli, ["--compose", "compare"]),
        ("raw", args.cli, ["--compose", "measured", "--evidence", raw, *stack]),
        ("saved", args.cli, ["--profiles", store, *stack]),
    ]
    if args.baseline:
        jobs.extend([("old_off", args.baseline, ["--compose", "off"]),
                     ("old_compare", args.baseline, ["--compose", "compare"]),
                     ("old_raw", args.baseline, ["--compose", "measured", "--evidence", raw, *stack])])
    samples = defaultdict(list)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["policy", "round", "wall_us"])
        for trial in range(32):
            cut = trial % len(jobs)
            for name, cli, extra in jobs[cut:] + jobs[:cut]:
                start = time.perf_counter_ns()
                result = subprocess.check_output([cli, *cmd, *extra])
                elapsed = (time.perf_counter_ns() - start) // 1000
                data = json.loads(result)
                if (not data["ok"] or not data["simulated"] or data["hardware"]
                        or data["hsaco_fnv1a64"] != compared["hsaco_fnv1a64"]):
                    raise ValueError("changed control or missing replay")
                if name in ("raw", "saved", "old_raw"):
                    plan = data["composition"]
                    if plan["selected"] != "map_packed" or plan["status"] != "decoded_pass":
                        raise ValueError("selection or replay mismatch")
                if trial:
                    writer.writerow([name, trial, elapsed])
                    samples[name].append(elapsed)
    print(json.dumps({key: statistics.median(v) for key, v in samples.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--exporter", type=Path, help="CLI with hardware-fixtures enabled")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.exporter = options.exporter or options.cli
    with tempfile.TemporaryDirectory() as tmp:
        measure(options, Path(tmp))
