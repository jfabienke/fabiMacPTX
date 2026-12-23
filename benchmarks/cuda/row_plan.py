"""Offline replay and compilation measurements for regrouped FP32 reductions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import frontends as f
import guarded
import native_steps
import resident_frontends as bench
from fixture_runner import digest
from silicon import require


def verify(cli):
    physical = bench.row_pins()
    for _, n in bench.ROW_PLAN:
        case, access = f.scaling.fixture("warp_rows", n)
        source = native_steps.WARP.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            job = guarded.prepare(Path(tmp), cli, source, "warp_rows", case, access, batch_loads=True)
            require(physical[f"warp_rows-{n}"] == dict(kir=digest(source), evidence=job.evidence,
                                                      bindings=job.bindings), "changed physical shader")
            print("verified", n, job.evidence["trace"])


def measure(timer, path):
    variants = (*f.FORMATS, *bench.PLANNED)
    pins = bench.row_pins()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, n, refs, args, _, _, _ in bench.inputs(bench.ROW_PLAN):
            for i in range(len(variants)):
                for pos, name in enumerate(variants[i:] + variants[:i]):
                    fmt = name.removesuffix("-plan")
                    planned = name in bench.PLANNED
                    pin = pins[f"warp_rows-{n}"] if planned else refs[fmt]
                    source = f.source(fmt, label)
                    require(digest(source) == refs[fmt][fmt], "changed source")
                    src = Path(tmp) / fmt
                    src.write_bytes(source)
                    samples = {}
                    for mode in ("bypass", "cache"):
                        option = "plan-" + mode if planned else mode
                        data = json.loads(subprocess.check_output([timer, src, *args, option], timeout=60))
                        require(digest(bytes.fromhex(data["code"])) == pin["evidence"]["trace"]["si_sha256"]
                                and all(data[k] == pin["bindings"][k] for k in ("uniform_hex", "usc_hex"))
                                and data["fits"] is True and data["hits"] == (21 if mode == "cache" else 0)
                                and data["groups"] == n // (2048 if planned else 256), "bad build")
                        samples[mode] = data["builds_ns"]
                    first, repeat, _, _, hit = f.measures(samples, "build")
                    rows.append((n, name, i, pos, first, repeat, hit))
            for variant in variants:
                values = [r[4:] for r in rows if r[:2] == (n, variant)]
                print(n, variant, *(f"{median(v):.3f}" for v in zip(*values)))
    with path.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["elements", "variant", "round", "position", "first_us", "uncached_us", "hit_us"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="release fabimacptx binary")
    parser.add_argument("--build", type=Path, help="release frontends example")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not (args.verify or args.build) or bool(args.build) != bool(args.csv):
        parser.error("provide --verify or both --build and --csv")
    if args.verify:
        verify(args.verify)
    if args.build:
        measure(args.build, args.csv)
