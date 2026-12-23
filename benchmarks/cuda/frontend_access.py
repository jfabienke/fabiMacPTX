"""Offline checks for the exact X/Y/Z extents of the reviewed frontend binaries."""
import argparse
import csv
import json
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
import tempfile

import frontends as f
from fixture_runner import digest, encode
from silicon import arena, require


def fixture(label, n, pins):
    case, _ = f.scaling.fixture(label, n)
    initial, ranges, expected = arena(case)
    x, y, z = (ranges[k][0] for k in "xyz")
    extents = [y - x - 512, z - y - 512, len(initial) - z - 256]
    if label in ("row_sum", "batch_sum"):
        extents[1] = 0
    values = (case["grid"][0], case["params"][3]["u32"], x, y, z, len(initial))
    guarded = digest(encode(dict(case, buffer_guards=True)))
    output = digest(expected)
    for pin in pins:
        require(pin["evidence"]["guarded_case_sha256"] == guarded
                and pin["evidence"]["arena_sha256"] == output, "unreviewed fixture")
    return [f.entry(label), *map(str, values)], extents, initial, expected


def check(row, pin, limits):
    require(digest(bytes.fromhex(row["code"])) == pin["evidence"]["trace"]["si_sha256"]
            and all(row[k] == pin["bindings"][k] for k in ("uniform_hex", "usc_hex")),
            "compiled shader or binding changed")
    require(row["fits"] is (row["bounds"] is not None)
            and (row["bounds"] is None or row["bounds"] == limits), "incorrect bound")
    samples = row["proof_ns"]
    require(len(samples) == 21 and all(type(t) is int and t > 0 for t in samples),
            "invalid proof measurements")
    return row["fits"], median(samples)


def measure(timers, path):
    refs = f.reviewed(canonical=True)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (label, n) in enumerate(f.PLAN):
            key = f"{label}-{n}"
            args, limits, _, _ = fixture(label, n, [refs[fmt][key] for fmt in f.FORMATS])
            for j, fmt in enumerate(f.FORMATS):
                pin = refs[fmt][key]
                src = f.source(fmt, label)
                require(digest(src) == pin[fmt], "source changed")
                source = Path(tmp) / fmt
                source.write_bytes(src)
                times = [[] for _ in timers]
                for trial in range(3):
                    for step in range(len(timers)):
                        k = (step + trial + i + j) % len(timers)
                        data = subprocess.check_output([timers[k], source, *args, "proof"], timeout=60)
                        times[k].append(check(json.loads(data), pin, limits))
                for timer, samples in zip(timers, times, strict=True):
                    results, costs = zip(*samples)
                    require(len(set(results)) == 1, "inconsistent proof")
                    records.append((timer.name, fmt, label, n, int(results[0]), median(costs)))
    with path.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["stage", "format", "kernel", "size", "proven", "proof_ns"])
        writer.writerows(records)
    for timer in timers:
        for fmt in f.FORMATS:
            rows = [r for r in records if r[:2] == (timer.name, fmt)]
            print(timer.name, fmt, sum(r[4] for r in rows), "/", len(rows),
                  f"{geometric_mean(r[5] for r in rows)/1000:.3f} us")
    require(all(r[4] for r in records if r[0] == timers[-1].name), "incomplete final coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("timers", nargs="+", type=Path, help="release frontends executables, final build last")
    args = parser.parse_args()
    require(len({t.name for t in args.timers}) == len(args.timers), "timer names must be distinct")
    measure(args.timers, args.csv)
