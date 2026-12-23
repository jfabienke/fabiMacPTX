#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pair guarded MI350X results with local manifests and isolate unchanged controls."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys
from typing import NamedTuple

from run_corpus import SIGNATURE
from summarize_corpus import load


class Timing(NamedTuple):
    identity: str
    key: str
    dispatches: int
    first: float
    repeat: float

    def mean(self):
        return (self.first + self.repeat) / 2


def read_pair(directory, device, cases=None):
    """Match both recorded sweeps to the same objects before comparing durations."""
    runs = []
    for path in (directory, directory / "repeat"):
        current = json.loads((path / "device.json").read_text())
        if (current != device or current["gcn_arch_name"].split(":")[0] != "gfx950"
                or current["device_count"] != 1 or current["multi_processor_count"] != 256
                or current["warp_size"] != 64 or current["total_global_mem"] < 280 * 2**30):
            raise ValueError(f"unexpected device at {path}")
        rows = load(path)
        for row in rows:
            if row["status"] != "pass" or row["median_us"] <= 0:
                raise ValueError(f"invalid measurement at {path} index {row['index']}")
        if cases is not None:
            for r, c in zip(rows, cases, strict=True):
                if (any(r[k] != c[k] for k in ("id", "key", "index"))
                        or r["dispatches"] != c["dispatches"]
                        or r["hsaco_sha256"] != c["files"]["program.hsaco"]):
                    raise ValueError(f"manifest mismatch at {path} index {r['index']}")
        runs.append(rows)

    pair = []
    for a, b in zip(*runs, strict=True):
        if any(a[k] != b[k] for k in ("key", "id", "hsaco_sha256", "dispatches")):
            raise ValueError(f"sweep mismatch at {directory} index {a['index']}")
        pair.append(Timing(a["id"], a["key"], a["dispatches"], a["median_us"], b["median_us"]))
    return pair


def metrics(label, group, times):
    before, after = zip(*times)
    ratios = [a / b for a, b in times]
    spread = sorted(max(r, 1 / r) for r in ratios)
    return dict(comparison=label, group=group, cases=len(times),
                sum_ratio=sum(before) / sum(after),
                geomean_ratio=statistics.geometric_mean(ratios),
                median_ratio=statistics.median(ratios),
                p95_larger_over_smaller=spread[math.ceil(0.95 * len(spread)) - 1])


def compare(label, left, right, before, after):
    groups = {"changed": [], "identical": []}
    for a, b, x, y in zip(left, right, before, after, strict=True):
        if a[:3] != b[:3]:
            raise ValueError(f"fixture or dispatch drift in {label}")
        # A change in private spill storage can alter launch.txt and scratch
        # images. Only byte-identical complete fixtures qualify as controls.
        group = "identical" if x["files"] == y["files"] else "changed"
        groups[group].append((a.mean(), b.mean()))
    yield metrics(label, "all", groups["changed"] + groups["identical"])
    for group, times in groups.items():
        if times:
            yield metrics(label, group, times)


def fixture(folder, case):
    # The private spill allocation can change with register pressure.
    files = case["files"].copy()
    del files["program.hsaco"]
    data = (folder / f"{case['index']:03}/launch.txt").read_bytes()
    if sha256(data).hexdigest() != files.pop("launch.txt"):
        raise ValueError("launch checksum mismatch")
    launch = []
    for line in data.decode().splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[0] == "buffer" and fields[2] == "spill":
            del files[fields[1] + ".in"]
            files.pop(fields[1] + ".out", None)
            line = " ".join(fields[:3])
        launch.append(line)
    case["dispatches"] = sum(line.startswith("dispatch ") for line in launch)
    return case["id"], case["key"], files, launch


def manifests(suite):
    steps = json.loads((suite / "steps.json").read_text())
    if len(steps) < 2:
        raise ValueError("need a baseline and at least one candidate")
    builds = []
    for i, step in enumerate(steps):
        folder = suite / f"run{i}"
        cases = json.loads((folder / "manifest.json").read_text())["cases"]
        ids = sorted(c["id"] for c in cases)
        if (len(ids) != 744 or [c["index"] for c in cases] != list(range(744))
                or sha256("\n".join(ids).encode()).hexdigest() != SIGNATURE):
            raise ValueError(f"unrecognized corpus in {folder}")
        keys = [fixture(folder, case) for case in cases]
        if i == 0:
            baseline = keys
        elif keys != baseline:
            raise ValueError(f"changed workload at step {i}")
        builds.append((step, cases))
    return builds


def report(suite, results):
    builds = manifests(suite)
    device = json.loads((results / "run0/device.json").read_text())
    rows = []
    for i, (step, cases) in enumerate(builds):
        pair = read_pair(results / f"run{i}", device, cases)
        if i == 0:
            baseline, original = pair, cases
        else:
            rows.extend(compare(f"{i-1}->{i} {step}", previous, pair, prior, cases))
        previous, prior = pair, cases
    if len(builds) > 2:
        rows.extend(compare(f"0->{i} cumulative", baseline, pair, original, cases))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--suite", type=Path, help="locally unpacked suite")
    source.add_argument("--control", type=Path, help="single recorded run and its repeat")
    source.add_argument("--check", type=Path, help="audit workload equivalence before rental")
    parser.add_argument("--results", type=Path, help="downloaded suite results directory")
    args = parser.parse_args()
    if args.results and not args.suite:
        parser.error("--results requires --suite")
    if args.check:
        builds = manifests(args.check)
        for i in range(1, len(builds)):
            a, b = builds[i-1][1], builds[i][1]
            count = sum(x["files"] == y["files"] for x, y in zip(a, b, strict=True))
            print(f"{i-1}->{i} {builds[i][0]}: {count}/{len(a)} identical fixtures")
        sys.exit(0)
    if args.control:
        data = read_pair(args.control, json.loads((args.control / "device.json").read_text()))
        rows = [metrics("first/repeat", "identical", [(r.first, r.repeat) for r in data])]
    else:
        rows = report(args.suite, args.results or args.suite / "results")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
