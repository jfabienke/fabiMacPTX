#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Validate a pair of recorded hardware sweeps and write one CSV row per fixture."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from run_corpus import SAMPLES, SIGNATURE


def load(directory):
    rows = list(map(json.loads, (directory / "results.jsonl").read_text().splitlines()))
    ids = {r["id"] for r in rows}
    if (len(rows) != 744 or len(ids) != 744 or len({r["key"] for r in rows}) != 634
            or hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() != SIGNATURE):
        raise ValueError("incomplete or unrecognized corpus")
    for i, r in enumerate(rows):
        if r["index"] != i or r["status"] not in ("pass", "mismatch"):
            raise ValueError(f"missing measurement at {i}")
        samples = r["samples_us"]
        if (len(samples) != SAMPLES or r["dispatches"] < 1
                or any(len(s) != r["dispatches"] or any(t < 0 or not math.isfinite(t) for t in s)
                       for s in [r["warmup_us"], *samples])
                or statistics.median(map(sum, samples)) != r["median_us"]
                or not 0 <= r["bad_runs"] <= SAMPLES+1
                or bool(r["bad_runs"]) != bool(r["failures"])
                or (r["status"] == "pass") != (r["bad_runs"] == 0)):
            raise ValueError(f"inconsistent measurement at {i}")
    return rows


def summarize(directory):
    runs = [load(path) for path in (directory, directory / "repeat")]
    entries, failed, rows = set(), set(), []
    for a, b in zip(*runs, strict=True):
        if any(a[k] != b[k] for k in ("key", "id", "hsaco_sha256", "dispatches")):
            raise ValueError("mismatched sweeps")
        valid = not (a["bad_runs"] or b["bad_runs"])
        entries.add(a["key"])
        if not valid:
            failed.add(a["key"])
        buffers = sorted({f["name"] for r in (a, b) for f in r["failures"].values()})
        rows.append(dict(index=a["index"], key=a["key"], validated=valid,
                         dispatches=a["dispatches"], first_median_us=a["median_us"],
                         repeat_median_us=b["median_us"], first_bad_of_12=a["bad_runs"],
                         repeat_bad_of_12=b["bad_runs"], differences=" ".join(buffers),
                         fixture_sha256=a["id"], hsaco_sha256=a["hsaco_sha256"]))
    with (directory / "timings.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["validated"]]
    print(f"{len(valid)}/{len(rows)} cases, {len(entries-failed)}/{len(entries)} entries")
    for name in ("first", "repeat"):
        times = sorted(r[f"{name}_median_us"] for r in valid)
        print(name, "median us", statistics.median(times), "p95 us", times[math.ceil(.95*len(times))-1])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
