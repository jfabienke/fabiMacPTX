#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare pinned amd/general.py default and --compose compare JSONL runs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def load(path):
    rows = {}
    with path.open() as source:
        for record in map(json.loads, source):
            key = record["target"], record["id"]
            if key in rows or not record["passed"]:
                raise ValueError(f"duplicate or failed launch {key}")
            rows[key] = record
    return rows


def compare(default, composed, output):
    if default.keys() != composed.keys() or {t for t, _ in default} != {"gfx942", "gfx950"}:
        raise ValueError("unmatched launches or targets")
    fields = ("key", "mode", "block", "schedule", "code_bytes", "hsaco_fnv1a64")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["target", "entry", "mode", "block", "control_fnv1a64", "control_bytes",
                     "candidate", "candidate_fnv1a64", "candidate_bytes", "instructions",
                     "vgprs", "sgprs", "waits", "decoded_passes"])
    for target in ("gfx942", "gfx950"):
        profiles = {}
        launches, checks = Counter(), Counter()
        for key, row in composed.items():
            if key[0] != target:
                continue
            if any(row[f] != default[key][f] for f in fields):
                raise ValueError(f"changed incumbent {key}")
            plan = row["composition"]
            profile = row["key"], row["mode"], tuple(row["block"])
            programs = plan["candidates"]
            info = row["hsaco_fnv1a64"], row["code_bytes"], programs, plan["family"], plan["reason"]
            if profiles.setdefault(profile, info) != info:
                raise ValueError(f"inconsistent profile {profile}")
            status = plan["status"]
            if plan["selected"] != "incumbent" or (status == "decoded_pass") != bool(programs):
                raise ValueError(f"expected comparison for each challenger {key}")
            launches[status] += 1
            if programs:
                checks[profile] += 1
        if len(profiles) != 653 or len({p[0] for p in profiles}) != 634 or launches.total() != 744:
            raise ValueError("incomplete pinned coverage")
        reasons = Counter()
        passes = emitted = 0
        for profile, (identity, size, variants, family, reason) in sorted(profiles.items()):
            reasons[f"{family}/{reason}"] += 1
            for v in variants:
                entry, mode, block = profile
                emitted += 1
                passes += checks[profile]
                writer.writerow([target, entry, mode, "x".join(map(str, block)), identity, size,
                                 v["id"], v["fnv1a64"], v["bytes"], v["instructions"],
                                 v["vgprs"], v["sgprs"], v["waits"], checks[profile]])
        print(target, dict(profiles=dict(reasons), launches=dict(launches),
                           alternatives=emitted, decoded_comparisons=passes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("default", "composed", "csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.csv.open("w", newline="") as out:
        compare(load(args.default), load(args.composed), out)
