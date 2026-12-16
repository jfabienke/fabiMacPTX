"""Measure cooperative Native KIR and Metal builds, separately from GPU time."""
import argparse
import csv
import json
from pathlib import Path
import secrets
from statistics import median
import sys
import tempfile

from fixture_runner import digest, encode
import native_scaling as native
import native_steps as trials
import scaling
from silicon import arena, require

OUT = trials.steps.ROOT / "compiler"
PLAN = trials.cases("cooperative")
ROUNDS = 7
MSL = {"fixed": ("scaling", native.METAL), "tiled": ("tile", native.TILE_METAL),
       "paired": ("pairs", native.PAIR_METAL)}


def matching(label, n):
    if label in trials.steps.MATRICES:
        return "tiled"
    return "paired" if n > 256 else "fixed"


def schedule(rounds, cache=False):
    for trial in range(1, rounds + 1):
        for i, (label, n) in enumerate(PLAN if trial % 2 else reversed(PLAN)):
            paths = list(dict.fromkeys(["kir", matching(label, n), "fixed"]))
            if cache:
                paths.insert(1, "bypass")
            start = (i + trial - 1) % len(paths)
            for fresh in (False, True) if (trial + i) % 2 else (True, False):
                yield label, n, trial, fresh, paths[start:] + paths[:start]


def inventory():
    for source, expected in MSL.values():
        require(digest((scaling.HERE/f"workloads/{source}.metal").read_bytes()) == expected,
                f"changed Metal source {source}")
    return trials.pins("cooperative")["native"]


def measure(rounds, cache=False):
    pins = inventory()
    with tempfile.TemporaryDirectory() as tmp:
        inputs = {}
        for label, n in PLAN:
            name = f"{label}-{n}"
            case, _ = scaling.fixture(label, n)
            mem, ranges, expected = arena(case)
            guarded = encode(dict(case, buffer_guards=True))
            evidence = pins[name]["evidence"]
            require(digest(guarded) == evidence["guarded_case_sha256"] and
                    digest(expected) == evidence["arena_sha256"], "changed fixture")
            path = Path(tmp)/f"{name}.json"
            path.write_bytes(guarded)
            args = [OUT/"metal", label, str(case["grid"][0]), str(n), "1",
                    *(str(ranges[k][0]) for k in "xyz")]
            inputs[label, n] = path, args, mem + expected

        for label, n, trial, fresh, order in schedule(rounds, cache):
            path, args, payload = inputs[label, n]
            pin = pins[f"{label}-{n}"]
            entry = label + "_" + secrets.token_hex(8) if fresh else label
            other = label + "_" + secrets.token_hex(8)
            row = dict(label=label, size=n, round=trial, fresh=fresh, entry=entry, next=other, order=order,
                       pin=digest(encode(pin)))
            for backend in order:
                if backend in ("kir", "bypass"):
                    src = trials.source(label, trials.program_stage("cooperative", label, n))
                    module = path.with_suffix(".kir")
                    module.write_bytes(src.replace(f"kernel {label} ".encode(), f"kernel {entry} ".encode()))
                    flags = ["--cache" if backend == "kir" else "--bypass"] if cache else []
                    sample = scaling.run.execute([OUT/"release/examples/compile_scaling", module, entry,
                                                  path, other, *flags])
                    sample["si_sha256"] = digest(bytes.fromhex(sample.pop("code")))
                else:
                    flag = "--fixed-width" if backend == "fixed" else "--"+backend
                    sample = scaling.run.execute([*args, flag, "--compile", entry, other], payload)
                    sample["source"] = MSL[backend][1]
                    del sample["ns"]  # Verify the first and new pipelines outside the timers.
                row[backend] = sample
            validate(row, pin)
            print(encode(row).decode(), flush=True)


def validate(row, pin):
    require(row["pin"] == digest(encode(pin)), "wrong case or shader")
    for backend in row["order"]:
        sample = row[backend]
        if backend in ("kir", "bypass"):
            if "bypass" in row["order"]:
                hits = 21 if backend == "kir" else 0
                require(all(sample[stage+"_hits"] == hits and sample[stage+"_misses"] == 23-hits
                            for stage in ("parse", "compile")), "unexpected cache counters")
            require(sample["si_sha256"] == pin["evidence"]["trace"]["si_sha256"]
                    and sample["usc"] == pin["bindings"]["usc_hex"], "G13 binary mismatch")
        else:
            require(sample["dev"] == "Apple M1 Ultra" and sample["verified"] is True
                    and sample["entry"] == row["entry"] and sample["next"] == row["next"]
                    and sample["fixed_width"] == row["size"]
                    and sample["source"] == MSL[backend][1]
                    and sample["paired"] is (backend == "paired")
                    and sample["tiled"] is (backend == "tiled"), "Metal control mismatch")
        samples = sample["builds_ns"]
        require(len(samples) == 23 and all(len(times) == (2 if backend in ("kir", "bypass") else 3)
                and all(type(t) is int and t > 0 for t in times) for times in samples),
                "incomplete build timings")


def summarize(records, cache=False):
    pins = inventory()
    groups = {}
    seen = set()
    for spec, row in zip(schedule(ROUNDS, cache), records, strict=True):
        label, n, trial, fresh, order = spec
        require((row["label"], row["size"], row["round"], row["fresh"], row["order"]) == spec,
                "unexpected trial")
        require((row["entry"] != label) == fresh, "wrong initial entry")
        for entry in [row["next"], *([row["entry"]] if fresh else [])]:
            require(entry.startswith(label+"_") and len(entry) == len(label)+17 and entry not in seen,
                    "invalid or repeated fresh name")
            seen.add(entry)
        validate(row, pins[f"{label}-{n}"])
        groups.setdefault((label, n, fresh), []).append(row)

    for label, n in PLAN:
        for fresh in (True, False):
            rows = groups[label, n, fresh]
            for phase, selection in [("first", slice(0, 1)), ("repeat", slice(1, 22)), ("next", slice(22, 23))]:
                control = matching(label, n)
                record = dict(label=label, size=n, initial="unique" if fresh else "original",
                              phase=phase, matching=control)
                paths = [("kir", "kir"), (control, "metal"), ("fixed", "fixed")]
                if cache:
                    paths.append(("bypass", "bypass"))
                for backend, key in paths:
                    per_process = [row[backend]["builds_ns"][selection] for row in rows]

                    def timing(metric):
                        return median(median(metric(v) for v in group) for group in per_process)

                    # Always take the median of complete builds. Stage medians need not sum to it.
                    record[key+"_us"] = timing(sum) / 1000
                    record[key+"_backend_us"] = timing(lambda v: sum(v[1:])) / 1000
                    phases = ("parse", "g13") if backend in ("kir", "bypass") else ("library", "function", "pipeline")
                    for i, stage in enumerate(phases):
                        if stage != "g13":
                            record[f"{key}_{stage}_us"] = timing(lambda v: v[i]) / 1000
                    if backend != "kir":
                        for suffix in ("", "_backend"):
                            record[f"{key}_over_kir{suffix}"] = round(
                                record[key+suffix+"_us"] / record["kir"+suffix+"_us"], 5)
                yield record


def report(path, cache=False):
    rows = list(summarize(map(json.loads, path.read_text().splitlines()), cache))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--summary", type=Path)
    parser.add_argument("--cache", action="store_true", help="compare cached and bypassed sessions with Metal")
    args = parser.parse_args()
    if args.summary:
        report(args.summary, args.cache)
    else:
        measure(1 if args.smoke else ROUNDS, args.cache)
