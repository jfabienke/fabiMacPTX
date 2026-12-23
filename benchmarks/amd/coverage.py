#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Replay offline AMD stages against the pinned CUDA Samples entry set."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PIN = ROOT / "benchmarks/cuda/results/coverage.json"
REPORT = Path(__file__).with_name("coverage.json")


def scan(cli, corpus, target, stage, pin, previous):
    output = subprocess.check_output(
        [cli, "amd", "coverage", corpus, "--stage", stage, "--target", target], text=True
    )
    rows = [json.loads(line) for line in output.splitlines()]
    names = [row["file"] + ":" + row["entry"] for row in rows]
    digest = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    if len(set(names)) != len(rows) or len(rows) != pin["entries"] or digest != pin["entry_set_sha256"]:
        raise SystemExit("CUDA Samples entry set changed")
    failed = [row for row in rows if row["bytes"] and not row["differential"]]
    if failed:
        raise SystemExit(f"{target} {stage} differential failures: {failed}")
    emitted = {name for row, name in zip(rows, names) if row["bytes"]}
    if not previous <= emitted:
        raise SystemExit(f"{target} {stage} lost {sorted(previous - emitted)}")
    empty = sum(row["stage"] == "minimal_exit" for row in rows)
    reasons = Counter(row["reason"] for row in rows if not row["bytes"])
    summary = {
        "stage": stage,
        "kir": sum(row["kir"] for row in rows),
        "hsaco": len(emitted),
        "percent": round(100 * len(emitted) / len(rows), 2),
        "differential": sum(row["differential"] for row in rows),
        "empty": empty,
        "computational": len(emitted) - empty,
        "new": sorted(emitted - previous),
        "rejected": len(rows) - len(emitted),
        "first_rejections": dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
    }
    print(target, stage, len(emitted), "/", len(rows), summary["percent"], "%", flush=True)
    return summary, emitted, rows


def replay(cli, corpus, target, emitted):
    """Reuse the CUDA benchmark's independent expected outputs and launch sizes."""
    from check_samples import cases, word_case
    import execution_cases
    from qualify import samples

    index = {name: file for file, name in (key.split(":", 1) for key in sorted(emitted))}
    fixtures = {}

    def add(path, entry, case):
        key = path.name + ":" + entry
        if key in emitted:
            fixtures[key] = case

    for file, name, _, data in samples(corpus):
        add(corpus / file, name, json.loads(data))
    for name, params, bufs, expected in cases():
        if name in index:
            add(corpus / index[name], name, word_case(name, params, bufs, expected))
    run = execution_cases.workload(corpus, index, add)

    def selected(name, *args, **kwargs):
        if name in index:
            run(name, *args, **kwargs)

    for suite in (execution_cases.vectors, execution_cases.memory, execution_cases.collectives):
        suite(selected)
    for name, stem in (execution_cases.GRAPH_MARKERS | execution_cases.CUB_MARKERS).values():
        add(corpus / f"cuda-samples_cpp_{stem}.ptx", name, execution_cases.marker_case())
    for key, case in sorted(fixtures.items()):
        file, name = key.split(":", 1)
        result = subprocess.run(
            [cli, "amd", "eval", corpus / file, "--entry", name, "--target", target, "--case", "-"],
            input=json.dumps(case), capture_output=True, text=True, timeout=60
        )
        if result.returncode or not json.loads(result.stdout)["simulated"]:
            raise SystemExit(f"{target} {key}: {result.stderr or result.stdout}")
    print(target, "independent CUDA checks", len(fixtures), "/", len(emitted), flush=True)
    return sorted(emitted - fixtures.keys())


def specialize(cli, corpus, target, emitted, rows, *, zero_down=False):
    """Count complete entries, including every fixture for each repeated entry."""
    from check_samples import cooperative_cases, fence_cases, reduction_cases, zero_down_cases

    paths = {}
    for row in rows:
        paths.setdefault(row["entry"], []).append(row["file"])
    passed, failed = set(), set()
    reasons = Counter()
    cohorts = {}
    suites = (zero_down_cases,) if zero_down else (reduction_cases, cooperative_cases, fence_cases)
    for suite in suites:
        total = verified = 0
        for name, case in suite():
            if len(paths.get(name, [])) != 1 or not case.get("check"):
                raise SystemExit(f"missing or ambiguous CUDA fixture: {name}")
            file = paths[name][0]
            key = file + ":" + name
            total += 1
            args = [corpus / file, "--entry", name, "--target", target, "--case", "-", "--specialize"]
            if zero_down:
                # The original controls agree with KIR but fail the independent sum.
                # Preserve this distinction even when a case opts into down_zero.
                original = case.copy()
                if original.pop("inactive_shuffle_down") != "zero":
                    raise SystemExit(f"{key}: missing zero policy")
                control = subprocess.run(
                    [cli, "amd", "eval", *args], input=json.dumps(original),
                    capture_output=True, text=True, timeout=60
                )
                if (control.returncode != 1 or
                        not json.loads(control.stderr)["err"].endswith(" expected output mismatches")):
                    raise SystemExit(f"{target} {key} unexpected default shuffle result: {control}")
            result = subprocess.run(
                [cli, "amd", "eval", *args], input=json.dumps(case),
                capture_output=True, text=True, timeout=60
            )
            if result.returncode:
                error = json.loads(result.stderr)
                reason = error["err"]
                # Any decoder, simulator, interpreter or comparison failure is fatal.
                if (result.returncode != 1 or error.get("stage") != "amd" or
                        not reason.startswith(("unsupported ", "requires "))):
                    raise SystemExit(f"{target} {key}: {error}")
                failed.add(key)
                reasons[reason] += 1
                continue
            out = json.loads(result.stdout)
            if not (out["ok"] and out["specialized"] and out["simulated"] and
                    not out["hardware"] and out["code_bytes"] > 0 and
                    out["zero_inactive_down"] == zero_down and
                    out["required_grid"] == case.get("grid", [1, 1, 1])):
                raise SystemExit(f"{target} {key}: {out}")
            verified += 1
            passed.add(key)
        cohorts[suite.__name__] = {"cases": total, "verified": verified}

    passed -= failed
    union = emitted | passed
    empty = sum(row["stage"] == "minimal_exit" for row in rows)
    label = "opt-in zero-fill" if zero_down else "launch-specialized"
    print(target, label, len(passed), "combined", len(union), "/", len(rows), flush=True)
    return {
        "cohorts": cohorts,
        "distinct_entries": len(passed | failed),
        "verified_entries": len(passed),
        "case_rejections": dict(sorted(reasons.items())),
        "new": sorted(passed - emitted),
        "overlap": sorted(passed & emitted),
        "combined": len(union),
        "combined_percent": round(100 * len(union) / len(rows), 2),
        "combined_computational": len(union) - empty,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--cli", type=Path, default=ROOT / "target/release/fabimacptx")
    parser.add_argument("--record", action="store_true", help="replace the checked-in report")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "benchmarks/cuda"))
    pin = json.loads(PIN.read_text())
    result = {key: pin[key] for key in ("samples", "nvcc", "entries", "entry_set_sha256")}
    result["block_x"] = 64
    result["hardware"] = False
    for target in ("gfx942", "gfx950"):
        previous = set()
        result[target] = []
        for stage in ("baseline", "p4", "p5", "p6"):
            summary, previous, rows = scan(args.cli, args.corpus, target, stage, pin, previous)
            result[target].append(summary)
        result[target + "_without_expected_case"] = replay(args.cli, args.corpus, target, previous)
        fixed = specialize(args.cli, args.corpus, target, previous, rows)
        result[target + "_launch_specialized"] = fixed
        result[target + "_opt_in_zero_down"] = specialize(
            args.cli, args.corpus, target, previous.union(fixed["new"]), rows, zero_down=True
        )
        tiles = subprocess.check_output(
            [args.cli, "amd", "coverage", ROOT / "examples/ptx", "--target", target], text=True
        )
        standalone = [r for r in map(json.loads, tiles.splitlines()) if r["file"].startswith("tensor_")]
        if not standalone or not all(r["differential"] for r in standalone):
            raise SystemExit(f"{target} tensor check failed: {standalone}")
        result[target + "_standalone_tiles"] = {
            r["file"]: {"schedule": r["stage"], "code_bytes": r["bytes"]} for r in standalone
        }
    if args.record:
        REPORT.write_text(json.dumps(result, indent=2) + "\n")
    elif result != json.loads(REPORT.read_text()):
        raise SystemExit("AMD coverage report changed. Inspect the entries before using --record.")


if __name__ == "__main__":
    main()
