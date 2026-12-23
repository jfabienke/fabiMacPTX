#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Measure a fixed AMD compiler build and prepare its guarded hardware replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import shutil
import statistics
from pathlib import Path
import subprocess
import time

import package_corpus
from package_corpus import corpus


STEPS = ("baseline", "integer operands", "direct VCC select", "cached booleans",
         "integer identities and shifts", "uniform SGPR sources", "batch LDS clear",
         "paired parameter loads", "local expression reuse", "split pair lifetimes")


P1_STEPS = ("P0 final", "inline comparisons", "predicate propagation", "reuse constants",
            "merge EXEC regions", "integer range proofs", "boolean simplification", "copy coalescing")


P2_STEPS = ("P1 final", "last-use reuse", "rematerialization", "pressure-aware expression reuse",
            "deferred VMEM waits", "redundant load elimination", "scalar parameters", "wide kernarg loads")


P10_STEPS = ("P3 final", "uniform parameter loads", "direct uniform operands", "reuse existing scalar loads")


P3_STEPS = ("P2 final", "three-input logic", "three-input address arithmetic", "independent VALU scheduling")


def compile_command(cli, directory, source, block, zero):
    cmd = [cli, "amd", "compile", directory/source["file"], "--entry",
           source["entry"], "--target", "gfx950", "--block", ",".join(map(str, block))]
    if not source["bytes"]:
        cmd.append("--reusable")
    if zero:
        cmd.append("--zero-inactive-down")
    return cmd


def read_steps(root, steps=STEPS):
    builds = []
    for i in range(len(steps)):
        rows = [json.loads(r) for r in (root/f"step{i}.jsonl").read_text().splitlines()]
        ids = {r["id"] for r in rows}
        if (len(rows) != 744 or len(ids) != 744 or len({r["key"] for r in rows}) != 634
                or corpus.sha("\n".join(sorted(ids)).encode()) != json.loads(corpus.REPORT.read_text())["fixture_sha256"]):
            raise ValueError(f"unrecognized step {i}")
        profiles = {}
        for r in rows:
            key = (r["key"], tuple(r["block"]), r["zero"])
            if (not r["passed"] or r["target"] != "gfx950"
                    or profiles.setdefault(key, r)["hsaco_fnv1a64"] != r["hsaco_fnv1a64"]):
                raise ValueError((key, i))
        if len(profiles) != 653 or (builds and profiles.keys() != builds[0].keys()):
            raise ValueError(f"profile drift in step {i}")
        builds.append(profiles)
    return builds


def top_profiles(baseline):
    # One profile per entry. Fix selection from the baseline before timing.
    chosen = {}
    for key in sorted(baseline, key=lambda k: -baseline[k]["code_bytes"]):
        chosen.setdefault(key[0], key)
        if len(chosen) == 5:
            break
    return chosen


def time_builds(root, directory, steps):
    builds = read_steps(root, steps)
    index = corpus.inventory(root/"cli0", directory, "gfx950", json.loads(corpus.PIN.read_text()))
    chosen = top_profiles(builds[0])
    with (root/"compile.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile_id", "step", "round", "wall_us"])
        for entry, key in chosen.items():
            samples = [[] for _ in builds]
            for trial in range(6):
                for j in range(len(builds)):
                    i = (j + 3*trial) % len(builds)
                    cmd = compile_command(root/f"cli{i}", directory, index[entry], key[1], key[2])
                    start = time.monotonic_ns()
                    p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL,
                                       timeout=600, check=True)
                    elapsed = (time.monotonic_ns()-start)//1000
                    r = builds[i][key]
                    if json.loads(p.stdout)["hsaco_fnv1a64"] != r["hsaco_fnv1a64"]:
                        raise ValueError((entry, i))
                    if trial:
                        writer.writerow([r["id"], i, trial, elapsed])
                        samples[i].append(elapsed)
            stream.flush()
            print(entry, [statistics.median(s) for s in samples], flush=True)


def summarize(root, steps):
    builds = read_steps(root, steps)
    fields = ("code_bytes", "instructions", "waits", "vgprs", "sgprs", "lds_bytes")
    with (root/"measurements.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["step", "change", "profiles", "changed_objects", "smaller", "larger",
                         *fields, "bytes_delta", "instructions_delta", "waits_delta", "vgprs_delta"])
        for i, current in enumerate(builds):
            prior = builds[max(0, i-1)]
            sizes = [r["code_bytes"] - prior[k]["code_bytes"] for k, r in current.items()]
            changed = sum(r["hsaco_fnv1a64"] != prior[k]["hsaco_fnv1a64"] for k, r in current.items())
            totals = [sum(r[f] for r in current.values()) for f in fields]
            deltas = [sum(r[f] - prior[k][f] for k, r in current.items()) for f in fields[:4]]
            writer.writerow([i, steps[i], len(current), changed, sum(x < 0 for x in sizes),
                             sum(x > 0 for x in sizes), *totals, *deltas])
    # Keep entry-level regressions visible even when the totals improve.
    with (root/"profiles.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["entry", "block", "zero_inactive_down", "baseline_fnv1a64", "final_fnv1a64",
                         *[f"{name}_{phase}" for name in fields[:4] for phase in ("before", "after")]])
        for key in sorted(builds[0]):
            before, after = builds[0][key], builds[-1][key]
            writer.writerow([key[0], "x".join(map(str, key[1])), int(key[2]), before["hsaco_fnv1a64"],
                             after["hsaco_fnv1a64"], *[r[f] for f in fields[:4] for r in (before, after)]])
    with (root/"compile.csv").open() as source, (root/"medians.csv").open("w", newline="") as output:
        timings = {}
        for row in csv.DictReader(source):
            key = row["profile_id"], int(row["step"]), int(row["round"])
            if key in timings or int(row["wall_us"]) <= 0:
                raise ValueError(f"invalid timing {key}")
            timings[key] = int(row["wall_us"])
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["profile_id", "entry", *[f"step{i}_us" for i in range(len(builds))]])
        for key in top_profiles(builds[0]).values():
            identity = builds[0][key]["id"]
            writer.writerow([identity, key[0], *[statistics.median(
                timings.pop((identity, i, trial)) for trial in range(1, 6)) for i in range(len(builds))]])
        if timings:
            raise ValueError("unexpected extra timings")


def memory_counts(root, steps):
    """Count verified machine instructions for each unique compiler profile."""
    builds = read_steps(root, steps)
    subprocess.run(["cargo", "build", "--release", "--offline", "-p", "amd-codegen",
                    "--example", "memory_counts"], cwd=corpus.ROOT, check=True,
                   env=dict(os.environ, CARGO_TARGET_DIR=str(corpus.ROOT/"target")))
    tool = corpus.ROOT/"target/release/examples/memory_counts"
    rows = []
    for i, profiles in enumerate(builds):
        folder = root/f"run{i}"
        cases = json.loads((folder/"manifest.json").read_text())["cases"]
        paths = {c["id"]: folder/f"{c['index']:03}/program.hsaco" for c in cases}
        inputs = "".join(f"{paths[r['id']]}\n" for r in profiles.values())
        report = json.loads(subprocess.run([tool], input=inputs, capture_output=True,
                                           text=True, check=True).stdout)
        if report["profiles"] != len(profiles):
            raise ValueError(f"missing profiles in step {i}")
        rows.append(dict(step=i, **report))
    with (root/"memory.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, nargs="?")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--p1", action="store_true", help="use the P0 final build and seven P1 steps")
    group.add_argument("--p10", action="store_true", help="compare uniform scalarization against P3")
    group.add_argument("--p3", action="store_true", help="use the P2 final build and three P3 steps")
    group.add_argument("--p2", action="store_true", help="use the P1 final build and seven P2 steps")
    parser.add_argument("--memory", action="store_true", help="decode memory counters from exported objects")
    parser.add_argument("--summary", action="store_true", help="summarize the per-step measurements")
    parser.add_argument("--time", action="store_true", help="time all measured compiler builds")
    parser.add_argument("--build", action="store_true", help="build the selected pass prefix")
    parser.add_argument("--root", type=Path, default=corpus.ROOT/"target/amd-steps")
    parser.add_argument("--directory", type=Path, default=corpus.ROOT/"target/cuda-corpus")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    steps, prefix = (P10_STEPS, 26) if args.p10 else (P3_STEPS, 23) if args.p3 else (P2_STEPS, 16) if args.p2 else (P1_STEPS, 9) if args.p1 else (STEPS, 0)
    if prefix and args.root == corpus.ROOT/"target/amd-steps":
        args.root = corpus.ROOT/"target"/("amd-p10" if args.p10 else "amd-p3" if args.p3 else "amd-p2" if args.p2 else "amd-p1")
    if args.time or args.summary or args.memory:
        if args.step is not None or args.build or args.export or sum((args.time, args.summary, args.memory)) > 1:
            parser.error("use --time, --memory or --summary on existing builds")
        if args.memory:
            return memory_counts(args.root, steps)
        if args.summary:
            return summarize(args.root, steps)
        return time_builds(args.root, args.directory, steps)
    if args.step not in range(len(steps)):
        parser.error(f"specify a step from 0 to {len(steps)-1}")
    cli = args.root / f"cli{args.step}"
    if args.build:
        args.root.mkdir(parents=True, exist_ok=True)
        if cli.exists():
            parser.error(f"{cli} already exists")
        subprocess.run(["cargo", "build", "--release", "--offline", "-p", "fabimacptx-cli",
                        "--features", "hardware-fixtures"], cwd=corpus.ROOT, check=True,
                       env=dict(os.environ, FABIMACPTX_AMD_STEP=str(args.step + prefix), CARGO_TARGET_DIR=str(corpus.ROOT/"target")))
        shutil.copy2(corpus.ROOT/"target/release/fabimacptx", cli)
    path = args.root / f"step{args.step}.jsonl"
    if path.exists() or (args.export and (args.root/f"run{args.step}").exists()):
        parser.error("use a fresh output directory for each campaign")
    pin = json.loads(corpus.PIN.read_text())
    index = corpus.inventory(cli, args.directory, "gfx950", pin)
    jobs = corpus.fixtures(args.directory, index)
    signature = corpus.sha("\n".join(sorted(j[1] for j in jobs)).encode())
    if signature != json.loads(corpus.REPORT.read_text())["fixture_sha256"]:
        raise ValueError("unexpected fixtures")

    def build(job):
        key, identity, body, _ = job
        case = json.loads(body)
        source = index[key]
        block = case.get("block", [1, 1, 1])
        cmd = compile_command(cli, args.directory, source, block,
                              case.get("inactive_shuffle_down") == "zero")
        start = time.monotonic_ns()
        p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=600)
        elapsed = (time.monotonic_ns()-start)//1000
        if p.returncode:
            raise RuntimeError((key, p.stderr[:300]))
        out = json.loads(p.stdout)
        if (not out["ok"] or out["specialized"] or out["required_grid"] is not None
                or out["zero_inactive_down"] != (case.get("inactive_shuffle_down") == "zero")
                or out["logical_block"] != block or "gfx950" not in out["target"]
                or out["schedule"] != (source["stage"] if source["bytes"] else "reusable")):
            raise ValueError(key)
        fields = ("hsaco_fnv1a64", "code_bytes", "instructions", "waits", "vgprs", "sgprs", "lds_bytes")
        return dict(key=key, id=identity, target="gfx950", passed=True, block=block,
                    zero=out["zero_inactive_down"], wall_us=elapsed, **{k:out[k] for k in fields})

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(build, jobs))
    profiles = {}
    for r in rows:
        key = (r["key"], tuple(r["block"]), r["zero"])
        if profiles.setdefault(key, r)["hsaco_fnv1a64"] != r["hsaco_fnv1a64"]:
            raise ValueError("inconsistent binary across launches")
    if len(profiles) != 653:
        raise ValueError("unexpected profiles")
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(args.step, len(rows), len(profiles),
          {k:sum(r[k] for r in profiles.values()) for k in ("code_bytes","instructions","waits","vgprs","sgprs","lds_bytes")},
          flush=True)
    if args.export:
        package_corpus.export(args.directory, args.root/f"run{args.step}", cli, path)
        print("verified", args.step, flush=True)


if __name__ == "__main__":
    main()
