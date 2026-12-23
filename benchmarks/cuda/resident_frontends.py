"""Gated resident-batch comparison for the reduction and matrix fixtures."""
import argparse
import json
import os
from pathlib import Path
from statistics import median, geometric_mean
import subprocess
import sys
import tempfile

import frontends as f
from frontend_access import fixture
from fixture_runner import digest, encode
from silicon import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metal"))
import adapter_pipeline

PLAN = [(label, n) for label, n in f.PLAN if label in ("row_sum", "batch_sum", "gemm", "gemm4")]
PINS = f.RESULTS / "resident-frontends.sha256"
VARIANTS = (*f.FORMATS, "metal-shared")
# The same strict Metal control used in results/air-immediates.jsonl.
LIBRARY_SHA256 = "89c5000cfa5213bbaded9ab6cfd9e6d0552f4931d607fbaf07b2bad2b52c6ed8"


ROW_PINS = f.RESULTS / "row-plan.sha256"
ROW_HASH = "08daa8f0297ecafb6fe0915b7d5a414131ea73f8d343cc3be2f787bf3a19db7a"
ROW_PLAN = [case for case in PLAN if case[0] == "batch_sum"]
PLANNED = tuple(fmt + "-plan" for fmt in f.FORMATS)


def row_pins():
    data = (f.RESULTS / "row-plan-pins.json").read_bytes()
    require(digest(data) == ROW_HASH, "changed physical launch evidence")
    return json.loads(data)


def inputs(plan=PLAN):
    pins = f.reviewed(canonical=True)
    for label, n in plan:
        key = f"{label}-{n}"
        refs = {fmt: pins[fmt][key] for fmt in f.FORMATS}
        args, limits, initial, expected = fixture(label, n, refs.values())
        require(initial[:int(args[5])] == expected[:int(args[5])], "input changed")
        yield label, n, refs, args, limits, initial, expected


def fingerprints(planned=False):
    # Bind the original source, both full arenas, grid, scalar, three offsets,
    # code, USC and uniforms. No data comes from the executable under test.
    physical = row_pins() if planned else {}
    for label, n, pins, args, _, initial, expected in inputs(ROW_PLAN if planned else PLAN):
        for fmt, original in pins.items():
            pin = physical[f"warp_rows-{n}"] if planned else original
            require(pin["evidence"]["arena_sha256"] == digest(expected), "physical reference mismatch")
            fields = [*args, original[fmt], digest(initial), digest(expected),
                      pin["evidence"]["trace"]["si_sha256"], pin["bindings"]["usc_hex"],
                      pin["bindings"]["uniform_hex"]]
            if planned:
                fields.append(str(n // 2048))
            yield f"{label}-{n} {fmt} {digest(' '.join(fields).encode())}"


def settings(mode, planned=False):
    if planned:
        variants = (*f.FORMATS, *PLANNED, "metal-shared")
        if mode == "qualify":
            return variants[:-1], ROW_PLAN, 1, 0, 0
        if mode == "smoke":
            return variants, ROW_PLAN[:1], 1, 2, 3
        require(mode == "bench", "unknown mode")
        return variants, ROW_PLAN, len(variants), 8, 15
    if mode == "qualify":
        return f.FORMATS, PLAN, 1, 0, 0
    if mode == "smoke":
        smallest = [case for case in PLAN if case[1] == min(n for k, n in PLAN if k == case[0])]
        return VARIANTS, smallest, 1, 2, 3
    require(mode == "bench", "unknown mode")
    return VARIANTS, PLAN, len(VARIANTS), 8, 15


def run(args):
    require(list(fingerprints()) == PINS.read_text().splitlines(), "changed reviewed fingerprints")
    if args.row_plan:
        require(list(fingerprints(True)) == ROW_PINS.read_text().splitlines(), "changed row fingerprints")
    live = args.mode != "qualify"
    start = f.live_host() if live else None
    variants, plan, rounds, group, reps = settings(args.mode, args.row_plan)
    if live:
        require(digest(args.library.read_bytes()) == LIBRARY_SHA256, "changed Metal control")
    with args.rows.open("x") as out, tempfile.TemporaryDirectory() as tmp:
        for i in range(rounds):
            print("round", i + 1, flush=True)
            for label, n, pins, values, limits, initial, expected in inputs(plan):
                for pos, fmt in enumerate(variants[i:] + variants[:i]):
                    if live:
                        require(f.health() == start, "recovery changed before launch")
                    if fmt == "metal-shared":
                        cmd = [args.metal, *values[:3], str(reps), *values[3:6], "--metallib", args.library]
                        env = dict(os.environ, KIR_MEASURE_LATENCY="1", KIR_BENCH_PIPELINE=fmt,
                                   KIR_BENCH_GROUP=str(group))
                        row = json.loads(subprocess.check_output(
                            cmd, env=env, input=initial + expected, timeout=120))
                        require(row.get("variant") == fmt and row.get("arena_bytes") == len(initial),
                                "unexpected Metal fixture or outdated benchmark client")
                        adapter_pipeline.measure(row, group, reps)
                    else:
                        source_fmt = fmt.removesuffix("-plan")
                        src = f.source(source_fmt, label)
                        require(digest(src) == pins[source_fmt][source_fmt], "changed source")
                        path = Path(tmp) / fmt
                        path.write_bytes(src)
                        flags = ["--live", str(group), str(reps)] if live else []
                        mode = "plan-resident" if fmt in PLANNED else "resident"
                        cmd = [args.timer, path, *values, mode, *flags]
                        row = json.loads(subprocess.check_output(cmd, input=initial + expected, timeout=120))
                        groups = n // 2048 if fmt in PLANNED else int(values[1])
                        require(row["groups"] == groups and row["bounds"] == limits
                                and row["count"] == (group if live else 0),
                                "wrong resident extents or dispatch count")
                    if live:
                        require(f.health() == start, "recovery changed after launch")
                    record = dict(label=label, n=n, variant=fmt, trial=i, position=pos, health=start,
                                  verified=row["verified"], count=row["count"], gpu_ns=row["gpu_ns"],
                                  group_ns=row["group_ns"], pins=f.CANONICAL)
                    if args.row_plan:
                        record.update(physical_groups=n // 2048 if fmt in PLANNED else n // 256,
                                      row_hash=ROW_HASH)
                    require(record["verified"] is True, "failed verification")
                    print(encode(record).decode(), file=out, flush=True)


def summarize(rows, mode, planned=False):
    live = mode != "qualify"
    variants, plan, rounds, group, reps = settings(mode, planned)
    require(len(rows) == rounds * len(variants) * len(plan), "incomplete run")
    health = rows[0]["health"]
    require((isinstance(health, list) and len(health) == 2 and
             all(type(t) is int and t >= 0 for t in health)) if live else health is None, "bad health")
    results = {}
    for row in rows:
        key = (row["label"], row["n"])
        i, pos = row["trial"], row["position"]
        fmt = row["variant"]
        require(key in plan and type(i) is int and 0 <= i < rounds and type(pos) is int
                and 0 <= pos < len(variants) and fmt == variants[(i + pos) % len(variants)]
                and row["verified"] is True and type(row["count"]) is int and row["count"] == group
                and row["health"] == health and row["pins"] == f.CANONICAL, "invalid sample")
        if planned:
            require(row["row_hash"] == ROW_HASH and row["physical_groups"] ==
                    row["n"] // (2048 if fmt in PLANNED else 256), "wrong physical launch")
        times = results.setdefault((key, fmt), {})
        require(i not in times, "duplicate trial")
        samples = [row[name] for name in ("group_ns", "gpu_ns")]
        require(all(isinstance(s, list) and len(s) == reps
                    and all(type(t) is int and t > 0 for t in s) for s in samples),
                "bad time")
        times[i] = [median(s)/group/1000 for s in samples] if live else []
    print(len(results), "qualified cases")
    if live:
        print("workload variant wall_us gpu_us")
        if planned:
            for case in plan:
                for fmt in variants:
                    print(case[1], fmt, *(f"{median(x):.3f}" for x in zip(*results[case, fmt].values())))
            return
        for name in ["all", *dict.fromkeys(label for label, _ in plan)]:
            for fmt in variants:
                values = [list(map(median, zip(*times.values()))) for ((label, _), v), times in results.items()
                          if fmt == v and (name == "all" or label == name)]
                print(name, fmt, *(f"{geometric_mean(x):.3f}" for x in zip(*values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pins", "qualify", "smoke", "bench"])
    parser.add_argument("rows", type=Path, nargs="?")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--row-plan", action="store_true")
    parser.add_argument("--timer", type=Path, default=Path("target/frontend-proof/build/release/examples/frontends"))
    parser.add_argument("--metal", type=Path, default=Path("target/frontend-proof/metal"))
    parser.add_argument("--library", type=Path, default=Path("target/air/bench/scaling.metallib"))
    args = parser.parse_args()
    if args.mode == "pins":
        print(*fingerprints(args.row_plan), sep="\n")
    else:
        if not args.rows:
            parser.error("provide a JSONL file")
        if args.run:
            run(args)
        summarize([json.loads(r) for r in args.rows.read_text().splitlines()], args.mode, args.row_plan)
