"""Measure build requests and offline packaging costs on the same six Metal kernels."""
import argparse
import csv
import json
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import air_metal as bench
from fixture_runner import digest, encode
import scaling
from silicon import arena, require

PLAN = [(label, n) for label, n in bench.SMALL if label != "batch_sum"]
LOOP_PLAN = PLAN + [("row_sum", n) for n in scaling.CASES["row_sum"][1:]]
BACKENDS = ("air", "bypass", "metal", "metallib")
ROUNDS = 7


def schedule(rounds, stage=None):
    plan = LOOP_PLAN if stage else PLAN
    for trial in range(1, rounds+1):
        for i, (label, n) in enumerate(plan if trial % 2 else reversed(plan)):
            start = (i+trial-1) % len(BACKENDS)
            for fresh in (False, True) if (i+trial) % 2 else (True, False):
                yield label, n, trial, fresh, BACKENDS[start:]+BACKENDS[:start]


def compile_object(directory, toolchain, sdk, label, entry, reverse):
    # Both prebuilt paths start with identical AIR bytes. Keep external tools
    # and file I/O outside the in-process library / shader timers.
    msl = directory/"scaling.metal"
    source = bench.METAL.read_text().replace(f"KERNEL({label})", f"KERNEL({entry})")
    msl.write_text(source)
    obj = msl.with_suffix(".air")
    ll = msl.with_suffix(".ll")
    lib = msl.with_suffix(".metallib")
    times = {}

    def timed(stage, cmd):
        start = perf_counter_ns()
        subprocess.run(cmd, check=True)
        times[stage] = perf_counter_ns()-start

    timed("metal", [toolchain/"metal", "-isysroot", sdk, "-fno-fast-math",
                    f"-fmodules-cache-path={bench.OUT.resolve()}/modules", "-c", msl, "-o", obj])
    steps = [("llvm_dis", ["llvm-dis", obj, "-o", ll]),
             ("metallib", [toolchain/"metallib", obj, "-o", lib])]
    for stage, cmd in reversed(steps) if reverse else steps:
        timed(stage, cmd)
    return ll, lib, times, digest(obj.read_bytes())


def measure(toolchain, sdk, rounds, stage=None):
    pins = bench.reviewed(stage=stage)
    compiler = bench.directory(stage)/"release/examples/compile_scaling"
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        # Warm the external tools and Metal header cache before recording.
        compile_object(directory, toolchain, sdk, PLAN[0][0], PLAN[0][0], False)
        for label, n, trial, fresh, order in schedule(rounds, stage):
            case, _ = scaling.fixture(label, n)
            mem, ranges, expected = arena(case)
            data = encode(dict(case, buffer_guards=True))
            path = directory/"case.json"
            path.write_bytes(data)
            pin = pins[f"{label}-{n}"]
            require(digest(data) == pin["evidence"]["guarded_case_sha256"] and
                    digest(expected) == pin["evidence"]["arena_sha256"], "case changed")
            # Use disjoint fresh names so one Apple path cannot prime the other.
            entry = label+"_"+secrets.token_hex(8) if fresh else label
            runtime = label+"_"+secrets.token_hex(8) if fresh else label
            ll, lib, times, obj = compile_object(directory, toolchain, sdk, label, entry, fresh == (trial % 2 == 0))
            row = dict(label=label, size=n, round=trial, fresh=fresh, entry=entry,
                       runtime=runtime, order=order, tools_ns=times, object_sha256=obj,
                       pin=digest(encode(pin)))
            for backend in order:
                if backend in ("air", "bypass"):
                    result = scaling.run.execute([compiler, ll, entry, path, entry,
                                                  "--cache" if backend == "air" else "--bypass"])
                    result["si_sha256"] = digest(bytes.fromhex(result.pop("code")))
                else:
                    packaged = backend == "metallib"
                    result = bench.control(label, case, mem, ranges, expected, 1,
                                           lib if packaged else None, entry if packaged else runtime)
                row[backend] = result
            validate(row, pin)
            print(encode(row).decode(), flush=True)


def validate(row, pin):
    require(row["pin"] == digest(encode(pin)) and len(row["object_sha256"]) == 64
            and set(row["tools_ns"]) == {"metal", "metallib", "llvm_dis"}
            and all(type(t) is int and t > 0 for t in row["tools_ns"].values()), "bad build identity")
    for key in BACKENDS:
        sample = row[key]
        rust = key in ("air", "bypass")
        if rust:
            hits = 22 if key == "air" else 0
            require(sample["si_sha256"] == pin["evidence"]["trace"]["si_sha256"]
                    and sample["usc"] == pin["bindings"]["usc_hex"]
                    and all(sample[k+"_hits"] == hits and sample[k+"_misses"] == 23-hits
                            for k in ("parse", "compile")), "changed AIR shader or cache behavior")
        else:
            packaged = key == "metallib"
            require(sample["dev"] == "Apple M1 Ultra" and sample["verified"] is True
                    and sample["entry"] == sample["next"] == row["entry" if packaged else "runtime"]
                    and sample["metallib"] is packaged and not sample["fixed_width"]
                    and not sample["tiled"] and not sample["paired"], "wrong Metal pipeline")
        builds = sample["builds_ns"]
        require(len(builds) == 23 and all(len(vals) == (2 if rust else 3)
                and all(type(n) is int and n > 0 for n in vals) for vals in builds),
                "incomplete build timings")


def summarize(rows, pins, stage=None):
    groups = {}
    seen = set()
    for spec, row in zip(schedule(ROUNDS, stage), rows, strict=True):
        label, n, trial, fresh, order = spec
        require((row["label"], row["size"], row["round"], row["fresh"], tuple(row["order"])) == spec,
                "unexpected build order")
        for entry in (row["entry"], row["runtime"]):
            if fresh:
                require(entry.startswith(label+"_") and len(entry) == len(label)+17 and entry not in seen,
                        "reused fresh entry")
                seen.add(entry)
            else:
                require(entry == label, "incorrect original entry")
        validate(row, pins[f"{label}-{n}"])
        groups.setdefault((label, n, fresh), []).append(row)
    for (label, n, fresh), group in groups.items():
        for phase, selection in (("first", slice(0, 1)), ("repeat", slice(1, 22))):
            result = dict(label=label, initial="fresh" if fresh else "original", phase=phase)
            if stage:
                result["size"] = n
            for key in BACKENDS:
                def timing(stage, backend=key):
                    return median(median(stage(v) for v in r[backend]["builds_ns"][selection])
                                  for r in group)/1000

                result[key+"_us"] = timing(sum)
                result[key+"_backend_us"] = timing(lambda v: sum(v[1:]))
                result[key+"_input_us"] = timing(lambda v: v[0])
            for key in ("metallib", "metal"):
                result[key+"_over_air"] = round(result[key+"_us"]/result["air_us"], 5)
            if phase == "first":
                for tool in ("metal", "llvm_dis", "metallib"):
                    result[tool+"_tool_us"] = median(r["tools_ns"][tool] for r in group)/1000
                for path, tool in (("air", "llvm_dis"), ("metallib", "metallib")):
                    result[path+"_from_object_us"] = median(
                        r["tools_ns"][tool]+sum(r[path]["builds_ns"][0]) for r in group)/1000
                    result[path+"_from_source_us"] = median(
                        r["tools_ns"]["metal"]+r["tools_ns"][tool]+sum(r[path]["builds_ns"][0])
                        for r in group)/1000
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=bench.STAGES, help="time each distinct O3 shader")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--measure", action="store_true")
    task.add_argument("--smoke", action="store_true")
    task.add_argument("--summary", type=Path)
    parser.add_argument("--toolchain", type=Path)
    args = parser.parse_args()
    if args.summary:
        table = list(summarize(map(json.loads, args.summary.read_bytes().splitlines()),
                               bench.reviewed(stage=args.stage), args.stage))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    else:
        directory = args.toolchain or Path(subprocess.check_output(
            ["xcrun", "--find", "metal"], text=True).strip()).parent
        root = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
        measure(directory.resolve(), root, 1 if args.smoke else ROUNDS, args.stage)
