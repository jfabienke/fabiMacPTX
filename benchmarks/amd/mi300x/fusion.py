#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Time whole FP32 chains, including repeated dispatch of the separate control."""
import json
from pathlib import Path
import statistics
import struct
import sys

import fp64
import pointwise

LENGTHS = (2, 4)
SIZES = (65536, 16777216)
MODES = ("separate", "fused", "reuse")


def check_cases(cases):
    expected = {f"chain{k}_{n}_{m}" for k in LENGTHS for n in SIZES for m in MODES}
    if len(cases) != len(expected) or {q["name"] for q in cases} != expected:
        raise ValueError("incomplete fusion sweep")
    for case in cases:
        chain, n, mode = case["name"].split("_")
        launches = int(chain[5:]) if mode == "separate" else 1
        if (case["input"], case["output"], case["unit_bytes"], case["grid"],
                case["block"], case["launches"]) != (int(n), int(n), 4, int(n)//512, 128, launches):
            raise ValueError("invalid fusion geometry or dispatch count")


def metrics(case, asm):
    chain, n, _ = case["name"].split("_")
    launches = case["launches"]
    ops = int(chain[5:])//launches
    if (any(asm.count("v_pk_"+k+"_f32") != 2*ops for k in ("add", "mul", "fma"))
            or asm.count("global_load_dwordx4") != 2 or asm.count("global_store_dwordx4") != 1):
        raise ValueError("unexpected arithmetic or memory traffic")
    return dict(case, requested_bytes=12*int(n)*launches,
                wave_insts=case["grid"]*2*launches*case["insts"])


def buffers(case):
    chain, size, _ = case["name"].split("_")
    length = int(chain[5:])
    x = [-1 if j % 3 == 0 else 1 for j in range(256)]
    y = [2*j-255 for j in range(256)]

    def repeat(v):
        return struct.pack("<256f", *v) * (int(size)//256)

    def expected(t):
        # x = +/-1 gives y' = y + 1 + x exactly at every stage.
        return repeat([v+t*length*(1+a) for a, v in zip(x, y)])
    return repeat(x), repeat(y), expected, 4*length*int(size)


def validate(report):
    cases = report["manifest"]["cases"]
    check_cases(cases)
    rows = report["rows"]
    if [r["name"] for r in rows] != [q["name"] for q in cases + cases[::-1]]:
        raise ValueError("incomplete sweeps")
    for row in rows:
        chain, n, _ = row["name"].split("_")
        if (row["batch"] != 10 or row["flops"] != 4*int(chain[5:])*int(n)
                or len(row["ns"]) != fp64.SAMPLES or any(type(t) is not int or t <= 0 for t in row["ns"])):
            raise ValueError("invalid chain timing")


def report_times(report):
    validate(report)
    rows = report["rows"]
    times = {a["name"]: statistics.mean([statistics.median(a["ns"]), statistics.median(b["ns"])])
             for a, b in zip(rows[:len(rows)//2], reversed(rows))}
    for key, ns in times.items():
        name = key.rsplit("_", 1)[0]
        print(f"{key:32} {ns:.1f} ns/chain  {times[name+'_separate']/ns:.3f}x vs separate  "
              f"{times[name+'_fused']/ns:.3f}x vs fused")


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        pointwise.package(Path("target/amd-p13"), "fusion", metrics, check_cases)
    elif sys.argv[1:] == ["--live"]:
        check_cases(json.loads((fp64.HERE / "manifest.json").read_text())["cases"])
        fp64.live(buffers, validate, lambda case: case["launches"])
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        report_times(json.loads(Path(sys.argv[2]).read_text()))
    else:
        sys.exit("Use --package locally, --live on MI350X or --report results.json")
