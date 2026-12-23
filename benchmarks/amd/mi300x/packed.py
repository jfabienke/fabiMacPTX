#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""gfx950 FP32 elementwise comparison using the guarded HIP event harness."""
import json
from pathlib import Path
import statistics
import struct
import sys

import fp64
import pointwise

OUT = Path("target/amd-p8")
OPS = {"add": 1, "mul": 1, "fma": 2, "chain": 24}
SIZES = (65536, 16777216)
MODES = ("scalar", "wide", "packed")


def check_cases(cases):
    expected = {f"{op}_{n}_{m}" for op in OPS for n in SIZES for m in MODES}
    if len(cases) != len(expected) or {q["name"] for q in cases} != expected:
        raise ValueError("incomplete FP32 controls")
    for q in cases:
        _, n, mode = q["name"].split("_")
        width = 1 if mode == "scalar" else 4
        if (q["input"], q["output"], q["unit_bytes"], q["block"], q["grid"]) != (
                int(n), int(n), 4, 128, int(n)//(128*width)):
            raise ValueError("invalid pointwise geometry")


def metrics(case, asm):
    name = case["name"]
    op, _, mode = name.split("_")
    chain = 12 if op == "chain" else 1
    opcode = "fma" if op == "chain" else op
    count = {"scalar": 1, "wide": 4, "packed": 2}[mode] * chain
    prefix = "v_pk_" if mode == "packed" else "v_"
    if ("<unknown>" in asm or "s_endpgm" not in asm
            or asm.count(prefix + opcode + "_f32") != count
            or asm.count("global_load_dwordx4") != (0 if mode == "scalar" else 2)
            or asm.count("global_store_dwordx4") != int(mode != "scalar")):
        raise ValueError(name)
    waves = case["grid"] * case["block"] // 64
    return dict(**case, wave_alu=waves*count, wave_insts=waves*case["insts"])


def buffers(case):
    op, size, _ = case["name"].split("_")
    # Keep every intermediate exactly representable through all 180 updates.
    x = [-1 if j % 3 == 0 else 1 for j in range(256)]
    y = [2*j-255 for j in range(256)]

    def repeat(v):
        return struct.pack("<256f", *v) * (int(size)//256)

    def expected(t):
        values = y.copy()
        for _ in range(t*(12 if op == "chain" else 1)):
            if op == "add":
                values = [a+b for a, b in zip(x, values)]
            elif op == "mul":
                values = [a*b for a, b in zip(x, values)]
            else:
                values = [a*b+a for a, b in zip(x, values)]
        return repeat(values)
    return repeat(x), repeat(y), expected, OPS[op]*int(size)


def validate(report):
    cases = report["manifest"]["cases"]
    check_cases(cases)
    rows = report["rows"]
    if [r["name"] for r in rows] != [q["name"] for q in cases + cases[::-1]]:
        raise ValueError("missing sweeps")
    for r in rows:
        op, size, _ = r["name"].split("_")
        if (r["flops"] != OPS[op]*int(size) or r["batch"] != 10
                or len(r["ns"]) != fp64.SAMPLES or any(type(t) is not int or t <= 0 for t in r["ns"])):
            raise ValueError("invalid packed trial")


def report_times(report):
    validate(report)
    rows = report["rows"]
    times = {a["name"]: statistics.mean([statistics.median(a["ns"]), statistics.median(b["ns"])])
             for a, b in zip(rows[:len(rows)//2], reversed(rows))}
    for key, ns in times.items():
        name = key.rsplit("_", 1)[0]
        print(f"{key:32} {ns:.1f} ns  {times[name+'_scalar']/ns:.3f}x vs scalar  "
              f"{times[name+'_wide']/ns:.3f}x vs wide")


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        pointwise.package(OUT, "packed", metrics, check_cases)
    elif sys.argv[1:] == ["--live"]:
        check_cases(json.loads((fp64.HERE / "manifest.json").read_text())["cases"])
        fp64.live(buffers, validate)
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        report_times(json.loads(Path(sys.argv[2]).read_text()))
    else:
        sys.exit("Use --package locally, --live on MI350X or --report results.json")
