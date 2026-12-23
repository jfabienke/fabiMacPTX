#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""MI350X unscaled native matrix throughput for exact signed fixtures."""
import json
from pathlib import Path
import re
import statistics
import struct
import sys

import fp64
import pointwise

FORMATS = {"f16": (32, 16, 2), "i8": (64, 8, 2), "f8": (128, 8, 4),
           "f6": (128, 6, 6), "f4": (128, 4, 2)}
SIZES = (512, 1024, 2048)


def check_cases(cases):
    expected = {f"gemm_{n}_{fmt}": (n, bits) for n in SIZES
                for fmt, (_, bits, _) in FORMATS.items()}
    if len(cases) != len(expected) or {c["name"] for c in cases} != expected.keys():
        raise ValueError("incomplete low-precision comparison")
    for c in cases:
        n, bits = expected[c["name"]]
        if (c["n"], c["grid"], c["block"], c["unit_bytes"], c["input"], c["output"]) != (
                n, n*n//256, 64, 1, n*n*bits//4, n*n*4):
            raise ValueError("invalid matrix dimensions")


def metrics(case, asm):
    fmt = case["name"].split("_")[-1]
    k, bits, loads = FORMATS[fmt]
    n = case["n"]
    op = "i32_16x16x64_i8" if fmt == "i8" else (
        "f32_16x16x32_f16" if fmt == "f16" else "f32_16x16x128_f8f6f4")
    selector = {"f6": "2", "f4": "4"}.get(fmt)
    count = re.search(r"s_mov_b32 s9, (\d+)\s", asm)
    if (asm.count("v_mfma_") != 1 or "v_mfma_" + op not in asm
            or asm.count("global_load_dword") != loads
            or asm.count("s_cbranch_scc1") != 1 or not count or int(count[1])+1 != n//k
            or re.findall(r"cbsz:(\d+) blgp:(\d+)", asm) != ([(selector, selector)] if selector else [])):
        raise ValueError("unexpected MFMA loop")
    waves = case["grid"] * (n//k)
    return dict(case, wave_mfma=waves, wave_loads=loads*waves,
                requested_input_bytes=waves*2*16*k*bits//8)


def expected(n, integer):
    # A permutes the rows of B. Evaluate independently of fragment packing.
    codes = [struct.pack("<i" if integer else "<f", x) for x in (1, -1)]
    rows = [b"".join(codes[(71*k+13*j+k*j) % 17 < 8] for j in range(n)) for k in range(17)]
    return b"".join(rows[((131*i+n-1) % n) % 17] for i in range(n))


def buffers(case):
    n = case["n"]
    x = (fp64.HERE / (case["name"]+".bin")).read_bytes()
    y = expected(n, case["name"].endswith("_i8"))
    return x, b"\x5a"*len(y), lambda _: y, 2*n**3


def validate(report):
    cases = report["manifest"]["cases"]
    check_cases(cases)
    rows = report["rows"]
    if len(rows) != 2*len(cases):
        raise ValueError("incomplete sweeps")
    for row, case in zip(rows, cases + cases[::-1]):
        if (row["name"] != case["name"] or row["batch"] != 1
                or row["flops"] != 2*case["n"]**3 or len(row["ns"]) != fp64.SAMPLES
                or any(type(t) is not int or t <= 0 for t in row["ns"])):
            raise ValueError("invalid low-precision trial")


def report_times(report):
    validate(report)
    rows = report["rows"]
    times = {a["name"]: statistics.mean([statistics.median(a["ns"]), statistics.median(b["ns"])])
             for a, b in zip(rows[:len(rows)//2], reversed(rows))}
    for name, ns in times.items():
        _, n, fmt = name.split("_")
        unit = "TOP/s" if fmt == "i8" else "TFLOP/s"
        print(f"{name:20} {2*int(n)**3/(ns*1000):8.3f} {unit}  "
              f"{times['gemm_'+n+'_f16']/ns:.3f}x vs FP16 time")


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        pointwise.package(Path("target/amd-p12"), "lowp", metrics, check_cases)
    elif sys.argv[1:] == ["--live"]:
        check_cases(json.loads((fp64.HERE / "manifest.json").read_text())["cases"])
        fp64.live(buffers, validate)
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        report_times(json.loads(Path(sys.argv[2]).read_text()))
    else:
        sys.exit("Use --package locally, --live on MI350X or --report results.json")
