#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""gfx950 wrapping sums across independent half waves and native full waves."""
import json
from pathlib import Path
import statistics
import struct
import sys

import fp64
import pointwise

SIZES = (65536, 16777216)
MODES = ("readlane", "butterfly", "dpp", "register")


def check_cases(cases):
    expected = {f"sum{w}_{n}_{m}" for w in (32, 64) for n in SIZES for m in MODES}
    if len(cases) != len(expected) or {q["name"] for q in cases} != expected:
        raise ValueError("incomplete subgroup controls")
    for q in cases:
        n = int(q["name"].split("_")[1])
        if (q["input"], q["output"], q["unit_bytes"], q["block"], q["grid"], q["metric"]) != (
                n, n, 4, 256, n//256, "elements"):
            raise ValueError("invalid subgroup launch")


def metrics(case, asm):
    width, _, mode = case["name"].split("_")
    dpp = asm.count("v_add_u32_dpp")
    swap = asm.count("v_permlane")
    ds = asm.count("ds_bpermute_b32")
    if (dpp != (4 if mode in ("dpp", "register") else 0)
            or swap != ((2 if width == "sum64" else 1) if mode == "register" else 0)
            or ds != {"readlane": 0, "butterfly": 5, "dpp": 1, "register": 0}[mode]):
        raise ValueError("unexpected reduction schedule")
    return dict(**case, metric="elements", dpp=dpp, swap=swap, ds=ds, nops=asm.count("s_nop"))


def buffers(case):
    op, size, _ = case["name"].split("_")
    width, n = int(op[3:]), int(size)
    # Use distinct 32-lane halves and exercise wrapping in every wave.
    x = [(j*j ^ (j*123456789)) & 0xffffffff for j in range(4096)]
    sums = []
    for i in range(0, len(x), width):
        sums.extend([sum(x[i:i+width]) & 0xffffffff]*width)
    data = struct.pack("<4096I", *x) * (n//len(x))
    ref = struct.pack("<4096I", *sums) * (n//len(x))
    return data, b"\x5a"*(4*n), lambda _: ref, n


def validate(report):
    cases = report["manifest"]["cases"]
    check_cases(cases)
    if [r["name"] for r in report["rows"]] != [c["name"] for c in cases+cases[::-1]]:
        raise ValueError("incomplete sweeps")
    for row in report["rows"]:
        n = int(row["name"].split("_")[1])
        if (row["elements"] != n or row["batch"] != 10 or len(row["ns"]) != fp64.SAMPLES
                or any(type(t) is not int or t <= 0 for t in row["ns"])):
            raise ValueError("invalid subgroup trial")


def report_times(report):
    validate(report)
    rows = report["rows"]
    times = {a["name"]: statistics.mean([statistics.median(a["ns"]), statistics.median(b["ns"])])
             for a, b in zip(rows[:len(rows)//2], reversed(rows))}
    for key, ns in times.items():
        name = key.rsplit("_", 1)[0]
        print(f"{key:32} {ns:.1f} ns  {times[name+'_butterfly']/ns:.3f}x vs butterfly")


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        pointwise.package(Path("target/amd-p9"), "lanes", metrics, check_cases)
    elif sys.argv[1:] == ["--live"]:
        check_cases(json.loads((fp64.HERE / "manifest.json").read_text())["cases"])
        fp64.live(buffers, validate)
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        report_times(json.loads(Path(sys.argv[2]).read_text()))
    else:
        sys.exit("Use --package locally, --live on MI350X or --report results.json")
