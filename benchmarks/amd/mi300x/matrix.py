#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""MI350X P3 through P7 and P11 cooperative matrix sweep. Share HIP validation and timing with P2."""
import csv
import ctypes as c
import functools
import io
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

import fp64

OUT = Path("target/amd-matrix")
SIZES = (512, 1024, 2048)
LOW = ("f32", "f16", "bf16")


HOLDOUT = ("p2", "auto", "blocked", "shared_mfma", *LOW)


P4 = ("k16", "k32", "k32single", "k32tile4", "k32tile4single")
P5 = P4 + ("wave", "staged", "direct", "reuse", "wavetile4", "reusetile4")


P6 = ("k16", "reuse", "reusetile4", "row", "rowtile4")
P7 = P6 + ("pipe", "piperow", "pipetile4", "piperowtile4")
P11 = P7 + ("piperowgroup", "piperowgrouptile4", "piperowgroupxor", "piperowgroupxortile4")
STUDIES = {"p4": P4, "p5": P5, "p6": P6, "p7": P7, "p11": P11}


def locality(variant, n, tiles):
    """Logical panel reuse over aligned 16-group windows and LDS byte residues."""
    if not variant.startswith("piperow"):
        return dict(panels_per_16=None, a_slots_mod_128=None, a_slots_mod_256=None)
    axis = n // (32 * tiles)
    strip = min(axis, 4) if "group" in variant else 1
    coords = [(i // (axis*strip)*strip + i % strip, i // strip % axis)
              for i in range(axis**2)]
    if len(set(coords)) != axis**2 or max(max(p) for p in coords) >= axis:
        raise ValueError("invalid workgroup mapping")
    panels = [sum(len(set(dim)) for dim in zip(*coords[i:i+16]))
              for i in range(0, len(coords), 16)]
    def slots(period):
        # Distinct start offsets for 16 rows reading a common K chunk.
        return len({(row*64 + (row//4 if "xor" in variant else 0)*16) % period
                    for row in range(16)})
    return dict(panels_per_16=statistics.mean(panels),
                a_slots_mod_128=slots(128), a_slots_mod_256=slots(256))


def packing_group(variant):
    if "row" in variant:
        return 1
    return 4 if variant == "k16" else 8


def matrix_counts(case, asm, study):
    """Expand the single counted wave loop. These are requests before caching."""
    _, _, variant, kind = case["name"].split("_")
    tiles = 4 if "tile4" in variant else 2
    k = 16 if variant == "k16" else 32
    n = case["n"]
    pipe = variant.startswith("pipe")
    step = 64 if variant in P4 or pipe else 32
    iterations = n // step
    loops = iterations * case["grid"] * case["block"] // 64
    depth = step // k
    body = re.search(r"s_mov_b32 s9, (\d+)\s.*?\n(.*?)s_cbranch_scc1", asm, re.S)
    if not body or int(body[1]) != iterations-1 or asm.count("s_cbranch_scc1") != 1:
        raise ValueError("unexpected loop")
    mfma = body[2].count(f"v_mfma_f32_16x16x{k}_{kind}")
    loads = body[2].count(f"global_load_dwordx{k//8}")
    waits = body[2].count("s_waitcnt vmcnt(0)")
    direct = body[2].count("global_load_lds_dwordx4")
    reads = body[2].count("ds_read_b64")
    writes = body[2].count("ds_write_b64")
    barriers = body[2].count("s_barrier")
    lgkm = body[2].count("s_waitcnt lgkmcnt(0)")
    shared = pipe or variant.startswith(("reuse", "row"))
    transposed = body[2].count("ds_read_b64_tr_b16")
    if transposed != (2*tiles*depth if "row" in variant else 0):
        raise ValueError("unexpected transpose count")
    via_lds = shared or variant in ("direct", "staged")
    expected = tiles*depth if shared else 2*tiles*depth
    if (mfma, loads+direct, waits) != (tiles*tiles*depth, expected, depth):
        raise ValueError("unexpected matrix loop")
    if mfma*loops*16*16*k != n**3:
        raise ValueError("incorrect GEMM work")
    if direct != (expected if shared or variant == "direct" else 0):
        raise ValueError("unexpected direct transfers")
    phases = (4*tiles if via_lds else 0, 4*tiles if variant == "staged" else 0,
              2 if via_lds else 0, int(via_lds) + int(variant == "staged"))
    overlap = 0
    if pipe:
        phases = (8*tiles, 0, 3, 2)
        pending = body[2].rsplit("global_load_lds_dwordx4", 1)[-1].partition("s_waitcnt vmcnt(0)")
        overlap = pending[0].count("v_mfma_")
        if not pending[1] or overlap != tiles**2 or case["lds"] != 8192*tiles:
            raise ValueError("unexpected pipeline")
    if (reads, writes, barriers, lgkm) != phases:
        raise ValueError("unexpected LDS phase")
    counts = dict(wave_mfma=mfma*loops, wave_loads=expected*loops,
                  loop_waits=(waits+lgkm)*loops, requested_bytes=expected*loops*64*(k//2))
    if study == "p11":
        if asm.count("v_xor_b32") != (2 if "xor" in variant else 0):
            raise ValueError("unexpected A address permutation")
        counts.update(locality(variant, n, tiles))
    if study in ("p7", "p11"):
        counts["mfma_before_vmcnt"] = overlap*loops
    if study in ("p6", "p7", "p11"):
        counts["wave_transposed"] = transposed*loops
    if study in ("p5", "p6", "p7", "p11"):
        counts.update(wave_direct=direct*loops, ds_reads=reads*loops, ds_writes=writes*loops,
                      wave_barriers=barriers*loops, waves=case["grid"]*case["block"]//64)
    return counts


def package(holdout=False, panels=False, study=None):
    out = Path(f"target/amd-{study}") if study else OUT
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("hip_runtime.py", "hip_probe.cpp", "throughput.py", "fp64.py",
                     "gemm_reference.cpp", "matrix.py"):
            shutil.copyfile(fp64.HERE / name, root / name)
        if study == "p11":
            shutil.copyfile(fp64.HERE / "autotune.py", root / "autotune.py")
        native = subprocess.check_output(["cargo", "run", "--release", "--offline", "-q",
                                          "-p", "amd-codegen", "--example", "dump_matrix",
                                          "--", root] + ([f"--{study}"] if study else []), text=True)
        cases = []
        for record in csv.DictReader(io.StringIO(native)):
            name = record.pop("name")
            keep = HOLDOUT + (("lds2", "lds4", "overlap", "overlap2", "overlap4") if panels else ())
            if holdout and name.split("_", 2)[2] not in keep:
                (root / (name+".hsaco")).unlink()
                continue
            case = dict(name=name, unit_bytes=1, **{k: int(v) for k, v in record.items()})
            if case["spills"]:
                raise ValueError(f"{name}: spill")
            cases.append(case)
            asm = subprocess.check_output(["llvm-objdump", "-d", "--mcpu=gfx950",
                                           root / (name+".hsaco")], text=True)
            if "<unknown>" in asm or "s_endpgm" not in asm:
                raise ValueError(name)
            if case["lds"] and asm.count("s_barrier") not in ((3,) if "_pipe" in name else (2, 4, 8)):
                raise ValueError(name)
            if not case["lds"] and not name.endswith("_p2") and "v_mfma_" not in asm:
                raise ValueError(name)
            if study:
                case.update(matrix_counts(case, asm, study), holdout=True,
                            group=packing_group(name.split("_")[2]))
        if study:
            with (out / "measurements.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(cases[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(cases)
        else:
            for n in SIZES:
                cases.append(dict(name=f"blas_gemm_{n}", n=n, input=16*n*n, output=8*n*n, unit_bytes=1))
        if holdout:
            for case in cases:
                case["holdout"] = True
        manifest = dict(cases=cases, sha256={p.name: fp64.digest(p) for p in sorted(root.iterdir())})
        if study:
            manifest["study"] = study
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(out / "bundle.tar.xz", "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)


@functools.lru_cache(3)
def holdout_reference(n):
    lib = c.CDLL(str(fp64.HERE / "host.so"))
    lib.holdout.argtypes = [c.c_int, c.c_void_p, c.c_void_p]
    lib.holdout.restype = None
    data = c.create_string_buffer(16*n*n)
    ref = c.create_string_buffer(8*n*n)
    lib.holdout(n, data, ref)
    return data.raw, ref.raw


@functools.lru_cache(12)
def packed(n, kind, holdout, group=4):
    if group not in (1, 4, 8) or (group != 4 and kind not in ("f16", "bf16")):
        raise ValueError("invalid packing group")
    x, ref = holdout_reference(n) if holdout else fp64.matrices(n)
    if kind == "f64":
        return x, ref
    lib = c.CDLL(str(fp64.HERE / "host.so"))
    lib.narrow.argtypes = [c.c_int]*3 + [c.c_void_p]*4
    lib.narrow.restype = None
    data = c.create_string_buffer((8 if kind == "f32" else 4)*n*n)
    expected = c.create_string_buffer(4*n*n)
    lib.narrow(n, LOW.index(kind), group, x, ref, data, expected)
    return data.raw, expected.raw


def buffers(case):
    n = case["n"]
    suffix = case["name"].split("_")[-1]
    x, ref = packed(n, suffix if suffix in LOW else "f64", case.get("holdout", False),
                    case.get("group", 4))
    return x, b"\x5a"*len(ref), lambda _: ref, 2*n**3


def validate(report):
    cases = report["manifest"]["cases"]
    rows = report["rows"]
    names = {case["name"] for case in cases}
    study = report["manifest"].get("study")
    if study in STUDIES:
        variants = STUDIES[study]
        required = {f"gemm_{n}_{variant}_{kind}": (n, packing_group(variant))
                    for n in SIZES for variant in variants for kind in ("f16", "bf16")}
        if len(cases) != len(required) or names != required.keys() or any(
                (case["n"], case["group"]) != required[case["name"]] or not case["holdout"]
                for case in cases):
            raise ValueError("invalid K16/K32 controls")
    elif len(cases) != len(names) or not all(f"blas_gemm_{n}" in names for n in SIZES):
        raise ValueError("invalid controls")
    elif any(case.get("holdout") for case in cases):
        required = {f"gemm_{n}_{kind}" for n in SIZES for kind in HOLDOUT}
        if not required <= names or not all(case.get("holdout") for case in cases):
            raise ValueError("incomplete holdout")
    expected = cases + cases[::-1]
    if [r["name"] for r in rows] != [q["name"] for q in expected]:
        raise ValueError("incomplete sweeps")
    for row, case in zip(rows, expected):
        if (len(row["ns"]) != fp64.SAMPLES or any(type(ns) is not int or ns <= 0 for ns in row["ns"])
                or row["batch"] != 1 or row["flops"] != 2*case["n"]**3):
            raise ValueError("invalid trial")


def rates(report):
    validate(report)
    rows = report["rows"]
    return {a["name"]: a["flops"] / (1000*statistics.mean(
        [statistics.median(a["ns"]), statistics.median(b["ns"])]))
        for a, b in zip(rows[:len(rows)//2], reversed(rows))}


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        package()
    elif sys.argv[1:] in (["--package", "--"+s] for s in STUDIES):
        package(study=sys.argv[2][2:])
    elif sys.argv[1:] == ["--package", "--holdout"]:
        package(holdout=True)
    elif sys.argv[1:] == ["--package", "--panels"]:
        package(holdout=True, panels=True)
    elif sys.argv[1:] == ["--live"]:
        fp64.live(buffers, validate)
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        report = json.loads(Path(sys.argv[2]).read_text())
        results = rates(report)
        for name, value in results.items():
            ratio = ""
            if report["manifest"].get("study") in STUDIES:
                _, n, variant, kind = name.split("_")
                baseline = results[f"gemm_{n}_k16_{kind}"]
                ratio = f"  {value/baseline:.3f}x vs K16"
                if variant.startswith(("row", "pipe")):
                    if "group" in variant:
                        control = variant.replace("xor", "") if "xor" in variant else variant.replace("group", "")
                    elif variant.startswith("pipe"):
                        control = variant.replace("piperow", "row").replace("pipe", "reuse")
                    else:
                        control = variant.replace("row", "reuse")
                    matched = results[f"gemm_{n}_{control}_{kind}"]
                    ratio += f"  {value/matched:.3f}x vs {control}"
                elif report["manifest"]["study"] == "p5" and variant not in P4:
                    control = "wavetile4" if "tile4" in variant else "wave"
                    matched = results[f"gemm_{n}_{control}_{kind}"]
                    ratio += f"  {value/matched:.3f}x vs {control}"
            print(f"{name:32} {value:8.3f} TFLOP/s{ratio}")
    else:
        sys.exit("Use --package locally, --live on a dedicated MI350X or --report results.json")
