#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Validate single-warp PTX tiles against the guarded MI350X HIP launch path."""
import csv
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from hip_runtime import CtypesHipBackend, GUARD_PATTERN, validate_mi300x_compatibility

HERE = Path(__file__).resolve().parent
OUT = Path("target/amd-tensor")
CASES = {(op + "_" + ty, seed) for op in ("mma", "wmma") for ty in ("f16", "bf16")
         for seed in (42, 777, 0x1234abcd)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package():
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("hip_runtime.py", "hip_probe.cpp", "tensor.py"):
            shutil.copyfile(HERE / name, root / name)
        native = subprocess.check_output(["cargo", "run", "--offline", "-q", "-p", "kir-runtime",
                                          "--example", "dump_tensor", "--", root], text=True)
        cases = []
        for record in csv.DictReader(io.StringIO(native)):
            cases.append(dict(name=record.pop("name"), **{k: int(v) for k, v in record.items()}))
        if len(cases) != len(CASES) or {(c["name"], c["seed"]) for c in cases} != CASES:
            raise ValueError("unexpected PTX suite")
        for path in sorted(root.glob("*.hsaco")):
            asm = subprocess.check_output(["llvm-objdump", "-d", "--mcpu=gfx950", path], text=True)
            if "<unknown>" in asm or "s_endpgm" not in asm or asm.count("v_mfma_") != 1:
                raise ValueError(path.name)
            print(path.name, next(line.split("//")[0].strip() for line in asm.splitlines()
                                  if "v_mfma_" in line))
        manifest = dict(cases=cases, sha256={p.name: digest(p) for p in sorted(root.iterdir())})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(OUT / "bundle.tar.xz", "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)


def trial(hip, root, name, seed):
    data = (root / f"{name}_{seed}.bin").read_bytes()
    n = 16 if name.startswith("wmma_") else 8
    if len(data) != 512 + 160*n:
        raise ValueError("tensor buffer lengths")
    expected = data[-64*n:]
    inputs = [data[:512], data[512:512+32*n], data[512+32*n:-64*n]]
    guard = GUARD_PATTERN
    with ExitStack() as stack:
        mod = hip.module_load(root / f"{name}.hsaco")
        stack.callback(hip.module_unload, mod)
        fn = hip.module_get_function(mod, "kir_main")
        args = []
        for buf in [*inputs, b"\x5a"*len(expected)]:
            payload = guard + buf + guard
            ptr = hip.malloc(len(payload))
            stack.callback(hip.free, ptr)
            hip.memcpy_htod(ptr, payload)
            args.append(ptr + len(guard))
        if any(p % 32 for p in args):
            raise ValueError("unaligned tile")
        hip.launch_kernel(fn, (1, 1, 1), (64, 1, 1), 0, 0, args)
        hip.check_last_error()
        hip.device_synchronize()
        for i, (ptr, buf) in enumerate(zip(args, [*inputs, expected])):
            actual = hip.memcpy_dtoh(ptr - len(guard), len(buf) + 2*len(guard))
            if actual != guard + buf + guard:
                raise ValueError(f"{name} seed {seed} buffer {'ABCD'[i]} or guard mismatch")
    return dict(name=name, seed=seed, guards=True, inputs_unchanged=True, exact=True,
                output_sha256=hashlib.sha256(actual[len(guard):-len(guard)]).hexdigest())


def validate(report):
    rows = report["rows"]
    if len(rows) != len(CASES) or {(r["name"], r["seed"]) for r in rows} != CASES:
        raise ValueError("missing trial")
    if any(not (r["guards"] and r["inputs_unchanged"] and r["exact"]) for r in rows):
        raise ValueError("incorrect tile")


def live():
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if digest(HERE / name) != sha:
            raise ValueError(f"bundle digest mismatch for {name}")
    probe = HERE / "probe"
    subprocess.run(["hipcc", "--offload-arch=gfx950", HERE / "hip_probe.cpp", "-o", probe],
                   check=True)
    hip = CtypesHipBackend(probe_bin=probe)
    hip.init()
    hip.set_device(0)
    dev = hip.discover_device(0)
    issues = validate_mi300x_compatibility(dev, required_arch="gfx950")
    if issues or dev.device_count != 1 or dev.multi_processor_count != 256:
        raise ValueError((issues, dev))
    print(dev.name, dev.gcn_arch_name)
    rows = []
    for case in manifest["cases"]:
        rows.append(trial(hip, HERE, case["name"], case["seed"]))
        print(case["name"], case["seed"], "PASS")
    report = dict(device=dev.to_dict(), manifest=manifest,
                  utc=time.strftime("%FT%TZ", time.gmtime()), rows=rows)
    validate(report)
    path = HERE / "results.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("QUALIFIED", digest(path))


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        package()
    elif sys.argv[1:] == ["--live"]:
        live()
    else:
        sys.exit("Use --package locally or --live from the extracted bundle on MI350X")
