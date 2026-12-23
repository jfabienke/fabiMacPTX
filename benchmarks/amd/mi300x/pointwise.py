#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Package verified pointwise schedules with the guarded HIP event harness."""
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import fp64


def package(out, study, metrics, check_cases):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("hip_runtime.py", "hip_probe.cpp", "throughput.py", "fp64.py",
                     "gemm_reference.cpp", "pointwise.py", study+".py"):
            shutil.copyfile(fp64.HERE / name, root / name)
        native = subprocess.check_output(["cargo", "run", "--release", "--offline", "-q",
                                          "-p", "amd-codegen", "--example", "dump_"+study,
                                          "--", root], text=True)
        cases = []
        for record in csv.DictReader(io.StringIO(native)):
            name = record.pop("name")
            case = dict(name=name, **{k: int(v) for k, v in record.items()})
            asm = subprocess.check_output(["llvm-objdump", "-d", "--mcpu=gfx950",
                                           root / (name+".hsaco")], text=True)
            if "<unknown>" in asm or "s_endpgm" not in asm:
                raise ValueError(name)
            cases.append(metrics(case, asm))
        check_cases(cases)
        with (out / "measurements.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cases[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(cases)
        manifest = dict(cases=cases, sha256={p.name: fp64.digest(p) for p in sorted(root.iterdir())})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(out / "bundle.tar.xz", "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)
