#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Package compared CDNA4 objects and collect paired resident HIP timings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import uuid

import run_corpus as hiprun


def command(cli, family, n, seed):
    data = {"x": {"f32_fill": [seed, n]}, "y": {"f32_fill": [2, n]}}
    size = {"u32": n}
    x, y = {"buf": "x"}, {"buf": "y"}
    if family == "vector_add":
        source = "target/cuda-corpus/cuda-samples_cpp_0_Introduction_vectorAddDrv_vectorAdd_kernel.ptx"
        flags = ["--entry", "VecAdd_kernel"]
        data["z"] = {"f32_fill": [99, n]}
        params = [x, y, {"buf": "z"}, size]
        out, result = "z", seed + 2
    else:
        source, flags = "examples/kir/saxpy.kir", ["--reusable"]
        params = [size, {"f32": 3.0}, x, y]
        out, result = "y", 3*seed + 2
    case = dict(bufs=data, params=params, grid=[(n+255)//256, 1, 1], block=[256, 1, 1],
                check=dict(buf=out, max_ulp=0, f32=[result]*n))
    return [cli, "amd", "eval", source, *flags, "--target", "gfx950", "--case", "-"], json.dumps(case)


def package(cli, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("hip_runtime.py", "hip_probe.cpp", "corpus_launch.cpp", "run_corpus.py", "composition.py"):
            shutil.copyfile(Path(__file__).with_name(name), root / name)
        groups = []
        index = 0
        for family in ("vector_add", "saxpy"):
            for n in (1013, 65536):
                pair = []
                for seed in (1, -3):
                    args, body = command(cli, family, n, seed)
                    control = root / f"{index:03}"
                    raw = subprocess.check_output(args + ["--compose", "compare", "--hardware-fixture", control],
                                                  input=body, text=True)
                    r = json.loads(raw)
                    plan = r["composition"]
                    if (not r["ok"] or not r["simulated"] or r["specialized"] or plan["family"] != family
                            or plan["status"] != "decoded_pass" or len(plan["candidates"]) != 2):
                        raise ValueError(plan)
                    for j in range(2):
                        (control / f"candidate-{j}").rename(root / f"{index+j+1:03}")
                    items = []
                    for j in range(3):
                        files = {f.name: sha256(f.read_bytes()).hexdigest() for f in (root / f"{index:03}").iterdir()}
                        items.append(dict(index=index, files=files))
                        index += 1
                    pair.append(dict(domain=plan["domain"], items=items))
                groups.append(pair)
        (root / "manifest.json").write_text(json.dumps(groups, indent=2))
        subprocess.run(["python3", "-B", root / "composition.py", "check"], check=True)
        with tarfile.open(output, "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)


def checked_groups():
    groups = json.loads((hiprun.ROOT / "manifest.json").read_text())
    indices = []
    for pair in groups:
        if len(pair) != 2 or pair[0]["domain"] != pair[1]["domain"]:
            raise ValueError("unmatched workloads")
        for sweep in pair:
            items = sweep["items"]
            if len(items) != 3:
                raise ValueError("missing candidate")
            objects = []
            for item in items:
                path, buffers, steps = hiprun.read_case(item)
                if len(steps) != 1:
                    raise ValueError("expected one dispatch")
                for token in steps[0][2]:
                    hiprun.relocate(token, [0]*len(buffers), buffers)
                indices.append(item["index"])
                objects.append((path / "program.hsaco").read_bytes().hex())
            if len(set(objects)) != 3:
                raise ValueError("duplicate objects")
            sweep["objects_hex"] = objects
            sweep["input_id"] = sha256(json.dumps(
                {k: v for k, v in items[0]["files"].items() if k.endswith(".in")}, sort_keys=True
            ).encode()).hexdigest()
        if pair[0]["input_id"] == pair[1]["input_id"] or pair[0]["objects_hex"] != pair[1]["objects_hex"]:
            raise ValueError("expected distinct inputs and identical programs")
    if len(groups) != 4 or indices != list(range(24)):
        raise ValueError("incomplete composition suite")
    return groups


def measure(sweep, stack, execute):
    rows, warmup = [], []
    for item in sweep["items"] + sweep["items"][::-1]:
        row = execute(item)
        if (row["status"] != "pass" or row["bad_runs"] or row["failures"]
                or len(row["samples_us"]) != hiprun.SAMPLES):
            raise ValueError("failed verification or incomplete samples")
        times = [round(sum(sample)*1000) for sample in row["samples_us"]]
        warmup.append(round(sum(row["warmup_us"])*1000))
        if min(times) <= 0 or warmup[-1] <= 0:
            raise ValueError("nonpositive HIP event interval")
        rows.append(times)
    medians = [[statistics.median(a), statistics.median(b)] for a, b in zip(rows[:3], reversed(rows))]
    return dict(domain=sweep["domain"], device_stack=stack, objective="resident",
                run_id=uuid.uuid4().hex, input_id=sweep["input_id"], objects_hex=sweep["objects_hex"],
                medians_ns=medians, samples_ns=rows, warmup_ns=warmup,
                p95_ns=[max(r) for r in rows],  # nearest rank with 11 samples
                guards_ok=True, inputs_ok=True, outputs_ok=True)


def live(groups):
    root = hiprun.ROOT
    for args in [["hip_probe.cpp", "-o", "hip_probe"],
                 ["-shared", "-fPIC", "corpus_launch.cpp", "-o", "corpus_launch.so"]]:
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", *args], cwd=root, check=True)
    hip = hiprun.CtypesHipBackend(probe_bin=root / "hip_probe")
    hip.init()
    hip.set_device(0)
    d = hip.discover_device(0)
    if (hiprun.validate_mi300x_compatibility(d, "gfx950", min_max_threads=256)
            or d.device_count != 1 or d.multi_processor_count != 256 or d.total_global_mem < 280*2**30
            or min(d.hip_runtime_version, d.hip_driver_version) <= 0):
        raise ValueError("expected a dedicated MI350X and known HIP versions")
    stack = {k: v for k, v in d.to_dict().items() if k not in ("pci_bus_id", "device_id", "probe_source")}
    key = sha256(json.dumps(stack, sort_keys=True).encode()).hexdigest()
    launch = hiprun.native_launcher()
    pairs = [[] for _ in groups]
    for phase in (0, 1):
        for result, pair in zip(pairs, groups):
            result.append(measure(pair[phase], key, lambda item: hiprun.run_case(hip, item, launch)))
    with (root / "evidence.json").open("x") as f:
        json.dump(dict(schema=1, device=stack, pairs=pairs), f, indent=2)
    print("Device stack", key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("package", "check", "live"))
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--out", type=Path, default=Path("target/composition/bundle.tar.xz"))
    args = parser.parse_args()
    if args.action == "package":
        package(args.cli, args.out)
    elif args.action == "check":
        print(len(checked_groups()), "paired workloads verified")
    else:
        live(checked_groups())
