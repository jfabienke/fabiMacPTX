#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""MI350X native KIR FP64 qualification, Clang FMA and rocBLAS controls."""
import csv
import ctypes as c
import ctypes.util
import functools
import io
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import ExitStack

from hip_runtime import CtypesHipBackend, GUARD_PATTERN, validate_mi300x_compatibility
from throughput import digest, pattern, STEPS

HERE = Path(__file__).resolve().parent
SAMPLES = 15
OUT = Path("target/amd-fp64")


def package():
    import throughput
    throughput.package()
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("hip_runtime.py", "hip_probe.cpp", "throughput.py", "fp64.py",
                     "gemm_reference.cpp"):
            shutil.copyfile(HERE / name, root / name)
        native = subprocess.check_output(["cargo", "run", "--release", "--offline", "-q",
                                          "-p", "amd-codegen", "--example", "dump_fp64",
                                          "--", root], text=True)
        cases = []
        for record in csv.DictReader(io.StringIO(native)):
            name = record.pop("name")
            cases.append(dict(name=name, **{k: int(v) for k, v in record.items()}))
        if len(cases) != 31 or any(r["spills"] for r in cases):
            raise ValueError("unexpected native matrix")
        with tarfile.open("target/amd-throughput/throughput.tar.xz") as tar:
            controls = json.load(tar.extractfile("manifest.json"))
            for chains in (4, 8, 16):
                name = f"fp64_{chains}"
                path = root / (name + ".hsaco")
                path.write_bytes(tar.extractfile(path.name).read())
                if digest(path) != controls["sha256"][path.name]:
                    raise ValueError(name)
                cases.append(dict(name=name, grid=8192, input=1 << 20, output=1 << 20))
        for op in ("daxpy", "gemm_512", "gemm_1024", "gemm_2048"):
            match = next(r for r in cases if r["name"].split("_1_plain")[0] == op)
            cases.append(dict(name="blas_" + op, input=match["input"], output=match["output"]))
        manifest = dict(cases=cases, clang=controls["clang"],
                        sha256={p.name: digest(p) for p in sorted(root.iterdir())})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(OUT / "bundle.tar.xz", "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)


@functools.lru_cache(3)
def matrices(n):
    lib = c.CDLL(str(HERE / "host.so"))
    lib.reference.argtypes = [c.c_int, c.c_void_p, c.c_void_p]
    lib.reference.restype = None
    data = c.create_string_buffer(16 * n * n)
    ref = c.create_string_buffer(8 * n * n)
    lib.reference(n, data, ref)
    return data.raw, ref.raw


def buffers(case):
    name = case["name"].removeprefix("blas_")
    count = case["output"]
    poison = b"\x5a" * (8 * count)
    if name.startswith("gemm_"):
        n = int(name.split("_")[1])
        x, expected = matrices(n)
        return x, poison, lambda _: expected, 2 * n**3
    if name.startswith(("fma_", "fp64_")):
        chains = int(name.split("_")[1])
        x, y = pattern(f"fp64_{chains}", 1)
        repeat = count * 8 // len(x)
        return x * repeat, poison, lambda _: y * repeat, 2 * count * chains * STEPS

    def pack(v):
        return struct.pack("<16d", *v) * (count // 16)

    x = [(i - 7) * 0.125 for i in range(16)]
    y = [i + 1.0 for i in range(16)]
    if name == "heat":
        h = x + x[:2]
        ref = pack([(h[i] + 2*h[i+1] + h[i+2])*0.25 for i in range(16)])
        return pack(x) + struct.pack("<2d", *x[:2]), poison, lambda _: ref, 4 * count
    if name == "multiply":
        x = [-1.0, 0.5, 1.0, -0.5] * 4
        return pack(x), pack(y), lambda t: pack([a**t*b for a, b in zip(x, y)]), count
    if name not in ("add", "daxpy"):
        raise ValueError(name)
    alpha = 1.25 if name == "daxpy" else 1.0
    return (pack(x), pack(y), lambda t: pack([b + t*alpha*a for a, b in zip(x, y)]),
            count * (2 if name == "daxpy" else 1))


def check(status):
    if status:
        raise RuntimeError(f"rocBLAS returned {status}")


def blas_launch(lib, case, stream, args, stack):
    handle = c.c_void_p()
    check(lib.rocblas_create_handle(c.byref(handle)))
    stack.callback(lambda: check(lib.rocblas_destroy_handle(handle)))
    check(lib.rocblas_set_stream(handle, c.c_void_p(stream)))
    x, y = map(c.c_void_p, args)
    if case["name"] == "blas_daxpy":
        alpha = c.c_double(1.25)
        return lambda: check(lib.rocblas_daxpy(handle, case["output"], c.byref(alpha), x, 1, y, 1))
    n = case.get("n") or math.isqrt(case["output"])
    one, zero = c.c_double(1), c.c_double(0)
    # Column-major BLAS computes C^T = B^T A^T. The packed B is already row-major.
    b = c.c_void_p(args[0] + 8*n*n)
    return lambda: check(lib.rocblas_dgemm(handle, 111, 112, n, n, n, c.byref(one),
                                          b, n, x, n, c.byref(zero), y, n))


def measure(hip, lib, case, make_buffers=buffers, launches=1):
    name = case["name"]
    data, initial, expected, ops = make_buffers(case)
    unit = case.get("unit_bytes", 8)
    if (len(data), len(initial)) != (unit*case["input"], unit*case["output"]):
        raise ValueError(name)
    guard = len(GUARD_PATTERN)
    with ExitStack() as stack:
        stream = hip.stream_create()
        stack.callback(hip.stream_destroy, stream)
        args = []
        for payload in (data, initial):
            ptr = hip.malloc(len(payload) + 2*guard)
            stack.callback(hip.free, ptr)
            args.append(ptr + guard)
            hip.memcpy_htod(ptr, GUARD_PATTERN)
            hip.memcpy_htod(ptr + guard, payload)
            hip.memcpy_htod(ptr + guard + len(payload), GUARD_PATTERN)
        if name.startswith("blas_"):
            launch = blas_launch(lib, case, stream, args, stack)
        else:
            module = hip.module_load(HERE / f"{name}.hsaco")
            stack.callback(hip.module_unload, module)
            func = hip.module_get_function(module, "kir_main")

            def launch():
                hip.launch_kernel(func, (case["grid"], 1, 1), (case.get('block', 128), 1, 1), 0, stream, args)

        if launches != 1:
            if type(launches) is not int or launches not in (2, 4):
                raise ValueError("invalid pointwise chain length")
            single = launch

            def launch():
                for _ in range(launches):
                    single()

        def verify(t):
            hip.check_last_error()
            for ptr, ref in zip(args, (data, expected(t))):
                for address in (ptr - guard, ptr + len(ref)):
                    if hip.memcpy_dtoh(address, guard) != GUARD_PATTERN:
                        raise ValueError(f"{name}: damaged guard")
                got = hip.memcpy_dtoh(ptr, len(ref))
                if got != ref:
                    i = next(i for i, (a, b) in enumerate(zip(got, ref)) if a != b) // 8
                    raise ValueError(f"{name}: mismatch after {t} launches at {i} "
                                     f"{got[i*8:i*8+8].hex()} vs {ref[i*8:i*8+8].hex()}")

        launch()
        hip.stream_synchronize(stream)
        verify(1)
        hip.memcpy_htod(args[1], initial)
        start = hip.event_create()
        stack.callback(hip.event_destroy, start)
        stop = hip.event_create()
        stack.callback(hip.event_destroy, stop)
        batch = 1 if "gemm" in name else 10
        for _ in range(3*batch):
            launch()
        hip.stream_synchronize(stream)
        samples = []
        for _ in range(SAMPLES):
            hip.event_record(start, stream)
            for _ in range(batch):
                launch()
            hip.event_record(stop, stream)
            hip.event_synchronize(stop)
            ns = round(hip.event_elapsed_ms(start, stop) * 1e6 / batch)
            if ns <= 0:
                raise ValueError("nonpositive sample")
            samples.append(ns)
        verify((SAMPLES + 3)*batch)
        if case.get("metric") == "elements":
            return dict(name=name, batch=batch, elements=ops, ns=samples)
        return dict(name=name, batch=batch, flops=ops, ns=samples)


def validate(report):
    cases = report["manifest"]["cases"]
    rows = report["rows"]
    if len(cases) != 38 or len({case["name"] for case in cases}) != 38:
        raise ValueError("incomplete matrix")
    if [r["name"] for r in rows] != [c["name"] for c in cases + cases[::-1]]:
        raise ValueError("incomplete sweeps")
    for row in rows:
        if len(row["ns"]) != SAMPLES or min(row["ns"]) <= 0 or row["flops"] <= 0:
            raise ValueError("invalid trial")


def live(make_buffers=buffers, check_report=validate, repetitions=None, destination=None):
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if digest(HERE / name) != sha:
            raise ValueError(f"bundle digest mismatch: {name}")
    probe = HERE / "probe"
    subprocess.run(["hipcc", "--offload-arch=gfx950", HERE / "hip_probe.cpp", "-o", probe],
                   check=True)
    subprocess.run(["g++", "-shared", "-fPIC", "-O3", "-march=native", "-ffp-contract=off",
                    HERE / "gemm_reference.cpp", "-o", HERE / "host.so"], check=True)
    hip = CtypesHipBackend(probe_bin=probe)
    hip.init()
    hip.set_device(0)
    dev = hip.discover_device(0)
    issues = validate_mi300x_compatibility(dev, required_arch="gfx950")
    if issues or dev.device_count != 1 or dev.multi_processor_count != 256:
        raise ValueError((issues, dev))
    lib = c.CDLL(ctypes.util.find_library("rocblas") or "/opt/rocm/lib/librocblas.so")
    version = c.create_string_buffer(128)
    check(lib.rocblas_get_version_string(version, c.c_size_t(len(version))))
    print(dev.name, dev.gcn_arch_name, version.value.decode(), flush=True)
    rows = []
    cases = manifest["cases"]
    for sweep in (cases, cases[::-1]):
        for case in sweep:
            row = measure(hip, lib, case, make_buffers, repetitions(case) if repetitions else 1)
            rows.append(row)
            if len(rows) % 5 == 0:
                print(len(rows), case["name"], statistics.median(row["ns"]), flush=True)
    report = dict(device=dev.to_dict(), manifest=manifest, rocblas=version.value.decode(),
                  utc=time.strftime("%FT%TZ", time.gmtime()), rows=rows)
    check_report(report)
    path = destination or HERE / "results.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("QUALIFIED", digest(path))
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        package()
    elif sys.argv[1:] == ["--live"]:
        live()
    else:
        sys.exit("Use --package locally or --live on a dedicated MI350X with rocBLAS")
