#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""MI350X bandwidth and vector FP64 controls, using AMD08's HIP driver."""
import ctypes
import ctypes.util
import functools
import hashlib
import json
import math
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from hip_runtime import CtypesHipBackend, GUARD_PATTERN, validate_mi300x_compatibility

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
STEPS = 1024
SAMPLES = 21
BATCH = 10
CHAINS = (4, 8, 16)
MEMORY = ("copy_kir", "accumulate_kir", "copy_kir4", "accumulate_kir4",
          "copy_uint4", "accumulate_uint4")
CASES = [(k, n * MIB) for n in (64, 512, 1024) for k in MEMORY]
CASES += [(f"fp64_{c}", 8 * MIB) for c in CHAINS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package():
    from deploy_runpod import find_amdgpu_clang
    clang = find_amdgpu_clang()
    if not clang:
        raise RuntimeError("AMDGPU clang required")
    objdump = Path(clang).with_name("llvm-objdump")
    out = Path("target/amd-throughput")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for f in ("hip_runtime.py", "hip_probe.cpp", "throughput.py", "throughput.cl"):
            shutil.copyfile(HERE / f, root / f)
        subprocess.run(["cargo", "run", "--offline", "-q", "-p", "amd-codegen",
                        "--example", "dump_hsaco", "--", str(out), "--target", "gfx950",
                        "--block-x", "128", "--pointwise", "--vectorized"], check=True)
        for k in ("copy", "accumulate"):
            shutil.copyfile(out / f"{k}_gfx950.hsaco", root / f"{k}_kir.hsaco")
            shutil.copyfile(out / f"{k}_x4_gfx950.hsaco", root / f"{k}_kir4.hsaco")
        flags = ["-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950:sramecc+",
                 "-mcode-object-version=5", "-cl-std=CL2.0", "-ffp-contract=off",
                 "-nogpulib", "-O3", "-x", "cl"]
        for k in dict.fromkeys(k for k, _ in CASES if not k.endswith(("_kir", "_kir4"))):
            chains = int(k.split("_")[1]) if k.startswith("fp64") else 0
            extra = [f"-DCHAINS={chains}", f"-DSTEPS={STEPS}"] if chains else []
            if k.startswith("accumulate"):
                extra.append("-DACCUMULATE")
            path = root / (k + ".hsaco")
            subprocess.run([clang, *flags, *extra, str(HERE / "throughput.cl"), "-o", str(path)],
                           check=True)
            asm = subprocess.check_output([objdump, "-d", "--mcpu=gfx950", path], text=True)
            # Ignore a possible second, non-kernel compiler entry point.
            entry = asm.split("<kir_main>:", 1)[1].split("\n\n")[0]
            if chains:
                if entry.count("v_fma_f64") != 8 * chains or "s_cbranch" not in entry:
                    raise ValueError(f"{k}: inspect FMA loop and unroll factor")
            elif "global_load_dwordx4" not in entry or "global_store_dwordx4" not in entry:
                raise ValueError(f"{k}: missing wide access")
        manifest = {"clang": subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
                    "sha256": {p.name: digest(p) for p in sorted(root.iterdir())}}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(out / "throughput.tar.xz", "w:xz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)


@functools.lru_cache(None)
def pattern(k, launches):
    if k.startswith("fp64"):
        chains = int(k.split("_")[1])
        fma = ctypes.CDLL(ctypes.util.find_library("m")).fma
        fma.argtypes = [ctypes.c_double] * 3
        fma.restype = ctypes.c_double
        scales = [1 + (i - 8) * 2.0**-20 for i in range(16)]
        expected = []
        for scale in scales:
            total = 0.0
            for j in range(chains):
                a = float(j + 1)
                for _ in range(STEPS):
                    a = fma(a, scale, scale)
                total += a
            expected.append(total)
        return tuple(struct.pack("<16d", *v) * (MIB // 128) for v in (scales, expected))
    x = random.Random(350).randbytes(MIB)
    if k.startswith("copy"):
        return x, x
    y = [((0x5a5a5a5a + v * launches) & 0xffffffff) for v, in struct.iter_unpack("<I", x)]
    return x, struct.pack(f"<{len(y)}I", *y)


def rate(k, size, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid event timing")
    if k.startswith("fp64"):
        chains = int(k.split("_")[1])
        return {"TFLOP/s": (size // 8) * chains * STEPS * 2 / seconds / 1e12}
    return {"TB/s": size * (3 if k.startswith("accumulate") else 2) / seconds / 1e12}


def measure(hip, k, size):
    width = 8 if k.startswith("fp64") else 16 if k.endswith(("uint4", "kir4")) else 4
    if size <= 0 or size % MIB or size > 1024 * MIB:
        raise ValueError("unsupported payload")
    guard = len(GUARD_PATTERN)
    with ExitStack() as stack:
        module = hip.module_load(HERE / f"{k}.hsaco")
        stack.callback(hip.module_unload, module)
        func = hip.module_get_function(module, "kir_main")
        stream = hip.stream_create()
        stack.callback(hip.stream_destroy, stream)
        args = []
        for _ in range(2):
            ptr = hip.malloc(size + 2 * guard)
            stack.callback(hip.free, ptr)
            args.append(ptr + guard)
            hip.memcpy_htod(ptr, GUARD_PATTERN)
            hip.memcpy_htod(ptr + guard + size, GUARD_PATTERN)
        x, y = args
        if x % width or y % width:
            raise ValueError(f"{k}: device pointer alignment")
        chunk = min(size, 8 * MIB)
        offsets = range(0, size, chunk)
        copies = chunk // MIB
        data = pattern(k, 1)[0] * copies
        poison = b"\x5a" * chunk
        for offset in offsets:
            hip.memcpy_htod(x + offset, data)
            hip.memcpy_htod(y + offset, poison)

        def verify(launches):
            hip.check_last_error()
            expected = pattern(k, launches)[1] * copies
            for p in args:
                for address in (p - guard, p + size):
                    if hip.memcpy_dtoh(address, guard) != GUARD_PATTERN:
                        raise ValueError(f"{k}: guard corruption")
            for offset in offsets:
                if hip.memcpy_dtoh(x + offset, chunk) != data:
                    raise ValueError(f"{k}: modified input at chunk {offset}")
                if hip.memcpy_dtoh(y + offset, chunk) != expected:
                    raise ValueError(f"{k}: output mismatch at chunk {offset}")

        def launch():
            hip.launch_kernel(func, (size // width // 128, 1, 1), (128, 1, 1), 0, stream, args)

        launch()
        hip.stream_synchronize(stream)
        verify(1)
        for offset in offsets:
            hip.memcpy_htod(y + offset, poison)
        start = hip.event_create()
        stack.callback(hip.event_destroy, start)
        stop = hip.event_create()
        stack.callback(hip.event_destroy, stop)
        for _ in range(3 * BATCH):
            launch()
        hip.stream_synchronize(stream)
        elapsed = []
        for _ in range(SAMPLES):
            hip.event_record(start, stream)
            for _ in range(BATCH):
                launch()
            hip.event_record(stop, stream)
            hip.event_synchronize(stop)
            ns = hip.event_elapsed_ms(start, stop) * 1e6 / BATCH
            if not math.isfinite(ns) or ns <= 0:
                raise ValueError("invalid event sample")
            elapsed.append(ns)
        verify((3 + SAMPLES) * BATCH)
        median = statistics.median(elapsed)
        return dict(kernel=k, bytes_per_buffer=size, ns=elapsed, median_ns=median,
                    **rate(k, size, median / 1e9))


def live():
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if digest(HERE / name) != sha:
            raise ValueError(f"bundle digest mismatch: {name}")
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
    print(dev.name, dev.gcn_arch_name, flush=True)
    rows = []
    for order in (CASES, CASES[::-1]):
        for k, size in order:
            row = measure(hip, k, size)
            rows.append(row)
            print(k, size // MIB, round(row["median_ns"]), flush=True)
    report = dict(device=dev.to_dict(), manifest=manifest, batch=BATCH, samples=SAMPLES,
                  utc=time.strftime("%FT%TZ", time.gmtime()), rows=rows)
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
        sys.exit("Use --package locally or --live on a dedicated MI350X")
