"""Run pinned CUDA fixtures via fabiGPU's Linux client and macOS Metal or G13 server."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import g13_rpc
import reference
import run

DOCKER = ["docker", "--context", "orbstack", "run", "--rm"]
IMAGE = "nvcr.io/nvidia/cuda:13.1.0-devel-ubuntu24.04"
BUILD = """
# fabiGPU 3dc600e uses this enum without including its public header.
fallback=
if ! grep -q 'CUDA_ERROR_NOT_FOUND =' /shim/linux/libcuda_orbstack.c; then
    fallback=-DCUDA_ERROR_NOT_FOUND=500
fi
cc -O2 $fallback -fPIC -shared /shim/linux/libcuda_orbstack.c \\
  -lpthread -ldl -Wl,-soname,libcuda.so.1 -o /build/libcuda.so.1
g++ -std=c++17 -Wall -Wextra -Werror -O2 -I/shim/include /src/orbstack.cpp \\
  /build/libcuda.so.1 -Wl,-rpath,/build -o /build/check
"""


def workloads(directory):
    for name in run.OPS:
        sample = name == "VecAdd_kernel"
        path = directory/run.SAMPLE if sample else run.HERE/"workloads/pointwise.ptx"
        yield path, name, json.loads(run.fixture(name, 1024)[0])
    for path, name, case, probe in reference.fixtures(directory):
        if not probe:
            yield path, name, case


def isolate(source, name):
    """Keep declarations and one unchanged entry in the reviewed modules."""
    header, marker, _ = source.partition(b".visible .entry")
    entry = re.search(rb"^\.visible \.entry " + re.escape(name.encode()) + rb"\(.*?^\}",
                      source, re.M | re.S)
    if not marker or not entry:
        raise ValueError(f"missing entry {name}")
    return header + entry[0] + b"\n"


def execute(build, port, path, name, case, cli, *, backend="metal", isolated=False, iters=3):
    buffers, expected = reference.layout(case)
    source = path.read_bytes()
    pins = {**reference.MODULES, run.SAMPLE: run.SAMPLE_SHA, "pointwise.ptx": run.SUITE_SHA}
    if run.digest(source) != pins[path.name]:
        raise ValueError(f"PTX digest mismatch for {name}")
    module = isolate(source, name) if isolated else source
    args, order, raw = reference.arguments(str(len(module)), name, case, buffers)
    image = Path(build)/"input.ptx"
    image.write_bytes(module)
    got, shaders = reference.offline(image, name, case, buffers, cli)
    if got != expected:
        raise ValueError(f"{name}: offline result differs from the independent expectation")
    def guest(server_port):
        return subprocess.run([*DOCKER, "-i", "-v", f"{build}:/build:ro",
                               "-e", f"AGX_CUDA_PORT={server_port}", "--entrypoint", "/build/check",
                               IMAGE, *args], input=module+raw, capture_output=True, timeout=120)

    if backend == "metal":
        proc, native = guest(port), None
    else:
        session = g13_rpc.Session(cli, module, name, case, backend == "g13-live",
                                  iters=iters)
        proc, native = g13_rpc.run_guest(session, guest)
    row = dict(backend="orbstack-"+backend, file=path.name, entry=name,
               isolated=isolated, ptx_sha256=run.digest(module),
               case_sha256=run.digest(reference.encode(case)),
               block=case["block"], grid=case["grid"], shared=case.get("dynamic_shared", 0),
               expected_sha256=run.digest(expected), g13_shaders=shaders)
    if native is not None:
        row["native"] = native
    if proc.returncode:
        reason = proc.stderr.decode(errors="replace").strip()
        if reason in ("module 200", "function 200"):
            stage = "cuModuleLoadData" if reason == "module 200" else "cuModuleGetFunction"
            return dict(row, ok=False, stage=stage, cuda_error=200)
        raise RuntimeError(f"{name}: {reason}")
    result, device = reference.readback(proc.stdout, buffers, order)
    if ((backend == "g13-sim" and device["dev"] != "G13 Tier-1 simulator")
            or (backend != "g13-sim" and not device["dev"].startswith("Apple "))):
        raise ValueError("wrong guest device")
    return dict(row, ok=result == expected, stage="checked", device=device,
                output_sha256=run.digest(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fabigpu", type=Path, default=Path("../fabiGPU"))
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--backend", choices=["metal", "g13-sim", "g13-live"], default="metal")
    parser.add_argument("--port", type=int, default=7420)
    parser.add_argument("--diagnose", action="store_true",
                        help="also try rejected controls as separate single-entry modules")
    parser.add_argument("--qualify", choices=g13_rpc.CONTROLS,
                        help="repeat the qualification of exactly one reviewed control")
    parser.add_argument("--iters", type=int, default=3, help="timed direct replays per case")
    parser.add_argument("--preflight", action="store_true", help="offline final-byte checks only")
    args = parser.parse_args()
    if not 3 <= args.iters <= 1024:
        parser.error("expected 3..1024 timed replays")
    if args.backend != "g13-live" and (args.qualify or args.iters != 3):
        parser.error("qualification and timed replays require g13-live")
    if args.preflight and args.backend != "g13-sim":
        parser.error("preflight requires g13-sim")
    shim = args.fabigpu.resolve()/"crates/agx-cuda-shim"
    if not args.preflight and (not (shim/"linux/libcuda_orbstack.c").is_file() or not 1 <= args.port <= 65535):
        parser.error("expected a fabiGPU checkout and valid server port")
    jobs = list(workloads(args.directory))
    if len(jobs) != 13 or len({n for _, n, _ in jobs}) != 13:
        raise ValueError("incomplete reviewed suite")
    if args.preflight:
        for path, name, case in jobs:
            module = path.read_bytes()
            _, evidence = g13_rpc.evaluate(args.cli, module, name, case, False)
            if not g13_rpc.reviewed(name, module, case, evidence["shader"]):
                raise ValueError(f"{name}: not the reviewed M25 control")
            print(json.dumps(dict(entry=name, native=evidence), sort_keys=True))
        return
    if args.qualify:
        jobs = [job for job in jobs if job[1] == g13_rpc.CONTROLS[args.qualify]]
    with tempfile.TemporaryDirectory(dir=Path("target").resolve()) as build:
        subprocess.run([*DOCKER, "--network", "none", "-v", f"{shim}:/shim:ro",
                        "-v", f"{run.HERE}/cuda_runner:/src:ro", "-v", f"{build}:/build",
                        "--entrypoint", "bash", IMAGE, "-ec", BUILD], check=True)
        passed = 0
        for path, name, case in jobs:
            row = execute(build, args.port, path, name, case, args.cli, backend=args.backend,
                          iters=args.iters)
            print(json.dumps(row, sort_keys=True), flush=True)
            if args.backend == "g13-live" and not row["ok"]:
                raise SystemExit("Direct IOGPU verification failed")
            passed += int(row["ok"])
            if args.backend == "metal" and args.diagnose and row.get("cuda_error") == 200 and path.name in reference.MODULES:
                diagnostic = execute(build, args.port, path, name, case, args.cli, isolated=True)
                print(json.dumps(diagnostic, sort_keys=True), flush=True)
        print(f"OrbStack {args.backend}: {passed}/{len(jobs)} passed", file=sys.stderr)
        if passed != len(jobs):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
