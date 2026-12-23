#!/usr/bin/env python3
"""Build a digest manifest or run the fixed MI350X HIP and KFD comparison."""
# SPDX-License-Identifier: MIT OR Apache-2.0
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

KINDS = ("exit", "copy", "sum_l32_readlane", "sum_l32_butterfly",
         "sum_n64_readlane", "sum_n64_butterfly", "accumulate", "select")
WORKER_KINDS = ("copy_x4", "accumulate_x4", "select_x4")
BACKENDS = ("hip", "graph", "kfd", "agent")
SIZES = (256, 16384, 1048576, 16777216)
BATCHES = (1, 10, 100)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(out, revision):
    root = out / "package"
    files = ("dispatch", "run.py", "hip_probe.cpp", "LICENSE", "NOTICE")
    native = out / "native"
    manifest = json.loads((native / "native_manifest.json").read_text())
    for k in manifest["kernels"]:
        if k["elements_per_work_item"] != (4 if k["kind"] in WORKER_KINDS else 1):
            raise ValueError("unexpected kernel packing")
    if (manifest["block_x"] != 128 or not manifest["target_id"].endswith("-gfx950:sramecc+")
            or {k["kind"] for k in manifest["kernels"]} != set(KINDS + WORKER_KINDS)):
        raise ValueError("unexpected kernel set or geometry")
    hashes = {}
    exe = (root / "dispatch").read_bytes()
    for name in KINDS + WORKER_KINDS:
        obj = native / (name + "_gfx950.hsaco")
        if obj.read_bytes() not in exe:
            raise ValueError(f"{name} object missing from executable")
        hashes[name] = digest(obj)
    meta = {"amda": revision, "native_sha256": hashes,
            "files": {name: digest(root / name) for name in files}}
    (root / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    with tarfile.open(out / "direct.tar.xz", "w:xz") as tar:
        for name in (*files, "manifest.json"):
            tar.add(root / name, arcname=name)


def select_device(dev, nodes=Path("/sys/class/kfd/kfd/topology/nodes"),
                  drm=Path("/sys/class/drm")):
    arch, *features = dev["gcn_arch_name"].split(":")
    if (dev["device_count"] != 1 or arch != "gfx950" or dev["warp_size"] != 64
            or "sramecc+" not in features or "sramecc-" in features
            or dev["max_threads_per_block"] < 128 or dev["max_grid_size"][0] < max(SIZES)//128):
        raise ValueError("expected one gfx950:sramecc+ wave64 device")
    matches = []
    index = 0
    for node in sorted(nodes.iterdir(), key=lambda p: int(p.name)):
        # Containers can enumerate sysfs entries for unallocated GPUs. As in
        # AMDA discovery, omit nodes the kernel does not allow us to read.
        try:
            gpu_id = int((node / "gpu_id").read_text())
            properties = (node / "properties").read_text()
        except PermissionError:
            continue
        if not gpu_id:
            continue
        props = dict(line.split()[:2] for line in properties.splitlines()
                     if len(line.split()) >= 2)
        minor = int(props["drm_render_minor"])
        pci = (drm / f"renderD{minor}" / "device").resolve().name
        if minor >= 128 and pci.lower() == dev["pci_bus_id"].lower():
            matches.append((index, minor))
        index += 1
    if len(matches) != 1:
        raise ValueError("HIP PCI identity did not resolve to one KFD render node")
    return matches[0]


def parse(output, timed):
    lines = output.splitlines()
    if not lines or lines[-1] != "DONE":
        raise ValueError("missing clean shutdown")
    passed, loads, first, rows = [], {}, {}, {}
    prep = {}
    shapes = {(k, n) for k in KINDS for n in (SIZES[:1] if k == "exit" else SIZES)}
    for line in lines[:-1]:
        fields = line.split()
        op, k = fields[:2]
        data = list(map(int, fields[2:]))
        if op == "PASS":
            passed.append(k)
        elif op == "LOAD" and k not in loads:
            loads[k], = data
        elif op == "FIRST":
            n, ns = data
            if (k, n) in first:
                raise ValueError("duplicate first launch")
            first[k, n] = ns
        elif op == "PREP":
            n, count, ns = data
            if (k, n, count) in prep or ns < 0:
                raise ValueError("invalid or duplicate preparation")
            prep[k, n, count] = ns
        elif op == "ROW":
            n, count, enqueue, wall, p95, device = data
            if (k, n, count) in rows or not (0 < enqueue <= wall <= p95 and device >= 0):
                raise ValueError("invalid or duplicate timing")
            rows[k, n, count] = [k, n, count, enqueue, wall, p95, device or None]
        else:
            raise ValueError("unexpected benchmark output")
    expected = shapes if timed else set()
    if (passed != list(KINDS) or set(loads) != set(KINDS) or set(first) != expected or
            set(prep) != set(rows) or set(rows) != {(k, n, c) for k, n in expected for c in BATCHES}):
        raise ValueError("incomplete qualification")
    return {"passed": passed, "load_ns": loads, "first_ns": [[*key,v] for key,v in first.items()],
            "prepare_ns": [[*key,v] for key,v in prep.items()], "rows": list(rows.values())}


def run():
    manifest = json.loads(Path("manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"digest mismatch for {name}")
    subprocess.run(["hipcc", "--offload-arch=gfx950", "hip_probe.cpp", "-o", "probe"],
                   check=True, timeout=90)
    device = json.loads(subprocess.check_output(["./probe", "device"], timeout=30))
    print("Device", device["gcn_arch_name"], device["pci_bus_id"], flush=True)
    index, minor = select_device(device)
    result = {"device": device, "manifest": manifest, "utc": time.strftime("%FT%TZ", time.gmtime()),
              "samples": 21, "warmup_batches": 3, "block": 128,
              "columns": ["kernel", "elements", "batch", "enqueue_ns", "wall_ns",
                          "wall_p95_ns", "profile_ns"], "runs": []}
    # All preflights precede timing. Reverse the second sweep.
    for phase, order in (("check", BACKENDS), ("bench", BACKENDS + BACKENDS[::-1])):
        for backend in order:
            env = dict(os.environ, KIR_LIVE_GFX950="1")
            if backend in ("kfd","agent"):
                env.update(CUDA_VISIBLE_DEVICES=str(index), KIR_RENDER_MINOR=str(minor),
                           AMDA_WATCHDOG_MS="5000", AMDA_PROFILE="1")
            print("Starting", backend, phase, flush=True)
            p = subprocess.run(["./dispatch", backend, phase], stdout=subprocess.PIPE,
                               env=env, text=True, timeout=180, check=True)
            data = parse(p.stdout, phase == "bench")
            if backend == "agent" and phase == "check":
                status = subprocess.check_output(["./dispatch", "agent", "smoke"], env=env,
                                                 timeout=90, text=True)
                if status.strip() != "SESSION_PASS":
                    raise ValueError("session check failed")
                result["session"] = "passed"
                print("Persistent session passed", index, minor, flush=True)
            result["runs"].append(dict(data, backend=backend, phase=phase))
            print("Passed", backend, phase, len(data["rows"]), "timings", flush=True)
    Path("results.json").write_text(json.dumps(result, separators=(",", ":"))+"\n")
    print("QUALIFIED", digest(Path("results.json")), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--live"]:
        run()
    elif len(sys.argv) == 4 and sys.argv[1] == "--package":
        package(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit("Run from the extracted bundle with --live on a dedicated MI350X")
