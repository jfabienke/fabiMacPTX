#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Package the measured pass prefixes or replay both orders on one MI350X."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent


def pack(root, p1, p2, p3=False, p10=False):
    from optimization import STEPS, P1_STEPS, P2_STEPS, P3_STEPS, P10_STEPS, read_steps

    steps = P10_STEPS if p10 else P3_STEPS if p3 else P2_STEPS if p2 else P1_STEPS if p1 else STEPS
    builds = read_steps(root, steps)
    archive = root/"suite.tar.gz"
    seen = {}

    def add(name, data, expected=None):
        digest = sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"corrupt file {name}")
        info = tarfile.TarInfo(f"suite/{name}")
        if digest in seen:
            info.type = tarfile.LNKTYPE
            info.linkname = seen[digest]
            tar.addfile(info)
        else:
            seen[digest] = info.name
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    with tarfile.open(archive, "x:gz", compresslevel=2) as tar:
        for name in ("hip_probe.cpp", "corpus_launch.cpp", "step_suite.py", "summarize_corpus.py",
                     "run_corpus.py", "hip_runtime.py"):
            add(name, (HERE/name).read_bytes())
        add("steps.json", json.dumps(steps).encode())
        for i in range(len(builds)):
            sub = f"run{i}"
            for name in ("run_corpus.py", "hip_runtime.py"):
                add(f"{sub}/{name}", (HERE/name).read_bytes())
            source = root/sub
            manifest = (source/"manifest.json").read_bytes()
            add(f"{sub}/manifest.json", manifest)
            rows = {r["id"]: r for r in map(json.loads, (root/f"step{i}.jsonl").read_text().splitlines())}
            cases = json.loads(manifest)["cases"]
            if len(cases) != len(rows) or {c["id"] for c in cases} != rows.keys():
                raise ValueError("fixture identity drift")
            for j, case in enumerate(cases):
                row = rows[case["id"]]
                if case["index"] != j or row["key"] != case["key"]:
                    raise ValueError((i, j))
                for name, digest in case["files"].items():
                    if Path(name).name != name or name in ("", ".", ".."):
                        raise ValueError(name)
                    path = f"{j:03}/{name}"
                    data = (source/path).read_bytes()
                    if name == "program.hsaco":
                        # Check each exported object against the case-free build.
                        value = 0xcbf29ce484222325
                        for byte in data:
                            value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
                        if f"{value:016x}" != row["hsaco_fnv1a64"]:
                            raise ValueError(f"wrong compiler build at {sub}/{path}")
                    add(f"{sub}/{path}", data, digest)
            print("packed", sub, len(cases), flush=True)
    print(archive, sha256(archive.read_bytes()).hexdigest())


def replay(check):
    from summarize_corpus import load
    steps = json.loads((HERE/"steps.json").read_text())
    order = range(len(steps))
    for i in order:
        subprocess.run([sys.executable, "-B", HERE/f"run{i}/run_corpus.py", "--check"], check=True)
    if check:
        return
    results = HERE/"results"
    results.mkdir()
    for source, output, flags in (("hip_probe.cpp", "hip_probe", []),
                                  ("corpus_launch.cpp", "corpus_launch.so", ["-shared", "-fPIC"])):
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", *flags, HERE/source,
                        "-o", HERE/output], check=True)
        for i in order:
            (HERE/f"run{i}"/output).symlink_to(HERE/output)
    device = None
    for sweep, indices in (("first", order), ("repeat", reversed(order))):
        for i in indices:
            print(sweep, i, steps[i], flush=True)
            out = results/f"run{i}"
            if sweep == "repeat":
                out /= "repeat"
            out.mkdir()
            folder = HERE/f"run{i}"
            subprocess.run([sys.executable, "-B", folder/"run_corpus.py"], cwd=out, check=True)
            current = json.loads((out/"device.json").read_text())
            if device is not None and current != device:
                raise ValueError("device changed")
            device = current
            manifest = json.loads((folder/"manifest.json").read_text())
            for row, case in zip(load(out), manifest["cases"], strict=True):
                if (row["status"] != "pass" or row["id"] != case["id"]
                        or row["hsaco_sha256"] != case["files"]["program.hsaco"]):
                    raise ValueError((sweep, i, row["index"]))
    summarize(results, steps)


def summarize(results, steps):
    from summarize_corpus import load
    with (results/"comparison.csv").open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["step", "pass", "sweep", "cases", "sum_median_us", "previous_over_current"])
        for sweep in (".", "repeat"):
            previous = None
            for i, label in enumerate(steps):
                rows = load(results/f"run{i}"/sweep)
                if any(r["status"] != "pass" for r in rows):
                    raise ValueError(f"failed replay at step {i}")
                total = sum(r["median_us"] for r in rows)
                writer.writerow([i, label, "first" if sweep == "." else sweep, len(rows), total,
                                 previous/total if previous is not None and total else ""])
                previous = total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "check", "run"])
    parser.add_argument("--root", type=Path, default=Path("target/amd-steps"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--p1", action="store_true", help="package the P1 campaign")
    group.add_argument("--p10", action="store_true", help="package the P10 campaign")
    group.add_argument("--p3", action="store_true", help="package the P3 campaign")
    group.add_argument("--p2", action="store_true", help="package the P2 campaign")
    args = parser.parse_args()
    if args.action == "pack":
        if (args.p1 or args.p2 or args.p3 or args.p10) and args.root == Path("target/amd-steps"):
            args.root = Path("target/amd-p10" if args.p10 else "target/amd-p3" if args.p3 else "target/amd-p2" if args.p2 else "target/amd-p1")
        pack(args.root, args.p1, args.p2, args.p3, args.p10)
    else:
        replay(args.action == "check")
