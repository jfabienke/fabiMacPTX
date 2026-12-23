#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Prepare offline, check, execute on a dedicated MI350X, or replay a journal."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

import campaign_report as report
import campaign_structured as structured
import composition
import fp64
import run_corpus as hiprun

HERE = Path(__file__).resolve().parent
FILES = ("run_campaign.sh", "campaign.py", "campaign_report.py", "campaign_structured.py", "composition.py",
         "hip_probe.cpp", "corpus_launch.cpp", "hip_runtime.py", "run_corpus.py",
         "fp64.py", "matrix.py", "throughput.py", "gemm_reference.cpp")
MAPS = [(family, n) for family in ("vector_add", "saxpy") for n in (1013, 65536)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fnv(data):
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


def corpus_rows(root):
    manifest = json.loads((root / "manifest.json").read_text())
    rows = manifest["cases"]
    ids = {c["id"] for c in rows}
    if (len(rows) != 744 or len(ids) != 744 or len({c["key"] for c in rows}) != 634
            or manifest["signature"] != hiprun.SIGNATURE
            or sha256("\n".join(sorted(ids)).encode()).hexdigest() != hiprun.SIGNATURE):
        raise ValueError("unrecognized fixture set")
    return rows


def validate_corpus(root):
    prior, current = [corpus_rows(root / key) for key in ("original", "current")]
    variants, profiles = Counter(), set()
    for i, (a, b) in enumerate(zip(prior, current, strict=True)):
        if (a["index"], a["id"], a["key"]) != (i, b["id"], b["key"]) or b["index"] != i:
            raise ValueError(("unmatched fixture", i))
        if b["variants"]:
            profiles.add((b["key"], tuple(b["block"]), b["mode"]))
        if [v["variant"] for v in b["variants"]] not in (
                [], ["checked_operands"], ["compact_words"], ["compact_panel"],
                ["general_operands"], ["large_bounds"], ["parallel_operands"],
                ["clock_operands"], ["map_wide", "map_packed"]):
            raise ValueError(("unexpected variants", i))
        for j, v in enumerate(b["variants"]):
            if v["index"] != 744+2*i+j:
                raise ValueError("incorrect variant index")
            variants[v["variant"]] += 1
        for c in [a, b, *b["variants"]]:
            hiprun.ROOT = root / ("original" if c is a else "current")
            path, buffers, steps = hiprun.read_case(c)
            if len(steps) > 128:
                raise ValueError("too many dispatches")
            for _, _, args in steps:
                if len(args) > 32:
                    raise ValueError("too many arguments")
                for arg in args:
                    hiprun.relocate(arg, [0]*len(buffers), buffers)
            if c is not a and fnv((path/"program.hsaco").read_bytes()) != c["fnv"]:
                raise ValueError(("case-free object mismatch", i))
            c["dispatches"] = len(steps)
    expected = {"checked_operands": 674, "compact_words": 9, "compact_panel": 9,
                "general_operands": 13, "large_bounds": 13,
                "parallel_operands": 2, "clock_operands": 6,
                "map_wide": 8, "map_packed": 8}
    if len(profiles) != 643 or variants != expected:
        raise ValueError("expected 643 profiles and 742 alternatives")
    return prior, current


def orders(seq):
    return enumerate((seq, list(reversed(seq))))


def plan(root):
    meta = root / "campaign.json"
    manifest = json.loads(meta.read_text())
    for name, value in manifest["files"].items():
        if digest(root / name) != value:
            raise ValueError(f"changed campaign file {name}")
    original, current = validate_corpus(root)
    hiprun.ROOT = root / "maps"
    groups = composition.checked_groups()
    cases = structured.validate(manifest["structured"])
    hiprun.ROOT = root
    tasks = []
    for phase in (0, 1):
        for (family, n), group in zip(MAPS, groups, strict=True):
            sweep = group[phase]
            if f"/{family}/" not in sweep["domain"] or f"/{n}/" not in sweep["domain"]:
                raise ValueError("wrong map workload")
            variants = list(zip(("control", "wide", "packed"), sweep["items"], strict=True))
            for d, order in orders(variants):
                for mode, item in order:
                    info = dict(sha256=item["files"]["program.hsaco"], dispatches=1,
                                logical_bytes=12*n, flops=n*(2 if family == "saxpy" else 1))
                    tasks.append((("maps", phase, d, f"{family}_{n}", mode), info, item))
    for d, order in orders(list(zip(original, current, strict=True))):
        for a, b in order:
            items = [("original", a), ("current", b), *((v["variant"], v) for v in b["variants"])]
            for mode, item in items[::1 if d == 0 else -1]:
                key = ("corpus", 0, d, a["index"], mode)
                info = dict(id=a["id"], entry=a["key"], sha256=item["files"]["program.hsaco"],
                            dispatches=item["dispatches"])
                tasks.append((key, info, item))
    for phase in (0, 1):
        for d, order in orders(cases):
            for case in order:
                name = case["name"]
                key = ("structured", phase, d, case["group"], case["variant"])
                info = dict(name=name, batch=1 if name.startswith("gemm") else 10,
                            logical_bytes=case["logical_bytes"], flops=case.get("flops"),
                            work=case.get("flops", case["n"]), sha256=manifest["files"][name+".hsaco"])
                tasks.append((key, info, case))
    if len(tasks) != 4748 or len({k for k, _, _ in tasks}) != len(tasks):
        raise ValueError("incomplete or duplicated campaign")
    print("Verified", dict(Counter(k[0] for k, _, _ in tasks)), "timing records", flush=True)
    return digest(meta), tasks, groups


def package(args):
    from package_corpus import export
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    current = out / "current"
    if not args.reuse:
        export(Path("target/cuda-corpus"), current, args.cli, args.baseline, compare=True)
    verified = {r["id"]: r for r in map(json.loads, args.baseline.read_text().splitlines())
                if r["target"] == "gfx950" and r["passed"]}
    for item in corpus_rows(current):
        ref = verified[item["id"]]
        actual = [(v["variant"], v["fnv"]) for v in item["variants"]]
        expected = [(v["id"], v["fnv1a64"]) for v in ref["composition"]["candidates"]]
        if (item["fnv"] != ref["hsaco_fnv1a64"] or actual != expected or item["key"] != ref["key"]
                or item["block"] != ref["block"] or item["mode"] != ref["mode"]):
            raise ValueError("current objects do not match offline comparison")
    prior = HERE / "results/mi350x-corpus-corrected-2026-12-20/results.jsonl"
    archive = out / "campaign.tar.gz"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        for name in FILES:
            shutil.copyfile(HERE / name, root / name)
        for label, src in (("current", current), ("original", args.original)):
            dest = root/label
            dest.mkdir()
            rows = corpus_rows(src)
            if label == "original":
                for case, ref in zip(rows, map(json.loads, prior.read_text().splitlines()), strict=True):
                    if (ref["status"] != "pass" or case["id"] != ref["id"]
                            or case["files"]["program.hsaco"] != ref["hsaco_sha256"]):
                        raise ValueError("expected the original corrected hardware baseline")
            shutil.copyfile(src/"manifest.json", dest/"manifest.json")
            for row in rows:
                for item in [row, *row.get("variants", [])]:
                    name = f"{item['index']:03}"
                    shutil.copytree(src/name, dest/name)
        maps = out/"maps.tar.xz"
        composition.package(args.cli, maps)
        with tarfile.open(maps) as tar:
            tar.extractall(root/"maps", filter="data")
        raw = subprocess.check_output(["cargo", "run", "--offline", "--release", "-q",
                                      "-p", "amd-codegen", "--example", "dump_campaign", "--", root],
                                      text=True)
        (out/"structured.csv").write_text(raw)
        rows = []
        for row in csv.DictReader(raw.splitlines()):
            name = row.pop("name")
            asm = subprocess.check_output(["llvm-objdump", "-d", "--mcpu=gfx950",
                                           root/(name+".hsaco")], text=True)
            if "<unknown>" in asm or "s_endpgm" not in asm:
                raise ValueError(name)
            rows.append(dict(name=name, **{k: int(v) for k, v in row.items()}))
        files = [*FILES, "maps/manifest.json", "current/manifest.json", "original/manifest.json",
                 *(row["name"]+".hsaco" for row in rows)]
        meta = dict(structured=rows, files={name: digest(root/name) for name in files})
        (root/"campaign.json").write_text(json.dumps(meta, indent=2))
        plan(root)
        with tarfile.open(archive, "w:gz", compresslevel=2) as tar:
            tar.add(root, arcname="campaign")
    (out/"campaign.sha256").write_text(f"{digest(archive)}  {archive.name}\n")
    print(archive, digest(archive))


def check_device(dev):
    if (hiprun.validate_mi300x_compatibility(dev, "gfx950", min_max_threads=1024)
            or dev.device_count != 1 or dev.multi_processor_count != 256 or dev.total_global_mem < 280*2**30
            or min(dev.hip_runtime_version, dev.hip_driver_version) <= 0):
        raise ValueError("requires one dedicated MI350X with known HIP versions")


def init():
    for src, name, flags in [("hip_probe.cpp", "hip_probe", []),
                             ("corpus_launch.cpp", "corpus_launch.so", ["-shared", "-fPIC"])]:
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", *flags, HERE/src,
                        "-o", HERE/name], check=True)
    subprocess.run(["g++", "-shared", "-fPIC", "-O3", "-march=native", "-ffp-contract=off",
                    HERE/"gemm_reference.cpp", "-o", HERE/"host.so"], check=True)
    hip = hiprun.CtypesHipBackend(probe_bin=HERE/"hip_probe")
    hip.init()
    hip.set_device(0)
    dev = hip.discover_device(0)
    check_device(dev)
    hiprun.ROOT = HERE
    return hip, hiprun.native_launcher(), dev.to_dict()


def results(folder, fingerprint, tasks, groups):
    totals = report.report(folder, [(key, info) for key, info, _ in tasks], fingerprint)
    state = json.loads((folder/"device.json").read_text())
    rows = {}
    with (folder/"trials.jsonl").open() as stream:
        for record in map(json.loads, stream):
            domain, phase, d, name, variant = record["key"]
            if domain == "maps":
                rows[phase, d, name, variant] = record["raw"]
    pairs = []
    for (family, n), group in zip(MAPS, groups, strict=True):
        pair = []
        for phase, sweep in enumerate(group):
            it = iter(rows[phase, d, f"{family}_{n}", mode] for d, modes in
                      orders(["control", "wide", "packed"]) for mode in modes)
            entry = composition.measure(sweep, state["stack"], lambda _: next(it))
            entry["run_id"] = f"{state['run']}-{phase}"
            pair.append(entry)
        pairs.append(pair)
    if state["kind"] == "hardware":
        from types import SimpleNamespace
        check_device(SimpleNamespace(**state["device"]))
        payload = dict(schema=1, device=state["device"], pairs=pairs)
        (folder/"evidence.json").write_text(json.dumps(payload, indent=2))
        for row in totals:
            if row["sweep"] == "mean":
                print(row["objective"], row["policy"], f"{row['original_over_policy']:.4f}x vs original")
    print(state["kind"], "validated", len(tasks), "records")


def execute(folder, fingerprint, tasks, groups, mock=False):
    import uuid
    folder.mkdir()
    if mock:
        device = dict(mock=True)
    else:
        hip, launch, device = init()
    stack = {k: v for k, v in device.items() if k not in ("pci_bus_id", "device_id", "probe_source")}
    key = sha256(json.dumps(stack, sort_keys=True).encode()).hexdigest()
    state = dict(campaign=fingerprint, stack=key, device=stack, run=uuid.uuid4().hex,
                 kind="simulation" if mock else "hardware")
    (folder/"device.json").write_text(json.dumps(state, indent=2))
    print("Device stack", key, flush=True)
    start = time.monotonic()
    with (folder/"trials.jsonl").open("x") as stream:
        for i, (identity, info, case) in enumerate(tasks):
            domain, phase, d, name, mode = identity
            if i % 100 == 0:
                print(i, domain, round(time.monotonic()-start, 1), "s", flush=True)
            (folder/"active.json").write_text(json.dumps(identity))
            if domain == "structured":
                if mock:
                    raw = dict(name=info["name"], batch=info["batch"], flops=info["work"],
                               ns=[1000]*fp64.SAMPLES)
                else:
                    raw = structured.measure(hip, case, bool(phase))
            else:
                if mock:
                    t = [1.0]*info["dispatches"]
                    raw = dict(status="pass", failures={}, bad_runs=0, warmup_us=t,
                               dispatches=len(t), samples_us=[t]*hiprun.SAMPLES, replay_ns=[2000]*hiprun.SAMPLES)
                else:
                    hiprun.ROOT = HERE / ("maps" if domain == "maps" else
                                          "original" if mode == "original" else "current")
                    raw = hiprun.run_case(hip, case, launch, time_replay=True)
            print(json.dumps(dict(key=identity, info=info, stack=key, raw=raw)), file=stream, flush=True)
            if domain != "structured":
                report.intervals(raw, info["dispatches"])
    results(folder, fingerprint, tasks, groups)
    (folder/"active.json").unlink()
    (folder/"complete.json").write_text(json.dumps(dict(records=len(tasks), campaign=fingerprint,
                                                        elapsed_s=time.monotonic()-start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("package", "check", "rehearse", "live", "report"))
    parser.add_argument("--out", type=Path, default=Path("target/mi350x-campaign"))
    parser.add_argument("--original", type=Path, default=Path("target/hip-corpus-fix"))
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--baseline", type=Path, default=Path("target/composition/final.jsonl"))
    parser.add_argument("--reuse", action="store_true", help="reuse the checked current export")
    args = parser.parse_args()
    if args.action == "package":
        package(args)
        return
    action = args.action
    inputs = plan(HERE)
    folder = HERE/"results"
    if action == "live":
        execute(folder, *inputs)
    elif action == "report":
        results(folder, *inputs)
    elif action == "rehearse":
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)/"host.so"
            subprocess.run(["c++", "-shared", "-fPIC", "-O3", "-ffp-contract=off",
                            HERE/"gemm_reference.cpp", "-o", lib], check=True)
            fp64.HERE = lib.parent
            structured.check_inputs()
            execute(Path(tmp)/"mock", *inputs, mock=True)


if __name__ == "__main__":
    main()
