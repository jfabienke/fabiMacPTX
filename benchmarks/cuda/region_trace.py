"""Reduce one Instruments metal-gpu-intervals export to anonymous launch timings."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from fixture_runner import digest, encode
from guarded import valid_live
from region_steps import cli, directory, reviewed_pins
import air_metal
import scaling
from silicon import require


def matrix_pin(air, stage):
    return air_metal.reviewed(stage=stage)["gemm-32"] if air else reviewed_pins()["gemm-32"]["paired"]


def check_report(report, air=False, stage=None):
    pin = matrix_pin(air, stage)["evidence"]
    require(report["ok"] and report["hash"] == pin["shader"]
            and report["kernel"] == "gemm" and report["tier"] == "O3"
            and report["fp"] == "strict" and report["sb"] == ("rr8" if air and not stage else "batch0")
            and (not stage or report.get("launch_specialized") is True)
            and report["sim_ok"] and report["sim_ulp"] == report["max_ulp"] == 0
            and valid_live(report["live"], 101)
            and digest(bytes.fromhex(report["live_output_hex"])) == pin["arena_sha256"],
            "unverified matrix run")


def record(out, air=False, stage=None):
    """Capture one pinned matrix run in a new local directory."""
    opts = ("FABIMACPTX_LIVE_GO", "FABIMACPTX_HOST_ALLOW")
    require([os.getenv(k) for k in opts] == ["1", "Mac13,2"], "missing Mac13,2 opt-ins")
    pin = matrix_pin(air, stage)
    case, _ = scaling.fixture("gemm", 32)
    source = air_metal.AIR.read_bytes() if air else scaling.module("gemm")
    data = encode(dict(case, buffer_guards=True))
    root = air_metal.directory(stage) if air else directory("paired")
    program = root/"release/fabimacptx" if air else cli("paired")
    si = (root/"gemm-32.bin").read_bytes()
    require(digest(source) == pin["air" if air else "ptx"]
            and digest(data) == pin["evidence"]["guarded_case_sha256"]
            and digest(si) == pin["evidence"]["trace"]["si_sha256"], "unexpected inputs")
    out.mkdir(mode=0o700)
    report = out/"profile.json"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/("input.ll" if air else "input.ptx")
        path.write_bytes(source)
        path.with_suffix(".json").write_bytes(data)
        path.with_suffix(".bin").write_bytes(si)
        cmd = ["xcrun", "xctrace", "record", "--template", "Metal System Trace",
               "--time-limit", "15s", "--output", out/"matrix.trace",
               "--target-stdout", report.resolve()]
        for key in opts:
            cmd.extend(["--env", f"{key}={os.environ[key]}"])
        subprocess.run(cmd + ["--launch", "--", program.resolve(), "eval", path,
                              "--kernel", "gemm", "--case", path.with_suffix(".json"),
                              "--g13", "--O3", "--fp", "strict", "--sb", "rr8" if air and not stage else "batch0",
                              "--require-si", path.with_suffix(".bin"), "--require-bindings",
                              encode(pin["bindings"]).decode(), "--live", "--iters", "101",
                              "--device-output-hex"], check=True)
    check_report(json.loads(report.read_bytes()), air, stage)


def timings(path, pid, report, air=False, stage=None):
    check_report(report, air, stage)
    status = report["live"]
    root = ET.parse(path)
    cols = [col.findtext("mnemonic") for col in root.findall(".//schema/col")]
    refs = {el.get("id"): el for el in root.iter() if el.get("id")}
    compute, fragments = [], []
    for row in root.findall(".//row"):
        data = dict(zip(cols, (refs.get(el.get("ref"), el) for el in row), strict=True))
        if data["state"].get("fmt") != "Active":
            continue
        start, duration = int(data["start"].text), int(data["duration"].text)
        if data["channel-name"].text == "Fragment":
            fragments.append((start, start+duration))
        elif (data["channel-name"].text == "Compute"
              and data["process"].get("fmt") == f"fabimacptx ({pid})"):
            compute.append((start, duration, int(data["start-latency"].text)))
    require(len(compute) == 102, "expected one verification and 101 replays")
    trials = sorted(compute)[1:]
    ns = sorted(d for _, d, _ in trials)
    for p in (50, 90, 99):
        # Completion reports subtract two integer nanosecond timestamps.
        # Preserve the exported intervals, including a one-ns p90 difference
        # observed in the AIR trace. Keep the original paired trace exact.
        delta = ns[p] - status[f"p{p}_ns"]
        require(abs(delta) <= (1 if air else 0), f"GPU p{p} mismatch of {delta} ns")
    for i, (start, duration, latency) in enumerate(trials, 1):
        yield i, duration, latency, int(any(lo <= start < hi for lo, hi in fragments))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air", action="store_true", help="use the pinned AIR-derived 32×32 GEMM")
    parser.add_argument("--stage", choices=air_metal.STAGES, help="profile the specified AIR optimization")
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("live-record").add_argument("out", type=Path)
    extract = modes.add_parser("extract")
    extract.add_argument("intervals", type=Path)
    extract.add_argument("pid", type=int)
    extract.add_argument("report", type=Path)
    args = parser.parse_args()
    air = args.air or args.stage is not None
    if args.action == "live-record":
        record(args.out, air, args.stage)
        sys.exit(0)
    rows = list(timings(args.intervals, args.pid, json.loads(args.report.read_bytes()), air, args.stage))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trial", "duration_ns", "submit_to_start_ns", "fragment_active_at_start"])
    writer.writerows(rows)
