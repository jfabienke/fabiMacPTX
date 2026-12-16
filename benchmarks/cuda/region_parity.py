"""Measure checked G13 loop variants against native Metal on the same fixtures."""
import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from fixture_runner import digest, encode
import region_steps as steps
import scaling
from scaling_summary import summarize_pairs
from silicon import require

REVIEWED = {
    "uniform": "113fe4bb15ac2989c601ce7b2b1120cc94909e4fb2b672c6bf163c12f8264bf5",
    "structured": "bc78e8f8c40f252fd891075f910b3747245104c6829c0636f0938be6d4d745dd",
    "stream": "d651ba8572237256843064af89d15369fabefc27b882759a672f2fe60640de16",
    "wide": "7999105986d1a34acbe9bf8553d2312617ebbf2daeb647e7d062dd8db08b4f40",
    "launch": "989e9b6ab14f3e2ff35b0d99fb831b009057aab976b89636a60f7d59f089be5c",
}


def cases(stage):
    if stage == "uniform":
        return [(label, n) for label, sizes in scaling.CASES.items() for n in sizes]
    if stage in ("launch", "structured"):
        return [(label, n) for label, n in steps.PLAN if label == "batch_sum" or (label, n) == ("row_sum", 256)]
    if stage == "wide":
        return [(label, n) for label, n in steps.PLAN if label == "gemm4"]
    return steps.PLAN


def pins(stage):
    verified = json.loads((scaling.HERE/f"results/{stage}-pins.json").read_bytes())
    if stage == "uniform":
        original = json.loads((scaling.HERE/"results/scaling-pins.json").read_bytes())
        verified = {**original, **pins("stream"), **pins("structured"), **verified}
    require(digest(encode(verified)) == REVIEWED[stage], "unexpected loop variant")
    return verified


def replay(stage, label, n):
    """Derive exact taken branch counts independently of the compiler."""
    _, access = scaling.fixture(label, n)
    if label in steps.REDUCTIONS:
        width = 256 if label == "batch_sum" else n
        if width == 256 and stage != "stream":
            return replace(access, loop_repeats=None)
        # Eight loads in the fast loop, one in the original loop.
        return replace(access, loop_repeats=[width//2048-1, 0] if width % 2048 == 0
                       else [0, width//256-1])
    if label == "gemm4" and stage == "stream":
        return access
    iterations = n//(4 if label == "gemm" else 2)
    return replace(access, loop_repeats=[iterations-1] if stage == "uniform" else [iterations-1, 0])


def prepare(stage):
    out = steps.ROOT/stage
    verified = pins(stage)
    for label, n in cases(stage):
        region = (label, n) in steps.PLAN
        scaling.prepare(out/"release/fabimacptx", out, label, n, batch_loads=region,
                        replay=replay(stage, label, n) if region else None)
        key = f"{label}-{n}"
        require(json.loads((out/f"{key}.json").read_bytes()) == verified[key], f"{key} changed")


def live(stage, smoke):
    require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
            and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing Mac13,2 opt-ins")
    out = steps.ROOT/stage
    verified = pins(stage)
    plan = cases(stage)
    if smoke:
        plan = [(k, n) for k, n in plan if n == scaling.CASES[k][0] or (k == "row_sum" and n == 16384)]
    for i in range(1 if smoke else 3):
        for label, n in (reversed(plan) if i == 1 else plan):
            first = (plan.index((label, n))+i) % 2 == 0
            row = scaling.measure(out/"release/fabimacptx", out, label, n, verified[f"{label}-{n}"],
                                  i+1, 3 if smoke else 101, first, batch_loads=(label, n) in steps.PLAN)
            print(json.dumps(row), flush=True)


def report(stage, path):
    rows = map(json.loads, path.read_text().splitlines())
    table = summarize_pairs(rows, pins(stage), cases(stage))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=REVIEWED)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    if args.prepare:
        prepare(args.stage)
    elif args.live:
        live(args.stage, args.smoke)
    else:
        report(args.stage, args.summary)
