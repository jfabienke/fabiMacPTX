"""Run one Metal-shaped client against the reviewed scaling fixtures. No live defaults."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from adapter_pins import air_metal, fingerprints
from silicon import arena, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", type=Path)
    parser.add_argument("--mode", choices=["simulate", "qualify", "live", "apple"], default="simulate")
    parser.add_argument("--full", action="store_true", help="all 23 sizes instead of 7 smoke cases")
    parser.add_argument("--reps", type=int, default=1)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--air", type=Path, help="precompiled textual AIR (KIR only)")
    variant.add_argument("--metallib", type=Path)
    variant.add_argument("--fixed-width", action="store_true")
    args = parser.parse_args()
    require(1 <= args.reps <= 128, "invalid repeat count")
    require(not args.air or args.mode != "apple", "textual AIR requires the KIR adapter")
    if args.mode in ("qualify", "live"):
        require(not args.fixed_width, "only unspecialized fixtures are pinned")
        pins = Path("crates/kir-metal/src/pins.txt").read_text().splitlines()
        require(list(fingerprints()) == pins, "rebuild or review changed AIR evidence")
    if args.mode == "live":
        require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
                and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing live approvals")
    backend = {"simulate": "KIR G13 simulator", "qualify": "KIR G13 qualified offline",
               "live": "KIR G13 Direct IOGPU", "apple": "Apple M1 Ultra"}[args.mode]
    for label, n in (air_metal.PLAN if args.full else air_metal.SMALL):
        case, _ = air_metal.scaling.fixture(label, n)
        initial, ranges, expected = arena(case)
        name = "row_sum" if label == "batch_sum" else label
        width = case["params"][3]["u32"]
        cmd = [args.client, name, str(case["grid"][0]), str(width), str(args.reps),
               *(str(ranges[k][0]) for k in "xyz")]
        if args.metallib:
            cmd.extend(["--metallib", args.metallib])
        if args.air:
            cmd.extend(["--air", args.air])
        if args.fixed_width:
            cmd.append("--fixed-width")
        env = dict(os.environ, KIR_COMPUTE_MODE=args.mode)
        result = subprocess.run(cmd, input=initial + expected, stdout=subprocess.PIPE,
                                check=True, env=env, timeout=600)
        row = json.loads(result.stdout)
        key = "ns" if args.mode in ("apple", "live") else "wall_ns"
        require(row["dev"] == backend and row["verified"] is True
                and row.get("text_air", False) is bool(args.air)
                and row["metallib"] is bool(args.metallib)
                and row["fixed_width"] == (width if args.fixed_width else 0)
                and len(row[key]) == args.reps and min(row[key]) > 0,
                f"wrong backend, input or timing for {label}-{n}")
        print(json.dumps(dict(row, label=label, n=n, mode=args.mode)), flush=True)


if __name__ == "__main__":
    main()
