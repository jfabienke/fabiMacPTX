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
    parser.add_argument("--mode", choices=["simulate", "qualify", "live", "replay", "apple"], default="simulate")
    parser.add_argument("--full", action="store_true", help="all 23 sizes instead of 7 smoke cases")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--latency", action="store_true", help="measure setup, first result and each encode through completion")
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--capture", action="store_true", help="time immutable repeats after capturing the first replay dispatch")
    plans.add_argument("--mapped", action="store_true", help="read verified GPU output in place on a resident buffer")
    parser.add_argument("--split", action="store_true", help="use separate X/Y and Z allocations and read only Z")
    parser.add_argument("--group", type=int, default=1, help="commands per mapped warm request, with one final read")
    parser.add_argument("--separate", action="store_true", help="control using one request per command within a group")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--air", type=Path, help="precompiled textual AIR (KIR only)")
    variant.add_argument("--metallib", type=Path)
    parser.add_argument("--air-pack", type=Path, help="trusted preimport for the exact --metallib (KIR only)")
    variant.add_argument("--fixed-width", action="store_true")
    args = parser.parse_args()
    require(1 <= args.reps <= 128, "invalid repeat count")
    require(1 <= args.group <= 128 and (args.mapped or args.group == 1), "invalid mapped group")
    require(not args.split or args.mapped, "--split requires --mapped")
    require(not args.separate or args.group > 1, "--separate requires --group > 1")
    require(not (args.capture or args.mapped) or (args.mode == "replay" and args.latency),
            "--capture and --mapped require --mode replay --latency")
    require(not args.air or args.mode != "apple", "textual AIR requires the KIR adapter")
    require(not args.air_pack or (args.metallib and args.mode != "apple"),
            "--air-pack requires --metallib and the KIR adapter")
    if args.mode in ("qualify", "live", "replay"):
        require(not args.fixed_width, "only unspecialized fixtures are pinned")
        pins = Path("crates/kir-metal/src/pins.txt").read_text().splitlines()
        require(list(fingerprints()) == pins, "rebuild or review changed AIR evidence")
        pointwise = Path("crates/kir-metal/src/pins-canonical-pointwise.txt").read_text().splitlines()
        require(list(fingerprints(canonical_pointwise=True)) == pointwise,
                "review changed canonical pointwise evidence")
    if args.mode in ("live", "replay"):
        require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
                and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing live approvals")
    backend = {"simulate": "KIR G13 simulator", "qualify": "KIR G13 qualified offline",
               "replay": "KIR G13 Direct IOGPU replay",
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
        env.pop("KIR_BENCH_PIPELINE", None)
        env.pop("KIR_BENCH_GROUP", None)
        env.pop("KIR_CAPTURE_REPLAY", None)
        env.pop("KIR_RESIDENT_REPLAY", None)
        env.pop("KIR_RESIDENT_OUTPUT", None)
        if args.split:
            env["KIR_RESIDENT_OUTPUT"] = "1"
        env.pop("KIR_RESIDENT_COUNT", None)
        env.pop("KIR_RESIDENT_SEPARATE", None)
        if args.separate:
            env["KIR_RESIDENT_SEPARATE"] = "1"
        if args.mapped:
            env["KIR_RESIDENT_REPLAY"] = "1"
            env["KIR_RESIDENT_COUNT"] = str(args.group)
        if args.capture:
            env["KIR_CAPTURE_REPLAY"] = "1"
        env.pop("KIR_METALLIB_AIR_PACK", None)
        if args.air_pack:
            env["KIR_METALLIB_AIR_PACK"] = str(args.air_pack)
        if args.latency:
            env["KIR_MEASURE_LATENCY"] = "1"
        result = subprocess.run(cmd, input=initial + expected, stdout=subprocess.PIPE,
                                check=True, env=env, timeout=600)
        row = json.loads(result.stdout)
        if args.latency and args.mode == "replay":
            changed = sum(len(initial[i:i+4096]) for i in range(0, len(initial), 4096)
                          if initial[i:i+4096] != expected[i:i+4096])
            if args.mapped:
                # The pinned scaling cases have one initialized output. Verify
                # the exact repeated word and trim untouched lanes independently.
                lo, hi = ranges["z"]
                require(row.get("output_view_bytes") == (hi - lo if args.split else None), "incorrect output view")
                while lo < hi and initial[lo:lo+4] == expected[lo:lo+4]:
                    lo += 4
                while hi > lo and initial[hi-4:hi] == expected[hi-4:hi]:
                    hi -= 4
                require(initial[lo:hi] == initial[lo:lo+4] * ((hi-lo)//4)
                        and row["commands_per_sample"] == args.group
                        and row["requests_per_sample"] == (args.group if args.separate else 1)
                        and row["warm_fill_bytes"] == (hi-lo) * args.group, "incorrect in-place fill")
            require(row["arena_bytes"] == len(initial) and row["warm_upload_bytes"] == (0 if args.mapped else changed)
                    and row.get("captured", False) is args.capture
                    and row.get("mapped", False) is args.mapped
                    and (not args.mapped or row.get("first_publish_bytes") == 0)
                    and row.get("capture_output_bytes", 0) == (len(initial) if args.capture else 0)
                    and row["publish_bytes"] == (0 if args.capture or args.mapped else changed),
                    f"incorrect copy volume for {label}-{n}")
        if args.latency:
            require(len(row["setup_ns"]) == 3 and min(row["setup_ns"]) >= 0
                    and len(row["dispatch_ns"]) == args.reps + 1 and min(row["dispatch_ns"]) > 0
                    and row["first_result_ns"] >= sum(row["setup_ns"]) + row["dispatch_ns"][0],
                    f"incomplete latency measurements for {label}-{n}")
        key = "ns" if args.mode in ("apple", "live", "replay") else "wall_ns"
        require(row["dev"] == backend and row["verified"] is True
                and row.get("text_air", False) is bool(args.air)
                and row["metallib"] is bool(args.metallib)
                and row["fixed_width"] == (width if args.fixed_width else 0)
                and len(row[key]) == args.reps and min(row[key]) > 0,
                f"wrong backend, input or timing for {label}-{n}")
        if args.air_pack:
            row["preimported"] = True
        print(json.dumps(dict(row, label=label, n=n, mode=args.mode)), flush=True)


if __name__ == "__main__":
    main()
