"""Run from the repository root after building both standalone binaries."""
import argparse
import json
import subprocess
import sys

names = ["residual", "luma", "momentum", "distance"]
parser = argparse.ArgumentParser()
parser.add_argument("--workload", choices=names)
parser.add_argument("--rounds", default=5, type=int)
parser.add_argument("--iters", default=65, type=int)
parser.add_argument("--live", action="store_true", help="dedicated test Mac only")
args = parser.parse_args()
if not 1 <= args.rounds <= 100 or not 1 <= args.iters <= 128:
    parser.error("expected 1..100 rounds and 1..128 iterations")

if args.live and args.workload is None:
    parser.error("select one workload for live testing to avoid replaying the failed matrix")
if args.workload:
    names = [args.workload]
for i in range(args.rounds):
    for name in names:
        cmd = ["target/release/examples/compare_metal", "--metal", "target/metal-bench",
               "--workload", name, "--iters", str(args.iters)]
        if args.live:
            cmd.append("--live")
            if i % 2:
                cmd.append("--direct-first")
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
        if result.returncode:
            sys.exit(f"aborted round {i + 1}, {name}, status {result.returncode}. No partial pair retained.")
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        expected = {"kir", "metal", "iogpu"} if args.live else {"kir", "metal"}
        if len(rows) != len(expected) or {r["path"] for r in rows} != expected:
            sys.exit("incomplete result")
        if len({r["n"] for r in rows}) != 1:
            sys.exit("unmatched problem sizes")
        for r in rows:
            if not r["verified"] or r["workload"] != name:
                sys.exit("incorrect result")
            print(json.dumps(dict(round=i + 1, **r), separators=(",", ":")), flush=True)
    names = names[1:] + names[:1]
