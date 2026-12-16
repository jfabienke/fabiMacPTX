"""Compare O3 address folding, butterfly shuffles and paired matrix loads."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

import guarded
import scaling
from fixture_runner import digest, encode
from silicon import require

ROOT = Path("target/scale-opt")
BASE = Path("target/g13-scale")
REDUCTIONS = ("row_sum", "batch_sum")
MATRICES = ("gemm", "gemm4")
PLAN = [(label, n) for label in REDUCTIONS + MATRICES for n in scaling.CASES[label]]
PINS = scaling.HERE / "results/region-steps-pins.json"
REVIEWED = "aac75dc5486248e19d248a999e6ed351758671c0eba9fb2da8d8c588e95cd04b"
SMOKE = "b7452854c052e2b23f90d9dd016c79c22abfb2ebfc4423bdf0273c1db7728188"


def stages(label):
    # The matrix kernels contain no butterfly shuffles.
    return ("base", "indexed", "butterfly" if label in REDUCTIONS else "paired")


def directory(stage):
    return {"base": BASE, "indexed": ROOT/"build", "butterfly": ROOT/"both", "paired": ROOT/"both"}[stage]


def cli(stage):
    root = Path("target") if stage == "base" else directory(stage)
    return root/"release/fabimacptx"


def interface(row):
    # Register demand (descriptor byte 19) can change. Each complete
    # descriptor is still pinned for pre-submit comparison by the CLI.
    bindings = row["bindings"].copy()
    usc = bytes.fromhex(bindings.pop("usc_hex"))
    require(len(usc) == 23 and usc[18] == 0x8d and 2 <= usc[19] <= 32, "invalid USC")
    return bindings, usc[:19], usc[20:]


def traffic(row):
    return {k: v for k, v in row["evidence"]["trace"].items()
            if k not in ("instructions", "si_sha256")}


def collect(plan=PLAN):
    pins = {}
    original = json.loads((scaling.HERE/"results/scaling-pins.json").read_bytes())
    require(digest(encode(original)) == scaling.REVIEWED, "unexpected reference")
    for label, n in plan:
        key = f"{label}-{n}"
        pins[key] = {}
        ref = original[key]
        for stage in stages(label):
            row = json.loads((directory(stage)/f"{key}.json").read_bytes())
            if stage == "base":
                require(row == ref, "wrong base")
            require(row["ptx"] == ref["ptx"] and interface(row) == interface(ref)
                    and all(row["evidence"][k] == ref["evidence"][k]
                            for k in ("tier", "fp", "guarded_case_sha256", "arena_sha256")),
                    "inputs or outputs changed")
            require(traffic(row) == traffic(ref), "memory or control flow changed")
            pins[key][stage] = row
    return pins


def live(smoke):
    require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
            and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing Mac13,2 opt-ins")
    plan = [(k, n) for k, n in PLAN if n == scaling.CASES[k][0]] if smoke else PLAN
    pins = collect(plan)
    require(digest(encode(pins)) == (SMOKE if smoke else REVIEWED), "unreviewed inputs")
    for i in range(1 if smoke else 3):
        for label, n in (reversed(plan) if i == 1 else plan):
            order = stages(label)
            j = i % len(order)
            for stage in order[j:]+order[:j]:
                pin = pins[f"{label}-{n}"][stage]
                row = scaling.measure(cli(stage), directory(stage), label, n, pin, i+1,
                                      3 if smoke else 101, False, with_metal=False,
                                      batch_loads=stage == "paired")
                print(json.dumps(dict(row, stage=stage)), flush=True)


def reviewed_pins():
    pins = json.loads(PINS.read_bytes())
    require(digest(encode(pins)) == REVIEWED, "wrong pins")
    return pins


def validated(rows):
    pins = reviewed_pins()
    groups = {(label, n, stage): {} for label, n in PLAN for stage in stages(label)}
    for row in rows:
        label, n, stage, i = (row[k] for k in ("label", "size", "stage", "round"))
        require((label, n, stage) in groups, "unexpected trial")
        rounds = groups[label, n, stage]
        pin = pins[f"{label}-{n}"][stage]
        blocks = dict(gemm=n*n//256, gemm4=n*n//1024, row_sum=1).get(label, n//256)
        require(row["blocks"] == blocks and row["width"] == (256 if label == "batch_sum" else n),
                "wrong launch shape")
        require(i in (1, 2, 3) and i not in rounds and guarded.valid_live(row["g13"], 101)
                and row["pin_sha256"] == digest(encode(pin)), "invalid elapsed time or identity")
        rounds[i] = row["g13"]
    require(all(len(r) == 3 for r in groups.values()), "incomplete comparison")
    return pins, groups


def choose_tile(n, groups):
    """Choose one or four outputs per lane on the 48-core test host.

    Both pinned variants fit the 256-thread residency check. If grouping
    four rows would leave more cores idle, insist on two calibration wins
    before accepting it. The third round stays out of the decision.
    """
    require(n in scaling.CASES["gemm4"], "unmeasured tile size")
    single = groups["gemm", n, "paired"]
    four = groups["gemm4", n, "paired"]
    savings = [single[i]["p50_ns"] - four[i]["p50_ns"] for i in (1, 2)]
    fewer_cores = min(n*n//1024, 48) < min(n*n//256, 48)
    if (min(savings) if fewer_cores else sum(savings)) > 0:
        return "gemm4"
    return "gemm"


def tiles(rows):
    pins, groups = validated(rows)
    print("size,kernel,blocks,held_out_p50_us,other_p50_us")
    for n in scaling.CASES["gemm4"]:
        hashes = {pins[f"{label}-{n}"]["paired"]["evidence"]["arena_sha256"]
                  for label in MATRICES}
        require(len(hashes) == 1, "matrix results differ")
        choice = choose_tile(n, groups)
        other = "gemm" if choice == "gemm4" else "gemm4"
        blocks = n*n//(1024 if choice == "gemm4" else 256)
        print(n, choice, blocks, groups[choice, n, "paired"][3]["p50_ns"]/1000,
              groups[other, n, "paired"][3]["p50_ns"]/1000, sep=",")


def summary(rows):
    pins, groups = validated(rows)
    print("label,size,stage,instructions,p50_us,p90_us,p99_us,step_speedup,overall_speedup")
    for label, n in PLAN:
        for stage in stages(label):
            rounds = groups[label, n, stage]
            p50, p90, p99 = (median(r[f"p{p}_ns"] for r in rounds.values()) for p in (50, 90, 99))
            if stage == "base":
                base = previous = p50
            insts = pins[f"{label}-{n}"][stage]["evidence"]["trace"]["instructions"]
            print(label, n, stage, insts, p50/1000, p90/1000, p99/1000,
                  round(previous/p50, 3), round(base/p50, 3), sep=",")
            previous = p50


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summary", type=Path)
    mode.add_argument("--tiles", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    if args.live:
        live(args.smoke)
    elif args.summary:
        summary(map(json.loads, args.summary.read_text().splitlines()))
    elif args.tiles:
        tiles(map(json.loads, args.tiles.read_text().splitlines()))
    else:
        for label, n in PLAN:
            for stage in stages(label)[1:]:
                scaling.prepare(cli(stage), directory(stage), label, n, batch_loads=stage == "paired")
        require(digest(encode(collect())) == REVIEWED, "unexpected code generation")
