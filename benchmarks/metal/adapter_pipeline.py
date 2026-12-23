"""Compare verified independent replay on one and two resident queues and Metal."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess

from adapter_pins import air_metal, fingerprints
from silicon import arena, require

VARIANTS = ("serial", "prefetch", "overlap", "batch", "metal-pair", "metal-batch")
NATIVE = ("host", "native", "metal-independent", "metal-shared")
LIVE = {"FABIMACPTX_LIVE_GO": "1", "FABIMACPTX_HOST_ALLOW": "Mac13,2"}


def health():
    raw = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-w", "0"])
    fields = [re.search(rb'"' + name + rb'"=(\d+)', raw) for name in (b"recoveryCount", b"lastRecoveryTime")]
    require(all(fields), "missing recovery telemetry")
    return [int(field[1]) for field in fields]


def measure(row, count, reps):
    variant = row["variant"]
    metal = variant.startswith("metal-")
    fixed = variant in NATIVE
    require((variant in VARIANTS or fixed) and row["verified"] is True and row["count"] == count
            and type(row["count"]) is int and 2 <= count <= 16 and 1 <= reps <= 128
            and type(row["arena_bytes"]) is int and row["arena_bytes"] > 0
            and row["dev"] == ("Apple M1 Ultra" if metal else "KIR G13 Direct IOGPU replay"),
            "invalid replay contract")
    fields = ("group_ns", "gpu_ns", "native_group_ns")
    if not fixed:
        fields += ("single_ns", "native_single_ns")
    for field in fields:
        present = {"native_single_ns": metal, "native_group_ns": metal and variant != "metal-pair"}.get(field, True)
        samples = row[field]
        require(len(samples) == (reps if present else 0)
                and all(type(t) is int and t > 0 for t in samples), "invalid "+field)
    require(len(row["setup_ns"]) == 3 and all(type(t) is int and t >= 0 for t in row["setup_ns"])
            and all(type(row[k]) is int for k in ("first_ns","compile_ns"))
            and (row["compile_ns"] == 0 if metal else row["compile_ns"] > 0), "invalid setup")
    for native, elapsed in (("native_group_ns", "group_ns"), ("native_single_ns", "single_ns")):
        if not fixed or elapsed == "group_ns":
            require(all(a <= b for a,b in zip(row[native], row[elapsed])), "invalid native duration")
    build = sum(row["setup_ns"]) + row["compile_ns"]
    require(0 < build <= row["first_ns"], "invalid build cost")
    if fixed:
        size, prefix = row["arena_bytes"], row["prefix"]
        require(count <= 8 and type(prefix) is int and 0 < prefix < size-512 and prefix % 256 == 0,
                "invalid native geometry")
        upload = {"host": 2*size, "metal-independent": count*size}.get(variant, prefix+count*(size-prefix))
        require(type(row["uploaded"]) is int and row["uploaded"] == upload and
                type(row["filled"]) is int and 0 < row["filled"] <= count*(size-prefix-512)
                and row["filled"] % count == 0, "invalid batch transfers")
        return (build, row["first_ns"], median(row["group_ns"])/count, median(row["gpu_ns"])/count)
    require(type(row["prime_ns"]) is int and row["prime_ns"] > 0, "invalid prime")
    return (build, row["first_ns"], row["prime_ns"], median(row["single_ns"]),
            median(row["group_ns"])/count, median(row["gpu_ns"])/count)


def summarize(rows, variants=VARIANTS, plan=None):
    plan = air_metal.PLAN if plan is None else plan
    require(rows and len(rows) == len(variants)**2 * len(plan), "incomplete comparison")
    count, reps = rows[0]["count"], len(rows[0]["group_ns"])
    data, sizes, prefixes = defaultdict(dict), {}, {}
    require(len(rows[0]["health"]) == 2 and all(type(x) is int and x >= 0 for x in rows[0]["health"]),
            "missing recovery telemetry")
    for row in rows:
        key = row["label"], row["n"]
        variant, trial = row["variant"], row["round"]
        group = data[variant, key]
        require(row["health"] == rows[0]["health"] and variant in variants and key in plan
                and type(trial) is int and 1 <= trial <= len(variants) and trial not in group
                and row["position"] == (variants.index(variant)-trial+1) % len(variants)
                and sizes.setdefault(key,row["arena_bytes"]) == row["arena_bytes"], "inconsistent round")
        group[trial] = measure(row,count,reps)
        if variant in NATIVE:
            require(prefixes.setdefault(key,row["prefix"]) == row["prefix"], "different batch layouts")
    result = {v: {k: tuple(map(median,zip(*data[v,k].values()))) for k in plan} for v in variants}
    for size, keys in [("all",plan), ("large",[k for k in plan if sizes[k] >= 2*1024*1024])]:
        if not keys:
            continue
        print(size, len(keys), "cases, geometric means in microseconds")
        if variants[0] in NATIVE:
            print("variant            build    first   wall/count gpu/count")
            for v in variants:
                times = [geometric_mean(result[v][k][i] for k in keys)/1000 for i in range(4)]
                print(f"{v:18}", *(f"{t:9.2f}" for t in times))
                if "native" in variants and v != "native":
                    ratios = [geometric_mean(result[v][k][i]/result["native"][k][i] for k in keys)
                              for i in range(4)]
                    wins = sum(result[v][k][2] > result["native"][k][2] for k in keys)
                    print("  vs native       ", *(f"{t:8.3f}x" for t in ratios), f"  {wins}/{len(keys)}")
            continue
        print("variant       build     first     prime    single   per_cmd   gpu/count   vs_first")
        for v in variants:
            times = [geometric_mean(result[v][k][i] for k in keys)/1000 for i in range(6)]
            speedup = geometric_mean(result[variants[0]][k][4]/result[v][k][4] for k in keys)
            print(f"{v:12}", *(f"{t:9.2f}" for t in times), f"{speedup:10.3f}x")
        if "batch" in variants:
            for v in variants:
                if v == "batch":
                    continue
                ratios = [geometric_mean(result[v][k][i]/result["batch"][k][i] for k in keys)
                          for i in [0,3,4]]
                wins = sum(result[v][k][4] > result["batch"][k][4] for k in keys)
                print(f"{v:12} / batch   build {ratios[0]:.3f}x  single {ratios[1]:.3f}x  "
                      f"throughput {ratios[2]:.3f}x  {wins}/{len(keys)}")
    return result


def launch(args, variant, label, n, case, ranges, fixture):
    metal = variant.startswith("metal-")
    env = {k:v for k,v in os.environ.items() if not k.startswith("KIR_")}
    env.update(KIR_COMPUTE_MODE="replay", KIR_MEASURE_LATENCY="1",
               KIR_BENCH_PIPELINE=variant,KIR_BENCH_GROUP=str(args.group))
    cmd = [args.metal if metal else args.kir, "row_sum" if label == "batch_sum" else label,
           str(case["grid"][0]), str(case["params"][3]["u32"]), str(args.reps),
           *(str(ranges[k][0]) for k in "xyz")]
    cmd.extend(["--metallib", args.library] if metal else ["--air", "benchmarks/cuda/workloads/scaling.ll"])
    proc = subprocess.run(cmd, input=fixture, env=env, stdout=subprocess.PIPE, timeout=120, check=True)
    row = json.loads(proc.stdout)
    require(row["variant"] == variant and 2*row["arena_bytes"] == len(fixture), "unexpected client")
    measure(row,args.group,args.reps)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--run", action="store_true", help="run on the approved dedicated host")
    parser.add_argument("--kir", type=Path, default=Path("target/metal-adapter/hardware/scale"))
    parser.add_argument("--metal", type=Path, default=Path("target/metal-adapter/stock-scale"))
    parser.add_argument("--library", type=Path, default=Path("target/metal-adapter/scaling.metallib"))
    parser.add_argument("--group",type=int,default=8)
    parser.add_argument("--reps",type=int,default=15)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--native",action="store_true",help="compare fixed-width command buffers")
    controls.add_argument("--smoke",choices=VARIANTS+NATIVE,help="one variant on seven approved cases")
    args = parser.parse_args()
    variants = (args.smoke,) if args.smoke else NATIVE if args.native else VARIANTS
    plan = air_metal.SMALL if args.smoke else air_metal.PLAN
    if args.run:
        require(2 <= args.group <= 16 and 1 <= args.reps <= 128, "invalid dimensions")
        if variants[0] in NATIVE:
            require((3 if "host" in variants else 2) <= args.group <= 8, "invalid fixed width")
        require(all(os.getenv(k) == v for k,v in LIVE.items()), "missing live approvals")
        require(subprocess.check_output(["sysctl","-n","hw.model"]).strip() == b"Mac13,2"
                and subprocess.check_output(["sw_vers","-buildVersion"]).strip() == b"26B131",
                "expected dedicated M1 Ultra")
        require(list(fingerprints()) == Path("crates/kir-metal/src/pins.txt").read_text().splitlines(),
                "changed launch evidence")
        initial = health()
        with args.rows.open("x") as out:
            for i in range(len(variants)):
                order = variants[i:] + variants[:i]
                print("Round", i+1, *order, flush=True)
                for label,n in plan:
                    case,_ = air_metal.scaling.fixture(label,n)
                    inputs,ranges,expected = arena(case)
                    fixture = inputs + expected
                    for pos,v in enumerate(order):
                        require(health() == initial, "recovery changed before launch")
                        row = launch(args,v,label,n,case,ranges,fixture)
                        require(health() == initial, "recovery changed after launch")
                        print(json.dumps(dict(row,label=label,n=n,round=i+1,position=pos,health=initial),
                                         separators=(",",":")),file=out,flush=True)
    summarize([json.loads(l) for l in args.rows.read_text().splitlines()],variants,plan)


if __name__ == "__main__":
    main()
