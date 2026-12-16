"""Rotate Native KIR, NVCC PTX and hand-written Metal over the same FP32 cases."""
import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
from statistics import median
import sys

from fixture_runner import digest, encode
import guarded
import region_parity as parity
import region_steps as steps
import scaling
from scaling_summary import work
from silicon import arena, require

OUT = steps.ROOT/"native"
KIR = scaling.HERE/"workloads/scaling.kir"
CLI = steps.ROOT/"final/release/fabimacptx"
PINS = scaling.HERE/"results/native-pins.json"
REVIEWED = "93fc5a7f01a88d209c5125c7c639d07cff310bbf74d1634f6ae75f56496a31d8"
METAL = "3c8929db1a041917261c1d8c94cdf9eef781a97aed62196428fd7ec7009140dc"
WARP_METAL = "1d73dc5ffb88b5f7f0d85bae21c4533562e9b6bd6ef2a51f5eb2de144353a46b"
TILE_METAL = "87589ec74ab9762151565038c92fea4f79747720b6177795dc52efd073a28a99"
PAIR_METAL = "5f8a7964e637c5b98a98c03124c0ddd33a3f0e2e0061de892ddaebf805c4ff35"
MSL = ("metal", "fixed", "tiled", "paired")
BACKENDS = ["native", "ptx", "metal"]
PLAN = parity.cases("uniform")


def check_native(native, ptx):
    require(native.keys() == ptx.keys(), "incomplete Native KIR inventory")
    for key, pin in native.items():
        ref = ptx[key]
        require(steps.interface(pin) == steps.interface(ref)
                and steps.traffic(pin) == steps.traffic(ref)
                and all(pin["evidence"][k] == ref["evidence"][k]
                        for k in ("tier", "fp", "guarded_case_sha256", "arena_sha256")),
                f"{key}: ABI, traffic or result changed")


def pins():
    native = json.loads(PINS.read_bytes())
    require(digest(encode(native)) == REVIEWED, "unreviewed Native KIR")
    source = digest(KIR.read_bytes())
    require(all(pin["kir"] == source for pin in native.values()), "Native KIR source changed")
    ptx = parity.pins("uniform")
    check_native(native, ptx)
    return dict(native=native, ptx=ptx)


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    kir = KIR.read_bytes()
    require(kir.startswith(b"kir 1\n"), "expected a Native KIR module")
    verified = pins()
    for label, n in PLAN:
        region = (label, n) in steps.PLAN
        scaling.prepare(CLI, OUT, label, n, kir=kir, batch_loads=region,
                        replay=parity.replay("uniform", label, n) if region else None)
        key = f"{label}-{n}"
        require(json.loads((OUT/f"{key}.json").read_bytes()) == verified["native"][key],
                f"{key}: Native KIR evidence changed")


def order(label, n, trial, plan=PLAN, backends=BACKENDS):
    start = (plan.index((label, n)) + trial - 1) % 3
    return backends[start:] + backends[:start]


def entry(label, backend):
    return "batch_sum" if label == "warp_rows" and backend == "original" else label


def identities(verified, label, n, reference="ptx"):
    pins = dict(metal=WARP_METAL if label == "warp_rows" else METAL,
                **{k: digest(encode(v[f"{entry(label, k)}-{n}"])) for k, v in verified.items()})
    if reference == "tiled":
        pins["tiled"] = TILE_METAL
    if reference == "paired":
        pins["paired"] = PAIR_METAL
    return pins


def live(smoke):
    inputs = {"native": (CLI, OUT, KIR.read_bytes()), "ptx": (CLI, steps.ROOT/"uniform", None)}
    plan = [(k, n) for k, n in PLAN if not smoke or n == scaling.CASES[k][0]
            or (k, n) == ("row_sum", 16384)]
    measure(plan, pins(), inputs, smoke)


def paths(reference):
    return ["native", reference, "fixed" if reference in ("tuned", "tiled", "paired") else "metal"]


def measure(plan, verified, inputs, smoke, *, record_compile=False, reference="ptx"):
    require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
            and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing Mac13,2 opt-ins")
    backends = paths(reference)
    require(digest((scaling.HERE/"workloads/scaling.metal").read_bytes()) == METAL, "Metal changed")
    if "paired" in backends:
        require(digest((scaling.HERE/"workloads/pairs.metal").read_bytes()) == PAIR_METAL, "paired Metal changed")
    if "tiled" in backends:
        require(digest((scaling.HERE/"workloads/tile.metal").read_bytes()) == TILE_METAL, "tiled Metal changed")
    if any(label == "warp_rows" for label, _ in plan):
        require(digest((scaling.HERE/"workloads/warp_rows.metal").read_bytes()) == WARP_METAL,
                "warp reduction changed")
    reps = 3 if smoke else 101
    for trial in ([1] if smoke else [1, 2, 3]):
        for label, n in (reversed(plan) if trial == 2 else plan):
            case, _ = scaling.fixture(label, n)
            mem, ranges, expected = arena(case)
            row = dict(label=label, size=n, blocks=case["grid"][0], width=case["params"][3]["u32"],
                       round=trial, order=order(label, n, trial, plan, backends),
                       pins=identities(verified, label, n, reference))
            with ExitStack() as stack:
                jobs = {}
                for backend, (cli, directory, source) in inputs.items():
                    name = entry(label, backend)
                    if callable(source):
                        source = source(name, n)
                    launch = case
                    if name != label:
                        launch = dict(case, grid=[n//256, 1, 1])
                        row["original_blocks"] = launch["grid"][0]
                    jobs[backend] = stack.enter_context(scaling.checked_job(
                        cli, directory, name, n, verified[backend][f"{name}-{n}"], launch, expected,
                        batch_loads=(name, n) in steps.PLAN or name == "warp_rows", kir=source))
                for backend in row["order"]:
                    if backend in MSL:
                        row[backend] = scaling.metal(OUT, jobs["native"].name, case, mem, ranges,
                                                     expected, reps, fixed=backend != "metal",
                                                     tiled=backend == "tiled", paired=backend == "paired")
                    else:
                        _, row[backend] = jobs[backend].dispatch(reps)
                        if record_compile:
                            row[backend]["compile_us"] = jobs[backend].compile_us
            print(json.dumps(row), flush=True)


def valid_metal(sample, fixed_width=0, tiled=False, paired=False):
    return (sample["dev"] == "Apple M1 Ultra" and sample["verified"] is True
            and sample["iters"] == 101 and sample.get("fixed_width", 0) == fixed_width
            and sample.get("tiled", False) is tiled and sample.get("paired", False) is paired
            and 0 < sample["p50_ns"] <= sample["p90_ns"] <= sample["p99_ns"])


def summarize(rows, plan=PLAN, verified=None, reference="ptx", record_compile=False):
    rows = iter(rows)
    verified = pins() if verified is None else verified
    backends = paths(reference)
    groups = {pair: [] for pair in plan}
    for trial in [1, 2, 3]:
        for label, n in (reversed(plan) if trial == 2 else plan):
            r = next(rows, None)
            key = f"{label}-{n}"
            blocks = dict(gemm=n*n//256, gemm4=n*n//1024, row_sum=1, warp_rows=n//2048).get(label, n//256)
            width = dict(batch_sum=256, warp_rows=256, VecAdd_kernel=n-scaling.run.TAIL).get(label, n)
            require(r and (r["label"], r["size"], r["round"]) == (label, n, trial)
                    and r["order"] == order(label, n, trial, plan, backends) and (r["blocks"], r["width"]) == (blocks, width)
                    and (label != "warp_rows" or r.get("original_blocks") == n//256)
                    and r["pins"] == identities(verified, label, n, reference), f"{key}: unexpected trial")
            for backend in backends:
                status = r[backend]
                valid = (valid_metal(status, 0 if backend == "metal" else width,
                                     backend == "tiled", backend == "paired")
                         if backend in MSL else guarded.valid_live(status, 101))
                require(valid, f"{key}: failed verification for {backend}")
            if record_compile:
                require(all(type(r[b].get("compile_us")) is int and r[b]["compile_us"] >= 0
                            for b in ("native", reference)), f"{key}: missing compiler timing")
            groups[label, n].append(r)
    end = object()
    require(next(rows, end) is end, "extra trial")
    for (label, n), trials in groups.items():
        amount, unit = work(label, n)
        record = dict(label=label, size=n, unit=unit)
        for backend in backends:
            if record_compile and backend not in MSL:
                record[f"{backend}_compile_us"] = median(r[backend]["compile_us"] for r in trials)
            for p in (50, 90, 99):
                ns = median(r[backend][f"p{p}_ns"] for r in trials)
                record[f"{backend}_p{p}_us"] = ns/1000
                if p == 50:
                    record[f"{backend}_rate"] = round(amount/ns, 2)
        for baseline in reversed(backends[1:]):
            record[f"{baseline}_over_native"] = round(record[f"{baseline}_p50_us"]/record["native_p50_us"], 3)
            # A median ratio can hide disagreement between the individual rounds.
            record[f"native_wins_vs_{baseline}"] = sum(
                r["native"]["p50_ns"] < r[baseline]["p50_ns"] for r in trials)
        yield record


def report(path, **options):
    table = list(summarize(map(json.loads, path.read_text().splitlines()), **options))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summary", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    if args.prepare:
        prepare()
    elif args.live:
        live(args.smoke)
    else:
        report(args.summary)
