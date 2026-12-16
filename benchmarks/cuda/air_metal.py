"""Paired timings for AIR-derived G13 binaries and Apple's public Metal stack."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import subprocess
import tempfile

import guarded
import scaling
from fixture_runner import digest, encode
from silicon import air_reduction_access, arena, require

HERE = scaling.HERE
OUT = Path("target/air/bench")
CLI = OUT / "release/fabimacptx"
STAGES = {
    "loops": (OUT.parent/"loops", "6f1f14f1cf0bbffa127e634ac21c640d94d434c1ba1be9eb65d4b5c8663abe95"),
    "immediates": (OUT.parent/"fast", "2acd1c35ca2f975a1b0382ba504a499f2f9aab217a5557ba80d12ab96cd40a35"),
}
AIR = HERE / "workloads/scaling.ll"
METAL = HERE / "workloads/scaling.metal"
PLAN = [(label, n) for label, sizes in scaling.CASES.items() for n in sizes]
PINS = HERE / "results/air-pins.json"
REVIEWED = "afb66e91cdc385b9cf4431ba3b4e95aad9e57ab97cf9a7ed37698195c5c4ba3e"


def directory(stage):
    return STAGES[stage][0] if stage else OUT


def inputs():
    source = AIR.read_bytes()
    require(digest(source) == "f1633d6d763c26c4b840a1cbab9d5de0b87db31d9be9ef8b9b5d114002928bf7"
            and digest(METAL.read_bytes()) == "3c8929db1a041917261c1d8c94cdf9eef781a97aed62196428fd7ec7009140dc",
            "AIR or Metal input changed")
    baseline = (HERE / "results/air-scaling.jsonl").read_bytes()
    require(digest(baseline) == "6c81027ff5879a85b089b27f11969d397890e4189c04c1b44dace09bc5d2353a",
            "changed AIR correctness results")
    return source, {(r["label"], r["n"]): r for r in map(json.loads, baseline.splitlines())}


def policy(label, case, access, stage=None):
    if stage:
        # All constant recurrences and the reduction load loop disappear.
        # The two matrix bodies issue 8 or 2 original iterations per latch.
        factor = {"gemm": 8, "gemm4": 2}.get(label)
        width = case["params"][3]["u32"]
        return replace(access, loop_repeats=[width//factor-1] if factor else None)
    # LLVM prints exit blocks before their loop bodies. Each loop has a
    # backward jump for the next iteration and a separate one for the exit.
    if label == "VecAdd_kernel":
        return access
    if label in ("row_sum", "batch_sum"):
        return air_reduction_access(case["params"][3]["u32"], case["grid"][0])
    iterations = {"fma_serial": 128, "fma_four": 32}.get(label, case["params"][3]["u32"])
    return replace(access, loop_repeats=[iterations-1, 1])


def prepare(pair, stage=None):
    label, n = pair
    source, known = inputs()
    case, access = scaling.fixture(label, n)
    name = "row_sum" if label == "batch_sum" else label
    with tempfile.TemporaryDirectory() as tmp:
        out = directory(stage)
        job = guarded.prepare(Path(tmp), out/"release/fabimacptx", source, name, case,
                              policy(label, case, access, stage), batch_loads=bool(stage))
        key = f"{label}-{n}"
        result = known[pair]
        baseline = reviewed(stage=stage)[key]["evidence"]
        require(job.evidence == baseline and job.evidence["arena_sha256"] == result["arena_sha256"]
                and result["entry"] == name and result["metal_verified"], "AIR evidence changed")
        pin = dict(air=digest(source), evidence=job.evidence, bindings=job.bindings)
        (out/f"{key}.bin").write_bytes(job.pin.read_bytes())
        (out/f"{key}.json").write_bytes(encode(pin))
        print(key, job.evidence["trace"], flush=True)
        return key, pin


SMOKE = "ce0527e4670f772b0081b2e39ddc52554d0974f0104f72bda07402da93d08fd5"
SMALL = [(k, ns[0]) for k, ns in scaling.CASES.items()]
LIB = OUT/"scaling.metallib"
OBJECT = OUT.parent/"scaling.air"
BACKENDS = ("air", "metallib", "metal")


def verify_pins(pins, plan, stage=None):
    import region_steps as steps
    source, known = inputs()
    reference = json.loads((HERE/"results/scaling-pins.json").read_bytes())
    require(digest(encode(reference)) == scaling.REVIEWED, "changed reference pins")
    require(set(pins) == {f"{k}-{n}" for k, n in plan}, "incomplete AIR pins")
    for label, n in plan:
        key = f"{label}-{n}"
        pin, ref, expected = pins[key], reference[key], known[label, n]
        evidence = pin["evidence"]
        require(pin["air"] == digest(source) == expected["air_sha256"]
                and evidence["arena_sha256"] == expected["arena_sha256"] == ref["evidence"]["arena_sha256"]
                and evidence["guarded_case_sha256"] == ref["evidence"]["guarded_case_sha256"]
                and (stage or evidence["trace"]["si_sha256"] == expected["si_sha256"])
                and steps.interface(pin) == steps.interface(ref), f"changed ABI or input for {key}")
        actual, original = steps.traffic(pin), steps.traffic(ref)
        # AIR retains the FMA loops and emits extra backward jumps for exits.
        original.pop("backedges", None)
        groups = n//256 if label == "batch_sum" else 1
        jumps = {"VecAdd_kernel": 0, "fma_serial": 128*n//32, "fma_four": 32*n//32,
                 "gemm": n**3//32, "gemm4": n**3//128,
                 "row_sum": n//32+43, "batch_sum": 51*groups}[label]
        if stage:
            jumps = {"gemm": (n//8-1)*n*n//32, "gemm4": (n//2-1)*n*n//128}.get(label, 0)
        require(actual.pop("backedges", 0) == jumps and actual == original,
                f"changed memory traffic or wrong loop counts for {key}")


def reviewed(smoke=False, stage=None):
    if stage:
        pins = json.loads((HERE/f"results/air-{stage}-pins.json").read_bytes())
        require(digest(encode(pins)) == STAGES[stage][1], "unreviewed loop outputs")
        verify_pins(pins, PLAN, stage)
        return pins
    if smoke:
        pins = {f"{k}-{n}": json.loads((OUT/f"{k}-{n}.json").read_bytes()) for k, n in SMALL}
    else:
        pins = json.loads(PINS.read_bytes())
    require(digest(encode(pins)) == (SMOKE if smoke else REVIEWED), "unreviewed AIR inputs")
    verify_pins(pins, SMALL if smoke else PLAN)
    return pins


def order(i, trial):
    start = (i + trial - 1) % len(BACKENDS)
    return BACKENDS[start:] + BACKENDS[:start]


def control(name, case, mem, ranges, expected, reps, lib=None, profile=None):
    cmd = [OUT/"metal", name, str(case["grid"][0]), str(case["params"][3]["u32"]),
           str(reps), *(str(ranges[k][0]) for k in "xyz")]
    if profile:
        cmd.extend(["--compile", profile, profile])
    if lib:
        cmd.extend(["--metallib", lib])
    result = scaling.run.execute(cmd, mem + expected)
    require(result["dev"] == "Apple M1 Ultra" and result["verified"] is True
            and result["metallib"] is bool(lib) and not result["fixed_width"]
            and not result["paired"] and not result["tiled"], f"unexpected Metal control {result}")
    samples = sorted(result.pop("ns"))
    require(len(samples) == reps and samples[0] > 0, "missing Metal timing")
    if profile:
        require(result["entry"] == result["next"] == profile, "wrong pipeline")
        return result
    return dict(result, iters=reps, **{f"p{p}_ns": samples[reps*p//100] for p in (50, 90, 99)})


def measure(smoke, stage=None):
    import os
    require(os.getenv("FABIMACPTX_LIVE_GO") == "1"
            and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2", "missing Mac13,2 opt-ins")
    source, _ = inputs()
    pins = reviewed(smoke, stage)
    out = directory(stage)
    cli = out/"release/fabimacptx"
    plan = SMALL if smoke else PLAN
    reps = 3 if smoke else 101
    require(subprocess.check_output([cli, "lower", OBJECT]) == subprocess.check_output([cli, "lower", AIR]),
            "binary object and textual AIR produce different KIR")
    obj = digest(OBJECT.read_bytes())
    library = digest(LIB.read_bytes())
    for trial in ([1] if smoke else [1, 2, 3]):
        for label, n in (reversed(plan) if trial == 2 else plan):
            name = "row_sum" if label == "batch_sum" else label
            key = f"{label}-{n}"
            pin = pins[key]
            evidence = pin["evidence"]
            si = (out/f"{key}.bin").read_bytes()
            case, _ = scaling.fixture(label, n)
            mem, ranges, expected = arena(case)
            data = encode(dict(case, buffer_guards=True))
            require(digest(si) == evidence["trace"]["si_sha256"]
                    and digest(data) == evidence["guarded_case_sha256"]
                    and digest(expected) == evidence["arena_sha256"], "changed shader or case")
            row = dict(label=label, size=n, round=trial, pin_sha256=digest(encode(pin)), object_sha256=obj,
                       library_sha256=library, order=order(plan.index((label, n)), trial))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"scaling.ll"
                path.write_bytes(source)
                path.with_suffix(".json").write_bytes(data)
                path.with_suffix(".bin").write_bytes(si)
                cmd = [cli, "eval", path, "--kernel", name, "--case", path.with_suffix(".json"),
                       "--g13", "--O3", "--fp", "strict", "--device-output-hex"]
                if stage:
                    cmd.extend(["--sb", "batch0"])
                job = guarded.Prepared(name, cmd, path.with_suffix(".bin"), pin["bindings"], evidence, expected)
                for backend in row["order"]:
                    if backend == "air":
                        _, row[backend] = job.dispatch(reps)
                    else:
                        row[backend] = control(name, case, mem, ranges, expected, reps,
                                               LIB if backend == "metallib" else None)
            print(encode(row).decode(), flush=True)


def summarize(rows, stage=None):
    from statistics import median
    pins = reviewed(stage=stage)
    groups = {pair: [] for pair in PLAN}
    artifacts = None
    schedule = [(i, pair) for i in [1, 2, 3] for pair in (reversed(PLAN) if i == 2 else PLAN)]
    for row, (trial, pair) in zip(rows, schedule, strict=True):
        label, n = pair
        identity = row["object_sha256"], row["library_sha256"]
        artifacts = artifacts or identity
        require((row["label"], row["size"], row["round"]) == (label, n, trial)
                and row["order"] == list(order(PLAN.index(pair), trial))
                and row["pin_sha256"] == digest(encode(pins[f"{label}-{n}"]))
                and identity == artifacts and all(len(h) == 64 for h in identity)
                and guarded.valid_live(row["air"], 101), "unverified AIR sample")
        for backend in ("metal", "metallib"):
            m = row[backend]
            require(m["dev"] == "Apple M1 Ultra" and m["verified"] is True
                    and m["metallib"] is (backend == "metallib") and not m["fixed_width"]
                    and not m["paired"] and not m["tiled"] and m["iters"] == 101
                    and 0 < m["p50_ns"] <= m["p90_ns"] <= m["p99_ns"], "unverified Metal sample")
        groups[pair].append(row)
    for (label, n), group in groups.items():
        result = dict(label=label, size=n)
        for key in BACKENDS:
            for p in (50, 90, 99):
                result[f"{key}_p{p}_us"] = median(r[key][f"p{p}_ns"] for r in group)/1000
        for key in ("metallib", "metal"):
            result[f"{key}_over_air"] = round(result[f"{key}_p50_us"]/result["air_p50_us"], 5)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, help="O3 optimization stage with batch0")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--live", action="store_true")
    action.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.prepare:
        with ProcessPoolExecutor(12) as pool:
            pins = dict(pool.map(partial(prepare, stage=args.stage), sorted(PLAN, key=lambda x: -x[1])))
        require(pins == reviewed(stage=args.stage), "unreviewed outputs")
        out = directory(args.stage)
        (out/"air-pins.json").write_bytes(encode(pins))
    elif args.summary:
        import csv
        import sys
        table = list(summarize(map(json.loads, args.summary.read_bytes().splitlines()), args.stage))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    else:
        measure(args.smoke, args.stage)


if __name__ == "__main__":
    main()
