"""Matched before/after trials for Native KIR optimization steps."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from fixture_runner import digest, encode
import native_scaling as native
import region_steps as steps
import scaling
from silicon import require

REVIEWED = {
    "cooperative": "47007aad6bf3876d7d0e5b20934e29e309c3ab75c1e290aea61ced312bf20520",
    "packet": "028f1eed965a40c5b99d5979844728e591b8523889339575b060c1b4c1b9a5c8",
    "pair": "d431febf0016c0121d01e4b509aa92ceb207051274f1d992f1ee6ee7ec67a166",
    "stride": "1afc548f30a96a7fbb8ee73e8b1f649014b22189ce9fe0a0cc32db19f93750ac",
    "interleave": "17d544caa3e6a709da1847c271fe05ba3fa4071bba88052337d29e0c7e7de988",
    "prefetch": "6622c4520b5c2fa4098d3e0de04d0217c8220e9ed94d5609b9456afa2c961d8d",
    "tile": "8eabf2cac8f0c42ac6931bef4b0cb6d0a2891a184f69f4ab11bf065d5804fcc2",
    "strip": "2bb28b0ce9d12b35b54a20cec63e27a721f575de51fc9e0d1524d39144eaeba3",
    "warp": "c08681b2f8907134a6de5fa29ea26e3a079505cdfeea05b61671679634849a25",
    "compact": "2885419c8f90f5a0d5b84e7e7c48ed286e58e75eb0b31d8096b23fd1a5ac1344",
    "pipeline": "bb89c9f9493ba91ae6db57d82cbc6702e2e47561208621f16d69a2c0c298d9bb",
    "window": "806055b5b5825cb9dbdb145d4b36613ab0b0cb781afffc12ca2f2dbaa14652f7",
}
WARP = scaling.HERE/"workloads/warp_rows.kir"
TILE = scaling.HERE/"workloads/tile.kir"
PAIRS = scaling.HERE/"workloads/pairs.kir"
SUM_STAGES = ("prefetch", "interleave", "stride")
PAIR_STAGES = ("pair", "packet")


def program_stage(stage, label, n):
    """Select the program and replay contract independently of the compiler build."""
    if stage != "cooperative":
        return stage
    if label in steps.MATRICES:
        # The pair build also removed the loop for single-tile matrices.
        return "pair" if n == 32 else "tile"
    return "packet" if n > 256 else "compact"


def cases(stage):
    if stage == "cooperative":
        return cases("fixed")
    if stage in ("packet", "paired"):
        return [(k, n) for k, n in cases("pair") if k == "row_sum"]
    if stage == "pair":
        return [(k, n) for k, n in cases("fixed") if (k == "row_sum" and n > 256)
                or (k in steps.MATRICES and n == 32)]
    if stage in SUM_STAGES:
        return [("row_sum", n) for n in scaling.CASES["row_sum"]]
    if stage in ("strip", "tile", "matched", "retile"):
        return [(k, n) for k, n in steps.PLAN if k in steps.MATRICES]
    if stage == "fixed":
        return [(k, n) for k, n in steps.PLAN if k != "batch_sum"]
    if stage == "tuned":
        return [("warp_rows" if k == "batch_sum" else k, n) for k, n in native.PLAN]
    if stage == "warp":
        return [("warp_rows", n) for n in scaling.CASES["batch_sum"]]
    if stage == "compact":
        return steps.PLAN
    return [(k, n) for k, n in steps.PLAN if (k == "row_sum" and n > 256)
            or k == "gemm" or (stage != "window" and k == "gemm4")]


def repeats(stage, label, n):
    if stage == "tile":
        return [n//32-1]
    if stage == "strip":
        return [n//(16 if label == "gemm" else 8)-1]
    if stage in ("compact", "tuned") and label in steps.MATRICES:
        return [n//(8 if label == "gemm" else 2)-1]
    if stage == "window":
        return [n//4096-1, 0] if label == "row_sum" else [n//8-1]
    return None


def pins(stage):
    if stage in ("retile", "paired"):
        return {"native": pins("cooperative")["native"]}
    if stage == "matched":
        return {"native": pins("tile")["native"]}
    if stage == "fixed":
        return {"native": pins("tuned")["native"]}
    if stage == "tuned":
        # Reuse the exact reviewed shaders from each step. The unchanged
        # pointwise kernels must still match the original byte for byte.
        original = native.pins()["native"]
        combined = {**original, **pins("compact")["native"], **pins("warp")["native"]}
        return {"native": {f"{k}-{n}": combined[f"{k}-{n}"] for k, n in cases(stage)},
                "original": original}
    new = json.loads((scaling.HERE/f"results/{stage}-pins.json").read_bytes())
    require(digest(encode(new)) == REVIEWED[stage], "unexpected shader inventory")
    old = native.pins()["native"]
    require(set(new) == {f"{k}-{n}" for k, n in cases(stage)}, "unexpected case set")
    for label, n in cases(stage):
        key = f"{label}-{n}"
        a, b = new[key], old[f"{native.entry(label, 'original')}-{n}"]
        if label == "warp_rows":
            case, _ = scaling.fixture(label, n)
            require(a["kir"] == digest(WARP.read_bytes())
                    and a["evidence"]["guarded_case_sha256"] == digest(encode(dict(case, buffer_guards=True)))
                    and a["evidence"]["arena_sha256"] == b["evidence"]["arena_sha256"]
                    and steps.traffic(a) == {"load": n, "store": n//256},
                    "changed warp reduction")
            continue
        program = program_stage(stage, label, n)
        require(a["kir"] == digest(source(label, program)) and steps.interface(a) == steps.interface(b)
                and all(a["evidence"][k] == b["evidence"][k]
                        for k in ("tier", "fp", "guarded_case_sha256", "arena_sha256")),
                f"{key}: ABI, source or result changed")
        before, after = steps.traffic(b), steps.traffic(a)
        before.pop("backedges", None)
        if program in ("tile", "pair") and label in steps.MATRICES:
            rows = 4 if label == "gemm4" else 1
            before["load"] = (n*n//rows)*(n//32)*(32+rows)
        if program in PAIR_STAGES and label == "row_sum":
            before["pairs"] = n//2
        groups = dict(gemm=n*n//256, gemm4=n*n//1024).get(label, 1)
        require(after.pop("backedges", 0) == sum(repeats(program, label, n) or [])*groups*8
                and before == after, f"{key}: memory or loop counts changed")
    if reference(stage) == "tuned":
        return {"native": new, "tuned": pins("tuned")["native"]}
    return {"native": new, "original": old}


def source(label, stage=None):
    if stage in PAIR_STAGES and label == "row_sum":
        return PAIRS.read_bytes()
    if stage in ("tile", "pair"):
        return TILE.read_bytes()
    return (WARP if label == "warp_rows" else native.KIR).read_bytes()


def prepare_case(stage, label, n, expected):
    out = steps.ROOT/stage
    program = program_stage(stage, label, n)
    access = None
    if (label, n) in steps.PLAN:
        _, access = scaling.fixture(label, n)
        access = replace(access, loop_repeats=repeats(program, label, n),
                         paired_sum=program in PAIR_STAGES and label == "row_sum")
    scaling.prepare(out/"release/fabimacptx", out, label, n, kir=source(label, program),
                    batch_loads=(label, n) in steps.PLAN or label == "warp_rows", replay=access)
    key = f"{label}-{n}"
    require(json.loads((out/f"{key}.json").read_bytes()) == expected, f"{key}: offline evidence changed")


def reference(stage):
    if stage == "paired":
        return "paired"
    if stage in ("matched", "retile"):
        return "tiled"
    if stage in ("cooperative", "strip", "tile", *PAIR_STAGES, *SUM_STAGES):
        return "tuned"
    return "fixed" if stage == "fixed" else "original"


def run(args):
    stage = args.stage
    plan, verified = cases(stage), pins(stage)
    if args.summary:
        native.report(args.summary, plan=plan, verified=verified, reference=reference(stage),
                      record_compile=stage in ("tuned", "cooperative"))
        return
    # The Metal control reuses the same tuned binary and reviewed shader files.
    build = {"fixed": "tuned", "matched": "tile", "retile": "cooperative", "paired": "cooperative"}.get(stage, stage)
    out = steps.ROOT/build
    cli = out/"release/fabimacptx"
    if args.prepare:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(prepare_case, build, k, n, verified["native"][f"{k}-{n}"])
                       for k, n in reversed(plan)]
            for future in futures:
                future.result()
        return
    if args.smoke and stage == "tuned":
        plan = [(k, n) for k, n in plan if k == "warp_rows" or (k, n) in steps.PLAN
                or n == scaling.CASES[k][0]]
    inputs = {"native": (cli, out, lambda label, n: source(label, program_stage(build, label, n)))}
    if reference(stage) == "tuned":
        base = steps.ROOT/"tuned"
        inputs["tuned"] = (base/"release/fabimacptx", base, lambda label, n: source(label))
    elif reference(stage) == "original":
        inputs["original"] = (native.CLI, native.OUT, native.KIR.read_bytes())
    native.measure(plan, verified, inputs, args.smoke, record_compile=stage in ("tuned", "cooperative"), reference=reference(stage))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*REVIEWED, "tuned", "fixed", "matched", "retile", "paired"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summary", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    run(args)
