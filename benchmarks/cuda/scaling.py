"""Checked FP32 scaling probes. Run from the repository root."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

import guarded
import run
import silicon
from fixture_runner import digest, encode

HERE = Path(__file__).resolve().parent
SCALE = HERE / "workloads/scaling.ptx"
REVIEWED = "ac218d7472c1be8772f3067a3053c52f0c7ef9d3836f497c6bc2b7aea76608d5"
OPTIMIZED = "cadcaaa32460a09f607ded377feb12d735fbea81853a1da312af04136933e065"
MATRIX = ("gemm", "gemm4")
CASES = {
    "VecAdd_kernel": [1024, 65536, 262144, 1048576],
    "fma_serial": [1024, 16384, 65536, 262144],
    "fma_four": [1024, 16384, 65536, 262144],
    "row_sum": [256, 16384, 32768],
    "batch_sum": [16384, 262144],
    "gemm": [32, 64, 128],
    "gemm4": [32, 64, 128],
}


def fixture(label, n):
    if label == "warp_rows":
        case, _ = fixture("batch_sum", n)
        case["grid"] = [n//2048, 1, 1]
        return case, silicon.Access()
    if n not in CASES[label]:
        raise ValueError("unreviewed size")
    if label == "VecAdd_kernel":
        return json.loads(run.fixture(label, n)[0]), silicon.Access(active_words=n-run.TAIL)
    # Dyadic inputs keep all sums and products exactly representable in FP32.
    size = n*n if label in ("gemm", "gemm4") else n
    x = [((i*17 + i//31) % 29 - 14)/16 for i in range(size)]
    y = [((i*13 + i//17) % 23 - 11)/16 for i in range(size)]
    groups, width = size//256, n
    access = silicon.Access()
    if label in ("gemm", "gemm4"):
        if label == "gemm4":
            groups //= 4
        columns = [y[j::n] for j in range(n)]
        rows = (x[i:i+n] for i in range(0, size, n))
        z = [sum(a*b for a, b in zip(row, col, strict=True)) for row in rows for col in columns]
        access = silicon.Access(loop_repeats=[n-1])
    elif label in ("row_sum", "batch_sum"):
        width = 256 if label == "batch_sum" else n
        groups = n//width
        z = [sum(x[i:i+width]) for i in range(0, n, width)]
        access = silicon.Access(shared_bytes=32, loop_repeats=[width//256-1])
    elif label == "fma_serial":
        z = [a + 128*a*b for a, b in zip(x, y)]
    elif label == "fma_four":
        z = [32*(a*a + b*b) for a, b in zip(x, y)]
    else:
        raise ValueError(label)
    case = dict(grid=[groups, 1, 1], block=[256, 1, 1],
                params=[{"buf": k} for k in "xyz"]+[{"u32": width}],
                bufs=dict(x=dict(f32=x), y=dict(f32=y), z=dict(u32_fill=[run.POISON, len(z)])),
                check=dict(buf="z", max_ulp=0, f32=z))
    return case, access


def module(label):
    if label == "VecAdd_kernel":
        path, sha = Path("target/cuda-corpus", run.SAMPLE), run.SAMPLE_SHA
    elif label == "gemm4":
        path = HERE / "workloads/blocked.ptx"
        sha = "a3f01ec3c5310142848045b3416b5a4d7bacae3e13d64733d0c5ba237a58619f"
    else:
        path, sha = SCALE, "074505a2e5354e12c91f06a459066a54ca724e1b5481615e823693d8c85dd768"
    data = path.read_bytes()
    silicon.require(digest(data) == sha, "unexpected PTX")
    return data


def prepare(cli, out, label, n, *, batch_loads=False, replay=None, kir=None):
    case, access = fixture(label, n)
    if replay is not None:
        access = replay
    source = module(label) if kir is None else kir
    name = "row_sum" if label == "batch_sum" else label
    with tempfile.TemporaryDirectory() as tmp:
        job = guarded.prepare(Path(tmp), cli, source, name, case, access, batch_loads=batch_loads)
        pin = dict(evidence=job.evidence, bindings=job.bindings)
        pin["ptx" if kir is None else "kir"] = digest(source)
        (out / f"{label}-{n}.bin").write_bytes(job.pin.read_bytes())
        (out / f"{label}-{n}.json").write_bytes(encode(pin))
        print(label, n, job.evidence["trace"], flush=True)


def inventory(out):
    return {f"{label}-{n}": json.loads((out / f"{label}-{n}.json").read_bytes())
            for label, sizes in CASES.items() for n in sizes}


def optimized_pins(original):
    """Keep vector and FMA bytes, replacing only the final reviewed region variants."""
    silicon.require(digest(encode(original)) == REVIEWED, "unexpected reference pins")
    regions = json.loads((HERE/"results/region-steps-pins.json").read_bytes())
    pins = original.copy()
    for label in ("row_sum", "batch_sum", *MATRIX):
        for n in CASES[label]:
            key = f"{label}-{n}"
            pins[key] = regions[key]["paired" if label in MATRIX else "butterfly"]
    silicon.require(digest(encode(pins)) == OPTIMIZED, "unreviewed optimized inputs")
    return pins


def metal(out, name, case, mem, ranges, expected, reps, *, fixed=False, tiled=False, paired=False):
    args = [out / "metal", name, str(case["grid"][0]), str(case["params"][3]["u32"]),
            str(reps), *(str(ranges[k][0]) for k in "xyz")]
    if fixed:
        args.append("--tiled" if tiled else "--paired" if paired else "--fixed-width")
    row = run.execute(args, mem + expected)
    ns = sorted(row["ns"])
    silicon.require(row["verified"] and row["dev"] == "Apple M1 Ultra"
                    and len(ns) == reps and min(ns) > 0, "invalid Metal result")
    silicon.require(row.get("tiled", False) is tiled and row.get("paired", False) is paired
                    and row.get("fixed_width", 0) == (case["params"][3]["u32"] if fixed else 0),
                    "Metal width specialization mismatch")
    sample = dict(dev=row["dev"], verified=True, iters=reps, p50_ns=ns[reps//2],
                  p90_ns=ns[reps*9//10], p99_ns=ns[reps*99//100])
    if fixed:
        sample["fixed_width"] = row["fixed_width"]
    if tiled:
        sample["tiled"] = True
    if paired:
        sample["paired"] = True
    return sample


@contextmanager
def checked_job(cli, out, label, n, pin, case, expected, *, batch_loads=False, kir=None):
    """Keep the exact reviewed shader, module and case together through dispatch."""
    name = "row_sum" if label == "batch_sum" else label
    kind = "ptx" if kir is None else "kir"
    source = module(label) if kir is None else kir
    data = encode(dict(case, buffer_guards=True))
    evidence = pin["evidence"]
    si = (out / f"{label}-{n}.bin").read_bytes()
    silicon.require(pin[kind] == digest(source) and evidence["guarded_case_sha256"] == digest(data)
                    and evidence["arena_sha256"] == digest(expected)
                    and evidence["trace"]["si_sha256"] == digest(si), "offline evidence mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"input.{kind}"
        path.write_bytes(source)
        path.with_suffix(".json").write_bytes(data)
        path.with_suffix(".bin").write_bytes(si)
        cmd = [cli, "eval", path, "--kernel", name, "--case", path.with_suffix(".json"),
               "--g13", "--O3", "--fp", "strict", "--device-output-hex"]
        if batch_loads:
            cmd += ["--sb", "batch0"]
        yield guarded.Prepared(name, cmd, path.with_suffix(".bin"), pin["bindings"], evidence, expected)


def measure(cli, out, label, n, pin, iteration, reps, first, *, with_metal=True, batch_loads=False):
    case, _ = fixture(label, n)
    mem, ranges, expected = silicon.arena(case)
    with checked_job(cli, out, label, n, pin, case, expected, batch_loads=batch_loads) as job:
        name = job.name
        control = None
        if with_metal and first:
            control = metal(out, name, case, mem, ranges, expected, reps)
        _, status = job.dispatch(reps)
        if with_metal and not first:
            control = metal(out, name, case, mem, ranges, expected, reps)
    return dict(label=label, size=n, blocks=case["grid"][0], width=case["params"][3]["u32"],
                round=iteration, metal_first=first, g13=status, metal=control, pin_sha256=digest(encode(pin)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--optimized", action="store_true", help="use O3 region optimizations and pair matrix loads")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path("target/scale-opt/both") if args.optimized else Path("target")
    args.cli = args.cli or root/"release/fabimacptx"
    args.out = args.out or Path("target/scale-opt/vs-metal" if args.optimized else "target/g13-scale")
    expected = OPTIMIZED if args.optimized else REVIEWED
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    if args.live and (os.getenv("FABIMACPTX_LIVE_GO") != "1"
                      or os.getenv("FABIMACPTX_HOST_ALLOW") != "Mac13,2"):
        parser.error("this comparison requires the dedicated Mac13,2 live opt-ins")
    args.out.mkdir(exist_ok=True, parents=True)
    plan = [(label, n) for label, sizes in CASES.items() for n in sizes]
    if not args.live:
        for label, n in plan:
            prepare(args.cli, args.out, label, n, batch_loads=args.optimized and label in MATRIX)
        checksum = digest(encode(inventory(args.out)))
        print(checksum)
        silicon.require(checksum == expected, "offline evidence differs from reviewed cases")
        return
    pins = inventory(args.out)
    silicon.require(digest(encode(pins)) == expected, "unreviewed offline evidence")
    if args.smoke:
        plan = [(label, sizes[0]) for label, sizes in CASES.items()]
    for i in range(1 if args.smoke else 3):
        for label, n in (plan if i != 1 else reversed(plan)):
            row = measure(args.cli, args.out, label, n, pins[f"{label}-{n}"], i+1,
                          3 if args.smoke else 101, (plan.index((label, n))+i) % 2 == 0,
                          batch_loads=args.optimized and label in MATRIX)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
