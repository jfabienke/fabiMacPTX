"""Run identical NVCC PTX and bit-exact fixtures through the CLI or CUDA."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SAMPLE = "cuda-samples_cpp_0_Introduction_vectorAddDrv_vectorAdd_kernel.ptx"
SAMPLE_SHA = "6533e113943a8df66fb968fada128721138a17f2bbd07647a9e29e2455247391"
SUITE_SHA = "460254ae4873c6fe1e61b0b1d00246c23ee66b35887f97aa0e376694d32a3226"
A, B = 1.5, -0.5
TAIL = 11
POISON = 0x7fc00001
# Logical traffic in bytes, FLOPs and reference value per active lane.
OPS = {
    "copy_f32": (8, 0, lambda x, y: x),
    "scale": (8, 1, lambda x, y: A * x),
    "add": (12, 1, lambda x, y: x + y),
    "triad": (12, 2, lambda x, y: A * y + x),
    "saxpy": (12, 2, lambda x, y: A * x + y),
    "axpby": (12, 3, lambda x, y: A * x + B * y),
    "square": (8, 1, lambda x, y: x * x),
    "increment": (8, 1, lambda x, y: x + 1),
}
OPS["VecAdd_kernel"] = OPS["add"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(name, n):
    if sys.byteorder != "little" or array("I").itemsize != 4:
        raise ValueError("requires little endian 32-bit unsigned int")
    if n % 256 or not 256 <= n <= 1048576:
        raise ValueError("size must be a multiple of 256 in 256..1048576")
    active = n - TAIL
    params = [{"buf": k} for k in "xyz"] + [{"u32": active}]
    if name != "VecAdd_kernel":
        params.extend([{"f32": A}, {"f32": B}])
    # Dyadic inputs keep both linear ramps and all FMA operands exact.
    x, y = [-1023.96875, 0.125, n], [17.015625, -0.0625, n]
    xs, ys = (array("f", (start + step*i for i in range(n))) for start, step, _ in (x, y))
    op = OPS[name][2]
    output = array("I")
    output.frombytes(array("f", (op(xs[i], ys[i]) for i in range(active))).tobytes())
    output.extend([POISON] * TAIL)
    case = dict(grid=[n // 256, 1, 1], block=[256, 1, 1], params=params,
                bufs=dict(x=dict(f32_lin=x), y=dict(f32_lin=y), z=dict(u32_fill=[POISON, n])),
                check=dict(buf="z", max_ulp=0, u32=output.tolist()))
    return json.dumps(case, separators=(",", ":")).encode(), xs.tobytes()+ys.tobytes()+output.tobytes()


def execute(argv, data=None):
    proc = subprocess.run(argv, input=data, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"{argv} exited {proc.returncode}: {proc.stdout[:512]}")
    return json.loads(proc.stdout)


def measure(args, name, size, temp):
    sample = name == "VecAdd_kernel"
    src = args.samples / SAMPLE if sample else HERE / "workloads/pointwise.ptx"
    module = src.read_bytes()
    if digest(module) != (SAMPLE_SHA if sample else SUITE_SHA):
        raise ValueError(f"unexpected PTX for {name}")
    ptx = temp / "input.ptx"
    ptx.write_bytes(module)
    case, raw = fixture(name, size)
    case_file = temp / "input.json"
    case_file.write_bytes(case)
    record = dict(kernel=name, lanes=size, active=size-TAIL, block=256,
                  ptx_sha256=digest(module), case_sha256=digest(case),
                  backend=args.backend, rounds=args.rounds, bytes_per_lane=OPS[name][0],
                  flops_per_lane=OPS[name][1])
    if args.backend == "cuda":
        timing = execute([args.cuda_runner, ptx, name, str(size), str(size-TAIL),
                          str(args.iters), str(A), str(B)], raw)
    else:
        cmd = [args.cli, "eval", ptx, "--kernel", name, "--case", case_file,
               "--g13", "--" + args.tier, "--fp", "strict"]
        if args.backend == "iogpu":
            cmd.extend(["--live", "--iters", str(args.iters)])
        result = execute(cmd)
        if not (result["ok"] and result["kernel"] == name and result["sim_ok"]
                and result["sim_ulp"] == result["max_ulp"] == 0
                and result["tier"] == args.tier and result["fp"] == "strict"):
            raise ValueError(result)
        record["g13"] = {k: result[k] for k in (
            "tier", "fp", "hash", "si_b", "gprs", "insts", "est_cyc", "cmp_us", "sim_ulp", "max_ulp")}
        if args.backend == "offline":
            return record
        timing = result["live"]
        if timing["live_ulp"] or timing["rc_delta"]:
            raise ValueError(timing)
        timing.pop("buf_gbs", None)  # allocation size differs from logical traffic
    if not (timing["ok"] and timing["guards"] and timing["mismatches"] == 0
            and timing["iters"] == args.iters
            and 0 < timing["p50_ns"] <= timing["p90_ns"] <= timing["p99_ns"]):
        raise ValueError(timing)
    return dict(record, gpu=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["offline", "iogpu", "cuda"], default="offline")
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--cuda-runner", type=Path, default=Path("target/cuda-runner"))
    parser.add_argument("--tier", choices=["O1", "O2", "O3"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--iters", type=int, default=101)
    parser.add_argument("--samples", type=Path, help="include pinned vectorAddDrv PTX from this directory")
    args = parser.parse_args()
    if not (1 <= args.iters <= 128 and args.rounds >= 1 and len(set(args.sizes)) == len(args.sizes)):
        parser.error("use 1..128 iterations, positive rounds and distinct sizes")
    if args.backend == "cuda" and args.tier:
        parser.error("--tier applies to G13 only")
    args.tier = args.tier or "O3"
    names = [name for name in OPS if args.samples or name != "VecAdd_kernel"]
    plan = [(name, size) for size in args.sizes for name in names]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.rounds):
            for name, size in (plan if i % 2 == 0 else reversed(plan)):
                row = measure(args, name, size, Path(tmp))
                print(json.dumps(dict(row, round=i+1, cases=len(plan))), flush=True)


if __name__ == "__main__":
    main()
