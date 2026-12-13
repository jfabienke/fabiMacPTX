"""Small audited Direct IOGPU allowlist. Never dispatch scanner output."""
import argparse
import json
from pathlib import Path
import tempfile

from run import SAMPLE_SHA, digest, execute, fixture

SAMPLES = [
    ("vectorAddDrv_vectorAdd_kernel", "VecAdd_kernel", SAMPLE_SHA),
    ("simpleDrvRuntime_vectorAdd_kernel", "VecAdd_kernel", SAMPLE_SHA),
    ("vectorAddMMAP_vectorAdd_kernel", "VecAdd_kernel", SAMPLE_SHA),
    ("asyncAPI_asyncAPI", "_Z16increment_kernelPii",
     "4e65ee8db29aa62dfcb7f7680d3995be233b47b878055ac0e7078f1d43c1f616"),
    ("cudaOpenMP_cudaOpenMP", "_Z17kernelAddConstantPii",
     "5370e80eee4e461bd24466d40509ac4569fef07e1b8d888e396a066a9d76e895"),
]


def samples(directory):
    for stem, name, sha in SAMPLES:
        path = directory / f"cuda-samples_cpp_0_Introduction_{stem}.ptx"
        module = path.read_bytes()
        if digest(module) != sha:
            raise ValueError(f"unreviewed PTX in {path.name}")
        if name == "VecAdd_kernel":
            case = fixture(name, 1024)[0]
        else:
            # No bounds check in these kernels. Exactly one word per thread.
            xs = list(range(1024))
            case = json.dumps(dict(
                grid=[4, 1, 1], block=[256, 1, 1],
                bufs={"x": {"u32": xs}}, params=[{"buf": "x"}, {"u32": 7}],
                check={"buf": "x", "u32": [x+7 for x in xs], "max_ulp": 0}
            )).encode()
        yield path.name, name, module, case


def qualify(directory, cli, live):
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for file, entry, module, case in samples(directory):
            src = Path(tmp) / file
            src.write_bytes(module)
            data = src.with_suffix(".json")
            data.write_bytes(case)
            cmd = [cli, "eval", src, "--kernel", entry, "--case", data, "--g13", "--O2", "--fp", "strict"]
            row = execute(cmd)
            if not (row["ok"] and row["kernel"] == entry and row["sim_ok"]
                    and row["sim_ulp"] == row["max_ulp"] == 0):
                raise ValueError(row)
            jobs.append((cmd, dict(file=file, entry=entry, ptx_sha256=digest(module),
                                  case_sha256=digest(case), shader=row["hash"], size=row["si_b"])))
        for cmd, record in jobs:
            if live:
                row = execute(cmd + ["--live", "--iters", "16"])
                time = row["live"]
                if not (row["ok"] and row["hash"] == record["shader"] and row["sim_ok"]
                        and time["guards"] and time["ok"] and time["iters"] == 16
                        and row["max_ulp"] == row["sim_ulp"] == time["rc_delta"]
                        == time["live_ulp"] == time["mismatches"] == 0
                        and 0 < time["p50_ns"] <= time["p90_ns"] <= time["p99_ns"]):
                    raise ValueError(row)
                record["live"] = time
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--live", action="store_true", help="approved test Macs only")
    args = parser.parse_args()
    qualify(args.directory, args.cli, args.live)
