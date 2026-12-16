"""Shared offline preparation and exact readback checks for reviewed G13 cases."""
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
import subprocess

from fixture_runner import digest, encode
import dct
import device_vectors
import print_cases
import pricing
import conjugate
import dxtc
import tensor_gemm
import silicon
import monte_carlo
import nbody
import quasirandom


def fp_policy(name):
    return "strict-exp2" if name == pricing.BLACK else "strict"


def invoke(cmd, name):
    proc = subprocess.run(cmd, capture_output=True, timeout=480 if name in tensor_gemm.ENTRIES else 60)
    if not proc.stdout:
        raise ValueError(f"{name}: CLI failed: {proc.stderr[:500]}")
    row = json.loads(proc.stdout)
    if (proc.returncode or row["ok"] is not True or row["kernel"] != name
            or row["mode"] != "g13" or row["tier"] != "O3" or row["fp"] != fp_policy(name)
            or row["sim_ok"] is not True or row["sim_ulp"] or row["max_ulp"]):
        detail = row.get("live", row.get("error", str(row)[:500]))
        raise ValueError(f"{name}: G13 evaluation failed: {detail}")
    return row


def valid_live(status, iters):
    return (status["dev"] == "AGXG13X" and status["guards"] is True
            and status["ok"] is True and status["rc_delta"] == status["live_ulp"] == 0
            and status["mismatches"] == 0 and status["iters"] == iters
            and 0 < status["min_ns"] <= status["p50_ns"] <= status["p90_ns"] <= status["p99_ns"])


@dataclass
class Prepared:
    name: str
    cmd: list
    pin: Path
    bindings: dict
    evidence: dict
    output: bytes
    compile_us: int | None = None

    def dispatch(self, iters):
        """Caller must match the offline evidence against its reviewed allowlist first."""
        hw = invoke(self.cmd + ["--require-si", self.pin, "--require-bindings",
                                encode(self.bindings).decode(), "--live", "--iters", str(iters)],
                    self.name)
        status = hw["live"]
        if hw["hash"] != self.evidence["shader"] or not valid_live(status, iters):
            raise ValueError(f"{self.name}: hardware verification failed: {status}")
        readback = bytes.fromhex(hw["live_output_hex"])
        if readback != self.output:
            changes = [i for i, (got, want) in enumerate(zip(readback, self.output))
                       if got != want]
            sample = ", ".join(f"{i}: {readback[i]:02x}/{self.output[i]:02x}"
                               for i in changes[:8])
            raise ValueError(f"{self.name}: device and simulator arenas differ "
                             f"(lengths {len(readback)}/{len(self.output)}, "
                             f"{len(changes)} changed bytes in overlap, {sample})")
        self.compile_us = hw.get("cmp_us")
        return readback, status


def check_sobel_module(module):
    declarations = [line.strip() for line in module.splitlines() if line.strip().startswith(b".global")]
    silicon.require(declarations[:3] == [b".global .align 8 .u64 blockFunction;",
                                         b".global .align 8 .u64 varFunction;",
                                         b".global .align 8 .b8 blockFunction_table[16];"],
                    "unexpected Sobel table offset")
    functions = re.findall(rb"(?m)^\.func\s+\([^)]*\)\s+(\w+)\(", module)
    silicon.require(functions == [b"_Z12ComputeSobelhhhhhhhhhf", b"_Z10ComputeBoxhhhhhhhhhf", b"_Z9Thresholdhf"],
                    "unexpected Sobel function order")


def prepare(directory, cli, module, name, case, access, *, batch_loads=False):
    """Freeze inputs in a private directory and replay the compiled bytes offline."""
    constant_layout = {"ray": b".const .align 16 .b8 c_invViewMatrix[48];",
                       "convolve": b".const .align 4 .b8 c_Kernel[68];",
                       "bilateral": b".const .align 4 .b8 cGaussian[256];",
                       "filter3d": b".const .align 16 .b8 c_filterData[2000];"}
    if name in (monte_carlo.INIT, monte_carlo.SETUP):
        monte_carlo.verify_subsequence(module)
    if name == dxtc.ENTRY:
        dxtc.verify_tables(module)
    if name == conjugate.DEVICE:
        globals_ = [line.strip() for line in module.splitlines() if line.strip().startswith(b".global")]
        silicon.require(globals_[:1] == [b".global .align 8 .f64 grid_dot_result;"],
                        "unexpected conjugate gradient accumulator")
    if name == pricing.BINOMIAL:
        declarations = [line.strip() for line in module.splitlines() if line.strip().startswith((b".const", b".global"))]
        silicon.require(declarations[:2] == [b".const .align 4 .b8 d_OptionData[20480];",
                                             b".global .align 4 .b8 d_CallValue[4096];"],
                        "unexpected binomial symbols")
    if name in nbody.BODIES.values():
        declarations = [line.strip() for line in module.splitlines() if line.strip().startswith(b".const")]
        silicon.require(declarations == [b".const .align 4 .f32 softeningSquared;",
                                         b".const .align 8 .f64 softeningSquared_fp64;"],
                        "unexpected softening constants")
    if name == quasirandom.GENERATOR or access.image_module in constant_layout:
        expected = (b".const .align 4 .b8 c_Table[372];" if name == quasirandom.GENERATOR
                    else constant_layout[access.image_module])
        declarations = [line.strip() for line in module.splitlines() if line.strip().startswith(b".const")]
        silicon.require(declarations == [expected], "unexpected constant declaration")
    if name in device_vectors.NAMES:
        device_vectors.verify_tables(module)
    if access.image_module in ("sobel_callback", "box_callback"):
        check_sobel_module(module)
    if access.dct_tile:
        dct.check_constants(module)
    if access.print_case:
        entry = (print_cases.GROUP_ENTRY if access.print_case == "groups"
                 else print_cases.PRINTS[access.print_case].entry)
        silicon.require(name == entry, "unexpected printf entry")
        print_cases.verify_strings(module, access.print_case)
    if access.return_only:
        pattern = rb"(?m)^\.visible\s+\.entry\s+" + re.escape(name.encode()) + rb"\(\s*\)\s*\{\s*ret;\s*\}"
        silicon.require(len(re.findall(pattern, module)) == 1, "expected a single bare PTX return")
    path = directory/("input.kir" if module.startswith(b"kir 1\n") else "input.ptx")
    path.write_bytes(module)
    fixture = path.with_suffix(".json")
    guarded = encode(dict(case, buffer_guards=True))
    fixture.write_bytes(guarded)
    cmd = [cli, "eval", path, "--kernel", name, "--case", fixture,
           "--g13", "--O3", "--fp", fp_policy(name), "--device-output-hex"]
    if batch_loads:
        cmd += ["--sb", "batch0"]
    result = invoke(cmd + ["--hex", "--cpu-output-hex"], name)
    silicon.require(math.prod(case["block"]) <= result["simds"]*32,
                    "threadgroup exceeds estimated resident capacity")
    trace = silicon.verify(result, case, access)
    output = bytes.fromhex(result["sim_output_hex"])
    evidence = dict(shader=result["hash"], tier="O3", fp=fp_policy(name), trace=trace,
                    guarded_case_sha256=digest(guarded), arena_sha256=digest(output))
    pin = path.with_suffix(".bin")
    pin.write_bytes(bytes.fromhex(result["si_hex"]))
    return Prepared(name, cmd, pin, result["bindings"], evidence, output)
