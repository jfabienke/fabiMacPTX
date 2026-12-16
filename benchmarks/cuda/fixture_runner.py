"""Identity, replay and validation for offline PTX fixtures."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import tensor_gemm


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identity(record):
    # Exclude machine paths, timing and generated code, which can change
    # without changing the source program or the expected result.
    fields = ("file", "entry", "ptx_sha256", "case_sha256", "tier", "mode", "fp",
              "expected_printf", "seed")
    return digest(encode({key: record[key] for key in fields}))


class FixtureFailure(ValueError):
    """The offline evaluator failed a particular case."""


class FixtureRunner:
    def __init__(self, directory, report, cli, output, only=None):
        self.cli = cli
        self.output = output
        self.only = only
        self.ids = set()
        self.command = ["python3", "-B", "benchmarks/cuda/check_samples.py",
                        str(directory), "--report", str(report), "--cli", str(cli)]

    def __call__(self, path, name, case, file=None, *, expected_printf=None, seed=None):
        data = encode(case)
        row = dict(file=file or path.name, entry=name, ptx_sha256=digest(path.read_bytes()),
                   case_sha256=digest(data), tier="O2", mode="g13", fp="contract",
                   grid=case.get("grid", [1, 1, 1]), block=case.get("block", [1, 1, 1]),
                   dynamic_shared=case.get("dynamic_shared", 0), seed=seed,
                   expected_printf=expected_printf, reference=["interpreter"])
        for field in ("check", "check_globals", "check_buffers"):
            if field in case:
                row["reference"].append(field)
        if expected_printf is not None:
            row["reference"].append("printf")
        key = identity(row)
        if self.only and self.only != key:
            return
        if key in self.ids:
            raise ValueError(f"duplicate fixture {key}")
        self.ids.add(key)
        replay = shlex.join(self.command + ["--only", key])
        row.update(id=key, replay=replay, ok=False, stage="runner")
        try:
            # Large arrays can exceed the platform's argument length limit.
            with tempfile.TemporaryDirectory() as tmp:
                case_path = Path(tmp) / "case.json"
                case_path.write_bytes(data)
                result = subprocess.run(
                    [self.cli, "eval", path, "--kernel", name, "--case", case_path,
                     "--g13", "--O2", "--fp", "contract"],
                    capture_output=True, timeout=480 if name in tensor_gemm.ENTRIES else 120)
            row["exit_code"] = result.returncode
            if result.stderr:
                row["stderr"] = result.stderr.decode(errors="replace")[:2048]
            info = json.loads(result.stdout)
            if not isinstance(info, dict):
                raise ValueError("expected an eval JSON object")
            row["stage"] = info.get("stage", "validation")
            if result.returncode or not (info.get("ok") and info.get("kernel") == name
                    and info.get("sim_ok") and info.get("sim_ulp") == info.get("max_ulp", 0) == 0):
                raise ValueError(info)
            if expected_printf is not None and info.get("printf") != expected_printf:
                raise ValueError("device printf output mismatch")
            row.update(ok=True, stage="passed", shader=info["hash"],
                       sim_ulp=info["sim_ulp"], max_ulp=info.get("max_ulp"))
        except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
            row["error"] = str(exc)[:2048]
            raise FixtureFailure(f"{name} failed at {row['stage']}: {row['error']}\n{replay}") from exc
        finally:
            print(json.dumps(row, sort_keys=True), file=self.output, flush=True)
        print(f"{row['file']}:{name} PASS")


def verified_ids(records, lines):
    """Match the readable log one-to-one with successful, distinct executions."""
    ids = set()
    for row, line in zip(records, lines, strict=True):
        if (line != f"{row['file']}:{row['entry']} PASS" or not row["ok"]
                or row["stage"] != "passed" or row["exit_code"] != 0
                or row["sim_ulp"] != 0 or row["max_ulp"] not in (0, None)):
            raise ValueError("missing or failed case evidence")
        key = identity(row)
        if key != row["id"] or key in ids:
            raise ValueError("changed or duplicate fixture")
        ids.add(key)
    return ids
