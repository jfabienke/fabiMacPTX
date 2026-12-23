"""Choose offline CI work from the net diff. Unknown history runs all checks."""
import os
from pathlib import Path
import subprocess

CHECKS = {"rust", "shared", "cuda", "bindings", "mac", "corpus"}


def select(paths):
    if paths is None:
        return CHECKS
    checks = set()
    for path in paths:
        if path.startswith((".github/", ".cargo/", "rust-toolchain", "Cargo.")):
            return CHECKS
        if path.startswith(("crates/", "examples/")):
            checks.add("rust")
        if path.startswith(("benchmarks/shared/", "crates/kir-runtime/examples/shared",
                            "examples/kir/", "examples/air/", "examples/ptx/tensor_wmma.ptx")):
            checks.add("shared")
        if path.startswith("benchmarks/shared/fixtures/") or path == "benchmarks/shared/bench.py":
            checks.add("rust")
        if path.startswith("benchmarks/cuda/"):
            checks.add("cuda")
            if path.startswith("benchmarks/cuda/results/"):
                # Historical measurements are checked by Python. Replay only
                # changes to the coverage history or a compared manifest.
                if path.endswith(("/coverage.json", "/mitigations.json", "-preflight.jsonl")):
                    checks.add("corpus")
            elif path.endswith((".m", ".mm")):
                checks.add("mac")
            elif not (path.endswith(".md") or Path(path).name.startswith("test_")):
                checks.add("corpus")
            if path.startswith("benchmarks/cuda/workloads/") or path.endswith(("/run.py", ".sha256")):
                checks.add("rust")
        if path.startswith(("benchmarks/metal/", "crates/kir-ffi/", "examples/air/")):
            checks.update(("bindings", "mac"))
        if path.startswith(("crates/kir-metal/", "benchmarks/cuda/workloads/")):
            checks.add("mac")

        # Common compiler sources affect downstream consumers. Unit tests
        # and examples by themselves never require a full CUDA rebuild.
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != "crates":
            continue
        crate = parts[1]
        if path.startswith(("crates/kir-runtime/src/amd", "crates/fabimacptx-cli/src/amd")):
            checks.add("shared")
            continue
        if parts[2] == "examples":
            if path == "crates/kir-eval/examples/ptx_coverage.rs":
                checks.add("corpus")
            if crate in ("kir-runtime", "kir-search") and not path.startswith("crates/kir-runtime/examples/shared"):
                checks.add("bindings")
            continue
        if parts[2] == "tests":
            if crate in ("agx-iogpu", "kir-metal", "kir-ffi"):
                checks.add("mac")
            continue
        if crate in ("amd-codegen", "amd-isa"):
            checks.add("shared")
        elif crate in ("kir", "agx-codegen", "agx-iogpu", "kir-runtime", "kir-eval", "fabimacptx-cli"):
            checks.update(CHECKS)
        elif crate == "kir-search":
            checks.add("bindings")
    return checks


def changes(base):
    if not base or not base.strip("0"):
        return None
    diff = subprocess.run(["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
                          stdout=subprocess.PIPE)
    if diff.returncode:
        return None
    return [os.fsdecode(p) for p in diff.stdout.split(b"\0") if p]


if __name__ == "__main__":
    selected = select(changes(os.environ.get("BASE_SHA")))
    print("Selected checks", sorted(selected))
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for name in sorted(CHECKS):
            print(f"{name}={str(name in selected).lower()}", file=out)
