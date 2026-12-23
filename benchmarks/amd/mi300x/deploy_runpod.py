#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""AMD08 automated MI300X/MI350X bundle packager, verifier, and RunPod/SSH deployment harness.

Packages verified native CDNA HSACO objects (emitted offline by `amd-codegen`), optional
Clang+LLD CDNA OpenCL C controls (built in a separate `controls/` directory),
independent HIP reference sources, and the guarded Python HIP runner into a self-contained
tarball that runs on any Linux ROCm MI300X/MI350X pod without needing Rust installed on the GPU host.

Subcommands:
  package        Build bundle directory + tarball with SHA-256 manifest
  verify-bundle  Verify SHA-256 digests and ELF64 AMDGPU headers of a packaged bundle
  run            Package, upload via SCP/SSH, run MI300X/MI350X qualification, and download results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hip_runtime import (  # noqa: E402
    CDNA_MACH, DEVICE_NAMES, target_id,
    extract_hsaco_kernel_metadata,
    hsaco_filename,
    native_manifest_filename,
)

KERNEL_ORDER = [
    "exit",
    "copy",
    "sum_l32_readlane",
    "sum_l32_butterfly",
    "sum_n64_readlane",
    "sum_n64_butterfly",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def opencl_control_source(kind: str, block_x: int) -> str:
    """Generates independent OpenCL C control source for Clang+LLD CDNA."""
    if kind == "exit":
        return (
            f"__attribute__((reqd_work_group_size({block_x},1,1)))\n"
            "__kernel void kir_main(void) {}\n"
        )
    header = (
        f"__attribute__((reqd_work_group_size({block_x},1,1)))\n"
        "__kernel void kir_main(__global const uint *x, __global uint *y) {\n"
        "  uint tid = __builtin_amdgcn_workitem_id_x();\n"
        f"  uint i = __builtin_amdgcn_workgroup_id_x() * {block_x}u + tid;\n"
        "  uint v = x[i];\n"
    )
    if kind == "copy":
        return header + "  y[i] = v;\n}\n"
    if kind == "sum_l32_readlane":
        lines = [header, "  uint lo = 0u, hi = 0u;"]
        for lane in range(32):
            lines.append(f"  lo += as_uint(__builtin_amdgcn_readlane(as_int(v), {lane}));")
        for lane in range(32, 64):
            lines.append(f"  hi += as_uint(__builtin_amdgcn_readlane(as_int(v), {lane}));")
        lines.append("  y[i] = (tid & 32u) ? hi : lo;\n}")
        return "\n".join(lines) + "\n"
    if kind == "sum_l32_butterfly":
        lines = [header, "  uint lane = tid & 63u;"]
        for dist in (1, 2, 4, 8, 16):
            lines.append(
                f"  v += as_uint(__builtin_amdgcn_ds_bpermute((lane ^ {dist}u) * 4u, as_int(v)));"
            )
        lines.append("  y[i] = v;\n}")
        return "\n".join(lines) + "\n"
    if kind == "sum_n64_readlane":
        lines = [header, "  uint acc = 0u;"]
        for lane in range(64):
            lines.append(f"  acc += as_uint(__builtin_amdgcn_readlane(as_int(v), {lane}));")
        lines.append("  y[i] = acc;\n}")
        return "\n".join(lines) + "\n"
    if kind == "sum_n64_butterfly":
        lines = [header, "  uint lane = tid & 63u;"]
        for dist in (1, 2, 4, 8, 16):
            lines.append(
                f"  v += as_uint(__builtin_amdgcn_ds_bpermute((lane ^ {dist}u) * 4u, as_int(v)));"
            )
        lines.append(
            "  y[i] = as_uint(__builtin_amdgcn_readlane(as_int(v), 0)) + "
            "as_uint(__builtin_amdgcn_readlane(as_int(v), 32));\n}"
        )
        return "\n".join(lines) + "\n"
    raise ValueError(f"unknown kernel kind `{kind}`")


def build_clang_controls(
    controls_dir: Path, block_x: int, clang_exe: str, arch: str = "gfx942"
) -> Dict[str, str]:
    """Compiles independent Clang+LLD CDNA HSACO controls into `controls_dir`."""
    controls_dir.mkdir(parents=True, exist_ok=True)
    built: Dict[str, str] = {}
    for kind in KERNEL_ORDER:
        src = opencl_control_source(kind, block_x)
        out_path = controls_dir / hsaco_filename(kind, block_x, arch)
        res = subprocess.run(
            [
                clang_exe,
                "-target",
                "amdgcn-amd-amdhsa",
                f"-mcpu={arch}:sramecc+",
                "-mcode-object-version=5",
                "-cl-std=CL2.0",
                "-ffp-contract=off",
                "-nogpulib",
                "-O2",
                "-x",
                "cl",
                "-",
                "-o",
                str(out_path),
            ],
            input=src,
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"clang control build failed for `{kind}`:\n{res.stderr}")
        built[kind] = out_path.name
    return built


def git_rev(repo: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True, capture_output=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def find_amdgpu_clang(clang_override: Optional[str] = None) -> Optional[str]:
    """Locates a Clang binary with AMDGPU target support (avoiding Apple system clang)."""
    if clang_override:
        return clang_override
    candidates: List[str] = []
    for env_var in ("KIR_CLANG", "CLANG"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(val)
    for fixed in (
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        "/opt/rocm/llvm/bin/clang",
    ):
        if Path(fixed).is_file():
            candidates.append(fixed)
    which_clang = shutil.which("clang")
    if which_clang:
        candidates.append(which_clang)

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            res = subprocess.run(
                [cand, "--print-targets"], text=True, capture_output=True, timeout=5
            )
            if res.returncode == 0 and ("amdgcn" in res.stdout or "amdgpu" in res.stdout):
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _remote_paths(remote_dir: str) -> tuple[str, str]:
    """Returns `(shell_expr, scp_base)` so `~/` paths behave identically in `ssh` and `scp`."""
    if remote_dir == "~":
        return '"$HOME"', "."
    if remote_dir.startswith("~/"):
        suffix = remote_dir[2:].lstrip("/")
        if not suffix:
            return '"$HOME"', "."
        return f'"$HOME/"{shlex.quote(suffix)}', suffix
    return shlex.quote(remote_dir), remote_dir


def package_bundle(
    repo: Path,
    bundle_dir: Path,
    tarball_path: Optional[Path],
    *,
    block_x: int = 128,
    arch: str = "gfx942",
    include_clang_controls: bool = True,
    clang_override: Optional[str] = None,
) -> Dict[str, object]:
    """Emits native HSACOs, optional Clang controls, and runner scripts into `bundle_dir`."""
    target = target_id(arch)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    native_dir = bundle_dir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", "/tmp/fabimacptx-target")
    env.setdefault("CARGO_INCREMENTAL", "0")
    subprocess.run(
        [
            "cargo",
            "run",
            "--offline",
            "-q",
            "-p",
            "amd-codegen",
            "--example",
            "dump_hsaco",
            "--",
            str(native_dir),
            "--target", arch,
            "--block-x",
            str(block_x),
            "--manifest",
        ],
        cwd=repo,
        env=env,
        check=True,
    )

    # Copy self-contained host scripts & reference HIP source.
    src_dir = repo / "benchmarks" / "amd" / "mi300x"
    for fname in ("hip_runtime.py", "qualify_mi300x.py", "hip_probe.cpp", "hip_ref_kernels.hip"):
        shutil.copy2(src_dir / fname, bundle_dir / fname)

    clang_version: Optional[str] = None
    controls_built: Dict[str, str] = {}
    if include_clang_controls:
        clang_exe = find_amdgpu_clang(clang_override)
        if clang_exe:
            controls_built = build_clang_controls(bundle_dir / "controls", block_x, clang_exe, arch)
            cv = subprocess.run([clang_exe, "--version"], text=True, capture_output=True)
            clang_version = cv.stdout.splitlines()[0].strip() if cv.returncode == 0 else "unknown"

    files_sha: Dict[str, str] = {}
    for p in sorted(bundle_dir.rglob("*")):
        if p.is_file() and p.name != "bundle_manifest.json":
            rel = str(p.relative_to(bundle_dir)).replace("\\", "/")
            files_sha[rel] = sha256_file(p)

    native_kernels = {kind: f"native/{hsaco_filename(kind, block_x, arch)}" for kind in KERNEL_ORDER}
    control_kernels = {
        kind: f"controls/{fname}" for kind, fname in sorted(controls_built.items())
    }
    native_manifest_rel = f"native/{native_manifest_filename(block_x)}"

    manifest: Dict[str, object] = {
        "schema_version": 2,
        "milestone": "AMD08",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": git_rev(repo),
        "target_id": target,
        "block_x": block_x,
        "native_manifest": native_manifest_rel,
        "native_kernels": native_kernels,
        "control_kernels": control_kernels,
        "clang_control_version": clang_version,
        "controls_included": sorted(controls_built.keys()),
        "files_sha256": files_sha,
    }
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if tarball_path is not None:
        tarball_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball_path, "w:gz") as tf:
            for p in sorted(bundle_dir.rglob("*")):
                tf.add(p, arcname=str(p.relative_to(bundle_dir)))
    return manifest


def verify_bundle(bundle_dir: Path) -> List[str]:
    """Verifies SHA-256 digests, ELF64 AMDHSA COv5 headers, and compiled `block_x` metadata."""
    errors: List[str] = []
    mpath = bundle_dir / "bundle_manifest.json"
    if not mpath.exists():
        return ["missing bundle_manifest.json"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    arch = next((a for a in CDNA_MACH if manifest.get("target_id") == target_id(a)), None)
    if arch is None:
        return ["unsupported or missing target_id in bundle_manifest.json"]
    block_x = manifest.get("block_x")
    if not isinstance(block_x, int) or block_x <= 0 or block_x % 64 != 0:
        return [f"invalid or missing block_x in bundle_manifest.json: {block_x!r}"]

    files_sha: Dict[str, str] = manifest.get("files_sha256", {})
    if not files_sha:
        return ["bundle_manifest.json lists zero files"]

    for rel, expected_sha in sorted(files_sha.items()):
        p = bundle_dir / rel
        if not p.exists():
            errors.append(f"missing file: {rel}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
            continue
        if p.suffix == ".hsaco":
            hdr = p.read_bytes()[:64]
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[7] != 64 or hdr[8] != 3:
                errors.append(f"{rel}: invalid ELF64 AMDHSA COv5 header")
            e_type = int.from_bytes(hdr[16:18], "little")
            e_mach = int.from_bytes(hdr[18:20], "little")
            if e_type != 3 or e_mach != 224:
                errors.append(f"{rel}: expected ET_DYN(3)/EM_AMDGPU(224), got {e_type}/{e_mach}")
            meta = extract_hsaco_kernel_metadata(p, "kir_main", arch=arch)
            if meta is None:
                errors.append(f"{rel}: invalid {arch} wave64 AMDHSA V5 `kir_main` NT_AMDGPU_METADATA")
            else:
                reqd = meta.get(".reqd_workgroup_size")
                if reqd != [block_x, 1, 1]:
                    errors.append(
                        f"{rel}: .reqd_workgroup_size={reqd} does not match manifest block_x={block_x}"
                    )

    # Verify native manifest consistency.
    expected_nm = f"native/{native_manifest_filename(block_x)}"
    nm_rel = manifest.get("native_manifest", expected_nm)
    if nm_rel not in files_sha:
        errors.append(f"missing required native manifest: {nm_rel}")
    else:
        nm_path = bundle_dir / nm_rel
        if nm_path.exists():
            nm_data = json.loads(nm_path.read_text(encoding="utf-8"))
            if nm_data.get("target_id") != target_id(arch):
                errors.append(f"{nm_rel}: native target mismatch for {arch}")
            if nm_data.get("block_x") != block_x:
                errors.append(
                    f"{nm_rel}: block_x={nm_data.get('block_x')} != bundle_manifest block_x={block_x}"
                )
            nm_by_kind = {k.get("kind"): k for k in nm_data.get("kernels", []) if isinstance(k, dict)}
            for kind in KERNEL_ORDER:
                expected_fname = hsaco_filename(kind, block_x, arch)
                entry = nm_by_kind.get(kind)
                if not entry:
                    errors.append(f"{nm_rel}: missing kernel entry `{kind}`")
                elif entry.get("target_id") != target_id(arch) or entry.get("file") != expected_fname or entry.get("block_x") != block_x:
                    errors.append(
                        f"{nm_rel}: kernel `{kind}` metadata mismatch (file={entry.get('file')}, block_x={entry.get('block_x')})"
                    )

    for kind in KERNEL_ORDER:
        expected_native = f"native/{hsaco_filename(kind, block_x, arch)}"
        if expected_native not in files_sha:
            errors.append(f"missing required native kernel: {expected_native}")

    for kind in manifest.get("controls_included", []):
        expected_ctrl = f"controls/{hsaco_filename(kind, block_x, arch)}"
        if expected_ctrl not in files_sha:
            errors.append(f"missing declared Clang control kernel: {expected_ctrl}")
    return errors


def _make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


def build_remote_deploy_plan(
    remote_dir: str,
    run_id: str,
    *,
    device_id: int = 0,
    block_x: int = 128,
    skip_timing: bool = False,
) -> Dict[str, str]:
    """Constructs non-destructive per-run remote paths and SSH commands (AMD-R20)."""
    base_dir = remote_dir.rstrip("/") or "/"
    run_leaf = f"run-{run_id}"
    run_dir = f"{base_dir}/{run_leaf}" if base_dir != "/" else f"/{run_leaf}"
    base_shell, _ = _remote_paths(base_dir)
    run_shell, run_scp = _remote_paths(run_dir)
    skip_flag = " --skip-timing" if skip_timing else ""
    prep_cmd = (
        f"mkdir -p {run_shell}/bundle {run_shell}/results && "
        f"ln -sfn {shlex.quote(run_leaf)} {base_shell}/latest"
    )
    exec_cmd = (
        f"cd {run_shell} && tar -xzf bundle.tar.gz -C bundle && "
        f"python3 -B bundle/qualify_mi300x.py --bundle bundle --out results "
        f"--device {device_id} --block-x {block_x}{skip_flag}"
    )
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "run_scp": run_scp,
        "prep_cmd": prep_cmd,
        "exec_cmd": exec_cmd,
    }


def deploy_and_run_ssh(
    tarball_path: Path,
    ssh_target: str,
    local_out_dir: Path,
    *,
    port: int = 22,
    identity: Optional[Path] = None,
    remote_dir: str = "/tmp/amd08-mi300x",
    run_id: Optional[str] = None,
    device_id: int = 0,
    block_x: int = 128,
    skip_timing: bool = False,
) -> int:
    """Uploads bundle tarball into a unique remote run dir, qualifies, and downloads results."""
    ssh_opts = ["-p", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    scp_opts = ["-P", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if identity is not None:
        ssh_opts.extend(["-i", str(identity)])
        scp_opts.extend(["-i", str(identity)])

    plan = build_remote_deploy_plan(
        remote_dir,
        run_id or _make_run_id(),
        device_id=device_id,
        block_x=block_x,
        skip_timing=skip_timing,
    )
    print(f"Remote AMD08 run directory (preserved across runs): {plan['run_dir']}")

    # 1. Create unique per-run remote directory (NEVER rm -rf previous runs) and upload tarball.
    subprocess.run(["ssh", *ssh_opts, ssh_target, plan["prep_cmd"]], check=True)
    subprocess.run(
        ["scp", *scp_opts, str(tarball_path), f"{ssh_target}:{plan['run_scp']}/bundle.tar.gz"],
        check=True,
    )

    # 2. Unpack and run qualification on the MI300X/MI350X host (capture exit status without losing results).
    run_res = subprocess.run(["ssh", *ssh_opts, ssh_target, plan["exec_cmd"]])

    # 3. Always download results (including failure reproducers!) before returning.
    local_out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["scp", *scp_opts, "-r", f"{ssh_target}:{plan['run_scp']}/results/.", str(local_out_dir)],
        check=True,
    )
    return run_res.returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkg = sub.add_parser("package", help="Build self-contained AMD08 MI300X/MI350X bundle + tarball")
    p_pkg.add_argument("--bundle-dir", type=Path, default=None)
    p_pkg.add_argument("--tarball", type=Path, default=None)
    p_pkg.add_argument("--block-x", type=int, default=128)
    p_pkg.add_argument("--no-clang-controls", action="store_true")
    p_pkg.add_argument("--clang", type=str, default=None)

    p_ver = sub.add_parser("verify-bundle", help="Verify SHA-256 manifest and HSACO headers")
    p_ver.add_argument("bundle_dir", type=Path)

    p_run = sub.add_parser("run", help="Package, upload to MI300X/MI350X host over SSH, qualify, and download results")
    p_run.add_argument("--ssh", required=True, help="SSH destination (e.g. root@<host>)")
    p_run.add_argument("--port", type=int, default=22, help="SSH port (RunPod pods use a custom TCP port)")
    p_run.add_argument("--identity", type=Path, default=None, help="Optional SSH private key path")
    p_run.add_argument("--remote-dir", type=str, default="/tmp/amd08-mi300x")
    p_run.add_argument("--run-id", type=str, default=None, help="Optional remote run suffix (default: UTC timestamp + random hex)")
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--block-x", type=int, default=128)
    p_run.add_argument("--device", type=int, default=0)
    p_run.add_argument("--skip-timing", action="store_true")
    p_run.add_argument("--no-clang-controls", action="store_true")
    p_run.add_argument("--clang", type=str, default=None)

    for subparser in (p_pkg, p_run):
        subparser.add_argument("--target", choices=tuple(CDNA_MACH), default="gfx942")
    args = parser.parse_args(argv)

    if args.cmd in ("package", "run"):
        device = DEVICE_NAMES[args.target].lower()
        prefix = "amd08" if args.target == "gfx942" else f"amd08-{device}"
    if args.cmd == "package":
        args.bundle_dir = args.bundle_dir or repo / "target" / f"{prefix}-bundle"
        args.tarball = args.tarball or repo / "target" / f"amd08-{device}-bundle.tar.gz"
        manifest = package_bundle(
            repo,
            args.bundle_dir,
            args.tarball,
            block_x=args.block_x,
            arch=args.target,
            include_clang_controls=not args.no_clang_controls,
            clang_override=args.clang,
        )
        errs = verify_bundle(args.bundle_dir)
        if errs:
            print("BUNDLE VERIFY FAILED:\n  " + "\n  ".join(errs), file=sys.stderr)
            return 1
        print(
            f"OK: packaged AMD08 bundle at {args.bundle_dir} ({args.tarball}), "
            f"git={manifest['git_rev']}, files={len(manifest['files_sha256'])}, "
            f"clang_controls={len(manifest['controls_included'])}"
        )
        return 0

    if args.cmd == "verify-bundle":
        errs = verify_bundle(args.bundle_dir)
        if errs:
            print("FAIL:\n  " + "\n  ".join(errs), file=sys.stderr)
            return 1
        print(f"OK: verified AMD08 bundle at {args.bundle_dir}")
        return 0

    if args.cmd == "run":
        args.out = args.out or repo / "target" / f"{prefix}-results"
        bundle_dir = args.out / "_bundle"
        tarball = args.out / f"amd08-{DEVICE_NAMES[args.target].lower()}-bundle.tar.gz"
        package_bundle(
            repo,
            bundle_dir,
            tarball,
            block_x=args.block_x,
            arch=args.target,
            include_clang_controls=not args.no_clang_controls,
            clang_override=args.clang,
        )
        errs = verify_bundle(bundle_dir)
        if errs:
            print("BUNDLE VERIFY FAILED:\n  " + "\n  ".join(errs), file=sys.stderr)
            return 1
        rc = deploy_and_run_ssh(
            tarball,
            args.ssh,
            args.out,
            port=args.port,
            identity=args.identity,
            remote_dir=args.remote_dir,
            run_id=args.run_id,
            device_id=args.device,
            block_x=args.block_x,
            skip_timing=args.skip_timing,
        )
        print(f"Downloaded AMD08 results to {args.out} (remote exit={rc})")
        return rc

    return 2


if __name__ == "__main__":
    sys.exit(main())
