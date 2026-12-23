#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""AMD08 MI300X (gfx942) and MI350X (gfx950) guarded qualification and benchmark runner.

Runs directly on a Linux ROCm CDNA host (zero Rust toolchain required) against a packaged
bundle of verified native HSACOs, optional Clang+LLD CDNA controls, and optional
on-host `hipcc`-compiled HIP C++ reference kernels.

Produces machine-readable JSON (`mi300x_qualification.json`), a formatted Markdown summary
(`mi300x_qualification.md`), and preserves failing fixtures + input reproducers under `failures/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hip_runtime import (
    CDNA_MACH, DEVICE_NAMES, target_id,
    CtypesHipBackend,
    DeviceInfo,
    GuardedRunResult,
    HipBackend,
    HipRuntimeError,
    extract_hsaco_kernel_metadata,
    hsaco_filename,
    native_manifest_filename,
    run_guarded_kernel,
    run_load_unload_lifecycle,
    validate_mi300x_compatibility,
)

# Ordered MI300X bring-up sequence per docs/amd-backend.md.
KERNEL_ORDER: List[Tuple[str, str, int, str]] = [
    # (kind, default_filename, logical_width, description)
    ("exit", "exit_gfx942.hsaco", 0, "Minimal exit (s_endpgm)"),
    ("copy", "copy_gfx942.hsaco", 0, "Guarded 32-bit global copy"),
    ("sum_l32_readlane", "sum_l32_readlane_gfx942.hsaco", 32, "Logical32 sum (ReadLane)"),
    ("sum_l32_butterfly", "sum_l32_butterfly_gfx942.hsaco", 32, "Logical32 sum (Butterfly)"),
    ("sum_n64_readlane", "sum_n64_readlane_gfx942.hsaco", 64, "Native64 sum (ReadLane)"),
    ("sum_n64_butterfly", "sum_n64_butterfly_gfx942.hsaco", 64, "Native64 sum (Butterfly)"),
]

DEFAULT_SCALE_ELEMENTS = [256, 16_384, 1_048_576, 16_777_216]


def splitmix64_u32_stream(count: int, seed: int = 0x2026_1219_AABB_CCDD) -> List[int]:
    """Deterministic cross-platform PRNG matching crates/amd-codegen/tests/sim.rs."""
    state = seed & 0xFFFF_FFFF_FFFF_FFFF
    out: List[int] = []
    for _ in range(count):
        state = (state + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        out.append((z ^ (z >> 31)) & 0xFFFF_FFFF)
    return out


def host_copy_u32(values: Sequence[int]) -> List[int]:
    return [v & 0xFFFF_FFFF for v in values]


def host_subgroup_sum_u32(values: Sequence[int], width: int) -> List[int]:
    """Independent host wrapping 32-bit unsigned subgroup sum oracle."""
    if width <= 0 or len(values) % width != 0:
        raise ValueError(f"input length {len(values)} must be a multiple of width {width}")
    out = [0] * len(values)
    for start in range(0, len(values), width):
        acc = 0
        for v in values[start : start + width]:
            acc = (acc + v) & 0xFFFF_FFFF
        for i in range(start, start + width):
            out[i] = acc
    return out


def pack_u32(values: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def build_qualification_patterns(grid_x: int, block_x: int) -> List[Tuple[str, List[int]]]:
    """Builds the deterministic AMD08 input matrix exercising every wave boundary condition."""
    n = grid_x * block_x
    patterns: List[Tuple[str, List[int]]] = []
    # 1. Lane IDs (0..63 repeating) -> exact sums 496 / 1520 (Logical32) and 2016 (Native64).
    patterns.append(("lane_id", [i % 64 for i in range(n)]))
    # 2. Single-lane impulses on lanes 0, 31, 32, 63 -> proves zero cross-half bleed.
    for lane in (0, 31, 32, 63):
        buf = [0] * n
        for wave_base in range(0, n, 64):
            buf[wave_base + lane] = (0x1234_5678 + wave_base) & 0xFFFF_FFFF
        patterns.append((f"impulse_lane_{lane}", buf))
    # 3. W05 wraparound fixture (u32::MAX every 32nd lane).
    patterns.append(
        ("wraparound_w05", [0xFFFF_FFFF if (i % 32 == 0) else (i + 1) for i in range(n)])
    )
    # 4. Seeded random data across all workgroups.
    patterns.append(("random_seeded", splitmix64_u32_stream(n)))
    return patterns


def expected_for_kind(kind: str, logical_width: int, values: Sequence[int]) -> List[int]:
    if kind == "copy":
        return host_copy_u32(values)
    if kind.startswith("sum_"):
        return host_subgroup_sum_u32(values, logical_width)
    raise ValueError(f"no expected output for kernel kind `{kind}`")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hip_device_object(data: bytes) -> bytes:
    """Extract the sole device ELF when hipcc --genco wraps it in a Clang bundle."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if data.startswith(b"\x7fELF"):
        return data
    if not data.startswith(magic) or len(data) < len(magic) + 8:
        raise ValueError("unrecognized hipcc output")
    count, = struct.unpack_from("<Q", data, len(magic))
    pos = len(magic) + 8
    images = []
    for _ in range(count):
        if pos + 24 > len(data):
            raise ValueError("truncated Clang bundle descriptor")
        start, size, name_len = struct.unpack_from("<QQQ", data, pos)
        pos += 24
        if pos + name_len > len(data) or start + size > len(data):
            raise ValueError("Clang bundle entry exceeds file")
        name = data[pos:pos + name_len]
        pos += name_len
        if b"amdgcn-amd-amdhsa" in name:
            images.append((start, size))
    if len(images) != 1 or images[0][0] < pos:
        raise ValueError("expected exactly one AMDGPU device object")
    start, size = images[0]
    # The caller also checks the ELF flags, AMDHSA target, wave size and geometry.
    return data[start:start + size]


def compile_host_helpers(
    bundle_dir: Path,
    work_dir: Path,
    arch_target: str,
    block_x: int = 128,
) -> Tuple[Optional[Path], Dict[str, Path], List[str]]:
    """Compiles `hip_probe` and independent `hip_ref_kernels.hip` on the MI300X host if `hipcc` exists."""
    notes: List[str] = []
    hipcc = shutil.which("hipcc")
    if not hipcc:
        notes.append("hipcc not found on PATH; skipping host hip_probe and hip_ref builds")
        return None, {}, notes

    work_dir.mkdir(parents=True, exist_ok=True)
    probe_bin: Optional[Path] = None
    probe_src = bundle_dir / "hip_probe.cpp"
    if probe_src.exists():
        probe_out = work_dir / "hip_probe"
        r = subprocess.run(
            [hipcc, "-O2", str(probe_src), "-o", str(probe_out)],
            text=True,
            capture_output=True,
        )
        if r.returncode == 0:
            probe_bin = probe_out
        else:
            notes.append(f"hip_probe build failed (falling back to ctypes+rocminfo): {r.stderr.strip()}")

    hip_ref_paths: Dict[str, Path] = {}
    ref_src = bundle_dir / "hip_ref_kernels.hip"
    if ref_src.exists():
        ref_dir = work_dir / "hip_ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for kind, _default_fname, _, _ in KERNEL_ORDER:
            macro = f"KERNEL_{kind.upper()}"
            out_hsaco = ref_dir / hsaco_filename(kind, block_x, arch_target.split(":")[0])
            r = subprocess.run(
                [
                    hipcc,
                    "--genco",
                    "-mcode-object-version=5",
                    f"--offload-arch={arch_target}",
                    "-O2",
                    f"-D{macro}=1",
                    f"-DBLOCK_X={block_x}",
                    str(ref_src),
                    "-o",
                    str(out_hsaco),
                ],
                text=True,
                capture_output=True,
            )
            if r.returncode == 0 and out_hsaco.exists():
                try:
                    raw = out_hsaco.read_bytes()
                    device = hip_device_object(raw)
                    if device is not raw:
                        out_hsaco.write_bytes(device)
                except ValueError as exc:
                    notes.append(f"hip_ref `{kind}` extraction failed: {exc}")
                    continue
                hip_ref_paths[kind] = out_hsaco
            else:
                notes.append(f"hip_ref `{kind}` compile failed: {r.stderr.strip()}")
    return probe_bin, hip_ref_paths, notes


def save_failure_reproducer(
    out_dir: Path,
    case_id: str,
    hsaco_path: Path,
    payload: Dict[str, Any],
    x_values: Optional[Sequence[int]] = None,
) -> str:
    fail_dir = out_dir / "failures" / case_id
    fail_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hsaco_path, fail_dir / hsaco_path.name)
    if x_values is not None and len(x_values) <= 1024:
        payload = dict(payload, input_u32=list(x_values))
    (fail_dir / "reproducer.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return str(fail_dir.relative_to(out_dir))


@dataclass
class QualificationConfig:
    bundle_dir: Path
    out_dir: Path
    device_id: int = 0
    block_x: int = 128
    bringup_grid_x: int = 2
    scale_elements: Tuple[int, ...] = tuple(DEFAULT_SCALE_ELEMENTS)
    warmup_launches: int = 10
    timing_batches: int = 21
    small_launches_per_batch: int = 100
    large_launches_per_batch: int = 20
    lifecycle_cycles: int = 5
    skip_timing: bool = False
    allow_arch: Optional[str] = None
    require_sramecc: bool = True
    require_clang_controls: bool = True
    require_hip_refs: bool = True
    use_load_data: bool = False


def detect_bundle_block_x(bundle_dir: Path) -> Optional[int]:
    """Reads the compiled `block_x` from `bundle_manifest.json` or `native/native_manifest*.json`."""
    bm = bundle_dir / "bundle_manifest.json"
    if bm.exists():
        try:
            data = json.loads(bm.read_text(encoding="utf-8"))
            if isinstance(data.get("block_x"), int):
                return int(data["block_x"])
        except (OSError, ValueError):
            return None
    native_dir = bundle_dir / "native"
    if native_dir.is_dir():
        manifests = sorted(native_dir.glob("native_manifest*.json"))
        if len(manifests) == 1:
            try:
                data = json.loads(manifests[0].read_text(encoding="utf-8"))
                if isinstance(data.get("block_x"), int):
                    return int(data["block_x"])
            except (OSError, ValueError):
                return None
    return None


def bundle_arch(bundle_dir: Path) -> str:
    """Read the compiler target. Validation rejects missing or conflicting target IDs."""
    path = bundle_dir / "bundle_manifest.json"
    if not path.exists():
        path = next((bundle_dir / "native").glob("native_manifest*.json"), path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for arch in CDNA_MACH:
            if isinstance(data, dict) and data.get("target_id") == target_id(arch):
                return arch
    except (OSError, ValueError):
        pass
    return "gfx942"  # Legacy default for error reports only.


def _validate_hsaco_geometry(path: Path, expected_block_x: int, label: str, arch: str) -> Optional[str]:
    """Cross-checks AMDHSA V5 `.reqd_workgroup_size` metadata inside a real HSACO ELF if present."""
    meta = extract_hsaco_kernel_metadata(path, "kir_main", arch=arch)
    if meta is None:
        return f"{label} {path.name} missing or incompatible {arch}:sramecc+ wave64 ELF metadata"
    reqd = meta.get(".reqd_workgroup_size")
    if isinstance(reqd, list) and len(reqd) == 3:
        if reqd != [expected_block_x, 1, 1]:
            return (
                f"{label} `{path.name}` ELF .reqd_workgroup_size={reqd} "
                f"does not match requested block_x={expected_block_x}"
            )
    max_flat = meta.get(".max_flat_workgroup_size")
    if isinstance(max_flat, int) and max_flat > 0 and expected_block_x > max_flat:
        return (
            f"{label} `{path.name}` ELF .max_flat_workgroup_size={max_flat} "
            f"< requested block_x={expected_block_x}"
        )
    return None


def _validate_and_resolve_bundle(
    bundle_dir: Path,
    requested_block_x: int,
    arch: str,
) -> Tuple[List[str], Dict[str, Path], Dict[str, Path]]:
    """Fail-closed validation of bundle manifest, SHA-256 digests, and compiled `block_x`."""
    issues: List[str] = []
    native_map: Dict[str, Path] = {}
    ctrl_map: Dict[str, Path] = {}

    if requested_block_x <= 0 or requested_block_x % 64 != 0:
        issues.append(f"invalid requested block_x={requested_block_x} (must be positive multiple of 64)")
        return issues, native_map, ctrl_map

    native_dir = bundle_dir / "native"
    controls_dir = bundle_dir / "controls"
    bm_path = bundle_dir / "bundle_manifest.json"
    nm_candidates = sorted(native_dir.glob("native_manifest*.json")) if native_dir.is_dir() else []

    if not bm_path.exists() and not nm_candidates:
        issues.append(
            "bundle is missing `bundle_manifest.json` and `native/native_manifest*.json`; "
            "refusing to launch without verified compiled block_x metadata"
        )
        return issues, native_map, ctrl_map

    bm_data: Optional[Dict[str, Any]] = None
    if bm_path.exists():
        try:
            bm_data = json.loads(bm_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            issues.append(f"failed to parse `bundle_manifest.json`: {exc}")
            return issues, native_map, ctrl_map
        if not isinstance(bm_data, dict) or bm_data.get("target_id") != target_id(arch):
            return [f"bundle target_id does not match {target_id(arch)}"], native_map, ctrl_map
        compiled_bx = bm_data.get("block_x")
        if not isinstance(compiled_bx, int) or compiled_bx <= 0:
            issues.append("`bundle_manifest.json` is missing valid integer `block_x`")
        elif compiled_bx != requested_block_x:
            issues.append(
                f"requested block_x={requested_block_x} does not match `bundle_manifest.json` "
                f"compiled block_x={compiled_bx}"
            )
        files_sha = bm_data.get("files_sha256")
        if isinstance(files_sha, dict):
            for rel, expected_sha in sorted(files_sha.items()):
                p = bundle_dir / rel
                if not p.exists():
                    issues.append(f"bundle manifest file missing: `{rel}`")
                elif sha256_file(p) != expected_sha:
                    issues.append(f"bundle manifest SHA-256 mismatch for `{rel}`")

    # Validate native_manifest*.json if present.
    nm_path: Optional[Path] = None
    if bm_data and isinstance(bm_data.get("native_manifest"), str):
        nm_path = bundle_dir / bm_data["native_manifest"]
        if not nm_path.exists():
            issues.append(f"declared native manifest missing: `{bm_data['native_manifest']}`")
            nm_path = None
    elif (native_dir / native_manifest_filename(requested_block_x)).exists():
        nm_path = native_dir / native_manifest_filename(requested_block_x)
    elif len(nm_candidates) == 1:
        nm_path = nm_candidates[0]
    elif len(nm_candidates) > 1:
        issues.append(
            f"ambiguous native manifests in `{native_dir}` without matching `{native_manifest_filename(requested_block_x)}`"
        )

    nm_files: Dict[str, Path] = {}
    if nm_path is not None:
        try:
            nm_data = json.loads(nm_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            issues.append(f"failed to parse `{nm_path.name}`: {exc}")
            nm_data = None
        if isinstance(nm_data, dict):
            if nm_data.get("target_id") != target_id(arch):
                issues.append(f"{nm_path.name} target_id mismatch for {arch}")
            nm_bx = nm_data.get("block_x")
            if not isinstance(nm_bx, int) or nm_bx != requested_block_x:
                issues.append(
                    f"requested block_x={requested_block_x} does not match `{nm_path.name}` "
                    f"compiled block_x={nm_bx}"
                )
            for k in nm_data.get("kernels", []):
                if not isinstance(k, dict):
                    continue
                if k.get("target_id") != target_id(arch):
                    issues.append(f"{nm_path.name} kernel target_id mismatch for {arch}")
                kbx = k.get("block_x")
                if kbx != requested_block_x:
                    issues.append(
                        f"`{nm_path.name}` kernel `{k.get('kind')}` compiled for block_x={kbx} "
                        f"!= requested block_x={requested_block_x}"
                    )
                if isinstance(k.get("kind"), str) and isinstance(k.get("file"), str):
                    nm_files[k["kind"]] = native_dir / k["file"]

    if issues:
        return issues, native_map, ctrl_map

    # Resolve native & control artifact paths using manifest maps first, then canonical block_x filename.
    bm_native = bm_data.get("native_kernels") if isinstance(bm_data, dict) else None
    bm_ctrl = bm_data.get("control_kernels") if isinstance(bm_data, dict) else None

    for kind, _default_fname, _, _ in KERNEL_ORDER:
        expected_fname = hsaco_filename(kind, requested_block_x, arch)
        if isinstance(bm_native, dict) and isinstance(bm_native.get(kind), str):
            p = bundle_dir / bm_native[kind]
        elif kind in nm_files:
            p = nm_files[kind]
        else:
            p = native_dir / expected_fname
        if p.exists():
            native_map[kind] = p
            geo_err = _validate_hsaco_geometry(p, requested_block_x, f"native/{kind}", arch)
            if geo_err:
                issues.append(geo_err)

        if isinstance(bm_ctrl, dict) and isinstance(bm_ctrl.get(kind), str):
            cp = bundle_dir / bm_ctrl[kind]
        else:
            cp = controls_dir / expected_fname
        if cp.exists():
            ctrl_map[kind] = cp
            geo_err = _validate_hsaco_geometry(cp, requested_block_x, f"clang_control/{kind}", arch)
            if geo_err:
                issues.append(geo_err)

    return issues, native_map, ctrl_map


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    dev = report.get("device") or {}
    counts = report["summary"]["counts"]
    status = report["summary"]["overall_status"]

    arch = report["config"]["arch"]
    lines.append(f"# AMD08 — {DEVICE_NAMES[arch]} (`{arch}`) Hardware Qualification Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **Overall status:** **{status}**")
    lines.append(
        f"- **Counts:** `{counts['passed']}` passed, `{counts['failed']}` failed, "
        f"`{counts['rejected']}` rejected, `{counts['skipped']}` skipped"
    )
    lines.append(f"- **Device:** `{dev.get('name', 'unknown')}` (`{dev.get('gcn_arch_name', 'unknown')}`)")
    lines.append(
        f"- **ROCm / HIP / Kernel:** ROCm `{dev.get('rocm_version', 'unknown')}` · "
        f"HIP runtime `{dev.get('hip_runtime_version', 0)}` · driver `{dev.get('hip_driver_version', 0)}` · "
        f"kernel `{dev.get('kernel_release', '')}`"
    )
    lines.append(
        f"- **Geometry:** warpSize `{dev.get('warp_size', 0)}` · CUs `{dev.get('multi_processor_count', 0)}` · "
        f"maxThreadsPerBlock `{dev.get('max_threads_per_block', 0)}` · ECC `{dev.get('ecc_enabled', False)}`"
    )
    lines.append("")

    if report.get("compatibility_issues"):
        lines.append("## Compatibility / Bundle Validation Issues")
        lines.append("")
        for issue in report["compatibility_issues"]:
            lines.append(f"- {issue}")
        lines.append("")

    gaps = report["summary"].get("qualification_gaps") or []
    if gaps:
        lines.append("## Qualification Gaps")
        lines.append("")
        for gap in gaps:
            lines.append(f"- {gap}")
        lines.append("")

    lines.append("## 1. Native Bring-Up & Guarded Correctness Matrix")
    lines.append("")
    lines.append("| Impl | Kernel | Logical W | Patterns Passed | Lifecycle (load/unload) | Guards | Input Intact | Status |")
    lines.append("|---|---|---:|---:|---|---|---|---|")
    for row in report.get("bringup_summary", []):
        lines.append(
            f"| `{row['impl']}` | `{row['kind']}` | {row['logical_width']} | "
            f"{row['patterns_passed']}/{row['patterns_total']} | {row['lifecycle']} | "
            f"{'PASS' if row['guards_ok'] else 'FAIL'} | "
            f"{'PASS' if row['input_preserved'] else 'FAIL'} | **{row['status']}** |"
        )
    lines.append("")

    bench_rows = report.get("benchmarks", [])
    if bench_rows:
        lines.append("## 2. Steady-State Throughput & Speedup Ratios")
        lines.append("")
        lines.append(
            "| Elements (`N`) | Kernel | Logical W | Impl | GPU Median (us) | GPU p95 (us) | Host Median (us) | Effective GB/s |"
        )
        lines.append("|---:|---|---:|---|---:|---:|---:|---:|")
        for b in bench_rows:
            t = b["timing"]
            gb_s = f"{t['effective_gb_s']:.2f}" if t.get("effective_gb_s") is not None else "—"
            lines.append(
                f"| {b['elements']:,} | `{b['kind']}` | {b['logical_width']} | `{b['impl']}` | "
                f"{t['gpu_median_us']:.3f} | {t['gpu_p95_us']:.3f} | {t['host_wall_median_us']:.3f} | {gb_s} |"
            )
        lines.append("")

    ratios = report.get("ratios", [])
    if ratios:
        lines.append("## 3. Same-Width Schedule & Baseline Speedup Ratios (> 1.0x favors right/native)")
        lines.append("")
        lines.append("| Elements (`N`) | Comparison | Logical W | Baseline (us) | Candidate (us) | Speedup Ratio |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for r in ratios:
            lines.append(
                f"| {r['elements']:,} | {r['label']} | {r['logical_width']} | "
                f"{r['baseline_us']:.3f} | {r['candidate_us']:.3f} | **{r['ratio']:.2f}x** |"
            )
        lines.append("")

    failures = [c for c in report.get("cases", []) if c["status"] != "passed"]
    if failures:
        lines.append("## 4. Failures / Rejections / Skips")
        lines.append("")
        for f in failures:
            lines.append(
                f"- `{f['case_id']}` (`{f['status']}` at `{f.get('failed_stage')}`): {f.get('error')}"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def compute_ratios(benchmarks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Computes equal-work speedup ratios (baseline_us / candidate_us) without pooling widths."""
    idx: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    for row in benchmarks:
        idx[(row["elements"], row["kind"], row["impl"])] = row

    ratios: List[Dict[str, Any]] = []
    sizes = sorted({r["elements"] for r in benchmarks})
    for n in sizes:
        # 1. Native ReadLane vs Native Butterfly (same logical width ONLY!).
        for logical_w, rl_kind, bf_kind in [
            (32, "sum_l32_readlane", "sum_l32_butterfly"),
            (64, "sum_n64_readlane", "sum_n64_butterfly"),
        ]:
            rl = idx.get((n, rl_kind, "native"))
            bf = idx.get((n, bf_kind, "native"))
            if rl and bf and bf["timing"]["gpu_median_us"] > 0:
                ratios.append(
                    {
                        "elements": n,
                        "logical_width": logical_w,
                        "label": "native ReadLane / native Butterfly",
                        "baseline_us": rl["timing"]["gpu_median_us"],
                        "candidate_us": bf["timing"]["gpu_median_us"],
                        "ratio": round(
                            rl["timing"]["gpu_median_us"] / bf["timing"]["gpu_median_us"], 3
                        ),
                    }
                )
        # 2. Clang control / HIP reference vs Native (same kernel kind & logical width).
        for kind, _, logical_w, _ in KERNEL_ORDER:
            if kind == "exit":
                continue
            nat = idx.get((n, kind, "native"))
            if not nat or nat["timing"]["gpu_median_us"] <= 0:
                continue
            for ref_impl, ref_label in [("clang_control", "Clang control"), ("hip_ref", "HIP ref")]:
                ref = idx.get((n, kind, ref_impl))
                if ref:
                    ratios.append(
                        {
                            "elements": n,
                            "logical_width": logical_w,
                            "label": f"{ref_label} / native (`{kind}`)",
                            "baseline_us": ref["timing"]["gpu_median_us"],
                            "candidate_us": nat["timing"]["gpu_median_us"],
                            "ratio": round(
                                ref["timing"]["gpu_median_us"] / nat["timing"]["gpu_median_us"], 3
                            ),
                        }
                    )
    return ratios


def run_qualification(
    cfg: QualificationConfig,
    backend: HipBackend,
    *,
    hip_ref_paths: Optional[Dict[str, Path]] = None,
    host_notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Executes the full AMD08 CDNA qualification and benchmark campaign."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    arch = bundle_arch(cfg.bundle_dir)
    hip_ref_map = dict(hip_ref_paths or {})
    if not hip_ref_map and (cfg.bundle_dir / "hip_ref").is_dir():
        for kind, _default_fname, _, _ in KERNEL_ORDER:
            p = cfg.bundle_dir / "hip_ref" / hsaco_filename(kind, cfg.block_x, arch)
            if p.exists():
                hip_ref_map[kind] = p

    report: Dict[str, Any] = {
        "schema_version": 1,
        "milestone": "AMD08",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "arch": arch,
            "device_id": cfg.device_id,
            "block_x": cfg.block_x,
            "bringup_grid_x": cfg.bringup_grid_x,
            "scale_elements": list(cfg.scale_elements),
            "skip_timing": cfg.skip_timing,
            "require_sramecc": cfg.require_sramecc,
            "require_clang_controls": cfg.require_clang_controls,
            "require_hip_refs": cfg.require_hip_refs,
            "use_load_data": cfg.use_load_data,
        },
        "host_notes": list(host_notes or []),
        "device": None,
        "compatibility_issues": [],
        "bringup_summary": [],
        "cases": [],
        "benchmarks": [],
        "ratios": [],
        "summary": {
            "overall_status": "PENDING",
            "counts": {"passed": 0, "failed": 0, "rejected": 0, "skipped": 0},
            "implementations_passed": {},
            "qualification_gaps": [],
        },
    }

    # 0. Fail-closed bundle manifest, SHA-256, and compiled block_x validation BEFORE any GPU call.
    bundle_issues, native_map, ctrl_map = _validate_and_resolve_bundle(cfg.bundle_dir, cfg.block_x, arch)
    if cfg.allow_arch and cfg.allow_arch != arch:
        bundle_issues.append(f"requested target {cfg.allow_arch} conflicts with {arch} bundle")
    for kind, p in sorted(hip_ref_map.items()):
        geo_err = _validate_hsaco_geometry(p, cfg.block_x, f"hip_ref/{kind}", arch)
        if geo_err:
            bundle_issues.append(geo_err)
    if bundle_issues:
        report["compatibility_issues"] = bundle_issues
        report["summary"]["overall_status"] = "REJECTED_BUNDLE_MISMATCH"
        report["summary"]["counts"]["rejected"] = len(KERNEL_ORDER)
        report["summary"]["qualification_gaps"] = list(bundle_issues)
        _write_reports(cfg.out_dir, report)
        return report

    # 1. Discover device and run strict fail-closed compatibility validation.
    try:
        backend.init()
        dev = backend.discover_device(cfg.device_id)
        backend.set_device(cfg.device_id)
        report["device"] = dev.to_dict()
    except Exception as exc:  # noqa: BLE001
        report["compatibility_issues"].append(f"device discovery failed: {exc}")
        report["summary"]["overall_status"] = "HARDWARE_UNAVAILABLE"
        report["summary"]["counts"]["skipped"] = len(KERNEL_ORDER)
        _write_reports(cfg.out_dir, report)
        return report

    required_arch = arch
    compat_issues = validate_mi300x_compatibility(
        dev,
        required_arch=required_arch,
        required_wave=64,
        min_max_threads=cfg.block_x,
        require_sramecc=cfg.require_sramecc,
    )
    if compat_issues:
        report["compatibility_issues"] = compat_issues
        report["summary"]["overall_status"] = "REJECTED_INCOMPATIBLE_DEVICE"
        report["summary"]["counts"]["rejected"] = len(KERNEL_ORDER)
        report["summary"]["qualification_gaps"] = list(compat_issues)
        _write_reports(cfg.out_dir, report)
        return report

    # Collect implementations (never substitute Clang/HIP for native; always evaluate required refs).
    impl_dirs: List[Tuple[str, Dict[str, Path]]] = [("native", native_map)]
    if ctrl_map or cfg.require_clang_controls:
        impl_dirs.append(("clang_control", ctrl_map))
    if hip_ref_map or cfg.require_hip_refs:
        impl_dirs.append(("hip_ref", hip_ref_map))

    # 2. Bring-up & guarded correctness across all 6 kernels and all 7 input patterns.
    patterns = build_qualification_patterns(cfg.bringup_grid_x, cfg.block_x)
    counts = report["summary"]["counts"]
    passed_kernels: Dict[Tuple[str, str], Path] = {}

    for impl_name, kmap in impl_dirs:
        for kind, _default_fname, logical_w, _desc in KERNEL_ORDER:
            expected_fname = hsaco_filename(kind, cfg.block_x, arch)
            hsaco_path = kmap.get(kind)
            if hsaco_path is None or not hsaco_path.exists():
                counts["skipped"] += 1
                report["cases"].append(
                    {
                        "case_id": f"{impl_name}_{kind}_missing",
                        "impl": impl_name,
                        "kind": kind,
                        "logical_width": logical_w,
                        "status": "skipped",
                        "last_ok_stage": "none",
                        "failed_stage": "hsaco",
                        "error": f"artifact `{expected_fname}` not present in `{impl_name}`",
                    }
                )
                report["bringup_summary"].append(
                    {
                        "impl": impl_name,
                        "kind": kind,
                        "logical_width": logical_w,
                        "patterns_passed": 0,
                        "patterns_total": 3 if kind == "exit" else len(patterns),
                        "lifecycle": "MISSING",
                        "guards_ok": False,
                        "input_preserved": False,
                        "status": "MISSING",
                    }
                )
                continue

            # Lifecycle test: repeated load/unload cycles.
            lifecycle_status = "PASS"
            try:
                lc = run_load_unload_lifecycle(
                    backend, hsaco_path, "kir_main", cycles=cfg.lifecycle_cycles
                )
                lifecycle_label = f"{lc['cycles']}x ({lc['cold_load_ms']:.2f}ms)"
            except Exception as exc:  # noqa: BLE001
                lifecycle_status = "FAIL"
                lifecycle_label = f"FAIL: {exc}"
                counts["failed"] += 1
                report["cases"].append(
                    {
                        "case_id": f"{impl_name}_{kind}_lifecycle",
                        "impl": impl_name,
                        "kind": kind,
                        "logical_width": logical_w,
                        "status": "failed",
                        "last_ok_stage": "hsaco",
                        "failed_stage": "load",
                        "error": str(exc),
                    }
                )

            if kind == "exit":
                # Test minimal exit across multiple grid sizes (1, 2, 16).
                pat_passed = 0
                pat_total = 3
                all_guards = True
                all_input = True
                for gx in (1, 2, 16):
                    cid = f"{impl_name}_{kind}_g{gx}"
                    res = run_guarded_kernel(
                        backend,
                        cfg.device_id,
                        hsaco_path,
                        "kir_main",
                        gx,
                        cfg.block_x,
                        None,
                        None,
                        do_timing=False,
                        use_load_data=cfg.use_load_data,
                    )
                    rec = _case_record(cid, impl_name, kind, logical_w, gx, cfg.block_x, "none", hsaco_path, res)
                    if res.ok:
                        pat_passed += 1
                        counts["passed"] += 1
                    else:
                        counts["failed"] += 1
                        rec["reproducer"] = save_failure_reproducer(cfg.out_dir, cid, hsaco_path, rec)
                    report["cases"].append(rec)
                ok_all = (pat_passed == pat_total) and (lifecycle_status == "PASS")
                if ok_all:
                    passed_kernels[(impl_name, kind)] = hsaco_path
                report["bringup_summary"].append(
                    {
                        "impl": impl_name,
                        "kind": kind,
                        "logical_width": logical_w,
                        "patterns_passed": pat_passed,
                        "patterns_total": pat_total,
                        "lifecycle": lifecycle_label,
                        "guards_ok": all_guards,
                        "input_preserved": all_input,
                        "status": "PASS" if ok_all else "FAIL",
                    }
                )
                continue

            pat_passed = 0
            all_guards = True
            all_input = True
            for pat_name, x_vals in patterns:
                exp_vals = expected_for_kind(kind, logical_w, x_vals)
                cid = f"{impl_name}_{kind}_{pat_name}"
                res = run_guarded_kernel(
                    backend,
                    cfg.device_id,
                    hsaco_path,
                    "kir_main",
                    cfg.bringup_grid_x,
                    cfg.block_x,
                    pack_u32(x_vals),
                    pack_u32(exp_vals),
                    do_timing=False,
                    use_load_data=cfg.use_load_data,
                )
                rec = _case_record(
                    cid,
                    impl_name,
                    kind,
                    logical_w,
                    cfg.bringup_grid_x,
                    cfg.block_x,
                    pat_name,
                    hsaco_path,
                    res,
                )
                all_guards = all_guards and res.guards_ok
                all_input = all_input and res.input_preserved
                if res.ok:
                    pat_passed += 1
                    counts["passed"] += 1
                else:
                    counts["failed"] += 1
                    rec["reproducer"] = save_failure_reproducer(
                        cfg.out_dir, cid, hsaco_path, rec, x_vals
                    )
                report["cases"].append(rec)

            ok_all = (pat_passed == len(patterns)) and (lifecycle_status == "PASS")
            if ok_all:
                passed_kernels[(impl_name, kind)] = hsaco_path
            report["bringup_summary"].append(
                {
                    "impl": impl_name,
                    "kind": kind,
                    "logical_width": logical_w,
                    "patterns_passed": pat_passed,
                    "patterns_total": len(patterns),
                    "lifecycle": lifecycle_label,
                    "guards_ok": all_guards,
                    "input_preserved": all_input,
                    "status": "PASS" if ok_all else "FAIL",
                }
            )

    # 3. Scale sweep & steady-state timing ONLY for kernels that passed 100% of bring-up checks.
    valid_scales: List[int] = []
    invalid_scales: List[int] = []
    if not cfg.skip_timing:
        for n_elems in cfg.scale_elements:
            if n_elems > 0 and n_elems % cfg.block_x == 0:
                valid_scales.append(n_elems)
            else:
                invalid_scales.append(n_elems)
        impl_names = [name for name, _ in impl_dirs]
        for size_idx, n_elems in enumerate(valid_scales):
            grid_x = n_elems // cfg.block_x
            # Deterministic fast pattern for large sizes; W05 wraparound for 256.
            if n_elems == 256:
                x_vals = [0xFFFF_FFFF if (i % 32 == 0) else (i + 1) for i in range(n_elems)]
            else:
                x_vals = [((i * 2654435761) ^ (i >> 3)) & 0xFFFF_FFFF for i in range(n_elems)]
            x_bytes = pack_u32(x_vals)
            launches = (
                cfg.small_launches_per_batch if n_elems <= 16_384 else cfg.large_launches_per_batch
            )
            # Rotate implementation order per size to minimize thermal/cache bias.
            rotated_impls = impl_names[size_idx % len(impl_names) :] + impl_names[: size_idx % len(impl_names)]

            for kind, _, logical_w, _ in KERNEL_ORDER:
                if kind == "exit":
                    continue
                exp_bytes = pack_u32(expected_for_kind(kind, logical_w, x_vals))
                for impl_name in rotated_impls:
                    hsaco_path = passed_kernels.get((impl_name, kind))
                    if hsaco_path is None:
                        continue
                    cid = f"bench_{impl_name}_{kind}_n{n_elems}"
                    res = run_guarded_kernel(
                        backend,
                        cfg.device_id,
                        hsaco_path,
                        "kir_main",
                        grid_x,
                        cfg.block_x,
                        x_bytes,
                        exp_bytes,
                        do_timing=True,
                        warmup_launches=cfg.warmup_launches,
                        timing_batches=cfg.timing_batches,
                        launches_per_batch=launches,
                        use_load_data=cfg.use_load_data,
                    )
                    rec = _case_record(
                        cid,
                        impl_name,
                        kind,
                        logical_w,
                        grid_x,
                        cfg.block_x,
                        f"scale_{n_elems}",
                        hsaco_path,
                        res,
                    )
                    if res.ok and res.timing is not None:
                        counts["passed"] += 1
                        report["benchmarks"].append(
                            {
                                "elements": n_elems,
                                "grid_x": grid_x,
                                "block_x": cfg.block_x,
                                "impl": impl_name,
                                "kind": kind,
                                "logical_width": logical_w,
                                "timing": res.timing.to_dict(),
                            }
                        )
                    else:
                        counts["failed"] += 1
                        rec["reproducer"] = save_failure_reproducer(
                            cfg.out_dir, cid, hsaco_path, rec, x_vals if n_elems <= 1024 else None
                        )
                    report["cases"].append(rec)

        report["ratios"] = compute_ratios(report["benchmarks"])

    # 4. Strict fail-closed qualification verdict (AMD-R17).
    def _passed_count(impl: str) -> int:
        return sum(
            1
            for row in report["bringup_summary"]
            if row["impl"] == impl and row["status"] == "PASS"
        )

    native_cnt = _passed_count("native")
    clang_cnt = _passed_count("clang_control")
    hip_cnt = _passed_count("hip_ref")
    expected_per_impl = len(KERNEL_ORDER)

    required_impls = ["native"]
    if cfg.require_clang_controls:
        required_impls.append("clang_control")
    if cfg.require_hip_refs:
        required_impls.append("hip_ref")

    report["summary"]["implementations_passed"] = {
        "native": native_cnt,
        "clang_control": clang_cnt,
        "hip_ref": hip_cnt,
        "total_passed": native_cnt + clang_cnt + hip_cnt,
        "total_expected_full": expected_per_impl * 3,
    }

    gaps: List[str] = []
    if native_cnt != expected_per_impl:
        gaps.append(f"native kernels incomplete: {native_cnt}/{expected_per_impl} passed")
    if cfg.require_clang_controls and clang_cnt != expected_per_impl:
        gaps.append(f"clang_control reference incomplete: {clang_cnt}/{expected_per_impl} passed")
    if cfg.require_hip_refs and hip_cnt != expected_per_impl:
        gaps.append(f"hip_ref reference incomplete: {hip_cnt}/{expected_per_impl} passed")
    if counts["failed"] > 0:
        gaps.append(f"{counts['failed']} qualification/benchmark case(s) failed")
    if counts["skipped"] > 0:
        gaps.append(f"{counts['skipped']} expected artifact(s) missing/skipped")

    if not cfg.skip_timing:
        if invalid_scales:
            gaps.append(
                f"scale_elements contains sizes not divisible by block_x={cfg.block_x}: {invalid_scales}"
            )
        if not valid_scales:
            gaps.append("timing enabled but zero valid scale_elements configured")
        non_exit_kernels = len(KERNEL_ORDER) - 1
        expected_bench_rows = len(valid_scales) * non_exit_kernels * len(required_impls)
        if len(report["benchmarks"]) == 0:
            gaps.append("timing enabled but zero benchmark samples were collected")
        elif len(report["benchmarks"]) < expected_bench_rows:
            gaps.append(
                f"incomplete benchmark coverage: collected {len(report['benchmarks'])}/{expected_bench_rows} rows"
            )
        if len(report["ratios"]) == 0:
            gaps.append("timing enabled but zero speedup ratios were computed")

    all_three_impls_passed = (
        native_cnt == expected_per_impl
        and clang_cnt == expected_per_impl
        and hip_cnt == expected_per_impl
    )

    report["summary"]["qualification_gaps"] = gaps
    if gaps:
        report["summary"]["overall_status"] = "FAILED"
    elif cfg.skip_timing:
        if all_three_impls_passed:
            report["summary"]["overall_status"] = "CORRECTNESS_ONLY_PASS"
        else:
            report["summary"]["overall_status"] = "PARTIAL_PASS_UNQUALIFIED"
    elif all_three_impls_passed:
        report["summary"]["overall_status"] = "QUALIFIED_PASS"
    else:
        report["summary"]["overall_status"] = "PARTIAL_PASS_UNQUALIFIED"

    _write_reports(cfg.out_dir, report)
    return report


def _case_record(
    case_id: str,
    impl: str,
    kind: str,
    logical_w: int,
    grid_x: int,
    block_x: int,
    pattern: str,
    hsaco_path: Path,
    res: GuardedRunResult,
) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "impl": impl,
        "kind": kind,
        "logical_width": logical_w,
        "grid_x": grid_x,
        "block_x": block_x,
        "pattern": pattern,
        "hsaco": hsaco_path.name,
        "hsaco_sha256": sha256_file(hsaco_path),
        "status": "passed" if res.ok else "failed",
        "last_ok_stage": res.last_ok_stage,
        "failed_stage": res.failed_stage,
        "error": res.error,
        "guards_ok": res.guards_ok,
        "input_preserved": res.input_preserved,
        "first_mismatch": res.first_mismatch,
        "func_attrs": res.func_attrs.to_dict() if res.func_attrs else None,
        "timing": res.timing.to_dict() if res.timing else None,
        "load_time_ms": res.load_time_ms,
        "cleanup_errors": res.cleanup_errors,
    }


def _write_reports(out_dir: Path, report: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = DEVICE_NAMES[report["config"]["arch"]].lower()
    (out_dir / f"{device}_qualification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / f"{device}_qualification.md").write_text(
        render_markdown_report(report), encoding="utf-8"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Bundle directory containing native/ (and controls/, hip_ref/)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON/Markdown reports and reproducers")
    parser.add_argument("--device", type=int, default=0, help="HIP device index (default: 0)")
    parser.add_argument(
        "--block-x",
        type=int,
        default=None,
        help="Workgroup size (defaults to bundle_manifest.json block_x; mismatch is rejected)",
    )
    parser.add_argument("--scale", type=str, default="256,16384,1048576,16777216", help="Comma-separated element counts for scale/timing sweep")
    parser.add_argument("--skip-timing", action="store_true", help="Run guarded correctness matrix only (reports CORRECTNESS_ONLY_PASS, never QUALIFIED_PASS)")
    parser.add_argument("--no-compile-host", action="store_true", help="Skip on-host hipcc compilation of hip_probe and hip_ref_kernels.hip")
    parser.add_argument("--allow-arch", type=str, default=None, choices=tuple(CDNA_MACH), help="Require a matching compiled target")
    parser.add_argument("--allow-no-sramecc", action="store_true", help="Do not fail if device lacks confirmed sramecc+")
    parser.add_argument(
        "--allow-missing-refs",
        action="store_true",
        help="Debug mode: allow missing Clang/HIP reference implementations (never reports QUALIFIED_PASS)",
    )
    parser.add_argument("--load-data", action="store_true", help="Load HSACOs via hipModuleLoadData instead of hipModuleLoad")
    args = parser.parse_args(argv)

    detected_bx = detect_bundle_block_x(args.bundle)
    resolved_bx = args.block_x if args.block_x is not None else (detected_bx or 128)
    scale_elems = tuple(int(tok.strip()) for tok in args.scale.split(",") if tok.strip())
    work_dir = args.out / "_host_build"
    probe_bin: Optional[Path] = None
    hip_ref_paths: Dict[str, Path] = {}
    host_notes: List[str] = []

    # Only build on-host helpers when bundle geometry matches (avoid wasting hipcc compile on mismatch).
    arch = bundle_arch(args.bundle)
    bundle_precheck, _, _ = _validate_and_resolve_bundle(args.bundle, resolved_bx, arch)
    if args.allow_arch and args.allow_arch != arch:
        bundle_precheck.append(f"requested target {args.allow_arch} conflicts with {arch} bundle")
    if not args.no_compile_host and not bundle_precheck:
        arch_target = arch + ":sramecc+"
        probe_bin, hip_ref_paths, host_notes = compile_host_helpers(
            args.bundle, work_dir, arch_target, block_x=resolved_bx
        )

    cfg = QualificationConfig(
        bundle_dir=args.bundle,
        out_dir=args.out,
        device_id=args.device,
        block_x=resolved_bx,
        scale_elements=scale_elems,
        skip_timing=args.skip_timing,
        allow_arch=args.allow_arch,
        require_sramecc=not args.allow_no_sramecc,
        require_clang_controls=not args.allow_missing_refs,
        require_hip_refs=not args.allow_missing_refs,
        use_load_data=args.load_data,
    )

    if bundle_precheck:
        fail_report: Dict[str, Any] = {
            "schema_version": 1,
            "milestone": "AMD08",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config": {"arch": arch, "device_id": cfg.device_id, "block_x": cfg.block_x},
            "host_notes": host_notes,
            "device": None,
            "compatibility_issues": bundle_precheck,
            "bringup_summary": [],
            "cases": [],
            "benchmarks": [],
            "ratios": [],
            "summary": {
                "overall_status": "REJECTED_BUNDLE_MISMATCH",
                "counts": {"passed": 0, "failed": 0, "rejected": len(KERNEL_ORDER), "skipped": 0},
                "qualification_gaps": bundle_precheck,
            },
        }
        _write_reports(cfg.out_dir, fail_report)
        print("REJECTED_BUNDLE_MISMATCH: " + "; ".join(bundle_precheck), file=sys.stderr)
        return 1

    try:
        backend = CtypesHipBackend(probe_bin=probe_bin)
    except HipRuntimeError as exc:
        fail_report = {
            "schema_version": 1,
            "milestone": "AMD08",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config": {"arch": arch, "device_id": cfg.device_id, "block_x": cfg.block_x},
            "host_notes": host_notes,
            "device": None,
            "compatibility_issues": [str(exc)],
            "bringup_summary": [],
            "cases": [],
            "benchmarks": [],
            "ratios": [],
            "summary": {
                "overall_status": "HARDWARE_UNAVAILABLE",
                "counts": {"passed": 0, "failed": 0, "rejected": 0, "skipped": len(KERNEL_ORDER)},
                "qualification_gaps": [str(exc)],
            },
        }
        _write_reports(cfg.out_dir, fail_report)
        print(f"HARDWARE_UNAVAILABLE: {exc}", file=sys.stderr)
        return 2

    report = run_qualification(cfg, backend, hip_ref_paths=hip_ref_paths, host_notes=host_notes)
    status = report["summary"]["overall_status"]
    counts = report["summary"]["counts"]
    print(
        f"AMD08 {status}: passed={counts['passed']} failed={counts['failed']} "
        f"rejected={counts['rejected']} skipped={counts['skipped']} "
        f"(report: {args.out / (DEVICE_NAMES[arch].lower() + '_qualification.md')})"
    )
    if status == "QUALIFIED_PASS":
        return 0
    if args.skip_timing and status == "CORRECTNESS_ONLY_PASS":
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
