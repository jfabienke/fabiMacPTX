#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline unit tests for the AMD08 MI300X qualification, guarded HIP runtime, and RunPod packager."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import deploy_runpod  # noqa: E402
import hip_runtime  # noqa: E402
import qualify_mi300x  # noqa: E402
from hip_runtime import (  # noqa: E402
    GUARD_BYTES,
    DeviceInfo,
    FuncAttributes,
    HipRuntimeError,
    parse_rocminfo_gpu,
    run_guarded_kernel,
    validate_mi300x_compatibility,
)
from qualify_mi300x import (  # noqa: E402
    KERNEL_ORDER,
    QualificationConfig,
    expected_for_kind,
    host_subgroup_sum_u32,
    pack_u32,
    run_qualification,
)


def make_mi300x_device(**overrides: object) -> DeviceInfo:
    base = dict(
        device_id=0,
        device_count=1,
        name="AMD Instinct MI300X",
        gcn_arch_name="gfx942:sramecc+:xnack-",
        pci_bus_id="0000:44:00.0",
        warp_size=64,
        max_threads_per_block=1024,
        shared_mem_per_block=65536,
        multi_processor_count=304,
        total_global_mem=192 * 1024**3,
        ecc_enabled=True,
        hip_runtime_version=60342131,
        hip_driver_version=60342131,
        rocm_version="6.3.0",
        kernel_release="6.8.0",
        amdgpu_driver_version="6.10.5",
        probe_source="mock",
    )
    base.update(overrides)
    return DeviceInfo(**base)  # type: ignore[arg-type]


class MockHipBackend:
    """Deterministic in-memory HIP driver emulator with fault-injection hooks."""

    def __init__(self, device: DeviceInfo, fault: Optional[str] = None) -> None:
        self.device = device
        self.fault = fault
        self._next_handle = 100
        self._next_ptr = 0x1_0000_0000
        self.modules: Dict[int, str] = {}
        self.functions: Dict[int, str] = {}
        self.streams: set[int] = set()
        self.events: Dict[int, int] = {}
        self.allocs: Dict[int, bytearray] = {}
        self.launch_count = 0
        self.max_threads_override: Optional[int] = None

    def _alloc_handle(self) -> int:
        self._next_handle += 1
        return self._next_handle

    def init(self) -> None:
        pass

    def set_device(self, device_id: int) -> None:
        if device_id != self.device.device_id:
            raise HipRuntimeError("load", f"invalid device {device_id}")

    def discover_device(self, device_id: int) -> DeviceInfo:
        return self.device

    def probe_func_attrs(self, device_id: int, hsaco_path: Path, entry: str) -> Optional[FuncAttributes]:
        return FuncAttributes(
            max_threads_per_block=self.max_threads_override or 1024,
            shared_size_bytes=0,
            local_size_bytes=0,
            num_regs=7,
        )

    def module_load(self, hsaco_path: Path) -> int:
        h = self._alloc_handle()
        self.modules[h] = hsaco_path.name
        return h

    def module_load_data(self, image_bytes: bytes) -> int:
        h = self._alloc_handle()
        self.modules[h] = "from_data"
        return h

    def module_unload(self, module_handle: int) -> None:
        del self.modules[module_handle]

    def module_get_function(self, module_handle: int, entry: str) -> int:
        if entry != "kir_main":
            raise HipRuntimeError("load", f"unknown symbol {entry}")
        h = self._alloc_handle()
        self.functions[h] = self.modules[module_handle]
        return h

    def stream_create(self) -> int:
        h = self._alloc_handle()
        self.streams.add(h)
        return h

    def stream_synchronize(self, stream_handle: int) -> None:
        assert stream_handle in self.streams

    def stream_destroy(self, stream_handle: int) -> None:
        self.streams.remove(stream_handle)

    def malloc(self, nbytes: int) -> int:
        p = self._next_ptr
        self._next_ptr += ((nbytes + 4095) // 4096 + 2) * 4096
        self.allocs[p] = bytearray(nbytes)
        return p

    def free(self, ptr: int) -> None:
        del self.allocs[ptr]
        if self.fault in ("launch_and_free_fail", "free_fail_only"):
            raise HipRuntimeError("cleanup", "simulated hipFree error", 99)

    def _find_buf(self, ptr: int) -> Tuple[int, int]:
        for base, buf in self.allocs.items():
            if base <= ptr <= base + len(buf):
                return base, ptr - base
        raise HipRuntimeError("launch", f"invalid device pointer {ptr:#x}")

    def memcpy_htod(self, dst_ptr: int, data: bytes) -> None:
        base, off = self._find_buf(dst_ptr)
        self.allocs[base][off : off + len(data)] = data

    def memcpy_dtoh(self, src_ptr: int, nbytes: int) -> bytes:
        base, off = self._find_buf(src_ptr)
        return bytes(self.allocs[base][off : off + nbytes])

    def launch_kernel(
        self,
        func_handle: int,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        shared_bytes: int,
        stream_handle: int,
        arg_ptrs: Sequence[int],
    ) -> None:
        self.launch_count += 1
        if self.fault in ("launch_fail", "launch_and_free_fail"):
            raise HipRuntimeError("launch", "simulated hipModuleLaunchKernel error", 700)
        fname = self.functions[func_handle]
        if fname.startswith("exit_"):
            return
        n = grid[0] * block[0]
        nbytes = n * 4
        x_base, x_off = self._find_buf(arg_ptrs[0])
        y_base, y_off = self._find_buf(arg_ptrs[1])
        x_vals = list(struct.unpack(f"<{n}I", self.allocs[x_base][x_off : x_off + nbytes]))

        if self.fault == "noop_kernel":
            return
        if self.fault == "corrupt_x_pre_guard":
            self.allocs[x_base][10] ^= 0xFF
        if self.fault == "corrupt_x_post_guard":
            self.allocs[x_base][x_off + nbytes + 5] ^= 0xFF
        if self.fault == "corrupt_y_pre_guard":
            self.allocs[y_base][0] ^= 0xFF
        if self.fault == "corrupt_y_post_guard":
            self.allocs[y_base][y_off + nbytes + 12] ^= 0xFF
        if self.fault == "mutate_x_input":
            self.allocs[x_base][x_off] ^= 0x01

        if fname.startswith("copy_"):
            out = list(x_vals)
        elif fname.startswith("sum_l32_"):
            out = host_subgroup_sum_u32(x_vals, 32)
        elif fname.startswith("sum_n64_"):
            out = host_subgroup_sum_u32(x_vals, 64)
        else:
            raise AssertionError(f"unexpected kernel {fname}")

        if self.fault == "wrong_output":
            out[37] = (out[37] + 1) & 0xFFFF_FFFF
        if self.fault == "post_timing_corrupt" and self.launch_count > 1:
            out[0] ^= 0xDEAD_BEEF
        # AMD-R14 fault injections: trigger ONLY on a specific timed launch (launch #3),
        # leaving launch #1 (pre-timing) and the final fresh-poison launch completely clean!
        if self.fault == "timed_wrong_output_only" and self.launch_count == 3:
            out[5] ^= 0x1337_CAFE
        if self.fault == "timed_y_pre_guard_only" and self.launch_count == 3:
            self.allocs[y_base][3] ^= 0xFF
        if self.fault == "timed_y_post_guard_only" and self.launch_count == 3:
            self.allocs[y_base][y_off + nbytes + 9] ^= 0xFF
        # Fresh-poison check noop: launch #1 and timed launches (2..6) pass, launch #7 no-ops.
        if self.fault == "fresh_poison_noop_after_timing" and self.launch_count >= 7:
            return

        self.allocs[y_base][y_off : y_off + nbytes] = pack_u32(out)

    def device_synchronize(self) -> None:
        pass

    def check_last_error(self) -> None:
        pass

    def event_create(self) -> int:
        h = self._alloc_handle()
        self.events[h] = self.launch_count
        return h

    def event_destroy(self, event_handle: int) -> None:
        del self.events[event_handle]

    def event_record(self, event_handle: int, stream_handle: int) -> None:
        self.events[event_handle] = self.launch_count

    def event_synchronize(self, event_handle: int) -> None:
        pass

    def event_elapsed_ms(self, start_handle: int, stop_handle: int) -> float:
        # Realistic synthetic GPU timing: butterfly ~0.008 ms/launch, readlane ~0.020 ms/launch.
        launches = max(1, self.events[stop_handle] - self.events[start_handle])
        last_fn = next(reversed(self.functions.values()), "")
        per_launch_ms = 0.020 if "readlane" in last_fn else 0.008
        return per_launch_ms * launches


def mock_hsaco(block_x: int) -> bytes:
    # Minimal ELF with a real MessagePack target and kernel note for offline tests.
    tgt = hip_runtime.target_id("gfx942").encode()
    note = (b"\x82\xadamdhsa.target\xd9" + bytes([len(tgt)]) + tgt
            + b"\xaeamdhsa.kernels\x91\x83\xa5.name\xa8kir_main"
              b"\xaf.wavefront_size\x40\xb4.reqd_workgroup_size\x93\xcd"
            + struct.pack(">H", block_x) + b"\x01\x01")
    payload = struct.pack("<III", 7, len(note), 32) + b"AMDGPU\0\0" + note
    hdr = bytearray(120)
    hdr[:9] = b"\x7fELF\x02\x01\x01\x40\x03"
    struct.pack_into("<Q", hdr, 32, 64)
    struct.pack_into("<I", hdr, 48, 0xd4c)
    struct.pack_into("<HH", hdr, 54, 56, 1)
    struct.pack_into("<IIQQQQ", hdr, 64, 4, 0, 120, 0, 0, len(payload))
    return bytes(hdr) + payload


def make_fake_bundle(
    root: Path,
    include_controls: bool = True,
    include_hip_ref: bool = True,
    *,
    block_x: int = 128,
    write_manifest: bool = True,
) -> None:
    dirs = ["native"]
    if include_controls:
        dirs.append("controls")
    if include_hip_ref:
        dirs.append("hip_ref")
    native_kernels: Dict[str, str] = {}
    control_kernels: Dict[str, str] = {}
    nm_kernels = []
    for d in dirs:
        sub = root / d
        sub.mkdir(parents=True, exist_ok=True)
        for kind, _default_fname, logical_w, _ in KERNEL_ORDER:
            fname = hip_runtime.hsaco_filename(kind, block_x)
            (sub / fname).write_bytes(mock_hsaco(block_x))
            if d == "native":
                native_kernels[kind] = f"native/{fname}"
                nm_kernels.append({"target_id": hip_runtime.target_id("gfx942"), "kind": kind, "file": fname, "block_x": block_x, "logical_width": logical_w})
            elif d == "controls":
                control_kernels[kind] = f"controls/{fname}"
    if write_manifest:
        nm_name = hip_runtime.native_manifest_filename(block_x)
        (root / "native" / nm_name).write_text(
            json.dumps({"target_id": "amdgcn-amd-amdhsa-unknown-gfx942:sramecc+", "block_x": block_x, "kernels": nm_kernels}),
            encoding="utf-8",
        )
        files_sha = {
            str(p.relative_to(root)).replace("\\", "/"): deploy_runpod.sha256_file(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "bundle_manifest.json"
        }
        (root / "bundle_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "milestone": "AMD08",
                    "target_id": hip_runtime.target_id("gfx942"),
                    "block_x": block_x,
                    "native_manifest": f"native/{nm_name}",
                    "native_kernels": native_kernels,
                    "control_kernels": control_kernels,
                    "controls_included": sorted(control_kernels.keys()),
                    "files_sha256": files_sha,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


class Amd08QualificationTests(unittest.TestCase):
    def test_compatibility_gating_and_rocminfo_parser(self) -> None:
        ok_dev = make_mi300x_device()
        self.assertEqual(validate_mi300x_compatibility(ok_dev), [])

        bad_arch = make_mi300x_device(gcn_arch_name="gfx1100")
        self.assertTrue(validate_mi300x_compatibility(bad_arch))

        bad_wave = make_mi300x_device(warp_size=32)
        self.assertTrue(validate_mi300x_compatibility(bad_wave))

        bad_ecc = make_mi300x_device(gcn_arch_name="gfx942:sramecc-:xnack-")
        self.assertTrue(validate_mi300x_compatibility(bad_ecc))
        self.assertEqual(validate_mi300x_compatibility(bad_ecc, require_sramecc=False), [])

        # AMD-R18: unconfirmed SRAM ECC (no `:sramecc+`) must fail when require_sramecc=True.
        unconfirmed_ecc = make_mi300x_device(gcn_arch_name="gfx942")
        self.assertTrue(validate_mi300x_compatibility(unconfirmed_ecc, require_sramecc=True))
        self.assertEqual(validate_mi300x_compatibility(unconfirmed_ecc, require_sramecc=False), [])

        unconfirmed_ecc2 = make_mi300x_device(gcn_arch_name="gfx942:xnack-")
        self.assertTrue(validate_mi300x_compatibility(unconfirmed_ecc2, require_sramecc=True))

        sample_rocminfo = """
Agent 1
  Name:                    AMD EPYC 9654
  Device Type:             CPU
Agent 2
  Name:                    gfx942:sramecc+:xnack-
  Marketing Name:          AMD Instinct MI300X
  Device Type:             GPU
  Wavefront Size:          64(0x40)
  Compute Unit:            304
  Workgroup Max Size:      1024(0x400)
"""
        parsed = parse_rocminfo_gpu(sample_rocminfo, 0)
        assert parsed is not None
        self.assertEqual(parsed["gcn_arch_name"], "gfx942:sramecc+:xnack-")
        self.assertEqual(parsed["warp_size"], 64)
        self.assertEqual(parsed["multi_processor_count"], 304)
        self.assertEqual(parsed["max_threads_per_block"], 1024)

    def test_incompatible_device_rejected_before_any_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle"
            out = Path(td) / "out"
            make_fake_bundle(bundle)
            backend = MockHipBackend(make_mi300x_device(gcn_arch_name="gfx1100"))
            cfg = QualificationConfig(bundle_dir=bundle, out_dir=out, scale_elements=(256,))
            report = run_qualification(cfg, backend)
            self.assertEqual(report["summary"]["overall_status"], "REJECTED_INCOMPATIBLE_DEVICE")
            self.assertEqual(report["summary"]["counts"]["rejected"], 6)
            self.assertEqual(backend.launch_count, 0)

    def test_full_three_way_qualification_and_reports_pass_with_zero_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle"
            out = Path(td) / "out"
            make_fake_bundle(bundle, include_controls=True, include_hip_ref=True)
            backend = MockHipBackend(make_mi300x_device())
            cfg = QualificationConfig(
                bundle_dir=bundle,
                out_dir=out,
                scale_elements=(256, 512),
                warmup_launches=2,
                timing_batches=5,
                small_launches_per_batch=4,
                large_launches_per_batch=4,
                lifecycle_cycles=3,
            )
            report = run_qualification(cfg, backend)
            self.assertEqual(report["summary"]["overall_status"], "QUALIFIED_PASS")
            self.assertEqual(report["summary"]["counts"]["failed"], 0)
            self.assertEqual(report["summary"]["counts"]["rejected"], 0)
            self.assertEqual(report["summary"]["counts"]["skipped"], 0)
            # Zero GPU handle leaks across every run.
            self.assertEqual(len(backend.allocs), 0)
            self.assertEqual(len(backend.modules), 0)
            self.assertEqual(len(backend.streams), 0)
            self.assertEqual(len(backend.events), 0)
            # Verify design-doc lane_id answers in host oracle.
            lane_in = [i % 64 for i in range(128)]
            l32 = expected_for_kind("sum_l32_butterfly", 32, lane_in)
            n64 = expected_for_kind("sum_n64_butterfly", 64, lane_in)
            self.assertEqual((l32[0], l32[31], l32[32], l32[63]), (496, 496, 1520, 1520))
            self.assertEqual((n64[0], n64[63]), (2016, 2016))
            # Verify JSON & Markdown reports were written and contain ratios.
            self.assertTrue((out / "mi300x_qualification.json").exists())
            md = (out / "mi300x_qualification.md").read_text(encoding="utf-8")
            self.assertIn("QUALIFIED_PASS", md)
            self.assertIn("native ReadLane / native Butterfly", md)
            self.assertTrue(len(report["ratios"]) > 0)

    def test_guards_input_immutability_poison_mismatch_and_cleanup_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hsaco = Path(td) / "sum_n64_butterfly_gfx942.hsaco"
            hsaco.write_bytes(b"\x7fELF" + b"\x00" * 60)
            x_vals = [i % 64 for i in range(256)]
            exp_vals = host_subgroup_sum_u32(x_vals, 64)
            xb, yb = pack_u32(x_vals), pack_u32(exp_vals)

            # 1. All 4 guard corruptions fail at stage `compare` and invalidate timing.
            for fault in (
                "corrupt_x_pre_guard",
                "corrupt_x_post_guard",
                "corrupt_y_pre_guard",
                "corrupt_y_post_guard",
            ):
                backend = MockHipBackend(make_mi300x_device(), fault=fault)
                res = run_guarded_kernel(backend, 0, hsaco, "kir_main", 2, 128, xb, yb, do_timing=True)
                self.assertFalse(res.ok, fault)
                self.assertEqual(res.failed_stage, "compare", fault)
                self.assertFalse(res.guards_ok, fault)
                self.assertIsNone(res.timing, fault)
                self.assertEqual(len(backend.allocs), 0)

            # 2. Mutating read-only input x fails at stage `compare` and invalidates timing.
            backend = MockHipBackend(make_mi300x_device(), fault="mutate_x_input")
            res = run_guarded_kernel(backend, 0, hsaco, "kir_main", 2, 128, xb, yb, do_timing=True)
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "compare")
            self.assertFalse(res.input_preserved)
            self.assertIsNone(res.timing)

            # 3. Wrong output element records exact index & hex, invalidates timing.
            backend = MockHipBackend(make_mi300x_device(), fault="wrong_output")
            res = run_guarded_kernel(backend, 0, hsaco, "kir_main", 2, 128, xb, yb, do_timing=True)
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "compare")
            assert res.first_mismatch is not None
            self.assertEqual(res.first_mismatch["index"], 37)
            self.assertIsNone(res.timing)

            # 4. No-op kernel caught by 0x5a output poison even when expected output is all zeros!
            zeros = pack_u32([0] * 256)
            backend = MockHipBackend(make_mi300x_device(), fault="noop_kernel")
            res = run_guarded_kernel(backend, 0, hsaco, "kir_main", 2, 128, zeros, zeros, do_timing=True)
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "compare")
            self.assertIsNone(res.timing)

            # 5. Post-timing corruption invalidates timing.
            backend = MockHipBackend(make_mi300x_device(), fault="post_timing_corrupt")
            res = run_guarded_kernel(
                backend, 0, hsaco, "kir_main", 2, 128, xb, yb,
                do_timing=True, warmup_launches=1, timing_batches=2, launches_per_batch=2,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "compare")
            self.assertIsNone(res.timing)

            # 6. Cleanup failure after launch failure preserves original launch error AND records cleanup errors.
            backend = MockHipBackend(make_mi300x_device(), fault="launch_and_free_fail")
            res = run_guarded_kernel(backend, 0, hsaco, "kir_main", 2, 128, xb, yb, do_timing=True)
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "launch")
            self.assertIsNone(res.timing)
            self.assertTrue(len(res.cleanup_errors) >= 1)
            self.assertEqual(len(backend.modules), 0)
            self.assertEqual(len(backend.streams), 0)

    def test_amd_r14_timed_launch_only_corruptions_and_r19_cleanup_failure(self) -> None:
        """Regressions for AMD-R14 (corruption during timed launches) and AMD-R19 (cleanup failure)."""
        with tempfile.TemporaryDirectory() as td:
            hsaco = Path(td) / "sum_n64_butterfly_gfx942.hsaco"
            hsaco.write_bytes(b"\x7fELF" + b"\x00" * 60)
            x_vals = [i % 64 for i in range(256)]
            exp_vals = host_subgroup_sum_u32(x_vals, 64)
            xb, yb = pack_u32(x_vals), pack_u32(exp_vals)

            # AMD-R14: wrong output OR guard corruption during timed launch ONLY (launch #3,
            # while launch #1 and the final launch are clean) must be caught BEFORE re-poisoning!
            for fault, expect_guards_ok in (
                ("timed_wrong_output_only", True),
                ("timed_y_pre_guard_only", False),
                ("timed_y_post_guard_only", False),
            ):
                backend = MockHipBackend(make_mi300x_device(), fault=fault)
                res = run_guarded_kernel(
                    backend, 0, hsaco, "kir_main", 2, 128, xb, yb,
                    do_timing=True, warmup_launches=1, timing_batches=1, launches_per_batch=1,
                )
                self.assertFalse(res.ok, fault)
                self.assertEqual(res.failed_stage, "compare", fault)
                self.assertEqual(res.guards_ok, expect_guards_ok, fault)
                self.assertIsNone(res.timing, fault)
                self.assertEqual(len(backend.allocs), 0, fault)

            # Fresh-poison check after timed launches also catches a kernel that stops writing.
            backend = MockHipBackend(make_mi300x_device(), fault="fresh_poison_noop_after_timing")
            res = run_guarded_kernel(
                backend, 0, hsaco, "kir_main", 2, 128, xb, yb,
                do_timing=True, warmup_launches=1, timing_batches=2, launches_per_batch=2,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "compare")
            self.assertIsNone(res.timing)

            # AMD-R19: Both hipFree calls failing on an otherwise passing run MUST fail and drop timing.
            backend = MockHipBackend(make_mi300x_device(), fault="free_fail_only")
            res = run_guarded_kernel(
                backend, 0, hsaco, "kir_main", 2, 128, xb, yb,
                do_timing=True, warmup_launches=1, timing_batches=2, launches_per_batch=2,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.failed_stage, "cleanup")
            self.assertIsNone(res.timing)
            self.assertEqual(len(res.cleanup_errors), 2)
            self.assertIn("hipFree", res.error or "")

    def test_amd_r15_block_x_mismatch_and_missing_manifest_rejected(self) -> None:
        """Regression for AMD-R15: compiled block_x mismatch or missing manifest fails closed before launch."""
        with tempfile.TemporaryDirectory() as td:
            # 1. Compiled block_x=128, requested block_x=64 -> REJECTED_BUNDLE_MISMATCH, 0 launches.
            b128 = Path(td) / "b128"
            make_fake_bundle(b128, block_x=128)
            backend = MockHipBackend(make_mi300x_device())
            report = run_qualification(
                QualificationConfig(bundle_dir=b128, out_dir=Path(td) / "out1", block_x=64, scale_elements=(256,)),
                backend,
            )
            self.assertEqual(report["summary"]["overall_status"], "REJECTED_BUNDLE_MISMATCH")
            self.assertEqual(backend.launch_count, 0)

            # 2. Missing manifests entirely -> REJECTED_BUNDLE_MISMATCH, 0 launches.
            b_noman = Path(td) / "b_noman"
            make_fake_bundle(b_noman, block_x=128, write_manifest=False)
            backend2 = MockHipBackend(make_mi300x_device())
            report2 = run_qualification(
                QualificationConfig(bundle_dir=b_noman, out_dir=Path(td) / "out2", block_x=128, scale_elements=(256,)),
                backend2,
            )
            self.assertEqual(report2["summary"]["overall_status"], "REJECTED_BUNDLE_MISMATCH")
            self.assertEqual(backend2.launch_count, 0)

    def test_amd_r17_strict_qualification_verdicts(self) -> None:
        """Regression for AMD-R17: QUALIFIED_PASS requires all 18 implementations and benchmarks."""
        with tempfile.TemporaryDirectory() as td:
            # 1. Native-only with zero benchmark samples -> FAILED (never QUALIFIED_PASS).
            b_nat = Path(td) / "b_nat"
            make_fake_bundle(b_nat, include_controls=False, include_hip_ref=False)
            rep_nat = run_qualification(
                QualificationConfig(
                    bundle_dir=b_nat,
                    out_dir=Path(td) / "out_nat",
                    scale_elements=(),
                    skip_timing=False,
                    lifecycle_cycles=2,
                ),
                MockHipBackend(make_mi300x_device()),
            )
            self.assertEqual(rep_nat["summary"]["overall_status"], "FAILED")
            self.assertTrue(rep_nat["summary"]["qualification_gaps"])

            # 2. Native + Clang only (missing HIP ref) -> FAILED.
            b_no_hip = Path(td) / "b_no_hip"
            make_fake_bundle(b_no_hip, include_controls=True, include_hip_ref=False)
            rep_no_hip = run_qualification(
                QualificationConfig(
                    bundle_dir=b_no_hip,
                    out_dir=Path(td) / "out_no_hip",
                    scale_elements=(256,),
                    warmup_launches=1,
                    timing_batches=2,
                    small_launches_per_batch=2,
                    lifecycle_cycles=2,
                ),
                MockHipBackend(make_mi300x_device()),
            )
            self.assertEqual(rep_no_hip["summary"]["overall_status"], "FAILED")

            # 3. All 18 implementations with --skip-timing -> CORRECTNESS_ONLY_PASS (NOT QUALIFIED_PASS).
            b_full = Path(td) / "b_full"
            make_fake_bundle(b_full, include_controls=True, include_hip_ref=True)
            rep_corr = run_qualification(
                QualificationConfig(
                    bundle_dir=b_full,
                    out_dir=Path(td) / "out_corr",
                    skip_timing=True,
                    lifecycle_cycles=2,
                ),
                MockHipBackend(make_mi300x_device()),
            )
            self.assertEqual(rep_corr["summary"]["overall_status"], "CORRECTNESS_ONLY_PASS")
            self.assertEqual(rep_corr["summary"]["implementations_passed"]["total_passed"], 18)

            # 4. All 18 implementations with timing enabled but incompatible scale (0 benchmarks) -> FAILED.
            rep_zero_bench = run_qualification(
                QualificationConfig(
                    bundle_dir=b_full,
                    out_dir=Path(td) / "out_zbench",
                    scale_elements=(100,),
                    skip_timing=False,
                    lifecycle_cycles=2,
                ),
                MockHipBackend(make_mi300x_device()),
            )
            self.assertEqual(rep_zero_bench["summary"]["overall_status"], "FAILED")

            # 5. Even with explicit --allow-missing-refs, native-only can NEVER report QUALIFIED_PASS.
            rep_partial = run_qualification(
                QualificationConfig(
                    bundle_dir=b_nat,
                    out_dir=Path(td) / "out_partial",
                    scale_elements=(256,),
                    warmup_launches=1,
                    timing_batches=2,
                    small_launches_per_batch=2,
                    lifecycle_cycles=2,
                    require_clang_controls=False,
                    require_hip_refs=False,
                ),
                MockHipBackend(make_mi300x_device()),
            )
            self.assertEqual(rep_partial["summary"]["overall_status"], "PARTIAL_PASS_UNQUALIFIED")

    def test_amd_r20_remote_deploy_plan_is_non_destructive(self) -> None:
        """Regression for AMD-R20: remote deployment never deletes prior runs and handles ~ paths."""
        p1 = deploy_runpod.build_remote_deploy_plan("/tmp/amd08-mi300x", "20261219T230000Z-aaaaaa")
        p2 = deploy_runpod.build_remote_deploy_plan("/tmp/amd08-mi300x", "20261219T230500Z-bbbbbb")
        self.assertNotIn("rm ", p1["prep_cmd"])
        self.assertNotIn("rm -rf", p1["prep_cmd"])
        self.assertNotEqual(p1["run_dir"], p2["run_dir"])
        self.assertIn("latest", p1["prep_cmd"])

        ptilde = deploy_runpod.build_remote_deploy_plan("~/amd08-mi300x", "20261219T231000Z-cccccc")
        self.assertIn('"$HOME/"', ptilde["prep_cmd"])
        self.assertEqual(ptilde["run_scp"], "amd08-mi300x/run-20261219T231000Z-cccccc")

    def test_hipcc_clang_bundle_extracts_exactly_one_device_object(self) -> None:
        elf = mock_hsaco(128)
        name = b"hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+"
        hdr = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", 2)
        host = struct.pack("<QQQ", 128, 0, 4) + b"host"
        device = struct.pack("<QQQ", 256, len(elf), len(name)) + name
        bundle = (hdr + host + device).ljust(256, b"\0") + elf
        extract = qualify_mi300x.hip_device_object
        self.assertEqual(extract(elf), elf)
        self.assertEqual(extract(bundle), elf)
        for bad in (bundle[:-1], hdr, (hdr + device * 2).ljust(256, b"\0") + elf):
            with self.assertRaises(ValueError):
                extract(bad)

    def test_gfx950_bundle_and_cross_target_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            manifest = deploy_runpod.package_bundle(
                Path(__file__).resolve().parents[3], bundle, None, arch="gfx950"
            )
            self.assertEqual(manifest["target_id"], hip_runtime.target_id("gfx950"))
            self.assertEqual(deploy_runpod.verify_bundle(bundle), [])
            refs = {kind: bundle / path for kind, path in manifest["control_kernels"].items()}
            self.assertEqual(len(refs), 6)
            cfg = QualificationConfig(bundle_dir=bundle, out_dir=root / "reports",
                                      scale_elements=(256,), warmup_launches=1,
                                      timing_batches=2, small_launches_per_batch=2)
            mi350 = make_mi300x_device(name="AMD Instinct MI350X", gcn_arch_name="gfx950:sramecc+:xnack-")
            report = run_qualification(cfg, MockHipBackend(mi350), hip_ref_paths=refs)
            self.assertEqual(report["summary"]["overall_status"], "QUALIFIED_PASS")
            self.assertTrue((cfg.out_dir / "mi350x_qualification.json").exists())
            self.assertEqual(report["config"]["arch"], "gfx950")
            wrong_device = MockHipBackend(make_mi300x_device())
            report = run_qualification(cfg, wrong_device, hip_ref_paths=refs)
            self.assertEqual(report["summary"]["overall_status"], "REJECTED_INCOMPATIBLE_DEVICE")
            self.assertEqual(wrong_device.launch_count, 0)

            # A matching SHA after relabelling the ELF still must not allow dispatch.
            rel = manifest["native_kernels"]["copy"]
            obj = bundle / rel
            data = bytearray(obj.read_bytes())
            data[48] = 0x4c
            obj.write_bytes(data)
            manifest["files_sha256"][rel] = deploy_runpod.sha256_file(obj)
            (bundle / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertTrue(deploy_runpod.verify_bundle(bundle))
            backend = MockHipBackend(mi350)
            report = run_qualification(cfg, backend, hip_ref_paths=refs)
            self.assertEqual(report["summary"]["overall_status"], "REJECTED_BUNDLE_MISMATCH")
            self.assertEqual(backend.launch_count, 0)

    def test_real_bundle_package_block_x_128_and_256_and_tamper_detection(self) -> None:
        """Verifies real packaging & ELF metadata for both default block_x=128 and AMD-R16 block_x=256."""
        repo = THIS_DIR.parents[2]
        with tempfile.TemporaryDirectory() as td:
            # 1. Default block_x=128 bundle + tamper detection.
            bdir = Path(td) / "bundle128"
            tarball = Path(td) / "amd08_128.tar.gz"
            manifest = deploy_runpod.package_bundle(
                repo, bdir, tarball, block_x=128, include_clang_controls=True
            )
            self.assertTrue(tarball.exists())
            self.assertEqual(len(manifest["controls_included"]), 6)
            self.assertEqual(deploy_runpod.verify_bundle(bdir), [])

            # Tamper 1 byte in a native HSACO -> verify_bundle catches SHA-256 mismatch!
            target_hsaco = bdir / "native" / "copy_gfx942.hsaco"
            raw = bytearray(target_hsaco.read_bytes())
            raw[-1] ^= 0x01
            target_hsaco.write_bytes(raw)
            errs = deploy_runpod.verify_bundle(bdir)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs), errs)

            # 2. AMD-R16 + AMD-R15: Non-default block_x=256 bundle verifies cleanly and passes MockHip!
            bdir256 = Path(td) / "bundle256"
            tarball256 = Path(td) / "amd08_256.tar.gz"
            manifest256 = deploy_runpod.package_bundle(
                repo, bdir256, tarball256, block_x=256, include_clang_controls=True
            )
            self.assertEqual(manifest256["block_x"], 256)
            self.assertEqual(len(manifest256["controls_included"]), 6)
            self.assertEqual(deploy_runpod.verify_bundle(bdir256), [])

            # Add synthetic hip_ref matching block_x=256 and qualify end-to-end.
            hip_ref_256 = {
                kind: bdir256 / "controls" / hip_runtime.hsaco_filename(kind, 256)
                for kind, _, _, _ in KERNEL_ORDER
            }
            rep256 = run_qualification(
                QualificationConfig(
                    bundle_dir=bdir256,
                    out_dir=Path(td) / "out256",
                    block_x=256,
                    scale_elements=(256, 512),
                    warmup_launches=1,
                    timing_batches=2,
                    small_launches_per_batch=2,
                    large_launches_per_batch=2,
                    lifecycle_cycles=2,
                ),
                MockHipBackend(make_mi300x_device()),
                hip_ref_paths=hip_ref_256,
            )
            self.assertEqual(rep256["summary"]["overall_status"], "QUALIFIED_PASS")
            self.assertEqual(rep256["summary"]["implementations_passed"]["total_passed"], 18)

            # Launching the real block_x=256 bundle with mismatched block_x=128 is rejected!
            backend_mis = MockHipBackend(make_mi300x_device())
            rep_mis = run_qualification(
                QualificationConfig(
                    bundle_dir=bdir256,
                    out_dir=Path(td) / "out256_mis",
                    block_x=128,
                    scale_elements=(256,),
                ),
                backend_mis,
            )
            self.assertEqual(rep_mis["summary"]["overall_status"], "REJECTED_BUNDLE_MISMATCH")
            self.assertEqual(backend_mis.launch_count, 0)


if __name__ == "__main__":
    unittest.main()
