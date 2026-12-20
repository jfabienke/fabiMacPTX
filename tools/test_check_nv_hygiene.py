#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Comprehensive unit and integration tests for NV00 (tools/check_nv_hygiene.py)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, Mapping, Optional

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_nv_hygiene as nv  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent

REQUIRED_GITIGNORE = """\
/target
dirty-room/
**/dirty-room/
refs/nvidia/dirty/
refs/nvidia/probes/
refs/nvidia/vendor/
tools/nv-isa-gen/dirty/
benchmarks/nvidia/dirty/
benchmarks/nvidia/probes/
benchmarks/nvidia/vendor/
*.cubin
*.fatbin
*.sass
*.nvdisasm
*.cuobjdump
*.vendor.ptx
*.nvcc.ptx
"""

VALID_ISA_TOML = """\
# Clean-room minimal sm_89 ISA fixture for NV00 hygiene tests
schema_version = 1
spec_version = "0.1.0"

[[form]]
name = "nop"
mnemonic = "NOP"
targets = ["sm_89"]
evidence_id = "NV01-EV-001"
status = "observed"
fixed_lo = 0x0000_0000_0000_0918
mask_lo  = 0x0000_0000_0000_0fff
fixed_hi = 0x0000_0000_0000_0000
mask_hi  = 0x0000_0000_0000_0000
fields = []

[[form]]
name = "mov_reg"
mnemonic = "MOV"
targets = ["sm_80", "sm_89"]
evidence_id = "NV01-EV-002"
status = "inferred"
fixed_lo = 0x0000_0000_0000_0202
mask_lo  = 0x0000_0000_0000_0fff
fixed_hi = 0x0000_0000_0000_0000
mask_hi  = 0x0000_0000_0000_000f

[[form.fields]]
name = "pred"
word = "lo"
lsb = 12
width = 4

[[form.fields]]
name = "dst"
word = "lo"
lsb = 16
width = 8

[[form.fields]]
name = "src0"
word = "lo"
lsb = 32
width = 8

[[form.fields]]
name = "mod_hi"
word = "hi"
lsb = 33
width = 8

[[form.fields]]
name = "stall"
word = "hi"
lsb = 41
width = 4
is_control = true
"""

VALID_PROFILES_TOML = """\
# Non-ISA profile table (no [[form]] entries)
schema_version = 1

[target.sm_89]
warp_size = 32
entry_align_bytes = 128
"""

VALID_SPEC_MD = """\
# Minimal sm_89 Launch ABI

Kernel parameters begin at `c[0][0x160]` on `sm_89` with 128-byte entry alignment.
ELF header uses `EM_CUDA = 190` and verified `EIATTR_PARAM_CBANK` records.
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _init_temp_git_repo(
    root: Path,
    gitignore: str = REQUIRED_GITIGNORE,
    extra_tracked: Optional[Mapping[str, bytes]] = None,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text(gitignore, encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=root, check=True)
    if extra_tracked:
        for rel, content in extra_tracked.items():
            fpath = root / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_bytes(content)
            subprocess.run(["git", "add", "-f", rel], cwd=root, check=True)


def _populate_valid_refs_nvidia(
    root: Path,
    files: Optional[Mapping[str, tuple[str, str, bytes]]] = None,
    manifest_overrides: Optional[Mapping[str, object]] = None,
) -> Path:
    refs_dir = root / "refs" / "nvidia"
    refs_dir.mkdir(parents=True, exist_ok=True)
    if files is None:
        files = {
            "sm89-minimal-isa.toml": (
                "isa-spec",
                "Minimal sm_89 bring-up instruction encodings",
                VALID_ISA_TOML.encode("utf-8"),
            ),
            "profiles.toml": (
                "profile-spec",
                "Target hardware profiles",
                VALID_PROFILES_TOML.encode("utf-8"),
            ),
            "launch-abi.md": (
                "abi-spec",
                "Driver launch ABI specification",
                VALID_SPEC_MD.encode("utf-8"),
            ),
        }

    manifest_files: Dict[str, Dict[str, object]] = {}
    for rel, (kind, description, content) in files.items():
        fpath = refs_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(content)
        manifest_files[rel] = {
            "sha256": _sha256_bytes(content),
            "kind": kind,
            "description": description,
        }

    manifest: Dict[str, object] = {
        "schema_version": 1,
        "spec_version": "0.1.0",
        "clean_room_boundary": True,
        "reviewed": True,
        "files": manifest_files,
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    (refs_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return refs_dir


class TrackedFilesAuditTests(unittest.TestCase):
    def test_legitimate_ptx_and_clean_room_paths_allowed(self) -> None:
        paths = [
            ".gitignore",
            "docs/nvidia-backend.md",
            "examples/ptx/split_warp_barrier.ptx",
            "examples/ptx/tensor_mma.ptx",
            "examples/ptx/tensor_wmma.ptx",
            "benchmarks/cuda/workloads/blocked.ptx",
            "benchmarks/cuda/workloads/pointwise.ptx",
            "benchmarks/cuda/workloads/scaling.ptx",
            "refs/nvidia/manifest.json",
            "refs/nvidia/sm89-minimal-isa.toml",
            "tools/check_nv_hygiene.py",
        ]
        self.assertEqual(nv.audit_tracked_paths(paths), [])

    def test_forbidden_dirty_room_paths_rejected(self) -> None:
        forbidden = [
            "dirty-room/notes.md",
            "nested/sub/dirty-room/probe.py",
            "refs/nvidia/dirty/dump.txt",
            "refs/nvidia/probes/lat.cu",
            "refs/nvidia/vendor/ref.rs",
            "tools/nv-isa-gen/dirty/scrape.py",
            "benchmarks/nvidia/dirty/run.sh",
            "benchmarks/nvidia/probes/latency.cu",
            "benchmarks/nvidia/vendor/lib.txt",
        ]
        for path in forbidden:
            with self.subTest(path=path):
                errors = nv.audit_tracked_paths([path])
                self.assertEqual(len(errors), 1, f"expected violation for {path}")

    def test_forbidden_extensions_rejected(self) -> None:
        forbidden = [
            "kernel.cubin",
            "crates/nv-codegen/OUT.CUBIN",
            "dir/blob.fatbin",
            "dir/dump.sass",
            "dir/out.nvdisasm",
            "dir/out.cuobjdump",
            "examples/ptx/sample.vendor.ptx",
            "benchmarks/cuda/workloads/sample.nvcc.ptx",
        ]
        for path in forbidden:
            with self.subTest(path=path):
                errors = nv.audit_tracked_paths([path])
                self.assertEqual(len(errors), 1, f"expected violation for {path}")

    def test_git_ls_files_catches_force_added_forbidden_file_and_allows_legit_ptx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(
                root,
                extra_tracked={
                    "examples/ptx/kernel.ptx": b".version 8.0\n",
                    "benchmarks/cuda/workloads/scaling.ptx": b".version 8.0\n",
                },
            )
            report = nv.run_audit(root)
            self.assertTrue(report.ok, report.errors)

            # Force-track a forbidden cubin despite .gitignore.
            bad = root / "leaked.cubin"
            bad.write_bytes(b"\x7fELF")
            subprocess.run(["git", "add", "-f", "leaked.cubin"], cwd=root, check=True)

            report_bad = nv.run_audit(root)
            self.assertFalse(report_bad.ok)
            self.assertTrue(
                any("leaked.cubin" in err and "tracked-files" in err for err in report_bad.errors),
                report_bad.errors,
            )


class GitignoreGuardTests(unittest.TestCase):
    def test_missing_dirty_room_rule_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            incomplete = REQUIRED_GITIGNORE.replace("refs/nvidia/probes/\n", "")
            _init_temp_git_repo(root, gitignore=incomplete)
            _, errors = nv.check_gitignore_guards(root)
            self.assertTrue(
                any("refs/nvidia/probes/probe.txt" in err for err in errors),
                errors,
            )

    def test_missing_extension_rule_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            incomplete = REQUIRED_GITIGNORE.replace("*.nvcc.ptx\n", "")
            _init_temp_git_repo(root, gitignore=incomplete)
            _, errors = nv.check_gitignore_guards(root)
            self.assertTrue(
                any("sub/probe.nvcc.ptx" in err for err in errors),
                errors,
            )

    def test_negated_cubin_rule_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            negated = REQUIRED_GITIGNORE + "!sub/probe.cubin\n"
            _init_temp_git_repo(root, gitignore=negated)
            _, errors = nv.check_gitignore_guards(root)
            self.assertTrue(
                any("sub/probe.cubin" in err and "negated" in err for err in errors),
                errors,
            )

    def test_overbroad_ptx_ignore_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overbroad = REQUIRED_GITIGNORE + "*.ptx\n"
            _init_temp_git_repo(root, gitignore=overbroad)
            _, errors = nv.check_gitignore_guards(root)
            self.assertTrue(
                any("examples/ptx/legit_probe.ptx" in err for err in errors),
                errors,
            )


class RefsNvidiaManifestAndLeakageTests(unittest.TestCase):
    def test_valid_manifest_and_toml_spec_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            _populate_valid_refs_nvidia(root)
            report = nv.run_audit(root, require_manifest=True)
            self.assertTrue(report.ok, report.errors)
            self.assertTrue(report.refs_nvidia_present)
            self.assertEqual(report.manifest_files_checked, 3)
            self.assertEqual(report.toml_forms_checked, 2)

    def test_require_manifest_flag_fails_when_refs_nvidia_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            self.assertTrue(nv.run_audit(root, require_manifest=False).ok)
            report_req = nv.run_audit(root, require_manifest=True)
            self.assertFalse(report_req.ok)
            self.assertTrue(
                any("does not exist" in err for err in report_req.errors),
                report_req.errors,
            )

    def test_missing_manifest_when_refs_nvidia_exists_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            refs_dir = root / "refs" / "nvidia"
            refs_dir.mkdir(parents=True)
            (refs_dir / "launch-abi.md").write_text(VALID_SPEC_MD, encoding="utf-8")

            report = nv.run_audit(root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("missing required `refs/nvidia/manifest.json`" in err for err in report.errors),
                report.errors,
            )

    def test_unlisted_file_in_refs_nvidia_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            refs_dir = _populate_valid_refs_nvidia(root)
            (refs_dir / "stray_notes.md").write_text("# Stray\n", encoding="utf-8")

            report = nv.run_audit(root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("unlisted stray file" in err and "stray_notes.md" in err for err in report.errors),
                report.errors,
            )

    def test_one_byte_sha256_tamper_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            refs_dir = _populate_valid_refs_nvidia(root)
            spec_path = refs_dir / "sm89-minimal-isa.toml"
            data = bytearray(spec_path.read_bytes())
            # Flip 1 byte in a comment so TOML remains syntactically valid while SHA-256 breaks.
            data[2] ^= 0x01
            spec_path.write_bytes(bytes(data))

            report = nv.run_audit(root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("SHA-256 mismatch" in err and "sm89-minimal-isa.toml" in err for err in report.errors),
                report.errors,
            )

    def test_missing_listed_file_on_disk_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            refs_dir = _populate_valid_refs_nvidia(root)
            (refs_dir / "launch-abi.md").unlink()

            report = nv.run_audit(root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("does not exist on disk" in err and "launch-abi.md" in err for err in report.errors),
                report.errors,
            )

    def test_symlink_under_refs_nvidia_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_temp_git_repo(root)
            refs_dir = _populate_valid_refs_nvidia(root)
            outside = root / "outside.md"
            outside.write_text("# Outside\n", encoding="utf-8")
            (refs_dir / "link.md").symlink_to(outside)

            report = nv.run_audit(root)
            self.assertFalse(report.ok)
            self.assertTrue(
                any("symlink file not allowed" in err and "link.md" in err for err in report.errors),
                report.errors,
            )

    def test_invalid_manifest_schema_fields_fail(self) -> None:
        cases = [
            ("wrong_schema_version", {"schema_version": 2}, "schema_version"),
            ("bool_schema_version", {"schema_version": True}, "schema_version"),
            ("clean_room_false", {"clean_room_boundary": False}, "clean_room_boundary"),
            ("reviewed_not_bool", {"reviewed": "yes"}, "reviewed"),
            ("empty_spec_version", {"spec_version": ""}, "spec_version"),
        ]
        for label, overrides, expected in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _init_temp_git_repo(root)
                    _populate_valid_refs_nvidia(root, manifest_overrides=overrides)
                    report = nv.run_audit(root)
                    self.assertFalse(report.ok)
                    self.assertTrue(
                        any(expected in err for err in report.errors),
                        report.errors,
                    )

    def test_forbidden_leakage_markers_in_spec_files_fail(self) -> None:
        markers = [
            ("collabora_copyright", "Copyright 2022 Collabora, Ltd.\n"),
            ("redhat_copyright", "Copyright (c) 2023 Red Hat, Inc.\n"),
            ("valve_copyright", "Copyright 2024 Valve Corporation\n"),
            ("nvidia_copyright", "Copyright (c) 2024 NVIDIA Corporation\n"),
            ("source_spdx", "// SPDX-License-Identifier: MIT\n"),
            ("block_spdx", "/* SPDX-License-Identifier: Apache-2.0 */\n"),
            ("fatbin_banner", "Fatbin elf code:\n"),
            ("nvdisasm_offset", "/*0000*/ MOV R1, c[0x0][0x28] ;\n"),
            ("ptxas_info", "ptxas info    : 0 bytes gmem\n"),
            ("macos_home_path", "See /Users/alice/dev/probe.cu for notes.\n"),
            ("linux_home_path", "Captured in /home/bob/probes/out.txt\n"),
            ("private_ip_192", "Run on host 192.168.1.42 over LAN.\n"),
            ("private_ip_10", "Node at 10.0.4.12 verified.\n"),
            ("private_ip_172", "Box 172.16.8.3 in lab.\n"),
            ("tailscale_ip", "Peer 100.64.12.9 reachable.\n"),
            ("ssh_user_ip", "Connect via root@203.0.113.55\n"),
            ("ssh_user_host", "Run ssh devuser@gpu-node.internal\n"),
        ]
        for label, payload in markers:
            with self.subTest(marker=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _init_temp_git_repo(root)
                    bad_md = (VALID_SPEC_MD + "\n" + payload).encode("utf-8")
                    _populate_valid_refs_nvidia(
                        root,
                        files={
                            "launch-abi.md": ("abi-spec", "Spec with leakage", bad_md),
                        },
                    )
                    report = nv.run_audit(root)
                    self.assertFalse(report.ok, f"expected leakage failure for {label}")
                    self.assertTrue(
                        any("leakage:" in err for err in report.errors),
                        report.errors,
                    )


class IsaTomlLinterTests(unittest.TestCase):
    def _lint(self, toml_text: str) -> tuple[int, list[str]]:
        return nv.lint_isa_toml_bytes(toml_text.encode("utf-8"), "refs/nvidia/test.toml")

    def test_valid_isa_toml_passes(self) -> None:
        count, errors = self._lint(VALID_ISA_TOML)
        self.assertEqual(count, 2)
        self.assertEqual(errors, [])

    def test_same_bit_range_in_distinct_words_and_verified_status_pass(self) -> None:
        toml_text = """\
[[form]]
name = "exit_verified"
mnemonic = "EXIT"
targets = ["sm_89"]
evidence_id = "NV04-EV-010"
status = "verified"
fixed_lo = 0x0000_0000_0000_094d
mask_lo  = 0x0000_0000_0000_0fff
fixed_hi = 0x0000_0000_0000_0000
mask_hi  = 0x0000_0000_0000_0000

[[form.fields]]
name = "lo_field"
word = "lo"
lsb = 16
width = 8

[[form.fields]]
name = "hi_field"
word = "hi"
lsb = 16
width = 8
"""
        count, errors = self._lint(toml_text)
        self.assertEqual(count, 1)
        self.assertEqual(errors, [])

    def test_duplicate_form_name_and_empty_targets_fail(self) -> None:
        dup = VALID_ISA_TOML.replace('name = "mov_reg"', 'name = "nop"')
        _, dup_errors = self._lint(dup)
        self.assertTrue(any("duplicate form name" in err for err in dup_errors), dup_errors)

        empty_targets = VALID_ISA_TOML.replace('targets = ["sm_89"]', "targets = []")
        _, tgt_errors = self._lint(empty_targets)
        self.assertTrue(any("`targets`" in err for err in tgt_errors), tgt_errors)

    def test_malformed_toml_fails(self) -> None:
        _, errors = self._lint("[[form]\nname = 'broken'\n")
        self.assertTrue(any("TOML parse error" in err for err in errors), errors)

    def test_missing_evidence_id_fails(self) -> None:
        bad = VALID_ISA_TOML.replace('evidence_id = "NV01-EV-001"\n', "")
        _, errors = self._lint(bad)
        self.assertTrue(any("evidence_id" in err for err in errors), errors)

    def test_empty_evidence_id_fails(self) -> None:
        bad = VALID_ISA_TOML.replace('evidence_id = "NV01-EV-001"', 'evidence_id = "   "')
        _, errors = self._lint(bad)
        self.assertTrue(any("evidence_id" in err for err in errors), errors)

    def test_invalid_status_fails(self) -> None:
        bad = VALID_ISA_TOML.replace('status = "observed"', 'status = "guessed"')
        _, errors = self._lint(bad)
        self.assertTrue(any("invalid `status`" in err for err in errors), errors)

    def test_fixed_lo_outside_mask_lo_fails(self) -> None:
        bad = VALID_ISA_TOML.replace(
            "fixed_lo = 0x0000_0000_0000_0918\nmask_lo  = 0x0000_0000_0000_0fff",
            "fixed_lo = 0x0000_0000_0000_1918\nmask_lo  = 0x0000_0000_0000_0fff",
        )
        _, errors = self._lint(bad)
        self.assertTrue(any("(fixed_lo & ~mask_lo) != 0" in err for err in errors), errors)

    def test_fixed_hi_outside_mask_hi_fails(self) -> None:
        bad = VALID_ISA_TOML.replace(
            "fixed_hi = 0x0000_0000_0000_0000\nmask_hi  = 0x0000_0000_0000_000f",
            "fixed_hi = 0x0000_0000_0000_0010\nmask_hi  = 0x0000_0000_0000_000f",
        )
        _, errors = self._lint(bad)
        self.assertTrue(any("(fixed_hi & ~mask_hi) != 0" in err for err in errors), errors)

    def test_overlapping_field_bit_slices_fail(self) -> None:
        bad = VALID_ISA_TOML.replace(
            'name = "src0"\nword = "lo"\nlsb = 32\nwidth = 8',
            'name = "src0"\nword = "lo"\nlsb = 20\nwidth = 8',
        )
        _, errors = self._lint(bad)
        self.assertTrue(
            any("overlaps field `dst`" in err and "20..23" in err for err in errors),
            errors,
        )

    def test_field_overlapping_fixed_mask_lo_fails(self) -> None:
        bad = VALID_ISA_TOML.replace(
            'name = "pred"\nword = "lo"\nlsb = 12\nwidth = 4',
            'name = "pred"\nword = "lo"\nlsb = 8\nwidth = 8',
        )
        _, errors = self._lint(bad)
        self.assertTrue(any("overlaps fixed `mask_lo`" in err for err in errors), errors)

    def test_field_overlapping_fixed_mask_hi_fails(self) -> None:
        bad = VALID_ISA_TOML.replace(
            'name = "mod_hi"\nword = "hi"\nlsb = 33\nwidth = 8',
            'name = "mod_hi"\nword = "hi"\nlsb = 2\nwidth = 6',
        )
        _, errors = self._lint(bad)
        self.assertTrue(any("overlaps fixed `mask_hi`" in err for err in errors), errors)

    def test_field_overlapping_reserved_control_bits_without_flag_fails(self) -> None:
        bad = VALID_ISA_TOML.replace(
            'name = "mod_hi"\nword = "hi"\nlsb = 33\nwidth = 8',
            'name = "mod_hi"\nword = "hi"\nlsb = 40\nwidth = 2',
        )
        _, errors = self._lint(bad)
        self.assertTrue(
            any("reserved scheduling control bits hi[63:41]" in err for err in errors),
            errors,
        )

    def test_field_bounds_and_invalid_word_fail(self) -> None:
        cases = [
            (
                "invalid_word",
                'name = "dst"\nword = "lo"\nlsb = 16\nwidth = 8',
                'name = "dst"\nword = "mid"\nlsb = 16\nwidth = 8',
                "invalid `word`",
            ),
            (
                "lsb_overflow",
                'name = "dst"\nword = "lo"\nlsb = 16\nwidth = 8',
                'name = "dst"\nword = "lo"\nlsb = 60\nwidth = 8',
                "exceeds 64-bit word boundary",
            ),
            (
                "zero_width",
                'name = "dst"\nword = "lo"\nlsb = 16\nwidth = 8',
                'name = "dst"\nword = "lo"\nlsb = 16\nwidth = 0',
                "invalid `width`",
            ),
            (
                "negative_lsb",
                'name = "dst"\nword = "lo"\nlsb = 16\nwidth = 8',
                'name = "dst"\nword = "lo"\nlsb = -1\nwidth = 8',
                "invalid `lsb`",
            ),
        ]
        for label, old, new, expected in cases:
            with self.subTest(case=label):
                _, errors = self._lint(VALID_ISA_TOML.replace(old, new))
                self.assertTrue(any(expected in err for err in errors), errors)


class LiveRepoAuditTests(unittest.TestCase):
    def test_live_fabimacptx_repo_passes(self) -> None:
        report = nv.run_audit(REPO_ROOT)
        self.assertTrue(report.ok, f"live repo audit failed: {report.errors}")
        self.assertGreater(report.tracked_files_checked, 0)
        self.assertEqual(
            report.gitignore_probes_checked,
            len(nv.GITIGNORE_REQUIRED_PROBES) + len(nv.GITIGNORE_ALLOWED_PROBES),
        )

    def test_cli_invocation_on_live_repo_succeeds(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            rc = nv.main(["--repo", str(REPO_ROOT)])
        self.assertEqual(rc, 0, stderr_buf.getvalue())
        self.assertIn("NV00 hygiene PASS", stdout_buf.getvalue())
        self.assertEqual(stderr_buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
