#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Determinism and full source-form accounting tests for AMD02 (tools/amd-isa-gen/generate.py)."""

from __future__ import annotations

import unittest
from pathlib import Path

from generate import generate_all

REPO_ROOT = Path(__file__).resolve().parents[2]
REFS_AMD = REPO_ROOT / "refs" / "amd"
GEN_DIR = REPO_ROOT / "crates" / "amd-isa" / "src" / "generated"


class Amd02GeneratorTests(unittest.TestCase):
    def test_two_regenerations_are_byte_identical(self) -> None:
        first = generate_all(REFS_AMD)
        second = generate_all(REFS_AMD)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first.keys()), ["cdna3.rs", "cdna4.rs", "mod.rs", "rdna4.rs"])

    def test_checked_in_files_match_fresh_generation(self) -> None:
        fresh = generate_all(REFS_AMD)
        for name, content in fresh.items():
            path = GEN_DIR / name
            self.assertTrue(path.is_file(), f"missing generated file {path}")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                content,
                f"checked-in {path} differs from fresh generation",
            )


if __name__ == "__main__":
    unittest.main()
