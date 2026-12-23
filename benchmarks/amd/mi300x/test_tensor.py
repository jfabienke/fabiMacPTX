# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline tests for the four-pointer launch, verification and cleanup."""
from pathlib import Path
import tempfile
import unittest

from hip_runtime import GUARD_BYTES
from test_mi300x_qualify import MockHipBackend, make_mi300x_device
import tensor


class TileHip(MockHipBackend):
    def launch_kernel(self, fn, grid, block, shared, stream, args):
        if (grid, block, shared, stream, len(args)) != ((1, 1, 1), (64, 1, 1), 0, 0, 4):
            raise ValueError("launch parameters")
        n = 16 if self.functions[fn].startswith("wmma") else 8
        self.memcpy_htod(args[3], b"D" * (64*n))
        if self.fault:
            index, offset = self.fault
            self.memcpy_htod(args[index] + offset, b"!")


class TestTensor(unittest.TestCase):
    def test_all_buffers_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, n in [("wmma_f16", 16), ("mma_bf16", 8)]:
                sizes = (512, 32*n, 64*n, 64*n)
                (root / f"{name}_42.bin").write_bytes(
                    b"".join(bytes([ch])*size for ch, size in zip(b"ABCD", sizes)))
                hip = TileHip(make_mi300x_device())
                self.assertTrue(tensor.trial(hip, root, name, 42)["exact"])
                for i, size in enumerate(sizes):
                    for offset in (-GUARD_BYTES, 0, size):
                        with self.subTest(name=name, i=i, offset=offset):
                            hip.fault = (i, offset)
                            with self.assertRaisesRegex(ValueError, "mismatch"):
                                tensor.trial(hip, root, name, 42)
                            self.assertFalse(hip.allocs or hip.modules)

    def test_reject_incomplete_report(self):
        rows = [dict(name=name, seed=seed, exact=True, guards=True, inputs_unchanged=True)
                for name, seed in sorted(tensor.CASES)]
        tensor.validate(dict(rows=rows))
        with self.assertRaises(ValueError):
            tensor.validate(dict(rows=rows[:-1] + rows[:1]))
        rows[-1]["exact"] = False
        with self.assertRaises(ValueError):
            tensor.validate(dict(rows=rows))
