# SPDX-License-Identifier: MIT OR Apache-2.0
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import fp64
from test_mi300x_qualify import MockHipBackend, make_mi300x_device


class AddBackend(MockHipBackend):
    def launch_kernel(self, func, grid, block, shared, stream, args):
        self.launch_count += 1
        size = grid[0]*block[0]
        x, y = args
        fmt = f"<{size}d"
        a, b = [struct.unpack(fmt, self.memcpy_dtoh(ptr, 8*size)) for ptr in args]
        self.memcpy_htod(y, struct.pack(fmt, *(v+w for v, w in zip(a, b))))
        if self.launch_count == 3 and self.fault:
            addr = {"guard": y-1, "input": x, "output": y}[self.fault]
            self.memcpy_htod(addr, b"\x00" if self.fault == "guard" else struct.pack("<d", 100.0))


class Fp64Tests(unittest.TestCase):
    @patch.object(fp64, "SAMPLES", 2)
    def test_accumulation_and_corruption(self):
        for fault in (None, "guard", "input", "output"):
            hip = AddBackend(make_mi300x_device(), fault)
            case = dict(name="add", grid=1, input=128, output=128)
            if fault:
                with self.assertRaises(ValueError):
                    fp64.measure(hip, None, case)
            else:
                result = fp64.measure(hip, None, case)
                self.assertEqual(len(result["ns"]), 2)
                self.assertEqual(hip.launch_count, 51)
            self.assertFalse(hip.allocs or hip.streams or hip.modules or hip.events)

    def test_heat_halo_and_multiply(self):
        x, _, heat, ops = fp64.buffers(dict(name="heat", output=32))
        self.assertEqual((len(x), ops), (34*8, 128))
        a = struct.unpack("<34d", x)
        self.assertEqual(struct.unpack("<32d", heat(3)), tuple(
            (a[i] + 2*a[i+1] + a[i+2])/4 for i in range(32)))
        _, _, product, _ = fp64.buffers(dict(name="multiply", output=32))
        self.assertEqual(struct.unpack_from("<4d", product(3)), (-1, 0.25, 3, -0.5))

    def test_report_rejects_missing_reverse_trial(self):
        path = Path(__file__).parent / "results/mi350x-p2-2026-12-20/results.json"
        report = json.loads(path.read_text())
        fp64.validate(report)
        report["rows"].pop()
        with self.assertRaises(ValueError):
            fp64.validate(report)
