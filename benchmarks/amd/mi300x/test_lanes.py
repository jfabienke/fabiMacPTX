# SPDX-License-Identifier: MIT OR Apache-2.0
import struct
import unittest

import lanes


class LaneTests(unittest.TestCase):
    def test_wrapping_half_wave_reference(self):
        for width in (32, 64):
            data, initial, result, n = lanes.buffers({"name": f"sum{width}_65536_register"})
            self.assertEqual(len(initial), n*4)
            x = struct.unpack_from("<256I", data)
            y = struct.unpack_from("<256I", result(1))
            for i, v in enumerate(y):
                start = i//width*width
                self.assertEqual(v, sum(x[start:start+width]) % (1 << 32))
            if width == 32:
                self.assertNotEqual(y[0], y[32])

    def test_paired_controls(self):
        cases = [dict(name=f"sum{w}_{n}_{m}", input=n, output=n, block=256, grid=n//256,
                      metric="elements", unit_bytes=4)
                 for w in (32, 64) for n in lanes.SIZES for m in lanes.MODES]
        rows = [dict(name=q["name"], elements=q["input"], batch=10, ns=[1]*lanes.fp64.SAMPLES)
                for q in cases+cases[::-1]]
        report = dict(manifest=dict(cases=cases), rows=rows)
        lanes.validate(report)
        rows.pop()
        with self.assertRaises(ValueError):
            lanes.validate(report)
