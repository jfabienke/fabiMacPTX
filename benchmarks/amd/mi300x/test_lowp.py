# SPDX-License-Identifier: MIT OR Apache-2.0
import struct
import unittest

import lowp


class LowPrecisionTests(unittest.TestCase):
    def test_sweeps_and_precisions(self):
        cases = [dict(name=f"gemm_{n}_{fmt}", n=n, input=n*n*b//4, output=n*n*4,
                      block=64, grid=n*n//256, unit_bytes=1)
                 for n in lowp.SIZES for fmt, (_, b, _) in lowp.FORMATS.items()]
        rows = [dict(name=c["name"], batch=1, ns=[123]*lowp.fp64.SAMPLES, flops=2*c["n"]**3)
                for c in cases + cases[::-1]]
        report = dict(manifest=dict(cases=cases), rows=rows)
        lowp.validate(report)
        cases[-1]["input"] += 1
        with self.assertRaises(ValueError):
            lowp.validate(report)
        cases[-1]["input"] -= 1
        rows[-1]["ns"][0] = 0
        with self.assertRaises(ValueError):
            lowp.validate(report)

    def test_reference(self):
        for integer in (True, False):
            n = 64
            data = lowp.expected(n, integer)
            for i in range(n):
                k = (131*i-1) % n
                for j in range(n):
                    value, = struct.unpack_from("<i" if integer else "<f", data, 4*(i*n+j))
                    self.assertEqual(value, -1 if (k*71+13*j+k*j) % 17 < 8 else 1)
