# SPDX-License-Identifier: MIT OR Apache-2.0
import struct
import unittest

import packed


class PackedTests(unittest.TestCase):
    def test_exact_updates(self):
        for op in packed.OPS:
            x, y, expected, _ = packed.buffers({"name": f"{op}_65536_packed"})
            a = struct.unpack_from("<256f", x)
            b = struct.unpack_from("<256f", y)
            for t in (1, 180):
                values = struct.unpack_from("<256f", expected(t))
                for u, v, result in zip(a, b, values):
                    if op == "mul":
                        ref = u**t * v
                    elif op == "add":
                        ref = v + t*u
                    else:
                        count = t * (12 if op == "chain" else 1)
                        ref = v + count if u == 1 else (-v-1 if count % 2 else v)
                    self.assertEqual(result, ref)

    def test_completeness(self):
        cases = [dict(name=f"{op}_{n}_{m}", input=n, output=n, unit_bytes=4, block=128,
                      grid=n//(128 if m == "scalar" else 512))
                 for op in packed.OPS for n in packed.SIZES for m in packed.MODES]
        rows = [dict(name=q["name"], batch=10, flops=packed.OPS[q["name"].split("_")[0]]*q["input"],
                     ns=[100]*packed.fp64.SAMPLES) for q in cases + cases[::-1]]
        report = dict(manifest=dict(cases=cases), rows=rows)
        packed.validate(report)
        cases[-1]["grid"] *= 4
        with self.assertRaises(ValueError):
            packed.validate(report)
        cases[-1]["grid"] //= 4
        rows.pop()
        with self.assertRaises(ValueError):
            packed.validate(report)
