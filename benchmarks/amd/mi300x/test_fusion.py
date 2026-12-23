# SPDX-License-Identifier: MIT OR Apache-2.0
import struct
import unittest
from unittest.mock import patch

import fp64
import fusion
from test_mi300x_qualify import MockHipBackend, make_mi300x_device


class Chain(MockHipBackend):
    def launch_kernel(self, func, grid, block, shared, stream, args):
        self.launch_count += 1
        n = grid[0]*block[0]*4
        fmt = f"<{n}f"
        a, b = [struct.unpack(fmt, self.memcpy_dtoh(ptr, 4*n)) for ptr in args]
        y = [x*(x+x*v)+x for x, v in zip(a, b)]
        self.memcpy_htod(args[1], struct.pack(fmt, *y))


class FusionTests(unittest.TestCase):
    @patch.object(fp64, "SAMPLES", 2)
    def test_timing_unit_is_one_chain(self):
        for count in fusion.LENGTHS:
            hip = Chain(make_mi300x_device())
            case = dict(name=f"chain{count}_512_separate", grid=1, block=128, input=512,
                        output=512, unit_bytes=4, launches=count)
            row = fp64.measure(hip, None, case, fusion.buffers, count)
            self.assertEqual(row["flops"], 4*count*512)
            self.assertEqual(hip.launch_count, 51*count)
            self.assertFalse(hip.allocs or hip.streams or hip.modules or hip.events)
            with self.assertRaises(ValueError):
                fp64.measure(hip, None, case, fusion.buffers, 1)

    def test_requires_matching_dispatch_counts(self):
        cases = [dict(name=f"chain{k}_{n}_{m}", grid=n//512, block=128, input=n,
                      output=n, unit_bytes=4, launches=k if m == "separate" else 1)
                 for k in fusion.LENGTHS for n in fusion.SIZES for m in fusion.MODES]
        fusion.check_cases(cases)
        cases[0]["launches"] = 1
        with self.assertRaises(ValueError):
            fusion.check_cases(cases)
