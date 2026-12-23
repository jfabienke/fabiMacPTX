# SPDX-License-Identifier: MIT OR Apache-2.0
import struct
import unittest
from unittest.mock import patch

import throughput as t
from test_mi300x_qualify import MockHipBackend, make_mi300x_device


class ThroughputTests(unittest.TestCase):
    def test_logical_bytes_and_fma_count(self):
        self.assertEqual(t.rate("copy_kir", 10**9, .001), {"TB/s": 2})
        self.assertEqual(t.rate("accumulate_uint4", 10**9, .001), {"TB/s": 3})
        self.assertEqual(t.rate("fp64_8", 8 * 10**6, .001), {"TFLOP/s": 16.384})
        for bad in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                t.rate("copy_kir", 1, bad)

    def test_oracles(self):
        x, y = t.pattern("accumulate_kir", 240)
        value, = struct.unpack_from("<I", x)
        self.assertEqual(struct.unpack_from("<I", y)[0], (0x5a5a5a5a + 240 * value) % 2**32)
        for c in t.CHAINS:
            x, y = t.pattern(f"fp64_{c}", 1)
            self.assertEqual(struct.unpack_from("<d", x, 64)[0], 1)
            self.assertEqual(struct.unpack_from("<d", y, 64)[0], c*t.STEPS + c*(c+1)//2)

    @patch.object(t, "BATCH", 1)
    @patch.object(t, "SAMPLES", 2)
    def test_timing_validation_and_cleanup(self):
        for fault in (None, "post_timing_corrupt", "corrupt_y_post_guard", "mutate_x_input"):
            hip = MockHipBackend(make_mi300x_device(), fault)
            if fault:
                with self.assertRaises(ValueError):
                    t.measure(hip, "copy_kir", t.MIB)
            else:
                result = t.measure(hip, "copy_kir", t.MIB)
                self.assertEqual(result["ns"], [8000, 8000])
            self.assertFalse(hip.allocs or hip.streams or hip.modules or hip.events)
