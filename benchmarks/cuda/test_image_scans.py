"""Check the scan references by reversing inclusive sums."""
import unittest

import hardware
import silicon


class ImageScanTests(unittest.TestCase):
    def test_horizontal_scan_carries_across_warps(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h57a")
        source = hardware.reference.pack(case["bufs"]["x"])
        sums = case["check"]["u32"]
        self.assertEqual(bytes(a-b for a, b in zip(sums, [0]+sums[:-1], strict=True)), source)
        self.assertTrue(case["zero_shared"])

    def test_vertical_scan_carries_across_all_bands(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h57b")
        sums = case["check"]["u32"]
        self.assertEqual(len(sums), 1080*32)
        decoded = [a-b for a, b in zip(sums, [0]*32+sums[:-32], strict=True)]
        self.assertEqual(decoded, case["bufs"]["z"]["u32"])

    def test_xor_three_requires_reviewed_mode_and_all_lanes(self):
        code = bytes.fromhex("6f1556364010 3800 8800")
        self.assertRaises(ValueError, silicon.decode, code, 32, 4)
        word = silicon.decode(code, 32, 4, row_scan=True)[0][1]
        self.assertEqual(silicon.shuffle_sources(word, range(32)), tuple(i ^ 3 for i in range(32)))
        self.assertRaises(ValueError, silicon.shuffle_sources, word, range(31))
        for mode in (2, 3):
            invalid = (word ^ ((mode ^ 1) << 38)).to_bytes(6, "little")+code[6:]
            self.assertRaises(ValueError, silicon.decode, invalid, 32, 4, row_scan=True)
