"""One-warp grouped atomics and lane attribution."""
import struct
import unittest

import hardware
import warp_buckets


class BucketTests(unittest.TestCase):
    def test_distinct_ranges_and_signed_output(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h58b")
        keys = case["bufs"]["x"]["u32"]
        output = case["check"]["u32"]
        ends = case["check_buffers"]["w"]["u32"]
        self.assertEqual(sorted(output), list(range(32)))
        self.assertEqual(ends, [6, 13, 19, 26, 32])
        for bucket, (a, b) in enumerate(zip(case["bufs"]["w"]["u32"], ends, strict=True)):
            self.assertEqual(output[a:b], [i for i, key in enumerate(keys) if key == bucket])
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h58c")
        buffers, expected = hardware.reference.layout(case)
        self.assertEqual(struct.unpack("<5i", expected), (-18, 21, 7, -9, 33))
        values = struct.unpack("<32i", buffers["y"])
        self.assertTrue(all(values[i] < 0 for i in output[:6]))

    def test_filter_has_one_leader_and_discards_negative_values(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h58a")
        buffers, expected = hardware.reference.layout(case)
        src = struct.unpack("<32i", buffers["x"])
        self.assertEqual(list(struct.unpack("<16i", expected)), [v for v in src if v > 0])
        self.assertEqual(case["check_buffers"]["w"]["u32"], [16])
        for lane, offset, kind, value in [(3, 0, 0, 16), (1, 4, 0, 16), (1, 0, 7, 16), (1, 0, 0, 32)]:
            check = warp_buckets.Groups(warp_buckets.FILTER)
            check.access(lane, "x", 4*lane, 4, 5, None, None)
            self.assertRaises(ValueError, check.access, lane, "w", offset, 4, 0x15, kind, value)
            self.assertRaises(ValueError, check.finish)

    def test_one_atomic_per_group(self):
        check = warp_buckets.Groups(warp_buckets.MAP)
        check.access(0, "x", 0, 4, 5, None, None)
        check.access(0, "w", 0, 4, 0x15, 0, 6)
        self.assertRaises(ValueError, check.access, 0, "w", 0, 4, 0x15, 0, 6)

    def test_partition_has_two_disjoint_masks_and_three_updates(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h59a")
        self.assertEqual(case["check"]["u32"], [373, 430])
        self.assertEqual(case["check_buffers"]["w"]["u32"], [15])
        check = warp_buckets.Partition(case)
        self.assertRaises(ValueError, check.sync, range(32))
        for i in range(32):
            check.access(i, "x", 4*i, 4, 5, None, None)
        for parity in (0, 1):
            lanes = [i for i, x in enumerate(case["bufs"]["x"]["u32"]) if x % 2 == parity]
            for source in range(32):
                check.broadcast(lanes, source << 28)
            self.assertRaises(ValueError, check.broadcast, lanes, 0)
        check.access(1, "z", 4, 4, 0x15, 0, 430)
        check.access(0, "w", 0, 4, 0x15, 0, 15)
        check.access(0, "z", 0, 4, 0x15, 0, 373)
        self.assertRaises(ValueError, check.finish)
        self.assertRaises(ValueError, check.sync, range(31))
        check.sync(range(32))
        check.finish()
        self.assertRaises(ValueError, check.sync, range(32))

    def test_partition_rejects_wrong_members_and_non_broadcast(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h59a")
        check = warp_buckets.Partition(case)
        self.assertRaises(ValueError, check.broadcast, range(32), 0)
        self.assertRaises(ValueError, check.broadcast, next(iter(check.sources)), 1 << 38)
