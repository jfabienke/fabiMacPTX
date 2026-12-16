"""No device required. Exercise the private-frame and device-tile boundaries."""
from collections import Counter
import struct
import unittest

import hardware
import newton
import silicon
import spill


class SpillTests(unittest.TestCase):
    def test_newton_midpoint_and_private_storage(self):
        for bounds in [(0., 2.), (1., 1.)]:
            inputs = newton.case(bounds)
            buf, ranges, expected = silicon.arena(inputs)
            point = sum(bounds)/2
            self.assertEqual((point-1)**2, 0)
            self.assertEqual(struct.unpack_from("<dd", expected, ranges["a"][0]), (point, point))
            self.assertEqual(struct.unpack_from("<I", expected, ranges["z"][0]), (1,))
        abi = dict(module_arena=True, scratch_stride=70944, cta_stride=0, arena_bytes=72992,
                   param_hex=struct.pack("<QQddI", 256, 1024, 0., 2., 2).hex())
        self.assertRaises(ValueError, newton.Replay, abi, inputs, ranges, len(buf))
        frame = newton.Replay(abi, newton.case((0., 2.)), ranges, len(buf))
        counts = Counter()
        for off, store, spill_slot in [(frame.params, 0, False), (frame.private, None, False),
                                       (frame.private+frame.local_bytes, 1, False), (72992, 0, True)]:
            self.assertRaises(ValueError, frame.memory, off, store, spill_slot, counts)
        frame.memory(72988, 42, True, counts)
        self.assertEqual(frame.memory(72988, None, True, counts), 42)

    def test_sobol_private_slots_reject_aliases_and_uninitialized_reads(self):
        for group, bits, stride in [("h71a", 32, 940), ("h71b", 64, 1764)]:
            _, _, _, case, _ = next(hardware.fixtures(hardware.HERE, group))
            mem, ranges, _ = silicon.arena(case)
            private = ((len(mem)+12+255) & ~255)+512
            data = struct.pack("<QQI", ranges["z"][0], ranges["states"][0], 43)
            abi = dict(module_arena=True, cta_stride=0, param_hex=data.hex(),
                       scratch_stride=stride, arena_bytes=private+16*stride)
            replay = spill.SobolDraw(abi, case, ranges, len(mem), bits)
            counters = Counter()
            slot = private+2*replay.state
            self.assertRaises(ValueError, replay.memory, 0, slot, None, True, counters)
            replay.memory(0, slot, 123, True, counters)
            self.assertEqual(replay.memory(0, slot, None, True, counters), 123)
            self.assertRaises(ValueError, replay.memory, 1, slot, None, True, counters)
            self.assertRaises(ValueError, replay.memory, 0, private, 7, True, counters)
            self.assertRaises(ValueError, replay.memory, 0, private, 7, False, counters)
            self.assertRaises(ValueError, replay.memory, 0, replay.params, 0, False, counters)
            self.assertRaises(ValueError, replay.finish, counters)
            abi["arena_bytes"] -= 4
            self.assertRaises(ValueError, spill.SobolDraw, abi, case, ranges, len(mem), bits)

    def test_radix_sweep_rejects_bad_publishers_and_rank_races(self):
        _, _, _, case, _ = next(hardware.fixtures(hardware.HERE, "h28a"))
        _, ranges, _ = silicon.arena(case)
        sweep = spill.RadixSweep(case, ranges)
        off = ranges["look"][0]
        self.assertRaises(ValueError, sweep.access, 2, 1, "look", off, 0x45, None, 0x40000002)
        sweep.access(2, 0, "look", off, 0x45, None, 0x40000002)
        self.assertRaises(ValueError, sweep.access, 9, 0, "look", off, 0x45, None, 0x80000003)
        self.assertTrue(sweep.access(9, 0, "look", off, 0x45, None, 0x80000002))
        self.assertRaises(ValueError, sweep.access, 9, 0, "look", off, 0x45, None, 0x80000002)
        destinations = set()
        self.assertEqual(sweep.atomic(8, 2, 0, 0, 3, 5, destinations), (8, 5))
        self.assertRaises(ValueError, sweep.atomic, 8, 7, 0, 0, 2, 8, destinations)
        self.assertRaises(ValueError, sweep.atomic, 8, 32, 0, 0, 2, 8, set())
        self.assertRaises(ValueError, sweep.atomic, 3, 0, 31740, 9, 1, 0, set())

    def test_histogram_requires_one_lock_owner_and_ordered_word_pairs(self):
        case = dict(grid=[1, 1, 1], block=[128, 1, 1],
                    params=[{"buf": "z"}, {"buf": "x"}, {"u64": 2048},
                            {"u32": 0}, {"u32": 32}, {"u8": 0}])
        bins = spill.RadixBins(case, {"x": (8192, 16384), "z": (0, 8192)})
        self.assertRaises(ValueError, bins.exchange, 6, 3, 2, 1)
        self.assertRaises(ValueError, bins.exchange, 5, 2, 2, 1)
        self.assertEqual(bins.exchange(5, 3, 2, 1), 0)
        self.assertRaises(ValueError, bins.word, 5, 3, 40, 4, False)
        bins.event(5, 3, "fence")
        bins.word(5, 3, 40, 4, False)
        self.assertRaises(ValueError, bins.word, 5, 3, 40, 4, True)
        with self.assertRaisesRegex(ValueError, "split histogram update"):
            bins.word(5, 3, 133*8+4, 4, False)

    def test_parameter_sum_cannot_read_the_trailer_or_repeat_an_input(self):
        data = bytes(range(256))*16
        case = dict(grid=[1, 1, 1], block=[1, 1, 1], params=[{"bytes": list(data)}, {"buf": "z"}])
        abi = dict(module_arena=True, scratch_stride=0, cta_stride=0, arena_bytes=32776,
                   param_hex=(data+struct.pack("<Q", 256)).hex())
        args = (case, {"z": (256, 260)}, 516, 1024)
        region = spill.LargeParameters(abi, *args)
        self.assertEqual(region.read(region.params-4, 4), 0)
        self.assertEqual(region.read(region.params, 4), 0x03020100)
        self.assertEqual(region.read(region.params+4096, 4), 256)
        for offset in (760, 768-4, 770, region.params, 32776):
            self.assertRaises(ValueError, region.read, offset, 4)
        for changes in (dict(param_hex="00"), dict(arena_bytes=32780), dict(scratch_stride=4)):
            self.assertRaises(ValueError, spill.LargeParameters, dict(abi, **changes), *args)

    def test_partial_frames_have_lane_local_ownership_and_initialization(self):
        frames = spill.Frames(0xfffffff8, 8)
        low, high = frames.low, frames.high
        self.assertEqual(low[:2], [0xfffffff8, 0])
        self.assertEqual(high[:2], [0, 1])
        values = list(range(32))
        slot = [1]*32
        frames.transfer(low, high, slot, [2, 5], values, None)
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            frames.transfer(low, high, slot, range(32), None, [None]*32)
        result = frames.transfer(low, high, slot, [2, 5], None, [99]*32)
        self.assertEqual(result[:6], [99, 99, 2, 99, 99, 5])
        with self.assertRaisesRegex(ValueError, "cross-lane"):
            frames.transfer(low[::-1], high, slot, range(32), values, None)
        for indices in ([2]*32, [0]+slot[1:]):
            with self.assertRaisesRegex(ValueError, "invalid frame slot"):
                frames.transfer(low, high, indices, range(32), values, None)
        frames.transfer(low, high, slot, range(32), values, None)
        values[2] = 0
        self.assertEqual(frames.transfer(low, high, slot, range(32), None, None)[2], 2)

    def setUp(self):
        self.case = dict(grid=[1, 1, 1], block=[256, 1, 1],
                         params=[{"buf": "x"}, {"buf": "z"}, {"u64": 0}, {"u64": 0},
                                 {"u64": 521}, {"u32": 0}, {"u32": 32}, {"u8": 0}])
        self.ranges = {"x": (256, 2340), "z": (3072, 5156)}
        self.abi = dict(module_arena=True, scratch_stride=12804, cta_stride=34048,
                        param_hex=struct.pack("<5QIIB", 256, 3072, 0, 0, 521, 0, 32, 0).hex(),
                        arena_bytes=3318016)

    def tile(self, **changes):
        return spill.RadixTile(self.abi | changes, self.case, self.ranges, 5412, 12804)

    def test_layout_and_padding_are_protected(self):
        for changes in (dict(param_hex="00"), dict(arena_bytes=3318015),
                        dict(cta_stride=33856), dict(scratch_stride=12800)):
            with self.assertRaisesRegex(ValueError, "bindings"):
                self.tile(**changes)
        tile = self.tile()
        self.assertEqual(tile.access(0, tile.params, 4), 256)
        with self.assertRaisesRegex(ValueError, "indirect parameters"):
            tile.access(0, tile.params, 4, 17)
        for address in (tile.params-4, tile.params+48, tile.shared-4,
                        tile.shared+33856, tile.private):
            with self.assertRaisesRegex(ValueError, "out of device tile"):
                tile.access(0, address, 4, 0)

    def test_mixed_width_tile_conflicts_require_a_barrier(self):
        tile = self.tile()
        at = tile.shared+33852
        tile.access(1, at, 2, 0xabcd)
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            tile.access(1, at, 4)
        tile.access(1, at+2, 2, 0x1234)
        with self.assertRaisesRegex(ValueError, "unfenced"):
            tile.access(32, at, 4)
        tile.barrier()
        self.assertEqual(tile.access(32, at, 4), 0x1234abcd)
        with self.assertRaisesRegex(ValueError, "unfenced"):
            tile.access(1, at+2, 2, 0)
        tile.barrier()
        tile.access(1, at, 4, 0)
        self.assertEqual(tile.access(1, at+2, 2), 0)
