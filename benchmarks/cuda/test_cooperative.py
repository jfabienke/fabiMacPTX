"""Check the ordered two-tile fixtures and fail-closed replay without a GPU."""
import struct
import unittest

import cooperative
import hardware


class CooperativeTests(unittest.TestCase):
    def test_nonuniform_reductions_cover_all_sizes(self):
        cases = dict(cooperative.cases())
        self.assertEqual(len(cases), 12)
        for group in hardware.COHORTS:
            if group.startswith("h69") or group == "h70c":
                (_, name, _, case, _), = hardware.fixtures(hardware.HERE, group)
                self.assertEqual(cases.pop(name), case)
        self.assertFalse(cases)
        for name, case in cooperative.cases():
            replay = cooperative.Replay(name, case)
            n = replay.threads
            expected = {128: 8297, 256: 22766, 512: 70134, 1024: 238590}[n]
            self.assertEqual(sum(replay.totals), expected)
            self.assertEqual(len(set(replay.totals)), n//32)
            fmt = "<d" if replay.stride == 8 else "<f" if "f32" in case["check"] else "<I"
            data, output = hardware.dynamic_layout(case)
            self.assertEqual(output, struct.pack(fmt, expected))
            self.assertEqual(sum(x for x, in struct.iter_unpack(fmt, data["x"])), expected)

    def test_reject_incomplete_and_wrong_phase_transfers(self):
        name, case = next(cooperative.cases())
        replay = cooperative.Replay(name, case)
        off = replay.scratch
        value = replay.totals[0]
        self.assertRaises(ValueError, replay.access, 1, 1, off, value)
        self.assertRaises(ValueError, replay.access, 1, 0, off, value+1)
        replay.access(1, 0, off, value)
        self.assertRaises(ValueError, replay.access, 1, 0, off, value)
        self.assertRaises(ValueError, replay.access, 2, 0, off, None)
        replay.access(2, 32, off, None)
        self.assertRaises(ValueError, replay.fence, 2, 1, range(16), False)
        self.assertRaises(ValueError, replay.fence, 2, 0, range(32), False)
        self.assertRaises(ValueError, replay.memory, 1, 1, "x", 0, False)
        self.assertRaises(ValueError, replay.memory, 3, 0, "z", 0, True)
        self.assertRaises(ValueError, replay.finish)
        self.assertRaises(ValueError, cooperative.Replay, name, dict(case, grid=[2, 1, 1]))
