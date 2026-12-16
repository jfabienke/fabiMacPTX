"""Cross-check spectral and quasi-random reference vectors."""
import math
import unittest

import hardware
import silicon


class TransformTests(unittest.TestCase):
    def test_sobol_state_records_match_points_and_lane_ownership(self):
        (_, _, _, samples, _), = hardware.fixtures(hardware.HERE, "h52c")
        for group, bits in [("h67a", 32), ("h67b", 64)]:
            (_, _, _, case, _), = hardware.fixtures(hardware.HERE, group)
            expected = case["check"]["u32"]
            stride = (bits+3)*(bits//32)
            for lane in range(32):
                memory = {}
                for buf, offset, word in silicon.sobol_accesses(bits, lane):
                    if buf == "x":
                        self.assertIsNone(word)
                        continue
                    index = offset//4
                    self.assertEqual(index//stride % 32, lane)
                    if word is None:
                        self.assertIn(index, memory)
                    else:
                        memory[index] = word
                self.assertEqual(len(memory), stride*2)
                for index, value in memory.items():
                    self.assertEqual(value, expected[index])
                for dim in range(2):
                    start = (dim*32+lane)*stride
                    self.assertEqual(expected[start], lane*3)
                    point = samples["check"]["f32"][dim*128+lane*3]
                    self.assertEqual(expected[start+2*(bits//32)-1], int(point*2**32))

    def test_walsh_outputs_match_radix_two_butterflies(self):
        for label, _, _, case, _ in hardware.fixtures(hardware.HERE, "h52a"):
            data = case["bufs"]["x"]["f32"].copy()
            for step in ([32, 64] if label == "walsh_stage" else [1, 2, 4, 8, 16, 32, 64]):
                for i in range(len(data)):
                    if i & step == 0:
                        a, b = data[i], data[i+step]
                        data[i], data[i+step] = a+b, a-b
            self.assertEqual(data, case["check"]["f32"])

    def test_haar_round_trip_all_levels(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h52b")
        coeff = case["check"]["f32"]
        self.assertEqual(case["params"][1:3], [{"buf": "z"}]*2)
        decoded = coeff[:1]
        for n in (1, 2, 4, 8, 16, 32):
            decoded = [v/math.sqrt(2) for a, d in zip(decoded, coeff[n:2*n], strict=True)
                       for v in (a+d, a-d)]
        for actual, expected in zip(decoded, case["bufs"]["x"]["f32"], strict=True):
            self.assertAlmostEqual(actual, expected, delta=0.00002)

    def test_sobol_directions_and_incremental_recurrence(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h52c")
        for dim in range(2):
            directions = case["bufs"]["x"]["u32"][32*dim:32*(dim+1)]
            values = case["check"]["f32"][128*dim:128*(dim+1)]
            self.assertEqual(sorted(values), [i/128 for i in range(128)])
            v = 0
            for i, point in enumerate(values):
                if i:
                    v ^= directions[(i & -i).bit_length()-1]
                self.assertEqual(point, v/2**32)
