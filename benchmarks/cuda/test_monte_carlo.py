"""XORWOW sequence and full-output controls, independent of a GPU."""
import math
import struct
import unittest

import monte_carlo


class MonteCarloTests(unittest.TestCase):
    def test_subsequence_jump_matches_first_matrix_column(self):
        first = monte_carlo.subsequence()[0].to_bytes(20, "little")
        self.assertEqual(struct.unpack("<5I", first),
                         (850664906, 2293210629, 1517805917, 1215500405, 1612415445))

    def test_seed_one_includes_hits_and_misses_in_both_launches(self):
        for lanes, hits in [(1, [1, 1, 0, 1, 1, 1, 1, 0]), (4, [1, 1, 1, 0, 1, 1, 1, 0])]:
            case = monte_carlo.pi_case(lanes)
            points = case["check_buffers"]["a"]["f32"]
            self.assertEqual([int(math.hypot(*points[i:i+2]) <= 1) for i in range(0, 16, 2)], hits)
            self.assertEqual(case["check_buffers"]["b"]["f32"], hits)
            self.assertEqual(case["check"]["f32"], [sum(hits)])
        stores = list(monte_carlo.pi_events())
        self.assertEqual(len(stores), 25)
        self.assertEqual(stores[-1], ("z", 0, 0x15, 3, 0x40c00000, 0))
