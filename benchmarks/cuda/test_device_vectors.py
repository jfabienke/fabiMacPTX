"""Check the heap replay contract without a GPU or a CUDA installation."""
from collections import Counter
import unittest

import device_vectors as vectors
import hardware


class DeviceVectorTests(unittest.TestCase):
    def fixture(self, suffix):
        (_, name, _, case, _), = hardware.fixtures(hardware.HERE, "h66"+suffix)
        return name, case

    def test_create_requires_fences_and_ordered_slot_claims(self):
        name, case = self.fixture("a")
        counts = Counter()
        for bad in (("cas", vectors.HEAP+4, 1, 0), ("cas", vectors.HEAP, 0, 1)):
            self.assertRaises(ValueError, vectors.Replay(name, case).event, bad)
        replay = vectors.Replay(name, case)
        self.assertEqual(replay.memory(vectors.HEAP, 0x15, 3, (1, 0), counts), 1)
        self.assertEqual(counts["occupied"], 1)
        self.assertRaises(ValueError, replay.event, ("cas", vectors.HEAP+4, 1, 0))

    def test_push_checks_every_heap_byte_and_virtual_method(self):
        name, case = self.fixture("b")
        counts = Counter()
        replay = vectors.Replay(name, case)
        replay.event(("z", 0, None))
        replay.event(("z", 4, None))
        for off, expected in [(vectors.OBJECT, 64), (vectors.OBJECT+4, 0), (80, 5), (84, 0),
                              (vectors.OBJECT+16, vectors.DATA), (vectors.OBJECT+20, 0)]:
            self.assertEqual(replay.memory(off, 5, None, (), counts), expected)
        self.assertEqual(replay.memory(vectors.OBJECT+24, 0x15, 0, (1,), counts), 1)
        self.assertEqual(replay.memory(vectors.DATA+8, 0x45, None, (0,), counts), 73)
        replay.finish(counts)
        replay.heap[-1] ^= 1
        self.assertRaises(ValueError, replay.finish, counts)

    def test_reject_misbound_pointer_and_truncated_heap(self):
        name, case = self.fixture("c")
        self.assertRaises(ValueError, vectors.Replay, name, dict(case, params=case["params"][::-1]))
        case["check_globals"]["__kir_heap"]["zeros"] -= 4
        self.assertRaises(ValueError, vectors.Replay, name, case)

    def test_placement_needs_both_barriers_and_distinct_tables(self):
        for suffix, table in [("e", 64), ("f", 160)]:
            name, case = self.fixture(suffix)
            replay = vectors.Replay(name, case)
            replay.event(("shared_store", 0, table))
            self.assertRaises(ValueError, replay.finish, Counter())
            self.assertEqual(list(vectors.events(name)).count("sync"), 2)
            self.assertRaises(ValueError, vectors.Replay, name, dict(case, globals={}))
