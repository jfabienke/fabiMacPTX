"""Access checks for the two standalone bitonic sort paths."""
import unittest

import bitonic
import hardware


class BitonicTests(unittest.TestCase):
    def test_padding_and_unsigned_order(self):
        (_, _, _, shared, _), = hardware.fixtures(hardware.HERE, "h54a")
        (_, _, _, device, _), = hardware.fixtures(hardware.HERE, "h54b")
        keys = device["bufs"]["z"]["u32"]
        self.assertEqual(keys, shared["bufs"]["x"]["u32"][3:])
        self.assertLess(len(set(keys)), len(keys))
        self.assertEqual(sorted(keys), device["check"]["u32"])
        self.assertEqual(sorted(keys)[-2:], [0x80000000, 0xfffffffe])
        self.assertEqual(shared["check"]["u32"], [0xdeadbeef]*3+sorted(keys)+[0xdeadbeef]*2)
        self.assertEqual(device["check_buffers"]["w"]["u32"], [0xffffffff]*17)

    def test_global_passes_require_disjoint_pairs_and_complete_writes(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h54b")
        net = bitonic.Network(case)
        self.assertRaises(ValueError, net.finish, {"barriers": 22})
        self.assertRaises(ValueError, net.access, 0, 0, "w", 0, 4, 1)
        self.assertRaises(ValueError, net.access, 1, 1, "z", 4, 4, None)
        net = bitonic.Network(case)
        for stage in range(1, 22):
            reads = []
            for lane in range(32):
                for i, value in net.pending[stage, lane]:
                    if value is None:
                        reads.append(i)
            self.assertEqual(sorted(reads), list(range(64)))
        for (stage, lane), ops in list(net.pending.items()):
            for i, value in ops.copy():
                net.access(stage, lane, "z" if i < 47 else "w", (i % 47)*4, 4, value)
        net.finish({"barriers": 22})
        self.assertRaises(ValueError, net.finish, {"barriers": 21})
        self.assertRaises(ValueError, net.access, 0, 0, "w", 0, 4, 0xffffffff)
