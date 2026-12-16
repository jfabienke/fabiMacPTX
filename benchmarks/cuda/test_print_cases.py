"""Offline corruption tests for the one-lane printf contract."""
import struct
import unittest

import print_cases as pc


class PrintTests(unittest.TestCase):
    def make_log(self, label):
        item = pc.PRINTS[label]
        return pc.PrintLog(label, item.inputs(), [item.message])

    def test_literal_offsets_and_signed_fields(self):
        for label, base, words in (("if_true", 448, [23]), ("switch_F", 448, [380]),
                                   ("captured_counter", 448, [100, 7]),
                                   ("printf", 32, [0, 0, 0, 0xffffffed])):
            log = self.make_log(label)
            self.assertEqual(log.access(base, 4, 0x15, 0, 1), 0)
            for i, word in enumerate(words):
                log.access(base+4+4*i, 4, 0x45, None, word)
            self.assertEqual(log.complete(), struct.pack(f"<{1+len(words)}I", 1, *words))

    def test_reject_wrong_slot_duplicate_and_incomplete_records(self):
        log = self.make_log("if_handle")
        for args in ((448, 4, 0x15, 0, 2), (452, 4, 0x15, 0, 1), (448, 4, 0x15, 2, 1),
                     (452, 4, 0x45, None, 0)):
            self.assertRaises(ValueError, log.access, *args)
        log.access(448, 4, 0x15, 0, 1)
        log.access(452, 4, 0x45, None, 0)
        self.assertRaises(ValueError, log.complete)
        for args in ((448, 4, 0x15, 0, 1), (452, 4, 0x45, None, 0), (456, 4, 0x45, None, 99),
                     (460, 4, 0x45, None, 1), (456, 1, 0x45, None, 1), (456, 4, 5, None, 1)):
            self.assertRaises(ValueError, log.access, *args)

    def test_reject_extra_lanes_and_incorrect_strings(self):
        item = pc.PRINTS["printf"]
        self.assertRaises(ValueError, pc.PrintLog, "printf", item.inputs(), ["bad"])
        self.assertRaises(ValueError, pc.PrintLog, "printf", dict(item.inputs(), block=[2, 1, 1]),
                          [item.message])
        raw = ", ".join(map(str, pc.SIMPLE_FORMAT.encode()))
        module = f".global .align 1 .b8 $str[24] = {{{raw}}};\n".encode()
        pc.verify_strings(module, "printf")
        for bad in (module.replace(b"[24]", b"[25]"), module.replace(b"91,", b"90,"), module*2):
            self.assertRaises(ValueError, pc.verify_strings, bad, "printf")
