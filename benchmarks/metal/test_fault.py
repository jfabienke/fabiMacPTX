import unittest

from fault import describe, read_fault


class FaultReportTest(unittest.TestCase):
    def test_incident_without_mappings(self):
        report = ('{}\n{"analysis":{"bif0_fault":'
                  '{"address":90227638144,"requestor":163,"is_read":false}}}')
        result = describe(read_fault(report), [])
        self.assertEqual(result["page_16k"], "0x1501fc4000")
        self.assertEqual(result["offset_in_page"], "0x3f80")
        self.assertEqual(result["access"], "write")
        self.assertEqual(result["asahi_g13_hint"], "dCDM_KS(1)")
        self.assertEqual(result["ranges"], {})

    def test_adjacent_mappings_and_unknown_requestor(self):
        fault = {"address": 0x8000, "requestor": 0, "is_read": True}
        result = describe(fault, [("cdm", 0x4000, 0x4000), ("aux", 0x8000, 0x4000)])
        self.assertFalse(result["ranges"]["cdm"]["contains_address"])
        self.assertTrue(result["ranges"]["aux"]["contains_address"])
        self.assertIsNone(result["asahi_g13_hint"])
        with self.assertRaises(ValueError):
            describe(fault, [("aux", 1 << 64, 1)])
