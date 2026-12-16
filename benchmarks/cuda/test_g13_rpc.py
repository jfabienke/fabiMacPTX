"""Offline protocol, qualification and recorded evidence checks for OrbStack."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import g13_rpc as rpc
import run


class NativeBridgeTests(unittest.TestCase):
    def setUp(self):
        self.module = (run.HERE/"workloads/pointwise.ptx").read_bytes()
        self.case = json.loads(run.fixture("add", 1024)[0])
        self.session = rpc.Session(Path("cli"), self.module, "add", self.case, False)

    def test_strict_live_qualification(self):
        with (run.HERE/"results/m1-ultra-26B131.jsonl").open() as stream:
            shader = next(row["g13"]["hash"] for row in map(json.loads, stream)
                          if row["kernel"] == "add" and row["lanes"] == 1024)
        self.assertTrue(rpc.qualified("add", self.module, self.case, shader))
        self.assertFalse(rpc.qualified("add", self.module, self.case, "different"))
        self.assertFalse(rpc.qualified("add", self.module+b" ", self.case, shader))
        self.assertFalse(rpc.qualified("add", self.module, dict(self.case, grid=[5,1,1]), shader))
        self.assertFalse(rpc.qualified("unknown", self.module, self.case, shader))

    def test_reject_stale_handles_and_invalid_spans(self):
        req = self.session.request
        self.assertRaises(ValueError, req, rpc.LOAD, self.module+b" ")
        req(rpc.LOAD, self.module)
        handle = rpc.pack("Q", rpc.MODULE)
        self.assertRaises(ValueError, req, rpc.LOOKUP, handle+b"scale")
        req(rpc.UNLOAD, handle)
        self.assertRaises(ValueError, req, rpc.LOOKUP, handle+b"add")
        self.assertRaises(ValueError, req, rpc.ALLOC, rpc.pack("Q", rpc.LIMIT+1))
        ptr = req(rpc.ALLOC, rpc.pack("Q", 4))
        self.assertRaises(ValueError, req, rpc.UPLOAD, ptr+b"12345")
        req(rpc.FREE, ptr)
        self.assertRaises(ValueError, req, rpc.FREE, ptr)
        self.assertRaises(ValueError, req, rpc.DOWNLOAD, ptr+rpc.pack("I", 4))

    @patch("g13_rpc.evaluate")
    def test_validated_launch_returns_readback_and_rejects_rebinding(self, evaluate):
        req = self.session.request
        req(rpc.LOAD, self.module)
        req(rpc.LOOKUP, rpc.pack("Q", rpc.MODULE)+b"add")
        args = []
        for key in "xyz":
            ptr = req(rpc.ALLOC, rpc.pack("Q", 4096))
            req(rpc.UPLOAD, ptr+self.session.buffers[key])
            args.append(rpc.pack("I", 8)+ptr)
        args.extend(rpc.pack("II", 4, int(token[1:])) for token in self.session.args[3:])
        head = rpc.pack("Q7IQI", rpc.FUNCTION, 4,1,1,256,1,1,0,0,6)
        payload = head + b"".join(args)
        for bad in [payload[:-1], payload+b"x", payload[:8]+bytes(4)+payload[12:],
                    head+args[0]+args[0]+b"".join(args[2:]), payload[:-4]+bytes(4)]:
            self.assertRaises(ValueError, req, rpc.ASYNC, bad)
        evaluate.assert_not_called()
        evaluate.return_value = (dict(self.session.buffers, z=self.session.expected), {"tier": "O3"})
        req(rpc.ASYNC, payload)
        self.assertEqual(req(rpc.DOWNLOAD, args[2][4:]+rpc.pack("I", 4096)), self.session.expected)
        self.assertRaises(ValueError, req, rpc.ASYNC, payload)
        evaluate.assert_called_once()

    def test_recorded_progress_uses_matching_complete_modules(self):
        previous = set()
        identities = {}
        for step, count in [("orbstack", 10), ("lazy", 11), ("vector", 11), ("barrier", 12),
                            ("geometry", 13), ("g13-sim", 13), ("g13-live", 9)]:
            with (run.HERE/f"results/m25-{step}.jsonl").open() as stream:
                rows = [r for r in map(json.loads, stream) if not r["isolated"]]
            names = {r["entry"] for r in rows}
            self.assertEqual(len(names), len(rows))
            checked = {r["entry"] for r in rows if r["ok"]}
            self.assertEqual(len(checked), count)
            if step == "g13-live":
                self.assertEqual(names, set(run.OPS))
            else:
                self.assertEqual(len(names), 13)
                self.assertTrue(previous <= checked)
            previous = checked
            for row in rows:
                key = (row["ptx_sha256"], row["case_sha256"], row["expected_sha256"])
                self.assertEqual(identities.setdefault(row["entry"], key), key)
                if row["ok"]:
                    self.assertTrue(row["device"]["guards"])
                    self.assertEqual(row["output_sha256"], row["expected_sha256"])
                if step == "g13-live":
                    live = row["native"]["live"]
                    self.assertTrue(live["ok"] and live["guards"])
                    self.assertEqual((live["mismatches"], live["live_ulp"], live["rc_delta"]), (0,0,0))
