# SPDX-License-Identifier: MIT OR Apache-2.0
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_corpus as runner
from test_mi300x_qualify import MockHipBackend


class ReplayTest(unittest.TestCase):
    def test_two_stages_restore_and_detect_failures(self):
        with tempfile.TemporaryDirectory() as work, patch.object(runner, "ROOT", Path(work)):
            case = Path(work) / "000"
            case.mkdir()
            (case / "launch.txt").write_text("entry kir_main\nbuffer 0 global 2\n"
                                             "dispatch 1 64 p0+1 7\ndispatch 1 64 p0+1 8\n")
            (case / "0.in").write_bytes(b"AB")
            (case / "0.out").write_bytes(b"AC")
            item = dict(index=0, files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in case.iterdir()})
            hip = MockHipBackend(None)

            def launch(calls, events):
                base = next(iter(hip.allocs))
                self.assertEqual(len(events), 3)
                self.assertEqual(calls[0][-1], [base+257, 7])
                self.assertEqual(calls[1][-1], [base+257, 8])
                self.assertEqual(hip.memcpy_dtoh(base+256, 2), b"AB")
                hip.memcpy_htod(base+257, b"C")

            result = runner.run_case(hip, item, launch, time_replay=True)
            self.assertEqual(len(result["replay_ns"]), runner.SAMPLES)
            self.assertGreater(min(result["replay_ns"]), 0)
            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["samples_us"], [[8, 8]] * runner.SAMPLES)
            self.assertEqual(result["median_us"], 16)
            result = runner.run_case(hip, item, lambda *_: None)
            self.assertEqual(result["bad_runs"], runner.SAMPLES+1)
            self.assertEqual(result["status"], "mismatch")
            with self.assertRaisesRegex(RuntimeError, "guard"):
                runner.run_case(hip, item, lambda *_: hip.memcpy_htod(next(iter(hip.allocs)), b"X"))
            self.assertFalse(hip.allocs or hip.events or hip.modules or hip.streams)
            (case / "0.out").write_bytes(b"AB")
            with self.assertRaisesRegex(ValueError, "corruption"):
                runner.read_case(item)
