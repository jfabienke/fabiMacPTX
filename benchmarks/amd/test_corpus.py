# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline invariants for the AMD CUDA Samples measurement."""
import json
from pathlib import Path
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

import corpus


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(file="example.ptx", entry="example", stage="unsupported", bytes=0)
        self.case = dict(check=dict(buf="z", u32=[0]))
        self.output = dict(ok=True, simulated=True, hardware=False, code_bytes=24,
                           target="gfx942", specialized=True, zero_inactive_down=False,
                           profiled_branches=False, collective_split=False,
                           checked_rendezvous=False, schedule="launch_specialized",
                           requires_index_check=False, requires_exclusive_buffers=False,
                           virtual_ticks=None, requires_scatter_audit=False, fault_bytes=0,
                           requires_lds_audit=False)

    def evaluate(self):
        job = ("key", "launch", json.dumps(self.case), None)
        return corpus.evaluate("cli", Path("."), "gfx942", {"key": self.row}, job)

    @patch("corpus.subprocess.run")
    def test_incomplete_or_wrong_native_evidence_is_rejected(self, run):
        for field, value in dict(simulated=False, hardware=True, code_bytes=0,
                                 target="gfx950", specialized=False,
                                 zero_inactive_down=True, profiled_branches=True,
                                 collective_split=True).items():
            with self.subTest(field=field):
                output = dict(self.output, **{field: value})
                run.return_value = CompletedProcess([], 0, json.dumps(output))
                with self.assertRaises(ValueError):
                    self.evaluate()

    @patch("corpus.subprocess.run")
    def test_no_retry_or_credit_for_partial_entry(self, run):
        run.return_value = CompletedProcess([], 0, json.dumps(self.output))
        good = self.evaluate()
        self.assertEqual(good["mode"], "fixed")
        run.reset_mock()
        run.return_value = CompletedProcess([], 1, "", '{"stage":"amd","err":"rejected"}')
        failed = self.evaluate()
        run.assert_called_once()
        states, stats = corpus.summarize([good, dict(failed, id="second")])
        self.assertEqual(states, {})
        self.assertEqual((stats["passed"], stats["launches"]), (0, 1))

    @patch("corpus.subprocess.run")
    def test_no_independent_output_is_not_a_pass(self, run):
        self.case.clear()
        self.assertFalse(self.evaluate()["passed"])
        run.assert_not_called()

    @patch("corpus.subprocess.run")
    def test_split_is_selected_before_execution_and_counted_separately(self, run):
        self.row["entry"] = "_Z28normVecByDotProductAWBarrierPfS_Pdi"
        run.return_value = CompletedProcess([], 0, json.dumps(dict(self.output, collective_split=True)))
        result = self.evaluate()
        self.assertIn("--collective-split", run.call_args.args[0])
        _, stats = corpus.summarize([result, dict(result, id="another")])
        self.assertEqual(stats["modes"], {"split": 1})
        self.assertEqual(stats["launches"], 2)

    def test_recorded_steps_are_disjoint_and_match_the_pinned_inventory(self):
        report = json.loads(corpus.REPORT.read_text())
        pin = json.loads(corpus.PIN.read_text())
        seen = set()
        for step in report["steps"]:
            self.assertTrue(step["new"])
            self.assertTrue(seen.isdisjoint(step["new"]))
            seen.update(step["new"])
            self.assertEqual(len(seen), step["passed"])
            self.assertEqual(step["percent"], round(100 * len(seen) / pin["entries"], 2))
        self.assertEqual(len(seen), pin["entries"])
        self.assertEqual(corpus.sha("\n".join(sorted(seen)).encode()), pin["entry_set_sha256"])
        self.assertEqual(report["latest"]["launches"], report["fixtures"])
        self.assertEqual(report["latest"]["first_rejections"], {})
