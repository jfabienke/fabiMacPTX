"""Reproduce the Native KIR comparison without submitting GPU work."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import unittest

from fixture_runner import digest
import native_scaling as native


class NativeScalingTests(unittest.TestCase):
    path = native.PINS.with_name("native-vs-metal.jsonl")

    def test_native_program_matches_the_reviewed_work_and_abi(self):
        pins = native.pins()
        self.assertEqual(len(pins["native"]), 23)
        self.assertEqual(digest((native.scaling.HERE/"workloads/scaling.metal").read_bytes()),
                         native.METAL)
        for key in ("arena_sha256", "guarded_case_sha256"):
            changed = deepcopy(pins["native"])
            changed["gemm4-32"]["evidence"][key] = ""
            with self.assertRaisesRegex(ValueError, "changed"):
                native.check_native(changed, pins["ptx"])
        changed = deepcopy(pins["native"])
        changed["row_sum-256"]["evidence"]["trace"]["barriers"] = 0
        with self.assertRaisesRegex(ValueError, "changed"):
            native.check_native(changed, pins["ptx"])

    def test_all_paths_run_in_each_position_and_results_reproduce(self):
        for label, n in native.PLAN:
            rotations = [native.order(label, n, trial) for trial in (1, 2, 3)]
            for column in zip(*rotations, strict=True):
                self.assertCountEqual(column, native.BACKENDS)
        with redirect_stdout(io.StringIO()) as table:
            native.report(self.path)
        self.assertEqual(table.getvalue(), self.path.with_suffix(".csv").read_text())

    def test_summary_rejects_partial_or_mismatched_trials(self):
        rows = list(map(json.loads, self.path.read_text().splitlines()))
        self.assertEqual(len(rows), 69)
        for bad in (rows[:-1], rows + [rows[-1]], list(reversed(rows))):
            with self.assertRaises(ValueError):
                list(native.summarize(bad))
        for backend, key, value in (("native", "guards", False), ("ptx", "rc_delta", 1),
                                    ("metal", "verified", False), ("pins", "native", "")):
            bad = deepcopy(rows)
            bad[0][backend][key] = value
            with self.assertRaises(ValueError):
                list(native.summarize(bad))
