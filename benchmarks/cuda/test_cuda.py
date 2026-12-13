import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fixture_runner import FixtureFailure, FixtureRunner, verified_ids
from mitigations import RESULTS, track_cases

from run import HERE, OPS, POISON, TAIL, fixture
from summarize import summarize
from track_coverage import HISTORY, classify, refresh_table, update


class CoverageTests(unittest.TestCase):
    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.history = update({}, {"a": 3, "b": 2, "c": 1}, "baseline")

    def test_published_table_tracks_every_step(self):
        doc = (HERE / "README.md").read_text()
        history = json.loads(HISTORY.read_text())
        self.assertEqual(refresh_table(doc, history), doc)
        changed = refresh_table(doc, self.history)
        self.assertIn("| baseline | 3 (100.00%)", changed)
        self.assertEqual(refresh_table(changed, history), doc)

    def test_equal_totals_cannot_hide_regressions(self):
        for changed in ({"a": 2, "b": 3, "c": 1}, {"a": 3, "b": 1, "c": 2},
                        {"a": 3, "b": 2, "c": 0}):
            with self.assertRaisesRegex(ValueError, "regression"):
                update(self.history, changed, "next")

    def test_pinned_entries_and_progress(self):
        with self.assertRaisesRegex(ValueError, "entry list"):
            update(self.history, {"a": 3, "b": 2, "d": 1})
        improved = {"a": 3, "b": 3, "c": 1}
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "record"):
                update(self.history, improved)
            step = update(self.history, improved, "next")["steps"][-1]
        self.assertEqual(step["g13_pct"], 66.67)
        self.assertEqual(step["new_g13"], ["b"])

    def test_distinct_modules_and_opaque_entries(self):
        row = dict(file="a", entry="f", stage="codegen", opaque=True)
        self.assertEqual(classify([row, dict(row, file="b", opaque=False)]), {"a:f": 1, "b:f": 2})
        with self.assertRaises(ValueError):
            classify([row, row])
        with self.assertRaisesRegex(ValueError, "opaque"):
            classify([dict(row, stage="g13")])


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.log, self.output = io.StringIO(), io.StringIO()
        self.runner = FixtureRunner(Path("ptx"), Path("report"), Path("cli"), self.output)
        self.source = Path(__file__)
        self.success = dict(ok=True, kernel="test", hash="abc", sim_ok=True, sim_ulp=0)

    def test_recorded_cases_cover_every_step_since_replay_was_added(self):
        seen = set()
        for label, step in json.loads(RESULTS.read_text()).items():
            if "new_cases" not in step and not seen:
                continue
            with self.subTest(step=label):
                for key in step["new_cases"]:
                    self.assertRegex(key, r"^[0-9a-f]{64}$")
                    self.assertNotIn(key, seen)
                    seen.add(key)
                self.assertEqual(step["cases"], len(seen))
                self.assertEqual(step["simulated"], sum(int(f) & 1 for f in step["flags"]))
                self.assertLessEqual(step["families"], step["simulated"])

    @patch("fixture_runner.subprocess.run")
    def test_same_entry_cannot_hide_missing_fixture(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = json.dumps(self.success)
        run.return_value.stderr = b""
        with contextlib.redirect_stdout(self.log):
            for size in (1, 32):
                self.runner(self.source, "test", {"block": [size, 1, 1]})
        records = list(map(json.loads, self.output.getvalue().splitlines()))
        lines = self.log.getvalue().splitlines()
        ids = verified_ids(records, lines)
        self.assertEqual(len(ids), 2)
        history = {"M23": {"new_cases": sorted(ids)}}
        with self.assertRaisesRegex(ValueError, "missing"):
            track_cases(history, {records[0]["id"], "replacement"}, True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verified_ids(records[:1]*2, lines)
        with self.assertRaises(ValueError):
            verified_ids(records[:1], lines)
        with self.assertRaisesRegex(ValueError, "changed"):
            verified_ids([dict(records[0], fp="fast"), records[1]], lines)
        self.assertEqual(track_cases(history, ids, True), [])

    @patch("fixture_runner.subprocess.run")
    def test_failed_or_skipped_cases_cannot_pass(self, run):
        run.return_value.returncode = 1
        run.return_value.stdout = json.dumps(dict(ok=False, stage="interp"))
        run.return_value.stderr = b""
        with self.assertRaises(FixtureFailure):
            self.runner(self.source, "test", {})
        failure = json.loads(self.output.getvalue())
        self.assertEqual(failure["stage"], "interp")
        self.assertIn("--only " + failure["id"], failure["replay"])
        self.assertFalse(failure["ok"])
        self.runner.only = failure["id"]
        self.runner(self.source, "test", {"block": [32, 1, 1]})
        run.assert_called_once()
        with self.assertRaisesRegex(ValueError, "failed"):
            verified_ids([failure], [self.source.name + ":test PASS"])


class BenchmarkTests(unittest.TestCase):
    def test_fixture_tail_and_binary_reference(self):
        for name in OPS:
            case, data = fixture(name, 256)
            expected = json.loads(case)["check"]["u32"]
            self.assertEqual(expected[-TAIL:], [POISON]*TAIL)
            self.assertEqual(list(memoryview(data).cast("I")[512:]), expected)

    def test_incomplete_or_duplicate_measurements(self):
        rows = list(map(json.loads, (HERE / "results/m1-ultra-26B131.jsonl").read_text().splitlines()))
        self.assertEqual(len(summarize(rows)[1]), 18)
        for invalid in [rows[:-1], rows + rows[:1], rows[1:] + [dict(rows[0], case_sha256="changed")]]:
            with self.assertRaises(ValueError):
                summarize(invalid)
