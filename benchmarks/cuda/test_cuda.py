import contextlib
import io
import json
import unittest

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
