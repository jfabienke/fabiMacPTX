"""Reproduce the compiler comparison without a Metal device."""
from contextlib import redirect_stdout
import io
import json
import unittest

import compile_scaling as bench


class CompilerComparisonTests(unittest.TestCase):
    results = bench.scaling.HERE/"results/compile-scaling.jsonl"

    def test_summary_reproduces(self):
        with redirect_stdout(io.StringIO()) as table:
            bench.report(self.results)
        self.assertEqual(table.getvalue(), self.results.with_suffix(".csv").read_text())

    def test_cached_comparisons_reproduce_and_require_all_hits(self):
        for name in ("compile-cache-copy", "compile-cache"):
            path = self.results.with_name(name+".jsonl")
            with redirect_stdout(io.StringIO()) as table:
                bench.report(path, cache=True)
            self.assertEqual(table.getvalue(), path.with_suffix(".csv").read_text())
            rows = list(map(json.loads, path.read_text().splitlines()))
            rows[0]["kir"]["compile_hits"] -= 1
            with self.assertRaisesRegex(ValueError, "unexpected cache counters"):
                list(bench.summarize(rows, cache=True))

    def test_invalid_shader_and_missing_repeats_are_rejected(self):
        row = json.loads(self.results.read_text().splitlines()[0])
        pin = bench.inventory()[f"{row['label']}-{row['size']}"]
        for path, change in [("kir", {"si_sha256": ""}), ("kir", {"usc": ""}),
                             ("fixed", {"verified": False}), ("fixed", {"fixed_width": 0}),
                             ("fixed", {"builds_ns": row["fixed"]["builds_ns"][:-1]})]:
            with self.subTest(path=path, change=list(change)), self.assertRaises(ValueError):
                bench.validate(dict(row, **{path: dict(row[path], **change)}), pin)

    def test_reused_name_cannot_count_as_a_fresh_build(self):
        rows = list(map(json.loads, self.results.read_text().splitlines()))
        rows[1]["next"] = rows[0]["next"]
        with self.assertRaisesRegex(ValueError, "repeated fresh name"):
            list(bench.summarize(rows))
