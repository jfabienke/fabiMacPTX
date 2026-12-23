"""Protect workload pairing, eligibility and published evidence."""
import copy
import json
from pathlib import Path
import re
import unittest

import bench


class Records(unittest.TestCase):
    def setUp(self):
        records = Path(__file__).parent / "results/final.jsonl"
        self.rows = [json.loads(line) for line in records.read_text().splitlines()]
        bench.validate_suite(self.rows, bench.V1_CASES)
        for row in self.rows:
            row.update(compile_ns=[100], checked_replay_ns=[50])

    def test_includes_unchanged_workloads(self):
        before = self.rows[:6]
        after = copy.deepcopy(before[::-1])
        after[-1]["compile_ns"] = [50]
        result = bench.compare(before, after)
        self.assertAlmostEqual(result["g13"]["compile_ns"], 200 / 150)
        self.assertEqual(result["gfx950"]["checked_replay_ns"], 1)

    def test_regression_limit_uses_elapsed_time(self):
        before = self.rows[:3]
        other = [dict(before[0], compile_ns=[105]), *before[1:]]
        bench.compare(before, other, max_regression_pct=5)
        with self.assertRaisesRegex(ValueError, "g13 compile_ns"):
            bench.compare(before, other, max_regression_pct=4)

    def test_refuses_partial_or_duplicate_pairs(self):
        for other in ([], self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                bench.compare(self.rows, other)

    def test_refuses_drift_and_false_successes(self):
        for key, value in (("hardware", "pass"), ("resident_gpu_ns", [1]), ("simulation", "fail"),
                           ("expected", "drift"), ("host", "other"), ("params", "moved"),
                           ("compile_ns", [0]), ("checked_replay_ns", []), ("admission", "unsupported")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.compare(self.rows, [dict(self.rows[0], **{key: value}), *self.rows[1:]])

    def test_hardware_and_cache_require_matching_evidence(self):
        r = self.rows[0]
        live = dict(r, hardware="pass", device={"id": "test", "driver": "one"},
                    qualified_object=[r["object"], r["descriptor"]],
                    resident_gpu_ns=[200], cache_hit_ns=[10])
        faster = dict(live, resident_gpu_ns=[100], cache_hit_ns=[5])
        speed = bench.compare([live], [faster])["g13"]
        self.assertEqual((speed["resident_gpu_ns"], speed["cache_hit_ns"]), (2, 2))
        for change in (dict(device=None), dict(object="other"), dict(cache_hit_ns=None),
                       dict(device={"id": "second", "driver": "one"}), dict(resident_gpu_ns=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.compare([live], [dict(faster, **change)])

    def test_changed_descriptor_requires_requalification(self):
        other = [dict(self.rows[0], descriptor="changed"), *self.rows[1:]]
        self.assertEqual(bench.compare(self.rows, other)["changed"], [("g13", "vec_add")])
        with self.assertRaises(ValueError):
            bench.compare(self.rows, other, require_identical=True)

    def test_cross_frontend_oracle_and_alias_binding_invariants(self):
        bench.validate_suite(self.rows, bench.V1_CASES)
        for case, key in (("vec_add_air", "expected"), ("one_word", "negative"),
                          ("same_view", "object"), ("one_word", "decoded")):
            rows = copy.deepcopy(self.rows)
            next(r for r in rows if r["case"] == case)[key] = "changed"
            with self.subTest(case=case, key=key), self.assertRaises(ValueError):
                bench.validate_suite(rows, bench.V1_CASES)

    def test_semantics_require_distinct_shuffle_results_and_unchanged_fma_object(self):
        path = Path(__file__).parent / "results/semantics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        bench.validate_suite(rows, bench.CASES)
        by_key = bench.index(rows)
        fma = by_key["gfx950", "fma_boundary"]
        original = fma["object"]
        fma["object"] = "specialized"
        with self.assertRaisesRegex(ValueError, "binding-dependent"):
            bench.validate_suite(rows, bench.CASES)
        fma["object"] = original
        for target in bench.TARGETS:
            by_key[target, "partial_self"]["expected"] = by_key[target, "partial_down"]["expected"]
        with self.assertRaisesRegex(ValueError, "partial shuffle"):
            bench.validate_suite(rows, bench.CASES)

    def test_catalogue_links_resolve(self):
        path = Path(__file__).with_name("catalogue.md")
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            self.assertTrue((path.parent / link).is_file(), link)


class Evidence(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "results/evidence.jsonl"
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]
        bench.validate_suite(self.rows, bench.V2_CASES)
        self.index = bench.index(self.rows)

    def test_candidate_evidence_is_required(self):
        row = self.index["gfx950", "saxpy"]
        self.assertTrue(row["eligible"])
        self.assertGreater(row["alternatives_replayed"], 0)
        for key, value in (("contract", ""), ("cache_hit_ns", None), ("cache_hit_ns", [1]),
                           ("recognized", False), ("eligible", False), ("gate", "alias"),
                           ("alternatives_replayed", 0), ("candidate_objects", []),
                           ("measured_win", True), ("cold_compile_ns", 0), ("qualification", "stale")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.index([dict(row, **{key: value})])

    def test_mixed_builds_do_not_make_a_suite(self):
        self.rows[0]["driver"] = "different"
        with self.assertRaisesRegex(ValueError, "mixed builds"):
            bench.validate_suite(self.rows, bench.V2_CASES)

    def test_alias_guard_cannot_be_bypassed(self):
        alias = self.index["gfx950", "saxpy_alias"]
        alias.update(gate="eligible", eligible=True, alternatives_replayed=alias["alternatives"])
        with self.assertRaisesRegex(ValueError, "alias proof"):
            bench.validate_suite(self.rows, bench.V2_CASES)

    def test_contract_and_alternative_identity(self):
        row = self.index["gfx950", "saxpy"]
        for diff in (dict(contract="new"), dict(candidate_objects=row["candidate_objects"][::-1])):
            with self.assertRaisesRegex(ValueError, "changed objects"):
                bench.compare([row], [dict(row, **diff)], require_identical=True)

    def test_expected_unsupported_is_separate_from_hardware_skip(self):
        for target in bench.TARGETS:
            row = self.index[target, "vec_add"]
            self.assertEqual(row["hardware"], "skipped")
            with self.assertRaisesRegex(ValueError, "unsupported operation"):
                bench.index([dict(row, unsupported=[])])

    def test_hardware_qualification_cannot_move_to_another_launch(self):
        row = self.index["g13", "saxpy"]
        live = dict(row, hardware="pass", device={"id": "test", "driver": "one"},
                    qualified_object=[row["object"], row["descriptor"]], resident_gpu_ns=[101])
        live["qualification"] = bench.qualification(live)
        result = bench.compare([live], [dict(live, resident_gpu_ns=[100])])
        self.assertEqual(result["g13"]["faster_medians"], 1)
        for change in (dict(contract="different"), dict(params="moved"), dict(input="other"),
                       dict(compiler_sources="changed"), dict(block=[32, 1, 1])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "stale launch"):
                bench.index([dict(live, **change)])
