# SPDX-License-Identifier: MIT OR Apache-2.0
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import campaign
import campaign_report as report
import campaign_structured as structured


class CampaignTests(unittest.TestCase):
    def test_device_gate(self):
        valid = dict(device_count=1, gcn_arch_name="gfx950:sramecc+", warp_size=64,
                     multi_processor_count=256, max_threads_per_block=1024, total_global_mem=288*2**30,
                     hip_runtime_version=70152802, hip_driver_version=70152802)
        campaign.check_device(SimpleNamespace(**valid))
        for bad in (dict(gcn_arch_name="gfx942:sramecc+"), dict(device_count=2),
                    dict(multi_processor_count=288), dict(hip_driver_version=0)):
            with self.assertRaises(ValueError):
                campaign.check_device(SimpleNamespace(**(valid | bad)))

    def test_fixed_mix_includes_unchanged_and_regressed_cases(self):
        totals = report.aggregate([dict(original=150, current=100, checked_operands=200),
                                   dict(original=50, current=60, map_wide=30, map_packed=40),
                                   dict(original=100, current=100, compact_panel=90),
                                   dict(original=100, current=100, compact_words=120),
                                   dict(original=100, current=100, general_operands=80),
                                   dict(original=100, current=100, large_bounds=110),
                                   dict(original=100, current=100, parallel_operands=90),
                                   dict(original=100, current=100, clock_operands=120)])
        self.assertEqual(totals, dict(original=800, current=760, checked=860, checked_wide=830,
                                      checked_packed=840, checked_panel=850,
                                      checked_panel_wide=820, checked_panel_packed=830,
                                      checked_panel_words=870, checked_panel_words_wide=840,
                                      checked_panel_words_packed=850,
                                      with_general=850, with_large=860, with_large_wide=830,
                                      with_large_packed=840, with_parallel=850,
                                      with_clock=870, with_clock_wide=840, with_clock_packed=850))

    def test_training_winner_must_win_both_holdout_orders(self):
        order = ["base", "a", "b"]
        times = {(p, d, v): t for p in (0, 1) for d in (0, 1)
                 for v, t in zip(order, (103, 100, 101))}
        self.assertEqual(report.confirm(times, order), "a")
        times[1, 1, "b"] = 20
        times[1, 1, "a"] = 101
        self.assertEqual(report.confirm(times, order), "base")
        times[0, 1, "a"] = 101
        self.assertEqual(report.confirm(times, order), "base")

    def test_geometry_and_order(self):
        cases = list(structured.expected())
        self.assertEqual(len(structured.validate(cases)), 60)
        cases[0]["launches"] = 1
        with self.assertRaises(ValueError):
            structured.validate(cases)
        with self.assertRaises(ValueError):
            structured.validate(cases[1:])
        self.assertEqual(list(campaign.orders(["a", "b"])), [(0, ["a", "b"]), (1, ["b", "a"])])

    def test_raw_timings(self):
        good = dict(status="pass", failures={}, bad_runs=0, dispatches=2, warmup_us=[4, 5],
                    samples_us=[[2, 3]]*11)
        self.assertEqual(report.intervals(good, 2), [5000]*11)
        for bad in (dict(samples_us=[]), dict(samples_us=[[1]]*11), dict(warmup_us=[0, 0]),
                    dict(bad_runs=1), dict(status="mismatch"), dict(samples_us=[[float("nan"), 1]]*11)):
            with self.assertRaises(ValueError):
                report.intervals(good | bad, 2)

    def test_incomplete_or_stale_journal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stack = hashlib.sha256(b"{}").hexdigest()
            (root/"device.json").write_text(json.dumps(dict(campaign="id", stack=stack,
                                                             device={}, kind="simulation")))
            key = ("maps", 0, 0, "test", "wide")
            for data in ("", json.dumps(dict(stack=stack, key=list(key), info={"sha256": "stale"}))):
                (root/"trials.jsonl").write_text(data)
                with self.assertRaises(ValueError):
                    report.report(root, [(key, dict(sha256="current"))], "id")
                self.assertFalse((root/"totals.csv").exists())
