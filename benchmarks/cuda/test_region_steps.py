"""Reproduce the O3 comparison and reject mixed hardware evidence offline."""
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import region_steps as steps
import region_trace


class RegionStepsTests(unittest.TestCase):
    results = steps.PINS.parent

    @classmethod
    def setUpClass(cls):
        data = (cls.results/"region-steps.jsonl").read_text()
        cls.rows = list(map(json.loads, data.splitlines()))

    def test_tables_reproduce_from_saved_rounds(self):
        self.assertEqual(len(self.rows), 99)
        for render, name in ((steps.summary, "region-steps"), (steps.tiles, "region-tiles")):
            with redirect_stdout(io.StringIO()) as table:
                render(reversed(self.rows))
            self.assertEqual(table.getvalue(), (self.results/f"{name}.csv").read_text())

    def test_trials_require_unique_rounds_pins_shape_and_live_success(self):
        first = self.rows[0]
        for change in (dict(pin_sha256="changed"), dict(blocks=0), dict(stage="other"),
                       dict(g13=dict(first["g13"], rc_delta=1))):
            with self.assertRaises(ValueError):
                steps.validated([dict(first, **change), *self.rows[1:]])
        for invalid in (self.rows[:-1], [first, *self.rows]):
            with self.assertRaises(ValueError):
                steps.validated(invalid)

    def test_smaller_grid_needs_two_wins_before_held_out_round(self):
        def trials(*ns):
            return {i: {"p50_ns": t} for i, t in enumerate(ns, 1)}

        groups = {("gemm", 128, "paired"): trials(100, 100, 100)}
        for held_out in (1, 200):
            groups["gemm4", 128, "paired"] = trials(80, 101, held_out)
            self.assertEqual(steps.choose_tile(128, groups), "gemm")
            groups["gemm4", 128, "paired"] = trials(80, 99, held_out)
            self.assertEqual(steps.choose_tile(128, groups), "gemm4")
        with self.assertRaises(ValueError):
            steps.choose_tile(256, groups)

    def test_trace_excludes_verification_and_separates_start_latency(self):
        with (self.results/"region-gemm32-trace.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["trial"]) for r in rows], list(range(1, 102)))
        durations = sorted(int(r["duration_ns"]) for r in rows)
        self.assertEqual([durations[i] for i in (50, 90, 99)], [40750, 108833, 780459])
        slow = [r for r in rows if int(r["duration_ns"]) > 100_000]
        self.assertEqual(len(slow), 13)
        self.assertTrue(all(r["fragment_active_at_start"] == "1" for r in slow))


class RegionTraceTests(unittest.TestCase):
    def test_record_requires_live_gates_and_pinned_bytes_before_xctrace(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True), \
                patch.object(region_trace.subprocess, "run") as launch:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "opt-ins"):
                region_trace.record(root/"profile")
            os.environ.update(FABIMACPTX_LIVE_GO="1", FABIMACPTX_HOST_ALLOW="Mac13,2")
            (root/"gemm-32.bin").write_bytes(b"unexpected")
            with patch.object(region_trace, "directory", return_value=root):
                with self.assertRaisesRegex(ValueError, "unexpected inputs"):
                    region_trace.record(root/"profile")
            launch.assert_not_called()
