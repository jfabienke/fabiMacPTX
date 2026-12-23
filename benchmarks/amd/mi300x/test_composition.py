# SPDX-License-Identifier: MIT OR Apache-2.0
import unittest

import composition


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.sweep = dict(domain="test", input_id="distinct", items=[0, 1, 2],
                          objects_hex=["00", "01", "02"])

    def test_orders_and_positive_medians(self):
        seen = []

        def trial(i):
            seen.append(i)
            return dict(status="pass", failures={}, bad_runs=0, warmup_us=[1],
                        samples_us=[[float(len(seen))]] * composition.hiprun.SAMPLES)

        report = composition.measure(self.sweep, "test", trial)
        self.assertEqual(seen, [0, 1, 2, 2, 1, 0])
        self.assertEqual(report["medians_ns"], [[1000, 6000], [2000, 5000], [3000, 4000]])

    def test_no_evidence_for_corrupt_or_missing_trials(self):
        for change in (dict(status="mismatch"), dict(failures={1: "write"}), dict(bad_runs=1),
                       dict(samples_us=[]), dict(samples_us=[[0]] * composition.hiprun.SAMPLES)):
            def trial(_):
                return dict(status="pass", failures={}, bad_runs=0, warmup_us=[1],
                            samples_us=[[1]] * composition.hiprun.SAMPLES) | change
            with self.assertRaises(ValueError):
                composition.measure(self.sweep, "test", trial)
