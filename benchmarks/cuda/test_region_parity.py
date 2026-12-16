"""Offline checks for the launch-specialized O3 and Metal comparison."""
from contextlib import redirect_stdout
import io
import json
import unittest

import region_parity as parity
import scaling
from scaling_summary import summarize_pairs


class ParityTests(unittest.TestCase):
    results = scaling.HERE/"results"

    def test_paired_results_reproduce_and_reject_mixed_shaders(self):
        for stage in parity.REVIEWED:
            with self.subTest(stage=stage):
                path = self.results/f"{stage}-metal.jsonl"
                with redirect_stdout(io.StringIO()) as table:
                    parity.report(stage, path)
                self.assertEqual(table.getvalue(), path.with_suffix(".csv").read_text())
                rows = list(map(json.loads, path.read_text().splitlines()))
                self.assertEqual(len(rows), len(parity.cases(stage))*3)
                rows[-1]["pin_sha256"] = rows[0]["pin_sha256"]
                with self.assertRaisesRegex(ValueError, "unverified"):
                    summarize_pairs(rows, parity.pins(stage), parity.cases(stage))

    def test_final_pins_preserve_the_full_original_workloads(self):
        original = json.loads((self.results/"scaling-pins.json").read_bytes())
        final = parity.pins("uniform")
        self.assertEqual(final.keys(), original.keys())
        for key, pin in final.items():
            ref = original[key]
            self.assertEqual(pin["ptx"], ref["ptx"])
            self.assertEqual(parity.steps.interface(pin), parity.steps.interface(ref))
            for field in ("guarded_case_sha256", "arena_sha256", "tier", "fp"):
                self.assertEqual(pin["evidence"][field], ref["evidence"][field])
            for field in ("load", "store", "barriers", "shared_high_water"):
                self.assertEqual(pin["evidence"]["trace"].get(field), ref["evidence"]["trace"].get(field))

    def test_replay_checks_each_taken_backedge(self):
        for stage in parity.REVIEWED:
            for label, n in parity.cases(stage):
                if (label, n) not in parity.steps.PLAN:
                    continue
                repeats = parity.replay(stage, label, n).loop_repeats or []
                groups = dict(gemm=n*n//256, gemm4=n*n//1024, row_sum=1).get(label, n//256)
                trace = parity.pins(stage)[f"{label}-{n}"]["evidence"]["trace"]
                self.assertEqual(trace.get("backedges", 0), sum(repeats)*groups*8)
