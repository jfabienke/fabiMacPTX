"""Reproduce the Native KIR optimization trials offline."""
from contextlib import redirect_stdout
import io
import json
import unittest

from fixture_runner import digest
import native_steps as trials


class NativeStepTests(unittest.TestCase):
    def test_recorded_steps_reproduce(self):
        for stage in [*trials.REVIEWED, "tuned", "fixed", "matched", "retile", "paired"]:
            with self.subTest(stage=stage):
                path = trials.scaling.HERE/f"results/{stage}-metal.jsonl"
                with redirect_stdout(io.StringIO()) as table:
                    trials.native.report(path, plan=trials.cases(stage),
                                         verified=trials.pins(stage), reference=trials.reference(stage),
                                         record_compile=stage in ("tuned", "cooperative"))
                self.assertEqual(table.getvalue(), path.with_suffix(".csv").read_text())

    def test_fixed_width_must_match_the_launch(self):
        rows = list(map(json.loads, (trials.scaling.HERE/"results/fixed-metal.jsonl").read_text().splitlines()))
        self.assertEqual(len(rows), 27)
        for name, width in [("fixed", 0), ("fixed", 512), ("metal", 256)]:
            altered = dict(rows[0], **{name: dict(rows[0][name], fixed_width=width)})
            with self.assertRaisesRegex(ValueError, "failed verification"):
                list(trials.native.summarize([altered, *rows[1:]], trials.cases("fixed"),
                                             trials.pins("fixed"), "fixed"))

    def test_same_algorithm_requires_matching_source_and_exact_launch(self):
        for stage, source, pin in [("retile", "tile", trials.native.TILE_METAL),
                                   ("paired", "pairs", trials.native.PAIR_METAL)]:
            control = trials.reference(stage)
            self.assertEqual(digest((trials.scaling.HERE/f"workloads/{source}.metal").read_bytes()), pin)
            path = trials.scaling.HERE/f"results/{stage}-metal.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            for change in ({control: False}, {"fixed_width": 0}):
                bad = dict(rows[0], **{control: dict(rows[0][control], **change)})
                with self.assertRaisesRegex(ValueError, "failed verification"):
                    list(trials.native.summarize([bad, *rows[1:]], trials.cases(stage),
                                                 trials.pins(stage), control))

    def test_warp_grid_and_unchanged_work(self):
        self.assertEqual(digest((trials.scaling.HERE/"workloads/warp_rows.metal").read_bytes()),
                         trials.native.WARP_METAL)
        selected = trials.pins("tuned")
        self.assertEqual(len(selected["native"]), 23)
        for label, n in trials.cases("tuned"):
            key = f"{label}-{n}"
            original = trials.native.entry(label, "original")
            before = selected["original"][f"{original}-{n}"]
            after = selected["native"][key]
            self.assertEqual(before["evidence"]["arena_sha256"], after["evidence"]["arena_sha256"])
            if label == "warp_rows":
                case, _ = trials.scaling.fixture(label, n)
                old, _ = trials.scaling.fixture(original, n)
                self.assertEqual(case["grid"][0]*8, old["grid"][0])
                self.assertEqual(dict(case, grid=old["grid"]), old)
            elif (label, n) not in trials.steps.PLAN:
                self.assertEqual(before, after)

    def test_summary_rejects_changed_geometry_and_cross_stage_results(self):
        rows = list(map(json.loads, (trials.scaling.HERE/"results/warp-metal.jsonl").read_text().splitlines()))
        for change in (dict(original_blocks=8), dict(blocks=64), dict(pins=rows[1]["pins"])):
            with self.assertRaisesRegex(ValueError, "unexpected trial"):
                list(trials.native.summarize([dict(rows[0], **change), *rows[1:]], trials.cases("warp"),
                                             trials.pins("warp"), "original"))
