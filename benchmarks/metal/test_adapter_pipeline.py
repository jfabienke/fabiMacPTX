import contextlib
import io
import unittest
from pathlib import Path

from adapter_pins import row_fingerprints

from adapter_pipeline import VARIANTS, measure, summarize


def samples():
    for trial in range(1, len(VARIANTS)+1):
        for i, variant in enumerate(VARIANTS):
            native = variant.startswith("metal-")
            yield dict(label="test", n=4, variant=variant, round=trial,
                       position=(i-trial+1) % len(VARIANTS), health=[1, 200],
                       dev="Apple M1 Ultra" if native else "KIR G13 Direct IOGPU replay",
                       verified=True, arena_bytes=4096, count=8, setup_ns=[10, 3, 5],
                       compile_ns=0 if native else 10, first_ns=100, prime_ns=150,
                       group_ns=[800, 640, 720], single_ns=[90, 110, 100],
                       gpu_ns=[80, 120, 100], native_single_ns=[50]*3 if native else [],
                       native_group_ns=[320]*3 if variant == "metal-batch" else [])


class PipelineTests(unittest.TestCase):
    def summary(self, rows):
        with contextlib.redirect_stdout(io.StringIO()):
            return summarize(rows, plan=[("test", 4)])

    def test_reviewed_row_plans_pin_both_grids(self):
        path = Path(__file__).resolve().parents[2] / "crates/kir-metal/src/pins-canonical-rows.txt"
        self.assertEqual(list(row_fingerprints()), path.read_text().splitlines())

    def test_equal_counts_and_timer_boundaries(self):
        results = self.summary(list(samples()))
        self.assertEqual(results["batch"]["test", 4], (28, 100, 150, 100, 90, 12.5))
        self.assertEqual(results["metal-batch"]["test", 4][0], 18)

    def test_reject_bad_intervals_and_controls(self):
        row = list(samples())[-1]
        for changes in (dict(verified=False), dict(single_ns=[10]), dict(gpu_ns=[0]*3),
                        dict(group_ns=[2]*3), dict(native_group_ns=[]), dict(count=1),
                        dict(dev="other"), dict(compile_ns=1), dict(first_ns=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                measure(dict(row, **changes), 8, 3)

    def test_unpaired_or_mixed_runs_are_rejected(self):
        rows = list(samples())
        for changes in (dict(health=[2, 200]), dict(count=7), dict(position=5),
                        dict(round=1), dict(arena_bytes=2048)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.summary(rows[:-1]+[dict(rows[-1], **changes)])
        with self.assertRaises(ValueError):
            self.summary(rows[:-1])

    def test_native_groups_need_complete_timers_and_correct_storage(self):
        for variant in ("native", "host", "metal-shared", "metal-independent"):
            metal = variant.startswith("metal-")
            row = dict(variant=variant, verified=True, count=8, prefix=2048, arena_bytes=4096,
                       uploaded={"host":8192, "metal-independent":32768}.get(variant,18432),
                       filled=8192, dev="Apple M1 Ultra" if metal else "KIR G13 Direct IOGPU replay",
                       first_ns=1200, compile_ns=0 if metal else 8, setup_ns=[10, 3, 5],
                       group_ns=[640,800,720], gpu_ns=[80,120,100],
                       native_group_ns=[320]*3 if metal else [])
            self.assertEqual(measure(row,8,3), (18 if metal else 26,1200,90,12.5))
            for changes in (dict(uploaded=0), dict(filled=9), dict(prefix=4096),
                            dict(gpu_ns=[120]), dict(native_group_ns=[] if metal else [200]*3)):
                with self.subTest(variant=variant,changes=changes), self.assertRaises(ValueError):
                    measure(dict(row, **changes), 8, 3)
