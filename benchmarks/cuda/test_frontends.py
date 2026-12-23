import contextlib
import io
import unittest

import frontends as bench


def mock_gpu():
    sample = dict(
        dev="AGXG13X",
        guards=True,
        ok=True,
        live_ulp=0,
        rc_delta=0,
        mismatches=0,
        iters=101,
        min_ns=4200,
        p50_ns=5100,
        p90_ns=6125,
        p99_ns=15400,
    )
    for trial in range(1, 4):
        for i, (label, n) in enumerate(bench.PLAN):
            yield dict(
                label=label,
                n=n,
                mode="gpu",
                trial=trial,
                order=bench.order(i, trial, "gpu"),
                pins=bench.REVIEWED,
                health=[1, 200],
                ptx=sample,
                air=sample,
                kir=sample,
            )


class FrontendTests(unittest.TestCase):
    def test_inventory_covers_matching_sources_and_outputs(self):
        pins = bench.reviewed()
        keys = {f"{k}-{n}" for k, n in bench.PLAN}
        for fmt in bench.FORMATS:
            self.assertEqual(set(pins[fmt]), keys)
            for key, pin in pins[fmt].items():
                air = pins["air"][key]
                self.assertEqual(bench.region_steps.interface(pin), bench.region_steps.interface(air))
                for field in ("guarded_case_sha256", "arena_sha256"):
                    self.assertEqual(pin["evidence"][field], air["evidence"][field])

    def test_canonical_pointwise_keeps_sources_and_reuses_reviewed_kir(self):
        before, after = bench.reviewed(), bench.reviewed(canonical=True)
        for label, n in bench.PLAN:
            key = f"{label}-{n}"
            for fmt in bench.FORMATS:
                source, target = before[fmt][key], after[fmt][key]
                self.assertEqual(source[fmt], target[fmt])
                reference = before["kir"][key] if label == "VecAdd_kernel" else source
                for field in ("evidence", "bindings"):
                    self.assertEqual(target[field], reference[field])
        with self.assertRaises(ValueError):
            bench.summarize(list(mock_gpu()), "gpu", canonical=True)

    def test_each_backend_rotates_through_each_position(self):
        for mode, formats in [("build", bench.BUILD_FORMATS), ("gpu", bench.FORMATS)]:
            for index in range(len(bench.PLAN)):
                trials = [bench.order(index, r, mode) for r in range(1, len(formats) + 1)]
                for column in zip(*trials):
                    self.assertCountEqual(column, formats)

    def test_build_median_is_of_complete_requests_and_excludes_first_call(self):
        # Individual stage medians need not sum to the median total.
        sample = dict(
            cache=[[4000, 3000]] + [[500, 1500]] * 21,
            bypass=[[100000, 100000]] + [[1000, 9000], [7000, 1000], [1000, 1000]] * 7,
        )
        self.assertEqual(bench.measures(sample, "build"), (7, 8, 1, 1, 2))
        for bad in ([], [[100, 200]] * 21, [[100, -1]] * 22):
            with self.assertRaises(ValueError):
                bench.measures(dict(sample, bypass=bad), "build")

    def test_reject_incomplete_or_unverified_live_comparisons(self):
        rows = list(mock_gpu())
        with contextlib.redirect_stdout(io.StringIO()):
            times = bench.summarize(rows, "gpu")
        self.assertEqual(times["kir", bench.PLAN[0]], (5.1, 6.125, 15.4))
        for changes in (
            dict(trial=0),
            dict(pins="changed"),
            dict(health=[2, 202]),
            dict(order=()),
            dict(air=dict(rows[0]["air"], guards=False)),
            dict(ptx=dict(rows[0]["ptx"], iters=3)),
            dict(kir=dict(rows[0]["kir"], max_ulp=0, live_ulp=1)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bench.summarize([dict(rows[0], **changes), *rows[1:]], "gpu")
        for bad in (rows[:-1], [rows[1], *rows[1:]]):
            with self.assertRaises(ValueError):
                bench.summarize(bad, "gpu")
