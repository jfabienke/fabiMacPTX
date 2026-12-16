"""Reproduce the AIR comparisons offline and reject inconsistent observations."""
import csv
import json
import unittest

import air_compile
import air_metal
import silicon

RESULTS = air_metal.HERE/"results"


def records(name):
    return list(map(json.loads, (RESULTS/f"{name}.jsonl").read_bytes().splitlines()))


class AirComparisonTests(unittest.TestCase):
    def assert_table(self, actual, name):
        with (RESULTS/f"{name}.csv").open() as stream:
            expected = list(csv.DictReader(stream))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in actual],
                         [{k: v for k, v in r.items() if v} for r in expected])

    def test_shader_and_binding_pins_are_checked(self):
        pins = air_metal.reviewed()
        self.assertEqual(len(pins), 23)
        pins["gemm-128"]["bindings"]["uniform_hex"] = "00"
        with self.assertRaisesRegex(ValueError, "changed ABI"):
            air_metal.verify_pins(pins, air_metal.PLAN)

    def test_only_the_first_warp_merges_eight_partials(self):
        access = silicon.air_reduction_access(256, 64)
        self.assertEqual(len(access.warp_repeats), 512)
        for i, counts in enumerate(access.warp_repeats):
            self.assertEqual(counts[:4], [0, 1, 4, 1])
            self.assertEqual(counts[4:], [2, 1] if i % 8 == 0 else [0, 0])
        with self.assertRaises(ValueError):
            silicon.air_reduction_access(512, 64)

    def test_compiler_comparison_needs_cache_counts_and_verified_pipelines(self):
        pins = air_metal.reviewed()
        rows = records("air-builds")
        self.assert_table(air_compile.summarize(rows, pins), "air-builds")
        head = rows[0]
        for backend, change in (("air", {"compile_hits": 21}), ("bypass", {"parse_hits": 1}),
                                ("metallib", {"metallib": False}), ("metal", {"verified": False})):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                bad = dict(head, **{backend: dict(head[backend], **change)})
                list(air_compile.summarize([bad, *rows[1:]], pins))

    def test_gpu_comparison_requires_three_rotated_verified_rounds(self):
        rows = records("m1-ultra-air")
        self.assert_table(air_metal.summarize(rows), "m1-ultra-air")
        head = rows[0]
        for change in (dict(order=head["order"][::-1]), dict(pin_sha256="changed"),
                       dict(library_sha256="0"*64), dict(air=dict(head["air"], rc_delta=1)),
                       dict(metallib=dict(head["metallib"], verified=False)),
                       dict(metal=dict(head["metal"], iters=100))):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                list(air_metal.summarize([dict(head, **change), *rows[1:]]))
        with self.assertRaises(ValueError):
            list(air_metal.summarize(rows[:-1]))

    def test_profile_is_an_independent_101_launch_sample(self):
        with (RESULTS/"air-gemm32-trace.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["trial"]) for row in rows], list(range(1, 102)))
        durations = sorted(int(r["duration_ns"]) for r in rows)
        self.assertEqual([durations[i] for i in (50, 90, 99)], [53458, 109958, 757458])

    def test_o3_replay_and_measurements_are_bound_to_the_right_build(self):
        baseline = records("m1-ultra-air")[0]
        for stage in air_metal.STAGES:
            pins = air_metal.reviewed(stage=stage)
            self.assertEqual(len(pins), 23)
            gpu = records(f"air-{stage}")
            self.assertTrue(all(row[key] == baseline[key] for row in gpu
                                for key in ("object_sha256", "library_sha256")))
            self.assert_table(air_metal.summarize(gpu, stage), f"air-{stage}")
            with self.assertRaisesRegex(ValueError, "unverified AIR sample"):
                list(air_metal.summarize(gpu))
            self.assertEqual({pins[f"{k}-{n}"]["evidence"]["trace"]["si_sha256"]
                              for k, n in air_compile.LOOP_PLAN},
                             {row["evidence"]["trace"]["si_sha256"] for row in pins.values()})
            builds = records(f"air-{stage}-builds")
            self.assert_table(air_compile.summarize(builds, pins, stage), f"air-{stage}-builds")
            with self.assertRaisesRegex(ValueError, "bad build identity"):
                list(air_compile.summarize(builds, air_metal.reviewed(), stage))
            pins["gemm-64"]["evidence"]["trace"]["backedges"] += 1
            with self.assertRaisesRegex(ValueError, "loop counts"):
                air_metal.verify_pins(pins, air_metal.PLAN, stage)

    def test_immediates_only_changed_the_reduction_shaders(self):
        before = air_metal.reviewed(stage="loops")
        after = air_metal.reviewed(stage="immediates")
        for label, n in air_metal.PLAN:
            key = f"{label}-{n}"
            if label in ("row_sum", "batch_sum"):
                self.assertEqual(before[key]["evidence"]["trace"]["instructions"]
                                 - after[key]["evidence"]["trace"]["instructions"], 50)
            else:
                self.assertEqual(before[key], after[key])
        with (RESULTS/"air-immediates-gemm32-trace.csv").open() as stream:
            ns = sorted(int(r["duration_ns"]) for r in csv.DictReader(stream))
        self.assertEqual(len(ns), 101)
        self.assertEqual([ns[i] for i in (50, 90, 99)], [14167, 23041, 2474042])
