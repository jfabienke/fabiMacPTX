"""Offline checks for the paired hardware scaling suite."""
import csv
import json
import unittest

import scaling
import scaling_summary
from fixture_runner import digest, encode


class ScalingTests(unittest.TestCase):
    def test_exact_fma_references(self):
        for label in ("fma_serial", "fma_four"):
            case, _ = scaling.fixture(label, 1024)
            for a, b, expected in zip(case["bufs"]["x"]["f32"], case["bufs"]["y"]["f32"],
                                      case["check"]["f32"], strict=True):
                if label == "fma_serial":
                    s = a
                    for _ in range(128):
                        s += a*b
                else:
                    p, q, r, s = a, b, -a, -b
                    for _ in range(32):
                        p += a*b
                        q += a*a
                        r += b*b
                        s -= a*b
                    s = (p+q)+(r+s)
                self.assertEqual(s, expected)

    def test_gemm_outputs_match_at_different_grid_sizes(self):
        for n in (32, 64):
            scalar, _ = scaling.fixture("gemm", n)
            blocked, _ = scaling.fixture("gemm4", n)
            self.assertEqual(scalar["grid"][0], 4*blocked["grid"][0])
            self.assertEqual(len(blocked["check"]["f32"]), n*n)
            self.assertEqual(scalar["check"], blocked["check"])
            self.assertEqual(scalar["bufs"], blocked["bufs"])

    def test_partial_sums_cover_the_full_input(self):
        single, _ = scaling.fixture("row_sum", 16384)
        batch, _ = scaling.fixture("batch_sum", 16384)
        self.assertEqual(len(batch["check"]["f32"]), 64)
        self.assertEqual(sum(batch["check"]["f32"]), single["check"]["f32"][0])
        with self.assertRaises(ValueError):
            scaling.fixture("row_sum", 65536)

    def test_counts_exclude_inactive_lanes_and_unused_buffers(self):
        self.assertEqual(scaling_summary.work("VecAdd_kernel", 1024), (1013*12, "GB/s"))
        self.assertEqual(scaling_summary.work("row_sum", 256), (257*4, "GB/s"))
        self.assertEqual(scaling_summary.work("batch_sum", 16384), ((16384+64)*4, "GB/s"))
        self.assertEqual(scaling_summary.work("gemm4", 128), (2*128**3, "GFLOP/s"))

    def test_pins_match_small_offline_fixtures(self):
        pins = json.loads((scaling.HERE/"results/scaling-pins.json").read_bytes())
        self.assertEqual(digest(encode(pins)), scaling.REVIEWED)
        for label, sizes in scaling.CASES.items():
            n = sizes[0]
            pin = pins[f"{label}-{n}"]
            case, _ = scaling.fixture(label, n)
            self.assertEqual(pin["evidence"]["guarded_case_sha256"],
                             digest(encode(dict(case, buffer_guards=True))))
            if label != "VecAdd_kernel":
                self.assertEqual(digest(scaling.module(label)), pin["ptx"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            scaling_summary.summarize([], pins)

    def test_recorded_trials_reject_mixed_inputs_and_hardware_failures(self):
        results = scaling.HERE/"results"
        pins = json.loads((results/"scaling-pins.json").read_bytes())
        rows = list(map(json.loads, (results/"m1-ultra-scaling.jsonl").read_text().splitlines()))
        self.assertEqual(len(scaling_summary.summarize(rows, pins)), 23)
        for change in (dict(pin_sha256="changed"), dict(metal=dict(rows[0]["metal"], verified=False)),
                       dict(g13=dict(rows[0]["g13"], rc_delta=1))):
            with self.assertRaisesRegex(ValueError, "unverified"):
                scaling_summary.summarize([dict(rows[0], **change), *rows[1:]], pins)
        with self.assertRaisesRegex(ValueError, "unexpected trial"):
            scaling_summary.summarize([*rows, rows[0]], pins)

    def test_optimized_metal_pairs_reproduce_only_with_matching_g13_variants(self):
        results = scaling.HERE/"results"
        pins = json.loads((results/"scaling-pins.json").read_bytes())
        optimized = scaling.optimized_pins(pins)
        changed = {key for key in pins if pins[key] != optimized[key]}
        self.assertEqual(changed, {f"{label}-{n}" for label in ("row_sum", "batch_sum", "gemm", "gemm4")
                                   for n in scaling.CASES[label]})
        rows = list(map(json.loads, (results/"m1-ultra-o3-metal.jsonl").read_text().splitlines()))
        summary = scaling_summary.summarize(reversed(rows), pins, optimized=True)
        self.assertEqual(len(summary), 23)
        with (results/"m1-ultra-o3-metal.csv").open() as data:
            self.assertEqual(list(csv.DictReader(data)),
                             [{k: str(v) for k, v in row.items()} for row in summary])
        with self.assertRaisesRegex(ValueError, "unverified"):
            scaling_summary.summarize(rows, pins)
        wrong_order = dict(rows[0], metal_first=not rows[0]["metal_first"])
        with self.assertRaisesRegex(ValueError, "unverified"):
            scaling_summary.summarize([wrong_order, *rows[1:]], pins, optimized=True)
