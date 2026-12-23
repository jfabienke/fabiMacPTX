import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch

import frontend_access as proof
import resident_frontends as bench
from fixture_runner import digest


class FrontendAccessTests(unittest.TestCase):
    def test_exact_bounds_and_binary_are_required(self):
        pin = dict(evidence=dict(trace=dict(si_sha256=digest(b"code"))),
                   bindings=dict(uniform_hex="11", usc_hex="22"))
        limits = [256, 0, 4]
        sample = dict(code=b"code".hex(), **pin["bindings"], fits=True, bounds=limits, proof_ns=[9]*21)
        self.assertEqual(proof.check(sample, pin, limits), (True, 9))
        rejected = dict(sample, fits=False, bounds=None)
        self.assertEqual(proof.check(rejected, pin, limits), (False, 9))
        for change in (dict(bounds=[255, 0, 4]), dict(bounds=[256, 0, 5]), dict(fits=False),
                       dict(code="aa"), dict(uniform_hex="33"), dict(usc_hex="00"),
                       dict(proof_ns=[9]*20), dict(proof_ns=[0]*21)):
            with self.assertRaises(ValueError):
                proof.check(dict(sample, **change), pin, limits)

    def test_launch_identities_match_reviewed_sources_and_arenas(self):
        pins = list(bench.fingerprints())
        self.assertEqual(pins, bench.PINS.read_text().splitlines())
        self.assertEqual(len(set(pins)), 33)

    def test_row_plans_bind_physical_groups_and_replay_evidence(self):
        self.assertEqual(list(bench.fingerprints(True)), bench.ROW_PINS.read_text().splitlines())
        for suffix, mode in (("qualify", "qualify"), ("smoke", "smoke"),
                             ("initial", "bench"), ("final", "bench")):
            path = bench.f.RESULTS / f"row-plan-{suffix}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            with contextlib.redirect_stdout(io.StringIO()):
                bench.summarize(rows, mode, True)
            for change in (dict(physical_groups=1), dict(row_hash="other"), dict(verified=False)):
                with self.assertRaises(ValueError):
                    bench.summarize([dict(rows[0], **change), *rows[1:]], mode, True)

    def test_incomplete_or_unverified_rows_are_rejected(self):
        cases = [("qualify", "-qualify"), ("smoke", "-smoke"), ("bench", "")]
        for mode, suffix in cases:
            path = bench.f.RESULTS / f"resident-frontends{suffix}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            with contextlib.redirect_stdout(io.StringIO()):
                bench.summarize(rows, mode)
            for change in (dict(verified=False), dict(health=[2, 1]), dict(pins="other"),
                           dict(count=True), dict(position=-1), dict(gpu_ns=[0])):
                with self.assertRaises(ValueError):
                    bench.summarize([*rows[:-1], dict(rows[-1], **change)], mode)
            for bad in (rows[:-1], [*rows[:-1], rows[0]]):
                with self.assertRaises(ValueError):
                    bench.summarize(bad, mode)

    def test_host_gate_precedes_live_invocation(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(bench.subprocess, "check_output") as run:
            with self.assertRaises(ValueError):
                bench.f.live_host()
            run.assert_not_called()
