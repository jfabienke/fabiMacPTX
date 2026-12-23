# SPDX-License-Identifier: MIT OR Apache-2.0
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import autotune as tune

REPORTS = Path(__file__).parent / "results/mi350x-p3-2026-12-20"


class TuningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.device = json.loads((REPORTS/"burst.json").read_bytes())["device"]
        cases = []
        sums = {}
        for n in tune.matrix.SIZES:
            for fmt in ("f16", "bf16"):
                for v in tune.matrix.P11:
                    name = tune.name(n, fmt, v)
                    group = tune.matrix.packing_group(v)
                    side = 128 if "tile4" in v else 64
                    block = 128 if v == "k16" else 256
                    grid = n*n//2048 if group == 4 else (n//side)**2
                    cases.append(dict(name=name, n=n, input=4*n*n, output=4*n*n, block=block,
                                      grid=grid, unit_bytes=1, spills=0, holdout=True, group=group))
                    path = self.root/(name+".hsaco")
                    path.write_bytes(name.encode())
                    sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = [dict(name=c["name"], batch=1, flops=2*c["n"]**3,
                     ns=[80 if "pipe" in c["name"] else 100]*tune.fp64.SAMPLES)
                for c in cases+cases[::-1]]
        self.first = dict(device=self.device, manifest=dict(study="p11", cases=cases, sha256=sums),
                          rows=rows, utc="first")
        self.second = copy.deepcopy(self.first)
        self.second["utc"] = "second"

    def profile(self):
        return tune.select(self.first, self.second, self.root)

    def test_select_and_bounded_lookup(self):
        profile = self.profile()
        self.assertEqual(len(profile["choices"]), 12)
        self.assertTrue(all(q["status"] == "selected" for q in profile["choices"]))
        args = (self.root, 512, "f16", "row")
        variant, data = tune.lookup(profile, self.device, *args)
        self.assertEqual(variant, "piperow")
        self.assertEqual(data, b"gemm_512_piperow_f16")
        with self.assertRaises(ValueError):
            tune.lookup(profile, dict(self.device, hip_driver_version=99), *args)
        (self.root/"gemm_512_piperow_f16.hsaco").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            tune.lookup(profile, self.device, *args)
        self.assertEqual(self.profile()["choices"][1]["status"], "remeasure-object")

    def test_check_both_directions_without_reranking(self):
        row = next(r for r in reversed(self.second["rows"]) if r["name"] == "gemm_512_piperow_f16")
        row["ns"] = [98]*tune.fp64.SAMPLES
        profile = self.profile()
        self.assertEqual(profile["choices"][1]["status"], "insufficient-margin")
        with self.assertRaises(ValueError):
            tune.lookup(profile, self.device, self.root, 512, "f16", "row")
        self.second["manifest"]["sha256"]["gemm_512_piperow_f16.hsaco"] = "a"*64
        self.assertEqual(self.profile()["choices"][1]["status"], "confirmation-mismatch")

    def test_reject_incomplete_or_incompatible_measurements(self):
        with self.assertRaises(ValueError):
            tune.select(self.first, self.first, self.root)
        self.second["device"]["warp_size"] = 32
        with self.assertRaises(ValueError):
            self.profile()
        self.second["device"]["warp_size"] = 64
        self.second["rows"][3]["guards_ok"] = False
        with self.assertRaises(ValueError):
            self.profile()
        del self.second["rows"][3]["guards_ok"]
        self.second["rows"].pop()
        with self.assertRaises(ValueError):
            self.profile()

    def test_historical_winners_are_ranked_before_artifact_validation(self):
        reports = [json.loads((REPORTS/(n+".json")).read_bytes()) for n in ("burst", "holdout")]
        profile = tune.select(*reports, self.root)
        self.assertEqual([q["variant"] for q in profile["choices"]],
                         ["burst_1_8_128", "burst_2_8_64", "wave_4_8_64"])
        self.assertTrue(all(q["status"] == "remeasure-object" for q in profile["choices"]))
