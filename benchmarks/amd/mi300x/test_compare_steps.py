# SPDX-License-Identifier: MIT OR Apache-2.0
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_steps as steps


class StepTests(unittest.TestCase):
    def test_paired_ratios_keep_identical_fixtures_separate(self):
        a = steps.Timing("first", "kernel", 1, 6, 10)
        b = steps.Timing("second", "kernel", 1, 18, 30)
        same = {"files": {"program.hsaco": "x"}}
        new = {"files": {"program.hsaco": "y"}}
        rows = list(steps.compare("test", [a, b], [a._replace(first=2, repeat=6), b],
                                  [same, same], [new, same]))
        self.assertEqual([r["group"] for r in rows], ["all", "changed", "identical"])
        self.assertAlmostEqual(rows[0]["geomean_ratio"], 2**0.5)
        self.assertAlmostEqual(rows[0]["sum_ratio"], 32/28)
        self.assertEqual(rows[1]["median_ratio"], 2)
        self.assertEqual(rows[2]["median_ratio"], 1)
        with self.assertRaisesRegex(ValueError, "drift"):
            list(steps.compare("test", [a], [b], [same], [new]))

    def test_spill_size_can_change_but_geometry_and_user_outputs_cannot(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "000").mkdir()

            def fixture(spill, grid=1, expected="result"):
                data = f"buffer 0 global 8\nbuffer 1 spill {spill}\ndispatch {grid} 64 p0+0 p1+0\n".encode()
                (folder / "000/launch.txt").write_bytes(data)
                files = {"launch.txt": sha256(data).hexdigest(), "0.out": expected,
                         "program.hsaco": "code", "1.in": str(spill)}
                return steps.fixture(folder, dict(id="id", key="key", files=files, index=0))

            original = fixture(4)
            self.assertEqual(original, fixture(256))
            self.assertNotEqual(original, fixture(256, grid=2))
            self.assertNotEqual(original, fixture(256, expected="different"))

    def test_reject_bad_runs_wrong_binary_or_device(self):
        directory = Path(__file__).parent / "results/mi350x-corpus-corrected-2026-12-20"
        device = json.loads((directory / "device.json").read_text())
        self.assertEqual(len(steps.read_pair(directory, device)), 744)
        with self.assertRaisesRegex(ValueError, "device"):
            steps.read_pair(directory, dict(device, device_id=100))
        row = dict(id="case", index=0, key="key", hsaco_sha256="hash", status="pass",
                   dispatches=1, median_us=10)
        case = dict(row, files={"program.hsaco": "hash"})
        for changes in (dict(status="mismatch"), dict(hsaco_sha256="wrong"),
                        dict(dispatches=2), dict(median_us=0)):
            with self.subTest(changes=changes), patch.object(
                    steps, "load", side_effect=[[row], [dict(row, **changes)]]):
                with self.assertRaises(ValueError):
                    steps.read_pair(directory, device, [case])
