# SPDX-License-Identifier: MIT OR Apache-2.0
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import matrix

REPORTS = Path(__file__).parent / "results/mi350x-p3-2026-12-20"


class MatrixTests(unittest.TestCase):
    def test_sweeps_and_selected_objects(self):
        for name, count in (("sweep", 54), ("burst", 90), ("holdout", 24), ("panels", 39)):
            report = json.loads((REPORTS / f"{name}.json").read_bytes())
            self.assertEqual(len(matrix.rates(report)), count)
            report["rows"].pop()
            with self.assertRaises(ValueError):
                matrix.validate(report)
        hashes = json.loads((REPORTS / "burst.json").read_bytes())["manifest"]["sha256"]
        for name in ("holdout", "panels"):
            final = json.loads((REPORTS / f"{name}.json").read_bytes())["manifest"]["sha256"]
            for n, winner in [(512, "burst_1_8_128"), (1024, "burst_2_8_64"), (2048, "wave_4_8_64")]:
                self.assertEqual(final[f"gemm_{n}_auto.hsaco"], hashes[f"gemm_{n}_{winner}.hsaco"])

    def test_p4_requires_matching_controls_packing_and_sweeps(self):
        cases = [dict(name=f"gemm_{n}_{v}_{kind}", n=n, holdout=True,
                      group=4 if v == "k16" else 8)
                 for n in matrix.SIZES for v in matrix.P4 for kind in ("f16", "bf16")]
        rows = [dict(name=q["name"], batch=1, flops=2*q["n"]**3,
                     ns=[100 if q["group"] == 8 else 200]*matrix.fp64.SAMPLES)
                for q in cases + cases[::-1]]
        report = dict(manifest=dict(study="p4", cases=cases), rows=rows)
        rates = matrix.rates(report)
        self.assertEqual(len(rates), 30)
        self.assertEqual(rates["gemm_512_k32_f16"], 2*rates["gemm_512_k16_f16"])
        cases[0]["group"] = 8
        with self.assertRaises(ValueError):
            matrix.validate(report)
        cases[0]["group"] = 4
        rows[-1]["ns"][0] = 0
        with self.assertRaises(ValueError):
            matrix.validate(report)
        cases.pop()
        with self.assertRaises(ValueError):
            matrix.validate(report)

    def test_p5_rejects_missing_wave_control_and_unpaired_samples(self):
        cases = [dict(name=f"gemm_{n}_{v}_{kind}", n=n, holdout=True,
                      group=4 if v == "k16" else 8)
                 for n in matrix.SIZES for v in matrix.P5 for kind in ("f16", "bf16")]
        rows = [dict(name=q["name"], batch=1, flops=2*q["n"]**3,
                     ns=[100]*matrix.fp64.SAMPLES) for q in cases + cases[::-1]]
        report = dict(manifest=dict(study="p5", cases=cases), rows=rows)
        self.assertEqual(len(matrix.rates(report)), 66)
        sample = rows.pop()
        with self.assertRaises(ValueError):
            matrix.validate(report)
        rows.append(sample)
        cases[-1]["name"] = cases[1]["name"]
        with self.assertRaises(ValueError):
            matrix.validate(report)

    def test_p11_layout_controls(self):
        self.check_row_controls("p11", matrix.P11, 78)
        self.assertEqual(matrix.locality("piperow", 2048, 2)["panels_per_16"], 17)
        self.assertEqual(matrix.locality("piperowgroupxor", 2048, 2), dict(
            panels_per_16=8, a_slots_mod_128=8, a_slots_mod_256=16))

    def test_p7_controls(self):
        self.check_row_controls("p7",matrix.P7,54)

    def test_p6_requires_row_major_and_matched_controls(self):
        self.check_row_controls("p6",matrix.P6,30)

    def check_row_controls(self, study, variants, count):
        cases = [dict(name=f"gemm_{n}_{v}_{kind}", n=n, holdout=True,
                      group=1 if "row" in v else 4 if v == "k16" else 8)
                 for n in matrix.SIZES for v in variants for kind in ("f16", "bf16")]
        rows = [dict(name=q["name"], batch=1, flops=2*q["n"]**3,
                     ns=[100]*matrix.fp64.SAMPLES) for q in cases + cases[::-1]]
        report = dict(manifest=dict(study=study, cases=cases), rows=rows)
        self.assertEqual(len(matrix.rates(report)), count)
        cases[-1]["group"] = 8
        with self.assertRaises(ValueError):
            matrix.validate(report)
        cases[-1]["group"] = 1
        sample = rows.pop()
        with self.assertRaises(ValueError):
            matrix.validate(report)
        rows.append(sample)
        cases.pop(2)
        with self.assertRaises(ValueError):
            matrix.validate(report)

    def test_independent_host_reference_and_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "host.so"
            subprocess.run(["c++", "-shared", "-fPIC", "-O2", "-ffp-contract=off",
                            matrix.fp64.HERE / "gemm_reference.cpp", "-o", lib], check=True)
            with patch.object(matrix.fp64, "HERE", Path(tmp)):
                for holdout in (True, False):
                    for kind, group in (("f16", 4), ("bf16", 4), ("f16", 8), ("bf16", 8),
                                        ("f16", 1), ("bf16", 1), ("f32", 1), ("f64", 1)):
                        data, ref = matrix.packed(16, kind, holdout, group if kind in ('f16', 'bf16') else 4)
                        if kind == "bf16":
                            x = [struct.unpack("<f", b"\x00\x00" + word)[0]
                                 for word, in struct.iter_unpack("<2s", data)]
                        else:
                            fmt = {"f16": "<e", "f32": "<f", "f64": "<d"}[kind]
                            x = [v for v, in struct.iter_unpack(fmt, data)]
                        expected = struct.unpack("<256" + ("d" if kind == "f64" else "f"), ref)

                        def elem(k, i):
                            if kind in ("f16", "bf16") and group == 1 and k < 16:
                                return x[i*16+k]
                            return x[(k//group*16+i)*group+k%group]

                        got = tuple(sum(elem(k, i)*elem(k+16, j) for k in range(16))
                                    for i in range(16) for j in range(16))
                        self.assertEqual(expected, got)
