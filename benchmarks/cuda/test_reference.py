"""Offline checks for the M25 evidence format and driver protocol."""
import contextlib
import io
import json
import struct
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import orbstack
import reference as ref
from fixture_runner import digest, encode


class ReferenceTests(unittest.TestCase):
    def test_image_headers_and_payloads(self):
        tex = dict(shape=[1, 1], coordinates="normalized", filter="linear", rgba_f32=[1, 2, 3, 4])
        self.assertEqual(ref.pack({"texture": tex}),
                         struct.pack("<4I4f", 1, 1, 1, 0x4b540203, 1, 2, 3, 4))
        self.assertEqual(ref.pack({"surface": {"shape": [3], "bytes": [7, 8, 9]}}),
                         struct.pack("<4I4B", 3, 1, 1, 0x4b530001, 7, 8, 9, 0))
        for bad in (dict(tex, shape=[2]), dict(tex, shape=[]), dict(tex, rgba_u32=[1]*4),
                    dict(shape=[1], rgba_u32=[1]*4, filter="linear"), dict(tex, filter="unknown")):
            self.assertRaises(ValueError, ref.pack, {"texture": bad})
        self.assertRaises(ValueError, ref.pack, {"surface": {"shape": [2], "bytes": [1]}})

    def setUp(self):
        self.path = Path(next(iter(ref.MODULES)))
        self.case = dict(params=[{"buf": "z"}, {"buf": "x"}, {"u32": 3}],
                         block=[8, 1, 1], grid=[2, 1, 1], dynamic_shared=128,
                         bufs={"x": {"u32_lin": [1, 1, 3]}, "z": {"zeros": 4}},
                         check={"buf": "z", "u32": [6]})
        self.buffers, self.expected = ref.layout(self.case)
        self.item = ref.descriptor(self.path, "sum", self.case, False)
        self.meta = dict(dev="test", driver=13010, sm=89, bytes=16, guards=True)
        self.row = dict(self.item, backend="cuda", device=self.meta, math_ok=True,
                        output_hex=self.expected.hex(), output_sha256=digest(self.expected),
                        expected_hex=self.expected.hex())

    def test_driver_order_guards_and_inputs(self):
        raw = self.expected + self.buffers["x"]

        def launch(data, **meta):
            reply = encode(dict(self.meta, **meta)) + b"\n" + data
            with patch("reference.subprocess.run", return_value=CompletedProcess([], 0, reply)) as run:
                output = ref.launch(self.path, "sum", self.case, self.buffers, "runner")
                self.assertEqual(run.call_args.args[0][4:],
                                 "2 1 1 8 1 1 128 b4 b12 u3".split())
                self.assertEqual(run.call_args.kwargs["input"], bytes(4) + self.buffers["x"])
                return output

        self.assertEqual(launch(raw), (self.expected, self.meta))
        for bad in [raw[:-1], raw + b"x", raw[:-1] + b"x"]:
            self.assertRaises(ValueError, launch, bad)
        for meta in [dict(guards=False), dict(bytes=8), dict(driver=0), dict(sm=True),
                     dict(dev="Apple M1 Ultra")]:
            self.assertRaises(ValueError, launch, raw, **meta)

    def test_guest_launch_preserves_scalar_bits_and_isolates_only_the_requested_entry(self):
        case = dict(self.case, params=[{"buf": "x"}, {"buf": "z"}, {"f32": -0.5}])
        args, order, raw = ref.arguments(self.path, "sum", case, self.buffers)
        self.assertEqual(args[-1], f"u{0xbf000000}")
        self.assertEqual(order, ["x", "z"])
        self.assertEqual(raw, self.buffers["x"] + bytes(4))
        header = b".target sm_89\n.extern .shared .b8 data[];\n"
        entry = b".visible .entry sum()\n{\n ret;\n}\n"
        source = header + entry.replace(b"sum", b"prefix") + entry + entry.replace(b"sum", b"sum2")
        self.assertEqual(orbstack.isolate(source, "sum"), header + entry)
        self.assertRaises(ValueError, orbstack.isolate, source, "missing")

    def test_metal_evidence_cannot_be_used_as_nvidia_results(self):
        report = Path(__file__).parent/"results/m25-orbstack.jsonl"
        with self.assertRaisesRegex(ValueError, "invalid"):
            ref.read_cuda(report)

    def test_verify_every_tier_and_padding(self):
        arena = self.buffers["x"].ljust(256, b"\0") + self.expected

        def evaluate(**fields):
            def result(args, **kwargs):
                tier = args[args.index("--g13")+1][2:]
                row = dict(kernel="sum", tier=tier, mode="g13", fp="contract", ok=True,
                           sim_ok=True, sim_ulp=0, hash=tier, cpu_output_hex=arena.hex())
                if tier == "O3":
                    row.update(fields)
                return CompletedProcess(args, 0, encode(row))

            with patch("reference.subprocess.run", side_effect=result):
                return ref.offline(self.path, "sum", self.case, self.buffers, "cli")

        self.assertEqual(evaluate(), (self.expected, {t: t for t in ref.TIERS}))
        for invalid in [dict(sim_ok=False), dict(sim_ulp=1), dict(tier="O1"),
                        dict(mode="ptx"), dict(fp="fast")]:
            self.assertRaises(ValueError, evaluate, **invalid)
        for bad in [arena[:-1], arena[:128]+b"x"+arena[129:], arena[:-1]+b"x"]:
            self.assertRaises(ValueError, evaluate, cpu_output_hex=bad.hex())

    def test_reject_incomplete_or_inconsistent_evidence(self):
        def read(rows):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"run.jsonl"
                path.write_bytes(b"\n".join(map(encode, rows)))
                return ref.read_cuda(path)

        def compare(rows, output=self.expected):
            return ref.compare_cuda(read(rows), self.item, self.expected, output, 16)

        self.assertTrue(compare([self.row])["nvidia_matches_kir"])
        result = compare([self.row], bytes(4))
        self.assertTrue(result["nvidia_math_ok"])
        self.assertFalse(result["nvidia_matches_kir"])
        for update in [dict(id="other"), dict(case_sha256="changed"), dict(block=[1, 1, 1]),
                       dict(expected_hex=""), dict(math_ok=1), dict(output_hex="00"),
                       dict(output_sha256="changed"), dict(device=dict(self.meta, guards=False))]:
            self.assertRaises(ValueError, compare, [dict(self.row, **update)])
        other = dict(self.row, id="other", device=dict(self.meta, dev="other"))
        for rows in [[], [self.row, self.row], [self.row, other]]:
            self.assertRaises(ValueError, read, rows)

    def test_reject_changed_module_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/self.path).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                next(ref.fixtures(Path(tmp)))

    def test_comparison_exit_status_separates_math_and_device_mismatches(self):
        def compare(probe, cuda, kir, extra=False):
            item = ref.descriptor(self.path, "sum", self.case, probe)
            row = dict(self.row, **item, output_hex=cuda.hex(), output_sha256=digest(cuda),
                       math_ok=cuda == self.expected)
            records = {row["id"]: row}
            if extra:
                records["other"] = row
            out, err = io.StringIO(), io.StringIO()
            with (patch("sys.argv", ["reference.py", ".", "--compare", "test.jsonl"]),
                  patch("reference.read_cuda", return_value=records),
                  patch("reference.fixtures", return_value=[(self.path, "sum", self.case, probe)]),
                  patch("reference.offline", return_value=(kir, {})),
                  contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
                ref.main()
            return json.loads(out.getvalue()), json.loads(err.getvalue())

        row, stats = compare(True, bytes(4), bytes(4))
        self.assertTrue(row["nvidia_matches_kir"])
        self.assertEqual(stats["nvidia_math_mismatches"], 1)
        self.assertEqual(stats["math_mismatches"], 1)
        with self.assertRaisesRegex(SystemExit, "outputs differ"):
            compare(True, self.expected, bytes(4))
        with self.assertRaisesRegex(SystemExit, "control case failed"):
            compare(False, bytes(4), bytes(4))
        with self.assertRaisesRegex(SystemExit, "unexpected NVIDIA results"):
            compare(False, self.expected, self.expected, extra=True)
