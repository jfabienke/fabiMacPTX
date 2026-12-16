"""Numerical and launch checks for the texture and volume renderers."""
import struct
import unittest

import bicubic
import hardware
import silicon
import volume


class RenderingTests(unittest.TestCase):
    def test_spline_and_catmull_rom_weights_and_packed_outputs(self):
        for mode in (bicubic.LINEAR, bicubic.SPLINE, bicubic.FAST, bicubic.CATROM):
            for x in (-1.25, 0, 0.125, 3.75, 5):
                taps = bicubic.taps(x, mode)
                self.assertAlmostEqual(sum(w for _, w in taps), 1)
                self.assertAlmostEqual(sum(i*w for i, w in taps), x)
        cases = {name: case["check"]["u32"] for g in ("h41a", "h41b")
                 for _, name, _, case, _ in hardware.fixtures(hardware.HERE, g)}
        self.assertEqual(cases[bicubic.SPLINE], cases[bicubic.FAST])
        self.assertEqual(len(set(map(tuple, cases.values()))), 3)
        for packed in cases.values():
            self.assertTrue(all(v == (v & 255)*0x010101 for v in packed))

    def test_transfer_table_is_symmetric_and_preserves_surface_header(self):
        for g in ("h42a", "h42b"):
            (_, _, _, case, _), = hardware.fixtures(hardware.HERE, g)
            inputs, output = hardware.reference.layout(case)
            self.assertEqual(inputs["z"][:16], output[:16])
            if g == "h42a":
                a = case["bufs"]["x"]["texture"]["rgba_f32"]
                for i, p in enumerate(struct.iter_unpack("<4f", output[16:])):
                    for k in range(4):
                        self.assertEqual(p[k], sum(a[k:4*i:4])+(a[4*i+k]-a[k])/2)
            else:
                cells = list(struct.iter_unpack("<4f", output[16:]))
                self.assertEqual(len(cells), 16)
                for i, color in enumerate(cells):
                    self.assertEqual(color, cells[4*(i % 4)+i//4])
                    self.assertEqual(color[3], 0.5)

    def test_camera_and_per_ray_work(self):
        for g in ("h43a", "h43b", "h43c"):
            cases = hardware.fixtures(hardware.HERE, g)
            for pin, (_, name, _, case, _) in zip(hardware.records(hardware.manifest(g)), cases, strict=True):
                trace = pin["native"]["trace"]
                self.assertEqual(trace["constant_reads"], 32*12)
                self.assertEqual(trace["rsqrt"], 32)
                if name == volume.REGULAR:
                    self.assertEqual(case["check"]["u32"], [0]*32)
                    self.assertEqual(trace["ray_samples"], 5055)
                    self.assertEqual(trace["load"], 5055*14)
                else:
                    self.assertGreater(len(set(case["check"]["u32"])), 1)
                    self.assertEqual(trace["ray_samples"], 96)

    def test_rsqrt_and_exp2_are_separately_gated(self):
        code = bytes.fromhex("0a8d489200148800")
        self.assertRaises(ValueError, silicon.decode, code, 16, 1)
        self.assertRaises(ValueError, silicon.decode, code, 16, 1, exp2=True)
        self.assertEqual(silicon.decode(code, 16, 1, rsqrt=True)[0][0], 10)
