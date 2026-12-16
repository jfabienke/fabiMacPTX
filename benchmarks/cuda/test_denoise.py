"""Regression cases for point sampling, diagnostic masks and G13 exponential decoding."""
import math
import struct
import unittest

import denoise
import hardware
import silicon


class DenoisingTests(unittest.TestCase):
    def test_ray_elevation_for_signed_slopes(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h49a")
        inputs, expected = hardware.reference.layout(case)
        heights = [rgba[0] for rgba in struct.iter_unpack("<4f", inputs["x"][16:])]
        angles = [math.atan2(z-heights[0], x) for x, z in enumerate(heights[1:], 1)]
        self.assertLess(min(angles), 0)
        self.assertGreater(max(angles), math.pi/4)
        self.assertEqual(expected, struct.pack("<32f", *angles))

    def test_bilateral_rgb_weights_filter_all_channels(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h49b")
        inputs, expected = hardware.reference.layout(case)
        pixels = list(struct.iter_unpack("<4f", inputs["x"][16:]))
        self.assertEqual(case["constants"]["cGaussian"]["f32"], [0.5, 1, 0.5]+[0]*61)
        for i, center in enumerate(pixels):
            y, x = divmod(i, 8)
            neighbors = []
            for j in range(9):
                dy, dx = j//3-1, j % 3-1
                p = pixels[min(3, max(0, y+dy))*8+min(7, max(0, x+dx))]
                weight = math.exp(-math.log(2)*(dx*dx+dy*dy)-math.dist(p[:3], center[:3])**2/0.5)
                neighbors.append((weight, p))
            for k in range(4):
                raw = 255*math.fsum(w*p[k] for w, p in neighbors)/math.fsum(w for w, _ in neighbors)
                self.assertEqual(int(raw), expected[4*i+k])
                self.assertGreater(abs(raw-round(raw)), 0.0001)
        pin, = hardware.records(hardware.manifest("h49b"))
        trace = pin["native"]["trace"]
        self.assertEqual(trace["backedges"], sum(access.loop_repeats))
        self.assertEqual((trace["exp2"], trace["constant_reads"]), (32*9, 32*6))

    def test_exp2_requires_reviewed_mode_register_source_and_exact_opcode(self):
        word = bytes.fromhex("0a8d48d20014")
        stop = bytes.fromhex("8800")
        self.assertRaises(ValueError, silicon.decode, word+stop, 16, 1)
        op, _, dst, args, _ = silicon.decode(word+stop, 16, 1, exp2=True)[0]
        self.assertEqual((op, dst, args), (10, 35, (36,)))
        for bit in (8, 15, 22, 23, 24, 25, 28, 29, 30, 31, 32, 46, 47):
            invalid = (int.from_bytes(word, "little") ^ (1 << bit)).to_bytes(6, "little")
            self.assertRaises(ValueError, silicon.decode, invalid+stop, 16, 1, exp2=True)

    def test_nearest_neighbor_filter_and_diagnostic_mask(self):
        cases = {name: case for _, name, _, case, _ in hardware.fixtures(hardware.HERE, "h35a")}
        case = cases[denoise.KNN]
        inputs, expected = hardware.reference.layout(case)
        mask = cases[denoise.KNN_DIAG]["check"]["u32"]
        self.assertEqual(mask.count(255), 32)
        pixels = list(struct.iter_unpack("<4f", inputs["x"][16:]))

        def point(x, y):
            return pixels[8*max(0, min(y, 7))+max(0, min(x, 7))][:3]

        for index, color in enumerate(mask):
            y, x = divmod(index, 8)
            center = point(x, y)
            neighbors = []
            for j in range(-3, 4):
                for i in range(-3, 4):
                    pixel = point(x+i, y+j)
                    w = math.exp(-20*math.dist(center, pixel)**2-(i*i+j*j)/49)
                    neighbors.append((w, pixel))
            matched = sum(w > 0.02 for w, _ in neighbors) >= 39
            self.assertEqual(color, 255 if matched else 0xff0000)
            alpha = 0.25 if matched else 0.75
            for channel, original in enumerate(center):
                weighted = sum(w*p[channel] for w, p in neighbors)/sum(w for w, _ in neighbors)
                self.assertEqual(expected[4*index+channel], int(255*(alpha*original+(1-alpha)*weighted)))

    def test_filter_read_counts_distinguish_reused_weights_and_full_search(self):
        for group in ("h35a", "h35b", "h36a", "h36b"):
            for row in hardware.records(hardware.manifest(group)):
                name = row["entry"]
                trace = row["native"]["trace"]
                diagnostic = "diag" in name
                if "NLM2" in name:
                    samples = 2*64 if diagnostic else 2*49+64+1
                    self.assertEqual((trace["barriers"], trace["shared_high_water"]), (1, 256))
                elif "NLM" in name:
                    samples = 2*49*49 + (0 if diagnostic else 50)
                else:
                    samples = 50
                self.assertEqual(trace["load"], samples*64*7)
                self.assertEqual(trace["exp2"], 64 if "NLM2" in name else 64*49)
                self.assertEqual(trace["store"], 64)
