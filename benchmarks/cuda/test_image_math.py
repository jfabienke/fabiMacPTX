"""Cross-check image fixtures with direct spatial and complex formulas."""
import cmath
import math
import unittest

import hardware
import image_math


class ImageMathTests(unittest.TestCase):
    def test_wave_matches_ideal_sine_times_cosine(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h63a")
        for i, height in enumerate(case["check"]["f32"]):
            y, x = divmod(i, 8)
            ref = 0.5*math.sin(x-3.5)*math.cos(2*y-3.5)
            self.assertLess(abs(height-ref), 1e-7)

    def test_spectrum_matches_complex_rotation(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h60b")
        data = iter(case["bufs"]["x"]["f32"])
        src = [complex(x, y) for x, y in zip(data, data, strict=True)]
        values = case["check"]["f32"]
        for lane in range(32):
            y, x = divmod(lane, 8)
            k = math.hypot(x-4, y-4)*math.tau/32
            phase = cmath.exp(1j*math.sqrt(9.81*k)/64)
            ref = src[9*y+x]*phase + (src[-1-9*y-x]*phase).conjugate()
            self.assertLess(abs(complex(*values[2*lane:2*lane+2])-ref), 6e-6)

    def test_postprocess_border_gain_and_clamp(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h60a")
        data = case["bufs"]["x"]["texture"]["rgba_f32"]
        pixels = [list(map(lambda v: int(v*255), data[i:i+3])) for i in range(0, len(data), 4)]
        _, output = hardware.reference.layout(case)
        for i in range(32):
            neighbors = (i, i-8 if i >= 8 else i, i+8 if i < 24 else i,
                         i-1 if i % 8 else i, i+1 if i % 8 < 7 else i)
            sums = [0, 0, 0]
            for j in neighbors:
                for c in range(3):
                    sums[c] += pixels[j][c] << int(sum(pixels[j])/765 > 0.5)
            self.assertEqual(list(output[4*i:4*i+4]), [min(255, s//5) for s in sums]+[0])

    def test_each_apron_word_written_once_before_barrier(self):
        tile = []
        for lane in range(32):
            reads = []
            for key, offset, store, phase in image_math.accesses(image_math.POST, lane):
                if key == "shared":
                    self.assertEqual(phase, int(not store))
                    (tile if store else reads).append(offset)
            self.assertEqual(len(set(reads)), 5)
        self.assertEqual(sorted(tile), list(range(0, 240, 4)))
