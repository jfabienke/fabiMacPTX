"""Cross-check packed real FFT rotations using complex double precision."""
import cmath
import math
import unittest

import fourier
import hardware


def split(a, b, rotation):
    even = (a+b.conjugate())/2
    odd = (a-b.conjugate())/(2j)
    return even+rotation*odd, (even-rotation*odd).conjugate()


def merge(a, b, rotation):
    even = a+b.conjugate()
    odd = 1j*rotation.conjugate()*(a-b.conjugate())
    return even+odd, (even-odd).conjugate()


class FourierTests(unittest.TestCase):
    def test_packed_transforms_match_complex_formulas(self):
        for group in ("h61a", "h61b", "h61c"):
            (_, name, _, case, _), = hardware.fixtures(hardware.HERE, group)

            def texels(key):
                rgba = case["bufs"][key]["texture"]["rgba_f32"]
                return [complex(*rgba[i:i+2]) for i in range(0, len(rgba), 4)]

            a = texels("x")
            b = texels("y") if group == "h61c" else None
            expected = case["check"]["f32"]
            actual = [complex(*expected[i:i+2]) for i in range(0, len(expected), 2)]
            ref = [complex(-81, -81)]*len(actual)
            for lane in range(16):
                for (p, q), (u, v), k in fourier.pairs(name, lane):
                    rotation = cmath.exp(1j*math.pi*k/8)
                    if group == "h61a":
                        pair = split(a[p], a[q], rotation)
                    elif group == "h61b":
                        pair = merge(a[p], a[q], rotation.conjugate())
                    else:
                        x, y = split(a[p], a[q], rotation)
                        z, w = split(b[p], b[q], rotation)
                        pair = merge(x*z/8, y*w/8, rotation)
                    ref[u], ref[v] = pair
            for got, want in zip(actual, ref, strict=True):
                self.assertLess(abs(got-want), 0.00001)
            if group == "h61a":
                self.assertEqual([i for i, v in enumerate(actual) if v == complex(-81, -81)], [17, 27])

    def test_postprocess_zero_signs_survive_packing(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h61a")
        values = case["check"]["f32"]
        for index in (17, 53):
            self.assertEqual(values[index], 0)
            self.assertEqual(math.copysign(1, values[index]), -1)

    def test_only_self_pairs_repeat_stores(self):
        for name, repeats in [(fourier.POST, 4), (fourier.PRE, 8), (fourier.BOTH, 8)]:
            check = fourier.BinAccess(name)
            count = 0
            for lane in range(16):
                for key, offset, store, _ in fourier.events(name, lane):
                    count += check.access(lane, key, offset, 4, store)
            self.assertEqual(count, repeats)
            check.finish()

    def test_bin_checker_rejects_missing_or_misdirected_reads(self):
        check = fourier.BinAccess(fourier.POST)
        self.assertRaises(ValueError, check.access, 0, "x", 16, 4, False)
        self.assertRaises(ValueError, check.finish)
