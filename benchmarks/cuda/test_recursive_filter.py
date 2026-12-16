"""Independent filter recurrences in byte units and lane access checks."""
import unittest

import hardware
import recursive_filter


class RecursiveFilterTests(unittest.TestCase):
    def test_two_passes_with_quantized_intermediate(self):
        for group in ("h55a", "h55b"):
            (_, _, _, case, _), = hardware.fixtures(hardware.HERE, group)
            buffers, expected = hardware.reference.layout(case)
            for i in range(128):
                line = buffers["x"][i::128]
                if group == "h55a":
                    def smooth(seq):
                        y = seq[0]
                        for x in seq:
                            y = 0.375*y+0.625*x
                            yield y
                    front = [int(y) for y in smooth(line)]
                    back = list(smooth(line[::-1]))[::-1]
                    values = [(a+b)/2 for a, b in zip(front, back, strict=True)]
                else:
                    def smooth(seq):
                        prev = last = seq[0]/2
                        for a, b in zip(seq, [seq[0], *seq[:-1]], strict=True):
                            last, prev = (4*a+2*b+5*last-prev)/16, last
                            yield last
                    front = [int(y) for y in smooth(line)]
                    back = list(smooth([line[-1], *line[:0:-1]]))[::-1]
                    values = [a+b for a, b in zip(front, back, strict=True)]
                for v, byte in zip(values, expected[i::128], strict=True):
                    # An FP32 rounding at a truncation boundary may shift a byte by one.
                    self.assertLessEqual(abs(int(v)-byte), 1)

    def test_reject_cross_lane_and_premature_readback(self):
        for key, offset in (("x", 4), ("z", 0), ("x", 128)):
            columns = recursive_filter.Columns()
            self.assertRaises(ValueError, columns.access, 0, key, offset, 4, True)
            self.assertRaises(ValueError, columns.finish)
