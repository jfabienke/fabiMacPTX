"""Cross-check escape times and the in-place pixel access contract."""
import unittest

import hardware
import silicon


class MandelbrotTests(unittest.TestCase):
    def test_all_precisions_agree_on_escape_and_refinement(self):
        escape = [2, 4, 4, 5, 0, 5, 3, 3, 2, 5, 8, 0, 0, 18, 4, 3,
                  2, 7, 0, 0, 0, 18, 4, 3, 2, 4, 5, 10, 0, 12, 3, 3]
        fresh = bytes((n+3)*v % 256 if n else 0 for n in escape for v in (11, 23, 37, 0))
        seen = set()
        for cohort in ("h37a", "h37b", "h38a", "h38b"):
            cases = hardware.fixtures(hardware.HERE, cohort)
            pins = hardware.records(hardware.manifest(cohort))
            for (_, name, _, case, _), pin in zip(cases, pins, strict=True):
                seen.add(name)
                trace = pin["native"]["trace"]
                inputs, actual = hardware.reference.layout(case)
                if cohort.startswith("h37"):
                    self.assertEqual(actual, fresh)
                    self.assertEqual((trace.get("load", 0), trace["store"]), (0, 32))
                    continue
                self.assertEqual((trace["load"], trace["store"]), (136, 16))
                old = inputs["z"]
                expected = bytearray(old)
                for i in range(32):
                    neighbors = [j for j in range(32) if abs(i % 8-j % 8)+abs(i//8-j//8) == 1]
                    if any(abs(old[4*i+k]-old[4*j+k]) > 10 for j in neighbors for k in range(3)):
                        for k in range(4*i, 4*i+3):
                            expected[k] = int(old[k]+(fresh[k]-old[k])/32+0.5)
                self.assertEqual(actual, expected)
                self.assertEqual(actual[3::4], bytes(range(32)))
        self.assertEqual(len(seen), 6)

    def test_refinement_rejects_races_wrapping_and_wrong_writers(self):
        stencil = silicon.Refinement()
        self.assertRaises(ValueError, stencil.access, 7, 32, 4, True)
        self.assertRaises(ValueError, stencil.access, 3, 12, 2, False)
        for lane in range(32):
            for delta in (0, -8, 8, -1, 1):
                if (delta == -1 and lane % 8 == 0) or (delta == 1 and lane % 8 == 7):
                    continue
                if 0 <= lane+delta < 32:
                    stencil.access(lane, 4*(lane+delta), 4, True)
        stencil.access(3, 12, 2, False)
        self.assertRaises(ValueError, stencil.access, 3, 12, 4, True)
        self.assertRaises(ValueError, stencil.access, 4, 14, 1, False)
        self.assertRaises(ValueError, stencil.access, 3, 15, 1, False)
        self.assertRaises(ValueError, stencil.finish)

    def test_only_rgb_divisions_repeat_on_boundary_lanes(self):
        boundary = [i for i in range(32) if i % 8 in (3, 4)]
        check = silicon.Refinement.check_repeat
        for edge in (2, 3, 4):
            check(edge, boundary)
            self.assertRaises(ValueError, check, edge, range(32))
            self.assertRaises(ValueError, check, edge, [i+1 for i in boundary])
        self.assertRaises(ValueError, check, 1, boundary)
