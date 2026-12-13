import unittest

from tiers import TIERS, validate


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        common = dict(workload="separate", n=1024, verified=True, dispatches=4)
        self.rows = [dict(common, path="kir", tier=t) for t in TIERS]
        self.rows.extend(dict(common, path=p, reps=65, device="test") for p in ("metal", "kir_msl"))

    def test_requires_all_tiers_and_both_shaders(self):
        self.assertEqual(len(validate(self.rows, "separate", 1024, 65)), 5)
        for group in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                validate(group, "separate", 1024, 65)

    def test_rejects_mismatched_gpu_results(self):
        for changed in (dict(n=256), dict(verified=False), dict(dispatches=1),
                        dict(reps=1), dict(device="other")):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate([*self.rows[:-1], {**self.rows[-1], **changed}], "separate", 1024, 65)
