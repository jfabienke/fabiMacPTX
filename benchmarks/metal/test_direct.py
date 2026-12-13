import unittest

from direct import check, summarize


class DirectComparisonTest(unittest.TestCase):
    def setUp(self):
        common = dict(workload="repeat", n=1024, verified=True, round=1, rounds=6)
        self.rows = [dict(common, path="kir", tier="O3")]
        self.rows.extend(dict(common, path=p, reps=65, device="test", dispatches=1,
                              reset_each=True, gpu_ns=4000) for p in ("metal", "kir_msl"))
        self.rows.append(dict(common, path="iogpu", tier="O3", reps=65, guards=True,
                              rc_before=1, rc=1, gpu_ns=4000))

    def test_bad_guard_or_recovery_invalidates_round(self):
        self.assertEqual(len(check(self.rows, "repeat", 1024, 65, 1)), 4)
        for changed in (dict(guards=False), dict(rc=2), dict(rc_before=2), dict(rc=2, rc_before=2),
                        dict(tier="O2"), dict(gpu_ns=0)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check([*self.rows[:-1], {**self.rows[-1], **changed}], "repeat", 1024, 65, 1)

    def test_unmatched_replays_or_partial_run_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.rows)
        self.rows[1]["reset_each"] = False
        with self.assertRaises(ValueError):
            check(self.rows, "repeat", 1024, 65, 1)
