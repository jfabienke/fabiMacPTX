import unittest

from adapter_latency import measure, summarize


class LatencyTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(label="vec", n=4, variant="air", mode="replay", verified=True,
                        setup_ns=[100, 8, 2], first_result_ns=1120, deferred_compile_ns=300,
                        dispatch_ns=[1000, 45, 50, 60], ns=[20, 25, 30])

    def test_setup_includes_deferred_work_and_warm_median_excludes_first(self):
        self.assertEqual(measure(self.row), (1120, 50, 25, 410))

    def test_resident_transfers_are_bounded_and_symmetric(self):
        counts = dict(arena_bytes=8192, warm_upload_bytes=4096, publish_bytes=4096)
        self.assertEqual(measure({**self.row, **counts}), measure(self.row))
        for change in (dict(arena_bytes=4000), dict(publish_bytes=0), dict(warm_upload_bytes=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure({**self.row, **counts, **change})
        with self.assertRaises(ValueError):
            measure({**self.row, "arena_bytes": 4})

    def test_paired_replay_requires_same_input_kind_and_copy_counts(self):
        variants = dict(air="replay", prior="replay")
        rows = [dict(self.row, variant=v, n=n, round=i, text_air=True, metallib=False,
                     ns=[20]*21, dispatch_ns=[1000]+[45]*21, arena_bytes=8192,
                     warm_upload_bytes=4096, publish_bytes=4096)
                for n in range(23) for i in (1, 2) for v in variants]
        self.assertEqual(len(summarize(rows, variants, 2)["prior"]), 23)
        for change in (dict(text_air=False), dict(metallib=True), dict(arena_bytes=8193),
                       dict(publish_bytes=0, warm_upload_bytes=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows[:-1] + [{**rows[-1], **change}], variants, 2)

    def test_capture_counts_the_full_first_output_and_no_warm_publication(self):
        counts = dict(captured=True, arena_bytes=8192, capture_output_bytes=8192,
                      warm_upload_bytes=4096, publish_bytes=0)
        row = dict(self.row, **counts)
        self.assertEqual(measure(row), measure(self.row))
        for change in (dict(mode="apple"), dict(capture_output_bytes=4096),
                       dict(warm_upload_bytes=9000), dict(publish_bytes=4096),
                       dict(captured=False), dict(captured=1), dict(publish_bytes=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure({**row, **change})
        variants = dict(prior="replay", capture="replay")
        rows = [dict(self.row, variant=v, n=n, round=i, text_air=True, metallib=False,
                     ns=[20]*21, dispatch_ns=[1000]+[45]*21,
                     **(counts if v == "capture" else dict(arena_bytes=8192,
                         warm_upload_bytes=4096, publish_bytes=4096)))
                for n in range(23) for i in (1, 2) for v in variants]
        self.assertEqual(len(summarize(rows, variants, 2)["capture"]), 23)
        for change in (dict(captured=False, publish_bytes=4096, capture_output_bytes=0),
                       dict(warm_upload_bytes=1024), dict(text_air=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows[:-1] + [{**rows[-1], **change}], variants, 2)

    def test_split_requires_bounded_output_view(self):
        row = dict(self.row, variant="split", mapped=True, arena_bytes=8192, warm_upload_bytes=0,
                   first_publish_bytes=0, publish_bytes=0, warm_fill_bytes=200, output_view_bytes=256,
                   commands_per_sample=1, requests_per_sample=1, round=1)
        rows = [dict(row, n=n) for n in range(23)]
        variants = dict(split="replay")
        self.assertEqual(len(summarize(rows, variants, 1)["split"]), 23)
        for size in (True, 0, 100, 255, 8192):
            with self.subTest(size=size), self.assertRaises(ValueError):
                summarize(rows[:-1] + [dict(rows[-1], output_view_bytes=size)], variants, 1)

    def test_partial_or_mislabeled_measurements_fail(self):
        for changed in [dict(verified=False), dict(ns=[25]), dict(first_result_ns=900),
                        dict(deferred_compile_ns=1001), dict(dispatch_ns=[1000, 42, 0, 60])]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                measure({**self.row, **changed})
        with self.assertRaises(ValueError):
            summarize([{**self.row, "round": 1}], {"air": "replay"}, 1)
        with self.assertRaises(ValueError):
            summarize([{**self.row, "round": 1}] * 23, {"air": "replay"}, 1)

    def test_group_costs_per_command_and_no_mixed_contracts(self):
        mapped = dict(self.row, mapped=True, arena_bytes=8192, warm_upload_bytes=0,
                      first_publish_bytes=0, publish_bytes=0, warm_fill_bytes=4096 * 8,
                      commands_per_sample=8, requests_per_sample=1)
        self.assertEqual(measure(mapped), (1120, 50/8, 25/8, 410))
        for change in (dict(captured=True), dict(warm_fill_bytes=8192 * 8 + 1),
                       dict(publish_bytes=4096), dict(first_publish_bytes=1),
                       dict(commands_per_sample=0), dict(requests_per_sample=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure({**mapped, **change})
        variants = dict(separate="replay", grouped="replay")
        rows = [dict(mapped, variant=v, n=n, round=i, text_air=True, metallib=False,
                     ns=[20]*21, dispatch_ns=[1000]+[45]*21,
                     requests_per_sample=8 if v == "separate" else 1)
                for n in range(23) for i in (1, 2) for v in variants]
        self.assertEqual(len(summarize(rows, variants, 2)["grouped"]), 23)
        for change in (dict(mapped=False), dict(warm_fill_bytes=1), dict(warm_upload_bytes=1),
                       dict(requests_per_sample=8), dict(commands_per_sample=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows[:-1] + [{**rows[-1], **change}], variants, 2)
