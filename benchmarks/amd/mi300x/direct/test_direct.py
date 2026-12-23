# SPDX-License-Identifier: MIT OR Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run import BACKENDS, BATCHES, KINDS, SIZES, parse, select_device


class DirectTests(unittest.TestCase):
    def test_require_same_pci_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            nodes = Path(tmp) / "nodes"
            drm = Path(tmp) / "drm"
            dev = dict(device_count=1, gcn_arch_name="gfx950:sramecc+:xnack-",
                       max_grid_size=[2147483647], max_threads_per_block=1024,
                       warp_size=64, pci_bus_id="0000:68:00.0")
            for i in range(3):
                node = nodes / str(i)
                node.mkdir(parents=True)
                (node / "gpu_id").write_text(str(i))
                (node / "properties").write_text(f"drm_render_minor {127+i}\n")
                if i:
                    d = drm / f"renderD{127+i}"
                    d.mkdir(parents=True)
                    (d / "device").symlink_to(f"0000:{66+i}:00.0")
            self.assertEqual(select_device(dev, nodes, drm), (1, 129))
            read = Path.read_text
            def restricted(path):
                if path == nodes / "1" / "gpu_id":
                    raise PermissionError()
                return read(path)
            with patch.object(Path, "read_text", restricted):
                self.assertEqual(select_device(dev, nodes, drm), (0, 129))
                with self.assertRaises(ValueError):
                    select_device({**dev, "pci_bus_id": "0000:67:00.0"}, nodes, drm)
            for change in (dict(gcn_arch_name="gfx942:sramecc+"), dict(warp_size=32),
                           dict(gcn_arch_name="gfx950:sramecc-"), dict(device_count=2),
                           dict(pci_bus_id="0000:70:00.0")):
                with self.assertRaises(ValueError):
                    select_device({**dev, **change}, nodes, drm)

    def test_partial_or_failed_run_has_no_result(self):
        rows = []
        for k in KINDS:
            rows.append(f"LOAD {k} 100")
            for n in SIZES[:1] if k == "exit" else SIZES:
                rows.append(f"FIRST {k} {n} 200")
                for b in BATCHES:
                    rows.extend([f"PREP {k} {n} {b} 5", f"ROW {k} {n} {b} 2 3 4 0"])
            rows.append(f"PASS {k}")
        rows.append("DONE")
        output = "\n".join(rows)
        parsed = parse(output, True)
        self.assertEqual(len(parsed["rows"]), 87)
        self.assertIsNone(parsed["rows"][0][-1])
        for bad in (rows[:-1], rows[:2]+rows[3:], rows[:3]+rows[2:],
                    [line.replace(" 2 3 4 0", " 4 3 2 0") for line in rows]):
            with self.assertRaises(ValueError):
                parse("\n".join(bad), True)

    def test_synchronized_time_per_launch_and_both_orders(self):
        from compare import compare

        def trial(backend, phase, wall):
            return {"backend": backend, "phase": phase, "passed": list(KINDS),
                    "rows": [[k, n, b, 5, wall*b, wall*b, None] for k in KINDS
                             for n in (SIZES[:1] if k == "exit" else SIZES) for b in BATCHES]}

        runs = [trial(b, "check", 0) for b in BACKENDS]
        runs += [trial(b, "bench", w) for b,w in zip(
            BACKENDS + BACKENDS[::-1], [2000,1500,1000,700,1400,2000,2000,3000])]
        report = {"runs": runs, "session": "passed"}
        for session in (None, "failed"):
            with self.assertRaisesRegex(ValueError, "session"):
                list(compare(dict(report, session=session)))
        result = list(compare(report))
        self.assertEqual(len(result), 87)
        self.assertEqual(result[-1][3:7], (2.5, 1.75, 1.5, 1.05))
        self.assertEqual(result[-1][7], 1.6667)
        runs[-1]["rows"].pop()
        with self.assertRaises(ValueError):
            list(compare(report))
