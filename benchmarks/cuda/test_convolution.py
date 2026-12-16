"""Regression cases for image boundaries, coefficient ownership and byte saturation."""
import struct
import unittest

import convolution
import hardware
import silicon


class ConvolutionTests(unittest.TestCase):
    def test_partial_writes_keep_tail_bytes_and_single_error_writer(self):
        for label, _, _, case, access in hardware.fixtures(hardware.HERE, "h48a"):
            buffers, expected = hardware.reference.layout(case)
            x, y = [case["bufs"][name]["f32"] for name in ("x", "y")]
            if label == "visibility":
                kept = bytes(int(a >= max(x[:i], default=-999)) for i, a in enumerate(x))
                self.assertEqual(expected, kept+buffers["z"][61:])
            else:
                errors = [i for i, (a, b) in enumerate(zip(x, y, strict=True)) if abs(a/b-1) > 0.001]
                self.assertEqual(errors, [45])
                self.assertEqual(expected, b"\x01"+buffers["z"][1:])
            changed = {i for i, v in enumerate(expected) if v != buffers["z"][i]}
            self.assertEqual(silicon.output_bytes({"z": (0, len(expected))}, access, None), changed)

    def test_fft_padding_with_distinct_horizontal_and_vertical_offsets(self):
        for label, _, _, case, access in hardware.fixtures(hardware.HERE, "h48b"):
            source = case["bufs"]["x"]["f32"]
            self.assertEqual(source, case["bufs"]["t"]["texture"]["rgba_f32"][::4])
            output = struct.unpack("<64f", hardware.reference.layout(case)[1])
            for i, value in enumerate(output):
                x, y = i % 8, i//8
                if label == "fft_kernel":
                    x, y = (x+2) % 8, (y+1) % 8
                    active = y < 3 and x < 5
                    self.assertEqual(value, source[y*5+x] if active else 0)
                    self.assertEqual(access.write_masks["z"][4*i:4*i+4], "1111" if active else "0000")
                else:
                    col = 0 if x > 6 else min(4, x)
                    row = 0 if y > 5 else min(4, y)
                    self.assertEqual(value, source[row*5+col])

    def test_sobel_packed_output_and_clamped_edges(self):
        for group in ("h47a", "h47b"):
            (_, name, _, case, access), = hardware.fixtures(hardware.HERE, group)
            source = case["bufs"]["x"]["texture"]["rgba_u32"][::4]
            weights = [-1, 0, 1, -2, 0, 2, -1, 0, 1]
            expected = bytearray()
            for y in range(4):
                for x in range(32):
                    patch = [source[32*min(3, max(0, y+j))+min(31, max(0, x+i))]
                             for j in (-1, 0, 1) for i in (-1, 0, 1)]
                    gx = sum(w*p for w, p in zip(weights, patch, strict=True))
                    gy = sum(w*patch[3*(k % 3)+k//3] for k, w in enumerate(weights))
                    expected.append(min(255, (abs(gx)+abs(gy))//2))
            self.assertIn(255, expected)
            self.assertEqual(hardware.reference.layout(case)[1], expected)
            if group == "h47b":
                self.assertEqual(access.shared_bytes, 160)
                self.assertEqual(case["params"][1:6], [{"u16": n} for n in (32, 8, 40, 32, 4)])
                case["params"][3] = {"u16": 39}
                row = {"kernel": name, "bindings": {"module_arena": False}}
                self.assertRaisesRegex(ValueError, "invalid shared Sobel tile", silicon.bind, row, case, {})

    def test_padding_and_kernel_orientation(self):
        for group in ("h44a", "h44b", "h46a", "h46b"):
            for label, _, _, case, _ in hardware.fixtures(hardware.HERE, group):
                width, height = [p["u32"] for p in case["params"] if "u32" in p][:2]
                src = case["bufs"]["x"]
                if "texture" in src:
                    data = src["texture"]["rgba_f32"][::4]
                else:
                    data = src["f32"]
                expected = case["check"]["f32"]
                weights = case["constants"]["c_Kernel"]["f32"]
                self.assertEqual(weights != weights[::-1], group.startswith("h46"))
                for line in range(height if label.endswith("rows") else width):
                    indices = (range(width*line, width*(line+1)) if label.endswith("rows")
                               else range(line, width*height, width))
                    strip = [data[i] for i in indices]
                    left, right = (strip[0], strip[-1]) if "texture" in src else (0, 0)
                    padded = [left]*8+strip+[right]*8
                    for j, index in enumerate(indices):
                        value = sum(x*y for x, y in zip(padded[j:j+17], reversed(weights), strict=True))
                        self.assertEqual(value, expected[index])

    def test_halo_may_only_be_read_by_its_owning_lane(self):
        (_, name, _, case, access), _ = hardware.fixtures(hardware.HERE, "h44b")
        conv = convolution.Pass(name, case, access.shared_bytes)
        group = (1, 0, 0)
        conv.access(group, 0, 112, load=True)
        self.assertRaises(ValueError, conv.access, group, 0, 112, load=True)
        self.assertRaises(ValueError, conv.access, group, 1, 112, load=True)
        self.assertRaises(ValueError, conv.access, group, 0, 112)
        self.assertRaises(ValueError, conv.access, group, 0, 68, constant=True)
        self.assertRaises(ValueError, conv.finish, {})

    def test_volume_filter_signed_taps_and_saturation(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h45a")
        source = case["bufs"]["x"]["texture"]["rgba_f32"][::4]
        words = case["constants"]["c_filterData"]["f32"]
        self.assertEqual(len(words), 500)
        self.assertFalse(any(words[44:]))
        values = [case["params"][1]["f32"]]*32
        for i in range(0, 44, 4):
            dx, dy, dz, w = words[i:i+4]
            for j in range(32):
                offset = 0
                for stride, extent, delta in ((1, 4, dx), (4, 4, dy), (16, 2, dz)):
                    offset += stride*max(0, min(extent-1, (j//stride) % extent+delta))
                values[j] += source[offset]*w
        self.assertLess(min(values), 0)
        self.assertGreater(max(values), 1)
        inputs, output = hardware.reference.layout(case)
        self.assertEqual(output[:16], inputs["z"][:16])
        self.assertEqual(output[16:], bytes(min(255, max(0, int(v*255))) for v in values))

    def test_asymmetric_recheck_requires_prior_evidence_and_does_not_increment(self):
        for group in ("h46a", "h46b"):
            rows = hardware.records(hardware.RESULTS/f"{group}-live.jsonl")
            keys = {hardware.key(row["reviewed"]) for row in rows}
            self.assertRaisesRegex(ValueError, "invalid recheck",
                                   hardware.verified_steps, rows, group, set(), 634)
            entries = keys.copy()
            steps = hardware.verified_steps(rows, group, entries, 634)
            self.assertEqual(keys, entries)
            self.assertTrue(all(step["verified"] == len(entries) for step in steps))
