"""Cross-check sample geometry and data layouts independently of the fixture builders."""
import math
import struct
import unittest

import hardware
import silicon


class VideoCases(unittest.TestCase):
    def test_batch_and_channel_order(self):
        for label, _, _, case, _ in hardware.fixtures(hardware.HERE, "h50a"):
            inputs, output = hardware.reference.layout(case)
            if label == "pack_bgr":
                source = struct.unpack("<960f", inputs["x"])
                for frame in range(10):
                    base = frame*96
                    planes = [source[base+i:base+i+32] for i in (0, 32, 64)]
                    expected = bytes(int(v) for rgb in zip(*planes, strict=True) for v in rgb)
                    self.assertEqual(output[base:base+96], expected)
            else:
                values = struct.unpack("<192f", output)
                pixels = [p[0] for p in struct.iter_unpack("<4f", inputs["x"][16:])]
                for i, v in enumerate(values):
                    channel, pos = divmod(i, 32)
                    row, col = divmod(pos, 8)
                    self.assertEqual(v, pixels[channel*180+19+36*row+2*col])

    def test_nv12_chroma_offset_and_pitch(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h50b")
        inputs, output = hardware.reference.layout(case)
        written = silicon.output_bytes({"z": (0, len(output))}, access, None)
        self.assertEqual(len(written), 192)
        for i, byte in enumerate(output):
            row, col = divmod(i, 20)
            self.assertEqual(i in written, col < 16)
            if col >= 16:
                self.assertEqual(byte, inputs["z"][i])
            elif row < 8:
                self.assertEqual(byte, inputs["x"][16*(1+row*64+2*col)])
            else:
                self.assertEqual(byte, inputs["uv"][16*(1+row*32+(col & ~1))+4*(col % 2)])

    def test_color_matrix_clip_and_shared_chroma(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h50c")
        inputs, output = hardware.reference.layout(case)
        values = struct.unpack("<768f", output)
        self.assertEqual((min(values), max(values)), (0, 255))
        for i in range(256):
            row, col = divmod(i, 32)
            y = inputs["x"][row*36+col]
            uv = 288+36*(row//2)+(col & ~1)
            u, v = (n-128 for n in inputs["x"][uv:uv+2])
            for c, delta in enumerate((2.0172*u, -0.3918*u-0.813*v, 1.596*v)):
                expected = max(0, min(255, 1.1644*y+delta))
                self.assertAlmostEqual(values[i+256*c], expected, delta=0.00005)

    def test_packed_rotation(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h53a")
        inputs, output = hardware.reference.layout(case)
        pixels = list(struct.iter_unpack("<4f", inputs["x"][16:]))
        factor = complex(math.cos(0.25), math.sin(0.25))
        for i, rgba in enumerate(struct.iter_unpack("4B", output)):
            point = complex(i % 8-4, i//8-2)*factor+(4+2j)
            col = min(7, max(0, int(point.real)))
            row = min(3, max(0, int(point.imag)))
            self.assertEqual(rgba, tuple(int(v*255) for v in pixels[row*8+col]))

    def test_grayscale_in_place(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h53b")
        inputs, output = hardware.reference.layout(case)
        self.assertTrue(access.in_place)
        for i, (r, g, b, a) in enumerate(struct.iter_unpack("4B", inputs["z"])):
            self.assertEqual(a, 255)
            level = int(0.3*r+0.59*g+0.11*b)
            self.assertEqual(output[4*i:4*i+4], bytes((level, level, level, 0)))
