"""Cross-check standalone texture generation and the exact bounds on repeated writes."""
import math
import struct
import unittest

import hardware
import texture_cases


class TextureTests(unittest.TestCase):
    def test_pitched_volume_channels_and_padding(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h51a")
        inputs, output = hardware.reference.layout(case)
        for i, rgba in enumerate(struct.iter_unpack("4B", output)):
            z, pos = divmod(i, 48)
            y, x = divmod(pos, 10)
            if x >= 8 or y >= 4:
                self.assertEqual(bytes(rgba), inputs["z"][4*i:4*i+4])
            else:
                theta = 0.25+3.14*math.hypot(x, y, z)**2/10000
                self.assertEqual(rgba, (int(127.5+127.5*math.cos(theta)),
                                        int(127.5+127.5*math.sin(theta)), 0, 255))

    def test_cube_rewrite_requires_same_pixel_and_green_channel(self):
        (_, name, _, case, _), = hardware.fixtures(hardware.HERE, "h51b")
        inputs, output = hardware.reference.layout(case)
        tracker = texture_cases.PixelAccess(name, case)
        for i in range(32):
            y, x = divmod(i, 8)
            offset = y*40+4*x
            angle = math.pi*math.hypot((x-4)/2, y-2)+0.25
            self.assertEqual(output[offset:offset+4], bytes((0, int(153+102*math.cos(angle)), 0, 255)))
            for channel in (3, 2, 1, 0):
                self.assertFalse(tracker.access(i, offset+channel, 1, False))
            self.assertTrue(tracker.access(i, offset+1, 1, False))
            self.assertRaises(ValueError, tracker.access, i, offset+1, 1, False)
            if x == 7:
                self.assertEqual(output[offset+4:offset+12], inputs["z"][offset+4:offset+12])
        tracker.finish()
        for lane, offset, width, load in ((1, 3, 1, False), (0, 3, 1, True), (0, 3, 4, False)):
            tracker = texture_cases.PixelAccess(name, case)
            self.assertRaises(ValueError, tracker.access, lane, offset, width, load)
            self.assertRaises(ValueError, tracker.finish)

    def test_2d_blend_preserves_half_of_previous_red_and_green(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h51c")
        inputs, output = hardware.reference.layout(case)
        initial = struct.unpack("<128f", inputs["z"])
        for i, rgba in enumerate(struct.iter_unpack("<4f", output)):
            for k, angle in enumerate((2.5*(i % 8-4), 5*(i//8-2))):
                expected = (initial[4*i+k]+math.cos(angle/2)**6)/2
                self.assertAlmostEqual(rgba[k], expected, delta=1e-7)
            self.assertEqual(rgba[2:], (1, 1))
