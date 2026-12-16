"""Cross-check packed image descriptors and sampled colors without a device."""
import struct
import unittest

import bindless
import reference
import silicon


class BindlessTests(unittest.TestCase):
    def test_surface_box_filter_clamps_the_last_row_and_column(self):
        buffers, expected = reference.layout(bindless.mipmap())
        self.assertEqual(expected[:16], buffers["z"][:16])
        for i in range(32):
            right = i if i % 8 == 7 else i+1
            down = 8 if i < 24 else 0
            samples = [struct.unpack_from("<4f", buffers["x"], 16+16*p)
                       for p in (i, right, i+down, right+down)]
            rgba = bytes(int(sum(channel)*63.75) for channel in zip(*samples))
            self.assertEqual(expected[16+i*4:20+i*4], rgba)
            self.assertEqual(list(bindless.accesses(i, True))[-1], ("z", 16+i*4, False))

    def test_handle_points_to_guarded_mipmap_and_flipped_second_level(self):
        case = bindless.render()
        memory, ranges, expected = silicon.arena(case)
        handle, = struct.unpack_from("<Q", memory, ranges["t"][0]+16)
        self.assertEqual(handle, ranges["a"][0])
        self.assertEqual(struct.unpack_from("<6I", memory, handle), (2, 0, 0, 0x4b4d0001, 24, 552))
        for i in range(32):
            pixel = (4 if i < 24 else 0)+(i % 8)//2
            offset = 552+16*(1+pixel)
            rgba = struct.unpack_from("<4f", memory, handle+offset)
            out = ranges["z"][0]+4*i
            self.assertEqual(expected[out:out+4], bytes(int(v*255) for v in rgba))
            ops = list(bindless.accesses(i, False))
            self.assertEqual(ops[-5], ("a", offset, True))
            self.assertEqual(ops[-1], ("z", 4*i, False))

    def test_reject_inconsistent_levels_and_disabled_guards(self):
        first, second = bindless.render()["bufs"]["a"]["mipmap"]
        for levels in ([], [first, first], [first, dict(second, filter="linear")],
                       [{"shape": [1, 1], "rgba_u32": [0]*4}]):
            self.assertRaises(ValueError, reference.pack, {"mipmap": levels})
        self.assertRaises(ValueError, reference.layout, dict(bindless.render(), buffer_guards=False))
