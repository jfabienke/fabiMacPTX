"""Offline checks for constant layout, access limits and signed quantization."""
import math
import struct
import unittest

import dct
import hardware


class DctTests(unittest.TestCase):
    def test_constant_layout_rejects_reordering_and_modified_tables(self):
        def declaration(prefix, data):
            return b".const .align "+prefix+b" = {"+b", ".join(str(x).encode() for x in data)+b"};\n"

        matrix = declaration(b"4 .b8 DCTv8matrix[256]", dct.MATRIX)
        table = declaration(b"2 .b8 Q[128]", dct.TABLE)
        dct.check_constants(matrix+table)
        for invalid in (matrix, table+matrix, matrix+table+table, matrix+table.replace(b"32,", b"31,", 1)):
            self.assertRaises(ValueError, dct.check_constants, invalid)

    def test_table_reads_are_complete_aligned_and_kernel_specific(self):
        for kernel, start, width, repeats in ((dct.FLOAT, 256, 2, 1), (dct.SHORT, 256, 2, 1),
                                             (dct.FORWARD, 0, 4, 16), (dct.INVERSE, 0, 4, 16)):
            table = dct.Coefficients(kernel)
            for offset, size in ((start-width, width), (start+64*width, width),
                                 (start+1, width), (start, 6-width)):
                self.assertRaises(ValueError, table.load, offset, size)
            for _ in range(repeats):
                for i in range(64):
                    if i == 63:
                        self.assertRaises(ValueError, table.finish)
                    table.load(start+i*width, width)
            self.assertRaises(ValueError, table.load, start, width)
            self.assertEqual(table.finish(), 64*repeats)
        self.assertRaises(ValueError, dct.Coefficients, "unknown")

    def test_signed_quantization_rounds_half_steps_away_from_zero(self):
        for _, name, _, case, _ in hardware.fixtures(hardware.HERE, "h33a"):
            buffers, expected = hardware.reference.layout(case)
            fmt = "<64h" if name == dct.SHORT else "<64f"
            values = struct.unpack(fmt, buffers["z"])
            rounded = [int(math.copysign(math.floor(abs(x)/q+0.5)*q, x))
                       for x, q in zip(values, dct.QUANT, strict=True)]
            self.assertEqual(struct.pack(fmt, *rounded), expected)

    def test_transform_orientation_matches_matrix_product(self):
        matrix = struct.unpack("<64f", dct.MATRIX)
        for _, name, _, case, _ in hardware.fixtures(hardware.HERE, "h33b"):
            buffers, expected = hardware.reference.layout(case)
            image = struct.unpack_from("<256f", buffers["x"], 16)[::4]

            def at(row, col):
                return matrix[8*row+col] if name == dct.INVERSE else matrix[8*col+row]

            product = [sum(at(y, j)*image[8*j+i]*at(x, i) for i in range(8) for j in range(8))
                       for y in range(8) for x in range(8)]
            self.assertEqual(struct.pack("<64f", *product), expected)

    def test_packed_tile_checks_ownership_alignment_and_complete_phases(self):
        tile = dct.PackedTile()
        for phase, lane, offset, width, store in (
                (0, 0, 516, 4, True), (0, 0, 512, 4, False),
                (1, 0, 514, 2, False), (1, 0, 513, 2, False),
                (1, 0, 512, 2, True), (1, 16, 576, 2, False),
                (2, 0, 512, 2, False), (3, 0, 512, 4, True)):
            self.assertRaises(ValueError, tile.access, phase, lane, offset, width, store)
        tile.access(1, 16, 514, 2, False)
        tile.access(1, 16, 514, 2, True)
        self.assertRaises(ValueError, tile.access, 1, 16, 514, 2, True)
        self.assertRaises(ValueError, tile.finish, 3)

    def test_tiled_transforms_against_direct_cosine_sum(self):
        for group in ("h34a", "h34b"):
            fixed = group == "h34b"
            fmt = "<1024h" if fixed else "<512f"
            for _, name, _, case, _ in hardware.fixtures(hardware.HERE, group):
                buffers, expected = hardware.reference.layout(case)
                source = struct.unpack(fmt, buffers["z" if fixed else "x"])
                result = struct.unpack(fmt, expected)

                def basis(i, k):
                    if name in (dct.TILED_INVERSE, dct.SHORT_INVERSE):
                        i, k = k, i
                    return math.cos(math.pi*(2*i+1)*k/16)/(math.sqrt(8) if k == 0 else 2)

                for index, coefficient in enumerate(result):
                    y, x = divmod(index, 32)
                    start = (y//8)*256+(x//8)*8
                    direct = sum(source[start+j*32+i]*basis(i, x%8)*basis(j, y%8)
                                 for j in range(8) for i in range(8))
                    # The integer implementation rounds each 1D pass. The
                    # hardware check still requires bit-exact reference values.
                    self.assertLess(abs(direct-coefficient), 2 if fixed else 1e-6)
