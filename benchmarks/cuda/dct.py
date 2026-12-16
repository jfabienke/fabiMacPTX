"""One-block CUDA Samples DCT checks and the two read-only coefficient tables."""
import math
import re
import struct

FLOAT = "_Z27CUDAkernelQuantizationFloatPfi"
SHORT = "_Z27CUDAkernelQuantizationShortPsi"
FORWARD = "_Z14CUDAkernel1DCTPfiiiy"
INVERSE = "_Z15CUDAkernel1IDCTPfiiiy"
QUANT = (
    32, 33, 51, 81, 66, 39, 34, 17,
    33, 36, 48, 47, 28, 23, 12, 12,
    51, 48, 47, 28, 23, 12, 12, 12,
    81, 47, 28, 23, 12, 12, 12, 12,
    66, 28, 23, 12, 12, 12, 12, 12,
    39, 23, 12, 12, 12, 12, 12, 12,
    34, 12, 12, 12, 12, 12, 12, 12,
    17, 12, 12, 12, 12, 12, 12, 12,
)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def basis(i, k):
    return f32(1/math.sqrt(8) if k == 0 else math.cos(math.pi*(2*i+1)*k/16)/2)


MATRIX = struct.pack("<64f", *(basis(i, k) for i in range(8) for k in range(8)))
TABLE = struct.pack("<64H", *QUANT)


def check_constants(module):
    declarations = [line for line in module.splitlines() if line.startswith(b".const")]
    if len(declarations) != 2:
        raise ValueError("unexpected DCT constant layout")
    for line, prefix, data in zip(declarations, (b"4 .b8 DCTv8matrix[256]", b"2 .b8 Q[128]"),
                                  (MATRIX, TABLE), strict=True):
        pattern = re.escape(b".const .align "+prefix)+rb" = \{([0-9, ]+)\};"
        match = re.fullmatch(pattern, line)
        if not match or bytes(map(int, match[1].split(b","))).ljust(len(data), b"\0") != data:
            raise ValueError("incorrect DCT coefficients")


def fixtures(run):
    def tile(name, args, buffers, expected, fmt="f32"):
        run(name, args, buffers, expected, fmt=fmt, block=[8, 8, 1], grid=[1, 1, 1])

    # Exact half steps, with ties on both sides of zero.
    values = [q*s for q, s in zip(QUANT, [-1.5, 0.25, 1.25, 2.5]*16, strict=True)]
    tile(FLOAT, ["z", 8], {"z": {"f32": values}},
         [q*s for q, s in zip(QUANT, [-2, 0, 1, 3]*16, strict=True)])

    def packed(shorts):
        return list(struct.unpack("<32I", struct.pack("<64h", *shorts)))

    samples = [(i*53) % 501-250 for i in range(64)]
    rounded = [((abs(a)+q//2)//q)*q*(-1 if a < 0 else 1) for a, q in zip(samples, QUANT, strict=True)]
    tile(SHORT, ["z", 8], {"z": {"u32": packed(samples)}}, packed(rounded), "u32")

    # An asymmetric impulse isolates one column per transform dimension.
    # A single nonzero product per pass avoids accumulation-order ambiguity.
    image = {"texture": {"shape": [8, 8], "rgba_f32": [
        v for i in range(64) for v in (int(i == 3*8+1), 0, 0, 1)]}}
    for name in (FORWARD, INVERSE):
        def coefficient(i, k):
            return basis(i, k) if name == FORWARD else basis(k, i)

        expected = [f32(coefficient(1, x)*coefficient(3, y)) for y in range(8) for x in range(8)]
        tile(name, ["z", 8, 0, 0, "x"], {"x": image}, expected)


class Coefficients:
    """Bound reads to the table and element width used by this kernel."""

    def __init__(self, kernel):
        self.quantize = kernel in (FLOAT, SHORT)
        if not self.quantize and kernel not in (FORWARD, INVERSE):
            raise ValueError("unreviewed DCT entry")
        self.data = TABLE if self.quantize else MATRIX
        self.offset = 256 if self.quantize else 0
        self.width = len(self.data)//64
        self.repeats = 1 if self.quantize else 16
        self.reads = [0]*64

    def load(self, offset, width):
        slot, rem = divmod(offset-self.offset, self.width)
        if width != self.width or rem or not 0 <= slot < 64 or self.reads[slot] >= self.repeats:
            raise ValueError("invalid DCT table access")
        self.reads[slot] += 1
        return int.from_bytes(self.data[slot*width:(slot+1)*width], "little")

    def finish(self):
        if self.reads != [self.repeats]*64:
            raise ValueError("incomplete DCT table reads")
        return sum(self.reads)


TILED_FORWARD = "_Z14CUDAkernel2DCTPfS_i"
TILED_INVERSE = "_Z15CUDAkernel2IDCTPfS_i"
SHORT_FORWARD = "_Z18CUDAkernelShortDCTPsi"
SHORT_INVERSE = "_Z19CUDAkernelShortIDCTPsi"


def fixed_pass(values, inverse):
    """Eight-point fixed-point butterfly. Keep intermediate rounding at 13 bits."""
    def rotate(v):
        return (v*23170+4096) >> 13

    if inverse:
        a, b, c, d, e, f, g, h = values
        u, v = 23170*(a+e), 23170*(a-e)
        p, q = 30274*c+12540*g, 12540*c-30274*g
        even = [u+p, v+q, v-q, u-p]
        s, t = rotate(d+f), rotate(d-f)
        j, k, l, m = 4*b+s, 4*h+t, 4*b-s, 4*h-t
        odd = [8035*j+1598*k, 6811*l-4551*m, 4551*l+6811*m, 1598*j-8035*k]
        out = [x+y for x, y in zip(even, odd)] + [x-y for x, y in zip(even, odd)][::-1]
    else:
        a, b, c, d = (values[i]+values[7-i] for i in range(4))
        e, f, g, h = (values[i]-values[7-i] for i in range(4))
        s, t = rotate(f+g), rotate(f-g)
        j, k, l, m = 4*e+s, 4*h+t, 4*e-s, 4*h-t
        out = [23170*(a+b+c+d), 8035*j+1598*k,
               30274*(a-d)+12540*(b-c), 6811*l-4551*m,
               23170*(a-b-c+d), 4551*l+6811*m,
               12540*(a-d)-30274*(b-c), 1598*j-8035*k]
    return [(v+32768) >> 16 for v in out]


def tiled_fixtures(run):
    def packed(shorts):
        return list(struct.unpack("<512I", struct.pack("<1024h", *shorts)))

    samples = [(i*53+i//7*11) % 251-125 for i in range(1024)]
    for name in (SHORT_FORWARD, SHORT_INVERSE):
        result = samples.copy()
        for step in (32, 1):
            for i in range(1024):
                if i//step % 8 == 0:
                    line = slice(i, i+8*step, step)
                    result[line] = fixed_pass(result[line], name == SHORT_INVERSE)
        run(name, ["z", 32], {"z": {"u32": packed(samples)}}, packed(result),
            block=[8, 4, 4], grid=[1, 1, 1])

    # The optimized transform factors 1/sqrt(8) out of every coefficient.
    # An impulse per tile lets us round its product and the scale separately.
    for name in (TILED_FORWARD, TILED_INVERSE):
        def apply(value, i, k):
            if name == TILED_INVERSE:
                i, k = k, i
            factor = f32(math.sqrt(2)*math.cos(math.pi*(2*i+1)*k/16)) if k else 1
            return f32(f32(value*factor)*basis(0, 0))

        data, result = [0]*512, [0]*512
        for tile in range(8):
            start = tile//4*256 + tile%4*8
            col, row = tile, (3*tile+1) % 8
            amplitude = (-1)**tile*(tile+1)
            data[start+row*32+col] = amplitude
            for y in range(8):
                for x in range(8):
                    result[start+y*32+x] = apply(apply(amplitude, col, x), row, y)
        run(name, ["z", "x", 32], {"x": {"f32": data}}, result, fmt="f32",
            block=[8, 4, 2], grid=[1, 1, 1])


class PackedTile:
    """Track four barrier-separated phases on a padded 32×32 tile of signed shorts."""

    def __init__(self):
        self.seen = set()

    def access(self, phase, lane, offset, width, store):
        # The column transform permutes lanes to process even columns first.
        # Row transforms own eight coefficients per lane in packed pairs.
        if phase not in range(4) or width != (2 if phase == 1 else 4) or offset % width:
            raise ValueError("invalid packed transform access")
        row, byte = divmod(offset-512, 68)
        if not (0 <= row < 32 and 0 <= byte < 64):
            raise ValueError("access outside packed transform data")
        if phase == 1:
            owner = 32*(row//8) + byte//4 + 16*(byte//2 % 2)
        elif phase == 2:
            owner = 32*(byte//16) + row
        else:
            owner = 32*(row//8) + byte//4
        key = phase, offset, store
        if lane != owner or key in self.seen or phase == 0 and not store or phase == 3 and store:
            raise ValueError("unexpected packed transform owner or direction")
        if store and phase in (1, 2) and (phase, offset, False) not in self.seen:
            raise ValueError("packed transform write before read")
        self.seen.add(key)

    def finish(self, barriers):
        # 512 stores, 1024 halfword pairs, 512 word pairs, 512 loads.
        if barriers != 3 or len(self.seen) != 4096:
            raise ValueError("incomplete packed transform")
