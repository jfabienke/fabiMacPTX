"""Two-pass vertical RGBA filtering with an intermediate packed image."""
import struct

MODULE = "5_Domain_Specific_recursiveGaussian_recursiveGaussian_cuda"
SIMPLE = "_Z22d_simpleRecursive_rgbaPjS_iif"
GAUSSIAN = "_Z24d_recursiveGaussian_rgbaPjS_iiffffffff"
# Each normalized channel division uses 24 repeats. Process two row
# pairs, one trailing row, then all five rows in reverse.
REPEATS = [24]*4+[48]*8+[1]+[24]*8+[120]*8+[4]
COEFFICIENTS = {
    SIMPLE: [0.375],
    GAUSSIAN: [0.25, 0.125, 0.25, 0.125, -0.3125, 0.0625, 0.5, 0.5],
}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def pack(value):
    return int(f32(255*min(1, max(0, value))))


def scan(line, coeff, reverse):
    """Match the PTX rounding points of the feedback terms."""
    x1 = x2 = line[0]
    simple = len(coeff) == 1
    y1 = y2 = x1 if simple else f32(x1*coeff[7 if reverse else 6])
    for x in line:
        if simple:
            value = f32(f32(y1-x)*coeff[0]+x)
        else:
            if reverse:
                feed = f32(x1*coeff[2]+f32(x2*coeff[3]))
            else:
                feed = f32(x1*coeff[1]+f32(x*coeff[0]))
            value = f32(f32(feed-f32(y1*coeff[4]))-f32(y2*coeff[5]))
        x1, x2 = x, x1
        y1, y2 = value, y1
        yield value


def fixtures(run):
    pixels = bytes((i*37+7*(i//11)+23) % 256 for i in range(32*5*4))
    for name, coeff in COEFFICIENTS.items():
        result = bytearray(len(pixels))
        for i in range(128):
            line = [f32(v/255) for v in pixels[i::128]]
            front = [f32(pack(v)/255) for v in scan(line, coeff, False)]
            back = list(scan(line[::-1], coeff, True))[::-1]
            for j, (a, b) in enumerate(zip(front, back, strict=True)):
                result[j*128+i] = pack(f32(a+b)*(0.5 if name == SIMPLE else 1))
        run(name, ["x", "z", 32, 5, *({"f32": v} for v in coeff)],
            {"x": {"u32": list(struct.unpack("<160I", pixels))}},
            list(struct.unpack("<160I", result)), block=[32, 1, 1], grid=[1, 1, 1])


class Columns:
    """Each lane owns one column. A reverse pass must follow all forward stores."""

    def __init__(self):
        forward = [("x", 0, True)]
        backward = [("x", 4, True)]
        for y in range(5):
            forward.extend((("x", y, True), ("z", y, False)))
            backward.extend((("x", 4-y, True), ("z", 4-y, True), ("z", 4-y, False)))
        self.events = [(forward+backward)[::-1] for _ in range(32)]

    def access(self, lane, key, offset, width, load):
        row, x = divmod(offset, 128)
        pending = self.events[lane]
        if width != 4 or x != lane*4 or not pending or pending.pop() != (key, row, load):
            raise ValueError("unexpected recursive filter access")
        return not load and len(pending) < 15

    def finish(self):
        if any(self.events):
            raise ValueError("incomplete recursive filter")
