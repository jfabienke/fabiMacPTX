"""Small complex transform stages from the convolutionFFT2D sample."""
import math
from image_math import f32

MODULE = "5_Domain_Specific_convolutionFFT2D_convolutionFFT2D"
POST = "_Z22spPostprocess2D_kernelP6float2S0_jjjjfy"
PRE = "_Z21spPreprocess2D_kernelP6float2S0_jjjjfy"
BOTH = "_Z18spProcess2D_kernelP6float2S0_S0_jjjffyy"
NAMES = (POST, PRE, BOTH)
STEP = f32(math.pi/8)


def pairs(name, lane):
    """Return pairs of input indices, output indices and rotation column."""
    if name == BOTH:
        y, x = divmod(lane, 8)
        if y == 0 and x > 4:
            return
        for row in ([0, 2] if y == 0 else [1]):
            u = 8*row+x
            v = 8*(-row % 4)+(-x % 8)
            yield (u, v), (u, v), x
    else:
        y, x = divmod(lane, 4)
        if x == 0 and y > 2:
            return
        for col in ([0, 4] if x == 0 else [x]):
            packed = (8*y+col, 8*(-y % 4)+(-col % 8))
            padded = (9*y+col, 9*(-y % 4)+8-col)
            yield (packed, padded, col) if name == POST else (padded, packed, col)


def split(a, b, si, co, fused):
    re, im = (a.real+b.real)/2, (a.imag-b.imag)/2
    u, v = (a.imag+b.imag)/2, (a.real-b.real)/2
    dr = f32(f32(co*u)+si*v) if fused else f32(co*u+f32(si*v))
    di = f32(f32(si*u)-f32(co*v))
    return complex(f32(re+dr), f32(im+di)), complex(f32(re-dr), f32(di-im))


def merge(a, b, si, co):
    re, im = f32(a.real+b.real), f32(a.imag-b.imag)
    u, v = f32(a.imag+b.imag), f32(a.real-b.real)
    dr = f32(f32(co*u)-f32(si*v))
    di = f32(f32(si*u)+co*v)
    return complex(f32(re-dr), f32(im+di)), complex(f32(re+dr), f32(di-im))


def multiply(a, b):
    return complex(f32(f32(a.real*b.real)-f32(a.imag*b.imag)),
                   f32(f32(a.real*b.imag)+a.imag*b.real))/8


def texture(data):
    return {"texture": {"shape": [len(data)], "rgba_f32":
                        [v for p in data for v in (p.real, p.imag, 0, 0)]}}


def fixtures(run):
    for name in NAMES:
        size = 36 if name == PRE else 32
        a = [complex((3*i+1) % 17-8, (5*i+2) % 13-6) for i in range(size)]
        b = [complex((7*i+2) % 11-5, (3*i+1) % 9-4) for i in range(32)]
        out = [None]*(36 if name == POST else 32)
        step = -STEP if name == PRE else STEP
        for lane in range(16):
            for (p, q), (u, v), col in pairs(name, lane):
                angle = f32(col*step)
                si, co = f32(math.sin(angle)), f32(math.cos(angle))
                if col == 4 and name != BOTH:
                    si, co = math.copysign(1, step), 0
                if name == POST:
                    pair = split(a[p], a[q], si, co, False)
                elif name == PRE:
                    pair = merge(a[p], a[q], si, co)
                else:
                    left = split(a[p], a[q], si, co, True)
                    right = split(b[p], b[q], si, co, False)
                    pair = merge(multiply(left[0], right[0]), multiply(left[1], right[1]), si, co)
                out[u], out[v] = pair
        args = ["z", "x", 4, 8, 16, 1, {"f32": step}, "x"]
        bufs = {"x": texture(a)}
        if name == BOTH:
            args = ["z", "x", "y", 4, 8, 16, {"f32": step}, {"f32": 0.125}, "x", "y"]
            bufs["y"] = texture(b)
        if name == POST:
            # The conjugate shortcut skips two entries in the padded layout.
            bufs["z"] = {"f32_fill": [-81, 72]}
            out[17] = out[27] = complex(-81, -81)
        run(name, args, bufs, [v for p in out for v in (p.real, p.imag)],
            fmt="f32", block=[16, 1, 1], grid=[1, 1, 1])


def write_mask(name):
    if name == POST:
        return {"z": "".join("0"*8 if i in (17, 27) else "1"*8 for i in range(36))}
    return None


def events(name, lane):
    for inputs, outputs, _ in pairs(name, lane):
        for key in ("xy" if name == BOTH else "x"):
            for texel in inputs:
                for offset in (12, 0):
                    yield key, offset, False, False
                for channel in range(4):
                    yield key, 16*(1+texel)+4*channel, False, False
        for n, index in enumerate(outputs):
            for channel in (0, 4):
                yield "z", 8*index+channel, True, n == 1 and index == outputs[0]


class BinAccess:
    """Only self-paired frequencies can be stored twice by the same lane."""

    def __init__(self, name):
        self.pending = [events(name, lane) for lane in range(16)]
        self.owners = {}

    def access(self, lane, key, offset, width, store):
        event = next(self.pending[lane], None)
        if width != 4 or event is None or event[:3] != (key, offset, store):
            raise ValueError("unexpected FFT texture or output address")
        rewrite = event[3]
        if store:
            if rewrite:
                if self.owners.get(offset) != lane:
                    raise ValueError("FFT rewrite without same-lane store")
            elif offset in self.owners:
                raise ValueError("FFT output collision")
            self.owners[offset] = lane
        return rewrite

    def finish(self):
        if any(next(it, None) is not None for it in self.pending):
            raise ValueError("incomplete FFT accesses")
