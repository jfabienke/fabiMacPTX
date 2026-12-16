"""Independent memory and synchronization traces for option pricing kernels."""
import struct

PRICE = "_Z27MonteCarloOneBlockPerOptionP17curandStateXORWOWPK13__TOptionDataP14__TOptionValueii"
# The first warp also merges all eight warp totals in two groups of four.
REPEATS = [[24]+[0]*16+[int(warp == 0), 0] for warp in range(8)]


def price_case():
    return dict(block=[256, 1, 1], params=[{"buf": "state"}, {"buf": "option"}, {"buf": "z"},
                                          {"u32": 256}, {"u32": 1}],
                bufs={"state": {"zeros": 256*48}, "option": {"f32": [4, 2, 0, 0]}, "z": {"zeros": 8}},
                check={"buf": "z", "f32": [512, 1024], "max_ulp": 0})


def price_events(lane):
    """One realized payoff per lane. Track both the sum and sum of squares."""
    def pair(index, value=None):
        for plane in range(2):
            word = (None if value is None else
                    struct.unpack("<I", struct.pack("<f", value*(plane+1)))[0])
            yield "shared", 4*index+1024*plane, word

    for offset in range(0, 36, 4):
        yield "state", lane*48+offset, None
    for offset in range(0, 16, 4):
        yield "option", offset, None
    yield from pair(lane, 2)
    yield "block"
    yield from pair(lane)
    for half in (16, 8, 4, 2, 1):
        if lane % 32 < half:
            yield from pair(lane+half)
            yield from pair(lane, 64//half)
        yield "warp"
    yield "block"
    if lane == 0:
        for index in range(0, 256, 32):
            yield from pair(index)
        for offset, total in [(0, 512), (4, 1024)]:
            yield "z", offset, struct.unpack("<I", struct.pack("<f", total))[0]
    yield "block"


def path_events(size, lane):
    """Two private XORWOW records, three time-major unit ratios per path."""
    for field in (3, 2, 5):
        for byte in range(0, size, 4):
            yield "option", field*size+byte, None
    # The cached normal occupies offset 32 for FP32 and offset 40 for FP64.
    cached = 32 if size == 4 else 40
    for byte in (*range(0, 32, 4), *range(cached, cached+size, 4)):
        yield "rng", 48*lane+byte, None
    for step in range(3):
        value = struct.pack("<f" if size == 4 else "<d", 1.0)
        for byte in range(0, size, 4):
            yield "z", (2*step+lane)*size+byte, struct.unpack_from("<I", value, byte)[0]


def payoff_events(size, lane):
    """Eight paths, one lane per path, then three rounds of shared reduction."""
    def words(space, phase, index, value=None):
        data = struct.pack("<f" if size == 4 else "<d", value) if value is not None else None
        for off in range(0, size, 4):
            yield space, phase, index*size+off, None if data is None else struct.unpack_from("<I", data, off)[0]

    yield from words("option", 0, 0)
    yield from words("option", 0, 1)
    yield "option", 0, 8*size, None
    for step in range(5):
        yield from words("prices", 0, lane+8*step)
    partial = [0, 10, 0, 20, 5, 0, 15, 0]
    yield from words("shared", 0, lane, partial[lane])
    for phase, half in enumerate((4, 2, 1), 1):
        if lane < half:
            yield from words("shared", phase, lane)
            yield from words("shared", phase, lane+half)
        partial = [partial[i]+partial[i+half] for i in range(half)]
        if lane < half:
            yield from words("shared", phase, lane, partial[lane])
    if lane == 0:
        yield from words("shared", 4, 0)
        yield from words("z", 4, 0, partial[0])


BLACK = "_Z15BlackScholesGPUP6float2S0_S0_S0_S0_ffi"
BLACK_MODULE = "5_Domain_Specific_BlackScholes_BlackScholes"


def black_case():
    # One float2 holds an in-the-money and an out-of-the-money call.
    # Stock/strike ratios and maturities are powers of two. The sample's
    # FP32 normal-CDF polynomial gives exact parity for these two pairs.
    return dict(block=[1, 1, 1], grid=[1, 1, 1],
                params=[*({"buf": k} for k in "zpxkt"), {"f32": 0.}, {"f32": 29/64}, {"u32": 2}],
                bufs={"x": {"f32": [10, 91]}, "k": {"f32": [5, 182]}, "t": {"f32": [1, 4]},
                      "z": {"zeros": 8}, "p": {"zeros": 8}},
                check={"buf": "z", "f32": [5.086102485656738, 14.049606323242188], "max_ulp": 0},
                check_buffers={"p": {"f32": [0.08610248565673828, 105.04960632324219]}})


def black_events():
    for key in "xkt":
        for off in (0, 4):
            yield key, off, False
    # The polynomial path only uses native rsqrt and log2, both
    # on powers of two. Reject any remaining native exp2 instruction.
    for time, ratio in ((1., 2.), (4., .5)):
        yield 0x92, struct.unpack("<I", struct.pack("<f", time))[0]
        yield 0xc2, struct.unpack("<I", struct.pack("<f", ratio))[0]
    for key in "zp":
        for off in (0, 4):
            yield key, off, True


BINOMIAL = "_Z21binomialOptionsKernelv"
BINOMIAL_MODULE = "5_Domain_Specific_binomialOptions_binomialOptions_kernel"


def discounted_values():
    # Flat terminal payoff. Each of the 2048 backward steps discounts it
    # by 2047/2048, with a rounded multiply followed by a fused add.
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    values = [2.]
    for _ in range(2048):
        x = values[-1]
        values.append(f32(.5*x+f32((.5-1/2048)*x)))
    return values


def binomial_case():
    # The kernel has no parameters. It reads a constant and returns its
    # price via a global. Keep an independent guarded buffer untouched.
    return dict(block=[128, 1, 1], grid=[1, 1, 1], params=[],
                constants={"d_OptionData": {"f32": [8, 6, 0, .5, .5-1/2048]+[0]*5115}},
                bufs={"z": {"u32": [1234]}}, check={"buf": "z", "u32": [1234]},
                globals={"d_CallValue": {"zeros": 4096}},
                check_globals={"d_CallValue": {"f32": [discounted_values()[-1]]+[0]*1023}})


class Binomial:
    """Check all four warps at both barriers of every backward step."""

    def __init__(self, case):
        if case != binomial_case():
            raise ValueError("unreviewed binomial inputs")
        self.data = struct.pack("<5f", *case["constants"]["d_OptionData"]["f32"][:5])
        self.values = struct.unpack("<2049I", struct.pack("<2049f", *discounted_values()))
        self.reads = [set() for _ in range(128)]
        self.phase = [0]*128
        self.extra = self.output = False

    def load(self, lane, offset):
        if offset not in (0, 4, 8, 12, 16) or offset in self.reads[lane] or self.phase[lane]:
            raise ValueError("invalid option constant read")
        self.reads[lane].add(offset)
        return struct.unpack_from("<I", self.data, offset)[0]

    def access(self, phase, lane, offset, value):
        if len(self.reads[lane]) != 5 or phase != self.phase[lane] or phase >= 4096:
            raise ValueError("wrong binomial phase")
        if phase == lane == 0 and not self.extra and offset == 512 and value == self.values[0]:
            self.extra = True
            return
        if phase % 2:
            if value is not None or offset != 4*(lane+1):
                raise ValueError("wrong binomial neighbor")
        elif value is None or offset != 4*lane or (phase//2 <= 2048-16*lane and value != self.values[phase//2]):
            raise ValueError("wrong binomial partial")
        self.phase[lane] += 1

    def store(self, phase, lane, offset, value):
        if phase != 4096 or lane or offset or value != self.values[-1] or self.output:
            raise ValueError("invalid call price store")
        self.output = True

    def finish(self):
        if not self.output or not self.extra or self.phase != [4096]*128:
            raise ValueError("incomplete binomial trace")
