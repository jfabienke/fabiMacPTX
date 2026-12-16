"""XORWOW references for state initialization, point generation and estimation."""
from functools import cache
import struct

PI = "_Z18monte_carlo_kernelPA2_fPfS1_jf"
INIT = "_Z7initRNGP17curandStateXORWOWj"
SETUP = "_Z14rngSetupStatesP17curandStateXORWOWi"
INITIALIZERS = {
    "pi_init": (INIT, "2_Concepts_and_Techniques_MC_EstimatePiInlineP_src_piestimator"),
    "asian_init": (INIT, "2_Concepts_and_Techniques_MC_SingleAsianOptionP_src_pricingengine"),
    "pricing_init": (SETUP, "5_Domain_Specific_MonteCarloMultiGPU_MonteCarlo_kernel"),
}
MASK = (1 << 32)-1


def step(state):
    """Advance the five packed 32-bit XOR words, excluding the Weyl counter."""
    first, last = state & MASK, state >> 128
    t = first ^ (first >> 2)
    word = (last ^ (last << 4) ^ t ^ (t << 1)) & MASK
    return (state >> 32) | (word << 128)


def apply(columns, state):
    result = 0
    while state:
        result ^= columns[(state & -state).bit_length()-1]
        state &= state-1
    return result


@cache
def subsequence():
    """Square the linear transition 67 times to skip one 2**67 subsequence."""
    columns = tuple(step(1 << i) for i in range(160))
    for _ in range(67):
        columns = tuple(apply(columns, v) for v in columns)
    return columns


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def initial_state(lane, seed=1):
    # Each subsequence starts at the same Weyl offset since the
    # distance is a multiple of 2**32.
    a = ((seed ^ -1429050551)*1099087573) & MASK
    b = (-136515619 * -1703105765) & MASK
    words = [a+123456789, a ^ 362436069, b+521288629, b ^ 88675123, a+5783321]
    state = sum((v & MASK) << (32*i) for i, v in enumerate(words))
    for _ in range(lane):
        state = apply(subsequence(), state)
    return (a+b+6615241) & MASK, state


def init_case(lanes=2):
    # All three kernels use seed 1 for a one-block launch. Preserve the
    # nonzero padding between the Box-Muller fields at bytes 36..40.
    fill = 0xa5a5a5a5
    words = []
    for lane in range(lanes):
        counter, state = initial_state(lane)
        words.extend([counter, *((state >> (32*i)) & MASK for i in range(5)),
                      0, 0, 0, fill, 0, 0])
    return dict(block=[lanes, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "z"}, {"u32": 1}],
                bufs={"z": {"u32": [fill]*len(words)}}, check={"buf": "z", "u32": words})


def coordinates(lane):
    for value in uniform(lane, 32):
        yield f32(2*value-1)


def pi_case(lanes):
    streams = [coordinates(i) for i in range(lanes)]
    points, hits = [], []
    for i in range(8):
        stream = streams[i % lanes]
        x, y = next(stream), next(stream)
        points.extend((x, y))
        radius = x*x+y*y
        if abs(radius-1) < 1e-5:
            raise ValueError("ambiguous rounded circle test")
        hits.append(int(radius < 1))
    return dict(block=[lanes, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf": "b"}, {"buf": "z"}, {"u32": 8}, {"f32": 1.0}],
                bufs={"a": {"zeros": 64}, "b": {"zeros": 32}, "z": {"zeros": 4}},
                check={"buf": "z", "f32": [sum(hits)], "max_ulp": 0},
                check_buffers={"a": {"f32": points}, "b": {"f32": hits}})


def pi_events():
    """Sequence zero skips the matrix. Its only atomic adds six to a zero counter."""
    checks = pi_case(1)["check_buffers"]
    for i, hit in enumerate(checks["b"]["f32"]):
        for j in (2*i, 2*i+1):
            yield "a", 4*j, 0x45, None, *struct.unpack("<I", struct.pack("<f", checks["a"]["f32"][j]))
        yield "b", 4*i, 0x45, None, *struct.unpack("<I", struct.pack("<f", hit))
    yield "z", 0, 0x15, 3, 0x40c00000, 0


def verify_subsequence(module):
    """Check all columns actually reachable from subsequence one."""
    marker = b"precalc_xorwow_matrix[102400] = {"
    if module.count(marker) != 1:
        raise ValueError("missing XORWOW matrix")
    fields = module.split(marker, 1)[1].split(b"}", 1)[0].split(b",")
    if len(fields) != 102400 or bytes(map(int, fields[:3200])) != b"".join(
            column.to_bytes(20, "little") for column in subsequence()):
        raise ValueError("incorrect XORWOW subsequence matrix")


def init_events(lane):
    """Exact state accesses and GF(2) column reads in the two-lane control."""
    if lane not in (0, 1):
        raise ValueError("unexpected XORWOW lane")
    start = 48*lane
    words = init_case()["check"]["u32"]
    for i in range(6):
        yield "store", start+4*i, words[i]
    if lane:
        for i in range(5):
            word = words[1+i]
            yield "load", start+4+4*i, word
            for bit in range(32):
                if word >> bit & 1:
                    col = 32*i+bit
                    for j in range(5):
                        yield "matrix", 20*col+4*j, (subsequence()[col] >> (32*j)) & MASK
        for i in range(1, 6):
            yield "store", start+4*i, words[12+i]
    for i in (6, 7, 8, 10, 11):
        yield "store", start+4*i, 0


ESTIMATORS = {bits: f"_Z12computeValueI{ty}EvPjP17curandStateXORWOWj"
              for bits, ty in ((32, "f"), (64, "d"))}


def uniform(lane, bits):
    if bits not in ESTIMATORS:
        raise ValueError("invalid XORWOW precision")
    counter, state = initial_state(lane)

    def draw():
        nonlocal counter, state
        state = step(state)
        counter = (counter+362437) & MASK
        return ((state >> 128)+counter) & MASK

    while True:
        if bits == 32:
            yield f32((f32(draw())+0.5)/(1 << 32))
        else:
            yield ((draw() ^ (draw() << 21))+0.5)/(1 << 53)


def hits(bits, samples):
    counts = [0]*8
    for lane in range(8):
        stream = uniform(lane, bits)
        for _ in range(lane, samples, 8):
            x, y = next(stream), next(stream)
            radius = x*x+y*y
            if abs(radius-1) < 1e-5:
                raise ValueError("ambiguous rounded circle test")
            counts[lane] += int(radius < 1)
    return counts


def estimate_case(bits, samples=24):
    states = init_case(8)["check"]["u32"]
    return dict(block=[8, 1, 1], grid=[1, 1, 1], dynamic_shared=32,
                params=[{"buf": "z"}, {"buf": "x"}, {"u32": samples}],
                bufs={"x": {"u32": states}, "z": {"zeros": 4}},
                check={"buf": "z", "u32": [sum(hits(bits, samples))]})


def estimate_events(bits, lane):
    """The estimator reads six state words, leaving Box-Muller fields untouched."""
    for i in range(6):
        yield "x", 0, lane*48+4*i, None
    partial = hits(bits, 24)
    yield "shared", 0, 4*lane, partial[lane]
    for phase, half in enumerate((4, 2, 1), 1):
        if lane < half:
            yield "shared", phase, 4*lane, None
            yield "shared", phase, 4*(lane+half), None
        partial = [a+b for a, b in zip(partial[:half], partial[half:], strict=True)]
        if lane < half:
            yield "shared", phase, 4*lane, partial[lane]
    if lane == 0:
        yield "shared", 4, 0, None
        yield "z", 4, 0, partial[0]
