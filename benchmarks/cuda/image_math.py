"""Small independent references for the post-processing and ocean samples."""
import math
import struct

POST = "_Z11cudaProcessPjiiiiffy"
OCEAN = "_Z22generateSpectrumKernelP6float2S0_jjjff"
POST_LOOPS = [24, 72, 24, 0, 0, 0, 0, 0, 2, 24, 24, 24]
OCEAN_LOOPS = [24, 24, 24, 0, 0, 0, 0]


def postprocess(run):
    pixels = [((x+3*y) % 9, (x*5+2*y) % 9, (x+y) % 9, 8)
              for y in range(4) for x in range(8)]

    def sample(x, y):
        index = 8*max(0, min(y, 3))+max(0, min(x, 7))
        rgb = [v*255//8 for v in pixels[index][:3]]
        gain = 2 if sum(rgb)*2 > 3*255 else 1
        return [v*gain for v in rgb]

    out = []
    for y in range(4):
        for x in range(8):
            taps = [sample(x+u, y+v) for u, v in [(0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)]]
            out.append(sum(min(255, sum(c)//5) << (8*i) for i, c in enumerate(zip(*taps))))
    run(POST, ["z", 8, 4, 10, 1, {"f32": 0.5}, {"f32": 2}, "x"],
        {"x": {"texture": {"shape": [8, 4], "rgba_f32": [v/8 for p in pixels for v in p]}}},
        out, block=[8, 4, 1], grid=[1, 1, 1], shared=240)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def spectrum(run):
    # The original kernel centers both axes on half the width. A ninth
    # column and fifth row supply the mirrored frequencies at the edges.
    src = [((i*3+9) % 29-14, (i*7+1) % 41-20) for i in range(45)]
    expected = []
    unit = f32(2*math.pi/32)
    for y in range(4):
        for x in range(8):
            a, b = src[y*9+x]
            c, d = src[44-y*9-x]
            kx, ky = f32((x-4)*unit), f32((y-4)*unit)
            radius = f32(math.sqrt(f32(kx*kx+f32(ky*ky))))
            theta = f32(math.sqrt(f32(radius*f32(9.81))))/64
            co, si = f32(math.cos(theta)), f32(math.sin(theta))
            # Rotate h(k) forward and its conjugate partner backward.
            real = f32(f32(a*co)-f32(b*si))+f32(f32(c*co)-f32(d*si))
            imag = f32(b*co+f32(a*si))+f32(-d*co-f32(c*si))
            expected.extend([f32(real), f32(imag)])
    run(OCEAN, ["x", "z", 9, 8, 4, {"f32": 1/64}, {"f32": 32}],
        {"x": {"f32": [v for p in src for v in p]}}, expected, fmt="f32",
        block=[8, 4, 1], grid=[1, 1, 1])


def accesses(name, lane):
    """Buffer, byte offset, store flag and number of preceding CTA barriers."""
    y, x = divmod(lane, 8)
    if name == OCEAN:
        for index in (9*y+x, 44-9*y-x):
            for channel in (0, 4):
                yield "x", 8*index+channel, False, 0
        for channel in (0, 4):
            yield "z", 8*lane+channel, True, 0
        return

    # Extend the tile by a one-pixel apron. The PTX samples the unused
    # upper-right corner with the block height as its horizontal delta.
    cells = [(x, y)]
    if not x:
        cells.extend([(-1, y), (8, y)])
    if not y:
        cells.extend([(x, -1), (x, 4)])
    if not x and not y:
        cells.extend([(-1, -1), (-1, 4), (8, -1), (8, 4)])
    for u, v in cells:
        col = 4 if (u, v) == (8, -1) else min(7, max(0, u))
        texel = 8*min(3, max(0, v))+col
        for offset in (12, 0, 4):
            yield "x", offset, False, 0
        for offset in (0, 4, 8, 12):
            yield "x", 16*(1+texel)+offset, False, 0
        yield "shared", 4*(10*(v+1)+u+1), True, 0
    for delta in (-10, -1, 0, 1, 10):
        yield "shared", 4*(10*(y+1)+x+1+delta), False, 1
    yield "z", lane*4, True, 1


WAVE = "_Z8sinewavePfjjf"


def wave_component(angle, cosine=False):
    """Match the sample's inlined FP32 polynomial on its small phase range."""
    quadrant = round(2*angle/math.pi)
    x = f32(angle-quadrant*math.pi/2)
    square = f32(x*x)
    quadrant += int(cosine)
    if quadrant % 2:
        leading = 1.0
        coefficients = (0x37cbac00, 0xbab607ed, 0x3d2aaabb, 0xbeffffff)
    else:
        leading = x
        coefficients = (0xb94d4153, 0x3c0885e4, 0xbe2aaaa8)
    poly = 0.0
    for word in coefficients:
        poly = f32(poly*square+struct.unpack("<f", word.to_bytes(4, "little"))[0])
    result = f32(leading+f32(square*leading)*poly)
    return -result if quadrant & 2 else result


def sinewave(run):
    # At width 8 and height 4, normalized coordinates times four are
    # integers. Adding 0.5 exercises positive and negative phases.
    heights = [f32(0.5*wave_component(x-3.5)*wave_component(2*y-3.5, True))
               for y in range(4) for x in range(8)]
    run(WAVE, ["z", 8, 4, {"f32": 0.5}], {}, heights, fmt="f32",
        block=[32, 1, 1], grid=[1, 1, 1])
