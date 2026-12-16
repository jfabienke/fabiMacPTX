"""Small point-sampled, normalized 2D textures for the bindless sample."""

MODULE = "3_CUDA_Features_bindlessTexture_bindlessTexture_kernel"
MIPMAP = "_Z8d_mipmapyyjj"
RENDER = "_Z8d_renderP6uchar4jjfy"


def color(x, y):
    return [x, 2*y, (x+3*y) % 8, 8]


def level(width, height):
    return {"shape": [width, height], "coordinates": "normalized",
            "rgba_f32": [c/8 for y in range(height) for x in range(width) for c in color(x, y)]}


def mipmap():
    # Fractions are multiples of 1/8. All intermediate FP32 sums are exact.
    output = []
    for y in range(4):
        for x in range(8):
            taps = [color(min(x+dx, 7), min(y+dy, 3)) for dx in (0, 1) for dy in (0, 1)]
            output.append(sum((sum(channel)*255//32) << (8*i)
                              for i, channel in enumerate(zip(*taps))))
    return dict(block=[8, 4, 1], grid=[1, 1, 1],
                params=[{"buf": "z"}, {"buf": "x"}, {"u32": 8}, {"u32": 4}],
                bufs={"x": {"texture": level(8, 4)},
                      "z": {"surface": {"shape": [32, 4], "bytes": [0xcd]*128}}},
                check={"buf": "z", "u32": [32, 4, 1, 0x4b530001, *output]})


def render():
    # The handle references the first allocation after its 256-byte guard.
    # LOD 0.75 selects level one. The second sample flips the vertical axis.
    output = [sum((c*255//8) << (8*i) for i, c in enumerate(color(x//2, min((4-y)//2, 1))))
              for y in range(4) for x in range(8)]
    return dict(block=[8, 4, 1], grid=[1, 1, 1], buffer_guards=True,
                params=[{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"f32": 0.75}, {"buf": "t"}],
                bufs={"a": {"mipmap": [level(8, 4), level(4, 2)]},
                      "t": {"texture": {"shape": [1, 1], "rgba_u32": [256, 0, 0, 0]}},
                      "z": {"zeros": 128}},
                check={"buf": "z", "u32": output})


def accesses(lane, surface):
    """Expected word offsets in bytes, in issue order for a single lane."""
    y, x = divmod(lane, 8)

    def texel(key, pixel, base=0):
        for relative in (12, 0, 4):
            yield key, base+relative, True
        for channel in range(4):
            yield key, base+16*(1+pixel)+channel*4, True

    if surface:
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
            yield from texel("x", min(y+dy, 3)*8+min(x+dx, 7))
        for offset in range(0, 16, 4):
            yield "z", offset, True
        yield "z", 16+4*lane, False
    else:
        yield from texel("t", 0)
        yield "a", 0, True
        yield "a", 20, True
        # The second image follows the 24-byte level table and 8×4 image.
        yield from texel("a", (0 if y == 3 else 4)+x//2, 24+16+32*16)
        yield "z", 4*lane, False
