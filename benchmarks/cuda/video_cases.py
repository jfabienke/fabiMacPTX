"""Standalone NV12 and planar BGR launch fixtures with explicit row and plane layouts."""
import math
import struct

MODULE = "5_Domain_Specific_NV12toBGRandResize_"
PACK = "_Z11floatToCharPfPhiii"
BGR = "_Z26resizeBGRplanarBatchKernelyPfiiiiffiiii"
NV12 = "_Z21resizeNV12BatchKernelyyPhiiiiii"
CONVERT = "_Z26nv12ToBGRplanarBatchKernelPKhiPfiiii"


ROTATE = "_Z15transformKernelPjiify"
GRAYSCALE = "_Z20rgbToGrayscaleKernelPjmm"
NVSCI = "4_CUDA_Libraries_cudaNvSci_imageKernels"


def nvsci(run):
    angle = 0.25
    pixels = [(i/32, (31-i)/32, (i % 7)/8, 0.75) for i in range(32)]
    tex = {"shape": [8, 4], "coordinates": "normalized", "rgba_f32": [c for p in pixels for c in p]}
    output = []
    for y in range(-2, 2):
        for x in range(-4, 4):
            u = min(7, max(0, math.floor(4+x*math.cos(angle)-y*math.sin(angle))))
            v = min(3, max(0, math.floor(2+y*math.cos(angle)+x*math.sin(angle))))
            output.append(sum(int(c*255) << (8*j) for j, c in enumerate(pixels[v*8+u])))
    run(ROTATE, ["z", 8, 4, {"f32": angle}, "x"], {"x": {"texture": tex}},
        output, block=[8, 4, 1], grid=[1, 1, 1])

    # Keep the exact decimal result away from integer truncation boundaries.
    rgb = [(i*7 % 256, (i*3+5) % 256, (i*11+19) % 256) for i in range(64)]
    rgb = [(r, g, b+int((30*r+59*g+11*b) % 100 == 0)) for r, g, b in rgb]
    data = [r | g << 8 | b << 16 | 0xff000000 for r, g, b in rgb]
    gray = [(30*r+59*g+11*b)//100*0x010101 for r, g, b in rgb]
    run(GRAYSCALE, ["z", {"u64": 8}, {"u64": 8}], {"z": {"u32": data}},
        gray, block=[32, 1, 1], grid=[1, 1, 1])


def words(data):
    return list(struct.unpack(f"<{len(data)//4}I", bytes(data)))


def fixtures(run):
    # Two four-frame batches through the unrolled loop, then two tail frames.
    frames = [(i*37 % 256)+0.75 for i in range(10*3*32)]
    packed = [int(frames[b*96+c*32+i]) for b in range(10) for i in range(32) for c in range(3)]
    run(PACK, ["x", "z", 8, 4, 10], {"x": {"f32": frames}}, words(packed),
        block=[32, 1, 1], grid=[1, 1, 1])

    # Two cropped 16×8 windows in each of three stacked channel planes.
    pixels = [i/4-79 for i in range(18*60)]
    tex = {"shape": [18, 60], "rgba_f32": [c for v in pixels for c in (v, 3, 5, 1)]}
    resized = [pixels[(10*plane+2*y+1)*18+2*x+1]
               for plane in range(6) for y in range(4) for x in range(8)]
    run(BGR, ["x", "z", 8, 4, 10, 2, {"f32": 2}, {"f32": 2}, 1, 1, 16, 8],
        {"x": {"texture": tex}}, resized, block=[8, 4, 1], grid=[1, 1, 1], fmt="f32")

    # Chroma starts at source row 16. Two bytes per chroma sample.
    y_plane = [(7*i+19) % 256 for i in range(32*16)]
    uv = [(i*13 % 256, (231-11*i) % 256) for i in range(16*8)]
    luma = {"shape": [32, 16], "rgba_u32": [c for v in y_plane for c in (v, 7, 9, 1)]}
    chroma = {"shape": [16, 24], "rgba_u32": [0]*16*16*4+[c for u, v in uv for c in (u, v, 9, 1)]}
    output = [0xa5]*240
    for y in range(8):
        output[y*20:y*20+16] = y_plane[64*y:64*y+32:2]
    for y in range(4):
        output[160+y*20:176+y*20] = [c for pair in uv[32*y:32*y+16:2] for c in pair]
    run(NV12, ["x", "uv", "z", 32, 16, 20, 16, 8, 1],
        {"x": {"texture": luma}, "uv": {"texture": chroma}, "z": {"u32_fill": [0xa5a5a5a5, 60]}},
        words(output), block=[8, 4, 1], grid=[1, 1, 1])

    # Each lane converts four pixels from each of two rows, sharing UV by 2×2 square.
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    src = [(i*73+19) % 256 for i in range(36*12)]
    planes = [[], [], []]
    for y in range(8):
        for x in range(32):
            idx = (8+y//2)*36+(x//2)*2
            u, v = src[idx]-128, src[idx+1]-128
            offsets = (f32(f32(2.0172)*u), f32(f32(f32(-0.813)*v)-f32(f32(0.3918)*u)),
                       f32(f32(1.596)*v))
            for plane, offset in zip(planes, offsets, strict=True):
                value = f32(f32(1.1644)*src[y*36+x]+offset)
                plane.append(min(255, max(0, value)))
    run(CONVERT, ["x", 36, "z", 128, 32, 8, 1], {"x": {"u32": words(src)}},
        [v for plane in planes for v in plane], block=[8, 4, 1], grid=[1, 1, 1], fmt="f32")
