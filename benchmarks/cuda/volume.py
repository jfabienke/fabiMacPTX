"""Independent transfer-function references for volumeFiltering."""
import math
import struct

MODULE = "5_Domain_Specific_volumeFiltering_volumeRender_kernel"
INTEGRATE = "_Z23d_integrate_trapezoidal10cudaExtentyy"
PREINTEGRATE = "_Z14d_preintegrateif10cudaExtentyyy"


def texture(values):
    return {"texture": {"shape": [len(values)], "coordinates": "normalized",
                        "rgba_f32": [c for pixel in values for c in pixel]}}


def transfer(run):
    def surface(name, params, inputs, shape, rgba, block):
        payload = struct.pack(f"<{len(rgba)}f", *rgba)
        words = list(struct.unpack(f"<{len(rgba)}I", payload))
        inputs["z"] = {"surface": {"shape": shape, "bytes": [0xa5]*len(payload)}}
        run(name, [*params, "z"], inputs, [*shape, *([1]*(3-len(shape))), 0x4b530001, *words],
            block=block, grid=[1, 1, 1])

    # Five samples at quarters of the normalized 1D domain. Each output
    # integrates all preceding intervals in units of one sample spacing.
    samples = [(i/8, (4-i)/8, (i*i % 7)/8, (1+i)/8) for i in range(5)]
    sums = [sum((samples[j][c]+samples[j+1][c])/2 for j in range(i))
            for i in range(5) for c in range(4)]
    extent = {"fields": [{"u64": n} for n in (5, 1, 1)]}
    surface(INTEGRATE, [extent, "x"], {"x": texture(samples)}, [80], sums, [5, 1, 1])

    # Diagonal entries use the transfer color directly. Off-diagonals
    # use a divided difference of the cumulative table.
    colors = [(i/4, (4-i)/4, (3*i % 5)/4, math.log(2)) for i in range(4)]
    cumulative = [(i*i/8, i/4, (3*i % 4)/4, i*math.log(2)) for i in range(4)]
    table = []
    for y in range(4):
        for x in range(4):
            lo, hi = sorted((x, y))
            for c in range(3):
                value = colors[x][c] if x == y else (cumulative[hi][c]-cumulative[lo][c])/(hi-lo)
                table.append(min(1, max(0, value)))
            table.append(0.5)  # 1 - exp(-ln 2)
    extent = {"fields": [{"u64": n} for n in (4, 4, 1)]}
    surface(PREINTEGRATE, [0, {"f32": 4}, extent, "x", "y"],
            {"x": texture(colors), "y": texture(cumulative)}, [64, 4, 1], table, [4, 4, 1])


RENDER = "_Z8d_renderPjjjffffyy"
REGULAR = "_Z16d_render_regularPjjjffffyyyf"
PRE = "_Z15d_render_preintPjjjffffyyyf"
OFF = "_Z19d_render_preint_offPjjjffffyyyf"
CAMERA = [1, 0, 0.0625, 0.15625, 0, 1, -0.0625, -0.109375, 0, 0, 1, 2.25]


def render(run):
    width, height = 8, 4
    voxels = [(x+3*y+z*z) % 4 for z in range(8) for y in range(8) for x in range(8)]
    palette = [(i/4, (4-i)/4, (i*i % 5)/4, 0.75) for i in range(4)]
    tables = [((i+layer)/4, (3-j+layer)/4, ((i+j+layer) % 4)/4, 0.75)
              for layer in range(2) for j in range(4) for i in range(4)]
    volume = {"texture": {"shape": [8, 8, 8], "coordinates": "normalized",
                          "rgba_f32": [c for i in voxels for c in ((i+0.5)/4, 0, 0, 1)]}}
    layers = {"texture": {"shape": [4, 4, 2], "coordinates": "normalized",
                          "rgba_f32": [c for pixel in tables for c in pixel]}}

    def pixel(x, y, name):
        # The camera lies above the front face. Perspective rays enter
        # through z=1. The oblique projection avoids parallel components.
        u = 2*x/width-1
        v = 2*y/height-1
        length = math.sqrt(u*u+v*v+4)
        direction = [(u-0.125)/length, (v+0.125)/length, -2/length]
        origin = CAMERA[3::4]
        step = 0.04 if name in (PRE, OFF) else 0.01
        color = [0.0]*4
        last = 0
        for n in range(512):
            t = (origin[2]-1)*length/2+n*step
            pos = [a+t*d for a, d in zip(origin, direction, strict=True)]
            if any(abs(q) > 1+1e-10 for q in pos):
                break
            i, j, k = [max(0, min(7, math.floor(4*(q+1)))) for q in pos]
            value = voxels[i+8*j+64*k]
            if name in (PRE, OFF):
                row = last if name == PRE else value
                sample = tables[16*int(pos[0] < 0)+4*row+value]
            else:
                sample = palette[value]
            last = value
            # The pinned regular variant folds its density to literal zero.
            alpha = 0 if name == REGULAR else sample[3]
            weight = alpha*(1-color[3])
            for c in range(3):
                color[c] += weight*sample[c]
            color[3] += weight
            if color[3] > 0.95:
                break
        return sum(int(255*v) << (8*c) for c, v in enumerate(color))

    for name in (RENDER, PRE, OFF, REGULAR):
        expected = [pixel(x, y, name) for y in range(height) for x in range(width)]
        bufs = {"x": volume, "y": texture(palette)}
        params = ["z", width, height, {"f32": 0.25 if name in (PRE, OFF) else 1},
                  {"f32": 1}, {"f32": 0}, {"f32": 1}, "x", "y"]
        if name != RENDER:
            bufs["t"] = layers
            params.extend(["t", {"f32": 0.01}])
        run(name, params, bufs, expected, block=[8, 4, 1], grid=[1, 1, 1],
            constants={"c_invViewMatrix": {"f32": CAMERA}})


def sample_counts(kernel):
    """Use exit-plane distances to independently bound per-ray texture traffic."""
    if kernel in (RENDER, PRE, OFF):
        # Three successive contributions of opacity 0.75 cross 0.95.
        return [3]*32
    if kernel != REGULAR:
        raise ValueError("unreviewed volume renderer")
    counts = []
    for i in range(32):
        u, v = (i % 8)/4-1, (i//8)/2-1
        length = math.sqrt(u*u+v*v+4)
        dirs = (u-0.125, v+0.125, -2)
        exit_t = min((math.copysign(1, d)-a)*length/d for d, a in zip(dirs, CAMERA[3::4], strict=True))
        counts.append(1+math.floor(100*(exit_t-1.25*length/2)))
    return counts


FILTER = "_Z18d_filter_surface3dif10cudaExtentyy"
TAPS = [(0, 0, 0, 1.5), (-1, 0, 0, -0.25), (1, 0, 0, -0.125),
        (0, -1, 0, -0.25), (0, 1, 0, 0.125), (0, 0, -1, -0.25), (0, 0, 1, 0.25),
        (1, 1, 0, -0.125), (-1, 0, 1, 0.25), (0, 1, -1, -0.125), (1, 0, 1, -0.125)]


def filter_volume(run):
    shape = [4, 4, 2]
    coords = [(i % 4, (i//4) % 4, i//16) for i in range(32)]
    values = [((3*x*x+5*y+7*z+x*y) % 17)/16 for x, y, z in coords]

    def at(x, y, z):
        return values[min(3, max(0, x))+4*min(3, max(0, y))+16*min(1, max(0, z))]

    bias = 1/16
    output = []
    for x, y, z in coords:
        value = bias+sum(w*at(x+i, y+j, z+k) for i, j, k, w in TAPS)
        output.append(int(255*min(1, max(0, value))))
    texture3d = {"shape": shape, "rgba_f32": [c for v in values for c in (v, 0, 0, 1)]}
    surface = {"shape": shape, "bytes": [0xa5]*32}
    # The PTX declaration holds 125 float4s. Two unrolled groups of
    # four and a three-element remainder use the first eleven records.
    words = [v for tap in TAPS for v in tap]
    extent = {"fields": [{"u64": n} for n in shape]}
    run(FILTER, [len(TAPS), {"f32": bias}, extent, "x", "z"],
        {"x": {"texture": texture3d}, "z": {"surface": surface}},
        [*shape, 0x4b530001, *struct.unpack("<8I", bytes(output))], block=shape, grid=[1, 1, 1],
        constants={"c_filterData": {"f32": words+[0]*(500-len(words))}})
