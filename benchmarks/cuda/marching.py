"""One occupied voxel from a sampled volume and an analytic field."""
import struct

MODULE = "5_Domain_Specific_marchingCubes_marchingCubes_kernel"
CLASSIFY = "_Z13classifyVoxelPjS_Ph5uint3S1_S1_j6float3fyy"
FLAT = "_Z18generateTriangles2P6float4S0_PjS1_Ph5uint3S3_S3_6float3fjjyyy"
SMOOTH = "_Z17generateTrianglesP6float4S0_PjS1_5uint3S2_S2_6float3fjjyy"
LABELS = {"classify": CLASSIFY, "flat": FLAT, "smooth": SMOOTH}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def field(point):
    """The sample's tangle polynomial, with the PTX rounding points."""
    total = 0
    for component in point:
        x = f32(3*component)
        cube = f32(x*f32(x*x))
        total = f32(f32(x*cube+total)-f32(x*f32(5*x)))
    return f32(f32(total+f32(11.8))*f32(.2)+.5)


def gradient(point):
    return [f32(field([f32(x+f32(.001)) if i == j else x for j, x in enumerate(point)])-field(point))
            for i in range(3)]


def smooth_triangle(iso):
    # Only corner 6 at the origin is below the isosurface. Edges 10, 6, 5
    # run along Z, X, Y respectively. Edge 6 starts at the origin.
    positions, normals = [], []
    for axis in (2, 0, 1):
        a, b = [-int(j == axis) for j in range(3)], [0]*3
        if axis == 0:
            a, b = b, a
        t = f32(f32(f32(iso)-field(a))/f32(field(b)-field(a)))

        def interpolate(v, w):
            return [f32(x+t*f32(y-x)) for x, y in zip(v, w)]

        positions.extend([*interpolate(a, b), 1])
        normals.extend([*interpolate(gradient(a), gradient(b)), 0])
    return positions, normals


def texture(values, kind="u32"):
    rgba = [v for x in values for v in (x, 0, 0, 0)]
    return {"texture": {"shape": [len(values)], "rgba_"+kind: rgba}}


def case(name):
    if name not in LABELS.values():
        raise ValueError("unexpected marching cubes entry")
    smooth = name == SMOOTH
    cube = 64 if smooth else 1
    iso = 6.46 if smooth else .5
    counts = [0]*256
    counts[cube] = 3
    bufs = {"n": texture(counts)}
    if not smooth:
        bufs["v"] = texture([.25, .75, .75, .875, .75, .875, .875, 1], "f32")

    def pointers(*keys):
        return [{"buf": key} for key in keys]

    dims = [{"fields": [{"u32": v} for v in triple]} for triple in ((2, 2, 2), (0, 1, 2), (1, 1, 1))]
    unit = {"fields": [{"f32": 1} for _ in range(3)]}
    if name == CLASSIFY:
        bufs.update(z={"u32": [99]*8}, w={"u32": [99]*8})
        return dict(grid=[1]*3, block=[8, 1, 1], bufs=bufs,
                    params=[*pointers("z", "w", "v"), *dims, {"u32": 8}, unit,
                            {"f32": iso}, *pointers("n", "v")],
                    check={"buf": "z", "u32": [3]+[0]*7},
                    check_buffers={"w": {"u32": [1]+[0]*7}})

    edges = [10, 6, 5] if smooth else [0, 8, 3]
    bufs.update(z={"zeros": 64}, w={"zeros": 64}, active={"u32": [0]},
                prefix={"u32": [0]*8}, tri=texture([0]*(16*cube)+edges+[0]*13))
    volume = [] if smooth else pointers("v")
    if smooth:
        pos, normal = smooth_triangle(iso)
    else:
        # Edges 0, 8 and 3 meet the surface halfway. The unnormalized
        # cross product has one negative quarter in each component.
        pos = [-.5, -1, -1, 1, -1, -1, -.5, 1, -1, -.5, -1, 1]
        normal = [-.25, -.25, -.25, 0]*3
    return dict(grid=[1]*3, block=[1]*3, bufs=bufs,
                params=[*pointers("z", "w", "active", "prefix"), *volume, *dims, unit,
                        {"f32": iso}, {"u32": 1}, {"u32": 4}, *pointers("tri", "n"), *volume],
                check={"buf": "z", "f32": pos+[0]*4, "max_ulp": 0},
                check_buffers={"w": {"f32": normal+[0]*4}})


class Arguments:
    """The two triangle generators exceed the direct uniform budget."""

    def __init__(self, name, abi, ranges, size):
        smooth = name == SMOOTH
        constant = (size+12+255) & ~255
        self.params = constant+256
        self.words = [self.params, 0, 0, 0, constant, 0]
        volume = [] if smooth else [ranges["v"][0]]
        self.data = struct.pack("<4Q" + ("" if smooth else "Q") + "9I4fII4x2Q" + ("" if smooth else "Q"),
                                *(ranges[k][0] for k in ("z", "w", "active", "prefix")), *volume,
                                2, 2, 2, 0, 1, 2, 1, 1, 1, 1., 1., 1., 6.46 if smooth else .5,
                                1, 4, ranges["tri"][0], ranges["n"][0], *volume)
        if not (abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["scratch_stride"] == abi["cta_stride"] == 0
                and abi["arena_bytes"] == self.params+len(self.data)):
            raise ValueError("invalid triangle parameter block")


def fetch(phase, key, index):
    # Descriptor tag and width followed by one RGBA texel.
    for offset in (12, 0, *range(16+16*index, 32+16*index, 4)):
        yield phase, key, offset, False


def events(name, lane):
    smooth = name == SMOOTH
    if name != CLASSIFY:
        # Parameter reads in scheduled order, excluding unused grid fields.
        tail = ((*range(80, 92, 4), *range(96, 112, 4), 76, 72, 68, 64, 52, 60, 48, 56)
                if smooth else (*range(88, 100, 4), *range(104, 128, 4), 84, 80, 76,
                                48, 44, 40, 72, 60, 68, 56, 64))
        for offset in (*range(0, 32, 4), *tail):
            yield 0, "params", offset, False
        yield 0, "active", 0, False
    if not smooth:
        # A step past the upper face clamps to the last voxel on that axis.
        for corner in (0, 1, 3, 2, 4, 5, 7, 6):
            yield from fetch(0, "v", lane | corner)
    if name == CLASSIFY:
        yield from fetch(0, "n", int(lane == 0))
        for key in ("z", "w"):
            yield 0, key, lane*4, True
        return

    # Shared float3 arrays are partitioned by edge, with space for 32 lanes.
    for edge in range(12):
        for base in ((0, 4608) if smooth else (0,)):
            for component in (0, 4, 8):
                yield 0, "shared", base+384*edge+component, True
    yield from fetch(1, "n", 64 if smooth else 1)
    if not smooth:
        for i in range(3):
            yield from fetch(1, "tri", 16+i)
        yield 1, "prefix", 0, False
        for offset in (0, 3072, 4, 3076, 8, 3080, 1152, 1156, 1160):
            yield 1, "shared", offset, False
    for i, edge in enumerate((10, 6, 5) if smooth else (0, 8, 3)):
        if smooth:
            yield from fetch(1, "tri", 1024+i)
            yield 1, "prefix", 0, False
        for key, base in (("z", 0), ("w", 4608)):
            if smooth:
                for component in (8, 4, 0):
                    yield 1, "shared", base+384*edge+component, False
            for offset in range(16*i, 16*i+16, 4):
                yield 1, key, offset, True
