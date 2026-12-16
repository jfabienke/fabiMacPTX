"""Two-body integration with exact softened radii and nonzero acceleration."""
import struct

MODULE = "8_Platform_Specific_Tegra_nbody_opengles_bodysystemcuda"
BODIES = {bits: f"_Z15integrateBodiesI{ty}EvPN4vec4IT_E4TypeES4_S4_jjffi"
          for bits, ty in ((32, "f"), (64, "d"))}


def case(bits):
    def pack(values):
        raw = struct.pack("<"+("f" if bits == 32 else "d")*len(values), *values)
        return {"u32": list(struct.unpack(f"<{len(raw)//4}I", raw))}

    # Unit softening. Positions differ by one on each axis. Self and
    # pair have squared radii 1 and 4, both exact reciprocal square roots.
    pos = [[0, 0, 0, 2], [1, 1, 1, 4]]
    vel = [[1, -2, 0, 7], [0, 1, 2, 8]]
    dt, damping = 0.5, 0.5
    new_pos, new_vel = [], []
    for i in range(2):
        acc = pos[1-i][3]*(1-2*i)/8
        xyz = [(v+dt*acc)*damping for v in vel[i][:3]]
        new_pos.extend([*(p+dt*v for p, v in zip(pos[i][:3], xyz)), pos[i][3]])
        new_vel.extend([*xyz, vel[i][3]])
    symbol = "softeningSquared" if bits == 32 else "softeningSquared_fp64"
    return dict(block=[2, 1, 1], grid=[1, 1, 1], dynamic_shared=bits,
                params=[{"buf": "z"}, {"buf": "x"}, {"buf": "v"}, {"u32": 0}, {"u32": 2},
                        {"f32": dt}, {"f32": damping}, {"u32": 1}],
                constants={symbol: pack([1.])},
                bufs={"x": pack(sum(pos, [])), "v": pack(sum(vel, [])), "z": {"zeros": bits}},
                check={"buf": "z", **pack(new_pos)}, check_buffers={"v": pack(new_vel)})


def repeats(bits):
    # The unrolled 128-body path is unreachable. The FP64 remainder
    # executes two software reciprocal square roots per lane.
    return [0, 1, 0] if bits == 32 else [0]*257 + [110, 108, 1, 0]


def events(bits, lane):
    fixture = case(bits)
    words = bits//8
    first = lane*words

    def transfer(key, phase, data=None):
        for i in range(first, first+words):
            yield key, phase, i*4, None if data is None else data["u32"][i]

    yield from transfer("x", 0)
    yield from transfer("x", 0)
    yield from transfer("shared", 0, fixture["bufs"]["x"])
    for i in range(2*words):
        yield "shared", 1, i*4, None
    yield from transfer("v", 2)
    yield from transfer("z", 2, fixture["check"])
    yield from transfer("v", 2, fixture["check_buffers"]["v"])
