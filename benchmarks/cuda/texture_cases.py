"""Standalone output buffers for the CUDA simpleD3D11Texture kernels."""
import math
import struct

MODULE = "5_Domain_Specific_simpleD3D11Texture_texture_"
CUBE = "_Z24cuda_kernel_texture_cubePciimif"
VOLUME = "_Z22cuda_kernel_texture_3dPhiiimmf"
IMAGE = "_Z22cuda_kernel_texture_2dPhiimf"
# The small phases never enter the slow argument reduction loops.
REPEATS = {CUBE: [24, 24, 24, 0], VOLUME: [0, 0, 2], IMAGE: [24, 0, 24, 0, 24, 24, 0]}
PADDING = 0xabababab


def fixtures(run):
    time = 0.25
    cube = [PADDING]*40
    for y in range(4):
        for x in range(8):
            phase = math.tau*math.hypot(x/4-1, y/2-1)+time
            cube[y*10+x] = 0xff000000 | int(255*(0.6+0.4*math.cos(phase))) << 8
    run(CUBE, ["z", 8, 4, {"u64": 40}, 3, {"f32": time}], {"z": {"u32_fill": [PADDING, 40]}},
        cube, block=[8, 4, 1], grid=[1, 1, 1])

    volume = [PADDING]*144
    for z in range(3):
        for y in range(4):
            for x in range(8):
                phase = 0.000314*(x*x+y*y+z*z)+time
                red = int(127.5*(1+math.cos(phase)))
                green = int(127.5*(1+math.sin(phase)))
                volume[z*48+y*10+x] = 0xff000000 | red | green << 8
    run(VOLUME, ["z", 8, 4, 3, {"u64": 40}, {"u64": 192}, {"f32": time}],
        {"z": {"u32_fill": [PADDING, 144]}}, volume, block=[8, 4, 1], grid=[1, 1, 1])

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    def power(theta):
        return f32(f32(0.5+0.5*f32(math.cos(theta)))**3)

    # Blend red and green with a previous frame. Blue and alpha are write-only.
    data = [v for i in range(32) for v in (0.25+i/64, 0.75-i/64, 0.25, 0.5)]
    output = []
    for i in range(32):
        x, y = i % 8, i//8
        output.extend([f32((data[i*4]+power(10*(x/4-1)))/2),
                       f32((data[i*4+1]+power(10*(y/2-1)))/2), 1, 1])
    run(IMAGE, ["z", 8, 4, {"u64": 128}, {"f32": 0}], {"z": {"f32": data}},
        output, block=[8, 4, 1], grid=[1, 1, 1], fmt="f32")


def write_mask(name):
    if name == IMAGE:
        return None
    plane = ("1"*32+"0"*8)*4
    return {"z": plane if name == CUBE else (plane+"0"*32)*3}


class PixelAccess:
    """Verify channel order and lane ownership, including the cube's second green store."""

    def __init__(self, name, case):
        args = {
            CUBE: [{"u64": 40}, {"u32": 3}, {"f32": 0.25}],
            VOLUME: [{"u32": 3}, {"u64": 40}, {"u64": 192}, {"f32": 0.25}],
            IMAGE: [{"u64": 128}, {"f32": 0}],
        }
        if name not in args or case["params"] != [{"buf": "z"}, {"u32": 8}, {"u32": 4}, *args[name]]:
            raise ValueError("unexpected texture output arguments")
        self.name = name
        self.pending = []
        for lane in range(32):
            pixel = (lane//8)*40+4*(lane % 8)
            if name == CUBE:
                # The kernel clears RGB, then colors the selected face channel.
                ops = [(pixel+k, 1, False) for k in (3, 2, 1, 0, 1)]
            elif name == VOLUME:
                ops = [(pixel+z*192+k, 1, False) for z in range(3) for k in range(4)]
            else:
                ops = [(lane*16+k, 4, load) for k, load in
                       ((0, True), (0, False), (4, True), (4, False), (8, False), (12, False))]
            self.pending.append(ops[::-1])

    def access(self, lane, offset, width, load):
        ops = self.pending[lane]
        if not ops or ops.pop() != (offset, width, load):
            raise ValueError("unexpected texture pixel access")
        return self.name == CUBE and not ops

    def finish(self):
        if any(self.pending):
            raise ValueError("incomplete texture pixel access")
