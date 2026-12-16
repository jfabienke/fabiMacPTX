"""One independent CTA of the original grid-stride Tensor Core samples."""
import struct

ENTRIES = {
    "_Z17compute_gemm_immaPKhS0_PKiPiii": "imma",
    "_Z12compute_gemmPK6__halfS1_PKfPfff": "cuda",
    "_Z16compute_bf16gemmPK13__nv_bfloat16S1_PKfPfff": "bf16",
    "_Z27compute_bf16gemm_async_copyPK13__nv_bfloat16S1_PKfPfff": "bf16",
    "_Z16compute_tf32gemmPKfS0_S0_Pfff": "tf32",
    "_Z27compute_tf32gemm_async_copyPKfS0_S0_Pfff": "tf32",
    "_Z13compute_dgemmPKdS0_S0_Pddd": "dmma",
    "_Z24compute_dgemm_async_copyPKdS0_S0_Pddd": "dmma",
    "_Z27compute_dgemm_cg_async_copyPKdS0_S0_Pddd": "dmma",
}


def shape(kind):
    n = 4096 if kind in ("imma", "cuda") else 8192
    k = 8192 if kind == "bf16" else 4096
    tile = 64 if kind == "dmma" else 128
    return n, k, tile


def words(kind, values):
    fmt = {"imma": "B", "cuda": "e", "bf16": "f", "tf32": "f", "dmma": "d"}[kind]
    data = struct.pack(f"<{len(values)}{fmt}", *values)
    if kind == "bf16":
        data = b"".join(data[i:i+2] for i in range(2, len(data), 4))
    return list(struct.unpack(f"<{len(data)//4}I", data))


def case(name):
    kind = ENTRIES[name]
    n, k, tile = shape(kind)
    # Row-major A and column-major B. Vary both output axes and K parity.
    a, b = [], []
    for i in range(tile):
        a.extend(words(kind, [1+i%5, 2]*2)*(k//4))
        b.extend(words(kind, [3, 1+i%7]*2)*(k//4))
    double = kind == "dmma"
    scalar = {"u64": 0x4000000000000000} if double else {"u32" if kind == "imma" else "f32": 2}
    fmt = "u32" if kind == "imma" or double else "f32"
    c = {"u32": [0, 0x3ff00000]*(tile*n)} if double else {fmt+"_lin": [1, 1, tile*n]}
    # D = 2 AB + 2 C. Keep the original N stride and check every padding byte.
    d = []
    for i in range(tile):
        row = [k*(3*(1+i%5) + 2*(1+j%7)) + 2*(1 if double else 1+i*n+j)
               for j in range(tile)]
        d.extend(words(kind, row) if double else row)
        d.extend([0]*(n-tile)*(2 if double else 1))
    return dict(grid=[1]*3, logical_grid_x=(n//tile)**2, block=[256, 1, 1],
                dynamic_shared=98304, step_limit=400000000,
                params=[{"buf": key} for key in "abcz"] + [scalar, scalar],
                bufs=dict(a={"u32": a}, b={"u32": b}, c=c, z={"zeros": 4*len(d)}),
                check={"buf": "z", fmt: d, "max_ulp": 0})


def layout(fixture):
    import reference
    for kind in set(ENTRIES.values()):
        n, _, tile = shape(kind)
        if fixture["logical_grid_x"] != (n//tile)**2:
            continue
        name = next(key for key, value in ENTRIES.items() if value == kind)
        if fixture == case(name):
            return reference.layout({k: v for k, v in fixture.items()
                                     if k not in ("logical_grid_x", "step_limit")})
    raise ValueError("unreviewed logical tensor grid")


def decoded(silicon, row):
    code = bytes.fromhex(row["si_hex"])
    silicon.require(len(code) == row["si_b"] and code.startswith(silicon.MASK_INIT), "invalid tensor prologue")
    ops = silicon.decode(code, row["reg_grp"], row["u_regs"])
    indices = {pc: i for i, pc in enumerate(ops)}
    record = struct.Struct("<BBI4h")
    stream = bytearray()
    for pc, (op, w, dst, args, end) in ops.items():
        if op in (0x20, 0):
            w = indices[w]
        elif op == 0x52:
            w &= 65535
        elif op == 0x6f:
            kind = (w >> 38) & 3
            silicon.require(kind <= 1, "unexpected tensor shuffle")
            w = (kind << 5) | ((w >> 28) & 31)
        elif op in (5, 0x45):
            silicon.require(((w >> 7) & 7) == 2 and args[0] in (4, 8, 10), "invalid tensor address")
        elif op == 0xf5:
            silicon.require(end-pc == len(silicon.DEVICE_FENCE), "missing device fence")
        elif op not in (0x38, 0x68, 0x88, 0x72, 0x62, 0xe, 0x1e, 0x3e, 0x7e, 0x2e, 0x12, 0x1a, 0x2a, 0x3a):
            raise ValueError(f"unreviewed tensor opcode {op:#x}")
        stream.extend(record.pack(op, dst or 0, w & 0xffffffff, *args, *([-1]*(4-len(args)))))
    return stream


class Arguments:
    def __init__(self, row, ranges, size, kind):
        self.constant = (size+12+255) & ~255
        self.params = self.constant+256
        self.shared = self.params+256
        self.words = [self.params, 0, 0, 0, self.constant, 0, self.shared, 0]
        fmt = {"imma": "I", "dmma": "d"}.get(kind, "f")
        self.data = struct.pack("<4Q"+2*fmt, *(ranges[key][0] for key in "abcz"), 2, 2)
        abi = row["bindings"]
        self.stride = abi["scratch_stride"]
        if not (row["sh_b"] == 0 and abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and 0 < self.stride <= 16384 and self.stride % 4 == 0 and abi["cta_stride"] == 98304
                and abi["arena_bytes"] == self.shared+98304+256*self.stride):
            raise ValueError("invalid tensor scratch layout")


def replay(row, fixture, access):
    import silicon
    import json
    from pathlib import Path
    import subprocess
    import tempfile

    name = row["kernel"]
    silicon.require(access == silicon.Access(read_once=True) and fixture == case(name), "unreviewed tensor case")
    kind = ENTRIES[name]
    n, k, tile = shape(kind)
    mem, ranges, expected = silicon.arena(fixture)
    silicon.require(row["cpu_output_hex"] == row["sim_output_hex"] == expected.hex(), "tensor arenas differ")
    args = Arguments(row, ranges, len(mem), kind)
    uniforms = silicon.bind(row, fixture, ranges, args)
    image = expected + bytes(args.shared-len(expected))
    image[args.params:args.params+len(args.data)] = args.data
    permissions = bytearray(args.shared//4)
    for key in "ab":
        start, end = ranges[key]
        permissions[start//4:end//4] = bytes([1])*((end-start)//4)
    width = 2 if kind == "dmma" else 1
    for key, mode in (("c", 1), ("z", 2)):
        for i in range(tile):
            at = ranges[key][0]//4+i*n*width
            permissions[at:at+tile*width] = bytes([mode])*(tile*width)
    data = struct.pack("<18I", args.stride//4, args.params//4, len(args.data)//4, args.shared//4, *uniforms)
    stream = decoded(silicon, row)
    with tempfile.TemporaryDirectory() as folder:
        exe = Path(folder)/"tensor_replay"
        subprocess.run(["rustc", "--edition=2024", "-O", Path(__file__).with_name("tensor_replay.rs"),
                        "-o", exe], check=True, timeout=60)
        result = subprocess.run([exe], input=data+image+permissions+stream, capture_output=True, timeout=120)
        silicon.require(result.returncode == 0, result.stderr.decode()[:500])
        counts, barriers, steps, repeats = json.loads(result.stdout)
    keys = ("frame_loads", "frame_stores", "shared_loads", "shared_stores", "param_loads", "loads", "stores")
    if "_async_" in name:
        keys += ("copy_waits",)
    return dict(zip(keys, counts, strict=True), barriers=barriers, warp_steps=steps, backedges=repeats,
                logical_grid_x=fixture["logical_grid_x"], tile=tile, reduction=k)


def cohorts(access):
    groups = {}
    for letter, (name, kind) in zip("abcdefghi", ENTRIES.items(), strict=True):
        stem = kind+"TensorCoreGemm"
        label = kind + ("_cg" if "_cg_" in name else "_async" if "_async_" in name else "")
        groups["h95"+letter] = {label: (name, f"3_CUDA_Features_{stem}_{stem}", access(read_once=True))}
    return groups
