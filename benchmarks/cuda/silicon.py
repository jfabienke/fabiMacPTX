"""Independent final-byte checker for guarded G13X launches.

Only the observed G13X instruction forms are accepted. Operand numbers 0..127
are GPRs, 128+ are uniforms, -1-n denotes inline immediate n. The ISA
references are Mesa Asahi and Dougall Johnson's Apple GPU documentation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
import math
import struct

import bindless
import bitonic
import convolution
import cooperative
import dct
import denoise
import device_vectors
import execution_cases
import control_cases
import fourier
import image_math
import optical
import monte_carlo
import nbody
import eigen
import jacobi as graphs
import grid_barrier
import marching
import pipeline
import conjugate
import dxtc
import tensor_gemm
import quasirandom
import newton
from execution_cases import MANDELBROT, MANDEL_REFINE
import pricing
import print_cases
import recursive_filter
import reference
import spill
import texture_cases
import video_cases
import volume
import warp_buckets

# Per-warp branch counts for the 8×4 first-pass Mandelbrot tile.
MANDEL_EDGES = dict.fromkeys(("f32", "f64"), [31, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0,
                                              0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1])
MANDEL_EDGES["ds"] = [31, 39, 0, 0, 0, 0]

MASK = 0xffffffff
BASE = 0x1500000000
MASK_INIT = bytes.fromhex("62000000")
DEVICE_FENCE = bytes.fromhex("f596 f533 f59a f59e f503 f599 f59d")
# Distinguish an inactive physical lane from an uninitialized register (None).
INACTIVE = object()


@dataclass(frozen=True)
class Access:
    """Logical limits. For atomic counters the active extent bounds only the inputs."""
    active_words: int | None = None
    shared_bytes: int = 0
    in_place: bool = False
    atomic: bool = False
    active_bytes: int | None = None
    read_once: bool = False
    masked_reduction: bool = False
    # One bit per byte. A second write-only buffer w must reproduce its prefill.
    write_masks: dict[str, str] | None = None
    lane_atomic: str | None = None
    publication: bool = False
    shared_histogram: bool = False
    byte_shared: bool = False
    return_only: bool = False
    single_tile_scan: bool = False
    radix_frame: int = 0
    image_module: str | None = None
    loop_repeats: list[int] | None = None
    warp_repeats: list[list[int]] | None = None
    two_warp_scan: bool = False
    param_words: int = 0
    print_case: str | None = None
    cub_layout: str | None = None
    digit_histogram: bool = False
    radix_sweep: bool = False
    dct_tile: bool = False
    half_shared: bool = False
    denoising: bool = False
    paired_sum: bool = False


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def air_reduction_access(width, groups):
    """Pin each warp's six backward jumps in the AIR row reduction."""
    require((width, groups) in ((256, 1), (16384, 1), (32768, 1), (256, 64), (256, 1024)),
            "unexpected AIR reduction geometry")
    # Each loop jumps back for repeats and once more to its exit block.
    # Only warp zero merges the eight partial sums after the group barrier.
    repeats = [[width//256 - 1, 1, 4, 1, *([2, 1] if i == 0 else [0, 0])]
               for i in range(8)] * groups
    return Access(shared_bytes=32, warp_repeats=repeats)


def refinement_access(kind):
    repeats = [31, 39, 31, 31, 31, 0] if kind == "ds" else [1, 31, 31, 31, 31, 0, 1]
    row = "0000"*3+"1110"*2+"0000"*3
    return Access(in_place=True, loop_repeats=repeats, write_masks={"z": row*4})


class Refinement:
    """One warp must finish its five-point stencil before the first RGB store."""

    def __init__(self):
        self.reads = {(i, j) for i in range(32) for j in range(32)
                      if abs(i % 8-j % 8)+abs(i//8-j//8) <= 1}
        self.writes = {(i, 4*i+delta, width) for i in range(32) if i % 8 in (3, 4)
                       for delta, width in ((0, 2), (2, 1))}

    def access(self, lane, offset, width, load):
        if load:
            key = lane, offset//4
            require(width == 4 and offset % 4 == 0 and key in self.reads, "invalid stencil read")
            self.reads.remove(key)
        else:
            require(not self.reads, "refinement writes before all neighbor reads")
            key = lane, offset, width
            require(key in self.writes, "invalid refinement pixel write")
            self.writes.remove(key)

    @staticmethod
    def check_repeat(edge, active):
        # Only the three RGB averaging divisions repeat on a partial warp.
        expected = 0x18181818 if edge in (2, 3, 4) else MASK
        require(sum(1 << i for i in active) == expected, "wrong refinement loop lanes")

    def finish(self):
        require(not self.reads and not self.writes, "incomplete refinement")


def shuffle_sources(word, active, masked_reduction=False, zero_down=False):
    """Masked shuffles require explicit policies and per-source tracking."""
    kind, n = (word >> 38) & 3, (word >> 28) & 31
    require(len(active) == 32 or (masked_reduction and (kind == 0 or (kind == 3 and zero_down))),
            "divergent SIMD shuffle")
    if kind == 0:
        return (n,)*32
    if kind == 1:
        return tuple(i ^ n for i in range(32))
    # A separate select in the shader handles PTX's segment bounds.
    delta = n if kind == 3 else -n
    return tuple((i+delta) % 32 for i in range(32))


def decode(code, groups, uniforms, *, surface=False, sweep=False, exchange=False, half_shared=False, exp2=False, rsqrt=False,
           heightmap=False, row_scan=False, private_atomics=False, log2=False, inactive_poll=False, paired_sum=False):
    """Decode instruction boundaries, validate operands, waits and structured jumps."""
    require(2 <= groups <= 32 and 1 <= uniforms <= 31, "invalid register allocation")
    masked = code.startswith(MASK_INIT)
    pc = 4 if masked else 0
    ops = {}
    pending = {}
    stack = []
    while pc < len(code):
        w = int.from_bytes(code[pc:pc+10], "little")
        op = w & 255
        # Global memory format starts at bit 7, overlapping the opcode byte.
        if op in (0x85, 0xc5):
            op &= 0x7f
        if op & 63 == 0x15:
            op = 0x15
        long = (w >> 15) & 1
        size = {0x38: 2, 0x68: 2, 0xf5: 2, 0x88: 2, 0x72: 4, 0x52: 6,
                0x20: 6, 0x00: 6, 0x62: 6+2*long, 0x12: 8+2*long,
                0x7e: 6, 0x3e: 6, 0x6f: 6, 0x1a: 6, 0x2a: 6, 0x0a: 6}.get(op, 8)
        if op == 0x19:
            size = 10
        device_fence = op == 0xf5 and code.startswith(DEVICE_FENCE, pc)
        if device_fence:
            size = len(DEVICE_FENCE)
        error = f"invalid G13 instruction at {pc:#x}, opcode {op:#x}"
        require(pc+size <= len(code), error)
        w &= (1 << (size*8))-1
        ext = (w >> (32 if size == 6 or op in (0x0e, 0x32) else 48)) & 0x3fc0
        if op in (0x12, 0x62):
            ext = w >> (size*8-16) if long else 0

        def reg(half, uniform=False):
            require(half % 2 == 0 and (2 if masked and not uniform else 0) <= half <
                    (uniforms*2 if uniform else groups*8), error)
            return half//2 + (128 if uniform else 0)

        def src(i, payload=False):
            field = (w >> (16+12*i)) & (511 if payload else 1023)
            hi = (ext >> (10-2*i)) & 3
            if payload and field in (256, 257) and not hi:
                return -1-(field & 1)
            if field < 64 and not payload:
                return -1-(field | hi << 6)
            kind = field & ~63
            require(kind in ((64,) if payload else (576, 384)), error)
            return reg((field & 63) | (hi << 6), kind == 384)

        dst = None
        upper = None
        args = ()
        slot = None
        if op in (0x38, 0x68, 0xf5, 0x88):
            require(device_fence or w in (0x38, 0x138, 0x68, 0x96f5, 0x88), error)
            if op == 0x38:
                pending.pop(w >> 8, None)
            else:
                require(not pending, "outstanding memory operation at barrier or stop")
            if op == 0x88:
                require(pc+2 == len(code) and not stack, "early stop or open mask")
        elif op == 0x52:
            require(masked and not pending, "uninitialized mask or pending operation")
            if w == 0x1652:
                # The encoder combines two early exits only at the terminal pop.
                require(stack == [pc, pc] and code[pc+6:] == b"\x88\x00", "wrong double pop target")
                stack.clear()
            elif w == 0xe52:
                if code[pc+6:pc+8] != b"\x00\xc0":
                    require(stack and stack.pop() == pc, "wrong pop target")
            else:
                require(w & 65535 in (0x852, 0x952, 0xa852), error)
                args = (src(0), src(1))
                require(code[pc+6:pc+8] == b"\x20\xc0", "missing conditional jump")
        elif op in (0, 0x20):
            target = pc + int.from_bytes(code[pc+2:pc+6], "little", signed=True)
            require(w & 65535 == 0xc000 | op and not pending and pc-6 in ops, error)
            if op:
                require(ops[pc-6][0] == 0x52 and ops[pc-6][1] != 0xe52
                        and target > pc, error)
                stack.append(target)
            else:
                # A repeat pops on both the taken and fallthrough edge.
                require(target in ops and pc-12 in ops and ops[pc-6][1] == 0xe52
                        and ops[pc-12][0] == 0x20 and ops[pc-12][1] == pc+6, error)
            w = target
        elif op == 0x19:
            # The cache counter only needs exchange. OR is confined to the block vote.
            variable = (255 << 64) | 0x3c000000003f7e00
            kind = w >> 24 & 15
            require((kind == 0 or exchange and kind == 2 or sweep and kind in (2, 9)
                     or inactive_poll and kind == 9)
                    and w & ~(variable | 15 << 24) == 0x805400008119, error)
            dst = reg(((w >> 9) & 63) | ((w >> 54) & 192))
            args = (reg(((w >> 16) & 63) | ((w >> 52) & 192)), reg(w >> 64))
            slot = 0
        elif op in (5, 0x45, 0x15, 0x29, 0x69):
            if op in (0x29, 0x69):
                fmt = (w >> 24) & 3
                require((fmt in (0, 2) or half_shared and fmt == 1)
                        and w & ~0x3c000000003f7e00 == 0x1400008100 | (fmt << 24) | op, error)
                data = reg(((w >> 9) & 63) | ((w >> 54) & 192))
                args = (reg(((w >> 16) & 63) | ((w >> 52) & 192)),)
                slot = 0
            else:
                data = reg(((w >> 10) & 63) | ((w >> 34) & 192))
                addr = reg(((w >> 16) & 15) | ((w >> 32) & 240), bool(w & 1 << 27))
                require(addr % 2 == 0 and addr+1 < (128+uniforms if addr >= 128 else groups*4), error)
                if op == 0x15:
                    kind = w >> 6 & 15
                    require((kind in (0, 2, 3, 7) or (surface and kind == 9)
                             or (private_atomics and kind in (5, 8, 9, 10)))
                            and w & ~0xff03f0000fffc0 == 0xf00085000015, error)
                    source = reg(w >> 48)
                    args = (addr, addr+1, source)
                    if kind == 3:
                        require(source % 2 == 0 and source+1 < groups*4, error)
                        args += (source+1,)
                else:
                    fmt = (w >> 7) & 7
                    # Heightmap reads only the real component of each float2.
                    stride = 1 if heightmap and op == 5 else 0
                    if paired_sum and op == 5:
                        require(fmt == 2 and (w >> 52) & 15 == 3 and data % 2 == 0
                                and data + 1 < groups * 4 and addr == 128, error)
                        upper = data + 1
                    require(fmt <= 2 and (not heightmap or fmt == 2) and
                            w & ~0x03ff48fffc00 == 0x12c00006000000 | (stride << 42) | (fmt << 7) | op
                            | (2 << 52 if upper is not None else 0), error)
                    args = (addr, addr+1, reg(((w >> 20) & 15) | ((w >> 28) & 240)))
                slot = (w >> 30) & 1
            if op in (0x29, 0x45):
                args += (data,)
            else:
                dst = data
        else:
            require(w & 0x100, error)
            dst = reg(((w >> 9) & 63) | ((ext >> 6) & 192))
            if op == 0x62:
                require(not long or w >> 48 & ~0x3000 == 0, error)
                w = (w >> 16) & MASK
            elif op == 0x72:
                require(w & ~0x0c3f7fff == 0, error)
                w = ((w >> 16) & 63) | ((w >> 20) & 192)
                require(w in (0, 1, 2, 48, 49, 50, 52, 80, 81, 82), error)
            elif op == 0x12:
                args = (src(0), src(1), src(2, True), src(3, True))
                w = (w >> 61) & 7
                require(w in (0, 1, 5), error)
            elif op in (0x6f, 0x32):
                args = (src(0),)
                if op == 0x6f:
                    # Register source and immediate lane, with no operand modifiers.
                    variable = (63 << 9) | (63 << 16) | (31 << 28) | (3 << 38) | (15 << 42)
                    require(w & ~variable == 0x0640016f, error)
                    kind, n = (w >> 38) & 3, (w >> 28) & 31
                    require(kind == 0 or n in (16, 8, 4, 2, 1)
                            or (row_scan and kind == 1 and n == 3), error)
                else:
                    # icmp_ballot rD, nueq, rA, 0. Both register extensions
                    # occupy bits 42..45, before the comparison flags.
                    variable = (63 << 9) | (63 << 16) | (15 << 42)
                    require(w & ~variable == 0x1800002400132, error)
            elif op in (0x1e, 0x3a):
                args = (src(0), src(1), src(2))
                require(not w & 1 << 27, error)
            elif op == 0x0a:
                # Only reviewed register-only FP32 forms, gated by workload.
                variable = (63 << 9) | (63 << 16) | (15 << 42)
                require((exp2 and w & ~variable == 0xd240810a)
                        or (rsqrt and w & ~variable == 0x9240810a)
                        or (log2 and w & ~variable == 0xc240810a), error)
                args = (src(0),)
            elif op == 0x3e:
                # G13 bit reversal and population count share the unary opcode.
                variable = (63 << 9) | (63 << 16) | (15 << 42)
                require(w & ~variable in (0x0640013e, 0x0a40013e), error)
                args = (src(0),)
            elif op == 0x2e:
                args = (src(0), src(1)) if w & 1 << 26 else (src(1), src(2))
                w = 2 if w & 1 << 26 else long
            elif op in (0x7e, 0x0e, 0x1a, 0x2a):
                args = (src(0), src(1))
                if op == 0x7e:
                    w = ((w >> 26) & 3) | ((w >> 36) & 12)
                    require(w in (5, 6, 8, 14), error)
                if op == 0x0e:
                    require(not w & (1 << 27) and not long, error)
                    w = ((w >> 39) & 1) | (((w >> 52) & 3) << 1)
                    require(w <= 4, error)
            else:
                raise ValueError(error)
        for busy in pending.values():
            require(not busy.intersection(args) and dst not in busy and upper not in busy, f"missing wait at {pc:#x}")
        if slot is not None:
            busy = pending.setdefault(slot, set())
            if dst is not None:
                busy.add(dst)
            if upper is not None:
                busy.add(upper)
                require(len(busy) <= 16, "more than eight pending pairs")
        ops[pc] = (op, w, dst, args, pc+size)
        pc += size
    require(pc-2 in ops and ops[pc-2][0] == 0x88, "missing stop")
    return ops


def sobel_fetches(x, y):
    """Nine clamped texels, each with three descriptor and four channel loads."""
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            pixel = 32*min(3, max(0, y+dy))+min(31, max(0, x+dx))
            yield from (12, 0, 4)
            yield from range(16*(pixel+1), 16*(pixel+2), 4)


CACHE_ACCESS = Access(shared_bytes=4, warp_repeats=[[93, 93, 0, 0, 2], [0, 0, 93, 93, 2]])


def cache_accesses(block):
    """Signed distance, unsigned index and updated value for each xorshift step."""
    yield "reset"
    yield "fence"
    yield "sync"
    yield "hits", 0
    visits = [(0, 0, 22), (0, 0, 44), (0, 0, 88)] if block == 0 else [
        (17, 18, 77), (8, 9, 59), (17, 9, 97)]
    key = "z" if block == 0 else "w"
    for count, (source, target, total) in enumerate(visits, 1):
        yield key, source*4, None
        yield key, target*4, None
        yield key, target*4, total
        yield "increment"
        yield "hits", count


def sobol_accesses(bits, lane):
    """Exact word transfers for one lane's two private global state records."""
    width = bits//8
    index = lane*3
    gray = index ^ (index >> 1)

    def transfer(buf, offset, value=None):
        for part in range(0, width, 4):
            yield buf, offset+part, None if value is None else (value >> (8*part)) & MASK

    for dim, table in enumerate(execution_cases.sobol_directions(bits)):
        base = (32*dim+lane)*(bits+3)*width
        yield from transfer("z", base, 0)
        yield from transfer("z", base+2*width, 0)
        for j, value in enumerate(table):
            yield from transfer("x", (dim*bits+j)*width)
            yield from transfer("z", base+(3+j)*width, value)
        yield from transfer("z", base+width, 0)
        yield from transfer("z", base, index)
        point = 0
        for j, value in enumerate(table):
            if gray & (1 << j):
                point ^= value
                # The 64-bit implementation reloads directions from its
                # own record and stores an intermediate after every XOR.
                if bits == 64:
                    yield from transfer("z", base+(3+j)*width)
                    yield from transfer("z", base+width, point)
        if bits == 32 and gray:
            yield from transfer("z", base+width, point)


def dynamic_layout(case):
    """Keep independently checked module globals outside the dynamic region."""
    if "logical_grid_x" in case:
        return tensor_gemm.layout(case)
    if case.get("grid_sync") and case in (conjugate.case(conjugate.BLOCK), conjugate.case(conjugate.DEVICE)):
        case = {k: v for k, v in case.items() if k not in ("globals", "check_globals", "grid_sync")}
    elif "grid_sync" in case:
        require(case in (grid_barrier.reduction(), grid_barrier.normalize()), "unreviewed grid binding")
        case = {k: v for k, v in case.items() if k != "grid_sync"}
    if "split_barrier" in case:
        require(case["split_barrier"] == "collective", "unknown split barrier")
        case = {k: v for k, v in case.items() if k != "split_barrier"}
    if "warp_rendezvous" in case:
        require(case["warp_rendezvous"] == "ordered", "unknown warp rendezvous")
        case = {k: v for k, v in case.items() if k != "warp_rendezvous"}
    if "__kir_heap" in case.get("globals", {}):
        device_vectors.heap_image(case["globals"])
        device_vectors.heap_image(case["check_globals"])
        case = {k: v for k, v in case.items() if k not in ("globals", "check_globals")}
    elif "d_CallValue" in case.get("globals", {}):
        require(case == pricing.binomial_case(), "invalid option global")
        case = {k: v for k, v in case.items() if k not in ("globals", "check_globals")}
    elif "globals" in case:
        require(case["globals"] == execution_cases.callback_table(), "unexpected callback table")
        if "check_globals" in case:
            require(case["check_globals"] == {"blockFunction": {"u32": [2, 0]}},
                    "unexpected global output")
        case = {k: v for k, v in case.items() if k not in ("globals", "check_globals")}
    return reference.layout(case)


def arena(case):
    """Independently construct the guarded CLI layout and expected arena."""
    buffers, expected = dynamic_layout(case)
    mem = bytearray()
    ranges = {}
    for i, key in enumerate(sorted(buffers)):
        mem.extend(bytes([0xa5 ^ i]) * (256 + (-len(mem) % 256)))
        start = len(mem)
        mem.extend(buffers[key])
        ranges[key] = (start, len(mem))
        mem.extend(bytes([0x5a ^ i])*256)
    result = mem.copy()
    start, end = ranges["z"]
    result[start:end] = expected
    for key, spec in case.get("check_buffers", {}).items():
        require(key in ranges and key != "z", "invalid additional output")
        start, end = ranges[key]
        payload = reference.pack(spec)
        require(len(payload) == end-start and len(payload) % 4 == 0, "partial additional output")
        result[start:end] = payload
    return mem, ranges, result


def bits(x):
    return int.from_bytes(struct.pack("<f", x), "little")


def floating(x):
    return struct.unpack("<f", x.to_bytes(4, "little"))[0]


def signed(x):
    return x if x < 1 << 31 else x - (1 << 32)


def alu(op, w, a, b=0, c=0, d=0):
    if op == 0x0e:
        return a+(b << w)
    if op == 0x1e:
        return a*b+c
    if op == 0x3e:
        return a.bit_count() if (w >> 26) & 3 == 2 else int(f"{a:032b}"[::-1], 2)
    if op == 0x7e:
        return {5: ~a, 6: a^b, 8: a&b, 14: a|b}[w]
    if op == 0x2e:
        b &= 127
        return (a << b, a >> b, signed(a) >> b)[w]
    if op == 0x12:
        return c if {0: a == b, 1: a < b, 5: signed(a) < signed(b)}[w] else d
    # The reviewed fixtures use small exactly representable finite values.
    if op == 0x2a:
        return bits(floating(a)+floating(b))
    if op == 0x1a:
        return bits(floating(a)*floating(b))
    if op == 0x3a:
        return bits(floating(a)*floating(b)+floating(c))
    raise ValueError(f"unhandled ALU opcode {op:#x}")


def masked_result(op, word, values):
    """Propagate unknown broadcast data until a known predicate discards it."""
    if op == 0x0e:  # Integer addition cannot recover a known value.
        return INACTIVE
    require(op == 0x12 and INACTIVE not in values[:2],
            "inactive broadcast reaches an observable operand")
    return alu(op, word, *values)


def buffer_address(tag, value, ranges, module):
    offset = 0
    if tag == "buf_at":
        require(type(value) is list and len(value) == 2, "invalid interior pointer")
        value, offset = value
        require(type(offset) is int and type(value) is str and value in ranges and
                0 <= offset < ranges[value][1]-ranges[value][0], "invalid interior offset")
    require(type(value) is str and value in ranges, "unknown argument buffer")
    return ranges[value][0] + offset + (module[0] if module else 0)


def bind(row, case, ranges, module=None, cub=None):
    """Reconstruct the direct parameter ABI before applying a synthetic relocation."""
    abi = row["bindings"]
    require(abi["module_arena"] is (cub.indirect if cub else module is not None), "unexpected module arena")
    words, offsets = [], []
    indirect = isinstance(module, (spill.RadixTile, spill.LargeParameters, spill.SobelTile, spill.SobolDraw, newton.Replay, eigen.PartitionArgs, marching.Arguments, conjugate.Replay, dxtc.Replay, tensor_gemm.Arguments))
    params = [] if indirect or cub else case["params"]
    # Two adjacent empty CUB functors occupy one byte apiece, then
    # padding to the next count. Reconstruct the packed word explicitly.
    if (len(params) >= 3 and all(set(p) == {"u8"} for p in params[-3:-1])
            and set(params[-1]) in ({"u32"}, {"u64"})):
        lo, hi = (p["u8"] for p in params[-3:-1])
        require(all(type(b) is int and 0 <= b <= 255 for b in (lo, hi)), "invalid packed byte")
        params = [*params[:-3], {"u32": lo | hi << 8}, params[-1]]
    if row.get("kernel") == "_Z11SobelSharedP6uchar4tssssfy":
        # Five packed 16-bit fields followed by two padding bytes before scale.
        dims = [32, 8, 40, 32, 4]
        require(params[1:6] == [{"u16": n} for n in dims]
                and case["grid"] == [1, 2, 1] and case["block"] == [16, 2, 1]
                and case.get("dynamic_shared") == 160, "invalid shared Sobel tile")
        packed = struct.unpack("<3I", struct.pack("<5H2x", *dims))
        params = [params[0], *({"u32": n} for n in packed), *params[6:]]
    for pos, arg in enumerate(params):
        require(len(arg) == 1, "ambiguous argument")
        kind, value = next(iter(arg.items()))
        if kind == "fields":
            # Reviewed PTX aggregates are .align 8 .b8 arrays. The fields
            # include explicit padding, and only declared pointers relocate.
            if len(words) % 2 and row.get("kernel") != marching.CLASSIFY:
                words.append(0)
            require(isinstance(value, list) and value, "empty parameter aggregate")
            for field in value:
                require(len(field) == 1, "ambiguous aggregate field")
                tag, item = next(iter(field.items()))
                if tag in ("buf", "buf_at"):
                    require(len(words) % 2 == 0, "invalid aggregate pointer")
                    if module is None:
                        offsets.append(4*len(words))
                    item = buffer_address(tag, item, ranges, module)
                    tag = "u64"
                if tag == "u64":
                    require(0 <= item < 1 << 64, "invalid wide field")
                    words.extend([item & MASK, item >> 32])
                else:
                    require(tag in ("u32", "f32"), "unsupported aggregate field")
                    words.append(bits(item) if tag == "f32" else item)
        elif kind in ("buf", "buf_at", "u64"):
            if len(words) % 2:
                words.append(0)
            if kind in ("buf", "buf_at"):
                if module is None:
                    offsets.append(len(words)*4)
                value = buffer_address(kind, value, ranges, module)
            require(0 <= value < 1 << 64, "invalid wide parameter")
            words.extend([value & MASK, value >> 32])
        else:
            require(kind in ("i32", "u32", "f32", "u8"), "unsupported scalar")
            if kind == "i32":
                require(type(value) is int and -(1 << 31) <= value < 1 << 31, "invalid signed scalar")
                value &= MASK
            if kind == "u8":
                # The CUB comparator occupies one byte, followed by padding
                # up to the alignment of the next count argument.
                following = params[pos+1:]
                require(type(value) is int and 0 <= value <= 255 and
                        (not following or len(following) == 1 and set(following[0]) in ({"u32"}, {"u64"})
                         or len(following) == 2 and set(following[0]) == {"fields"}
                         and set(following[1]) in ({"u32"}, {"u64"})),
                        "expected a trailing byte or a byte before an aligned count")
            words.append(bits(value) if kind == "f32" else value)
    if cub:
        words, offsets = cub.words.copy(), cub.offsets
    elif indirect:
        words = module.words.copy()
        offsets = list(range(0, 4*len(words), 8))
    elif module:
        offsets = [len(words)*4, len(words)*4+8]
        words.extend([0, 0, module[1], 0])
    words.extend(case["block"])
    if len(words)+3 == row["u_regs"]:
        words.extend(case["grid"])
    require(len(words) == row["u_regs"] and offsets == abi["relocations"],
            "uniform layout or pointer relocation mismatch")
    require(struct.pack(f"<{len(words)}I", *words).hex() == abi["uniform_hex"],
            "argument bytes disagree with the independent ABI")
    usc = bytes.fromhex(abi["usc_hex"])
    shared = row["sh_b"]
    require(0 <= shared <= 32768 and shared % 256 == 0, "invalid shared allocation")
    require(len(usc) == 23 and int.from_bytes(usc[:8], "little") & 0x3ffffff ==
            (len(words)*2 << 20 | 0x1d) and
            usc[8:12] == bytes([0x4d, 0x91 if shared else 0x90, 0, shared//256]) and
            usc[12:18] == bytes.fromhex("0d0c00000000") and
            usc[18:] == bytes([0x8d, row["reg_grp"], 0, 1, 0x88]), "invalid USC descriptor")
    for off in offsets:
        words[off//4+1] += BASE >> 32
    return words


def output_bytes(ranges, access, active_bytes):
    """Return exact write destinations, including writes that preserve the input bits."""
    masks = access.write_masks
    if masks is None:
        start, end = ranges["z"]
        if active_bytes is not None and not access.atomic:
            end = start + active_bytes
        return set(range(start, end))
    require(not access.atomic and (not (access.read_once or access.in_place) or set(masks) == {"z"})
            and active_bytes is None, "ambiguous output mask")
    require(set(masks) in ({"z"}, {"z", "w"}) and masks.keys() <= ranges.keys(),
            "unknown output buffer")
    required = set()
    for key, mask in masks.items():
        start, end = ranges[key]
        require(isinstance(mask, str) and len(mask) == end-start and "1" in mask
                and set(mask) <= {"0", "1"}, "invalid output mask")
        required.update(start+i for i, bit in enumerate(mask) if bit == "1")
    return required


def atomic_result(kind, old, source, compare=None):
    if kind == 0:
        return (old + source) & MASK
    if kind == 2:
        return source
    if kind == 3 and compare is not None:
        return source if old == compare else old
    if kind == 5:
        return min(old, source, key=signed)
    if kind == 7:
        return max(old, source, key=signed)
    if kind == 8:
        return old & source
    if kind == 9:
        return old | source
    if kind == 10:
        return old ^ source
    raise ValueError("unsupported atomic operation")


def private_atomic_events():
    """Word, opcode and operands in program order for the sole active lane."""
    for iteration in range(50):
        yield 0, 0, 10
        yield 1, 2, 0
        yield 2, 7, 0
        yield 3, 5, 0
        # Both retry loops optimistically compare against zero. A miss
        # returns the old value and the single lane then succeeds once.
        inc = iteration % 18
        yield 4, 3, 1, 0
        if inc:
            yield 4, 3, (inc+1) % 18, inc
        yield 5, 3, 137, 0
        if iteration:
            yield 5, 3, 137-iteration, 138-iteration
        yield 6, 3, 0, MASK
        yield 7, 8, 7
        yield 8, 9, 1
        yield 9, 10, 0


class Publication:
    """Two-block threadFenceReduction protocol. Only the last CTA may merge."""
    def __init__(self, case, ranges, access):
        threads = case["block"][0]
        require(case["grid"] == [2, 1, 1] and case["block"] == [threads, 1, 1]
                and threads in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
                and access.read_once and set(ranges) == {"x", "z"}
                and ranges["z"][1]-ranges["z"][0] == 8
                and access.shared_bytes == case["dynamic_shared"] + 16,
                "unsupported publication layout")
        # Uniform ramp and a possible one-element tail distinguish the contributions.
        n = case["params"][2]["u32"]
        require(n in (4*threads, 4*threads-1) and case["bufs"]["x"] == {"f32_lin": [1, 1, n]},
                "unexpected reduction input")
        self.sums = [sum(range(1, 2*threads+1)), sum(range(2*threads+1, n+1))]
        self.written = set()
        self.fenced = set()
        self.arrivals = []
        self.reads = set()
        self.final = self.reset = False

    def counter(self, cta, lane, op, kind, values):
        require(lane == 0 and not self.reset, "invalid retirement counter access")
        if op == 0x45:
            require(self.final and self.arrivals[-1] == cta and values[3] == 0,
                    "invalid retirement reset")
            self.reset = True
            return 2
        require(kind == 3 and cta in self.fenced and cta not in self.arrivals,
                "retirement before fenced partial")
        new, compare = values[2:]
        require(compare in (0, 1) and new == compare+1, "invalid retirement increment")
        old = len(self.arrivals)
        if compare == old:
            self.arrivals.append(cta)
        return old

    def output(self, cta, lane, op, slot, values):
        if op == 5:
            require(len(self.arrivals) == 2 and self.arrivals[-1] == cta
                    and slot not in self.reads and not self.final, "unpublished partial read")
            self.reads.add(slot)
        elif cta not in self.written:
            require(lane == 0 and slot == cta and values[3] == bits(self.sums[cta]),
                    "incorrect partial store")
            self.written.add(cta)
        else:
            require(lane == slot == 0 and self.arrivals[-1] == cta and self.reads == {0, 1}
                    and not self.final and values[3] == bits(sum(self.sums)), "invalid final store")
            self.final = True


def texture_access(name):
    return Access(image_module="texture_output", in_place=name == texture_cases.IMAGE,
                  loop_repeats=texture_cases.REPEATS[name], write_masks=texture_cases.write_mask(name))


def verify(row, case, access):
    if row.get("kernel") in tensor_gemm.ENTRIES:
        return tensor_gemm.replay(row, case, access)
    result = replay(row, case, access)
    if access.publication or row.get("kernel") in (dxtc.ENTRY, execution_cases.PIPELINE_TILE, execution_cases.CACHE_SEGMENT, print_cases.GROUP_ENTRY, *execution_cases.SOBOL_DRAW.values()):
        alternate = replay(row, case, access, reverse=True)
        require(result == alternate, "order-dependent block trace")
        result["arrival_orders"] = 2
    return result


def jacobi_access(name):
    if name == graphs.FINAL:
        return Access(shared_bytes=8, in_place=True, loop_repeats=[15, 0])
    require(name == graphs.UPDATE, "unknown Jacobi shader")
    return Access(shared_bytes=4160, in_place=True, loop_repeats=[15, 0, 0, 120, 0, 7, 54]+[0]*7)


def conjugate_access(name):
    require(name in conjugate.LABELS.values(), "unknown conjugate gradient kernel")
    # Only the software divide repeats. Grid polling and lock retries
    # must exit immediately in a one-CTA, one-device launch.
    repeats = [0]*(71 if name == conjugate.DEVICE else 27)
    repeats[45 if name == conjugate.DEVICE else 18] = 54
    return Access(shared_bytes=8, loop_repeats=repeats)


def marching_access(name):
    if name == marching.CLASSIFY:
        return Access()
    require(name in (marching.FLAT, marching.SMOOTH), "unknown triangle generator")
    return Access(shared_bytes=32768, loop_repeats=[24]*12+[0]+([2] if name == marching.SMOOTH else []))


def eigen_access(name):
    if name == eigen.MULTI:
        return Access(shared_bytes=10268, loop_repeats=[0]*5+[120, 120]+[0]*4+[5])
    if name == eigen.PARTITION:
        return Access(shared_bytes=8240, half_shared=True,
                      loop_repeats=[0]*5+[96, 96, 0, 2, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
    if name == eigen.SMALL:
        return Access(shared_bytes=10260, loop_repeats=[0]*5+[120]+[0]*4+[5])
    require(name == eigen.ONE, "unknown eigenvalue shader")
    return Access(shared_bytes=2052, in_place=True, loop_repeats=[0]*5+[96, 96, 0, 0, 3])


def xorwow_access():
    return Access(loop_repeats=[5, 4, 0, 0],
                  write_masks={"z": ("1"*36+"0"*4+"1"*8)*2})


def split_tile_events(lane):
    """Two 16-byte copies per producer, then a row/column product per lane."""
    y, x = divmod(lane, 16)
    if x < 4:
        for key, base in (("x", 16), ("y", 1040)):
            for k in range(4):
                off = 64*y + 16*x + 4*k
                yield 1, key, off, False
                yield 1, "shared", base+off, True
    for start in range(0, 16, 4):
        for k in range(start, start+4):
            yield 2, "shared", 16 + 64*y + 4*k, False
        for k in range(start, start+4):
            yield 2, "shared", 1040 + 64*k + 4*x, False
    yield 3, "z", lane*4, True


def replay(row, case, access, reverse=False):
    """Replay the actual shader for the given launch and reviewed access policy."""
    code = bytes.fromhex(row["si_hex"])
    require(len(code) == row["si_b"], "truncated shader")
    heightmap = row.get("kernel") == "_Z21updateHeightmapKernelPfP6float2j"
    ray = access.image_module == "ray"
    convolve = access.image_module == "convolve"
    filter3d = access.image_module == "filter3d"
    bilateral = access.image_module == "bilateral"
    generator = row.get("kernel") == quasirandom.GENERATOR
    inverse = row.get("kernel") == quasirandom.INVERSE
    bodies = next((b for b, entry in nbody.BODIES.items() if row.get("kernel") == entry), None)
    tree = row.get("kernel") == pricing.BINOMIAL
    bound_constants = tree or ray or convolve or filter3d or bilateral or generator or bool(bodies)
    require(bound_constants == ("constants" in case), "unreviewed constant bindings")
    lookups = None
    table = access.image_module == "preintegrate"
    transfer = table or access.image_module == "integrate"
    surface = transfer or filter3d or access.image_module in ("write", "flip", "mipmap")
    row_scan = row.get("kernel") == execution_cases.ROW_SCAN
    column_scan = row.get("kernel") == execution_cases.COLUMN_SCAN
    name = row.get("kernel")
    control = control_cases.Control(name, case) if name in control_cases.REPEATS else None
    callback = name == execution_cases.SOBEL_CALLBACK
    box = name == execution_cases.SHARED_CALLBACK
    vector = device_vectors.Replay(name, case) if name in device_vectors.NAMES else None
    cubes = name in marching.LABELS.values()
    eigen_partition = name == eigen.PARTITION
    compaction = eigen.Compaction(eigen_partition) if name in (eigen.PARTITION, eigen.MULTI) else None
    bisect = name in (eigen.SMALL, eigen.ONE) or compaction is not None
    normalization = name == grid_barrier.NORMALIZE
    cg = name in conjugate.LABELS.values()
    peer = name == conjugate.DEVICE
    cooperative_grid = cg or normalization or name == grid_barrier.REDUCTION
    require(cooperative_grid == ("grid_sync" in case), "unreviewed cooperative grid")
    grid_trace = grid_barrier.Replay(case, normalization) if cooperative_grid and not cg else None
    split_tile = name == execution_cases.SPLIT_TILE
    staged = name == execution_cases.PIPELINE_TILE
    require((split_tile or staged or normalization) == ("split_barrier" in case), "unreviewed split barrier")
    interval = name == newton.ENTRY
    init_rng = name in (monte_carlo.INIT, monte_carlo.SETUP)
    pi = name == monte_carlo.PI
    private = name == "_Z12atomicKernelPi"
    black = name == pricing.BLACK
    price = name == pricing.PRICE
    path32 = name == execution_cases.ASIAN_PATH["f"]
    paths = path32 or name == execution_cases.ASIAN_PATH["d"]
    cache = name == execution_cases.CACHE_SEGMENT
    rendezvous = cooperative.Replay(name, case) if "warp_rendezvous" in case else None
    heap = vector is not None and vector.heap is not None
    require((callback or box or heap or tree or peer) == ("globals" in case)
            and callback == (access.image_module == "sobel_callback")
            and box == (access.image_module == "box_callback") and (box or heap or tree or peer) == ("check_globals" in case),
            "unreviewed static global binding")
    assertion = name == control_cases.ASSERT
    timeout = name == control_cases.WAIT
    ops = decode(code, row["reg_grp"], row["u_regs"], surface=surface or cooperative_grid or assertion or callback or box or bool(vector) or interval,
                 sweep=access.radix_sweep, exchange=cache or bisect, paired_sum=access.paired_sum,
                 half_shared=access.half_shared, exp2=access.denoising or table or bilateral or path32 or price or tree,
                 rsqrt=ray or bodies == 32 or black,
                 heightmap=heightmap, row_scan=row_scan, private_atomics=private, log2=inverse or black, inactive_poll=normalization)
    mem, ranges, expected = arena(case)
    block, grid = case["block"], case["grid"]
    if access.paired_sum:
        require(name == "row_sum" and grid == [1, 1, 1] and block == [256, 1, 1]
                and access == Access(shared_bytes=32, paired_sum=True)
                and case["params"][:3] == [{"buf": k} for k in "xyz"]
                and case["params"][3]["u32"] in (16384, 32768)
                and ranges["x"][1] - ranges["x"][0] == 4 * case["params"][3]["u32"],
                "unexpected paired sum")
        unread_pairs = set(range(*ranges["x"], 8))
    require(len(block) == len(grid) == 3 and all(type(v) is int and v > 0
            for v in (*block, *grid)) and math.prod(block) <= 1024
            and math.prod(grid)*math.prod(block) <= 1048576,
            "unsupported launch geometry")
    fft = None
    if rendezvous:
        require(access == Access(read_once=True, shared_bytes=32768) and row["sh_b"] == 32768
                and not case.get("zero_shared") and not any(op in (0x15, 0x19) for op, *_ in ops.values())
                and sum(op == 0x68 for op, *_ in ops.values()) == 4
                and sum(op == 0 for op, *_ in ops.values()) == 4, "unexpected rendezvous shader")
    if row.get("kernel") in fourier.NAMES:
        name = row["kernel"]
        lengths = {"x": 592 if name == fourier.PRE else 528, "z": 288 if name == fourier.POST else 256}
        if name == fourier.BOTH:
            lengths["y"] = 528
        require(block == [16, 1, 1] and grid == [1, 1, 1] and not row["sh_b"]
                and access == Access(write_masks=fourier.write_mask(name))
                and {k: b-a for k, (a, b) in ranges.items()} == lengths,
                "unexpected FFT layout")
        fft = fourier.BinAccess(name)
    image_ops = None
    if row.get("kernel") in (image_math.POST, image_math.OCEAN):
        require(block == [8, 4, 1] and grid == [1, 1, 1] and set(ranges) == {"x", "z"},
                "unexpected image geometry")
        image_ops = [image_math.accesses(row["kernel"], lane) for lane in range(32)]
        if row["kernel"] == image_math.POST:
            require(access == Access(shared_bytes=240, loop_repeats=image_math.POST_LOOPS)
                    and case["dynamic_shared"] == 240
                    and case["bufs"]["x"].get("texture", {}).get("shape") == [8, 4]
                    and case["params"] == [{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"u32": 10},
                                           {"u32": 1}, {"f32": 0.5}, {"f32": 2}, {"buf": "x"}],
                    "unexpected post-processing parameters")
        else:
            require(access.image_module == "spectrum", "missing spectrum binding")
    if heightmap:
        require(access == Access() and block == [8, 4, 1] and grid == [1, 2, 1]
                and case["params"] == [{"buf": "z"}, {"buf": "x"}, {"u32": 8}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"x": 512, "z": 256},
                "unexpected heightmap layout")
    if row_scan:
        require(grid == [1, 1, 1] and block == [96, 1, 1] and case.get("zero_shared") is True
                and access == Access(shared_bytes=512, read_once=True)
                and case["params"] == [{"buf": "x"}, {"buf": "z"}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"x": 1536, "z": 6144},
                "unexpected row scan layout")
    if column_scan:
        require(grid == [1, 1, 1] and block == [32, 8, 1] and not case.get("zero_shared")
                and access == Access(shared_bytes=1152, in_place=True, loop_repeats=[33])
                and case["params"] == [{"buf": "z"}, {"u32": 32}, {"u32": 1080}]
                and set(ranges) == {"z"} and ranges["z"][1]-ranges["z"][0] == 32*1080*4,
                "unexpected column scan layout")
    zero_down = case.get("inactive_shuffle_down") == "zero"
    lane_op = access.lane_atomic
    isolated = lane_op in ("sc_add", "sc_cas")
    if pi:
        require(case == monte_carlo.pi_case(1) and not row["sh_b"]
                and access == Access(atomic=True, lane_atomic="pi", loop_repeats=[0, 0, 0, 0, 192, 7, 0])
                and not any(op == 0xf5 for op, *_ in ops.values()), "invalid XORWOW control")
        points = monte_carlo.pi_events()
    elif private:
        require(access == Access(atomic=True, lane_atomic="private", loop_repeats=[22, 24, 25, 25, 24])
                and grid == block == [1, 1, 1] and case["params"] == [{"buf": "z"}]
                and case["bufs"] == {"z": {"zeros": 40}} and not row["sh_b"]
                and not any(op in (5, 0x45, 0xf5) for op, *_ in ops.values()), "invalid private atomic launch")
        atomic_events = private_atomic_events()
    elif lane_op is not None:
        require(lane_op in ("max", "cas", "sc_add", "sc_cas") and access.atomic
                and not access.publication and not access.shared_histogram
                and block == [10, 1, 1] and grid == [1, 1, 1] and set(ranges) == {"z"}
                and len(expected[ranges["z"][0]:ranges["z"][1]]) == 40,
                "unsupported per-lane atomic launch")
    if access.shared_histogram:
        require(access.read_once and not access.publication and grid == [1, 1, 1]
                and block == [192, 1, 1] and access.shared_bytes == 6144, "invalid histogram launch")
    if access.byte_shared:
        require(not (access.publication or access.shared_histogram or (case.get("zero_shared") and not box))
                and access.shared_bytes, "invalid byte-addressed tile")
    if access.denoising:
        require(row["kernel"] in denoise.LIMITS, "unreviewed denoiser")
        samples, exponentials, loops = denoise.LIMITS[row["kernel"]]
        shared_filter = row["kernel"] in (denoise.TILE, denoise.TILE_DIAG)
        require(access == Access(denoising=True, shared_bytes=256 if shared_filter else 0, loop_repeats=loops)
                and block == [8, 8, 1] and grid == [1, 1, 1] and not case.get("dynamic_shared")
                and set(ranges) == {"x", "z"} and ranges["z"][1]-ranges["z"][0] == 256
                and case["bufs"]["x"].get("texture", {}).get("shape") == [8, 8],
                "invalid denoising launch")
    refinement = None
    if row.get("kernel") in MANDEL_REFINE.values():
        precision = next(k for k, v in MANDEL_REFINE.items() if v == row["kernel"])
        require(access == refinement_access(precision) and grid == [1, 1, 1] and block == [8, 4, 1]
                and not case.get("dynamic_shared") and not row["sh_b"] and set(ranges) == {"z"}
                and ranges["z"][1]-ranges["z"][0] == 128 and case["params"][-5] == {"u32": 31}
                and case["params"][:4] == [{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"u32": 40}],
                "invalid Mandelbrot refinement")
        refinement = Refinement()
    packed_tile = dct.PackedTile() if access.half_shared and not eigen_partition else None
    if packed_tile:
        require(access == Access(in_place=True, byte_shared=True, half_shared=True, shared_bytes=2688)
                and row["kernel"] in (dct.SHORT_FORWARD, dct.SHORT_INVERSE)
                and block == [8, 4, 4] and grid == [1, 1, 1] and not case.get("dynamic_shared")
                and set(ranges) == {"z"} and ranges["z"][1]-ranges["z"][0] == 2048,
                "unsupported packed DCT tile")
    module = None
    pixels = None
    base = 256 if access.publication else 0
    log = None
    groups = name == print_cases.GROUP_ENTRY
    require(groups == (access.print_case == "groups"), "unreviewed group log")
    if groups:
        require(access == Access(print_case="groups", shared_bytes=128, loop_repeats=[4])
                and row["sh_b"] == 32768 and not any(op in (0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid group shader")
        log = print_cases.GroupLog(case, row.get("printf"), reverse)
        base = log.dynamic
    elif access.print_case:
        require(access == Access(print_case=access.print_case) and row["sh_b"] == 0,
                "invalid printf policy")
        log = print_cases.PrintLog(access.print_case, case, row.get("printf"))
        base = log.dynamic
    if bodies:
        require(case == nbody.case(bodies) and row["sh_b"] == 32768
                and access == Access(shared_bytes=bodies, loop_repeats=nbody.repeats(bodies))
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid two-body integration")
        constants = (struct.pack("<f", 1.) if bodies == 32 else struct.pack("<8xd", 1.))
        constant_reads = Counter((lane, slot) for lane in (0, 1)
                                 for slot in ((0,) if bodies == 32 else (8, 12)))
        distances = [iter((1., 4.)), iter((4., 1.))]
    if generator or inverse:
        require(not row["sh_b"] and not any(op in (0x15, 0x19, 0x68, 0x29, 0x69, 0xf5, 0x32, 0x6f)
                for op, *_ in ops.values()), "invalid quasirandom shader")
    if inverse:
        require(case == quasirandom.inverse_case()
                and access == Access(read_once=True, loop_repeats=[24, 0, 0, 0, 0]), "invalid inverse CND case")
    if generator:
        require(case == quasirandom.generate_case() and access == Access(loop_repeats=[0]),
                "invalid Niederreiter control")
        constants = reference.pack(case["constants"]["c_Table"])
        seed = case["params"][1]["u32"]
        constant_reads = Counter((lane, 124*(lane//32)+4*bit)
                                 for lane in range(96) for bit in range(31)
                                 if (seed+lane%32) >> bit & 1)
    if convolve:
        require(access == Access(image_module="convolve", shared_bytes=access.shared_bytes)
                and set(ranges) == {"x", "z"}, "invalid convolution buffers")
        conv = convolution.Pass(row["kernel"], case, access.shared_bytes)
        constants = reference.pack(case["constants"]["c_Kernel"])
    elif ray:
        kernel = row["kernel"]
        samples = volume.sample_counts(kernel)
        layers = kernel in (volume.PRE, volume.OFF)
        require(access == Access(image_module="ray", loop_repeats=[24]*5+[53 if kernel == volume.REGULAR else 0])
                and grid == [1, 1, 1] and block == [8, 4, 1] and not row["sh_b"]
                and set(ranges) == ({"x", "y", "z"} if kernel == volume.RENDER else {"x", "y", "z", "t"})
                and ranges["z"][1]-ranges["z"][0] == 128
                and case["constants"] == {"c_invViewMatrix": {"f32": volume.CAMERA}},
                "invalid ray casting launch")
        constants = reference.pack(case["constants"]["c_invViewMatrix"])
        constant_reads = Counter((lane, j*4) for lane in range(32) for j in range(12))
        traffic = Counter()
    elif bilateral:
        require(row["kernel"] == denoise.BILATERAL and not row["sh_b"]
                and access == Access(image_module="bilateral", loop_repeats=denoise.BILATERAL_LOOPS)
                and block == [8, 4, 1] and grid == [1, 1, 1] and set(ranges) == {"x", "z"}
                and case["bufs"]["x"].get("texture", {}).get("shape") == [8, 4]
                and case["params"] == [{"buf": "z"}, {"u32": 8}, {"u32": 4},
                                       {"f32": 0.5}, {"u32": 1}, {"buf": "x"}]
                and case["constants"] == {"cGaussian": {"f32": denoise.GAUSSIAN}},
                "invalid bilateral launch")
        constants = reference.pack(case["constants"]["cGaussian"])
        # Each lane loads all three spatial weights once for each axis.
        constant_reads = Counter({(lane, slot): 2 for lane in range(32) for slot in (0, 4, 8)})
    elif filter3d:
        taps = [v for tap in volume.TAPS for v in tap]
        require(row["kernel"] == volume.FILTER and access == Access(image_module="filter3d", loop_repeats=[1, 2])
                and grid == [1, 1, 1] and block == [4, 4, 2] and not row["sh_b"]
                and set(ranges) == {"x", "z"} and case["bufs"]["z"].get("surface", {}).get("shape") == block
                and case["bufs"]["x"].get("texture", {}).get("shape") == block
                and case["params"][0] == {"u32": len(volume.TAPS)}
                and case["constants"] == {"c_filterData": {"f32": taps+[0]*(500-len(taps))}}
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9],
                "invalid volume filter launch")
        constants = reference.pack(case["constants"]["c_filterData"])
        # One float4 read per tap followed by a scalar reload of its weight.
        constant_reads = Counter({(lane, j*4): 2 if j % 4 == 3 else 1
                                  for lane in range(32) for j in range(len(taps))})
    elif transfer:
        shape = [64, 4, 1] if table else [80]
        require(row["kernel"] == (volume.PREINTEGRATE if table else volume.INTEGRATE)
                and access == Access(image_module=access.image_module,
                                     loop_repeats=[24, 24, 24] if table else [24, 3])
                and grid == [1, 1, 1] and block == ([4, 4, 1] if table else [5, 1, 1])
                and not row["sh_b"] and set(ranges) == ({"x", "y", "z"} if table else {"x", "z"})
                and case["bufs"]["z"].get("surface", {}).get("shape") == shape
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9],
                "invalid volume transfer launch")
        base = 0
    elif access.image_module in ("mipmap", "bindless"):
        require(access == Access(image_module=access.image_module, loop_repeats=[24, 24])
                and not row["sh_b"], "invalid bindless policy")
        if surface:
            require(row["kernel"] == bindless.MIPMAP and case == bindless.mipmap()
                    and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9],
                    "unexpected mipmap surface or fault path")
        else:
            require(row["kernel"] == bindless.RENDER and case == bindless.render()
                    and case["bufs"]["t"]["texture"]["rgba_u32"][:2] == [ranges["a"][0], 0],
                    "wrong guarded mipmap handle")
        lookups = [bindless.accesses(i, surface) for i in range(32)]
        base = 0
    elif box:
        require(grid == block == [1, 1, 1] and row["sh_b"] == 32768
                and case["dynamic_shared"] == 36 and case.get("zero_shared") is True
                and access == Access(image_module="box_callback", shared_bytes=36, byte_shared=True,
                                     loop_repeats=[8, 2, 2, 0, 0])
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9]*12
                and not any(op in (0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "unexpected shared callback dispatch")
        module = spill.SobelTile(row["bindings"], case, ranges, len(mem))
        base = module.base
    elif access.image_module == "sobel_callback":
        require(callback and grid == [4, 1, 1] and block == [32, 1, 1]
                and access == Access(image_module="sobel_callback", loop_repeats=[0, 0])
                and not row["sh_b"] and not case["dynamic_shared"]
                and case["params"] == [{"buf": "z"}, {"u32": 32}, {"u32": 32}, {"u32": 4},
                                       {"f32": 0.5}, {"u32": 0}, {"u64": 3}, {"buf": "x"}]
                and set(ranges) == {"x", "z"} and ranges["z"][1]-ranges["z"][0] == 128
                and case["bufs"]["x"]["texture"]["shape"] == [32, 4]
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9]*3,
                "unexpected callback dispatch")
        base = 256
        # The first two globals are 64-bit slots. Each lane loads precisely
        # the two halves of the first function ID in blockFunction_table.
        callback_words = {(y, x, off) for x in range(32) for y in range(4) for off in (16, 20)}
        fetches = [[sobel_fetches(x, y) for x in range(32)] for y in range(4)]
    elif access.image_module == "wave":
        require(row["kernel"] == image_math.WAVE and grid == [1, 1, 1] and block == [32, 1, 1]
                and access == Access(image_module="wave", loop_repeats=[0, 31, 24, 0, 24, 0, 0])
                and not row["sh_b"] and not case["dynamic_shared"]
                and case["params"] == [{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"f32": 0.5}]
                and set(ranges) == {"z"} and ranges["z"][1]-ranges["z"][0] == 128,
                "unexpected wave geometry or phase")
        base = 256
    elif access.image_module == "spectrum":
        require(row["kernel"] == image_math.OCEAN and not row["sh_b"]
                and access == Access(image_module="spectrum", loop_repeats=image_math.OCEAN_LOOPS)
                and case["params"] == [{"buf": "x"}, {"buf": "z"}, {"u32": 9}, {"u32": 8},
                                       {"u32": 4}, {"f32": 1/64}, {"f32": 32}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"x": 360, "z": 256},
                "unexpected spectrum parameters")
        # No accesses to the static reduction table or local scratch on this path.
        base = 256
    elif access.image_module == "nvsci":
        require(row["kernel"] == video_cases.ROTATE and grid == [1, 1, 1]
                and access == Access(image_module="nvsci", loop_repeats=[0]*4+[24, 24])
                and not row["sh_b"] and block == [8, 4, 1] and set(ranges) == {"x", "z"}
                and case["params"] == [{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"f32": 0.25}, {"buf": "x"}]
                and case["bufs"]["x"].get("texture", {}).get("shape") == [8, 4],
                "unexpected RGBA rotation")
        base = 256
    elif access.image_module == "texture_output":
        name = row["kernel"]
        require(name in texture_cases.REPEATS and access == texture_access(name)
                and grid == [1, 1, 1] and block == [8, 4, 1] and not row["sh_b"]
                and set(ranges) == {"z"}, "invalid texture output launch")
        pixels = texture_cases.PixelAccess(name, case)
        # The static argument reduction table lives below the dynamic
        # arena. The reviewed phases never touch the table or private memory.
        base = 256
    elif access.image_module:
        require(access.image_module in ("rotate", "write", "flip")
                and access == Access(image_module=access.image_module)
                and grid == [1, 1, 1] and block == [4, 2, 1] and not row["sh_b"],
                "unsupported image module")
        # Rotation and surfaceWrite modules contain the argument reduction
        # table. No accesses to that static page or to private storage are allowed.
        base = 0 if access.image_module == "flip" else 256
        if surface:
            width = 4 if not base else 16
            require(case["bufs"]["z"].get("surface", {}).get("shape") == [width, 2]
                    and set(ranges) == ({"x", "z"} if base else {"z"}),
                    "unexpected surface descriptor")
            faults = [w for op, w, *_ in ops.values() if op == 0x15]
            require(len(faults) == (1 if base else 2) and all(w >> 6 & 15 == 9 for w in faults),
                    "missing surface fault path")
    digits = None
    if access.digit_histogram:
        require(access == Access(digit_histogram=True, read_once=True, shared_bytes=4096,
                                 loop_repeats=access.loop_repeats) and access.loop_repeats,
                "invalid digit histogram policy")
        digits = spill.RadixBins(case, ranges)
    coefficients = None
    inplace_width = 4
    grayscale = row.get("kernel") == video_cases.GRAYSCALE
    if grayscale:
        require(access == Access(in_place=True, loop_repeats=[1]) and block == [32, 1, 1]
                and grid == [1, 1, 1] and not row["sh_b"] and set(ranges) == {"z"}
                and case["params"] == [{"buf": "z"}, {"u64": 8}, {"u64": 8}]
                and ranges["z"][1]-ranges["z"][0] == 256, "invalid grayscale launch")
    if access.dct_tile:
        coefficients = dct.Coefficients(row["kernel"])
        quant = coefficients.quantize
        require(access == Access(dct_tile=True, in_place=quant, shared_bytes=0 if quant else 512)
                and block == [8, 8, 1] and grid == [1, 1, 1] and not case.get("dynamic_shared")
                and row["sh_b"] == (512 if quant else 32768), "unsupported DCT launch")
        inplace_width = 2 if row["kernel"] == dct.SHORT else 4
        require(set(ranges) == ({"z"} if quant else {"x", "z"})
                and ranges["z"][1]-ranges["z"][0] == 64*inplace_width,
                "invalid DCT output tile")
    sobol = None
    if name in execution_cases.SOBOL_INIT.values():
        sobol_bits = 32 if name == execution_cases.SOBOL_INIT[32] else 64
        require(grid == [1, 1, 1] and block == [32, 1, 1] and not row["sh_b"]
                and access == Access(loop_repeats=[31] if sobol_bits == 32 else [31, 3, 3])
                and case["params"] == [{"buf": "z"}, {"buf": "x"}, {"u32": 95}]
                and set(ranges) == {"x", "z"} and ranges["x"][1]-ranges["x"][0] == sobol_bits*sobol_bits//4
                and ranges["z"][1]-ranges["z"][0] == 8*sobol_bits*(sobol_bits+3), "unexpected Sobol launch")
        sobol = [sobol_accesses(sobol_bits, i) for i in range(32)]
    if vector:
        require(grid == block == [1, 1, 1] and not case["dynamic_shared"] and not case.get("zero_shared")
                and row["sh_b"] == (32768 if vector.shared_bytes else 0)
                and access == Access(shared_bytes=vector.shared_bytes, loop_repeats=vector.loops)
                and not any(op in (0x32, 0x6f) for op, *_ in ops.values())
                and sum(op == 0 for op, *_ in ops.values()) == len(vector.loops or []),
                "unexpected device vector launch")
        base = vector.base
    if control:
        require(access == Access(loop_repeats=control_cases.REPEATS[name]) and not row["sh_b"]
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == ([9] if assertion else [])
                and not any(op in (0x68, 0x19, 0x29, 0x69, 0x32, 0x6f) for op, *_ in ops.values())
                and (not assertion or not any(op == 0 for op, *_ in ops.values())),
                "unexpected control shader")
        base = 256 if assertion else 0
    if interval:
        require(module is None and not row["sh_b"] and access == Access(loop_repeats=[0]*69+[1])
                and [w >> 6 & 15 for op, w, *_ in ops.values() if op == 0x15] == [9, 9],
                "unexpected Newton shader")
        module = newton.Replay(row["bindings"], case, ranges, len(mem))
    if init_rng:
        require(case == monte_carlo.init_case() and not row["sh_b"] and access == xorwow_access()
                and not any(op in (0x15, 0x19, 0x68, 0xf5, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid XORWOW initialization")
        rng_events = [monte_carlo.init_events(i) for i in range(2)]
        base = 102400
    if pi:
        # Only the referenced matrix occupies the static prefix. Sequence
        # zero must never read that prefix or any indirect parameters.
        base = 102400
    if staged:
        require(grid == [1, 1, 1] and block == [16, 18, 1] and row["sh_b"] == 32768
                and set(case) == {"params", "bufs", "check", "grid", "block", "split_barrier"}
                and case["params"] == [{"buf": k} for k in "zxy"] + [{"u32": 16}]*2
                and set(ranges) == set("xyz") and all(b-a == 1024 for a, b in ranges.values())
                and access == Access(shared_bytes=8264, read_once=True, warp_repeats=pipeline.REPEATS)
                and [w >> 24 & 15 for op, w, *_ in ops.values() if op == 0x19] == [0, 0],
                "invalid partitioned pipeline")
        staged = pipeline.Replay(case, reverse)
    if split_tile:
        require(grid == [1, 1, 1] and block == [16, 16, 1] and row["sh_b"] == 32768
                and set(case) == {"params", "bufs", "check", "grid", "block", "split_barrier"}
                and case["params"] == [{"buf": k} for k in "zxy"] + [{"u32": 16}]*2
                and set(ranges) == set("xyz") and all(b-a == 1024 for a, b in ranges.values())
                and access == Access(shared_bytes=2064, read_once=True, loop_repeats=[0]*9)
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid split tile")
        transfers = [split_tile_events(lane) for lane in range(256)]
    if (cooperative_grid or bodies or generator or init_rng or staged or split_tile or pi or private or isolated or vector or access.publication or (access.image_module and not box) or log or digits or coefficients
            or (control and name != control_cases.READY)):
        # Direct parameters, no private frames. The 12 bytes before the
        # constant segment hold the SC token, fault word and lock.
        module = (base, (base + len(mem) + 12 + 255) & ~255)
    if tree:
        require(module is None and access == Access(shared_bytes=516, loop_repeats=[127])
                and row["sh_b"] == 32768 and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid binomial shader")
        binomial = pricing.Binomial(case)
        base = 4096
        module = (base, (base+len(mem)+12+255) & ~255)
    if cg:
        require(case == conjugate.case(name) and access == conjugate_access(name)
                and row["sh_b"] == 32768 and not any(op == 0x19 for op, *_ in ops.values()),
                "invalid conjugate gradient launch")
        grid_trace = conjugate.Replay(peer, len(mem))
        if peer:
            base = grid_trace.base
            grid_trace.arguments(row["bindings"], ranges)
            module = grid_trace
    compressor = None
    if name == dxtc.ENTRY:
        require(case == dxtc.case() and access == Access(shared_bytes=2048, warp_repeats=dxtc.REPEATS)
                and module is None and base == 0 and row["sh_b"] == 32768
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid DXT1 launch")
        compressor = module = dxtc.Replay(row["bindings"], ranges, len(mem))
    solver = None
    if name in (graphs.UPDATE, graphs.FINAL):
        require(module is None and base == 0 and access == jacobi_access(name) and row["sh_b"] == 32768
                and not any(op == 0x19 for op, *_ in ops.values()), "invalid Jacobi shader")
        module = (0, (len(mem)+12+255) & ~255)
        solver = graphs.Replay(name, case, module[1])
    if price:
        require(grid == [1, 1, 1] and row["sh_b"] == 32768
                and all(case.get(k) == v for k, v in pricing.price_case().items())
                and access == Access(shared_bytes=2048, warp_repeats=pricing.REPEATS)
                and not any(op in (0x15, 0x19, 0x6f, 0x32) for op, *_ in ops.values()),
                "invalid option pricing control")
        prices = [pricing.price_events(i) for i in range(256)]
    if paths:
        size = 4 if path32 else 8
        loops = [24, 24, 0, 0, 24, 0, 0] if path32 else [55, 108, 110, 2, 0]
        require(grid == [1, 1, 1] and block == [2, 1, 1] and not row["sh_b"]
                and access == Access(loop_repeats=loops)
                and case["params"] == [{"buf": "z"}, {"buf": "rng"}, {"buf": "option"}, {"u32": 2}, {"u32": 3}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"option": 80, "rng": 96, "z": 6*size}
                and all(not any(mem[a:b]) for a, b in ranges.values()), "invalid Asian path inputs")
        path_trace = [pricing.path_events(size, lane) for lane in range(2)]
    lane_events = [nbody.events(bodies, i) for i in range(2)] if bodies else None
    if cubes:
        require(case == marching.case(name) and module is None and base == 0
                and access == marching_access(name) and row["sh_b"] == access.shared_bytes
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "unreviewed marching cubes control")
        voxel_events = [marching.events(name, lane) for lane in range(block[0])]
        if name != marching.CLASSIFY:
            module = marching.Arguments(name, row["bindings"], ranges, len(mem))
    elif compaction:
        require(case == (eigen.partition() if eigen_partition else eigen.multi()) and row["sh_b"] == 32768
                and access == eigen_access(name) and module is None
                and not any(op in (0x15, 0x32, 0x6f) for op, *_ in ops.values()), "invalid compaction control")
        if eigen_partition:
            module = eigen.PartitionArgs(row["bindings"], ranges, len(mem))
    elif bisect:
        require(case == (eigen.small() if name == eigen.SMALL else eigen.one())
                and row["sh_b"] == 32768 and access == eigen_access(name)
                and not any(op in (0x15, 0x32, 0x6f) for op, *_ in ops.values()),
                "invalid bisection control")
        lane_events = ([eigen.small_events()] if name == eigen.SMALL else [eigen.one_events(i) for i in range(2)])
    elif name in execution_cases.ASIAN_VALUE.values():
        size = 4 if name == execution_cases.ASIAN_VALUE["f"] else 8
        require(grid == [1, 1, 1] and block == [8, 1, 1] and not case.get("zero_shared")
                and case["dynamic_shared"] == 8*size and row["sh_b"] == 32768
                and access == Access(shared_bytes=8*size, loop_repeats=[0, 24 if size == 4 else 54, 0, 0, 0, 0, 2])
                and case["params"] == [{"buf": "z"}, {"buf": "prices"}, {"buf": "option"}, {"u32": 8}, {"u32": 5}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"z": size, "prices": 40*size, "option": 10*size+4}
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "unexpected Asian payoff shader")
        lane_events = [pricing.payoff_events(size, i) for i in range(8)]
    elif name in monte_carlo.ESTIMATORS.values():
        precision = 32 if name == monte_carlo.ESTIMATORS[32] else 64
        require(case == monte_carlo.estimate_case(precision) and row["sh_b"] == 32768
                and access == Access(shared_bytes=32, loop_repeats=[2, 2])
                and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "unexpected XORWOW estimator shader")
        lane_events = [monte_carlo.estimate_events(precision, i) for i in range(8)]
    draw = None
    if name in execution_cases.SOBOL_DRAW.values():
        bits_per_state = 32 if name == execution_cases.SOBOL_DRAW[32] else 64
        copies = bits_per_state+2
        require(module is None and access == Access(shared_bytes=32, read_once=True,
                                                    loop_repeats=[copies, copies, 2, 2])
                and row["sh_b"] == 32768 and not any(op in (0x15, 0x19, 0x32, 0x6f) for op, *_ in ops.values()),
                "unexpected Sobol estimator shader")
        draw = module = spill.SobolDraw(row["bindings"], case, ranges, len(mem), bits_per_state)
    if "inactive_shuffle_down" in case:
        require(zero_down and access.masked_reduction, "invalid shuffle policy")
    if access.masked_reduction:
        require(access.read_once and access.shared_bytes > 0 and
                math.prod(block) in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                "unsupported masked reduction")
    elif math.prod(block) % 32 and not (box or vector or cache or draw or lane_events or compaction or cubes):
        forbidden = {0x6f, 0x32, 0x68, 0x29, 0x69, 0x19}
        if not lane_op:
            if not timeout:
                forbidden.add(0xf5)
            if not (surface or log or interval):
                forbidden.add(0x15)
        require(all(op not in forbidden
                    for op, *_ in ops.values()), "partial group requires lane-independent code")
    tile = None
    if access.radix_frame:
        require(not case.get("zero_shared") and row["sh_b"] == 32768, "invalid radix policy")
        if access.radix_sweep:
            tile = module = spill.SweepTile(row["bindings"], case, ranges, len(mem), access.radix_frame)
        else:
            require(access == Access(radix_frame=access.radix_frame), "invalid sort policy")
            tile = module = spill.RadixTile(row["bindings"], case, ranges, len(mem), access.radix_frame)
            require(sum(op == 0 for op, *_ in ops.values()) == 1, "unexpected radix loop count")
        for op, w, _, args, _ in ops.values():
            if op in (5, 0x45):
                require(args[:2] == (4, 5) or (args[:3] == (8, 9, 3) and (w >> 7) & 7 == 2),
                        "unexpected radix address registers")
            if access.radix_sweep:
                require(op not in (0x69, 0x29), "unexpected on-chip sweep transfer")
            else:
                require(op not in (0x15, 0x19, 0x69, 0x29), "invalid radix memory operation")
    large = None
    if access.param_words:
        require(module is None and access == Access(param_words=access.param_words,
                loop_repeats=[31, 217] if access.param_words == 1024 else [249])
                and not row["sh_b"], "invalid large parameter policy")
        large = module = spill.LargeParameters(row["bindings"], case, ranges, len(mem), access.param_words)
    cub = None
    if access.cub_layout:
        blocks = 2 if access.cub_layout.startswith("merge") else 1
        require(module is None and grid == [blocks, 1, 1], "invalid CUB launch")
        cub = spill.CubArguments(access.cub_layout, row["bindings"], case, ranges, len(mem))
    uniforms = bind(row, case, ranges, module, cub)
    publication = Publication(case, ranges, access) if access.publication else None
    shared_bytes = access.shared_bytes
    require(case.get("dynamic_shared", 0) <= shared_bytes <= row["sh_b"],
            "undersized shared allocation")
    require(not (access.in_place and access.atomic), "ambiguous output policy")
    zero_shared = case.get("zero_shared", False)
    require(type(zero_shared) is bool and (not zero_shared or
            (shared_bytes > 0 and shared_bytes % 4 == 0)), "invalid zero_shared")
    counts = Counter()
    touched = set()
    owners = {}
    loaded = set()
    if access.read_once:
        require(not access.in_place and not access.atomic and
                access.active_bytes is None and access.active_words is None,
                "read-once checks require separate full buffers")
    require(access.active_words is None or access.active_bytes is None, "ambiguous active extent")
    active_bytes = access.active_bytes if access.active_words is None else access.active_words*4
    if active_bytes is not None:
        limits = [end-start for key, (start, end) in ranges.items() if not access.atomic or key != "z"]
        require(limits and 0 < active_bytes <= min(limits), "invalid active extent for global access")
    if access.single_tile_scan:
        require(access == Access(shared_bytes=7696, single_tile_scan=True)
                and block == [128, 1, 1] and grid == [1, 1, 1]
                and set(ranges) == {"x", "z", "state"} and case["params"][3] == {"u32": 0}
                and ranges["x"][1]-ranges["x"][0] == ranges["z"][1]-ranges["z"][0] == 1509*4,
                "invalid single-tile scan")
    checks = case.get("check_buffers", {})
    flow = row.get("kernel") in (optical.DERIVATIVES, optical.JACOBI)
    jacobi = row.get("kernel") == optical.JACOBI
    flow_reads = Counter()
    sweep = None
    columns = None
    if row.get("kernel") in recursive_filter.COEFFICIENTS:
        coeff = recursive_filter.COEFFICIENTS[row["kernel"]]
        require(grid == [1, 1, 1] and block == [32, 1, 1] and not row["sh_b"]
                and access == Access(loop_repeats=recursive_filter.REPEATS)
                and case["params"] == [{"buf": "x"}, {"buf": "z"}, {"u32": 32}, {"u32": 5},
                                       *({"f32": v} for v in coeff)]
                and {k: b-a for k, (a, b) in ranges.items()} == {"x": 640, "z": 640},
                "invalid recursive filter launch")
        columns = recursive_filter.Columns()
    network = None
    buckets = None
    partition = row.get("kernel") == warp_buckets.PARTITION
    if partition or row.get("kernel") in warp_buckets.NAMES:
        buckets = warp_buckets.Partition(case) if partition else warp_buckets.Groups(row["kernel"])
        outputs = buckets.outputs
        require(access == Access(atomic=partition, loop_repeats=[0]) and block == [32, 1, 1] and grid == [1, 1, 1]
                and not row["sh_b"] and not case.get("dynamic_shared")
                and set(checks) == outputs-{"z"} and set(ranges) == outputs | (
                    {"x", "y"} if row["kernel"] == warp_buckets.MAX else {"x"}),
                "invalid grouped atomic launch")
        required = {i for key in outputs for i in range(*ranges[key])}
    elif row.get("kernel") == bitonic.GLOBAL:
        require(grid == [1, 1, 1] and block == [32, 1, 1] and not row["sh_b"]
                and access == Access(loop_repeats=[0, 21, 15, 5, 0]), "invalid bitonic launch")
        network = bitonic.Network(case)
        outputs = {"z", "w"}
        required = {ranges["z" if i < 47 else "w"][0]+4*(i if i < 47 else i-47)+b
                    for i in network.writes for b in range(4)}
    elif access.radix_sweep:
        require(access == Access(radix_sweep=True, shared_bytes=31744, radix_frame=access.radix_frame,
                                 loop_repeats=[0, 1, 0, 0, 0, 0]),
                "invalid radix sweep policy")
        sweep = spill.RadixSweep(case, ranges)
        require(sweep.paired == (tile is None), "invalid sweep tile policy")
        outputs = sweep.outputs
        required = {i for key in outputs for i in range(*ranges[key])}
    elif flow:
        outputs = {"z", "w"} if jacobi else {"z", "gy", "dt"}
        inputs = {"u", "v", "dx", "dy", "dt"} if jacobi else {"x", "y"}
        require(grid == [1, 1, 1] and block == ([32, 6, 1] if jacobi else [8, 4, 1])
                and access == Access(shared_bytes=2176 if jacobi else 0)
                and set(checks) == outputs-{"z"} and set(ranges) == inputs | outputs
                and not case.get("dynamic_shared")
                and all(ranges[k][1]-ranges[k][0] == math.prod(block)*4 for k in outputs),
                "invalid optical flow launch")
        required = {i for key in outputs for i in range(*ranges[key])}
    elif cache:
        require(grid == [2, 1, 1] and block == [1, 1, 1] and access == CACHE_ACCESS
                and row["sh_b"] == 32768 and not case["dynamic_shared"] and not zero_shared
                and case["params"] == [{"buf": "z"}, {"u32": 17}, {"buf": "w"}, {"u32": 19}, {"u32": 3}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"w": 76, "z": 68} and set(checks) == {"w"}
                and not any(op in (0x32, 0x6f, 0x15, 0x29) for op, *_ in ops.values()),
                "unexpected cache segment launch")
        outputs = {"z", "w"}
        required = {ranges[key][0]+4*index+i for key, index in (("z", 0), ("w", 9), ("w", 18))
                    for i in range(4)}
    elif vector:
        outputs = set() if name in (device_vectors.PUSH, device_vectors.DELETE) else {"z"}
        required = set(range(*ranges["z"])) if outputs else set()
    elif control:
        outputs = {"w", "z"} if timeout else set()
        required = {ranges["w"][0], *range(*ranges["z"])} if timeout else set()
    elif interval:
        outputs = {"a", "z"}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif pi:
        outputs = {"a", "b", "z"}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif bisect:
        outputs = {"z", *checks}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif normalization:
        require(access == Access(shared_bytes=272, loop_repeats=grid_barrier.REPEATS)
                and row["sh_b"] == 32768 and sum(op == 0x68 for op, *_ in ops.values()) == 7
                and [w >> 24 & 15 for op, w, *_ in ops.values() if op == 0x19] == [9, 9],
                "invalid normalization shader")
        outputs = {"a", "z", "sync"}
        required = {i for key in ("a", "z") for i in range(*ranges[key])}
        required.update(range(ranges["sync"][0]+4, ranges["sync"][1]))
    elif cg:
        outputs = {"z", *checks}
        required = {i for k in outputs if k != "sync" for i in range(*ranges[k])}
        required.update(range(ranges["sync"][0]+4, ranges["sync"][1]))
    elif grid_trace:
        require(access == Access(shared_bytes=256, loop_repeats=[1, 0, 0, 0, 0])
                and row["sh_b"] == 32768 and not any(op == 0x19 for op, *_ in ops.values()),
                "invalid grid reduction shader")
        outputs = {"z", "sync"}
        required = set(range(*ranges["z"])) | set(range(ranges["sync"][0]+4, ranges["sync"][1]))
    elif tree:
        required = set()  # The only write is to d_CallValue in module storage.
    elif black:
        require(row["fp"] == "strict-exp2" and case == pricing.black_case() and access == Access(loop_repeats=[24]*10) and not row["sh_b"]
                and not any(op in (0x15, 0x19, 0x29, 0x69, 0x32, 0x6f, 0x68, 0xf5) for op, *_ in ops.values()),
                "invalid Black-Scholes shader")
        options = pricing.black_events()
        outputs = {"z", "p"}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif solver:
        outputs = {"z", *checks}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif bodies:
        outputs = {"v", "z"}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif cubes:
        outputs = {"z", "w"}
        size = 32 if name == marching.CLASSIFY else 48
        required = {i for k in outputs for i in range(ranges[k][0], ranges[k][0]+size)}
    elif checks:
        require(cub and access.cub_layout in ("unique32", "unique64", "segmented32", "segmented64", "select32")
                and set(checks) == ({"w"} if access.cub_layout.startswith("segmented") else {"count"})
                and access == Access(cub_layout=access.cub_layout, shared_bytes=shared_bytes,
                                     loop_repeats=access.loop_repeats, warp_repeats=access.warp_repeats),
                "invalid CUB outputs")
        outputs = {"z", *checks}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif digits:
        required = digits.required
    elif log:
        # Literal messages use an unbound sentinel. Loops update a byte
        # counter as well as a four-byte condition prefilled with its result.
        outputs = set(ranges)-{"x"} if len(ranges) > 1 else set()
        required = {i for key in outputs for i in range(*ranges[key])}
        if "w" in ranges:
            required.difference_update(range(ranges["z"][0]+1, ranges["z"][1]))
    elif tile:
        outputs = {"z", "w"} if "w" in ranges else {"z"}
        required = {i for key in outputs for i in range(*ranges[key])}
    elif surface:
        start, end = ranges["z"]
        required = set(range(start+16, end))
    elif access.return_only:
        # Accept exactly wait + stop, with no global bindings or mutable state.
        require(access == Access(return_only=True) and code == bytes.fromhex("38008800")
                and case["params"] == [] and grid == [1, 1, 1] and block == [32, 1, 1]
                and row["sh_b"] == 0 and set(ranges) == {"z"} and mem == expected
                and ranges["z"][1]-ranges["z"][0] == 8, "invalid return-only launch")
        required = set()
        counts["return_only"] = 1
    else:
        required = output_bytes(ranges, access, active_bytes)
    if not (tile or log or checks or control or vector or bisect):
        outputs = access.write_masks.keys() if access.write_masks else {"z"}
    entry = min(ops)
    budget = 6*len(ops) if tile else 10000
    limits = {}
    per_warp = access.warp_repeats
    warps_per_block = math.ceil(math.prod(block)/32)
    if access.two_warp_scan:
        require(access == Access(two_warp_scan=True, in_place=True, shared_bytes=8,
                                 warp_repeats=[[31, 5, 31, 31, 1], [31, 5, 31, 0, 0]])
                and block == [64, 1, 1] and grid == [1, 1, 1] and set(ranges) == {"z"}
                and ranges["z"][1]-ranges["z"][0] == 256, "invalid two-warp scan")
    if per_warp is not None or access.loop_repeats is not None:
        edges = [pc for pc, (op, *_) in ops.items() if op == 0]
        if per_warp is not None:
            sorting = (block == [256, 1, 1] and
                       access.cub_layout in ("merge32", "merge64", "block32", "block64"))
            unique = block == [64, 1, 1] and access.cub_layout in ("unique32", "unique64")
            air_sum = (name == "row_sum" and block == [256, 1, 1] and grid[1:] == [1, 1]
                       and reference.digest(code) == "9a30453c4eae0baf2f85912642a31acfe3c20cb2c48083108aaa5122aa34ed4b"
                       and case["params"][:3] == [{"buf": k} for k in "xyz"]
                       and access == air_reduction_access(case["params"][3]["u32"], grid[0]))
            require(access.loop_repeats is None and (sorting or unique or access.two_warp_scan or cache or price or compressor or staged or air_sum)
                    and len(per_warp) == warps_per_block*math.prod(grid), "unexpected warp count")
        rows = per_warp if per_warp is not None else [access.loop_repeats]
        require((not tile or sweep) and edges and all(len(row) == len(edges)
                and all(type(n) is int and 0 <= n <= (384 if compressor else 249) for n in row) for row in rows),
                "unexpected loop structure")
        # Bound the longest possible forward path and the extra work of
        # each backedge. Each warp must still match its own counts exactly.
        limits = dict(zip(edges, map(max, zip(*rows)), strict=True))
        budget = len(ops)+sum(n*sum(ops[pc][1] <= p <= pc for p in ops) for pc, n in limits.items() if n)
        limit = 520000 if tile and sweep else 150000
        if access.denoising and row["kernel"] in (denoise.NLM, denoise.NLM_DIAG):
            # Two warps, fixed 7×7 patches and a fixed 7×7 search. This
            # conservative sum includes untaken paths in the unrolled loop.
            limit = 2_200_000
        if row.get("kernel") == MANDELBROT["f64"]:
            # Emulated FP64 expands the unrolled escape loop. Keep the
            # larger bound local to this one warp and fixed iteration cap.
            require(access == Access(loop_repeats=MANDEL_EDGES["f64"])
                    and grid == [1, 1, 1] and block == [8, 4, 1] and not case.get("dynamic_shared")
                    and set(ranges) == {"z"} and ranges["z"][1]-ranges["z"][0] == 128
                    and case["params"][:4] == [{"buf": "z"}, {"u32": 8}, {"u32": 4}, {"u32": 40}],
                    "invalid FP64 Mandelbrot launch")
            limit = 720_000
        if bodies == 64:
            # The full binary contains 128 unrolled FP64 interactions.
            # Only the two-body remainder may execute in this fixture.
            budget = min(budget, 40_000)
        if interval:
            # One recursive call. Decode the full shader but cap the actual
            # path at 32K steps, including all skipped masks and spills.
            budget = min(budget, 32_000)
        if paths and not path32:
            # Two lanes, three time steps. The FP64 path includes nested
            # software arithmetic loops. All five backedge counts are pinned.
            limit = 178_000
        if refinement and row["kernel"] == MANDEL_REFINE["f64"]:
            limit = 180_000
        if ray and kernel == volume.REGULAR:
            limit = 206_000  # All 32 rays traverse the volume to their exit plane.
        if tree:
            limit = 210_000  # 128 passes of the unrolled 16-step recurrence.
        if compressor:
            # Nested endpoint searches execute 24 divide steps per candidate.
            limit = 282_000
        require(budget <= limit, "excessive loop budget")
    literals = {r: [-1-r]*32 for _, _, _, args, _ in ops.values() for r in args if r < 0}

    def warp(group, start, shared, writers, readers):
        if cache:
            events = cache_accesses(group[0])

            def expect(event):
                require(next(events, None) == event, f"unexpected cache segment event {event}")

        physical = range(min(32, math.prod(block)-start))
        active = physical
        stack = []
        regs = literals.copy()
        regs.update({128+i: [v]*32 for i, v in enumerate(uniforms)})
        pc = entry
        if staged or split_tile or tree:
            fence = None
        if tile:
            frames = spill.Frames(BASE+tile.private+start*tile.frame_stride, tile.frame_stride)
            repeats = 0
            fence = None
        remaining = (limits.copy() if per_warp is None else
                     dict(zip(limits, per_warp[group[0]*warps_per_block+start//32], strict=True)))
        for _ in range(budget):
            op, w, dst, args, next_pc = ops[pc]
            if op == 0x88:
                if cache:
                    require(next(events, None) is None, "incomplete cache segment replay")
                require(not stack, "unterminated mask")
                require(not any(remaining.values()), "incomplete loop replay")
                if tile:
                    require(repeats == (1 if sweep else 5) and frames.reads and frames.writes, "incomplete radix passes")
                    counts["frame_loads"] += frames.reads
                    counts["frame_stores"] += frames.writes
                    counts["frame_peak"] = max(counts["frame_peak"], frames.peak*4)
                return
            if op == 0x52:
                if w == 0x1652:
                    # An empty outer mask jumps over the second push.
                    require(len(stack) in (1, 2), "double pop underflow")
                    active = stack[0]
                    stack.clear()
                elif w == 0xe52:
                    require(stack, "mask underflow")
                    active = stack.pop()
                else:
                    stack.append(active)
                    require(all(r in regs and all(regs[r][i] not in (None, INACTIVE) for i in active)
                                for r in args), "uninitialized branch operand")
                    a, b = (regs[r] for r in args)
                    active = [i for i in active if (signed(a[i]) < signed(b[i])
                              if w & 0x8000 else (a[i] != b[i]) == bool(w & 256))]
            elif op in (0, 0x20):
                if bool(active) != bool(op):
                    if rendezvous and op == 0:
                        require(counts["barriers"] == 4 and start == 0 and len(active) == 32
                                and counts["backedges"] == 0, "unexpected reduction loop")
                        counts["backedges"] += 1
                    require(not access.single_tile_scan or w > pc, "single-tile scan took a backedge")
                    if limits and op == 0:
                        require(remaining[pc] > 0, "unexpected loop repeat")
                        if compressor:
                            edge = edges.index(pc)
                            phase = 0 if edge < 8 else 1 if edge < 10 else 2
                            require(counts["barriers"] == phase and tuple(active) == tuple(range(32 if phase else 16)),
                                    "wrong DXT1 search lanes")
                        elif cg:
                            require(len(active) == 32 and counts["barriers"] == (28 if peer else 14),
                                    "unexpected solver loop")
                        elif normalization and pc == edges[9]:
                            require(tuple(active) == (0,) and counts["barriers"] == 5,
                                    "wrong square root lane")
                        elif solver and solver.update and pc == edges[6]:
                            require(tuple(active) == tuple(range(8)) and counts["barriers"] == 2,
                                    "wrong Jacobi division lanes")
                        elif compaction and pc in edges[5:7]:
                            # Only the parent interval is active during the first split.
                            parents = (5, 7) if eigen_partition else (5,)
                            lanes = 1 if counts["barriers"] in parents else 2
                            require(list(active) == list(range(lanes)), "wrong bisection division lanes")
                        elif draw and pc == edges[2]:
                            # 43 samples across 16 lanes. All take two draws,
                            # only the first eleven take a third.
                            lanes = 3 if group[0] and not remaining[pc] else 8
                            require(list(active) == list(range(lanes)), "wrong Sobol draw mask")
                        elif refinement:
                            refinement.check_repeat(edges.index(pc), active)
                        elif table and pc == edges[2]:
                            # Only off-diagonal lanes divide by the integration interval.
                            require(sum(1 << i for i in active) == 0x7bde, "wrong divided difference lanes")
                        else:
                            require(len(active) == len(physical), "unexpected loop repeat")
                        remaining[pc] -= 1
                        counts["backedges"] += 1
                    if tile and op == 0:
                        repeats += 1
                        require(repeats <= 5 and len(active) == 32, "invalid radix loop")
                    next_pc = w
            elif op == 0x68:
                require(len(active) == len(physical), "divergent CTA barrier")
                if grid_trace:
                    grid_trace.event(counts["barriers"], "barrier")
                if solver:
                    solver.event(counts["barriers"], "barrier")
                if cache:
                    expect("sync")
                if vector:
                    vector.event("sync")
                if tile:
                    require(fence == pc, "missing device fence before tile barrier")
                    fence = None
                if staged or split_tile or tree:
                    require(fence == pc, "missing shared fence")
                    fence = None
                yield pc
            elif staged and op == 0xf5:
                sync = ops[next_pc][0] == 0x68
                require(w == 0x96f5 and tuple(active) == tuple(range(len(active))), "invalid pipeline fence")
                if sync:
                    require(len(active) == 32, "partial pipeline synchronization")
                    fence = next_pc
                    counts["shared_fences"] += 1
                else:
                    staged.event(start, counts["barriers"], "fence", len(active))
                    counts["pipeline_fences"] += 1
            elif split_tile and op == 0xf5:
                sync = ops[next_pc][0] == 0x68
                require(w == 0x96f5 and (len(active) == 32 if sync else
                        counts["barriers"] == 1 and list(active) == [0, 1, 2, 3, 16, 17, 18, 19]),
                        "invalid split tile fence")
                if sync:
                    fence = next_pc
                counts["shared_fences"] += 1
            elif groups and op == 0xf5:
                require(w == 0x96f5 and len(active) == 32, "invalid rank sum fence")
                sync = ops[next_pc][0] == 0x68
                log.event("fence", sync)
                counts["shared_fences" if sync else "warp_sync"] += 1
            elif compressor and op == 0xf5:
                sync = ops[next_pc][0] == 0x68
                require(w == 0x96f5 and (len(active) == 32 if sync else
                        start == 0 and not counts["barriers"] and tuple(active) == tuple(range(16))),
                        "invalid DXT1 tile fence")
                if not sync:
                    compressor.tile_fences += 1
                counts["shared_fences" if sync else "warp_sync"] += 1
            elif tree and op == 0xf5:
                require(w == 0x96f5 and len(active) == 32 and ops[next_pc][0] == 0x68,
                        "invalid binomial fence")
                fence = next_pc
                counts["shared_fences"] += 1
            elif (solver or grid_trace) and op == 0xf5:
                device = next_pc-pc == len(DEVICE_FENCE)
                require((device or w == 0x96f5) and tuple(active) == tuple(range(len(active))),
                        "invalid solver or grid fence")
                (solver or grid_trace).event(counts["barriers"], "device" if device else "shared_fence", len(active))
                counts["device_fences" if device else "shared_fences"] += 1
            elif price and op == 0xf5:
                event = "block" if ops[next_pc][0] == 0x68 else "warp"
                require(w == 0x96f5 and len(active) == 32
                        and all(next(prices[start+i], None) == event for i in active), "wrong option fence")
                counts["shared_fences"] += 1
            elif (bisect or cubes) and op == 0xf5:
                require(w == 0x96f5 and len(active) == len(physical) and ops[next_pc][0] == 0x68,
                        "invalid single-warp fence")
                counts["shared_fences"] += 1
            elif bodies and op == 0xf5:
                require(w == 0x96f5 and len(active) == 2 and ops[next_pc][0] == 0x68, "invalid body fence")
                counts["shared_fences"] += 1
            elif (draw or lane_events) and op == 0xf5:
                require(w == 0x96f5 and len(active) == 8 and ops[next_pc][0] == 0x68, "invalid eight-lane reduction fence")
                counts["shared_fences"] += 1
            elif rendezvous and op == 0xf5:
                require(w == 0x96f5, "invalid reduction fence")
                rendezvous.fence(counts["barriers"], start//32, active, ops[next_pc][0] == 0x68)
                counts["shared_fences"] += 1
            elif cache and op == 0xf5:
                require(len(active) == 1 and w == 0x96f5 and ops[next_pc][0] == 0x68, "invalid cache fence")
                expect("fence")
                counts["shared_fences"] += 1
            elif vector and op == 0xf5:
                require(len(active) == 1, "inactive device vector fence")
                if vector.shared_bytes:
                    require(w == 0x96f5 and ops[next_pc][0] == 0x68, "missing placement barrier")
                    counts["shared_fences"] += 1
                else:
                    require(next_pc-pc == len(DEVICE_FENCE), "unexpected allocator fence")
                    vector.event("acquire" if name == device_vectors.CREATE else "release")
                    counts["device_fences"] += 1
            elif partition and op == 0xf5:
                require(w == 0x96f5, "unexpected partition fence")
                buckets.sync(active)
                counts["warp_sync"] += 1
            elif control and op == 0xf5:
                require(next_pc-pc == len(DEVICE_FENCE) and len(active) == control.width,
                        "unexpected volatile poll fence")
                control.event("fence")
                counts["device_fences"] += 1
            elif op == 0xf5 and next_pc-pc == len(DEVICE_FENCE):
                if digits:
                    require(len(active) == 1, "unexpected histogram fence mask")
                    digits.event(start+active[0], counts["barriers"], "fence")
                if tile and (not sweep or ops[next_pc][0] == 0x68):
                    require(len(active) == 32 and ops[next_pc][0] == 0x68, "invalid device tile fence")
                    fence = next_pc
                counts["device_fences"] += 1
                if publication and start == 0:
                    require(0 in active and group[0] in publication.written, "fence before partial")
                    publication.fenced.add(group[0])
            elif tile and op == 0x62 and len(active) == 32:
                regs[dst] = [w]*32
            elif tile and op in (5, 0x45) and args[0] == 8:
                require(active and all(r in regs for r in args), "undefined private operand")
                result = frames.transfer(regs[8], regs[9], regs[3], active,
                                         regs[args[3]] if op == 0x45 else None,
                                         regs.get(dst, [None]*32).copy())
                if dst is not None:
                    regs[dst] = result
            elif inverse and op == 0x0a:
                require(not active, "inverse CND entered unreviewed logarithmic tail")
            elif normalization and op == 0x19:
                require(not active, "normalization entered split barrier retry")
            elif grid_trace and op == 0x15 and (w >> 6 & 15) == 9:
                require(not active, "cooperative grid trap reached")
            elif interval and op == 0x15:
                require(not active, "Newton recursion fault")
            elif vector and op == 0x15 and (w >> 6 & 15) == 9:
                require(not active, "allocation or virtual call fault")
            elif (callback or box) and op == 0x15:
                require(not active, "callback fault path taken")
            elif (surface or assertion) and op == 0x15:
                require(not active, "assertion fault path taken" if assertion else "surface fault path taken")
            elif op not in (0x38, 0xf5):
                require(all(r in regs for r in args), f"undefined register at {pc:#x}")
                inputs = [regs[r] for r in args]
                result = regs.get(dst, [None]*32).copy()
                if access.paired_sum and op == 5:
                    upper = regs.get(dst+1, [None]*32).copy()
                if op == 0x6f:
                    # Only lanes 0 and 1 combine the two warp totals. The
                    # emitted broadcast tree discards absent sources via selects.
                    if staged:
                        require(len(active) == 32 and (w >> 38) & 3 == 0, "invalid pipeline broadcast")
                        staged.event(start, counts["barriers"], "broadcast", (w >> 28) & 31)
                    pair = access.two_warp_scan and start == 0 and tuple(active) == (0, 1)
                    if partition:
                        buckets.broadcast(active, w)
                    filtered = buckets is not None and not partition and buckets.filter
                    if filtered:
                        require(tuple(active) == buckets.members and (w >> 38) & 3 == 0,
                                "wrong filter broadcast mask")
                    elected = False
                    if rendezvous and len(active) != 32:
                        size = rendezvous.tile
                        require(counts["barriers"] == 2 and start//32 % size == size-1
                                and tuple(active) == tuple(range(size)), "incorrect elected warp")
                        elected = True
                    if grid_trace:
                        kind = "down" if normalization else "xor"
                        require(len(active) == 32 and (w >> 38) & 3 == (3 if normalization else 1),
                                "invalid grid reduction shuffle")
                        grid_trace.event(counts["barriers"], kind, len(active), (w >> 28) & 31)
                        counts[kind] += 1
                    if solver:
                        require(tuple(active) == tuple(range(len(active))) and (w >> 38) & 3 == 3,
                                "invalid Jacobi shuffle")
                        solver.event(counts["barriers"], "down", len(active), (w >> 28) & 31)
                        # PTX tile bounds discard the upper lanes' out-of-tile
                        # sources. Keep them unknown until the select proves it.
                        sources = shuffle_sources(w, range(32))
                        counts["down"] += 1
                    elif elected and (w >> 38) & 3 == 1:
                        sources = shuffle_sources(w, range(32))
                        require(all(sources[j] in active for j in active), "inactive butterfly input")
                    else:
                        sources = shuffle_sources(w, active, access.masked_reduction or pair or filtered or partition
                                                  or elected, zero_down)
                    absent = {lane for lane in active if sources[lane] not in active}
                    if absent:
                        if (w >> 38) & 3 == 3:
                            counts["inactive_down"] += len(absent)
                        else:
                            counts["inactive_broadcasts"] += 1
                    if access.read_once or (w >> 38) & 3 == 2:
                        counts[{0: "broadcast", 1: "xor", 2: "up", 3: "down"}[(w >> 38) & 3]] += 1
                if staged and op == 0x32:
                    staged.event(start, counts["barriers"], "ballot", len(active))
                    counts["ballots"] += 1
                if cg and op == 0x32:
                    require(len(active) == 32, "invalid CG ballot")
                    grid_trace.event(counts["barriers"], "ballot", len(active))
                    counts["ballots"] += 1
                if solver and op == 0x32:
                    require(tuple(active) == tuple(range(len(active))), "invalid Jacobi ballot")
                    solver.event(counts["barriers"], "ballot", len(active))
                    counts["ballots"] += 1
                if op in (0x29, 0x19, 0x15):
                    lane_stores = set()
                for i in active:
                    values = [v[i] for v in inputs]
                    require(None not in values, f"uninitialized register at {pc:#x}")
                    if initializing:
                        require(op not in (0x69, 0x15, 5, 0x45, 0x19), "memory use before shared initialization")
                        if op == 0x29:
                            require(values[0] not in shared and values[1] == 0, "invalid shared zero store")
                    if INACTIVE in values:
                        result[i] = masked_result(op, w, values)
                        continue
                    if op == 0x0a and black:
                        kind = (w >> 24) & 255
                        require(next(options, None) == (kind, values[0]), "invalid option math operand")
                        x = floating(values[0])
                        if kind == 0x92:
                            value = bits(1/math.sqrt(x))
                            counts["rsqrt"] += 1
                        elif kind == 0xc2:
                            value = bits(math.log2(x))
                            counts["log2"] += 1
                        else:
                            raise ValueError("unexpected native option exponential")
                    elif op == 0x0a and bodies == 32:
                        radius = floating(values[0])
                        require(radius == next(distances[i], None), "wrong softened radius")
                        value = bits(1/math.sqrt(radius))
                        counts["rsqrt"] += 1
                    elif op == 0x0a and ray:
                        length2 = floating(values[0])
                        require(length2 == 4+((i % 8)/4-1)**2+((i//8)/2-1)**2, "wrong ray length")
                        value = bits(1/floating(bits(math.sqrt(length2))))
                        counts["rsqrt"] += 1
                    elif op == 0x0a:
                        exponent = floating(values[0])
                        if path32 or price or tree:
                            require(exponent == 0, "unexpected path exponent")
                        require(exponent == 1 if table else -126 <= exponent <= 0,
                                "unexpected exponential argument")
                        value = bits(2.0**exponent)
                        counts["exp2"] += 1
                    elif op == 0x72:
                        t = start+i
                        local = (t % block[0], t//block[0] % block[1], t//(block[0]*block[1]))
                        if w >= 80:
                            axis = w-80
                            value = group[axis]*block[axis]+local[axis]
                        elif w == 52:
                            value = i
                        else:
                            value = group[w] if w < 3 else local[w-48]
                    elif op in (5, 0x45, 0x15):
                        lo, hi, index = values[:3]
                        width = 4 if op == 0x15 else 1 << ((w >> 7) & 7)
                        stride = width << ((w >> 42) & 3) if op != 0x15 else 0
                        off = (lo | hi << 32) - BASE + index*stride
                        kind = (w >> 6) & 15 if op == 0x15 else None
                        if tree:
                            require(width == stride == 4 and index < 1 << 31, "invalid option access")
                            if op == 5:
                                result[i] = binomial.load(start+i, off-module[1])
                                counts["constant_reads"] += 1
                            else:
                                binomial.store(counts["barriers"], start+i, off, values[3])
                                counts["global_stores"] += 1
                            continue
                        if cubes and off >= len(mem):
                            relative = off-module.params if module else -1
                            require(module and op == 5 and width == stride == 4 and args[:2] == (4, 5)
                                    and next(voxel_events[i], None) == (counts["barriers"], "params", relative, False),
                                    "invalid triangle argument read")
                            result[i] = struct.unpack_from("<I", module.data, relative)[0]
                            counts["param_loads"] += 1
                            continue
                        if staged and op == 0x15:
                            require(off == module[1]-12 and kind == 2 and index == 0 and list(active) == [0],
                                    "invalid pipeline SC token exchange")
                            staged.event(start+i, counts["barriers"], "token")
                            result[i] = 0
                            counts["exchanges"] += 1
                            continue
                        if cg and kind == 2:
                            require(len(active) == 1, "contended CG exchange")
                            result[i] = grid_trace.exchange(counts["barriers"], i, off, index)
                            counts["exchanges"] += 1
                            continue
                        if peer and off >= grid_trace.params:
                            relative = off-grid_trace.params
                            require(op == 5 and width == stride == 4 and args[:2] == (4, 5),
                                    "invalid peer parameter load")
                            grid_trace.event(counts["barriers"], "params", i, relative)
                            result[i] = struct.unpack_from("<I", grid_trace.data, relative)[0]
                            counts["param_loads"] += 1
                            continue
                        if peer and off < base:
                            require(op in (5, 0x45) and width == 4, "invalid grid accumulator transfer")
                            value = grid_trace.global_word(counts["barriers"], i, off, values[3] if op == 0x45 else None)
                            if op == 5:
                                result[i] = value
                            counts["global_loads" if op == 5 else "global_stores"] += 1
                            continue
                        if compressor:
                            require(width == 4 and stride == 4 and index < 1 << 31, "invalid DXT1 address")
                            if off >= len(mem):
                                result[i] = compressor.memory(start+i, off, args[0],
                                                              values[3] if op == 0x45 else None, counts)
                                continue
                            require(args[0] == 4, "DXT1 scratch overlaps buffers")
                        if solver and op == 0x15:
                            result[i] = solver.exchange(counts["barriers"], i, off, kind, index)
                            counts["exchanges"] += 1
                            continue
                        if compaction:
                            require(width == 4 and stride == 4 and index < 1 << 31, "invalid compaction address")
                            if eigen_partition and off >= len(mem):
                                require(op == 5 and args[:2] == (4, 5), "invalid parameter transfer")
                                result[i] = module.read(counts["barriers"], i, off)
                                counts["param_loads"] += 1
                                continue
                        if interval:
                            require(width == 4 and stride == 4 and index < 1 << 31
                                    and args[:2] in ((4, 5), (8, 9)), "invalid Newton memory operand")
                            if off >= len(mem):
                                result[i] = module.memory(off, values[3] if op == 0x45 else None,
                                                          args[0] == 8, counts)
                                continue
                            require(args[0] == 4 and op == 0x45, "unexpected Newton output access")
                        if draw:
                            require(width == 4 and stride == 4 and index < 1 << 31
                                    and args[:2] in ((4, 5), (8, 9)), "invalid Sobol memory operand")
                            lane = group[0]*8+i
                            if off >= len(mem):
                                result[i] = draw.memory(lane, off, values[3] if op == 0x45 else None,
                                                        args[0] == 8, counts)
                                continue
                            require(args[0] == 4 and ((op == 5 and (off-ranges["states"][0])//draw.state % 16 == lane)
                                    or (op == 0x45 and i == 0 and off == ranges["z"][0]+4*group[0])),
                                    "wrong Sobol state or output owner")
                        if vector:
                            require(width == 4 and off % 4 == 0, "invalid device vector word")
                            if off < base:
                                operands = values[2:] if op == 0x15 else values[3:]
                                result[i] = vector.memory(off, op, kind, operands, counts)
                                continue
                        if box and (off < base or off >= base+len(mem)):
                            require(op in (5, 0x45) and index < 1 << 31, "invalid indirect access")
                            result[i] = module.memory(counts["barriers"], off, width,
                                                      values[3] if op == 0x45 else None, counts)
                            continue
                        if init_rng:
                            require(width == 4 and stride == 4 and index < 1 << 31, "invalid RNG address")
                            event = next(rng_events[i], None)
                            require(event is not None, "extra RNG transfer")
                            if off < base:
                                require(op == 5 and event[:2] == ("matrix", off), "wrong XORWOW column")
                                result[i] = event[2]
                                counts["matrix_words"] += 1
                                continue
                            slot = off-base-ranges["z"][0]
                            require(event[:2] == ("load" if op == 5 else "store", slot)
                                    and (op == 5 or values[3] == event[2]), "wrong RNG state transfer")
                        if callback and off < base:
                            token = group[0], i, off
                            require(op == 5 and width == 4 and token in callback_words,
                                    "unreviewed callback table access")
                            callback_words.remove(token)
                            result[i] = int(off == 16)
                            counts["callback_words"] += 1
                            continue
                        if bound_constants and off >= module[1]:
                            slot = off-module[1]
                            require(op == 5 and index < 1 << 31 and width == 4, "invalid constant access")
                            if generator:
                                require(constant_reads[start+i, slot] > 0, "wrong direction column")
                                constant_reads[start+i, slot] -= 1
                            elif convolve:
                                conv.access(group, start+i, slot, constant=True)
                            else:
                                require(constant_reads[i, slot] > 0, "unexpected image constant read")
                                constant_reads[i, slot] -= 1
                            result[i] = int.from_bytes(constants[slot:slot+4], "little")
                            counts["constant_reads"] += 1
                            continue
                        if coefficients:
                            require(index < 1 << 31, "ambiguous DCT index")
                            if off >= module[1]:
                                require(op == 5, "DCT constant store")
                                result[i] = coefficients.load(off-module[1], width)
                                continue
                        if digits:
                            require(index < 1 << 31, "invalid histogram index")
                            if op == 0x15:
                                require(off == module[1]-4, "invalid histogram lock location")
                                result[i] = digits.exchange(start+i, counts["barriers"], kind, index)
                                counts["lock_exchanges"] += 1
                                continue
                            if off >= digits.base:
                                digits.word(start+i, counts["barriers"], off, width, op == 0x45)
                                if op == 5:
                                    result[i] = int.from_bytes(mem[off:off+4], "little")
                                    counts["bin_reads"] += 1
                                    continue
                        if groups:
                            require(off < base and index < 1 << 31, "group access outside static log")
                            result[i] = log.access(off, width, op, kind, values[-1], i)
                            counts["reservations" if op == 0x15 else "fields"] += 1
                            continue
                        if log:
                            require(index < 1 << 31, "invalid printf index")
                            if off < base:
                                result[i] = log.access(off, width, op, kind, values[-1])
                                continue
                            require(op != 0x15, "printf reservation outside static log")
                        if cub and off >= len(mem):
                            require(op == 5 and index < 1 << 31, "invalid CUB parameter access")
                            result[i] = cub.read(off, width)
                            continue
                        if large and off >= len(mem):
                            require(op == 5 and index < 1 << 31, "invalid parameter memory operation")
                            result[i] = large.read(off, width)
                            counts["constant_reads" if off < large.params else "param_loads"] += 1
                            continue
                        if tile:
                            require(index < 1 << 31, "ambiguous radix memory index")
                        if tile and off >= len(mem):
                            if sweep and op == 0x15:
                                result[i] = tile.increment(sweep, counts["barriers"], start+i, off, kind, index,
                                                           lane_stores)
                                counts["tile_atomics"] += 1
                                continue
                            store = values[3] if op == 0x45 else None
                            value = (tile.transfer(counts["barriers"], start+i, off, width, store) if sweep else
                                     tile.access(start+i, off, width, store))
                            if op == 5:
                                result[i] = value
                            continue
                        if isolated and off == module[1]-12:
                            require(kind == 2 and index == 0, "invalid SC token access")
                            counts["sc_exchanges"] += 1
                            result[i] = 0
                            continue
                        if publication and off == 0:
                            require(width == 4, "narrow retirement counter access")
                            result[i] = publication.counter(group[0], start+i, op, kind, values)
                            counts["atomic" if op == 0x15 else "resets"] += 1
                            continue
                        off -= base
                        if access.paired_sum and op == 5:
                            require(off in unread_pairs and width == stride == 4 and len(active) == 32,
                                    "invalid or repeated pair")
                            unread_pairs.remove(off)
                            result[i], upper[i] = struct.unpack_from("<II", mem, off)
                            counts["load"] += 2
                            counts["pairs"] += 1
                            continue
                        end = off + width
                        key = next((k for k, (a, b) in ranges.items() if a <= off and end <= b), None)
                        if compressor:
                            require(key and next(compressor.loads[start+i], None) ==
                                    (counts["barriers"], key, off-ranges[key][0], values[3] if op == 0x45 else None),
                                    "unexpected DXT1 buffer transfer")
                        if vector:
                            require(key and op in (5, 0x45), "invalid vector parameter access")
                            vector.event((key, off-ranges[key][0], values[3] if op == 0x45 else None))
                        if control:
                            require(key and op in (5, 0x45), "invalid control memory operand")
                            control.event((i, key, off-ranges[key][0], width, op == 0x45))
                        if log and op == 5:
                            require(key == ("z" if "w" in ranges else "x") and width == 1
                                    and off == ranges[key][0], "invalid graph counter access")
                        if generator or inverse:
                            require(width == 4 and key == ("x" if op == 5 else "z")
                                    and off-ranges[key][0] == 4*(start+i), "wrong quasirandom lane")
                        if cubes:
                            require(key and width == 4 and next(voxel_events[i], None) ==
                                    (counts["barriers"], key, off-ranges[key][0], op == 0x45),
                                    "wrong voxel transfer")
                        if compaction:
                            require(key and next(compaction.global_events[i], None) == (
                                counts["barriers"], key, off-ranges[key][0], values[3] if op == 0x45 else None),
                                "wrong compaction transfer")
                        if solver:
                            require(key and width == stride == 4 and index < 1 << 31, "invalid Jacobi transfer")
                            solver.event(counts["barriers"], key, i, off-ranges[key][0], op == 0x45)
                        if black:
                            require(key and width == 4 and next(options, None) == (key, off-ranges[key][0], op == 0x45),
                                    "wrong float2 option transfer")
                        if grid_trace:
                            require(key and width == 4 and kind in (None, 0), "invalid grid operand")
                            grid_trace.event(counts["barriers"], key, i, off-ranges[key][0],
                                             {5: "load", 0x45: "store", 0x15: "add"}[op],
                                             None if op == 5 else values[-1])
                        rewrite = cg or init_rng or (normalization and key == "z" and counts["barriers"] == 5)
                        if staged:
                            require(key and width == 4, "invalid pipeline buffer")
                            staged.event(start+i, counts["barriers"], key, off-ranges[key][0],
                                         values[3] if op == 0x45 else None)
                        if split_tile:
                            require(key and width == 4 and next(transfers[start+i], None) == (
                                counts["barriers"], key, off-ranges[key][0], op == 0x45),
                                "wrong split tile transfer")
                        if price:
                            require(key and width == 4 and next(prices[start+i], None) == (
                                key, off-ranges[key][0], values[3] if op == 0x45 else None),
                                "wrong option state or total")
                        if paths:
                            require(key and width == 4 and next(path_trace[i], None) == (
                                key, off-ranges[key][0], values[3] if op == 0x45 else None),
                                "wrong Asian path transfer")
                        if lane_events:
                            require(key and width == 4 and next(lane_events[i], None) == (
                                key, counts["barriers"], off-ranges[key][0], values[3] if op == 0x45 else None),
                                "wrong lane input or result")
                        if rendezvous:
                            require(key and width == 4 and op in (5, 0x45), "invalid reduction transfer")
                            rendezvous.memory(counts["barriers"], start+i, key, off-ranges[key][0], op == 0x45)
                        if cache:
                            require(key and width == 4 and op in (5, 0x45), "invalid cache transfer")
                            expect((key, off-ranges[key][0], values[3] if op == 0x45 else None))
                            rewrite = True
                        if sobol:
                            require(key and width == 4 and op in (5, 0x45)
                                    and next(sobol[i], None) == (key, off-ranges[key][0],
                                                                 values[3] if op == 0x45 else None),
                                    "unexpected Sobol state access")
                            rewrite = True
                        if sweep:
                            require(key and width == 4 and off % 4 == 0, "invalid sweep word")
                            rewrite = sweep.access(counts["barriers"], start+i, key, off, op, kind, values[-1])
                        if network:
                            require(key in outputs and op in (5, 0x45), "invalid bitonic buffer")
                            network.access(counts["barriers"], i, key, off-ranges[key][0], width,
                                           values[3] if op == 0x45 else None)
                            rewrite = True
                        if columns:
                            require(key in ("x", "z") and op in (5, 0x45), "invalid recursive filter buffer")
                            rewrite = columns.access(i, key, off-ranges[key][0], width, op == 5)
                        if buckets:
                            require(key is not None, "grouped access outside buffer")
                            buckets.access(i, key, off-ranges[key][0], width, op, kind, values[-1])
                        grid_counter = grid_trace is not None and key == "sync"
                        read = (grid_counter or cg or normalization or key not in outputs or access.in_place or lane_op or publication
                                or surface or log or network or columns or sobol or cache or init_rng or bodies)
                        atomic = (grid_counter or (access.atomic and (not pi or key == "z")) or (sweep and key == "counter")
                                  or (buckets and key == buckets.counter))
                        require(key and off % width == 0 and
                                ((op == 5 and read) or (key in outputs and op == (0x15 if atomic else 0x45))),
                                f"invalid global access at {pc:#x}, offset {off}")
                        if row_scan:
                            # Four adjacent threads transpose their uint4 groups.
                            byte = off-ranges[key][0]
                            require(width == 4 and (byte//16 == start+i if op == 5 else
                                                   byte//256 == (start+i)//4), "wrong row scan owner")
                        if column_scan:
                            require(width == 4 and (off-ranges[key][0])//4 % 256 == start+i,
                                    "wrong vertical band owner")
                        if fft:
                            rewrite = fft.access(i, key, off-ranges[key][0], width, op == 0x45)
                        if image_ops:
                            event = (key, off-ranges[key][0], op == 0x45, counts["barriers"])
                            require(width == 4 and next(image_ops[i], None) == event, "wrong image access")
                        if lookups:
                            require(width == 4 and next(lookups[i], None) == (key, off-ranges[key][0], op == 5),
                                    "unexpected bindless texture access")
                        if callback:
                            requests = fetches[group[0]][i]
                            require((op == 5 and key == "x" and width == 4
                                     and next(requests, None) == off-ranges["x"][0])
                                    or (op == 0x45 and key == "z" and width == 1
                                        and next(requests, None) is None
                                        and off == ranges["z"][0]+32*group[0]+i),
                                    "unexpected callback image access")
                        if box:
                            require((op == 5 and key == "x" and width == 4 and counts["barriers"] == 1
                                     and next(module.fetches, None) == off-ranges["x"][0])
                                    or (op == 0x45 and key == "z" and width == 4 and counts["barriers"] == 2),
                                    "unexpected box filter access")
                        if access.image_module == "wave":
                            require(op == 0x45 and width == 4 and off == ranges["z"][0]+4*i,
                                    "wrong wave height owner")
                        if heightmap:
                            pixel = 32*group[1]+start+i
                            require(op in (5, 0x45) and key == ("x" if op == 5 else "z")
                                    and off == ranges[key][0]+pixel*stride, "wrong heightmap lane")
                        if publication and key == "z":
                            require(width == 4, "narrow partial access")
                            publication.output(group[0], start+i, op, (off-ranges["z"][0])//4, values)
                            if op == 5:
                                counts["partial_reads"] += 1
                                result[i] = int.from_bytes(mem[off:end], "little")
                                continue
                        if pi:
                            require(width == 4 and op in (0x45, 0x15)
                                    and next(points, None) == (key, off-ranges[key][0], op, kind,
                                                               *values[2 if op == 0x15 else 3:]),
                                    "invalid point, hit flag or atomic total")
                        elif private:
                            require(op == 0x15 and key == "z" and next(atomic_events, None) ==
                                    ((off-ranges[key][0])//4, kind, *values[2:]), "wrong private atomic update")
                        elif lane_op:
                            require(width == 4 and off == ranges["z"][0]+4*i,
                                    "cross-lane atomic access")
                            if op == 0x15:
                                require(off not in touched and kind == {"max": 7, "cas": 3,
                                        "sc_add": 0, "sc_cas": 3}[lane_op], "unexpected lane atomic")
                        elif op == 0x15 and not buckets:
                            require(kind == 0, "only addition supported for contended counters")
                        if active_bytes is not None and op != 0x15:
                            require(end <= ranges[key][0]+active_bytes, "inactive tail access")
                        if convolve:
                            require(width == 4 and index < 1 << 31, "invalid convolution word")
                            if op == 0x45 or conv.tiled:
                                conv.access(group, start+i, (off-ranges[key][0])//4, load=op == 5)
                        if ray:
                            require(width == 4 and index < 1 << 31, "invalid ray word")
                            if op == 5:
                                traffic[i, key] += 1
                            else:
                                require(off == ranges["z"][0]+4*i, "wrong ray output lane")
                        if flow:
                            require(width == 4, "narrow optical flow access")
                            if op == 5:
                                flow_reads[key] += 1
                            else:
                                require(off == ranges[key][0]+4*(start+i)
                                        and counts["barriers"] == int(jacobi), "wrong flow output lane or phase")
                        elif checks and not cubes and not grid_trace and not black and not solver and not bisect and not bodies and not sweep and not network and not buckets and not control and not cache and op == 5:
                            require(key in ("x", "y", "keys") and width == 4, "unexpected tile lookback")
                            loaded.add(off)
                        if access.single_tile_scan and op == 5:
                            require(key == "x" and width == 4, "unexpected scan state access")
                            loaded.add(off)
                        if op == 5 and (access.read_once or (tile and not sweep)):
                            require(width == 4 and off not in loaded, "repeated or narrow reduction load")
                            loaded.add(off)
                        if surface and key == "z":
                            payload = ranges["z"][0]+16
                            if off < payload:
                                require(op == 5 and width == 4, "invalid surface header access")
                                counts["header_reads"] += 1
                            elif filter3d:
                                require(op == 0x45 and width == 1 and off == payload+i, "wrong voxel owner")
                            elif transfer:
                                require(op == 0x45 and width == 4 and (off-payload)//16 == i,
                                        "wrong transfer pixel owner")
                            else:
                                flip = access.image_module == "flip"
                                require(width == (1 if flip else 4) and off == payload+i*width,
                                        "surface lane does not own pixel")
                                if op == 5:
                                    require(flip and off not in loaded, "unexpected surface read")
                                    loaded.add(off)
                                else:
                                    require(not flip or off in loaded, "surface write before read")
                        if pixels:
                            rewrite = pixels.access(i, off-ranges["z"][0], width, op == 5)
                        elif refinement:
                            refinement.access(i, off-ranges["z"][0], width, op == 5)
                        elif key == "z" and access.in_place:
                            require(width == inplace_width, "unexpected in-place width")
                            if grayscale:
                                require((off-ranges["z"][0])//4 % 32 == i, "wrong grayscale pixel owner")
                            owner = (group, start+i)
                            if op == 5:
                                require(off not in owners, "overlapping in-place reads")
                                owners[off] = owner
                            else:
                                require(owners.get(off) == owner, "cross-lane in-place write")
                        counts[{5: "load", 0x45: "store", 0x15: "atomic"}[op]] += 1
                        value = int.from_bytes(mem[off:end], "little")
                        if op != 5:
                            span = range(off, end)
                            require(required.issuperset(span), "write outside output mask")
                            require(rewrite or publication or (op == 0x15 and not sweep) or touched.isdisjoint(span),
                                    "overlapping output stores")
                            touched.update(span)
                            new = values[3] if op == 0x45 else atomic_result(kind, value, *values[2:])
                            mem[off:end] = new.to_bytes(4, "little")[:width]
                    elif op in (0x29, 0x69, 0x19):
                        off = values[0]
                        width = 4 if op == 0x19 else 1 << ((w >> 24) & 3)
                        require(off % width == 0 and off+width <= shared_bytes, f"invalid shared offset {off}")
                        counts["shared_high_water"] = max(counts["shared_high_water"], off+width)
                        if staged:
                            require(width == 4, "invalid pipeline word")
                            if op == 0x19:
                                require(off in shared and off not in writers and off not in readers,
                                        "pipeline lifetime counter conflict")
                                staged.event(start+i, counts["barriers"], "add", off, values[1])
                                result[i] = shared[off]
                                shared[off] = (shared[off]+values[1]) & MASK
                                counts["shared_adds"] += 1
                                continue
                            staged.event(start+i, counts["barriers"], "shared", off, values[1] if op == 0x29 else None)
                        if split_tile:
                            require(width == 4 and next(transfers[start+i], None) == (
                                counts["barriers"], "shared", off, op == 0x29), "wrong tile word or phase")
                        if price:
                            require(width == 4 and next(prices[start+i], None) == (
                                "shared", off, values[1] if op == 0x29 else None),
                                "wrong intermediate option payoff")
                        if groups:
                            require(width == 4, "invalid group shared word")
                            log.event("shared", i, off, values[1] if op == 0x29 else None)
                        if grid_trace:
                            require(width == 4, "invalid grid shared word")
                            grid_trace.event(counts["barriers"], "shared", i, off, values[1] if op == 0x29 else None)
                        if tree:
                            require(width == 4, "invalid option shared word")
                            binomial.access(counts["barriers"], start+i, off, values[1] if op == 0x29 else None)
                        if solver:
                            require(width == 4, "invalid Jacobi shared word")
                            solver.event(counts["barriers"], "shared", i, off, op == 0x29)
                        if cubes:
                            require(width == 4 and next(voxel_events[i], None) ==
                                    (counts["barriers"], "shared", off, op == 0x29),
                                    "invalid triangle edge access")
                        if compressor:
                            require(width == 4, "invalid DXT1 shared word")
                            compressor.access(counts["barriers"], start+i, off, values[1] if op == 0x29 else None)
                        if compaction:
                            exchange = op == 0x19
                            require(not exchange or w >> 24 & 15 == 2, "unexpected compaction atomic")
                            result[i] = compaction.shared(counts["barriers"], i, off, width,
                                                          None if op == 0x69 else values[1], exchange)
                            if exchange:
                                counts["exchanges"] += 1
                            continue
                        if bisect and op == 0x19:
                            # Both lanes may exchange the same flag. The returned old
                            # word is deliberately undefined and must never be read.
                            require(w >> 24 & 15 == 2 and off in shared
                                    and next(lane_events[i], None) == ("exchange", counts["barriers"], off, values[1]),
                                    "invalid convergence exchange")
                            result[i] = None
                            shared[off] = values[1]
                            counts["exchanges"] += 1
                            continue
                        if lane_events:
                            require(width == 4 and next(lane_events[i], None) == (
                                "shared", counts["barriers"], off, values[1] if op == 0x29 else None),
                                "wrong shared word or phase")
                        if rendezvous:
                            require(width == 4, "unexpected partial width")
                            rendezvous.access(counts["barriers"], start+i, off, values[1] if op == 0x29 else None)
                        if cache:
                            require(off == 0 and width == 4, "invalid cache counter address")
                            if op == 0x19:
                                kind = w >> 24 & 15
                                if kind == 2:
                                    require(values[1] == 0 and not shared, "unexpected counter reset")
                                    expect("reset")
                                    result[i] = None  # The exchanged old word must never be consumed.
                                    shared[0] = 0
                                    counts["shared_resets"] += 1
                                else:
                                    require(kind == 0 and values[1] == 1 and 0 in shared, "invalid hit counter")
                                    expect("increment")
                                    result[i] = shared[0]
                                    shared[0] += 1
                                    counts["shared_adds"] += 1
                                continue
                            expect(("hits", shared.get(0)))
                        if vector:
                            require(width == 4, "unexpected placement width")
                            if op == 0x19:
                                # Single physical lane, strict event ordering, no other CTA.
                                vector.event(("shared_add", off, values[1]))
                                require(off in shared, "uninitialized placement counter")
                                result[i] = shared[off]
                                shared[off] = (shared[off]+values[1]) & MASK
                                counts["shared_adds"] += 1
                                continue
                            vector.event(("shared_load", off) if op == 0x69 else ("shared_store", off, values[1]))
                        if sweep and op == 0x19:
                            require(writers.get(off, start) == start and not readers.get(off, set())-{start},
                                    "unfenced sweep atomic")
                            shared[off], result[i] = sweep.atomic(counts["barriers"], start+i, off, w >> 24 & 15,
                                                                  values[1], shared.get(off), lane_stores)
                            atomic_bins.add(off)
                            counts["shared_atomics"] += 1
                            continue
                        if sweep:
                            require(off+width <= 28160, "sweep shared access outside tile")
                        if op == 0x19:
                            permitted = (counts["barriers"] == 2 if digits else
                                         access.shared_histogram and off//1024 == start//32)
                            require(permitted and off in shared
                                    and off not in writers and off not in readers and values[1] == 1,
                                    "invalid shared histogram increment")
                            atomic_bins.add(off)
                            shared[off] = (shared[off]+1) & MASK
                            counts["shared_adds"] += 1
                            # The return value depends on lane order. Reject any use.
                            result[i] = None
                            continue
                        require(off not in atomic_bins, "unfenced shared atomic access")
                        if image_ops:
                            event = ("shared", off, op == 0x29, counts["barriers"])
                            require(width == 4 and next(image_ops[i], None) == event, "wrong shared tile access")
                        if box:
                            module.shared(counts["barriers"], off, width, op == 0x29)
                        if packed_tile:
                            packed_tile.access(counts["barriers"], start+i, off, width, op == 0x29)
                        if access.byte_shared:
                            # Track ownership and initialization per byte when
                            # different passes access the same tile at different widths.
                            span = range(off, off+width)
                            require(all(writers.get(j, start) == start for j in span), "unfenced shared write")
                            if width == 1:
                                counts["byte_stores" if op == 0x29 else "byte_loads"] += 1
                            elif width == 2:
                                counts["half_stores" if op == 0x29 else "half_loads"] += 1
                            if op == 0x29:
                                require(lane_stores.isdisjoint(span), "simultaneous shared stores")
                                lane_stores.update(span)
                                for j in span:
                                    require(not readers.get(j, set()) - {start}, "unfenced shared read")
                                    writers[j] = start
                                    shared[j] = (values[1] >> (8*(j-off))) & 255
                            else:
                                for j in span:
                                    readers.setdefault(j, set()).add(start)
                                    require(j in shared, "uninitialized shared read")
                                result[i] = int.from_bytes(bytes(shared[j] for j in span), "little")
                            continue
                        if width == 1:
                            require(publication and off == 0 and not initializing,
                                    "unsupported shared byte access")
                            if op == 0x29:
                                require(start+i == 0 and group[0] in publication.arrivals
                                        and values[1] & 255 == publication.arrivals.index(group[0]),
                                        "invalid last-block flag")
                                values[1] &= 255
                                counts["flags"] += 1
                        elif publication and not initializing:
                            require(off >= 16, "word aliases last-block flag")
                        # The serial replay would otherwise hide cross-warp
                        # conflicts in the interval between two CTA barriers.
                        require(writers.get(off, start) == start, "unfenced shared write")
                        if op == 0x29:
                            require(not readers.get(off, set()) - {start}, "unfenced shared read")
                            require(off not in lane_stores, "simultaneous shared stores")
                            lane_stores.add(off)
                            writers[off] = start
                            shared[off] = values[1]
                            continue
                        readers.setdefault(off, set()).add(start)
                        require(off in shared, "uninitialized shared read")
                        value = shared[off]
                    elif op == 0x32:
                        value = sum(1 << j for j in active if inputs[0][j])
                    elif op == 0x6f:
                        if i in absent:
                            result[i] = INACTIVE
                            continue
                        value = inputs[0][sources[i]]
                        require(value not in (None, INACTIVE), "uninitialized shuffle source")
                    else:
                        value = alu(op, w, *values) if values else w
                    result[i] = value & MASK
                if dst is not None:
                    regs[dst] = result
                    if access.paired_sum and op == 5:
                        regs[dst+1] = upper
            pc = next_pc
        raise ValueError("G13 execution budget exceeded")

    for z, y, x in product(range(grid[2]), range(grid[1]), reversed(range(grid[0])) if reverse else range(grid[0])):
        group = (x, y, z)
        shared, writers, readers = {}, {}, {}
        atomic_bins = set()
        initializing = zero_shared
        warps = [warp(group, start, shared, writers, readers)
                 for start in range(0, math.prod(block), 32)]
        if (compressor or staged) and reverse:
            warps.reverse()
        while True:
            barriers = {next(warp_iter, None) for warp_iter in warps}
            require(len(barriers) == 1, "warps do not converge at the same barrier")
            if None in barriers:
                require(not initializing, "missing shared initialization barrier")
                break
            if initializing:
                require(len(shared)*(1 if access.byte_shared else 4) == shared_bytes,
                        "incomplete shared initialization")
                counts["zeroed_words"] += shared_bytes//4
                initializing = False
            if tile:
                tile.barrier()
            if digits and counts["barriers"] == 0:
                require(len(shared) == 1024 and not any(shared.values()), "uninitialized radix bins")
            writers.clear()
            readers.clear()
            atomic_bins.clear()
            counts["barriers"] += 1
    if access.paired_sum:
        require(not unread_pairs, "incomplete paired reduction")
    if split_tile:
        require(counts["barriers"] == 3 and counts["shared_fences"] == 40
                and all(next(events, None) is None for events in transfers), "incomplete split tile")
    if tile:
        if sweep:
            require(len(tile.cleared) == 3072 and counts["device_fences"] == 152,
                    "incomplete sweep initialization or fences")
        else:
            require(len(loaded) == len(required)//4 and counts["device_fences"] == 8*counts["barriers"]
                    and counts["barriers"] == (55 if "w" in ranges else 42), "incomplete radix replay")
        require(counts["frame_peak"] == tile.frame_stride and tile.reads and tile.writes
                and tile.param_reads, "incomplete radix replay")
        counts.update(tile_loads=tile.reads, tile_stores=tile.writes, tile_peak=tile.peak,
                      param_loads=tile.param_reads)
    if access.denoising:
        require(counts["exp2"] == 64*exponentials and counts["load"] == 64*samples*7
                and counts["store"] == 64 and counts["barriers"] == int(shared_filter)
                and counts["shared_high_water"] == shared_bytes, "incomplete filter replay")
    if box:
        module.finish(counts)
    if callback:
        require(not callback_words and counts["load"] == 128*9*7 and counts["store"] == 128,
                "incomplete Sobel callbacks")
    if generator:
        require(counts["store"] == 96 and not counts["load"], "incomplete direction outputs")
    if inverse:
        require(counts["store"] == counts["load"] == 32, "incomplete central quantiles")
    if bodies or generator or ray or filter3d or bilateral:
        require(not any(constant_reads.values()), "incomplete constant reads")
    if bilateral:
        require(counts["exp2"] == 32*9 and counts["load"] == 32*10*7 and counts["store"] == 32,
                "incomplete bilateral filter")
    if filter3d:
        require(counts["header_reads"] == 128 and counts["load"] == 2944 and counts["store"] == 32,
                "incomplete volume filter")
    if convolve:
        conv.finish(counts)
    if ray:
        expected_reads = Counter()
        for lane, n in enumerate(samples):
            expected_reads[lane, "x"] = 8*n
            expected_reads[lane, "t" if layers else "y"] = (8 if layers else 6)*n
        require(counts["rsqrt"] == counts["store"] == 32
                and traffic == expected_reads, "incomplete ray traversal")
        counts["ray_samples"] = sum(samples)
    if transfer:
        require(counts["header_reads"] == counts["store"] == 4*math.prod(block)
                and counts["load"] == (232 if table else 110) and counts["exp2"] == (16 if table else 0),
                "incomplete transfer replay")
    if row_scan:
        require(counts["barriers"] == 3 and counts["zeroed_words"] == 128
                and counts["up"] == 20 and counts["xor"] == 84 and counts["store"] == 1536,
                "incomplete row scan")
    if column_scan:
        require(counts["barriers"] == 406 and counts["up"] == 3232
                and counts["load"] == counts["store"] == 32*1080,
                "incomplete column scan")
    if vector:
        vector.finish(counts)
    if fft:
        fft.finish()
    if image_ops:
        require(all(next(it, None) is None for it in image_ops)
                and counts["barriers"] == int(row["kernel"] == image_math.POST), "incomplete image replay")
    if lookups:
        require(all(next(it, None) is None for it in lookups), "incomplete bindless texture access")
    if sobol:
        require(all(next(it, None) is None for it in sobol), "incomplete Sobol state initialization")
    if rendezvous:
        rendezvous.finish()
        require(counts["barriers"] == 4 and counts["backedges"] == 1, "incomplete reduction")
    if columns:
        columns.finish()
    if pixels:
        pixels.finish()
    if refinement:
        refinement.finish()
    if packed_tile:
        packed_tile.finish(counts["barriers"])
    if coefficients:
        counts["constant_reads"] = coefficients.finish()
        expected_barriers = 3 if not coefficients.quantize else int(row["kernel"] == dct.SHORT)
        require(counts["barriers"] == expected_barriers and counts["store"] == 64
                and counts["load"] == (64 if coefficients.quantize else 448)
                and counts["shared_high_water"] == shared_bytes, "incomplete DCT tile")
    if digits:
        digits.finish(shared)
        require(counts["shared_adds"] == 8192 and counts["barriers"] == 4,
                "invalid histogram increments or barriers")
    if log:
        counts["record_sha256"] = reference.digest(log.complete())
        message = log.message if groups else log.item.message
        counts["message_sha256"] = reference.digest(message.encode())
        if groups:
            require(counts["barriers"] == 11 and counts["warp_sync"] == 8,
                    "incomplete rank sum synchronization")
    if buckets:
        buckets.finish()
        absent = 32 if partition else 16 if buckets.filter else 0
        require(counts["inactive_broadcasts"] == absent,
                "unexpected absent sources in grouped broadcast")
    elif network:
        network.finish(counts)
    elif sweep:
        sweep.finish(counts)
    elif flow:
        if jacobi:
            require(counts["barriers"] == 1 and counts["shared_high_water"] == 2172
                    and counts["store"] == 384 and flow_reads == {"u": 268, "v": 268,
                                                                 "dx": 192, "dy": 384, "dt": 192},
                    "incomplete Jacobi update")
        else:
            require(not counts["barriers"] and counts["store"] == 96
                    and flow_reads == {"x": 5472, "y": 5472}, "incomplete derivatives")
    elif control:
        control.finish()
    elif cache:
        require(counts["shared_resets"] == counts["barriers"] == 2 and counts["shared_adds"] == 6,
                "incomplete cache counters")
    elif interval:
        require(counts["store"] == 5 and module.args == set(range(0, 36, 4)), "incomplete Newton replay")
    elif pi:
        require(counts["store"] == 24 and counts["atomic"] == 1 and next(points, None) is None,
                "incomplete XORWOW trace")
    elif compaction:
        compaction.finish(counts)
        if eigen_partition:
            require(all(next(events, None) is None for events in module.reads), "incomplete partition arguments")
    elif bisect:
        require(counts["shared_fences"] == counts["barriers"] == (49 if name == eigen.SMALL else 21)
                and counts["exchanges"] == (5 if name == eigen.SMALL else 14)
                and all(next(events, None) is None for events in lane_events), "incomplete bisection trace")
    elif bodies:
        require(counts["shared_fences"] == counts["barriers"] == 2 and counts["shared_high_water"] == bodies
                and counts["rsqrt"] == (4 if bodies == 32 else 0)
                and all(next(events, None) is None for events in lane_events), "incomplete two-body trace")
    elif grid_trace:
        grid_trace.finish()
    elif black:
        require(next(options, None) is None, "incomplete option pricing replay")
    elif solver:
        solver.finish()
    elif cubes:
        require(counts["shared_fences"] == counts["barriers"] == int(name != marching.CLASSIFY)
                and all(next(stream, None) is None for stream in voxel_events), "incomplete voxel trace")
    elif checks:
        source_bytes = sum(end-start for k, (start, end) in ranges.items() if k in ("x", "y", "keys"))
        require(source_bytes > 0 and len(loaded)*4 == source_bytes, "incomplete sweep input coverage")
        counts["unique_inputs"] = len(loaded)
    if cub and cub.indirect:
        require(cub.reads > 0, "missing indirect CUB loads")
        counts["param_loads"] = cub.reads
    if large:
        require(len(large.loaded) == 8002, "incomplete parameter and constant reads")
    if init_rng:
        require(counts["store"] == 27 and counts["load"] == 5
                and all(next(events, None) is None for events in rng_events), "incomplete XORWOW states")
    if private:
        require(counts["atomic"] == 596 and next(atomic_events, None) is None, "incomplete private atomics")
    if isolated:
        require(counts["sc_exchanges"] == (10 if lane_op == "sc_add" else 20)
                and counts["device_fences"] == (3 if lane_op == "sc_add" else 6),
                "incomplete isolated atomic fences")
    if access.two_warp_scan:
        require(counts["barriers"] == 2 and counts["inactive_broadcasts"] == 60
                and counts["load"] == counts["store"] == 64, "incomplete two-warp scan")
    if access.shared_histogram:
        require(counts["shared_adds"] == 4*counts["load"], "missing histogram increments")
    if publication:
        require(publication.reset and counts["flags"] == 2 and counts["atomic"] == 3,
                "incomplete two-block retirement")
    if tree:
        binomial.finish()
        require(counts["exp2"] == 2049 and counts["barriers"] == 4096
                and counts["shared_fences"] == 4*4096, "incomplete option tree")
    if price:
        require(counts["exp2"] == 256 and counts["barriers"] == 3 and counts["shared_fences"] == 64
                and all(next(events, None) is None for events in prices), "incomplete option pricing replay")
    if paths:
        require(counts["exp2"] == (6 if path32 else 0)
                and all(next(events, None) is None for events in path_trace), "incomplete path trace")
    if lane_events and not (bodies or bisect):
        require(counts["shared_fences"] == counts["barriers"] == 4
                and all(next(events, None) is None for events in lane_events), "incomplete reduction trace")
    if staged:
        staged.finish(counts, shared)
    if compressor:
        compressor.finish(counts)
    if draw:
        draw.finish(counts)
    if access.read_once:
        input_bytes = sum(end-start for k, (start, end) in ranges.items() if k != "z")
        # Every load above is word-aligned, in bounds and unique.
        require(input_bytes > 0 and len(loaded)*4 == input_bytes, "incomplete reduction inputs")
    if access.single_tile_scan:
        require(counts["barriers"] == 4 and len(loaded) == 1509, "incomplete single-tile scan")
        counts["unique_inputs"] = len(loaded)
    require(touched == required, "partial output coverage")
    require(mem == expected, "final silicon replay disagrees with expected arena")
    require(bytes.fromhex(row["cpu_output_hex"]) == mem == bytes.fromhex(row["sim_output_hex"]),
            "CPU, Tier-1 and silicon replay differ")
    return dict(instructions=len(ops)+int(entry != 0), si_sha256=reference.digest(code), **counts)
