"""One 4×4 DXT1 block with an exact two-color encoding."""
import struct

MODULE = "5_Domain_Specific_dxtc_dxtc"
ENTRY = "_Z8compressPKjS0_P5uint2i"
REPEATS = [[24]*8+[384, 15, 72, 2], [0]*8+[360, 15, 48, 2]]


def permutations():
    # Enumerate ordered partitions of the sorted pixels. The three-color
    # table is also the prefix of the four-color search. Reproduce the
    # sample's padding so every lane sees its original candidate indices.
    words = []
    for i in reversed(range(16)):
        for j in range(16 if i else 15, i-1, -1):
            words.append(sum((0 if t < i else 2 if t < j else 1) << (2*t) for t in range(16)))
    words.extend([0x000aa555]*9)
    for i in reversed(range(16)):
        for j in range(16 if i else 15, i-1, -1):
            for k in range(16 if j else 15, j, -1):
                words.append(sum((0 if t < i else 2 if t < j else 3 if t < k else 1) << (2*t)
                                 for t in range(16)))
    return words+[0x00aaff55]*49


def case():
    # Red and black are exactly representable in RGB565. The alternating
    # endpoint selectors pack as four copies of 0b01000100.
    return dict(grid=[1]*3, block=[64, 1, 1],
                params=[{"buf": k} for k in ("a", "x", "z")]+[{"u32": 0}],
                bufs={"a": {"u32": permutations()}, "x": {"u32": [0xff0000ff, 0xff000000]*8},
                      "z": {"zeros": 8}}, check={"buf": "z", "u32": [0xf800, 0x44444444]})


TABLES = {
    "kColorMetric": struct.pack("<3f", 1, 1, 1),
    "alphaTable4": struct.pack("<4f", 9, 0, 6, 3),
    "alphaTable3": struct.pack("<4f", 4, 0, 2, 2),
    "prods4": struct.pack("<4I", 9 << 16, 9 << 8, 0x40102, 0x10402),
    "prods3": struct.pack("<4I", 4 << 16, 4 << 8, 0x40101, 0x10401),
}
CONSTANTS = b"".join(TABLES.values())


def verify_tables(module):
    declarations = [line.strip() for line in module.splitlines() if line.strip().startswith(b".const")]
    expected = []
    for name, data in TABLES.items():
        values = ", ".join(map(str, data.rstrip(b"\0")))
        expected.append(f".const .align 4 .b8 {name}[{len(data)}] = {{{values}}};".encode())
    if declarations != expected:
        raise ValueError("unexpected DXT1 constant tables")


def transfers(lane):
    if lane < 16:
        yield 0, "x", lane*4, None
    for index in range(lane, 992, 64):
        yield 1, "a", index*4, None
    if lane == 43:
        yield 16, "z", 0, 0xf800
        yield 16, "z", 4, 0x44444444


def shared_events(lane):
    """Match the 16-lane PCA and sort, then both warps' candidate searches."""
    if lane < 16:
        color = 1344+12*lane
        total = 1536+12*lane
        rank = 1728+4*lane
        for offset in range(0, 12, 4):
            yield 0, 0, color+offset, True
        for address, write in ((color, False), (total, True)):
            for offset in range(0, 12, 4):
                yield 0, 1, address+offset, write
        for fence, delta in enumerate((8, 4, 2, 1), 2):
            other = 1536+12*(lane ^ delta)
            for address in (other+4, other+8, total, other):
                yield 0, fence, address, False
            yield 0, fence, total, True
            for offset in (4, 8):
                yield 0, fence, total+offset, False
                yield 0, fence, total+offset, True
        for base in (1536, color):
            for offset in range(0, 12, 4):
                yield 0, 6, base+offset, False
        for offset in range(0, 24, 4):
            yield 0, 6, 24*lane+offset, True
        for fence, delta in enumerate((8, 4, 2, 1), 7):
            if lane < delta:
                for address in range(24*lane, 24*(lane+1), 4):
                    yield 0, fence, address, False
                    yield 0, fence, address+24*delta, False
                    yield 0, fence, address, True
        for offset in (4, 0, 8, 12, 16, 20):
            yield 0, 11, offset, False
        for offset in range(0, 12, 4):
            yield 0, 12, color+offset, False
        yield 0, 12, 384+4*lane, True
        for address in (384, 384+4*lane, *range(388, 448, 4)):
            yield 0, 13, address, False
        yield 0, 13, rank, True
        for previous in range(lane):
            yield 0, 14+previous, rank, False
            yield 0, 14+previous, 1728+4*previous, False
            if lane % 2 == previous % 2:
                yield 0, 14+previous, rank, True
        for offset in range(0, 12, 4):
            yield 0, 30, color+offset, False
        yield 0, 31, rank, False
        sorted_lane = lane//2+(0 if lane % 2 else 8)
        for offset in range(0, 12, 4):
            yield 0, 31, 1344+12*sorted_lane+offset, True
    for address in (*range(1536, 1548, 4), *range(1344, 1536, 4)):
        yield 1, 0, address, False
    for index in range(lane, 160, 64):
        yield 1, 0, 448+4*index, True
    for address in range(1344, 1536, 4):
        yield 2, 0, address, False
    for index in range(lane, 160, 64):
        yield 2, 0, 448+4*index, False
    yield 2, 0, 1792+4*lane, True
    yield 2, 0, 1088+4*lane, True


def tournament(errors):
    """Reconstruct each min comparison from the 64 pre-reduction scores."""
    indices = list(range(64))
    events = [[] for _ in indices]
    for phase, delta in enumerate((32, 16, 8, 4, 2, 1)):
        step = 3+phase*2
        updated = indices.copy()
        for lane, winner in enumerate(indices):
            trace = events[lane]
            trace.append((step, 1792+4*lane, None))
            other = lane+delta
            if other < 64:
                trace.extend([(step, 1792+4*other, None), (step, 1088+4*other, None)])
                candidate = indices[other]
                if errors[candidate] < errors[winner]:
                    updated[lane] = candidate
                    word = struct.unpack("<I", struct.pack("<f", errors[candidate]))[0]
                    trace.extend([(step+1, 1792+4*lane, word), (step+1, 1088+4*lane, candidate)])
        indices = updated
    if indices[0] != 43:
        raise ValueError("wrong DXT1 partition winner")
    for trace in events:
        trace.append((15, 1088, None))
    events[43].extend((16, off, None) for off in range(1728, 1792, 4))
    return [iter(trace) for trace in events]


class Replay:
    stride = 5756

    def __init__(self, abi, ranges, size):
        self.constant = (size+12+255) & ~255
        self.params = self.constant+256
        self.frames = self.params+256
        self.words = [self.params, 0, 0, 0, self.constant, 0, self.frames, 0]
        self.data = struct.pack("<3QI", *(ranges[key][0] for key in "axz"), 0)
        if not (abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["scratch_stride"] == self.stride and abi["cta_stride"] == 0
                and abi["arena_bytes"] == self.frames+64*self.stride):
            raise ValueError("invalid DXT1 scratch layout")
        self.slots = [[None]*(self.stride//4) for _ in range(64)]
        self.loads = [transfers(i) for i in range(64)]
        self.shared = [shared_events(i) for i in range(64)]
        self.scores = [None]*64
        self.reduction = None
        self.tile_fences = 0

    def memory(self, lane, address, reg, store, counts):
        if address % 4:
            raise ValueError("unaligned DXT1 word")
        if reg == 8:
            at = address-self.frames-self.stride*lane
            if not 0 <= at < self.stride:
                raise ValueError("cross-lane DXT1 spill")
            if store is not None:
                self.slots[lane][at//4] = store
                counts["frame_stores"] += 1
                return None
            value = self.slots[lane][at//4]
            if value is None:
                raise ValueError("uninitialized DXT1 spill")
            counts["frame_loads"] += 1
            return value
        if reg != 4 or store is not None:
            raise ValueError("invalid DXT1 read-only operand")
        if self.params <= address < self.params+len(self.data):
            counts["param_loads"] += 1
            return struct.unpack_from("<I", self.data, address-self.params)[0]
        if self.constant <= address < self.constant+len(CONSTANTS):
            counts["constant_reads"] += 1
            return struct.unpack_from("<I", CONSTANTS, address-self.constant)[0]
        raise ValueError("unbound DXT1 read")

    def access(self, phase, lane, offset, value):
        if phase < 3:
            fence = self.tile_fences if not phase else 0
            if next(self.shared[lane], None) != (phase, fence, offset, value is not None):
                raise ValueError(f"invalid DXT1 tile access at {phase}/{fence} lane {lane} offset {offset}")
            if phase == 2 and offset == 1792+4*lane:
                self.scores[lane] = struct.unpack("<f", struct.pack("<I", value))[0]
            if phase == 2 and offset == 1088+4*lane and value != lane:
                raise ValueError("incorrect DXT1 initial index")
            return
        if self.reduction is None:
            if None in self.scores:
                raise ValueError("incomplete DXT1 scores")
            self.reduction = tournament(self.scores)
        if next(self.reduction[lane], None) != (phase, offset, value):
            raise ValueError("wrong DXT1 reduction")

    def finish(self, counts):
        if not (self.reduction and self.tile_fences == 31 and counts["barriers"] == 16
                and counts["shared_fences"] == 32 and counts["shared_high_water"] == 2048
                and counts["constant_reads"] == 37056 and counts["param_loads"] == 323
                and counts["frame_loads"] == 1658425 and counts["frame_stores"] == 1351437
                and all(next(it, None) is None for it in self.loads+self.shared+self.reduction)):
            raise ValueError("incomplete DXT1 replay")
