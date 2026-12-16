"""Dyadic intervals that converge exactly after four or five bisections."""
import struct

SMALL = "_Z12bisectKernelPfS_jS_S_PjS0_ffjjf"
ONE = "_Z30bisectKernelLarge_OneIntervalsPfS_jjS_S_Pjf"
MODULE = "2_Concepts_and_Techniques_eigenvalues_bisect_"


def one():
    # The eigenvalues of [[a,b],[b,a]] are a-b and a+b. With a=2.03125,
    # neither interval encounters a zero pivot before reaching width 1/16.
    return dict(block=[2, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf_at": ["b", 4]}, {"u32": 2}, {"u32": 2},
                        {"buf": "z"}, {"buf": "r"}, {"buf": "c"}, {"f32": 0.1}],
                bufs={"a": {"f32": [2.03125]*2}, "b": {"f32": [0, 0.5]}, "z": {"f32": [1, 2]},
                      "r": {"f32": [2, 3]}, "c": {"u32": [1, 2]}},
                check={"buf": "z", "f32": [1.53125, 2.53125], "max_ulp": 0})


def small():
    # A single active interval. The matrix entry is the exact eigenvalue.
    return dict(block=[1, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf_at": ["b", 4]}, {"u32": 1},
                        {"buf": "z"}, {"buf": "r"}, {"buf": "w"}, {"buf": "c"},
                        {"f32": 1.}, {"f32": 3.}, {"u32": 0}, {"u32": 1}, {"f32": 0.03125}],
                bufs={"a": {"f32": [2.28125]}, "b": {"f32": [0, 0]}, "z": {"zeros": 4},
                      "w": {"u32": [77]}, "r": {"zeros": 4}, "c": {"zeros": 4}},
                check={"buf": "z", "f32": [2.28125], "max_ulp": 0}, check_buffers={"w": {"u32": [0]}})


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def one_events(lane):
    """Both intervals complete together. Atomic return values are unused."""
    off = 4*lane
    for key in ("z", "r", "c"):
        yield key, 0, off, None
    if not lane:
        yield "shared", 0, 2048, 0
    for phase in (1, 6, 11, 16):
        yield "exchange", phase, 2048, 1
        for key, base, value in (("a", 0, 2.03125), ("b", 1024, 0.5*lane)):
            yield key, phase+1, off, None
            yield "shared", phase+1, base+off, bits(value)
        for word in (0, 1024, 4, 1028):
            yield "shared", phase+2, word, None
        if phase != 16:
            yield "exchange", phase+3, 2048, 0
        yield "shared", phase+4, 2048, None
    yield "z", 21, off, bits(1.53125+lane)


def small_events():
    """Track every scratch location, including the shared interval endpoints."""
    left, right, lo_count, hi_count, queue = (2048*i for i in range(5))
    compact, converged, active, width = range(10244, 10260, 4)
    for off in (queue, left, right, lo_count, hi_count):
        yield "shared", 0, off, 0
    a, b = 1., 3.
    for off, value in ((left, bits(a)), (right, bits(b)), (lo_count, 0), (hi_count, 1),
                       (compact, 0), (active, 1), (width, 1)):
        yield "shared", 1, off, value
    for phase in range(2, 48, 9):
        yield "shared", phase-1, converged, 1
        for off in (active, left, lo_count, hi_count, right):
            yield "shared", phase, off, None
        if a == b:
            yield "shared", phase+1, converged, None
            break
        yield "exchange", phase, converged, 0
        yield "shared", phase+1, converged, None
        yield "shared", phase+2, active, None
        for key, off, value in (("a", left, 2.28125), ("b", right, 0.)):
            yield key, phase+3, 0, None
            yield "shared", phase+3, off, bits(value)
        yield "shared", phase+4, left, None
        yield "shared", phase+4, right, None
        yield "shared", phase+5, active, None
        mid = (a+b)/2
        a, b = (mid, b) if mid < 2.28125 else (a, mid)
        if b-a <= b/32:
            a = b = (a+b)/2
        for off, value in ((queue+4, 0), (lo_count, 0), (hi_count, 1), (left, bits(a)), (right, bits(b))):
            yield "shared", phase+5, off, value
        yield "shared", phase+6, compact, None
        for off, value in ((active, None), (queue+4, None), (active, 1), (width, 1), (compact, 0)):
            yield "shared", phase+7, off, value
    yield "shared", 49, left, None
    yield "z", 49, 0, bits(a)
    yield "shared", 49, lo_count, None
    yield "w", 49, 0, 0


MULTI = "_Z31bisectKernelLarge_MultIntervalsPfS_jPjS0_S_S_S0_S0_S_S0_f"
PARTITION = "_Z17bisectKernelLargePfS_jffjjfPjS0_S_S_S0_S_S_S0_S0_S0_S0_"
LISTS = ("z", "blocks", "single_l", "single_r", "single_pos", "multi_l",
         "multi_r", "multi_lo", "multi_hi", "start", "offset")


def multi():
    # One interval contains both eigenvalues. The first split must compact
    # a second child before the two lanes can refine their halves together.
    return dict(block=[2, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf_at": ["b", 4]}, {"u32": 2},
                        *({"buf": k} for k in ("start", "offset", "left", "right", "lo", "hi", "z", "w")),
                        {"f32": 0.018}],
                bufs={"a": {"f32": [4.03125]*2}, "b": {"f32": [0, 0.5]},
                      "start": {"u32": [0, 1]}, "offset": {"u32": [0]},
                      "left": {"f32": [3]}, "right": {"f32": [5]},
                      "lo": {"u32": [0]}, "hi": {"u32": [2]},
                      "z": {"zeros": 8}, "w": {"zeros": 8}},
                check={"buf": "z", "f32": [3.53125, 4.53125], "max_ulp": 0},
                check_buffers={"w": {"u32": [1, 2]}})


def partition():
    # Two lanes split [1,5] twice. The first children occupy slots 0 and
    # 1. Their siblings occupy slots 2 and 3. Every interval is a singleton.
    rank = [1, 3, 2, 4]
    outputs = {"blocks": {"u32": [0]}, "single_l": {"f32": rank},
               "single_r": {"f32": [i+1 for i in rank]}, "single_pos": {"u32": rank},
               "start": {"u32": [0]}, "offset": {"u32": [0]}}
    return dict(block=[2, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf_at": ["b", 4]}, {"u32": 4}, {"f32": 1.}, {"f32": 5.},
                        {"u32": 0}, {"u32": 4}, {"f32": 0.0001}, *({"buf": k} for k in LISTS)],
                bufs={"a": {"f32": [1.25, 2.25, 3.25, 4.25]}, "b": {"f32": [0]*4},
                      **{k: {"u32": [99]*(4 if k.startswith(("single_", "multi_")) else 1)}
                         for k in LISTS}},
                check={"buf": "z", "u32": [4]}, check_buffers=outputs)


def require(valid, message):
    if not valid:
        raise ValueError(message)


class PartitionArgs:
    """Reconstruct the 128-byte argument block, including the interior pointer."""

    def __init__(self, abi, ranges, dynamic_bytes):
        constant = (dynamic_bytes+12+255) & ~255
        self.params = constant+256
        self.words = [self.params, 0, 0, 0, constant, 0]
        self.data = struct.pack("<QQIffIIf11Q", ranges["a"][0], ranges["b"][0]+4,
                                4, 1., 5., 0, 4, 0.0001, *(ranges[k][0] for k in LISTS))
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["scratch_stride"] == abi["cta_stride"] == 0
                and abi["arena_bytes"] == self.params+len(self.data), "invalid partition arguments")
        self.reads = [self.offsets(lane) for lane in (0, 1)]

    @staticmethod
    def offsets(lane):
        for off in (*range(0, 40, 4), *range(112, 128, 4)):
            yield 0, off
        if not lane:
            for off in (48, 52, 40, 44):
                yield 38, off
        for off in (72, 76, 64, 68, 56, 60)*2:
            yield 43, off

    def read(self, phase, lane, address):
        off = address-self.params
        require(next(self.reads[lane], None) == (phase, off), "unexpected partition argument read")
        return struct.unpack_from("<I", self.data, off)[0]


def transfers(split, lane):
    """Check each lane's global matrix tiles, interval bounds and output ranks."""
    if not split and not lane:
        yield 0, "start", 0, None
        yield 0, "start", 4, None
        yield 0, "offset", 0, None
        for key in ("left", "right", "lo", "hi"):
            yield 1, key, 0, None
    for phase in ((4, 6, 14, 16) if split else (4, 13, 21, 29, 37)):
        off = 4*lane + (8 if phase in (6, 16) else 0)
        yield phase, "a", off, None
        yield phase, "b", off, None
    if not split:
        yield 44, "z", lane*4, bits(3.53125+lane)
        yield 44, "w", lane*4, 1+lane
        return
    if lane == 0:
        yield 38, "z", 0, 4
        yield 38, "blocks", 0, 0
    for child in (0, 1):
        off = 4*(lane+2*child)
        rank = 1+lane*2+child
        yield 43, "single_l", off, bits(rank)
        yield 43, "single_r", off, bits(rank+1)
        yield 43, "single_pos", off, rank
    if lane == 0:
        yield 43, "start", 0, 0
        yield 43, "offset", 0, 0


class Compaction:
    """Check tightly bounded, mixed-width scratch and convergence exchanges."""

    def __init__(self, split):
        self.split = split
        self.global_events = [transfers(split, i) for i in (0, 1)]
        self.widths = {}
        self.values = {}
        self.owners = {}
        self.accesses = [0, 0]
        self.exchanges = set()
        # Two child arrays and the exclusive scan have different element
        # widths in the two PTX kernels. Only the first four slots are used.
        if split:
            words = ((0, 4), (2052, 4), (7184, 4), (8228, 3))
            halves = ((4104, 5), (5130, 5), (6156, 5), (7200, 4))
            self.exchanges.add((2, 0, 7188, 0))
            self.exchanges.add((8, 0, 7184, 1))
            for lane in (0, 1):
                self.exchanges.update(((12, lane, 7188, 0), (18, lane, 7184, 1)))
        else:
            words = ((0, 2), (2048, 2), (4096, 2), (6144, 2), (8192, 5), (10244, 6))
            halves = ()
            self.exchanges.update(((2, 0, 10244, 0), (6, 0, 10256, 1)))
            for phase in (11, 19, 27, 35):
                self.exchanges.update((phase, lane, 10244, 0) for lane in (0, 1))
        for width, regions in ((2, halves), (4, words)):
            for start, n in regions:
                self.widths.update((start+i*width, width) for i in range(n))

    def shared(self, phase, lane, off, width, value, exchange):
        require(self.widths.get(off) == width, "invalid compaction scratch location or width")
        token = phase, off
        if exchange:
            event = phase, lane, off, value
            require(event in self.exchanges and off in self.values
                    and self.owners.get(token, "atomic") == "atomic", "invalid convergence exchange")
            self.exchanges.remove(event)
            self.owners[token] = "atomic"
            self.values[off] = value
            return None  # The old value depends on issue order and must not be used.
        previous = self.owners.get(token, (lane, False))
        require(previous != "atomic", "unfenced convergence flag access")
        owner, written = previous
        require(owner == lane or (not written and value is None), "unfenced shared compaction conflict")
        self.owners[token] = lane if owner == lane else None, written or value is not None
        self.accesses[int(value is not None)] += 1
        if value is not None:
            self.values[off] = value & ((1 << (width*8))-1)
            return None
        require(off in self.values, "uninitialized compaction scratch")
        return self.values[off]

    def finish(self, counts):
        require(counts["shared_fences"] == counts["barriers"] == (43 if self.split else 44)
                and self.accesses == ([187, 137] if self.split else [160, 120])
                and not self.exchanges and all(next(events, None) is None for events in self.global_events),
                "incomplete compaction replay")
