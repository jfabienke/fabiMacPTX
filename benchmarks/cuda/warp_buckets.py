"""One-warp filtering, stable bucket placement and signed grouped maxima."""
from itertools import accumulate

MODULE = "3_CUDA_Features_warpAggregatedAtomicsCG_warpAggregatedAtomicsCG"
FILTER = "_Z10filter_arrPiS_PKii"
MAP = "_Z12mapToBucketsPKiPiS1_ii"
MAX = "_Z25calculateMaxInEachBucketsPKiS0_Piii"
NAMES = (FILTER, MAP, MAX)
KEYS = [(i*7+i//5) % 5 for i in range(32)]
VALUES = [(i*37+3) % 67-33 for i in range(32)]
SIGNED = [v if k else -abs(v)-1 for k, v in zip(KEYS, VALUES, strict=True)]


def words(values):
    return [v & 0xffffffff for v in values]


def fixtures(run):
    selected = [v for v in VALUES if v > 0]
    run(FILTER, ["z", "w", "x", 32], {"x": {"u32": words(VALUES)}, "w": {"zeros": 4}},
        selected, check_buffers={"w": {"u32": [len(selected)]}}, block=[32, 1, 1], grid=[1, 1, 1])

    # Preallocate disjoint index ranges with one counter per bucket.
    ends = list(accumulate(KEYS.count(k) for k in range(5)))
    run(MAP, ["x", "z", "w", 32, 5], {"x": {"u32": KEYS.copy()}, "w": {"u32": [0]+ends[:-1]}},
        sorted(range(32), key=KEYS.__getitem__), check_buffers={"w": {"u32": ends}},
        block=[32, 1, 1], grid=[1, 1, 1])

    maxima = [max(v for k, v in zip(KEYS, SIGNED, strict=True) if k == b) for b in range(5)]
    run(MAX, ["x", "y", "z", 32, 5], {"x": {"u32": KEYS.copy()}, "y": {"u32": words(SIGNED)},
        "z": {"u32_fill": [0x80000000, 5]}}, words(maxima), block=[32, 1, 1], grid=[1, 1, 1])


PARTITION_MODULE = "3_CUDA_Features_binaryPartitionCG_binaryPartitionCG"
PARTITION = "_Z20oddEvenCountAndSumCGPiS_S_j"


def partition(run):
    values = [(i*7+11) % 53 for i in range(32)]
    odd = [v for v in values if v & 1]
    run(PARTITION, ["x", "w", "z", 32],
        {"x": {"u32": values}, "z": {"zeros": 8}, "w": {"zeros": 4}},
        [sum(odd), sum(values)-sum(odd)], check_buffers={"w": {"u32": [len(odd)]}},
        block=[32, 1, 1], grid=[1, 1, 1])


class LaneAccess:
    def access(self, lane, key, offset, width, op, kind, value):
        pending = self.pending[lane]
        actual = (key, offset//4, op, kind, None if op == 5 else value)
        if width != 4 or offset % 4 or not pending or pending.pop(0) != actual:
            raise ValueError("unexpected grouped atomic or lane access")

    def finish(self):
        if any(self.pending):
            raise ValueError("incomplete grouped atomic accesses")


class Partition(LaneAccess):
    """Two parity reductions must reconverge after three leader additions."""

    outputs = {"w", "z"}

    def __init__(self, case):
        values = case["bufs"]["x"]["u32"]
        if (len(values) != 32 or case["params"] != [{"buf": "x"}, {"buf": "w"}, {"buf": "z"}, {"u32": 32}]
                or case["bufs"]["w"] != {"zeros": 4} or case["bufs"]["z"] != {"zeros": 8}):
            raise ValueError("unexpected partition layout")
        self.pending = [[("x", i, 5, None, None)] for i in range(32)]
        self.sources = {}
        self.synced = False
        for parity in (0, 1):
            lanes = tuple(i for i, v in enumerate(values) if v % 2 == parity)
            if not lanes:
                raise ValueError("missing parity group")
            self.sources[lanes] = set(range(32))
            leader = self.pending[lanes[0]]
            if parity:
                leader.append(("w", 0, 0x15, 0, len(lanes)))
            leader.append(("z", 1-parity, 0x15, 0, sum(values[i] for i in lanes)))

    def broadcast(self, active, word):
        remaining = self.sources.get(tuple(active))
        source = word >> 28 & 31
        if word >> 38 & 3 or not remaining or source not in remaining:
            raise ValueError("unexpected partition broadcast")
        remaining.remove(source)

    def sync(self, active):
        super().finish()
        if self.synced or tuple(active) != tuple(range(32)) or any(self.sources.values()):
            raise ValueError("incomplete partition reunion")
        self.synced = True

    def finish(self):
        super().finish()
        if not self.synced:
            raise ValueError("missing partition barrier")


class Groups(LaneAccess):
    """Check leader, operand and destination independently of the warp instructions."""

    def __init__(self, name):
        self.filter = name == FILTER
        self.counter = "z" if name == MAX else "w"
        self.outputs = {"z", self.counter}
        self.members = tuple(i for i, v in enumerate(VALUES) if v > 0)
        self.pending = [[("x", i, 5, None, None)] for i in range(32)]
        if name == MAX:
            for i in range(32):
                self.pending[i].append(("y", i, 5, None, None))
        pos = 0
        for bucket in range(1 if self.filter else 5):
            lanes = self.members if self.filter else [i for i, k in enumerate(KEYS) if k == bucket]
            operand = max(SIGNED[i] for i in lanes) & 0xffffffff if name == MAX else len(lanes)
            self.pending[lanes[0]].append((self.counter, bucket, 0x15, 7 if name == MAX else 0, operand))
            if name != MAX:
                for i in lanes:
                    self.pending[i].append(("z", pos, 0x45, None, VALUES[i] if self.filter else i))
                    pos += 1
