"""Standalone sort kernels from cdpAdvancedQuicksort and their expected pair accesses."""
from collections import defaultdict

MODULE = "3_CUDA_Features_cdpAdvancedQuicksort_cdpBitonicSort"
SHARED = "_Z11bitonicsortPjS_jj"
GLOBAL = "_Z15big_bitonicsortPjS_S_jj"
SENTINEL = 0xffffffff


def fixtures(run):
    keys = [(i*i+17*i+5) % 79 for i in range(47)]
    keys[3], keys[18], keys[46] = 0xfffffffe, 0, 0x80000000
    run(SHARED, ["x", "z", 3, 47],
        {"x": {"u32": [991, 992, 993]+keys}, "z": {"u32_fill": [0xdeadbeef, 52]}},
        [0xdeadbeef]*3+sorted(keys)+[0xdeadbeef]*2, block=[64, 1, 1], grid=[1, 1, 1])
    run(GLOBAL, ["z", "z", "w", 0, 47], {"z": {"u32": keys}, "w": {"zeros": 68}},
        sorted(keys), check_buffers={"w": {"u32": [SENTINEL]*17}}, block=[32, 1, 1], grid=[1, 1, 1])


class Network:
    """One warp sorts 47 keys and 17 padding words in 21 disjoint pairing stages."""

    def __init__(self, case):
        if (case["params"] != [{"buf": "z"}, {"buf": "z"}, {"buf": "w"}, {"u32": 0}, {"u32": 47}]
                or set(case["bufs"]) != {"z", "w"} or case["bufs"]["w"] != {"zeros": 68}
                or case["check_buffers"] != {"w": {"u32": [SENTINEL]*17}}):
            raise ValueError("invalid bitonic input")
        data = case["bufs"]["z"]["u32"]+[SENTINEL]*17
        if len(data) != 64:
            raise ValueError("wrong bitonic tile size")
        self.pending = defaultdict(list)
        self.writes = set(range(47, 64))
        for lane in range(17):
            self.pending[0, lane].append((47+lane, SENTINEL))
        stage = 0
        for size in (2, 4, 8, 16, 32, 64):
            step = size//2
            while step:
                stage += 1
                for left in range(64):
                    right = left ^ step
                    if right < left:
                        continue
                    ops = self.pending[stage, left % 32]
                    ops.extend(((right, None), (left, None)))
                    a, b = data[left], data[right]
                    if (a < b if left & size else a > b):
                        ops.extend(((right, a), (left, b)))
                        data[left], data[right] = b, a
                        self.writes.update((left, right))
                step //= 2
        if data != sorted(data):
            raise ValueError("incomplete bitonic network")

    def access(self, stage, lane, key, offset, width, store):
        index = offset//4+(47 if key == "w" else 0)
        ops = self.pending.get((stage, lane))
        if width != 4 or offset % 4 or not ops or ops.pop(0) != (index, store):
            raise ValueError("wrong bitonic lane, phase or word")

    def finish(self, counts):
        if counts["barriers"] != 22 or any(self.pending.values()):
            raise ValueError("incomplete bitonic pair accesses")
