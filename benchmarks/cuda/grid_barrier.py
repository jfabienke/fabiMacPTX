"""One-CTA controls for the CUDA cooperative grid barrier."""
import struct

REDUCTION = "reduceSinglePassMultiBlockCG"
REDUCTION_MODULE = "2_Concepts_and_Techniques_reductionMultiBlockCG_reductionMultiBlockCG"


def reduction():
    # Two signed inputs per lane, all sums exactly representable. One
    # participant adds 2^31 to the counter, toggling its phase exactly once.
    return dict(block=[32, 1, 1], grid=[1, 1, 1], dynamic_shared=256, grid_sync="sync",
                params=[{"buf": "a"}, {"buf": "z"}, {"u32": 64}],
                bufs={"a": {"f32": [i-30 for i in range(64)]},
                      "sync": {"zeros": 8}, "z": {"zeros": 4}},
                check={"buf": "z", "f32": [96.], "max_ulp": 0},
                check_buffers={"sync": {"u32": [0, 0x80000000]}})


def barrier(phase):
    yield phase, "shared_fence", 32
    yield phase, "barrier"


def toggle(phase):
    # With one CTA, the release increment is 0x80000000. Only lane zero
    # updates the counter. Its first acquire must observe the changed bit.
    yield phase, "device", 1
    yield phase, "sync", 0, 4, "add", 0x80000000
    yield phase, "sync", 0, 4, "load", None
    yield phase, "device", 1
    yield from barrier(phase)


def reduction_events():

    def doubles(phase, lanes, value=None):
        for half in range(2):
            for lane in range(lanes):
                word = None if value is None else struct.unpack("<II", struct.pack("<d", value(lane)))[half]
                yield phase, "shared", lane, lane*8+half*4, word

    yield from doubles(0, 32, lambda i: 0)
    for start in (0, 32):
        for lane in range(32):
            yield 0, "a", lane, 4*(start+lane), "load", None
    yield from doubles(0, 32, lambda i: 2*i-28)
    yield from barrier(0)
    yield from doubles(1, 32)
    for delta in (16, 8, 4, 2, 1):
        for _ in range(2):
            yield 1, "xor", 32, delta
    yield from doubles(1, 32, lambda i: 96)
    yield from barrier(1)
    yield from doubles(2, 1)
    yield from doubles(2, 1, lambda i: 96)
    yield from barrier(2)
    yield from doubles(3, 1)
    yield 3, "z", 0, 0, "store", 0x42c00000
    yield from barrier(3)
    yield from toggle(4)


NORMALIZE = "_Z28normVecByDotProductAWBarrierPfS_Pdi"
REPEATS = [1]+[0]*8+[55, 0, 108, 108, 1]
NORMALIZE_MODULE = "0_Introduction_simpleAWBarrier_simpleAWBarrier"


def normalize():
    # The signed vectors have dot product 64. Both divide by the exact
    # square root, 8. Two grid phase changes must restore the counter.
    data = [1, 2, -1, -2]*16+[2, 0, -2, 0]*16
    return dict(block=[32, 1, 1], grid=[1, 1, 1], dynamic_shared=256, grid_sync="sync",
                split_barrier="collective",
                params=[{"buf": "a"}, {"buf_at": ["a", 256]}, {"buf": "z"}, {"u32": 64}],
                bufs={"a": {"f32": data}, "sync": {"zeros": 8}, "z": {"zeros": 8}},
                check={"buf": "z", "u32": [0, 0x40200000]},
                check_buffers={"a": {"f32": [x/8 for x in data]}, "sync": {"u32": [0, 0]}})


def normalize_events(case):
    def reduce(phase):
        for delta in (16, 8, 4, 2, 1):
            for _ in range(2):
                yield phase, "down", 32, delta

    yield from barrier(0)
    for start in (256, 0, 384, 128):
        for lane in range(32):
            yield 1, "a", lane, start+lane*4, "load", None
    for phase in (1, 4):
        if phase == 4:
            for off in (0, 4):
                yield phase, "z", 0, off, "load", None
        yield from reduce(phase)
        # 64.0 before the square root, then 8.0. Both are binary64.
        yield phase, "shared", 0, 16, 0
        yield phase, "shared", 0, 20, 0x40500000
        yield from barrier(phase)
        for off in (16, 20):
            yield phase+1, "shared", 0, off, None
        yield from reduce(phase+1)
        yield phase+1, "z", 0, 0, "store", 0
        yield phase+1, "z", 0, 4, "store", 0x40500000 if phase == 1 else 0x40200000
        yield from barrier(phase+1)
        yield from toggle(phase+2)
    for off in (0, 4):
        for lane in range(32):
            yield 7, "z", lane, off, "load", None
    for start in (0, 256, 128, 384):
        for lane in range(32):
            yield 7, "a", lane, start+lane*4, "load", None
        for lane in range(32):
            value = case["bufs"]["a"]["f32"][start//4+lane]/8
            yield 7, "a", lane, start+lane*4, "store", struct.unpack("<I", struct.pack("<f", value))[0]


class Replay:
    def __init__(self, case, normalization=False):
        if normalization and case == normalize():
            self.events = normalize_events(case)
            return
        if normalization or case != reduction():
            raise ValueError("unreviewed grid launch")
        self.events = reduction_events()

    def event(self, *actual):
        expected = next(self.events, None)
        if expected != actual:
            raise ValueError(f"grid expected {expected}, got {actual}")

    def finish(self):
        if next(self.events, None) is not None:
            raise ValueError("incomplete grid barrier")
