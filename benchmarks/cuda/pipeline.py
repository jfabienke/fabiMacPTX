"""Transfers of a single-stage tile with one producer and eight consumer warps."""
import struct

REPEATS = [[0]*11 for _ in range(8)] + [[0]*4+[7, 4]+[0]*5]


def elections():
    # Match the low and high halves of the pipeline address in all lanes.
    yield "ballot", 32
    yield "ballot", 32
    for source in range(32):
        for _ in range(2):
            yield "broadcast", source


def events(lane, case, last):
    if lane == 0:
        yield 0, "shared", 8256, 0
    if lane == 256:
        for event in elections():
            yield 1, *event
        yield 1, "add", 8256, 32
    if lane == 0:
        yield 2, "shared", 8256, None
        for stage in range(8192, 8256, 16):
            for offset, value in ((8, 0), (12, 256), (0, 0), (4, 32)):
                yield 2, "shared", stage+offset, value
        yield 2, "shared", 8256, 288
    if lane >= 256:
        yield 3, "shared", 8204, None
        for i in range(lane-256, 256, 32):
            for key, base in (("x", 0), ("y", 4096)):
                yield 3, key, i*4, None
                word = struct.unpack("<I", struct.pack("<f", case["bufs"][key]["f32"][i]))[0]
                yield 3, "shared", base+4*i, word
        if lane == 256:
            yield 3, "fence", 32
        yield 3, "shared", 8196, None
    else:
        yield 4, "shared", 8196, None
        y, x = divmod(lane, 16)
        for k in range(16):
            yield 4, "shared", 4096+64*k+4*x, None
            yield 4, "shared", 64*y+4*k, None
        yield 4, "shared", 8204, None
        word = struct.unpack("<I", struct.pack("<f", case["check"]["f32"][lane]))[0]
        yield 5, "z", lane*4, word
    if lane % 32 == 0:
        for event in elections():
            yield 5, *event
        yield 5, "fence", 1
        yield 5, "token"
        yield 5, "fence", 1
        yield 5, "add", 8256, 0xffffffe0
        yield 5, "fence", 1
        if lane == last:
            for address in range(8192, 8256, 4):
                yield 5, "shared", address, 0


class Replay:
    def __init__(self, case, reverse):
        self.events = [events(i, case, 0 if reverse else 256) for i in range(288)]

    def event(self, lane, *actual):
        expected = next(self.events[lane], None)
        if expected != actual:
            raise ValueError(f"pipeline lane {lane} expected {expected}, got {actual}")

    def finish(self, counts, shared):
        if not (counts["shared_high_water"] == 8260 and counts["barriers"] == 5
                and counts["shared_fences"] == 45 and counts["shared_adds"] == 10
                and counts["load"] == 512 and counts["store"] == 256
                and all(shared.get(off) == 0 for off in range(8192, 8260, 4))
                and all(next(seq, None) is None for seq in self.events)):
            raise ValueError("incomplete pipeline replay")
