"""Checked two-tile reductions from the original CUDA Samples PTX."""
import struct

SIZES = (128, 256, 512, 1024)


def entry(kind, threads):
    return f"_Z20multi_warp_cg_reduceI{kind}Lm{threads}ELm{threads//2}EEvPT_S1_j"


def pack(kind, values):
    if kind == "d":
        return {"u32": [w for v in values for w in struct.unpack("<II", struct.pack("<d", v))]}
    return {"f32" if kind == "f" else "u32": values}


def cases():
    for threads in SIZES:
        n = threads*2
        # Both halves contribute, with distinct totals for every warp.
        # All intermediate sums remain exactly representable even in FP32.
        values = [i*7 % 43 + 1 + (i//32)*3 for i in range(n)]
        for kind in ("i", "f", "d"):
            yield entry(kind, threads), dict(
                grid=[1, 1, 1], block=[threads, 1, 1], dynamic_shared=128,
                bufs={"x": pack(kind, values), "z": {"zeros": 8 if kind == "d" else 4}},
                params=[{"buf": "x"}, {"buf": "z"}, {"u32": n}],
                check={"buf": "z", "max_ulp": 0, **pack(kind, [sum(values)])},
                warp_rendezvous="ordered")


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


class Replay:
    """Independent expected shared words, indexed by barrier phase and lane."""
    def __init__(self, name, case):
        matches = [(k, t) for t in SIZES for k in "ifd" if entry(k, t) == name]
        require(len(matches) == 1, "unexpected rendezvous kernel")
        kind, threads = matches[0]
        self.threads = threads
        self.tile = threads//64
        self.stride = 8 if kind == "d" else 4
        require(case["grid"] == [1, 1, 1] and case["block"] == [threads, 1, 1]
                and case["dynamic_shared"] == 128 and case["warp_rendezvous"] == "ordered"
                and set(case["bufs"]) == {"x", "z"} and case["params"] == [
                    {"buf": "x"}, {"buf": "z"}, {"u32": 2*threads}], "invalid tile launch")
        self.shared = set()
        self.fences = set()
        self.inputs = set()
        self.outputs = set()
        self.scratch = 31*1024+32
        totals = []
        for start in range(0, threads, 32):
            # Sum the input pair belonging to each lane, independently
            # of the shuffle tree used to evaluate the compiled version.
            totals.append(sum(1 + (7*i) % 43 + 3*(i//32)
                              for t in range(start, start+32) for i in (t, t+threads)))
        require(len(set(totals)) == len(totals), "ambiguous warp partials")
        self.totals = totals

        def transfer(phase, lane, offset, value=None):
            data = struct.pack("<"+{"i": "I", "d": "d", "f": "f"}[kind], value or 0)
            for i in range(0, self.stride, 4):
                word = None if value is None else int.from_bytes(data[i:i+4], "little")
                self.shared.add((phase, lane, offset+i, word))

        for warp, total in enumerate(totals):
            for phase in range(4):
                self.fences.add((phase, warp, True))
            for phase in (0, 1):
                self.fences.add((phase, warp, False))
            offset = self.scratch+8*warp
            transfer(1, warp*32, offset, total)
            tile_start = warp//self.tile*self.tile
            elected = tile_start+self.tile-1
            lane = elected*32+warp-tile_start
            transfer(2, lane, offset)
            transfer(2, lane, offset, sum(totals[tile_start:elected+1]))
            if warp == elected:
                self.fences.add((2, warp, False))
            if warp == tile_start:
                output = warp//self.tile*self.stride
                transfer(3, 32*warp, offset)
                transfer(3, 32*warp, output, sum(totals[warp:elected+1]))
                transfer(4, 0, output)
        for i in range(0, 2*threads*self.stride, 4):
            self.inputs.add((i//self.stride % threads, i))
        self.outputs = set(range(0, self.stride, 4))

    def memory(self, phase, lane, key, offset, write):
        if write:
            require(phase == 4 and lane == 0 and key == "z" and offset in self.outputs,
                    "invalid reduction output")
            self.outputs.remove(offset)
        else:
            require(phase == 1 and key == "x" and (lane, offset) in self.inputs, "invalid reduction input")
            self.inputs.remove((lane, offset))

    def access(self, phase, lane, offset, word):
        event = phase, lane, offset, word
        require(event in self.shared, f"unexpected shared reduction access {event}")
        self.shared.remove(event)

    def fence(self, phase, warp, active, sync):
        key = phase, warp, sync
        require(key in self.fences and len(active) == 32, f"invalid reduction fence {key}")
        self.fences.remove(key)

    def finish(self):
        require(not (self.shared or self.fences or self.inputs or self.outputs), "incomplete reduction replay")
