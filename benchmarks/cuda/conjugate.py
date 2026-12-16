"""One exact conjugate-gradient iteration on a positive definite CSR system."""
import struct

import grid_barrier

BLOCK = "gpuConjugateGradient"
DEVICE = "multiGpuConjugateGradient"
LABELS = {"block": BLOCK, "device": DEVICE}


def module(name):
    sample = "conjugateGradientMulti"+("Device" if name == DEVICE else "Block")+"CG"
    return "4_CUDA_Libraries_"+sample+"_"+sample


def case(name):
    if name not in LABELS.values():
        raise ValueError("unexpected conjugate gradient kernel")
    peer = name == DEVICE
    # A = 2I. The multi-device entry initializes x and b itself, whereas
    # the multi-block entry starts from a signed, nonzero estimate.
    direction = [1 if peer or i % 2 == 0 else -1 for i in range(32)]
    initial = [v/4 for v in direction]
    rhs = [1.5*v for v in direction]
    bufs = {"rows": {"u32": list(range(33))}, "cols": {"u32": list(range(32))},
            "val": {"f32": [2]*32}, "z": {"f32": initial}, "ax": {"zeros": 128},
            "p": {"zeros": 128}, "r": {"f32": rhs}, "dot": {"zeros": 8}, "sync": {"zeros": 8}}
    params = [{"buf": k} for k in ("rows", "cols", "val", "z", "ax", "p", "r", "dot")]
    params.extend([{"u32": 32}, {"u32": 32}, {"f32": .00001}])
    launch = dict(grid=[1]*3, block=[32, 1, 1], dynamic_shared=8, grid_sync="sync",
                  params=params, bufs=bufs)
    if peer:
        bufs["flags"] = {"zeros": 4}
        params.append({"fields": [{"buf": "flags"}, {"u32": 1}, {"u32": 0}]})
        launch.update(globals={"grid_dot_result": {"zeros": 8}},
                      check_globals={"grid_dot_result": {"zeros": 8}})
    # Initial residual = p, p.A.p = 64, alpha = 32/64, final residual = 0.
    solution = [v*(.5 if peer else .75) for v in direction]
    return dict(launch, check={"buf": "z", "f32": solution, "max_ulp": 0},
                check_buffers=dict(ax={"f32": [2*v for v in direction]}, r={"f32": [0]*32},
                                   p={"f32": direction}, dot={"u32": [0, 0]},
                                   sync={"u32": [0, 0 if peer else 0x80000000]}))


def events(peer):
    """Match the memory and synchronization order of one warp."""
    def vector(phase, key, scale=None, offset=0):
        for lane in range(32):
            address = 4*lane+offset
            if scale is None:
                yield phase, key, lane, address, "load", None
            else:
                value = -scale if not peer and lane % 2 else scale
                word = struct.unpack("<I", struct.pack("<f", value))[0]
                yield phase, key, lane, address, "store", word

    def scalar(phase, key, value=None, lanes=1):
        for half in range(2):
            word = None if value is None else struct.unpack("<II", struct.pack("<d", value))[half]
            for lane in range(lanes):
                if key == "shared":
                    yield phase, key, lane, 4*half, word
                else:
                    yield phase, key, lane, 4*half, "load" if word is None else "store", word

    def params(phase, offsets):
        for offset in offsets:
            for lane in range(32):
                yield phase, "params", lane, offset

    def sync(phase, group=True):
        yield from grid_barrier.barrier(phase)
        yield from grid_barrier.toggle(phase+1)
        if peer and group:
            # One device, rank zero. No flags are touched. The system
            # fence still exchanges the separate sequential-consistency token.
            yield phase+2, "device", 1
            yield phase+2, "token", 0
            yield phase+2, "device", 1
            yield from grid_barrier.barrier(phase+2)
            final = grid_barrier.toggle(phase+3)
            for event in final:
                if phase == 9 and event[1] == "shared_fence":
                    yield from params(12, [72])
                yield event

    def multiply(phase, first):
        for offset in ((4, 0) if first or peer else (0, 4)):
            yield from vector(phase, "rows", offset=offset)
        for key in ("cols", "z" if first else "p", "val"):
            yield from vector(phase, key)
        yield from vector(phase, "ax", (0 if peer else .5) if first else 2)
        if not first:
            yield from scalar(phase, "dot", 0)
        yield from sync(phase, not first)

    def add(phase, key, value):
        yield phase, "lock", 1
        yield phase, "device", 1
        yield from scalar(phase, key)
        yield from scalar(phase, key, value)
        yield phase, "device", 1
        yield phase, "lock", 0

    def reduce(phase, value):
        for key in (("ax", "p") if value == 64 else ("r",)):
            yield from vector(phase, key)
        for step in (phase, phase+1):
            if step != phase:
                yield from scalar(step, "shared")
            for delta in (16, 8, 4, 2, 1):
                for _ in range(2):
                    yield step, "xor", 32, delta
                    yield step, "ballot", 32
            if step == phase:
                yield from scalar(step, "shared", value)
                yield from grid_barrier.barrier(step)
        yield from add(phase+1, "grid" if peer else "dot", value)
        yield from sync(phase+1, False)
        if peer:
            yield from scalar(phase+3, "grid")
            yield from add(phase+3, "dot", value)
            yield from scalar(phase+3, "grid", 0)
            yield from sync(phase+3)

    if peer:
        yield from params(0, (*range(0, 64, 4), 68, 88, 92, 80, 84))
        yield from vector(0, "r", 1)
        yield from vector(0, "z", 0)
        yield from sync(0, False)
    start = 2 if peer else 0
    yield from multiply(start, True)
    yield from vector(start+2, "r")
    yield from vector(start+2, "ax")
    yield from vector(start+2, "r", 1)
    yield from sync(start+2, False)
    yield from reduce(start+4, 32)
    copy = 13 if peer else 7
    yield from scalar(copy, "dot", lanes=32)
    yield from vector(copy, "r")
    yield from vector(copy, "p", 1)
    yield from sync(copy)
    yield from multiply(17 if peer else 9, False)
    yield from reduce(21 if peer else 11, 64)
    update = 28 if peer else 14
    yield from scalar(update, "dot", lanes=32)
    for key, scale in (("p", None), ("z", None), ("z", .5 if peer else .75),
                       ("ax", None), ("r", None), ("r", 0)):
        yield from vector(update, key, scale)
    yield from sync(update)
    reset = 32 if peer else 16
    yield from scalar(reset, "dot", 0)
    yield from sync(reset)
    yield from reduce(36 if peer else 18, 0)
    yield from scalar(43 if peer else 21, "dot", lanes=32)


class Replay:
    def __init__(self, peer, size):
        self.peer = peer
        self.base = 256 if peer else 0
        self.constant = (self.base+size+12+255) & ~255
        self.params = self.constant+256
        self.words = [self.params, 0, 0, 0, self.constant, 0]
        self.pending = events(peer)
        self.held = 0
        self.grid = [0, 0]

    def arguments(self, abi, ranges):
        pointers = [self.base+ranges[k][0] for k in ("rows", "cols", "val", "z", "ax", "p", "r", "dot")]
        self.data = struct.pack("<8Q2If4xQ2I", *pointers, 32, 32, .00001, self.base+ranges["flags"][0], 1, 0)
        if not (abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["scratch_stride"] == abi["cta_stride"] == 0
                and abi["arena_bytes"] == self.params+len(self.data)):
            raise ValueError("invalid single-device peer arguments")

    def event(self, *actual):
        expected = next(self.pending, None)
        if expected != actual:
            raise ValueError(f"conjugate gradient expected {expected}, got {actual}")

    def exchange(self, phase, lane, address, value):
        if lane == 0 and address == self.constant-12 and value == 0:
            self.event(phase, "token", value)
            return 0
        if lane or address != self.constant-4 or value != 1-self.held:
            raise ValueError("invalid conjugate gradient lock exchange")
        self.event(phase, "lock", value)
        old, self.held = self.held, value
        return old

    def global_word(self, phase, lane, address, value):
        self.event(phase, "grid", lane, address, "load" if value is None else "store", value)
        if value is not None:
            self.grid[address//4] = value
        return self.grid[address//4]

    def finish(self):
        if self.held or any(self.grid) or next(self.pending, None) is not None:
            raise ValueError("incomplete conjugate gradient iteration")
