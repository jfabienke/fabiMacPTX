"""One-warp controls for the 512-column CUDA Graphs Jacobi kernels."""
import struct

MODULE = "3_CUDA_Features_jacobiCudaGraphs_jacobi"
FINAL = "_Z10finalErrorPdS_"
UPDATE = "_Z12JacobiMethodPKfPKdfPdS3_S3_"


def doubles(values):
    packed = struct.pack(f"<{len(values)}d", *values)
    return {"u32": list(struct.unpack(f"<{len(values)*2}I", packed))}


def case(name):
    x = [1+(i % 7-3)/8 for i in range(512)]
    # Start with a nonzero accumulator so overwriting it fails the check.
    bufs = {"x": doubles(x), "z": doubles([3.])}
    launch = dict(grid=[1, 1, 1], block=[32, 1, 1], bufs=bufs)
    if name == FINAL:
        error = sum(abs(v-1) for v in x)
        return dict(launch, params=[{"buf": "x"}, {"buf": "z"}], dynamic_shared=8,
                    check={"buf": "z", **doubles([3+error])})
    if name != UPDATE:
        raise ValueError("unexpected Jacobi kernel")
    # Row i couples the diagonal to column 511-i in a different lane.
    # Choose the right hand side for a known, signed Jacobi step.
    dx = [(i-3)/8 for i in range(8)]
    y = [x[i]+dx[i] for i in range(8)]
    a = [2. if j == i else .25 if j == 511-i else 0. for i in range(8) for j in range(512)]
    b = [2*y[i]+.25*x[511-i] for i in range(8)]
    bufs.update(a={"f32": a}, b=doubles(b), y={"zeros": 64})
    params = [{"buf": "a"}, {"buf": "b"}, {"f32": .01}, *({"buf": k} for k in "xyz")]
    return dict(launch, params=params, check={"buf": "z", **doubles([3+sum(map(abs, dx))])},
                check_buffers={"y": doubles(y)})


def words(phase, key, lanes, offset, store=False, wide=True):
    """Issue a single SIMD transfer per 32-bit half, low word first."""
    for half in ((0, 4) if wide else (0,)):
        for lane in range(lanes):
            yield phase, key, lane, offset(lane)+half, store


def reduction(phase, lanes):
    for delta in (16, 8, 4, 2, 1):
        if delta < lanes:
            for _ in range(2):
                yield phase, "down", lanes, delta
                yield phase, "ballot", lanes


def add(phase, key, offset):
    # A single lane owns the entire critical section. No contender or
    # retry is permitted. Shared sums also require threadgroup fences.
    yield phase, "exchange", 1
    for before in (True, False):
        yield phase, "device", 1
        if key == "shared":
            yield phase, "shared_fence", 1
        if before:
            for store in (False, True):
                yield from words(phase, key, 1, lambda i: offset, store)
    yield phase, "exchange", 0


def barrier(phase):
    yield phase, "shared_fence", 32
    yield phase, "barrier"


def events(update):
    """Enumerate all memory and synchronization events in warp issue order."""
    for start in range(0, 512, 32):
        yield from words(0, "x", 32, lambda i: 8*(start+i))
        if update:
            yield from words(0, "shared", 32, lambda i: 8*(start+i), True)
    if update:
        yield from words(0, "b", 8, lambda i: 8*i)
        yield from words(0, "shared", 8, lambda i: 4096+8*i, True)
        yield from barrier(0)
        for row in range(8):
            for start in range(0, 512, 32):
                yield from words(1, "a", 32, lambda i: 4*(512*row+start+i), wide=False)
                yield from words(1, "shared", 32, lambda i: 8*(start+i))
            yield from reduction(1, 32)
            yield from add(1, "shared", 4096+8*row)
        yield from barrier(1)
        yield from words(2, "a", 8, lambda i: 4*513*i, wide=False)
        yield from words(2, "shared", 8, lambda i: 4096+8*i)
        yield from words(2, "shared", 8, lambda i: 8*i)
        yield from words(2, "y", 8, lambda i: 8*i, True)
        yield from reduction(2, 8)
        yield from add(2, "z", 0)
    else:
        yield from reduction(0, 32)
        yield from words(0, "shared", 1, lambda i: 0, True)
        yield from barrier(0)
        yield from words(1, "shared", 1, lambda i: 0)
        yield from reduction(1, 32)
        yield from add(1, "z", 0)


class Replay:
    def __init__(self, name, launch, constant):
        if launch != case(name):
            raise ValueError("unreviewed Jacobi launch")
        self.update = name == UPDATE
        self.pending = events(self.update)
        self.lock = constant-4
        self.held = 0

    def event(self, *actual):
        expected = next(self.pending, None)
        if expected != actual:
            raise ValueError(f"Jacobi expected {expected}, got {actual}")

    def exchange(self, phase, lane, address, kind, value):
        if lane or address != self.lock or kind != 2 or value != 1-self.held:
            raise ValueError("invalid Jacobi lock exchange")
        self.event(phase, "exchange", value)
        old, self.held = self.held, value
        return old

    def finish(self):
        if self.held or next(self.pending, None) is not None:
            raise ValueError("incomplete Jacobi replay")
