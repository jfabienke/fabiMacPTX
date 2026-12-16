"""Independent, single-owner heap and shared placement fixtures for newdelete."""
import hashlib
import re
import struct

MODULE = "3_CUDA_Features_newdelete_newdelete"
CREATE = "_Z12vectorCreatePP9ContainerIiEi"
PUSH = "_Z13containerFillPP9ContainerIiE"
POP = "_Z16containerConsumePP9ContainerIiEPi"
DELETE = "_Z15containerDeletePP9ContainerIiE"
INT = "_Z12placementNewPi"
COMPLEX = "_Z13complexVectorPi"
NAMES = (CREATE, PUSH, POP, DELETE, INT, COMPLEX)
HEAP = 208  # Four 48-byte vtables and one byte, aligned to 16.
SIZE = 64 + 16*65536
OBJECT = HEAP+64+65536
DATA = OBJECT+65536
MASK = 0xffffffff


def image(words):
    return {"__kir_heap": {"zeros": SIZE, "u32_at": {str(i): v for i, v in words.items()}}}


def fixtures(run):
    # Occupy slot zero and retain markers at both ends of the arena.
    reserved = {0: 1, 16: 0xcafe, SIZE//4-1: 0xfeed}
    obj = (OBJECT-HEAP)//4
    data = (DATA-HEAP)//4
    empty = reserved | {1: 1, 2: 1, obj: 64, obj+4: DATA, obj+6: MASK}
    ptr = [OBJECT, 0]
    single = dict(block=[1, 1, 1], grid=[1, 1, 1])
    run(CREATE, ["z", 16], {"z": {"zeros": 8}}, ptr, **single,
        module_globals=image(reserved), check_globals=image(empty))
    # A nonempty stack distinguishes the top from the first element.
    stack = empty | {obj+6: 1, data: 17, data+1: 39, data+2: 73}
    run(PUSH, ["z"], {"z": {"u32": ptr}}, ptr, **single,
        module_globals=image(stack), check_globals=image(stack | {obj+6: 2, data+2: 0}))
    run(POP, ["p", "z"], {"p": {"u32": ptr}}, [73], **single,
        module_globals=image(stack | {obj+6: 2}), check_globals=image(stack))
    run(DELETE, ["z"], {"z": {"u32": ptr}}, ptr, **single,
        module_globals=image(stack), check_globals=image(stack | {1: 0, 2: 0, obj: 16}))
    for name in (INT, COMPLEX):
        run(name, ["z"], {"z": {"u32": [99]}}, [0], **single)


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def verify_tables(source):
    """Check ID order and byte offsets independently of the linker's symbol map."""
    functions = re.findall(rb"(?m)^\.func\s+(?:\([^)]*\)\s+)?(\w+)\(", source)
    tables = re.findall(rb"(?m)^\.global \.align 8 \.u64 (\w+)\[6\] = \{([^}]+)\};", source)
    require(len(functions) == 12 and len(tables) == 4 and source.count(b"\n.global ") == 5
            and re.search(rb"(?m)^\.global \.align 1 \.b8 \w+\[1\];", source), "unexpected vtable layout")
    for i, (symbol, words) in enumerate(tables):
        ty = b"i" if i < 2 else b"13ComplexType_t"
        owner = (b"6Vector" if i % 2 else b"9Container")+b"I"+ty+b"E"
        suffix = [b"D1Ev", b"D0Ev"]
        if i % 2:
            suffix += [b"4pushEi", b"3popERi"] if i == 1 else [b"4pushES0_", b"3popERS0_"]
        methods = [b"_ZN"+owner+s for s in suffix]
        first = 6*(i//2)+2*(i % 2)
        require(symbol == b"_ZTV"+owner and functions[first:first+len(methods)] == methods
                and words.split(b", ") == [b"0", b"0", *methods]+[b"0"]*(4-len(methods)),
                "unexpected virtual method order")


def heap_image(binding):
    require(set(binding) == {"__kir_heap"}, "unexpected static allocation")
    spec = binding["__kir_heap"]
    require(set(spec) == {"zeros", "u32_at"} and spec["zeros"] == SIZE
            and isinstance(spec["u32_at"], dict), "invalid heap size or initializer")
    result = bytearray(SIZE)
    for key, word in spec["u32_at"].items():
        index = int(key)
        require(str(index) == key and 0 <= index < SIZE//4 and type(word) is int and 0 <= word <= MASK,
                "invalid heap initializer")
        struct.pack_into("<I", result, 4*index, word)
    return result


def events(name):
    """Transfers in program order. Atomic operands are (new, compare) for CAS."""
    if name == CREATE:
        for slot in (0, 1):
            yield "cas", HEAP+4*slot, 1, 0
            yield "acquire"
        yield "store", OBJECT, 64
        yield "store", OBJECT+4, 0
        yield "store", OBJECT+24, MASK
        for slot in (0, 1, 2):
            yield "cas", HEAP+4*slot, 1, 0
            yield "acquire"
        yield "store", OBJECT+16, DATA
        yield "store", OBJECT+20, 0
        yield "z", 0, OBJECT
        yield "z", 4, 0
        return
    if name in (INT, COMPLEX):
        vector = 4128 if name == INT else 16416
        table = 64 if name == INT else 160
        tag = 0x20000000
        for off, word in [(0, table), (4, 0), (24, MASK), (16, 32), (20, tag), (vector, 0), (vector+4, tag)]:
            yield "shared_store", off, word
        for method in (16, 24):
            yield "sync"
            for off in (vector, vector+4, 0, 4):
                yield "shared_load", off
            yield "load", table+method
            yield "load", table+method+4
            yield "shared_load", 16
            yield "shared_load", 20
            if method == 24:
                yield "shared_load", 24
            yield "shared_add", 24, 1 if method == 16 else MASK
            for off in range(32, 36 if name == INT else 48, 4):
                yield ("shared_store", off, 0) if method == 16 else ("shared_load", off)
        yield "z", 0, 0
        return
    # Dereference the object and virtual method pointers.
    param = "p" if name == POP else "z"
    yield param, 0, None
    yield param, 4, None
    method = {PUSH: 80, POP: 88, DELETE: 72}[name]
    for off in (OBJECT, OBJECT+4, method, method+4):
        yield "load", off
    if name == DELETE:
        yield "store", OBJECT, 64
        yield "store", OBJECT+4, 0
    yield "load", OBJECT+16
    yield "load", OBJECT+20
    if name == PUSH:
        yield "add", OBJECT+24, 1
        yield "store", DATA+8, 0
    elif name == POP:
        yield "load", OBJECT+24
        yield "add", OBJECT+24, MASK
        yield "load", DATA+8
        yield "z", 0, 73
    else:
        yield "release"
        yield "cas", HEAP+8, 0, 1
        yield "store", OBJECT, 16
        yield "store", OBJECT+4, 0
        yield "release"
        yield "cas", HEAP+4, 0, 1


class Replay:
    base = (HEAP+SIZE+255) & ~255

    def __init__(self, name, case):
        self.name = name
        self.pending = events(name)
        self.shared_bytes = {INT: 4136, COMPLEX: 16424}.get(name, 0)
        self.loops = {CREATE: [1, 2], COMPLEX: [24, 24]}.get(name)
        params = [{"buf": "z"}]
        ptr = {"u32": [OBJECT, 0]}
        buffers = {"z": {"u32": [99]} if self.shared_bytes else ptr}
        if name == CREATE:
            params.append({"u32": 16})
            buffers = {"z": {"zeros": 8}}
        elif name == POP:
            params.insert(0, {"buf": "p"})
            buffers = {"p": ptr, "z": {"u32_fill": [0xdeadbeef, 1]}}
        require(name in NAMES and case["params"] == params and case["bufs"] == buffers
                and ("globals" in case) == ("check_globals" in case) == (not self.shared_bytes),
                "unexpected device vector bindings")
        self.heap = self.expected = None
        if not self.shared_bytes:
            self.heap = heap_image(case["globals"])
            self.expected = heap_image(case["check_globals"])
        self.table = {off+8*i: n+i for off, n in [(64, 3), (160, 9)] for i in range(4)}
        self.table.update({off+4: 0 for off in self.table})

    def event(self, actual):
        require(next(self.pending, None) == actual, "unexpected device vector access")

    def memory(self, off, op, kind, operands, counts):
        if op == 5:
            self.event(("load", off))
            if off in self.table:
                counts["vtable_words"] += 1
                return self.table[off]
        require(self.heap is not None and HEAP <= off <= HEAP+SIZE-4 and off % 4 == 0,
                "invalid heap word")
        start = off-HEAP
        old = struct.unpack_from("<I", self.heap, start)[0]
        if op == 5:
            counts["heap_loads"] += 1
            return old
        if op == 0x45:
            new = operands[0]
            self.event(("store", off, new))
            counts["heap_stores"] += 1
        elif kind == 3:
            source, compare = operands
            self.event(("cas", off, source, compare))
            new = source if old == compare else old
            counts["claims" if source else "releases"] += int(old == compare)
            counts["occupied"] += int(old != compare)
        else:
            require(kind == 0, "invalid vector atomic")
            self.event(("add", off, operands[0]))
            new = (old+operands[0]) & MASK
            counts["heap_adds"] += 1
        struct.pack_into("<I", self.heap, start, new)
        return old

    def finish(self, counts):
        require(next(self.pending, None) is None and self.heap == self.expected,
                "incomplete device vector replay or incorrect heap")
        if self.heap is not None:
            counts["heap_sha256"] = hashlib.sha256(self.heap).hexdigest()
