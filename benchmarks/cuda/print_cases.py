"""One-lane CUDA device printf and graph condition checks."""
from dataclasses import dataclass
import re
import struct

GRAPH = "3_CUDA_Features_graphConditionalNodes_graphConditionalNodes"
SIMPLE = "0_Introduction_simplePrintf_simplePrintf"
FORMATS = (
    "GPU: Handle set to %d\n",
    "GPU: Hello from the GPU! The condition was true.\n",
    "GPU: doWhileEmptyKernel()\n",
    "GPU: counter = %d\n",
    "GPU: capturedWhileEmptyKernel()\n",
    "GPU: Hello from the GPU! The condition was false.\n",
    *(f"GPU: Hello from switchGraphKernel{letter}(), running on the GPU!\n" for letter in "CDEF"),
)
SIMPLE_FORMAT = "[%d, %d]:\t\tValue is:%d\n"


@dataclass(frozen=True)
class PrintCase:
    entry: str
    index: int
    values: tuple = ()
    stem: str = GRAPH

    @property
    def formats(self):
        return (SIMPLE_FORMAT,) if self.stem == SIMPLE else FORMATS

    @property
    def message(self):
        return self.formats[self.index] % self.values

    def inputs(self):
        case = dict(grid=[1, 1, 1], block=[1, 1, 1], params=[],
                    bufs={"z": {"u32": [123, 456]}}, check={"buf": "z", "u32": [123, 456]})
        if self.stem == SIMPLE:
            case["params"] = [{"i32": -19}]
        elif self.index == 0:
            case.update(params=[{"buf": "x"}, {"buf": "z"}],
                        bufs={"x": {"u32": [3]}, "z": {"u32": [99]}},
                        check={"buf": "z", "u32": list(self.values)})
        elif self.index == 3:
            # The counter changes too. Prefill the condition, require its store
            # during replay and check the counter against the decremented value.
            x = 1 if self.values == (0,) else 7
            case.update(params=[{"buf": "z"}, {"buf": "w"}],
                        bufs={"z": {"u32": [x]}, "w": {"u32": [x-1]}},
                        check={"buf": "z", "u32": [x-1]})
        return case


LITERALS = {
    "if_true": PrintCase("_Z14ifGraphKernelCv", 1),
    "if_false": PrintCase("_Z14ifGraphKernelDv", 5),
    "do_body": PrintCase("_Z18doWhileEmptyKernelv", 2),
    "captured_body": PrintCase("_Z24capturedWhileEmptyKernelv", 4),
    **{f"switch_{letter}": PrintCase(f"_Z18switchGraphKernel{letter}v", i)
       for i, letter in enumerate("CDEF", 6)},
}
CONDITIONS = {
    "if_handle": PrintCase("_Z14ifGraphKernelAPcy", 0, (1,)),
    "switch_handle": PrintCase("_Z18switchGraphKernelAPcy", 0, (3,)),
    "do_counter": PrintCase("_Z17doWhileLoopKernelPcy", 3, (0,)),
    "captured_counter": PrintCase("_Z19capturedWhileKernelPcy", 3, (7,)),
}
PRINTS = LITERALS | CONDITIONS | {"printf": PrintCase("_Z18simplePrintfKerneli", 0, (0, 0, -19), SIMPLE)}


def verify_strings(module, label):
    """Allow only the contiguous, byte-aligned format strings from the reviewed module."""
    formats = GROUP_FORMATS if label == "groups" else PRINTS[label].formats
    if label == "groups":
        lines = [line for line in module.splitlines() if line.startswith(b".global ")]
        if len(lines) != 4 or not re.fullmatch(rb"\.global \.align 1 \.b8 _\w+iter_swapE\[1\];", lines[0]):
            raise ValueError("invalid group string prefix")
        module = module.replace(lines[0], b"", 1)
    arrays = re.findall(rb"^\.global \.align 1 \.b8 \$str(?:\$\d+)?\[(\d+)\] = \{([^}]+)\};$",
                        module, re.M)
    if len(arrays) != len(formats) or module.count(b".global .align") != len(arrays):
        raise ValueError("unexpected printf global layout")
    for (size, raw), text in zip(arrays, formats, strict=True):
        expected = text.encode()+b"\0"
        if int(size) != len(expected) or bytes(map(int, raw.split(b","))) != expected.rstrip(b"\0"):
            raise ValueError("unexpected device format string")


class PrintLog:
    """Check a single atomic reservation followed by the exact record fields."""

    def __init__(self, label, case, messages):
        self.item = PRINTS[label]
        if case != self.item.inputs() or messages != [self.item.message]:
            raise ValueError("unexpected device printf case or message")
        sizes = [len(t.encode())+1 for t in self.item.formats]
        self.start = (sum(sizes)+15) & ~15
        self.dynamic = (self.start+4+16*1024+255) & ~255
        self.fields = [sum(sizes[:self.item.index]), *(v & 0xffffffff for v in self.item.values)]
        self.reserved = False
        self.stored = set()

    def access(self, offset, width, opcode, kind, value):
        if width != 4 or offset % 4:
            raise ValueError("misaligned printf operation")
        if opcode == 0x15:
            if self.reserved or offset != self.start or kind != 0 or value != 1:
                raise ValueError("invalid printf reservation")
            self.reserved = True
            return 0
        slot = (offset-self.start-4)//4
        if (opcode != 0x45 or not self.reserved or not 0 <= slot < len(self.fields)
                or slot in self.stored or value != self.fields[slot]):
            raise ValueError("invalid printf field")
        self.stored.add(slot)

    def complete(self):
        if not self.reserved or len(self.stored) != len(self.fields):
            raise ValueError("incomplete printf record")
        return struct.pack(f"<{1+len(self.fields)}I", 1, *self.fields)


GROUP_ENTRY = "_Z8cgkernelv"
GROUP_MODULE = "0_Introduction_simpleCooperativeGroups_simpleCooperativeGroups"
GROUP_FORMATS = (
    " Sum of all ranks 0..%d in threadBlockGroup is %d (expected %d)\n\n",
    " Now creating %d groups, each of size 16 threads:\n\n",
    "   Sum of all ranks 0..15 in this tiledPartition16 group is %d (expected %d)\n",
)


def group_case():
    return dict(block=[32, 1, 1], grid=[1, 1, 1], params=[], dynamic_shared=128,
                bufs={"z": {"u32": [1234]}}, check={"buf": "z", "u32": [1234]})


def group_messages():
    total, half = sum(range(32)), sum(range(16))
    return [GROUP_FORMATS[0] % (31, total, total), GROUP_FORMATS[1] % 2,
            *[GROUP_FORMATS[2] % (half, half)]*2]


def group_events():
    """Track every partial rank sum across block and warp synchronization."""
    for size in (32, 16):
        ranks = [lane % size for lane in range(32)]
        step = size//2
        while step:
            for lane, rank in enumerate(ranks):
                yield "shared", lane, 4*lane, rank
            yield "fence", size == 32
            for lane in range(32):
                if lane % size < step:
                    yield "shared", lane, 4*(lane+step), None
                    ranks[lane] += ranks[lane+step]
            yield "fence", size == 32
            step //= 2
        if size == 32:
            yield "reserve", 0
            for slot, word in enumerate((1, 31, ranks[0], 496)):
                yield "field", 0, slot, word
            yield "reserve", 0
            yield "field", 0, 0, 67
            yield "field", 0, 1, 2
            yield "fence", True
        else:
            for lane in (0, 16):
                yield "reserve", lane
            for slot in range(3):
                for lane in (0, 16):
                    yield "field", lane, slot, (119, ranks[lane], 120)[slot]


class GroupLog:
    """The two tile leaders reserve interchangeable, identical records."""

    dynamic = 16640
    start = 208

    def __init__(self, case, messages, reverse):
        if case != group_case() or messages != group_messages():
            raise ValueError("unexpected group launch or printf messages")
        self.events = group_events()
        self.image = [0]*17
        self.records = {}
        self.reverse = reverse
        self.message = "".join(messages)

    def event(self, *actual):
        expected = next(self.events, None)
        if expected != actual:
            raise ValueError(f"group expected {expected}, got {actual}")

    def access(self, offset, width, opcode, kind, value, lane):
        if width != 4 or offset % 4:
            raise ValueError("misaligned group log access")
        if opcode == 0x15:
            if offset != self.start or kind != 0 or value != 1:
                raise ValueError("invalid group reservation")
            self.event("reserve", lane)
            record = self.image[0]
            self.image[0] += 1
            if self.reverse and record >= 2:
                record = 5-record
            self.records[lane] = record
            return record
        if opcode != 0x45 or lane not in self.records:
            raise ValueError("missing group reservation")
        index = (offset-self.start)//4
        field = index-1-4*self.records[lane]
        self.event("field", lane, field, value)
        self.image[index] = value

    def complete(self):
        if next(self.events, None) is not None or self.image[0] != 4:
            raise ValueError("incomplete group reduction")
        return struct.pack("<17I", *self.image)
