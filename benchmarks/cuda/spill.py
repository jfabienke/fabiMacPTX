"""Checked device-backed memory for indirect arguments and single-tile radix sorts."""
import struct


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Frames:
    """One word vector per private slot. Each vector element belongs to one lane."""

    def __init__(self, base, stride):
        self.low = [base+lane*stride & 0xffffffff for lane in range(32)]
        self.high = [(base+lane*stride) >> 32 for lane in range(32)]
        self.slots = [None]*(stride//4)
        self.reads = self.writes = self.peak = 0

    def transfer(self, low, high, indices, active, values, previous):
        require(low == self.low and high == self.high, "cross-lane frame address")
        slot = indices[active[0]]
        full = len(active) == 32
        require(slot is not None and 0 <= slot < len(self.slots) and
                (indices.count(slot) == 32 if full else all(indices[i] == slot for i in active)),
                "invalid frame slot")
        self.peak = max(self.peak, slot+1)
        stored = self.slots[slot]
        if values is None:
            require(stored is not None and (None not in stored if full else
                    all(stored[i] is not None for i in active)), "uninitialized frame read")
            self.reads += len(active)
            if full:
                return stored.copy()
            for i in active:
                previous[i] = stored[i]
            return previous
        require(None not in values if full else all(values[i] is not None for i in active),
                "undefined frame store")
        self.writes += len(active)
        if full:
            self.slots[slot] = values.copy()
        else:
            if stored is None:
                stored = self.slots[slot] = [None]*32
            for i in active:
                stored[i] = values[i]


class RadixTile:
    """One CTA, no static data. Never treat padding or runtime metadata as storage."""
    size = 33856
    stride = (size+255) & ~255

    def __init__(self, abi, case, ranges, dynamic_bytes, frame_stride):
        paired = "w" in ranges
        count = 4864 if paired else 521
        pointers = ["x", "z", "y", "w"] if paired else ["x", "z", None, None]
        require(case["grid"] == [1, 1, 1] and case["block"] == [256, 1, 1]
                and set(ranges) == set(pointers)-{None}
                and all(b-a == 4*count for a, b in ranges.values())
                and case["params"] == [{"buf": k} if k else {"u64": 0} for k in pointers]
                + [{"u64": count}, {"u32": 0}, {"u32": 32}, {"u8": 0}], "invalid radix tile")
        data = struct.pack("<5QIIB", *(ranges[k][0] if k else 0 for k in pointers), count, 0, 32, 0)
        require(0 < frame_stride <= 32768 and frame_stride % 4 == 0, "invalid sort frame")
        self.bind(abi, dynamic_bytes, frame_stride, data, 256)

    def bind(self, abi, dynamic_bytes, frame_stride, data, threads):
        # A 12-byte protected trailer precedes the constant page. Empty
        # constants still reserve one word. Both following regions align to 256.
        self.constant = (dynamic_bytes+12+255) & ~255
        self.params = self.constant+256
        self.shared = self.params+256
        self.private = self.shared+self.stride
        self.frame_stride = frame_stride
        self.data = data
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["cta_stride"] == self.stride and abi["scratch_stride"] == frame_stride
                and abi["arena_bytes"] == self.private + threads*frame_stride, "invalid radix bindings")
        self.words = [self.params, 0, 0, 0, self.constant, 0, self.shared, 0]
        self.tile = bytearray(self.size)
        self.initialized = set()
        self.writers = {}
        self.readers = {}
        self.reads = self.writes = self.param_reads = self.peak = 0

    def barrier(self):
        self.writers.clear()
        self.readers.clear()

    def access(self, lane, offset, width, store=None):
        require(width in (2, 4) and offset % width == 0, "misaligned scratch access")
        if self.params <= offset and offset+width <= self.params+len(self.data):
            require(store is None, "write to indirect parameters")
            self.param_reads += 1
            at = offset-self.params
            return int.from_bytes(self.data[at:at+width], "little")
        at = offset-self.shared
        require(0 <= at and at+width <= self.size, f"out of device tile at {offset}")
        self.peak = max(self.peak, at+width)
        # Track conflicts in halfwords so a word aliases either half.
        for j in range(at, at+width, 2):
            require(self.writers.get(j, lane) == lane, "unfenced device tile write")
            if store is None:
                require(j in self.initialized, "uninitialized device tile read")
                if self.readers.setdefault(j, lane) != lane:
                    self.readers[j] = -1
            else:
                require(self.readers.get(j, lane) == lane, "unfenced device tile read")
                self.writers[j] = lane
                self.initialized.add(j)
        if store is None:
            self.reads += 1
            return int.from_bytes(self.tile[at:at+width], "little")
        self.writes += 1
        self.tile[at:at+width] = store.to_bytes(4, "little")[:width]


class LargeParameters:
    """One lane reads the entire parameter array plus the default entry's constant tail."""

    def __init__(self, abi, case, ranges, dynamic_bytes, count):
        require(case["grid"] == case["block"] == [1, 1, 1] and set(ranges) == {"z"}
                and ranges["z"] == (256, 260) and count in (1024, 8000)
                and len(case["params"]) == 2 and case["params"][1] == {"buf": "z"},
                "invalid parameter sum")
        arg = case["params"][0]
        require(set(arg) == {"bytes"} and len(arg["bytes"]) == count*4, "invalid argument size")
        self.constant = (dynamic_bytes+12+255) & ~255
        self.params = self.constant+27904
        self.data = bytes(arg["bytes"])+struct.pack("<Q", ranges["z"][0])
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["scratch_stride"] == abi["cta_stride"] == 0
                and abi["arena_bytes"] == self.params+len(self.data), "invalid parameter bindings")
        self.words = [self.params, 0, 0, 0, self.constant, 0]
        self.first = self.constant if count == 1024 else self.params
        self.loaded = set()

    def read(self, offset, width):
        require(width == 4 and offset % 4 == 0 and self.first <= offset < self.params+len(self.data)
                and offset not in self.loaded, "invalid or repeated argument read")
        self.loaded.add(offset)
        if offset < self.params:
            return 0
        return struct.unpack_from("<I", self.data, offset-self.params)[0]


class CubArguments:
    """Pack reviewed PTX parameters with the declared per-argument alignments."""

    def __init__(self, schema, abi, case, ranges, dynamic_bytes):
        self.data = bytearray()
        self.offsets = []
        self.reads = 0
        self.streaming = schema == "select32"
        self.indirect = schema in ("grid64", "select32")
        count = "u64" if schema.endswith("64") else "u32"
        iterator = (8, ("buf", "u32", "u32", "u64"))
        keys = (8, ("buf", "buf"))
        scratch = (8, ("u64",))
        pointer = (8, ("buf",))
        layout = {
            "unique": (pointer, "u32", (8, ("u64", "u64")), pointer, "buf", pointer,
                       "u8", count, "u32", scratch),
            "select": ("u32", pointer, pointer, "buf", pointer, "u8", "u8", count, "u32",
                       (8, ("u64",)*5), scratch),
            "segmented": ("buf", "buf", keys, keys, (8, ("buf", "u64", "u64")),
                          "u32", "u8", "u8", "u8", count),
            "single": (iterator, "buf", count, "u8", (8, ("u64", "u64")), "u8"),
            "final": ("buf", "buf", "u32", "u8", (8, ("u64", "u64")), "u8"),
            "grid": (iterator, "buf", count, (8, ("u32",)*18) if self.indirect
                     else (4, ("u32",)*10), "u8", "u8"),
            "partition": ("u8", keys, "u64", count, count, "buf", "u8", count, "u32"),
            "block": ("u8", keys, "u64", (8, ("u64", "u64")), "u64", count,
                      "buf", "u64", "u8", scratch),
            "merge": ("u8", keys, "u64", count, "buf", "u64", "u8", "buf", count, scratch),
        }
        require(schema[-2:] in ("32", "64") and schema[:-2] in layout, "unknown CUB layout")
        for spec, arg in zip(layout[schema[:-2]], case["params"], strict=True):
            if isinstance(spec, str):
                align = {"buf": 8, "u64": 8, "u32": 4, "u8": 1}[spec]
                kinds, fields = (spec,), [arg]
            else:
                align, kinds = spec
                require(set(arg) == {"fields"}, "expected CUB aggregate")
                fields = arg["fields"]
            self.data.extend(bytes(-len(self.data) % align))
            for kind, field in zip(kinds, fields, strict=True):
                require(set(field) == {kind}, "unexpected CUB argument type")
                value = field[kind]
                if kind == "buf":
                    require(value in ranges and len(self.data) % 8 == 0, "invalid CUB pointer")
                    self.offsets.append(len(self.data))
                    value = ranges[value][0]
                    kind = "u64"
                width = {"u8": 1, "u32": 4, "u64": 8}[kind]
                require(type(value) is int and 0 <= value < 1 << (width*8), "invalid CUB scalar")
                self.data.extend(value.to_bytes(width, "little"))
        require(abi["module_arena"] is self.indirect, "unexpected CUB binding")
        if self.indirect:
            # Empty constant page. Pointers inside the argument block stay relative.
            constant = (dynamic_bytes+12+255) & ~255
            self.params = constant+256
            require(abi["param_hex"] == self.data.hex() and abi["scratch_stride"] == abi["cta_stride"] == 0
                    and abi["arena_bytes"] == self.params+((len(self.data)+3) & ~3), "invalid indirect CUB arguments")
            self.words = [self.params, 0, 0, 0, constant, 0]
            self.offsets = [0, 8, 16]
        else:
            self.data.extend(bytes(-len(self.data) % 4))
            self.words = [v for v, in struct.iter_unpack("<I", self.data)]

    def read(self, offset, width):
        require(self.indirect, "unexpected indirect CUB load")
        pos = offset-self.params
        flag = self.streaming and pos == 56 and width in (1, 2)
        require(flag or (width == 4 and pos % 4 == 0 and 0 <= pos <= len(self.data)-4),
                f"invalid indirect CUB load {pos} width {width}")
        self.reads += 1
        return int.from_bytes(self.data[pos:pos+width], "little")


class RadixBins:
    """Single-tile histogram. Thread five publishes all nonzero bins under the module lock."""
    # The reviewed shader issues an exchange, fence, two loads, two stores,
    # fence, exchange for each 64-bit add. No other lane may enter this path.
    sequence = ("acquire", "fence", "read0", "read1", "write0", "write1", "fence", "release")

    def __init__(self, case, ranges):
        require(case["grid"] == [1, 1, 1] and case["block"] == [128, 1, 1]
                and set(ranges) == {"x", "z"} and all(b-a == 8192 for a, b in ranges.values())
                and case["params"] == [{"buf": "z"}, {"buf": "x"}, {"u64": 2048},
                                       {"u32": 0}, {"u32": 32}, {"u8": 0}],
                "invalid digit histogram")
        self.base = ranges["z"][0]
        self.bins = {256*i+j for i in range(4) for j in (5, 133)}
        self.required = {self.base+8*b+i for b in self.bins for i in range(8)}
        self.published = set()
        self.current = None
        self.step = 0

    def event(self, lane, phase, action):
        require(lane == 5 and phase == 3 and self.sequence[self.step] == action,
                "unexpected histogram lock owner, phase or operation")
        self.step = (self.step+1) % len(self.sequence)

    def exchange(self, lane, phase, kind, value):
        require(kind == 2 and value in (0, 1), "invalid histogram lock exchange")
        self.event(lane, phase, "acquire" if value else "release")
        if not value:
            self.published.add(self.current)
            self.current = None
        return 1-value

    def word(self, lane, phase, off, width, store):
        digit, part = divmod(off-self.base, 8)
        require(width == 4 and part in (0, 4) and digit in self.bins and digit not in self.published,
                "invalid or repeated histogram bin")
        self.event(lane, phase, ("write" if store else "read")+str(part//4))
        if self.current is None:
            self.current = digit
        require(digit == self.current, "split histogram update")

    def finish(self, shared):
        require(self.step == 0 and self.published == self.bins and len(shared) == 1024
                and {off//4 for off, value in shared.items() if value} == self.bins
                and sum(shared.values()) == 8192, "incomplete digit histogram")


class RadixSweep:
    """One full tile, ticket zero. No predecessor polling or concurrent publishers."""

    def __init__(self, case, ranges):
        self.paired = "w" in ranges
        self.count = 6528 if self.paired else 8064
        self.outputs = {"look", "counter", "z"}
        sizes = dict(look=256, counter=1, offsets=512, x=self.count, z=self.count)
        args = [{"buf": "look"}, {"buf": "counter"}, {"u64": 0}, {"buf": "offsets"},
                {"buf": "z"}, {"buf": "x"}]
        if self.paired:
            self.outputs.add("w")
            sizes.update(w=self.count, y=self.count)
            args.extend([{"buf": "w"}, {"buf": "y"}])
        else:
            args.extend([{"u64": 0}]*2)
        args.extend([{"u32": self.count}, case["params"][9], {"u32": 8}, {"u8": 0}])
        require(case["grid"] == [1, 1, 1] and case["block"] == [384, 1, 1]
                and case["params"] == args and args[9] in ({"u32": 0}, {"u32": 24})
                and set(case["check_buffers"]) == self.outputs-{"z"}
                and {k: b-a for k, (a, b) in ranges.items()} == {k: v*4 for k, v in sizes.items()}
                and case["bufs"]["counter"] == {"zeros": 4} and case["bufs"]["look"] == {"zeros": 1024},
                "invalid radix sweep")
        self.ranges = ranges
        self.loaded = set()
        self.partial = {}
        self.final = set()
        self.rank_sum = self.increments = 0
        self.vote = [set() for _ in range(3)]

    def access(self, phase, lane, key, off, op, kind, value):
        """Check phase, ownership and publication order. Only lookback words are rewritten."""
        if key == "counter":
            require(phase == lane == kind == 0 and op == 0x15 and value == 1, "invalid sweep ticket")
        elif key == "look":
            require(op == 0x45 and off == self.ranges["look"][0]+4*lane, "invalid sweep publisher")
            if phase == 2:
                require(lane not in self.partial and 0x40000000 <= value <= 0x40000000+self.count,
                        "invalid partial digit count")
                self.partial[lane] = value-0x40000000
            else:
                require(phase == 9 and lane in self.partial and lane not in self.final
                        and value == 0x80000000+self.partial[lane], "invalid final digit count")
                self.final.add(lane)
                return True
        elif key in self.outputs:
            require(op == 0x45 and phase == (10 if key == "z" else 12), "unexpected sweep scatter")
        else:
            require(op == 5 and off not in self.loaded, "repeated or invalid sweep read")
            self.loaded.add(off)
        return False

    def atomic(self, phase, lane, off, kind, value, old, destinations):
        if 2 <= phase <= 4:
            # The block OR tests whether every item uses the same digit.
            # All participants contribute zero in the reviewed mixed tiles.
            seen = self.vote[phase-2]
            require(off == 31740 and kind == (2 if phase == 2 else 9) and value == 0
                    and lane not in seen and (phase == 2 or old == 0), "invalid sweep vote")
            seen.add(lane)
            return 0, None if phase == 2 else 0
        require(kind == 0 and old is not None and off//1024 == lane//32, "invalid sweep bin")
        if phase == 1:
            require(value == 1, "invalid sweep increment")
            self.increments += 1
            return old+1, None
        # Exactly one leader per digit in each warp instruction consumes the old rank.
        require(phase == 8 and off not in destinations and 1 <= value <= 32
                and old+value <= self.count, "invalid sweep rank")
        destinations.add(off)
        self.rank_sum += value
        return old+value, old

    def finish(self, counts):
        require(self.final == set(range(256)) and sum(self.partial.values()) == self.count
                and self.rank_sum == self.increments == self.count
                and all(len(seen) == 384 for seen in self.vote)
                and len(self.loaded) == 512+self.count*(1+self.paired)
                and counts["atomic"] == 1 and counts["barriers"] == (12 if self.paired else 10),
                "incomplete sweep")
        counts.update(rank_items=self.rank_sum, published_bins=len(self.final), vote_lanes=384)


class SweepTile(RadixTile):
    """Validate device-backed shared storage for a single key-only sweep."""
    size = stride = 34304

    def __init__(self, abi, case, ranges, dynamic_bytes, frame_stride):
        shift = case["params"][9]["u32"]
        require(frame_stride == (101836 if shift else 94380), "unexpected sweep frame")
        pointers = ("look", "counter", None, "offsets", "z", "x", None, None)
        data = struct.pack("<8Q3IB", *(ranges[k][0] if k else 0 for k in pointers), 8064, shift, 8, 0)
        self.bind(abi, dynamic_bytes, frame_stride, data, 384)
        self.atomic_bins = set()
        self.cleared = set()

    def barrier(self):
        super().barrier()
        self.atomic_bins.clear()

    def increment(self, sweep, phase, lane, offset, kind, value, destinations):
        pos = offset-self.shared
        require(phase in (1, 8) and pos % 4 == 0 and 0 <= pos < 12288
                and pos in self.cleared, "uninitialized sweep counter")
        old = int.from_bytes(self.tile[pos:pos+4], "little")
        new, result = sweep.atomic(phase, lane, pos, kind, value, old, destinations)
        self.atomic_bins.add(pos)
        self.tile[pos:pos+4] = new.to_bytes(4, "little")
        return result

    def transfer(self, phase, lane, offset, width, store):
        pos = offset-self.shared
        require(width == 4 and pos not in self.atomic_bins, "invalid sweep transfer")
        if phase == 1 and 0 <= pos < 12288:
            require(pos//1024 == lane//32 and store == 0 and pos not in self.cleared,
                    "invalid per-warp sweep initialization")
            self.cleared.add(pos)
        return self.access(lane, offset, width, store)


class SobelTile:
    """Single-writer function dispatch with one private spill frame and a 3×12 byte tile."""

    def __init__(self, abi, case, ranges, dynamic_bytes):
        dims = [4, 1, 12, 4, 2]
        require(case["params"] == [{"buf": "z"}, *({"u16": n} for n in dims),
                                   {"f32": 1}, {"u32": 1}, {"u64": 0}, {"buf": "x"}]
                and case["bufs"]["x"]["texture"]["shape"] == [4, 2]
                and {k: b-a for k, (a, b) in ranges.items()} == {"x": 144, "z": 4},
                "unexpected callback arguments")
        # Global symbols fit on one page. Empty constants still get a word
        # before the indirect parameter page. The frame follows the parameters.
        self.base = 256
        constant = (self.base+dynamic_bytes+12+255) & ~255
        self.params = constant+256
        self.private = self.params+256
        self.words = [self.params, 0, 0, 0, constant, 0, self.private, 0]
        self.data = struct.pack("<Q5H2xfI4xQQ", self.base+ranges["z"][0], *dims, 1, 1, 0,
                                self.base+ranges["x"][0])
        self.frame = bytearray(5916)
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["cta_stride"] == 0 and abi["scratch_stride"] == len(self.frame)
                and abi["arena_bytes"] == self.private+len(self.frame), "unexpected Sobel frame")
        self.initialized = set()
        self.arguments = {(i, 4) for i in (0, 4, 20, 24, 32, 36, 40, 44)} | {(i, 2) for i in range(8, 18, 2)}
        # Load the second function ID, publish it once, read it for each output pixel.
        self.globals = iter([(24, False, 2), (28, False, 0), (0, True, 2), (4, True, 0)]
                            + [(0, False, 2), (4, False, 0)]*4)
        self.fetches = iter([off for _ in range(2) for x in range(-1, 11)
                             for off in (12, 0, 4, *(16*(1+min(3, max(0, x)))+i for i in range(0, 16, 4)))])
        self.shared_reads = {12*y+x for y in range(3) for x in range(6)}
        self.fills = set(range(24))

    def memory(self, phase, off, width, store, counts):
        require(off % width == 0, "misaligned Sobel data")
        if off < self.base:
            event = next(self.globals, None)
            require(phase == 2 and width == 4 and event and event[:2] == (off, store is not None)
                    and (store is None or store == event[2]), "unexpected box function dispatch")
            counts["callback_words"] += 1
            return event[2]
        if off < self.private:
            index = off-self.params
            require(phase == 1 and store is None and (index, width) in self.arguments,
                    "invalid Sobel argument read")
            self.arguments.remove((index, width))
            counts["param_loads"] += 1
            return int.from_bytes(self.data[index:index+width], "little")
        index = off-self.private
        require(phase in (1, 2) and index+width <= len(self.frame), "invalid private address")
        span = range(index, index+width)
        if store is not None:
            require(width == 4, "unexpected Sobel spill")
            self.frame[index:index+4] = store.to_bytes(4, "little")
            self.initialized.update(span)
            counts["frame_stores"] += 1
        else:
            require(width in (1, 4) and self.initialized.issuperset(span), "undefined Sobel reload")
            counts["frame_loads"] += 1
        return int.from_bytes(self.frame[index:index+width], "little")

    def shared(self, phase, off, width, store):
        if phase == 0:
            require(store and width == 4, "invalid initialization")
            return
        pending = self.fills if store else self.shared_reads
        require(width == 1 and phase == (1 if store else 2) and off in pending, "invalid tile access")
        pending.remove(off)

    def finish(self, counts):
        require(not self.fills and not self.shared_reads and not self.arguments
                and next(self.fetches, None) is None and next(self.globals, None) is None
                and counts["frame_stores"] == 2277 and counts["frame_loads"] == 2787
                and counts["barriers"] == 3 and counts["zeroed_words"] == 9
                and counts["store"] == 1, "incomplete shared Sobel replay")


class SobolDraw:
    """Two 8-lane blocks with private x/y generator state and spill slots."""

    def __init__(self, abi, case, ranges, dynamic_bytes, bits):
        self.state = (bits+3)*(bits//8)
        self.stride = {32: 940, 64: 1764}[bits]
        require(case["grid"] == [2, 1, 1] and case["block"] == [8, 1, 1]
                and case["dynamic_shared"] == 32 and not case.get("zero_shared")
                and case["params"] == [{"buf": "z"}, {"buf": "states"}, {"u32": 43}]
                and {k: b-a for k, (a, b) in ranges.items()} == {"states": 32*self.state, "z": 8},
                "invalid Sobol estimator launch")
        const = (dynamic_bytes+12+255) & ~255
        self.params = const+256
        self.private = self.params+256
        self.data = struct.pack("<QQI", ranges["z"][0], ranges["states"][0], 43)
        self.words = [self.params, 0, 0, 0, const, 0, self.private, 0]
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["cta_stride"] == 0 and abi["scratch_stride"] == self.stride
                and abi["arena_bytes"] == self.private + 16*self.stride, "invalid Sobol bindings")
        self.slots = [{} for _ in range(16)]
        self.arguments = [set() for _ in range(16)]
        self.events = [self.state_events(bits, lane) for lane in range(16)]

    def state_events(self, bits, lane):
        """Check both copies and every direction, value and index update."""
        size = bits//8
        values = [((3*lane+1) % 16) << (bits-4), ((5*lane+2) % 16) << (bits-4)]

        def word(dim, field, value=None):
            for byte in range(0, size, 4):
                yield (dim*self.state + field*size + byte,
                       None if value is None else (value >> (8*byte)) & 0xffffffff)

        for dim, start in enumerate(values):
            for field, value in enumerate([0, start, 0] + [1 << i for i in reversed(range(bits))]):
                yield from word(dim, field, value)
        for dim in range(2):
            yield from word(dim, 1)
            yield from word(dim, 0)
        for draw in range(3 if lane < 11 else 2):
            direction = (0, 1, 0)[draw]
            for dim in range(2):
                yield from word(dim, 3+direction)
                values[dim] ^= 1 << (bits-1-direction)
                yield from word(dim, 1, values[dim])
                yield from word(dim, 0, draw+1)

    def memory(self, lane, offset, store, frame, counts):
        require(0 <= lane < 16 and offset % 4 == 0, "invalid Sobol lane or offset")
        if self.params <= offset < self.params+len(self.data):
            require(store is None and not frame, "invalid Sobol argument access")
            self.arguments[lane].add(offset-self.params)
            counts["param_loads"] += 1
            return struct.unpack_from("<I", self.data, offset-self.params)[0]
        at = offset-self.private-lane*self.stride
        require(0 <= at < self.stride and frame == (at >= 2*self.state), "invalid private Sobol address")
        slots = self.slots[lane]
        if not frame:
            require(next(self.events[lane], None) == (at, store), "wrong local Sobol update")
        if store is None:
            require(at in slots, "uninitialized Sobol frame read")
            counts["frame_loads" if frame else "local_loads"] += 1
            return slots[at]
        counts["frame_stores" if frame else "local_stores"] += 1
        slots[at] = store

    def finish(self, counts):
        require(all(a == set(range(0, 20, 4)) for a in self.arguments)
                and all(next(events, None) is None for events in self.events)
                and counts["barriers"] == counts["shared_fences"] == 8
                and counts["shared_high_water"] == 32 and counts["store"] == 2,
                "incomplete Sobol estimator replay")
