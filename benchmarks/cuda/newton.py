"""Single-lane interval Newton controls for thread zero's double root."""
import struct

from spill import require


ENTRY = "_Z20test_interval_newtonIdEvP12interval_gpuIT_EPiS2_i"


def case(bounds):
    # For thread zero f(x) = (x-1)^2. The supplied symmetric bounds
    # have a single exact midpoint root, stored in the first result slot.
    return dict(block=[1, 1, 1], grid=[1, 1, 1],
                params=[{"buf": "a"}, {"buf": "z"}, {"bytes": list(struct.pack("<dd", *bounds))}, {"u32": 2}],
                bufs={"a": {"zeros": 16}, "z": {"zeros": 4}},
                check={"buf": "z", "u32": [1], "max_ulp": 0},
                check_buffers={"a": {"u32": [0, 0x3ff00000]*2}})


class Replay:
    """One lane, two direct outputs, no static data or CTA storage."""
    local_bytes = 20632
    stride = 70944

    def __init__(self, abi, inputs, ranges, dynamic_bytes):
        require(inputs == case((0., 2.)), "unsupported Newton launch")
        const = (dynamic_bytes+12+255) & ~255
        self.params = const+256
        self.private = self.params+256
        self.words = [self.params, 0, 0, 0, const, 0, self.private, 0]
        self.data = struct.pack("<QQddI", ranges["a"][0], ranges["z"][0], 0., 2., 2)
        require(abi["module_arena"] is True and abi["param_hex"] == self.data.hex()
                and abi["cta_stride"] == 0 and abi["scratch_stride"] == self.stride
                and abi["arena_bytes"] == self.private+self.stride, "invalid Newton frame")
        self.slots = {}
        self.args = set()

    def memory(self, offset, store, frame, counts):
        require(offset % 4 == 0, "misaligned Newton memory")
        if self.params <= offset < self.params+len(self.data):
            require(store is None and not frame, "invalid Newton parameter operation")
            counts["param_loads"] += 1
            self.args.add(offset-self.params)
            return struct.unpack_from("<I", self.data, offset-self.params)[0]
        at = offset-self.private
        require(0 <= at < self.stride and frame == (at >= self.local_bytes), "invalid Newton frame address")
        if store is None:
            require(at in self.slots, "uninitialized Newton slot")
            counts["frame_loads"] += 1
            return self.slots[at]
        self.slots[at] = store
        counts["frame_stores"] += 1
