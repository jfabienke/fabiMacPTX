"""Finite paths through timer, assertion and volatile polling samples."""
DELAY = "_Z5delayx"
CLOCK = "_Z10clockBlockl"
READY = "_Z20spinWhileLessThanOnePVj"
ASSERT = "_Z18simpleAssertKerneli"
WAIT = "_Z15waitWithTimeoutxPbPxPVi"
GRAPH = "6_Performance_cudaGraphsPerfScaling_cudaGraphPerfScaling"
# Number of taken backedges per warp in the standalone virtual clock model.
REPEATS = {DELAY: [26], CLOCK: [13], READY: [0], ASSERT: None, WAIT: [7]}


def fixtures(run):
    warp = dict(block=[32, 1, 1], grid=[1, 1, 1])
    for name in (DELAY, CLOCK):
        run(name, [{"u64": 80}], {"z": {"u32": [123]}}, [123], **warp)
    run(READY, ["z"], {"z": {"u32": [1]}}, [1], **warp)
    run(ASSERT, [32], {"z": {"u32": [123]}}, [123], **warp)
    # First timer delta is 2. Eight 11-tick trips reach 90, the first
    # delta >= 80. The final poll is still zero, so the timeout flag is set.
    # Reserve address zero for null when running without per-buffer guards.
    run(WAIT, [{"u64": 80}, "w", "z", "x"],
        {"a": {"zeros": 4}, "z": {"zeros": 8}, "w": {"zeros": 4}, "x": {"zeros": 4}}, [90, 0],
        block=[1, 1, 1], grid=[1, 1, 1], check_buffers={"w": {"u32": [1]}})


class Control:
    """Check all observable accesses in order, including fences around each poll."""

    def __init__(self, name, case):
        self.width = 1 if name == WAIT else 32
        self.pending = []
        if name == WAIT:
            params = [{"u64": 80}, {"buf": "w"}, {"buf": "z"}, {"buf": "x"}]
            buffers = {"a": {"zeros": 4}, "w": {"zeros": 4}, "x": {"zeros": 4}, "z": {"zeros": 8}}
            poll = ["fence", (0, "x", 0, 4, False), "fence"]
            self.pending = poll*8 + [(0, "z", i, 4, True) for i in (0, 4)] + poll + [(0, "w", 0, 1, True)]
        elif name == READY:
            params, buffers = [{"buf": "z"}], {"z": {"u32": [1]}}
            self.pending = ["fence", *((i, "z", 0, 4, False) for i in range(32)), "fence"]
        else:
            params = [{"u32": 32}] if name == ASSERT else [{"u64": 80}]
            buffers = {"z": {"u32": [123]}}
        checks = {"w": {"u32": [1]}} if name == WAIT else {}
        if (case["block"] != [self.width, 1, 1] or case["grid"] != [1, 1, 1]
                or case["params"] != params or case["bufs"] != buffers or case["dynamic_shared"]
                or case.get("check_buffers", {}) != checks):
            raise ValueError("unreviewed control path")
        self.pending.reverse()

    def event(self, event):
        if not self.pending or self.pending.pop() != event:
            raise ValueError("unexpected control path access or fence")

    def finish(self):
        if self.pending:
            raise ValueError("incomplete control path")
