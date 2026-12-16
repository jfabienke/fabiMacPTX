"""One reviewed launch per connection using fabiGPU's OrbStack Driver RPC protocol."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile

import guarded
import reference
import run
import silicon

# Opcodes from agx-cuda-shim/linux/libcuda_orbstack.c.
INIT, INFO, ALLOC, FREE, UPLOAD, DOWNLOAD = 1, 2, 4, 5, 6, 7
LOAD, UNLOAD, LOOKUP, LAUNCH, SYNC, ASYNC = 10, 11, 12, 13, 16, 27
MODULE, FUNCTION = 1, 2
LIMIT = 4 << 20


def pack(fmt, *args):
    return struct.pack("<" + fmt, *args)


def qualified(name, module, case, shader):
    """Match the exact original O3 strict qualification, including the shader hash."""
    if name not in run.OPS:
        return False
    original = run.fixture(name, 1024)[0]
    if reference.encode(case) != reference.encode(json.loads(original)):
        return False
    with (run.HERE/"results/m1-ultra-26B131.jsonl").open() as stream:
        return any(r["kernel"] == name and r["lanes"] == 1024
                   and r["ptx_sha256"] == run.digest(module)
                   and r["case_sha256"] == run.digest(original)
                   and r["g13"]["tier"] == "O3" and r["g13"]["fp"] == "strict"
                   and r["g13"]["hash"] == shader and r["gpu"]["guards"]
                   and r["gpu"]["ok"] and r["gpu"]["rc_delta"] == 0
                   for r in map(json.loads, stream))


CONTROLS = dict(atomic=reference.ATOMIC, scan=reference.SCAN,
                reduction=reference.REDUCE, gemm=reference.GEMM)


def reviewed(name, module, case, shader):
    """The immutable M25 simulator controls bind full PTX, scalars and expectations."""
    with (run.HERE/"results/m25-g13-sim.jsonl").open() as stream:
        matches = [r for r in map(json.loads, stream) if r["entry"] == name]
    if len(matches) != 1 or name not in (*run.OPS, *CONTROLS.values()):
        return False
    r = matches[0]
    return (r["ok"] is True and not r["isolated"] and r["device"]["guards"] is True
            and r["ptx_sha256"] == run.digest(module)
            and r["case_sha256"] == run.digest(reference.encode(case))
            and r["expected_sha256"] == r["output_sha256"] == run.digest(reference.layout(case)[1])
            and r["native"] == dict(shader=shader, tier="O3", fp="strict"))


def evidence_matches(row, name, module, case, evidence):
    native = row["native"]
    hw = native["live"]
    return (row["entry"] == name and row["backend"] == "orbstack-g13-live"
            and not row["isolated"] and row["ok"] is True and row["device"]["guards"] is True
            and row["ptx_sha256"] == run.digest(module)
            and row["case_sha256"] == run.digest(reference.encode(case))
            and row["expected_sha256"] == row["output_sha256"] == run.digest(reference.layout(case)[1])
            and all(native[k] == v for k, v in evidence.items())
            and hw["dev"] == "AGXG13X" and hw["ok"] is True and hw["guards"] is True and hw["iters"] >= 8
            and hw["mismatches"] == hw["live_ulp"] == hw["rc_delta"] == 0)


def authorize(name, module, case, evidence):
    if not reviewed(name, module, case, evidence["shader"]):
        raise ValueError(f"{name}: changed module, case or shader")
    if subprocess.check_output(["sysctl", "-n", "hw.model"]).strip() != b"Mac13,2":
        raise ValueError("native qualification is scoped to Mac13,2")
    with (run.HERE/"results/n02-preflight.jsonl").open() as stream:
        pins = [r for r in map(json.loads, stream) if r["entry"] == name]
    if len(pins) != 1 or pins[0]["native"] != evidence:
        raise ValueError(f"{name}: unreviewed silicon bytes or memory trace")
    if name in run.OPS:
        if not qualified(name, module, case, evidence["shader"]):
            raise ValueError(f"{name}: no matching G13 hardware qualification")
    else:
        with (run.HERE/"results/n03-n06-qualification.jsonl").open() as stream:
            records = [r for r in map(json.loads, stream) if r["entry"] == name]
        if len(records) != 1 or not evidence_matches(records[0], name, module, case, evidence):
            raise ValueError(f"{name}: no matching G13 hardware qualification")


def evaluate(cli, module, name, case, live, *, iters=3):
    if name in run.OPS:
        access = silicon.Access(active_words=case["params"][3]["u32"])
    else:
        access = {reference.GEMM: silicon.Access(shared_bytes=2048),
                  reference.SCAN: silicon.Access(shared_bytes=2048),
                  reference.REDUCE: silicon.Access(shared_bytes=256),
                  reference.ATOMIC: silicon.Access(atomic=True)}[name]
    with tempfile.TemporaryDirectory() as tmp:
        job = guarded.prepare(Path(tmp), cli, module, name, case, access)
        output, evidence = job.output, dict(job.evidence)
        if live:
            authorize(name, module, case, evidence)
            output, evidence["live"] = job.dispatch(iters)
        _, ranges, _ = silicon.arena(case)
        return {key: output[a:b] for key, (a, b) in ranges.items()}, evidence


class Session:
    """Bind guest allocations to a local fixture. No unreviewed PTX reaches the CLI."""

    def __init__(self, cli, module, name, case, live, *, iters=3):
        self.iters = iters
        self.cli, self.module, self.name, self.case, self.live = cli, module, name, case, live
        self.buffers, self.expected = reference.layout(case)
        self.args = reference.arguments("", name, case, self.buffers)[0][10:]
        self.widths = [8 if token.startswith("b") else 4 for token in self.args]
        self.memory = {}
        self.next_ptr = 0x100000000
        self.loaded = self.resolved = False
        self.evidence = None

    def span(self, ptr, size):
        for start, data in self.memory.items():
            offset = ptr - start
            if 0 <= offset and offset + size <= len(data):
                return memoryview(data)[offset:offset+size]
        raise ValueError("invalid guest memory range")

    def launch(self, payload):
        if not self.resolved or self.evidence is not None:
            raise ValueError("missing function or repeated launch")
        case = self.case
        header = pack("Q7IQI", FUNCTION, *case["grid"], *case["block"],
                      case.get("dynamic_shared", 0), 0, len(self.widths))
        if not payload.startswith(header):
            raise ValueError("wrong launch geometry, stream or function")
        pos = len(header)
        views = {}
        ranges = []
        for arg, token, width in zip(case["params"], self.args, self.widths, strict=True):
            if payload[pos:pos+4] != pack("I", width) or pos+4+width > len(payload):
                raise ValueError("invalid argument width")
            value = int.from_bytes(payload[pos+4:pos+4+width], "little")
            pos += 4+width
            if "buf" in arg:
                key = arg["buf"]
                size = len(self.buffers[key])
                if value % 256 or any(value < b and value+size > a for a, b in ranges):
                    raise ValueError("misaligned or overlapping arguments")
                ranges.append((value, value+size))
                views[key] = self.span(value, size)
                if views[key] != self.buffers[key]:
                    raise ValueError(f"unreviewed input {key}")
            elif value != int(token[1:]):
                raise ValueError("unreviewed scalar")
        if pos != len(payload):
            raise ValueError("extra launch arguments")
        output, evidence = evaluate(self.cli, self.module, self.name, case, self.live,
                                    iters=self.iters)
        for key, view in views.items():
            if output[key] != (self.expected if key == "z" else self.buffers[key]):
                raise ValueError(f"incorrect native output {key}")
            view[:] = output[key]
        self.evidence = evidence

    def request(self, op, data):
        if op == INIT and not data:
            return b""
        if op == INFO and not data:
            label = b"Apple G13 Direct IOGPU" if self.live else b"G13 Tier-1 simulator"
            return pack("QI", LIMIT, len(label)) + label
        if op == LOAD and not self.loaded and data == self.module:
            self.loaded = True
            return pack("Q", MODULE)
        if op == LOOKUP and self.loaded and data == pack("Q", MODULE)+self.name.encode():
            self.resolved = True
            return pack("QI", FUNCTION, len(self.widths)) + b"".join(pack("I", w) for w in self.widths)
        if op == ALLOC and len(data) == 8:
            size = int.from_bytes(data, "little")
            if not 0 < size <= LIMIT - sum(map(len, self.memory.values())):
                raise ValueError("allocation exceeds launch budget")
            ptr = self.next_ptr
            self.next_ptr += size + (-size % 256)
            self.memory[ptr] = bytearray(size)
            return pack("Q", ptr)
        if op == UPLOAD and len(data) > 8:
            self.span(int.from_bytes(data[:8], "little"), len(data)-8)[:] = data[8:]
        elif op == DOWNLOAD and len(data) == 12:
            return bytes(self.span(*struct.unpack("<QI", data)))
        elif op in (LAUNCH, ASYNC):
            self.launch(data)
        elif op == SYNC and data == bytes(8):
            pass
        elif op == FREE and len(data) == 8:
            if self.memory.pop(int.from_bytes(data, "little"), None) is None:
                raise ValueError("invalid free")
        elif op == UNLOAD and self.loaded and data == pack("Q", MODULE):
            self.loaded = self.resolved = False
        else:
            raise ValueError(f"unsupported request or wrong binding: opcode {op}")
        return b""

    def serve(self, listener):
        conn, _ = listener.accept()
        with conn, conn.makefile("rb") as stream:
            conn.settimeout(30)
            for _ in range(64):
                header = stream.read(5)
                if not header:
                    if self.loaded or self.memory or self.evidence is None:
                        raise ValueError("incomplete guest session")
                    return self.evidence
                op, size = struct.unpack("<BI", header)
                if size > LIMIT:
                    raise ValueError("oversized request")
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError("short request")
                body = self.request(op, data)
                if op != ASYNC:
                    conn.sendall(pack("iI", 0, len(body)) + body)
            raise ValueError("too many requests")


def run_guest(session, guest):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(15)
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = pool.submit(session.serve, listener)
            proc = guest(listener.getsockname()[1])
            return proc, server.result()
