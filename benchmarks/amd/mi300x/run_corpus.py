#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Replay and benchmark a locally verified CUDA Samples bundle on one MI350X."""
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import ctypes as c

from hip_runtime import CtypesHipBackend, validate_mi300x_compatibility

ROOT = Path(__file__).resolve().parent
GUARD = b"\xa5" * 256
SAMPLES = 11
SIGNATURE = "d86cca5a4f5a4d09154a62c0d182cd17d5ff4b9bf8383c497f1ae718ca39b6ba"


def read_case(item):
    path = ROOT / f"{item['index']:03}"
    if {p.name: sha256(p.read_bytes()).hexdigest() for p in path.iterdir()} != item["files"]:
        raise ValueError(f"bundle corruption in {path}")
    lines = (path / "launch.txt").read_text().splitlines()
    if lines[0] != "entry kir_main":
        raise ValueError("unexpected entry")
    buffers, steps = [], []
    for line in lines[1:]:
        kind, *args = line.split()
        if kind == "buffer":
            i, name, size = args
            data = (path / f"{i}.in").read_bytes()
            out = path / f"{i}.out"
            expected = out.read_bytes() if out.exists() else data
            if int(i) != len(buffers) or len(data) != int(size) or len(expected) != len(data):
                raise ValueError("bad allocation")
            buffers.append((name, GUARD + data + GUARD, GUARD + expected + GUARD))
        elif kind == "dispatch":
            grid, block, *tokens = args
            if not (1 <= int(grid) <= 65535 and 1 <= int(block) <= 1024):
                raise ValueError("invalid geometry")
            steps.append((int(grid), int(block), tokens))
        else:
            raise ValueError(kind)
    if not steps:
        raise ValueError("empty dispatch")
    return path, buffers, steps


def relocate(token, addresses, buffers):
    if not token.startswith("p"):
        return int(token)
    i, off = map(int, token[1:].split("+"))
    if not (0 <= i < len(buffers) and 0 <= off < max(1, len(buffers[i][1])-512)):
        raise ValueError("bad relocation")
    return addresses[i] + len(GUARD) + off


def native_launcher():
    lib = c.CDLL(str(ROOT / "corpus_launch.so"))
    lib.dispatch.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.c_uint,
                             c.POINTER(c.c_uint), c.POINTER(c.c_uint64), c.POINTER(c.c_void_p)]
    lib.dispatch.restype = c.c_int

    def launch(calls, events):
        count, argc = len(calls), len(calls[0][-1])
        if any(len(call[-1]) != argc for call in calls):
            raise ValueError("inconsistent launch signature")
        geometry = (c.c_uint * (count*2))(*(v for call in calls for v in (call[1][0], call[2][0])))
        args = (c.c_uint64 * (count*argc))(*(v for call in calls for v in call[-1]))
        handles = (c.c_void_p * len(events))(*events)
        rc = lib.dispatch(calls[0][0], calls[0][4], count, argc, geometry, args, handles)
        if rc:
            raise RuntimeError(f"HIP dispatch error {rc}")

    return launch


def run_case(hip, item, launch, *, time_replay=False):
    path, buffers, steps = read_case(item)
    with ExitStack() as cleanup:
        def own(handle, release):
            cleanup.callback(release, handle)
            return handle

        module = own(hip.module_load(path / "program.hsaco"), hip.module_unload)
        function = hip.module_get_function(module, "kir_main")
        stream = own(hip.stream_create(), hip.stream_destroy)
        addresses = [own(hip.malloc(len(data)), hip.free) for _, data, _ in buffers]
        calls = [(function, (g, 1, 1), (b, 1, 1), 0, stream,
                  [relocate(t, addresses, buffers) for t in args]) for g, b, args in steps]
        events = [own(hip.event_create(), hip.event_destroy) for _ in range(len(calls)+1)]
        samples, failures = [], {}
        bad_runs = 0
        replay_ns = []
        for rep in range(SAMPLES+1):
            if time_replay:
                start = time.perf_counter_ns()
            for address, (_, data, _) in zip(addresses, buffers):
                hip.memcpy_htod(address, data)
            launch(calls, events)
            hip.event_synchronize(events[-1])
            hip.stream_synchronize(stream)
            hip.check_last_error()
            times = [round(hip.event_elapsed_ms(a, b)*1000, 4)
                     for a, b in zip(events, events[1:])]
            if not all(math.isfinite(t) and t >= 0 for t in times):
                raise ValueError("invalid event timing")
            samples.append(times)
            bad = False
            for i, (address, (name, _, expected)) in enumerate(zip(addresses, buffers)):
                got = hip.memcpy_dtoh(address, len(expected))
                if got == expected:
                    continue
                if got[:256] != GUARD or got[-256:] != GUARD or len(got) != len(expected):
                    raise RuntimeError(f"guard corruption {i} {name} rep={rep}")
                bad = True
                if i not in failures:
                    pos = next(k for k, (a, b) in enumerate(zip(got, expected)) if a != b)
                    k = pos - pos % 4
                    failures[i] = dict(name=name, rep=rep, offset=pos-256,
                                       expected=expected[k:k+16].hex(), observed=got[k:k+16].hex())
            if time_replay and rep:
                replay_ns.append(time.perf_counter_ns()-start)
            bad_runs += int(bad)
        totals = sorted(sum(s) for s in samples[1:])
        return dict(**({"replay_ns": replay_ns} if time_replay else {}),
                    status="mismatch" if failures else "pass", failures=failures, bad_runs=bad_runs,
                    dispatches=len(calls), warmup_us=samples[0], samples_us=samples[1:],
                    median_us=statistics.median(totals), min_us=totals[0], max_us=totals[-1])


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def worker(cases, start):
    hip = CtypesHipBackend(probe_bin=ROOT / "hip_probe")
    hip.init()
    hip.set_device(0)
    dev = hip.discover_device(0)
    issues = validate_mi300x_compatibility(dev, "gfx950", min_max_threads=1024)
    # ROCm 7.1.1 uses a generic name. Check the MI350X CU count and memory too.
    if (issues or dev.multi_processor_count != 256 or dev.total_global_mem < 280 * 2**30
            or dev.device_count != 1):
        raise ValueError((issues, dev.name))
    launch = native_launcher()
    emit(dict(device=dev.to_dict()))
    for item in cases[start:]:
        emit(dict(start=item["index"]))
        try:
            emit(run_case(hip, item, launch))
        except Exception as exc:
            emit(dict(status="error", error=str(exc)))
            return


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    cases = manifest["cases"]
    ids = [r["id"] for r in cases]
    if (len(set(ids)) != 744 or len(cases) != 744 or len({r["key"] for r in cases}) != 634
            or sha256("\n".join(sorted(ids)).encode()).hexdigest() != SIGNATURE
            or [r["index"] for r in cases] != list(range(744))):
        raise ValueError("unexpected corpus")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(cases, int(sys.argv[2]))
        return
    for item in cases:
        _, buffers, steps = read_case(item)
        for _, _, tokens in steps:
            for t in tokens:
                relocate(t, [0]*len(buffers), buffers)
    if sys.argv[1:] == ["--check"]:
        print("744 fixtures verified")
        return
    if len(sys.argv) != 1:
        raise ValueError("unexpected options")
    # Keep a durable prefix if a GPU error kills the HIP process. Restart
    # only for the remaining cases, never count a missing result as a pass.
    import select
    with Path("results.jsonl").open("x") as log:
        cursor = errors = 0
        while cursor < len(cases):
            proc = subprocess.Popen([sys.executable, "-B", __file__, "--worker", str(cursor)],
                                    stdout=subprocess.PIPE, bufsize=0)
            try:
                def receive():
                    if not select.select([proc.stdout], [], [], 90)[0]:
                        raise TimeoutError("HIP worker timeout")
                    return json.loads(proc.stdout.readline())
                info = receive()["device"]
                if not cursor:
                    Path("device.json").write_text(json.dumps(info, indent=2))
                    print(info, flush=True)
                while cursor < len(cases):
                    item = cases[cursor]
                    if receive()["start"] != cursor:
                        raise ValueError("journal out of sequence")
                    try:
                        row = receive()
                    except (TimeoutError, json.JSONDecodeError) as exc:
                        row = dict(status="error", error=str(exc))
                    row.update(index=cursor, id=item["id"], key=item["key"],
                               hsaco_sha256=item["files"]["program.hsaco"])
                    print(json.dumps(row), file=log, flush=True)
                    cursor += 1
                    if cursor % 50 == 0 or row["status"] != "pass":
                        print(cursor, row["status"], row.get("error", ""), flush=True)
                    errors = errors+1 if row["status"] == "error" else 0
                    if errors >= 3 or "guard corruption" in row.get("error", ""):
                        raise RuntimeError("stopping after repeat errors or guard corruption")
                    if errors:
                        break
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    print("complete", cursor, flush=True)


if __name__ == "__main__":
    main()
