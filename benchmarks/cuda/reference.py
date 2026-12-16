"""M25 exact-output comparisons of pinned PTX on NVIDIA and offline G13."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import check_samples
import execution_cases
from fixture_runner import digest, encode

MODULES = {
    "cuda-samples_cpp_0_Introduction_matrixMul_matrixMul.ptx":
        "dc9c3409bb258ef6cc06b83bcaa44deaf63f9151d738f55ab0eabd0861d056c9",
    "cuda-samples_cpp_0_Introduction_simpleAtomicIntrinsics_simpleAtomicIntrinsics.ptx":
        "83c03c8a112c87346d5847dda59ef6628cb31c06da99e7a8f6ccb434dcef5315",
    "cuda-samples_cpp_2_Concepts_and_Techniques_reduction_reduction_kernel.ptx":
        "dc9c2633b344486b1d26de0c69dfc6ffc67d5f4d82b614aee6f3e4e1707f5ebb",
    "cuda-samples_cpp_2_Concepts_and_Techniques_scan_scan.ptx":
        "d6e43c9a718bcf5de8095551f32b595c1d0767fdde085b5ecda8fbc2381ec932",
}
GEMM = "_Z13MatrixMulCUDAILi16EEvPfS0_S0_ii"
ATOMIC = "_Z16increment_atomicPi"
REDUCE = "_Z7reduce6IiLj64ELb0EEvPT_S1_j"
SCAN = "_Z19scanExclusiveSharedP5uint4S0_j"
TIERS = ("O1", "O2", "O3")


def fixtures(directory):
    """Reuse the corpus generators. Only the four reviewed modules are eligible."""
    for file, sha in MODULES.items():
        if digest((directory/file).read_bytes()) != sha:
            raise ValueError(f"PTX digest mismatch for {file}")
    gemm, atomic, reduce, scan = MODULES
    inputs = []

    def capture(path, name, case):
        inputs.append((path, name, case))

    for generator, wanted, file in [(execution_cases.tiles, GEMM, gemm),
                                    (execution_cases.collectives, SCAN, scan)]:
        def select(name, *args, **kwargs):
            if name == wanted:
                execution_cases.workload(directory, {name: file}, capture)(name, *args, **kwargs)
        generator(select)

    execution_cases.contended_atomic(execution_cases.workload(directory, {ATOMIC: atomic}, capture))
    index = defaultdict(lambda: reduce)
    check_samples.reductions(directory, index,
                            lambda p, n, c: capture(p, n, c) if n == REDUCE else None)
    if {n for _, n, _ in inputs} != {GEMM, SCAN, REDUCE, ATOMIC}:
        raise ValueError("incomplete controls")
    check_samples.reductions(directory, index, capture, probe=True)
    if len(inputs) != 104 or len({n for _, n, _ in inputs}) != 104:
        raise ValueError("missing or duplicate reference fixture")
    for path, name, case in inputs:
        yield path, name, case, name not in {GEMM, SCAN, REDUCE, ATOMIC}


def pack_image(kind, spec):
    """Rebuild the standalone KIR image descriptor and tightly packed payload."""
    shape = spec.get("shape", [])
    if not 1 <= len(shape) <= 3 or any(type(n) is not int or not 0 < n < 2**32 for n in shape):
        raise ValueError("invalid image shape")
    count = math.prod(shape)
    if kind == "surface":
        if set(spec) != {"shape", "bytes"} or len(spec["bytes"]) != count or count > 2**32-17:
            raise ValueError("invalid surface payload")
        payload = bytes(spec["bytes"]) + bytes(-count % 4)
        tag = 0x4b530001
    else:
        fields = set(spec) - {"shape", "filter", "coordinates"}
        sampler = spec.get("filter", "point")
        coords = spec.get("coordinates", "texel")
        if (fields not in ({"rgba_f32"}, {"rgba_u32"}) or max(shape) > 2**24
                or count > 2**28-1 or sampler not in ("point", "linear")
                or coords not in ("texel", "normalized")):
            raise ValueError("invalid texture descriptor")
        field, = fields
        integer = field == "rgba_u32"
        if len(spec[field]) != count*4 or (integer and sampler == "linear"):
            raise ValueError("invalid texture payload or filter")
        flags = int(coords == "normalized") | (2 if sampler == "linear" else 0) | (4 if integer else 0)
        tag = 0x4b540000 | len(shape) << 8 | flags
        payload = pack({field[5:]: spec[field]})
    return struct.pack("<4I", *shape, *([1]*(3-len(shape))), tag) + payload


def pack_mipmap(levels):
    if not 1 <= len(levels) <= 25:
        raise ValueError("invalid level count")
    images = []
    offsets = []
    cursor = 16+4*len(levels)
    required = None
    for level in levels:
        image = pack_image("texture", level)
        width, height, _, tag = struct.unpack_from("<4I", image)
        if (len(level["shape"]) != 2 or "rgba_f32" not in level
                or required is not None and (width, height, tag) != required):
            raise ValueError("inconsistent mipmap levels")
        required = max(1, width//2), max(1, height//2), tag
        offsets.append(cursor)
        images.append(image)
        cursor += len(image)
    return pack({"u32": [len(levels), 0, 0, 0x4b4d0001, *offsets]}) + b"".join(images)


def pack(spec):
    """Serialize only exact, little-endian arrays used by the reviewed cases."""
    if len(spec) != 1:
        raise ValueError("ambiguous array")
    kind, values = next(iter(spec.items()))
    if kind == "mipmap":
        return pack_mipmap(values)
    if kind in ("texture", "surface"):
        return pack_image(kind, values)
    if kind == "zeros":
        return bytes(values)
    fmt, _, mode = kind.partition("_")
    if mode == "lin":
        start, step, count = values
        values = [start + i*step for i in range(count)]
    elif mode == "fill":
        values = [values[0]]*values[1]
    elif mode:
        raise ValueError("unsupported initializer")
    return struct.pack("<" + str(len(values)) + {"u32": "I", "f32": "f"}[fmt], *values)


def layout(case):
    if case.get("buffer_guards", True) is not True:
        raise ValueError("cannot disable buffer guards")
    if set(case) - {"buffer_guards", "bufs", "params", "block", "grid", "dynamic_shared", "check", "zero_shared",
                    "inactive_shuffle_down", "check_buffers", "constants"}:
        raise ValueError("unsupported reference binding")
    buffers = {key: pack(value) for key, value in case["bufs"].items()}
    check = dict(case["check"])
    if check.pop("buf") != "z" or check.pop("max_ulp", 0) != 0:
        raise ValueError("expected an exact z check")
    expected = pack(check)
    if len(expected) != len(buffers["z"]):
        raise ValueError("partial reference output")
    return buffers, expected


def device_profile(meta):
    if (not isinstance(meta["dev"], str) or not meta["dev"].strip()
            or meta["dev"].startswith("Apple ")
            or any(type(meta[k]) is not int or meta[k] <= 0 for k in ("driver", "sm", "bytes"))
            or meta["guards"] is not True):
        raise ValueError("invalid NVIDIA device metadata or guards")
    return meta["dev"], meta["driver"], meta["sm"]


def arguments(path, name, case, buffers):
    args = ["--reference", path, name,
            *map(str, case.get("grid", [1, 1, 1])), *map(str, case["block"]),
            str(case.get("dynamic_shared", 0))]
    order = []
    for arg in case["params"]:
        if set(arg) == {"buf"}:
            order.append(arg["buf"])
            args.append(f"b{len(buffers[order[-1]])}")
        elif set(arg) == {"u32"}:
            args.append(f"u{arg['u32']}")
        elif set(arg) == {"f32"}:
            bits = struct.unpack("<I", struct.pack("<f", arg["f32"]))[0]
            args.append(f"u{bits}")
        else:
            raise ValueError("unsupported reference parameter")
    if sorted(order) != sorted(buffers):
        raise ValueError("expected one pointer per buffer")
    raw = b"".join(buffers[key] for key in order)
    return args, order, raw


def readback(output, buffers, order):
    header, sep, data = output.partition(b"\n")
    meta = json.loads(header)
    if (not sep or meta["bytes"] != len(data) or len(data) != sum(map(len, buffers.values()))
            or meta["guards"] is not True):
        raise ValueError("invalid readback or guards")
    pos = 0
    for key in order:
        end = pos+len(buffers[key])
        if key == "z":
            result = data[pos:end]
        elif buffers[key] != data[pos:end]:
            raise ValueError(f"device modified input {key}")
        pos = end
    return result, meta


def launch(path, name, case, buffers, runner):
    args, order, raw = arguments(path, name, case, buffers)
    proc = subprocess.run([runner, *args], input=raw, capture_output=True, timeout=120, check=True)
    result, meta = readback(proc.stdout, buffers, order)
    device_profile(meta)
    return result, meta


def offline(path, name, case, buffers, cli):
    # Compare raw words at every tier. The named sum check is applied outside
    # eval so a mathematical discrepancy cannot suppress simulator execution.
    config = dict(case)
    del config["check"]
    config["bufs"] = {k: {"u32": execution_cases.words(v)} for k, v in buffers.items()}
    initial = bytearray()
    for key in sorted(buffers):
        initial.extend(bytes(-len(initial) % 256))
        if key == "z":
            start = len(initial)
        initial.extend(buffers[key])
    end = start+len(buffers["z"])
    shaders = {}
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp)/"case.json"
        fixture.write_bytes(encode(config))
        for tier in TIERS:
            proc = subprocess.run([cli, "eval", path, "--kernel", name, "--case", fixture,
                                   "--g13", "--"+tier, "--fp", "contract", "--cpu-output-hex"],
                                  capture_output=True, timeout=120)
            row = json.loads(proc.stdout)
            if (proc.returncode or row["ok"] is not True or row["kernel"] != name
                    or row["tier"] != tier or row["mode"] != "g13" or row["fp"] != "contract"
                    or row["sim_ok"] is not True or row["sim_ulp"] != 0):
                raise ValueError(f"{tier} interpreter/simulator mismatch: {str(row)[:512]}")
            arena = bytes.fromhex(row["cpu_output_hex"])
            if len(arena) != len(initial):
                raise ValueError(f"{tier} wrong CPU output length")
            if not shaders:
                initial[start:end] = arena[start:end]
            if arena != initial:
                raise ValueError(f"{tier} modified input, padding or reference")
            shaders[tier] = row["hash"]
    return bytes(initial[start:end]), shaders


def descriptor(path, name, case, probe):
    item = dict(file=path.name, entry=name, ptx_sha256=MODULES[path.name],
                case_sha256=digest(encode(case)), probe=probe, block=case["block"],
                grid=case.get("grid", [1, 1, 1]), shared=case.get("dynamic_shared", 0))
    return dict(item, id=digest(encode(item)))


def read_cuda(path):
    records = {}
    device = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["backend"] != "cuda":
                raise ValueError("invalid backend for NVIDIA results")
            meta = row["device"]
            profile = device_profile(meta)
            if row["id"] in records or (device and profile != device):
                raise ValueError("duplicate, invalid or mixed NVIDIA results")
            device = profile
            records[row["id"]] = row
    if not records:
        raise ValueError("empty NVIDIA results")
    return records


def compare_cuda(records, item, expected, got, total):
    row = records.pop(item["id"], None)
    if (not row or encode({k: row[k] for k in item}) != encode(item)
            or row["device"]["bytes"] != total or row["expected_hex"] != expected.hex()):
        raise ValueError("missing or stale NVIDIA case")
    raw = bytes.fromhex(row["output_hex"])
    if (len(raw) != len(expected) or digest(raw) != row["output_sha256"]
            or row["math_ok"] is not (raw == expected)):
        raise ValueError("inconsistent NVIDIA output")
    return dict(device=row["device"], nvidia_math_ok=raw == expected,
                nvidia_matches_kir=raw == got, nvidia_output_hex=raw.hex())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--cuda-runner", type=Path, help="execute on NVIDIA device 0")
    backend.add_argument("--compare", type=Path, help="compare saved NVIDIA JSONL to all G13 tiers")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    records = read_cuda(args.compare) if args.compare else {}
    stats = Counter()
    for path, name, case, probe in fixtures(args.directory):
        if probe and args.controls_only:
            continue
        item = descriptor(path, name, case, probe)
        buffers, expected = layout(case)
        row = dict(item, expected_hex=expected.hex())
        try:
            if args.cuda_runner:
                got, meta = launch(path, name, case, buffers, args.cuda_runner)
                row.update(backend="cuda", device=meta)
            else:
                got, shaders = offline(path, name, case, buffers, args.cli)
                row.update(backend="offline", shaders=shaders, fp="contract")
                if args.compare:
                    row.update(compare_cuda(records, item, expected, got, sum(map(len, buffers.values()))))
                else:
                    row["nvidia"] = "pending"
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", None)
            raise SystemExit(f"{name}: {detail or exc}") from exc
        row.update(output_hex=got.hex(), output_sha256=digest(got), math_ok=got == expected)
        print(json.dumps(row, sort_keys=True), flush=True)
        stats["cases"] += 1
        stats["math_mismatches"] += int(got != expected)
        stats["control_failures"] += int(not probe and got != expected)
        if args.compare:
            stats["nvidia_mismatches"] += int(not row["nvidia_matches_kir"])
            stats["nvidia_math_mismatches"] += int(not row["nvidia_math_ok"])
    if records:
        raise SystemExit("unexpected NVIDIA results")
    print(json.dumps(stats), file=sys.stderr)
    if stats["control_failures"]:
        raise SystemExit("control case failed")
    if stats["nvidia_mismatches"]:
        raise SystemExit("NVIDIA and KIR outputs differ")


if __name__ == "__main__":
    main()
