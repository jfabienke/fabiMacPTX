"""Compare textual PTX, AIR and Native KIR using the same O3 compiler and G13 queue."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess
import tempfile

import air_metal
from fixture_runner import digest, encode
import guarded
import native_scaling
import region_steps
import scaling
from silicon import arena, require

OUT = Path("target/frontend-comparison")
TIMER = OUT / "release/examples/frontends"
RESULTS = scaling.HERE / "results"
PINS = RESULTS / "frontend-pins.json"
FORMATS = ("ptx", "air", "kir")
BUILD_FORMATS = ("ptx6", "air", "kir", "ptx")
ROUNDS = {"build": 8, "gpu": 3, "pointwise": 3, "smoke": 1}
PLAN = air_metal.PLAN
REVIEWED = "807055447c2299a97db440eb70649dd11c5f1ac5ba28e76d1adaa1cc73c116c2"
CANONICAL = "243170608e1f4d8a93a6545481376221533c714925575c1e33ea4e115fda9d1b"
CANONICAL_OUT = Path("target/frontend-canonical")
BUNDLE = "5c05253d77c2a34169780ecb09743ae9dce8b7ce9bb2a069f01d0b5d98c96736"


def originals():
    return dict(
        ptx=native_scaling.pins()["ptx"],
        air=air_metal.reviewed(stage="immediates"),
        kir=native_scaling.pins()["native"],
    )


def source(fmt, label):
    if fmt == "ptx":
        return scaling.module(label)
    return (air_metal.AIR if fmt == "air" else native_scaling.KIR).read_bytes()


def ptx_bundle():
    # Keep one header and six unmodified entry bodies in the AIR/KIR order.
    # This text is timed offline only. Every shader must match the standalone PTX.
    data = scaling.module("VecAdd_kernel")
    for label in ("fma_serial", "gemm4"):
        module = scaling.module(label)
        data += b"\n" + module[module.index(b".visible .entry ") :]
    entries = re.findall(rb"(?m)^\.visible \.entry (\w+)\(", data)
    require(
        entries == [b"VecAdd_kernel", b"fma_serial", b"fma_four", b"row_sum", b"gemm", b"gemm4"],
        "unexpected PTX bundle",
    )
    require(digest(data) == BUNDLE, "unexpected PTX six-entry module")
    return data


def entry(label):
    return "row_sum" if label == "batch_sum" else label


def prepare_one(fmt, label, n, ref, out=OUT):
    key = f"{label}-{n}"
    src = source(fmt, label)
    require(digest(src) == ref[fmt], "changed source")
    case, access = scaling.fixture(label, n)
    access = air_metal.policy(label, case, access, "immediates")
    with tempfile.TemporaryDirectory() as tmp:
        job = guarded.prepare(
            Path(tmp), out / "release/fabimacptx", src, entry(label), case, access, batch_loads=True
        )
        pin = {fmt: digest(src), "evidence": job.evidence, "bindings": job.bindings}
        check_pin(pin, ref, fmt, label, n)
        (out / f"{fmt}-{key}.bin").write_bytes(job.pin.read_bytes())
        (out / f"{fmt}-{key}.json").write_bytes(encode(pin))
    return key


def check_pin(pin, ref, fmt, label, n):
    require(
        pin[fmt] == ref[fmt]
        and region_steps.interface(pin) == region_steps.interface(ref)
        and all(
            pin["evidence"][k] == ref["evidence"][k]
            for k in ("tier", "fp", "guarded_case_sha256", "arena_sha256")
        ),
        "ABI, source or result changed",
    )
    new, old = map(region_steps.traffic, (pin, ref))
    old.pop("backedges", None)
    edges = {"gemm": (n // 8 - 1) * n * n // 32, "gemm4": (n // 2 - 1) * n * n // 128}.get(label, 0)
    require(new.pop("backedges", 0) == edges and new == old, f"traffic mismatch {new} {old}")


def prepare(workers, out=OUT):
    refs = originals()
    errors = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(prepare_one, fmt, label, n, refs[fmt][f"{label}-{n}"], out): (fmt, label, n)
            for label, n in PLAN
            for fmt in FORMATS
        }
        for task in as_completed(tasks):
            ident = tasks[task]
            if task.exception():
                print("failed", *ident, task.exception(), flush=True)
                errors += 1
            else:
                print("pass", *ident, flush=True)
    require(not errors, f"{errors} failed preflights")


def inventory(out=OUT):
    return {
        fmt: {f"{label}-{n}": json.loads((out / f"{fmt}-{label}-{n}.json").read_bytes()) for label, n in PLAN}
        for fmt in FORMATS
    }


def reviewed(canonical=False):
    pins = json.loads(PINS.read_bytes())
    require(digest(encode(pins)) == REVIEWED, "unreviewed frontend inventory")
    refs = originals()
    for fmt in FORMATS:
        for label, n in PLAN:
            key = f"{label}-{n}"
            pin = pins[fmt][key]
            check_pin(pin, refs[fmt][key], fmt, label, n)
            require(
                region_steps.traffic(pin) == region_steps.traffic(pins["air"][key]),
                "frontend memory traffic or trip count mismatch",
            )
    if canonical:
        # Derive the target only from the reviewed Native KIR artifacts.
        # Keep the original source hash for each frontend.
        for label, n in PLAN:
            if label == "VecAdd_kernel":
                key = f"{label}-{n}"
                for fmt in ("air", "ptx"):
                    for field in ("evidence", "bindings"):
                        pins[fmt][key][field] = pins["kir"][key][field]
        require(digest(encode(pins)) == CANONICAL, "unexpected canonical inventory")
    return pins


def order(index, trial, mode):
    formats = BUILD_FORMATS if mode == "build" else FORMATS
    start = (index + trial - 1) % len(formats)
    return formats[start:] + formats[:start]


def health():
    raw = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-w", "0"])
    fields = [re.search(rb'"' + name + rb'"=(\d+)', raw) for name in (b"recoveryCount", b"lastRecoveryTime")]
    require(all(fields), "missing recovery counters")
    return [int(field[1]) for field in fields]


def live_host():
    require(
        os.getenv("FABIMACPTX_LIVE_GO") == "1" and os.getenv("FABIMACPTX_HOST_ALLOW") == "Mac13,2",
        "expected live opt-ins",
    )
    require(
        subprocess.check_output(["sysctl", "-n", "hw.model"]).strip() == b"Mac13,2"
        and subprocess.check_output(["sw_vers", "-buildVersion"]).strip() == b"26B131",
        "expected dedicated M1 Ultra",
    )
    return health()


def compile_times(path, name, case, ranges, size, pin, timer=TIMER):
    values = (case["grid"][0], case["params"][3]["u32"], *(ranges[k][0] for k in "xyz"), size)
    timings = {"module_bytes": path.stat().st_size, "source": digest(path.read_bytes())}
    for mode in ("bypass", "cache"):
        data = json.loads(subprocess.check_output([timer, path, name, *map(str, values), mode], timeout=60))
        code = bytes.fromhex(data.pop("code"))
        require(
            digest(code) == pin["evidence"]["trace"]["si_sha256"]
            and all(data.pop(k) == pin["bindings"][k] for k in ("uniform_hex", "usc_hex"))
            and data.pop("hits") == (21 if mode == "cache" else 0),
            "timer artifact or cache mismatch",
        )
        timings[mode] = data.pop("builds_ns")
        require(
            timings.setdefault("shader", dict(data, bytes=len(code))) == dict(data, bytes=len(code)),
            "inconsistent shader metadata",
        )
    timings["si_sha256"] = pin["evidence"]["trace"]["si_sha256"]
    return timings


def cases(mode):
    if mode == "pointwise":
        return [case for case in PLAN if case[0] == "VecAdd_kernel"]
    return air_metal.SMALL if mode == "smoke" else PLAN


def run(rows, mode, canonical=False):
    root = CANONICAL_OUT if canonical else OUT
    live = mode in ("smoke", "gpu", "pointwise")
    baseline = live_host() if live else None
    pins = reviewed(canonical)
    if live:
        require(inventory(root) == pins, "run matching offline qualification first")
    plan = cases(mode)
    reps = 3 if mode == "smoke" else 101
    rounds = ROUNDS[mode]
    with rows.open("x") as out, tempfile.TemporaryDirectory() as tmp:
        for trial in range(1, rounds + 1):
            print(mode, trial, flush=True)
            for label, n in plan if trial % 2 else reversed(plan):
                key = f"{label}-{n}"
                case, _ = scaling.fixture(label, n)
                initial, ranges, expected = arena(case)
                guarded_case = encode(dict(case, buffer_guards=True))
                case_hash, output_hash = digest(guarded_case), digest(expected)
                name = entry(label)
                case_path = Path(tmp) / "case.json"
                if live:
                    case_path.write_bytes(guarded_case)
                row = dict(
                    label=label,
                    n=n,
                    trial=trial,
                    order=order(plan.index((label, n)), trial, mode),
                    mode=mode,
                    pins=CANONICAL if canonical else REVIEWED,
                    health=baseline,
                )
                for fmt in row["order"]:
                    pin = pins["ptx" if fmt == "ptx6" else fmt][key]
                    evidence = pin["evidence"]
                    src = ptx_bundle() if fmt == "ptx6" else source(fmt, label)
                    require(
                        (fmt == "ptx6" or digest(src) == pin[fmt])
                        and case_hash == evidence["guarded_case_sha256"]
                        and output_hash == evidence["arena_sha256"],
                        f"{key} input changed",
                    )
                    path = Path(tmp) / ("scaling.ll" if fmt == "air" else f"scaling.{fmt}")
                    path.write_bytes(src)
                    if live:
                        binary = (root / f"{fmt}-{key}.bin").read_bytes()
                        require(digest(binary) == evidence["trace"]["si_sha256"], "shader changed")
                        image = Path(tmp) / "required.bin"
                        image.write_bytes(binary)
                        cmd = [
                            root / "release/fabimacptx",
                            "eval",
                            path,
                            "--kernel",
                            name,
                            "--case",
                            case_path,
                            "--g13",
                            "--O3",
                            "--fp",
                            "strict",
                            "--sb",
                            "batch0",
                            "--device-output-hex",
                        ]
                        job = guarded.Prepared(name, cmd, image, pin["bindings"], evidence, expected)
                        require(health() == baseline, "recovery changed before dispatch")
                        _, row[fmt] = job.dispatch(reps)
                        require(health() == baseline, "recovery changed after dispatch")
                    else:
                        row[fmt] = compile_times(
                            path, name, case, ranges, len(initial), pin, root / "release/examples/frontends"
                        )
                print(encode(row).decode(), file=out, flush=True)


def measures(sample, mode):
    if mode != "build":
        require(guarded.valid_live(sample, 3 if mode == "smoke" else 101), "invalid GPU measurement")
        return tuple(sample[k] / 1000 for k in ("p50_ns", "p90_ns", "p99_ns"))
    for name in ("bypass", "cache"):
        require(
            len(sample[name]) == 22
            and all(
                len(pair) == 2 and all(type(t) is int and t >= 0 for t in pair) and sum(pair) > 0
                for pair in sample[name]
            ),
            "invalid build samples",
        )
    uncached = sample["bypass"][1:]
    return (
        sum(sample["cache"][0]) / 1000,
        median(map(sum, uncached)) / 1000,
        median(a for a, b in uncached) / 1000,
        median(b for a, b in uncached) / 1000,
        median(map(sum, sample["cache"][1:])) / 1000,
    )


def summarize(rows, mode, canonical=False):
    plan = cases(mode)
    rounds = ROUNDS[mode]
    formats = BUILD_FORMATS if mode == "build" else FORMATS
    require(len(rows) == len(plan) * rounds, "incomplete comparison")
    baseline = rows[0]["health"]
    require(
        baseline is None
        if mode == "build"
        else isinstance(baseline, list)
        and len(baseline) == 2
        and all(type(t) is int and t >= 0 for t in baseline),
        "bad health counters",
    )
    values, shaders = {}, {}
    pins = reviewed(canonical) if mode == "build" else None
    for row in rows:
        key, trial = (row["label"], row["n"]), row["trial"]
        require(
            row["mode"] == mode
            and row["pins"] == (CANONICAL if canonical else REVIEWED)
            and key in plan
            and row["health"] == baseline
            and type(trial) is int
            and 1 <= trial <= rounds
            and tuple(row["order"]) == order(plan.index(key), trial, mode),
            "unexpected case or order",
        )
        for fmt in formats:
            samples = values.setdefault((fmt, key), {})
            require(trial not in samples, "duplicate trial")
            if mode == "build":
                sample = row[fmt]
                kind = "ptx" if fmt == "ptx6" else fmt
                pin = pins[kind][f"{key[0]}-{key[1]}"]
                expected = BUNDLE if fmt == "ptx6" else pin[kind]
                require(
                    sample["source"] == expected
                    and sample["si_sha256"] == pin["evidence"]["trace"]["si_sha256"],
                    "unexpected source or executable",
                )
                shader = (sample["shader"], sample["source"], sample["module_bytes"])
                require(shaders.setdefault((fmt, key), shader) == shader, "shader changed between rounds")
            samples[trial] = measures(row[fmt], mode)
    times = {key: tuple(map(median, zip(*samples.values()))) for key, samples in values.items()}
    for label in ["all", *dict.fromkeys(label for label, _ in plan)]:
        keys = [k for k in plan if label == "all" or k[0] == label]
        for fmt in formats:
            group = [times[fmt, k] for k in keys]
            print(label, fmt, *(f"{geometric_mean(column):.3f}" for column in zip(*group)))
    return times


def write_csv(path, mode, times):
    columns = (
        ("first", "uncached", "parse", "codegen", "cached") if mode == "build" else ("p50", "p90", "p99")
    )
    formats = BUILD_FORMATS if mode == "build" else FORMATS
    with path.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["label", "size", *(f"{fmt}_{k}_us" for fmt in formats for k in columns)])
        for label, n in cases(mode):
            writer.writerow([label, n, *(f"{t:.4f}" for fmt in formats for t in times[fmt, (label, n)])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *ROUNDS))
    parser.add_argument("rows", nargs="?", type=Path)
    parser.add_argument(
        "--run", action="store_true", help="collect samples, requires live opt-ins for smoke/gpu"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--csv", type=Path, help="write per-case comparisons to a new file")
    parser.add_argument("--canonical", action="store_true", help="use the o3-canonical build and pins")
    args = parser.parse_args()
    root = CANONICAL_OUT if args.canonical else OUT
    if args.mode == "prepare":
        prepare(args.workers, root)
        require(inventory(root) == reviewed(args.canonical), "offline qualification differs from reviewed pins")
        return
    if not args.rows:
        parser.error("provide a JSONL path")
    if args.run:
        run(args.rows, args.mode, args.canonical)
    print(
        "workload format",
        "first uncached parse codegen cached" if args.mode == "build" else "p50 p90 p99",
        "(microseconds)",
    )
    times = summarize([json.loads(line) for line in args.rows.read_text().splitlines()], args.mode, args.canonical)
    if args.csv:
        write_csv(args.csv, args.mode, times)


if __name__ == "__main__":
    main()
