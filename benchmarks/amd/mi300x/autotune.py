#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Select resident matrix schedules from verified, paired MI350X sweeps."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import fp64
import matrix
from hip_runtime import DeviceInfo, validate_mi300x_compatibility

MARGIN = 1.03
WAVE = ("1_1_128", "2_1_128", "4_1_128", "1_8_128", "2_8_128",
        "4_8_128", "2_4_128", "4_4_128", "2_8_64", "4_8_64", "4_8_256")
BURST = ("1_4_128", "1_8_128", "1_16_128", "2_2_128", "2_4_128",
         "2_8_128", "2_4_64", "2_8_64", "4_2_64", "4_2_128", "4_2_256")


def environment(device):
    d = DeviceInfo(**device)
    if (validate_mi300x_compatibility(d, "gfx950", min_max_threads=256)
            or d.device_count != 1 or d.multi_processor_count != 256
            or d.hip_runtime_version <= 0 or d.hip_driver_version <= 0):
        raise ValueError("unqualified device or missing HIP version")
    # Ignore machine-specific bus addresses. Keep the device ABI and driver.
    return {k: v for k, v in device.items() if k not in
            ("pci_bus_id", "device_id", "probe_source")}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def groups(study):
    for n in matrix.SIZES:
        if study is None:
            variants = ["wave_"+v for v in WAVE] + ["burst_"+v for v in BURST]
            yield n, "f64", "k1", "p2", variants
        elif study == "p11":
            for dtype in ("f16", "bf16"):
                for layout, control in [("k8", "reuse"), ("row", "row")]:
                    variants = [v for v in matrix.P11 if v != "k16"
                                and ("row" in v) == (layout == "row")]
                    yield n, dtype, layout, control, variants
        else:
            raise ValueError("expected P3 burst or P11 matrix sweep")


def name(n, dtype, variant):
    return f"gemm_{n}_{variant}" + ("" if dtype == "f64" else "_"+dtype)


def summary(report):
    matrix.validate(report)
    cases = report["manifest"]["cases"]
    if len(cases) != len({c["name"] for c in cases}):
        raise ValueError("duplicate candidate")
    rows = report["rows"]
    for result in [report, *rows]:
        if any(result.get(flag, True) is not True
               for flag in ("ok", "guards_ok", "input_preserved")):
            raise ValueError("unsuccessful matrix verification")
    sums = report["manifest"]["sha256"]
    return {case["name"]: (case, sums.get(case["name"]+".hsaco"),
                           (statistics.median(a["ns"]), statistics.median(b["ns"])))
            for case, a, b in zip(cases, rows, reversed(rows))}


def verify_case(item, n, dtype, layout):
    case, fingerprint, _ = item
    dbl = dtype == "f64"
    if (case["n"] != n or case["unit_bytes"] != 1 or case["spills"] != 0
            or case["input"] != (16 if dbl else 4)*n*n
            or case["output"] != (8 if dbl else 4)*n*n
            or case["block"] not in (64, 128, 256) or case["grid"] <= 0
            or case.get("group", 1) != (8 if layout == "k8" else 1)
            or not isinstance(fingerprint, str) or len(fingerprint) != 64):
        raise ValueError("invalid measured object or layout")


def select(training, confirmation, objects):
    env = environment(training["device"])
    study = training["manifest"].get("study")
    if (env != environment(confirmation["device"])
            or confirmation["manifest"].get("study") != study
            or training["utc"] == confirmation["utc"]):
        raise ValueError("need a distinct confirmation run on a matching device stack")
    train, confirm = summary(training), summary(confirmation)
    choices = []
    for n, dtype, layout, baseline, variants in groups(study):
        def sample(table, v):
            key = name(n, dtype, v)
            if key not in table:
                raise ValueError(f"missing trial {key}")
            item = table[key]
            verify_case(item, n, dtype, layout)
            c = item[0]
            if dtype != "f64":
                tiles = 4 if "tile4" in v else 2
                if c["block"] != 256 or c["grid"] != (n//(32*tiles))**2:
                    raise ValueError("incorrect panel launch geometry")
            elif v.startswith(("burst_", "wave_")):
                _, tiles, _, block = v.split("_")
                if c["block"] != int(block) or c["grid"] != (n//(16*int(tiles)))**2*64//int(block):
                    raise ValueError("incorrect FP64 launch geometry")
            return item

        candidates = {v: sample(train, v) for v in variants}
        # Pick once using the slower direction. Confirmation cannot rerank.
        winner = min(candidates, key=lambda v: (max(candidates[v][2]), v))
        control = sample(train, baseline)
        candidate = candidates[winner]
        check = sample(confirm, "auto" if study is None else winner)
        check_control = sample(confirm, baseline)
        ratios = [b/t for ref, test in [(control, candidate), (check_control, check)]
                  for b, t in zip(ref[2], test[2])]
        status = "selected"
        for variant, before, after in [(baseline, control, check_control),
                                       (winner, candidate, check)]:
            if (before[1] != after[1] or any(before[0][q] != after[0][q]
                    for q in ("grid", "block", "input", "output"))):
                status = "confirmation-mismatch"
                break
            obj = objects / (name(n, dtype, variant)+".hsaco")
            if not obj.is_file() or fp64.digest(obj) != before[1]:
                status = "remeasure-object"
                break
        if status == "selected" and winner != baseline and min(ratios) < MARGIN:
            status = "insufficient-margin"
        choices.append(dict(n=n, dtype=dtype, layout=layout, variant=winner, status=status,
                            sha256=candidate[1], control=baseline, training_ns=candidate[2],
                            confirmation_ns=check[2], minimum_ratio=min(ratios),
                            grid=candidate[0]["grid"], block=candidate[0]["block"]))
    return dict(schema=1, device=env, training=digest(training), confirmation=digest(confirmation),
                margin=MARGIN, choices=choices)


def lookup(profile, device, objects, n, dtype, layout):
    """Return a measured variant and bytes for Rust compile_measured_matrix."""
    if (profile["schema"] != 1 or profile["margin"] != MARGIN
            or profile["device"] != environment(device)):
        raise ValueError("profile environment mismatch")
    matches = [q for q in profile["choices"] if (q["n"], q["dtype"], q["layout"]) == (n, dtype, layout)]
    if len(matches) != 1 or matches[0]["status"] != "selected":
        raise ValueError("no qualified schedule for this workload")
    q = matches[0]
    variant = q["variant"]
    if variant != q["control"] and not q["minimum_ratio"] >= MARGIN:
        raise ValueError("unconfirmed improvement")
    study = None if dtype == "f64" else "p11"
    if not any((n, dtype, layout) == (size, precision, order) and variant in variants
               for size, precision, order, _, variants in groups(study)):
        raise ValueError("unrecognized schedule")
    data = (objects / (name(n, dtype, variant)+".hsaco")).read_bytes()
    if hashlib.sha256(data).hexdigest() != q["sha256"]:
        raise ValueError("measured artifact changed")
    return variant, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--training", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--objects", type=Path, default=fp64.HERE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output file")
    if args.live:
        if args.training or args.confirmation or args.objects != fp64.HERE:
            parser.error("live mode uses the packaged P11 objects")
        manifest = json.loads((fp64.HERE/"manifest.json").read_bytes())
        if manifest.get("study") != "p11":
            parser.error("live mode requires a P11 bundle")
        paths = [args.out.with_suffix(f".{part}.json") for part in ("training", "confirmation")]
        if any(p.exists() for p in paths):
            parser.error("run output already exists")
        reports = [fp64.live(matrix.buffers, matrix.validate, destination=p) for p in paths]
    else:
        if not (args.training and args.confirmation):
            parser.error("supply both saved reports or use --live")
        reports = [json.loads(p.read_bytes()) for p in (args.training, args.confirmation)]
    profile = select(*reports, args.objects)
    with args.out.open("x") as f:
        json.dump(profile, f, indent=2, allow_nan=False)
        f.write("\n")
    for row in profile["choices"]:
        print(row["n"], row["dtype"], row["layout"], row["variant"], row["status"],
              f'{row["minimum_ratio"]:.3f}x minimum vs {row["control"]}')


if __name__ == "__main__":
    main()
