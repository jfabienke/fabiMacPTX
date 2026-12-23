"""Summarize matched adapter measurements. All times are in nanoseconds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import geometric_mean, median

MAPPED = {"baseline", "split", "mapped", "mapped_copy", "fill", "keys", "separate", "grouped"}


def measure(row):
    setup = row["setup_ns"]
    first = row["first_result_ns"]
    dispatch = row["dispatch_ns"]
    gpu = row["ns"]
    compile_ns = row.get("deferred_compile_ns", 0)
    captured = row.get("captured", False)
    mapped = row.get("mapped", False)
    if (type(captured) is not bool or type(mapped) is not bool or (mapped and captured)
            or ((captured or mapped) and row["mode"] != "replay")):
        raise ValueError("invalid replay capture")
    count = row.get("commands_per_sample", 1)
    requests = row.get("requests_per_sample", 1)
    if (type(count) is not int or type(requests) is not int or not 1 <= count <= 128
            or requests not in (1, count) or (not mapped and count != 1)):
        raise ValueError("invalid command group")
    if captured or mapped or any(k in row for k in ("arena_bytes", "warm_upload_bytes", "publish_bytes",
                                                  "capture_output_bytes", "warm_fill_bytes", "first_publish_bytes")):
        uploaded = row.get("warm_upload_bytes", -1)
        arena = row.get("arena_bytes", -1)
        published = row.get("publish_bytes", -1)
        output = row.get("capture_output_bytes", 0)
        filled = row.get("warm_fill_bytes", 0)
        if (any(type(x) is not int for x in (arena, uploaded, published, output, filled))
                or arena <= 0 or min(uploaded, filled) < 0 or uploaded + filled > arena * count
                or (mapped and (type(row.get("first_publish_bytes")) is not int or row["first_publish_bytes"] != 0))
                or (not mapped and filled != 0)
                or published != (0 if captured or mapped else uploaded)
                or output != (arena if captured else 0)):
            raise ValueError("invalid resident copy counts")
    if (row["verified"] is not True or len(setup) != 3 or min(setup) < 0
            or not gpu or min(gpu) <= 0 or len(dispatch) != len(gpu) + 1
            or min(dispatch) <= 0 or first < sum(setup) + dispatch[0]
            or not 0 <= compile_ns <= dispatch[0]):
        raise ValueError("invalid verification, sample count or timing")
    return first, median(dispatch[1:]) / count, median(gpu) / count, sum(setup) + compile_ns


def summarize(rows, variants, rounds):
    grouped = defaultdict(dict)
    volumes = {}
    fills = {}
    for row in rows:
        key = (row["label"], row["n"])
        variant, trial = row["variant"], row["round"]
        group = grouped[variant, key]
        if trial in group or variant not in variants or row["mode"] != variants[variant]:
            raise ValueError("duplicate or unexpected measurement")
        if (variant in ("capture", "captured", "overlap_capture")) != row.get("captured", False):
            raise ValueError("incorrect replay contract")
        if (variant in MAPPED) != row.get("mapped", False):
            raise ValueError("incorrect mapping contract")
        if (variant == "split") != ("output_view_bytes" in row):
            raise ValueError("incorrect split output contract")
        if variant == "split":
            view = row["output_view_bytes"]
            if (type(view) is not int or view % 4 or not 0 < view < row["arena_bytes"]
                    or row["warm_fill_bytes"] > view):
                raise ValueError("invalid output view length")
        if (row.get("commands_per_sample", 1) != (8 if variant in ("separate", "grouped") else 1)
                or row.get("requests_per_sample", 1) != (8 if variant == "separate" else 1)):
            raise ValueError("incorrect group size or handoff count")
        if variant in MAPPED and variant != "mapped_copy":
            if rounds > 1 and ("commands_per_sample" not in row or "requests_per_sample" not in row):
                raise ValueError("missing command counts")
            if row["warm_upload_bytes"] != 0 or "warm_fill_bytes" not in row:
                raise ValueError("expected an in-place fill")
            filled = row["warm_fill_bytes"]
            if fills.setdefault(key, filled) != filled:
                raise ValueError("inconsistent fill sizes")
        if rounds > 1:
            textual = variant in ("air", "prior", "capture") or variant in MAPPED
            if len(row["ns"]) != 21 or textual != row.get("text_air", False):
                raise ValueError("expected 21 measurements and the selected library")
            if ((variant == "pack") != row.get("preimported", False)
                    or (not textual) != row["metallib"]
                    or (variant != "metal") != (row.get("deferred_compile_ns", 0) > 0)):
                raise ValueError("inconsistent library or deferred compilation")
            if ("prior" in variants or "mapped" in variants or "grouped" in variants) and variant != "metal":
                volume = (row["arena_bytes"], row["warm_upload_bytes"] if "prior" in variants else None)
                if volumes.setdefault(key, volume) != volume:
                    raise ValueError("different arena or copy volumes across replay runs")
        group[trial] = measure(row)
    keys = sorted({key for _, key in grouped})
    if len(keys) != 23:
        raise ValueError("expected all 23 scaling cases")
    results = {}
    for variant in variants:
        cases = []
        for key in keys:
            trials = grouped[variant, key]
            if sorted(trials) != list(range(1, rounds+1)):
                raise ValueError(f"incomplete {variant} {key}")
            cases.append(tuple(map(median, zip(*trials.values()))))
        results[variant] = cases
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steps", action="store_true", help="compare incremental runs to the original live adapter")
    group.add_argument("--memory-steps", action="store_true", help="compare resident runs to full staging")
    group.add_argument("--paired-replay", action="store_true", help="compare two resident clients in rotating order")
    group.add_argument("--compact-steps", action="store_true", help="compare snapshot and digest experiments")
    group.add_argument("--warm-replay", action="store_true", help="compare mutable commands and immutable capture")
    group.add_argument("--warm-steps", action="store_true", help="compare warm dispatch experiments")
    group.add_argument("--mapped", action="store_true", help="compare single commands including mapped reads")
    group.add_argument("--large", action="store_true", help="compare Metal and mapped replay before and after the large-buffer changes")
    group.add_argument("--groups", action="store_true", help="per-command throughput of eight-command samples")
    group.add_argument("--mapped-steps", action="store_true", help="compare mapped buffer experiments")
    args = parser.parse_args()
    if args.steps:
        variants = dict(before="live", replay="replay", native="replay", buffers="replay",
                        prequalified="replay", span="replay", final="replay")
    elif args.memory_steps:
        variants = dict.fromkeys(["staged", "resident", "parallel", "prepare", "thresholds", "overlap"], "replay")
    elif args.paired_replay:
        variants = dict(metal="apple", air="replay", prior="replay", pack="replay")
    elif args.compact_steps:
        variants = dict.fromkeys(["before", "balanced", "compact", "worker", "hash", "concurrent", "early"], "replay")
    elif args.warm_replay:
        variants = dict(metal="apple", prior="replay", air="replay", capture="replay")
    elif args.warm_steps:
        variants = dict.fromkeys(["before", "spin", "captured", "overlap_capture", "mutable", "vector"], "replay")
    elif args.mapped:
        variants = dict(metal="apple", air="replay", capture="replay", mapped="replay")
    elif args.large:
        variants = dict(metal="apple", baseline="replay", mapped="replay", split="replay")
    elif args.groups:
        variants = dict(separate="replay", grouped="replay")
    elif args.mapped_steps:
        variants = dict.fromkeys(["capture", "mapped_copy", "fill", "keys", "mapped"], "replay")
    else:
        variants = dict(metal="apple", air="replay", bin="replay", pack="replay")
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    steps = args.steps or args.memory_steps or args.compact_steps or args.warm_steps or args.mapped_steps
    data = summarize(rows, variants, 1 if steps else 4)
    reference = data[next(iter(variants))]
    if args.large:
        sizes = {(row["label"], row["n"]): row["arena_bytes"] for row in rows if row["variant"] == "mapped"}
        large = [i for i, key in enumerate(sorted(sizes)) if sizes[key] >= 2 * 1024 * 1024]
        if len(large) != 5:
            raise ValueError("expected five large arenas")
        for left in ["metal", "baseline"]:
            for right in ["mapped", "split"]:
                for i, metric in enumerate(["first", "warm", "gpu", "build"]):
                    ratios = [data[left][k][i] / data[right][k][i] for k in large]
                    print(f">= 2 MiB {left}/{right} {metric:6} {geometric_mean(ratios):9.3f}x "
                          f"{sum(r > 1 for r in ratios):2}/{len(large)}")
    if args.groups:
        print("Warm and GPU times per command for eight commands per sample, one final host read")
    if args.mapped:
        for i, metric in enumerate(["first", "warm", "gpu", "build"]):
            ratios = [a[i] / b[i] for a, b in zip(data["capture"], data["mapped"])]
            print(f"capture/mapped {metric:6} {geometric_mean(ratios):9.3f}x "
                  f"{sum(r > 1 for r in ratios):2}/23")
    if args.paired_replay or args.warm_replay:
        sizes = {(row["label"], row["n"]): (row["arena_bytes"], row["publish_bytes"])
                 for row in rows if row["variant"] == "air"}
        if args.warm_replay:
            print(f"Warm publication across cases: {sum(b for _, b in sizes.values())} -> 0 bytes, "
                  f"extra captured outputs: {sum(a for a, _ in sizes.values())} bytes")
        else:
            print(f"Snapshot payloads across cases: {sum(a for a, _ in sizes.values())} -> "
                  f"{sum(b for _, b in sizes.values())} bytes")
        large = [i for i, key in enumerate(sorted(sizes)) if sizes[key][0] >= 512 * 1024]
        comparisons = [("prior", "air")]
        if args.warm_replay:
            comparisons.append(("air", "capture"))
        for left, right in comparisons:
            label = f"{left} / {right}"
            for i, metric in enumerate(["first", "warm", "gpu", "build"]):
                ratios = [a[i] / b[i] for a, b in zip(data[left], data[right])]
                print(f"{label:14} {metric:6} {geometric_mean(ratios):9.3f}x "
                      f"{sum(r > 1 for r in ratios):2}/23")
                if large:
                    print(f"  >= 512 KiB   {metric:6} {geometric_mean(ratios[k] for k in large):9.3f}x "
                          f"{sum(ratios[k] > 1 for k in large):2}/{len(large)}")
    for variant, cases in data.items():
        for i, metric in enumerate(["first", "warm", "gpu", "build"]):
            if args.steps and metric == "build":
                continue  # intermediate binaries did not separate deferred codegen
            ratios = [a[i] / b[i] for a, b in zip(reference, cases)]
            print(f"{variant:14} {metric:6} {median(row[i] for row in cases)/1000:10.2f} us "
                  f"{geometric_mean(ratios):9.3f}x {sum(r > 1 for r in ratios):2}/23")


if __name__ == "__main__":
    main()
