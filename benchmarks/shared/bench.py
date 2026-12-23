"""Common offline measurements. Run from the workspace root with Python 3.10+."""
import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

TARGETS = {"g13": "O3-strict", "gfx942": "reusable-default", "gfx950": "reusable-default"}
CONTROL = ("vec_add", "saxpy")
VECTORS = ("vec_add", "vec_add_ptx", "vec_add_air", "vec_add_native")
RELOAD = ("disjoint", "same_view", "one_word")
V1_CASES = (*CONTROL, *VECTORS[1:], *RELOAD, "tickets")
V2_CASES = (*V1_CASES, "saxpy_alias")
CASES = (*V2_CASES, "logical_warps", "partial_down", "partial_self", "shared_reverse", "fma_boundary", "wmma_layout")
DRIVER = Path("target/release/examples/shared_bench")
IMAGES = ("kir", "input", "expected", "params", "object", "descriptor", "decoded")
PAIR = ("schema", "profile", "negative", "rustc", "host", "flags", "device", "execution",
        "grid", "block", "allocations", "pointers", "kir", "input", "params", "expected", "hardware")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def build(smoke):
    subprocess.run(["cargo", "build", *([] if smoke else ["--release"]), "--offline", "-p", "kir-runtime",
                    "--example", "shared_bench"], check=True)
    # Include uncommitted sources in the compiler identity.
    paths = [Path("Cargo.toml"), Path("Cargo.lock")]
    for crate in ("kir", "kir-runtime", "amd-isa", "amd-codegen", "agx-codegen", "agx-iogpu"):
        root = Path("crates") / crate
        paths.append(root / "Cargo.toml")
        paths.extend(sorted((root / "src").rglob("*.*")))
    manifest = [(str(p), digest(p)) for p in paths if p.is_file()]
    model = output("sysctl", "-n", "hw.model") if platform.system() == "Darwin" else platform.processor()
    driver = Path("target/debug/examples/shared_bench") if smoke else DRIVER
    return driver, dict(
        profile="debug" if smoke else "release", revision=output("git", "rev-parse", "HEAD"),
        rustc=output("rustc", "-Vv"), driver=digest(driver), host=[platform.platform(), model],
        compiler_sources=hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
    )


def measure(name, target, trials, driver, build_id):
    with tempfile.TemporaryDirectory() as tmp:
        row = json.loads(output(driver, name, target, str(trials), tmp))
        row.update({key: digest(Path(tmp) / key) for key in IMAGES})
        row["contract"] = digest(Path(tmp) / "contract")
        row["candidate_objects"] = [digest(p) for p in sorted(Path(tmp).glob("candidate-*"))]
    return dict(row, **build_id, schema=2, case=name, target=target, flags=TARGETS[target],
                execution="tier1" if target == "g13" else "hsaco", device=None,
                admission="supported", interpreter="pass", simulation="pass", hardware="skipped", resident_gpu_ns=None,
                measured_win=None)


def qualification(row):
    # Bind any external timing to this exact execution, including the ABI and inputs.
    fields = (*IMAGES, "contract", "compiler_sources", "case", "target", "flags", "device",
              "grid", "block", "allocations", "pointers", "execution")
    encoded = json.dumps({k: row[k] for k in fields}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def validate_evidence(row):
    amd = row["target"] != "g13"
    if type(row.get("cold_compile_ns")) is not int or row["cold_compile_ns"] <= 0:
        raise ValueError("invalid cold compile sample")
    if row["hardware"] == "skipped" and (row.get("qualified_object") or row.get("qualification")):
        raise ValueError("offline records cannot certify hardware")
    if not row.get("contract") or row["experiment"] != ("composition" if amd else "schedule_search"):
        raise ValueError("missing contract or wrong experiment")
    if row["unsupported"] != (["special.smid"] if row["case"] == "vec_add" else []):
        raise ValueError("missing or unexpected unsupported operation")
    if not row["cache_hit_ns"] or len(row["cache_hit_ns"]) != len(row["compile_ns"]):
        raise ValueError("incomplete cache samples")
    count = row["alternatives"]
    if type(count) is not int or count < 0:
        raise ValueError("invalid candidate count")
    images = row["candidate_objects"]
    if not isinstance(images, list) or len(images) != (count if amd else 0) or not all(images):
        raise ValueError("incomplete candidate identities")
    if row["recognized"] is not (row["recognition"] in ("matched", "target", "geometry")):
        raise ValueError("inconsistent recognition")
    if row["eligible"] is not (row["gate"] == "eligible") or (
            row["eligible"] and (row["recognition"] != "matched" or not count)):
        raise ValueError("inconsistent eligibility")
    if not amd and row["eligible"] != bool(count):
        raise ValueError("inconsistent schedule count")
    if type(row["alternatives_replayed"]) is not int or row["alternatives_replayed"] != (
            count if amd and row["eligible"] else 0):
        raise ValueError("incomplete candidate verification")
    if row["measured_win"] is not None:
        raise ValueError("wins are computed only from paired hardware runs")


def timing_fields(row):
    fields = ["compile_ns", "checked_replay_ns"]
    if row["hardware"] == "skipped":
        if row["resident_gpu_ns"] is not None or row["device"] is not None:
            raise ValueError("offline records cannot certify hardware")
    elif row["hardware"] == "pass":
        # A live runner must bind qualification to the actual dispatched object.
        device = row["device"]
        if not isinstance(device, dict) or not all(device.get(k) for k in ("id", "driver")):
            raise ValueError("missing hardware identity")
        if row.get("qualified_object") != [row["object"], row["descriptor"]]:
            raise ValueError("stale hardware qualification")
        if row["schema"] == 2 and row.get("qualification") != qualification(row):
            raise ValueError("stale launch qualification")
        fields.append("resident_gpu_ns")
    else:
        raise ValueError("unverified hardware")
    if row["cache_hit_ns"] is not None:
        fields.append("cache_hit_ns")
    return fields


def index(rows):
    result = {}
    for row in rows:
        key = (row["target"], row["case"])
        if key in result or row["schema"] not in (1, 2):
            raise ValueError(f"duplicate or invalid record {key}")
        if not all(row.get(k) for k in (*IMAGES, "revision", "driver", "compiler_sources")):
            raise ValueError(f"missing identity {key}")
        if row["admission"] != "supported":
            raise ValueError(f"unsupported {key}")
        if (row["simulation"], row["interpreter"]) != ("pass", "pass"):
            raise ValueError(f"unverified {key}")
        if row["schema"] == 2:
            validate_evidence(row)
        for field in timing_fields(row):
            samples = row[field]
            if not isinstance(samples, list) or not samples or any(type(n) is not int or n <= 0 for n in samples):
                raise ValueError(f"bad {field} for {key}")
        if len(row["compile_ns"]) != len(row["checked_replay_ns"]):
            raise ValueError(f"incomplete samples for {key}")
        result[key] = row
    if not result:
        raise ValueError("empty run")
    return result


def total(run, keys, field):
    return sum(statistics.median(run[key][field]) for key in keys)


def compare(before, after, require_identical=False, max_regression_pct=None):
    a, b = index(before), index(after)
    if a.keys() != b.keys():
        raise ValueError("different workload sets")
    changed = []
    for key in a:
        for field in PAIR:
            if a[key][field] != b[key][field]:
                raise ValueError(f"{field} changed for {key}")
        identities = ("object", "descriptor", "decoded")
        if a[key]["schema"] == 2:
            identities += ("contract", "candidate_objects")
        if any(a[key][f] != b[key][f] for f in identities):
            changed.append(key)
    if changed and require_identical:
        raise ValueError(f"changed objects {changed}")
    results = {"changed": changed}
    for target in sorted({k[0] for k in a}):
        rows = [k for k in a if k[0] == target]
        results[target] = {}
        fields = timing_fields(a[rows[0]])
        if any(timing_fields(run[k]) != fields for k in rows for run in (a, b)):
            raise ValueError(f"mixed measurement coverage for {target}")
        for field in fields:
            ratio = total(a, rows, field) / total(b, rows, field)
            if max_regression_pct is not None and ratio < 1 / (1 + max_regression_pct / 100):
                raise ValueError(f"{target} {field} took {(1 / ratio - 1) * 100:.2f}% longer")
            results[target][field] = ratio
            if field == "resident_gpu_ns":
                results[target]["faster_medians"] = sum(
                    statistics.median(a[k][field]) > statistics.median(b[k][field]) for k in rows
                )
    return results


def validate_suite(rows, cases):
    data = index(rows)
    if len({(r["schema"], r["driver"], r["compiler_sources"]) for r in data.values()}) != 1:
        raise ValueError("mixed builds within run")
    if set(data) != {(t, c) for t in TARGETS for c in cases}:
        raise ValueError("incomplete fixture matrix")
    for t in TARGETS:
        for c in cases:
            row = data[t, c]
            reference = data["g13", "vec_add" if c in VECTORS else c]
            fields = ("input", "expected", "block", "grid", "allocations", "params", "pointers")
            if row["kir"] != data["g13", c]["kir"]:
                raise ValueError(f"KIR drift {t}/{c}")
            if any(row[k] != reference[k] for k in fields):
                raise ValueError(f"fixture drift {t}/{c}")
            if c in RELOAD or c in ("saxpy_alias", "fma_boundary"):
                control = data[t, "disjoint" if c in RELOAD else "saxpy"]
                fields = ("kir", "object", "descriptor", "decoded")
                if row["schema"] == 2:
                    fields += ("contract", "candidate_objects")
                if any(row[f] != control[f] for f in fields):
                    raise ValueError(f"binding-dependent object on {t}")
            if c == "partial_self":
                zero = data[t, "partial_down"]
                if (any(row[k] != zero[k] for k in ("input", "params", "block", "grid", "allocations"))
                        or row["kir"] == zero["kir"] or row["expected"] == zero["expected"]):
                    raise ValueError(f"lost partial shuffle distinction on {t}")
            if t == "gfx950" and c == "saxpy_alias":
                if row["gate"] != "alias" or not control["eligible"] or not row["recognized"]:
                    raise ValueError("SAXPY alias proof failed")
            if c == "one_word" and row["negative"] != {"invalid_read": "rejected"}:
                raise ValueError(f"missing rejection on {t}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="debug conformance only")
    parser.add_argument("--control", action="store_true", help="first two fixtures only")
    parser.add_argument("--trials", type=int, default=31)
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--require-identical", action="store_true")
    parser.add_argument("--max-regression-pct", type=float, help="per target and timing category")
    args = parser.parse_args()
    limit = args.max_regression_pct
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("expected a nonnegative finite regression limit")
    if not args.compare and (limit is not None or args.require_identical):
        parser.error("comparison checks require --compare")
    if args.compare:
        runs = [[json.loads(line) for line in p.read_text().splitlines()] for p in args.compare]
        print(json.dumps(compare(*runs, args.require_identical, limit), indent=2))
        return
    if not args.out or args.trials <= 0:
        parser.error("provide --out FILE and positive --trials")
    cases = CONTROL if args.control else CASES
    driver, build_id = build(args.smoke)
    rows = []
    for c in cases:
        for t in TARGETS:
            try:
                rows.append(measure(c, t, 1 if args.smoke else args.trials, driver, build_id))
            except subprocess.CalledProcessError as error:
                raise SystemExit(f"required {c}/{t} failed, no run published") from error
    validate_suite(rows, cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{len(rows)} supported and replayed, {sum(bool(r['negative']) for r in rows)} "
          f"invalid bindings rejected, {len(rows)} hardware checks skipped")
    for target in TARGETS:
        group = [r for r in rows if r["target"] == target]
        print(target, group[0]["experiment"], sum(r["recognized"] for r in group), "recognized,",
              sum(r["eligible"] for r in group), "eligible,",
              sum(r["alternatives_replayed"] for r in group), "extra decoded passes,",
              sum(len(r["unsupported"]) for r in group), "expected unsupported")
    if args.smoke:
        return
    for row in rows:
        print(row["case"], row["target"], *(round(statistics.median(row[f])/1000, 2)
              for f in ("compile_ns", "checked_replay_ns")), "µs compile / replay")


if __name__ == "__main__":
    main()
