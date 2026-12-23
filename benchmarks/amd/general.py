#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Measure reusable native compilation separately from launch specialization."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import corpus

REPORT = Path(__file__).with_name("general.json")


def run(cli, directory, index, target, job, compose=None):
    key, identity, body, printf = job
    row = index[key]
    args = [cli, "amd", "eval", directory / row["file"], "--entry", row["entry"],
            "--target", target, "--case", "-"]
    # Fixed routing based solely on the kernel scan, before trying any case.
    legacy = bool(row["bytes"])
    if not legacy:
        args.append("--reusable")
    if compose:
        args += ["--compose", compose]
    result = dict(key=key, id=identity, target=target, passed=False)
    case = json.loads(body)
    if not (case.get("check") or case.get("check_globals") or printf is not None
            or row["stage"] == "minimal_exit"):
        raise ValueError(f"no independent check for {key}")
    p = subprocess.run(args, text=True, capture_output=True, input=body, timeout=600)
    if p.returncode:
        if p.returncode != 1 or json.loads(p.stderr)["stage"] != "amd":
            raise ValueError((key, p.stderr))
        return dict(result, error=json.loads(p.stderr)["err"])
    out = json.loads(p.stdout)
    zero = case.get("inactive_shuffle_down") == "zero"
    if (out["specialized"] or out["profiled_branches"] or out["collective_split"]
            or out["checked_rendezvous"] or out["hardware"] or not out["simulated"]
            or out["code_bytes"] <= 0 or target not in out["target"] or not out["ok"]
            or out["required_grid"] is not None or out["zero_inactive_down"] != zero
            or out["schedule"] != (row["stage"] if legacy else "reusable")):
        raise ValueError((key, out))
    # Invoke the case-free compiler in a fresh process. Only target, source,
    # entry, block shape and the explicit shuffle policy cross this boundary.
    compile_args = [cli, "amd", "compile", directory / row["file"], "--entry", row["entry"],
                    "--target", target, "--block", ",".join(map(str, case.get("block", [1, 1, 1])))]
    if not legacy:
        compile_args.append("--reusable")
    if zero:
        compile_args.append("--zero-inactive-down")
    if compose:
        compile_args += ["--compose", compose]
    compiled = subprocess.run(compile_args, text=True, capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=600)
    if compiled.returncode:
        raise ValueError((key, "case-free compilation failed", compiled.stderr))
    standalone = json.loads(compiled.stdout)
    for field in ("hsaco_fnv1a64", "code_bytes", "schedule", "logical_block",
                  "zero_inactive_down", "specialized", "target"):
        if standalone[field] != out[field]:
            raise ValueError((key, field, "case-free mismatch", standalone[field], out[field]))
    if compose:
        plan = standalone["composition"]
        if plan != {k: out["composition"][k] for k in plan}:
            raise ValueError((key, "case-dependent composition"))
        result["composition"] = out["composition"]
    result["hsaco_fnv1a64"] = standalone["hsaco_fnv1a64"]
    if printf is not None and out["printf"] != printf:
        return dict(result, error="device printf mismatch")
    if row["entry"] in ("_Z10clockBlockl", "_Z5delayx", "_Z15waitWithTimeoutxPbPxPVi"):
        ticks = {"_Z10clockBlockl": 93, "_Z5delayx": 89, "_Z15waitWithTimeoutxPbPxPVi": 142}
        if case["params"][0] != {"u64": 80} or out["virtual_ticks"] != ticks[row["entry"]]:
            return dict(result, error="unverified issue count")
    return dict(result, passed=True, mode="zero_fill" if zero else "default",
                schedule=out["schedule"], code_bytes=out["code_bytes"], block=out["logical_block"])


def summarize(rows):
    by_key = defaultdict(list)
    objects = {}
    for r in rows:
        by_key[r["key"]].append(r)
        if r["passed"]:
            profile = (r["key"], tuple(r["block"]), r["mode"])
            fingerprint = r["hsaco_fnv1a64"]
            if objects.setdefault(profile, fingerprint) != fingerprint:
                raise ValueError((profile, "binary changed across launches"))
    passed = {}
    rejected = Counter()
    for key, group in by_key.items():
        errors = [r["error"] for r in group if not r["passed"]]
        if errors:
            rejected[errors[0]] += 1
        else:
            passed[key] = "zero_fill" if any(r["mode"] == "zero_fill" for r in group) else "default"
    summary = dict(passed=len(passed), percent=round(100*len(passed)/len(by_key), 2),
                   launches=sum(r["passed"] for r in rows), modes=dict(Counter(passed.values())))
    return passed, summary, dict(rejected.most_common())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compose", choices=("inspect", "compare", "measured"))
    parser.add_argument("--cli", type=Path, default=corpus.ROOT/"target/release/fabimacptx")
    parser.add_argument("--record", metavar="STEP")
    parser.add_argument("--results", type=Path, default=corpus.ROOT/"target/amd-general.jsonl")
    args = parser.parse_args()
    pin = json.loads(corpus.PIN.read_text())
    reference = json.loads(corpus.REPORT.read_text())
    indices = {t: corpus.inventory(args.cli, args.directory, t, pin) for t in corpus.TARGETS}
    jobs = corpus.fixtures(args.directory, indices[corpus.TARGETS[0]])
    signature = corpus.sha("\n".join(sorted(j[1] for j in jobs)).encode())
    if signature != reference["fixture_sha256"] or len(jobs) != reference["fixtures"]:
        raise ValueError("fixture identity changed")
    checks = {}
    replay = []
    for key, identity, body, printf in jobs:
        case = json.loads(body)
        extra = corpus.additional_checks(key.split(":", 1)[1], case)
        if extra:
            if extra.keys() & case.keys():
                raise ValueError("conflicting checks")
            checks[identity] = corpus.sha(json.dumps(extra, sort_keys=True, allow_nan=False).encode())
            case.update(extra)
        replay.append((key, identity, json.dumps(case, allow_nan=False), printf))
    if checks != reference["supplemental_checks"]:
        raise ValueError("expectation changed")

    base = {key for key, row in indices[corpus.TARGETS[0]].items() if row["bytes"]}
    data = json.loads(REPORT.read_text()) if REPORT.exists() else dict(
        entries=pin["entries"], fixtures=len(jobs), fixture_sha256=signature,
        targets=list(corpus.TARGETS), baseline=sorted(base), steps=[])
    if sorted(base) != data["baseline"] or signature != data["fixture_sha256"]:
        raise ValueError("baseline changed")
    per_target = {}
    with args.results.open("w") as stream, ThreadPoolExecutor(max_workers=10) as pool:
        for target in corpus.TARGETS:
            def check(job):
                return run(args.cli, args.directory, indices[target], target, job, args.compose)
            rows = list(pool.map(check, replay))
            for r in rows:
                print(json.dumps(r), file=stream)
            passed, stats, rejected = summarize(rows)
            print(target, stats, flush=True)
            per_target[target] = (passed, stats, rejected)
    if per_target["gfx942"] != per_target["gfx950"]:
        raise ValueError("target disagreement")
    old = base.union(*(s["new"] for s in data["steps"]))
    if old - passed.keys():
        raise ValueError(f"regression: {old - passed.keys()}")
    new = sorted(passed.keys() - old)
    latest = dict(**stats, first_rejections=rejected)
    if args.record:
        if not new or any(s["step"] == args.record for s in data["steps"]):
            raise ValueError("record a distinct gain")
        data["steps"].append(dict(step=args.record, new=new, **stats))
        data["latest"] = latest
        REPORT.write_text(json.dumps(data, indent=2) + "\n")
    elif new or latest != data.get("latest"):
        raise ValueError("unrecorded coverage change")


if __name__ == "__main__":
    main()
