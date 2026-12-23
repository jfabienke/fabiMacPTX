#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run every CUDA Samples fixture on the offline native AMD compiler."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/cuda"))
import check_samples
from expectations import additional_checks

REPORT = Path(__file__).with_name("corpus.json")
PIN = ROOT / "benchmarks/cuda/results/coverage.json"
TARGETS = ("gfx942", "gfx950")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory(cli, corpus, target, pin):
    lines = subprocess.check_output([cli, "amd", "coverage", corpus, "--target", target], text=True)
    rows = list(map(json.loads, lines.splitlines()))
    index = {r["file"] + ":" + r["entry"]: r for r in rows}
    if (len(index) != len(rows) or len(index) != pin["entries"] or
            sha("\n".join(sorted(index)).encode()) != pin["entry_set_sha256"]):
        raise ValueError("unexpected corpus")
    if any(r["bytes"] and not r["differential"] for r in rows):
        raise ValueError("generic AMD differential failure")
    return index


def fixtures(directory, inventory):
    jobs = []
    hashes = {r["file"]: sha((directory / r["file"]).read_bytes()) for r in inventory.values()}

    def add(path, name, case, file=None, *, expected_printf=None, seed=None):
        # Even if the source suite isolated an entry, compile it from its pinned module.
        file = file or path.name
        key = file + ":" + name
        body = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)
        identity = sha(json.dumps([key, hashes[file], body, expected_printf, seed]).encode())
        jobs.append((key, identity, body, expected_printf))

    check_samples.check_entries(directory, list(inventory.values()), add)
    if {j[0] for j in jobs} != inventory.keys() or len({j[1] for j in jobs}) != len(jobs):
        raise ValueError("missing entry or duplicate fixture")
    return jobs


def evaluate(cli, directory, target, index, job):
    key, identity, body, printf = job
    row = index[key]
    case = json.loads(body)
    result = dict(key=key, id=identity, target=target, passed=False)
    if not (case.get("check") or case.get("check_globals") or printf is not None) and row["stage"] != "minimal_exit":
        return dict(result, error="no independent output")
    cmd = [cli, "amd", "eval", directory / row["file"], "--entry", row["entry"],
           "--target", target, "--case", "-"]
    specialized = not row["bytes"]
    if specialized:
        cmd.append("--specialize")
    # Explicit workload policy, chosen before compilation. Never retry
    # a failed native dispatch under a different mode.
    profiled = row["file"].endswith(("_eigenvalues_bisect_small.ptx",
                                      "_eigenvalues_bisect_large.ptx"))
    if profiled:
        cmd.append("--profile-branches")
    split = row["entry"] in ("_Z37MatrixMulAsyncCopyLargeChunkAWBarrierILi16EEvPfPKfS2_ii",
                             "_Z39MatrixMulAsyncCopyMultiStageSharedStateILi16EEvPfPKfS2_ii",
                             "_Z28normVecByDotProductAWBarrierPfS_Pdi")
    if split:
        cmd.append("--collective-split")
    staged = case.get("dynamic_shared", 0) > 65536
    run = subprocess.run(cmd, input=body, capture_output=True,
                         timeout=600 if staged else 120, text=True)
    if run.returncode:
        err = json.loads(run.stderr)
        if run.returncode != 1 or err["stage"] != "amd":
            raise ValueError((key, err))
        return dict(result, error=err["err"])
    out = json.loads(run.stdout)
    if row["entry"] in ("_Z10clockBlockl", "_Z5delayx", "_Z15waitWithTimeoutxPbPxPVi"):
        # Independent issue counts from prologue, loop stride and epilogue.
        # All six pinned launches request 80 ticks of virtual time.
        if case["params"][0] != {"u64": 80}:
            raise ValueError("unrecognized timer case")
        expected = {"_Z10clockBlockl": 8 + 14*6 + 1,
                    "_Z5delayx": 7 + 27*3 + 1,
                    "_Z15waitWithTimeoutxPbPxPVi": 21 + 8*11 + 33}[row["entry"]]
        if out["schedule"] != "checked_virtual_clock" or out["virtual_ticks"] != expected:
            return dict(result, error="unexpected virtual issue count")
    if printf is not None and out["printf"] != printf:
        return dict(result, error="device printf mismatch")
    zero = case.get("inactive_shuffle_down") == "zero"
    if not (out["ok"] and out["simulated"] and not out["hardware"] and out["code_bytes"]
            and out["specialized"] == specialized and out["zero_inactive_down"] == zero
            and target in out["target"]):
        raise ValueError((key, out))
    mode = "general" if not specialized else "zero_fill" if zero else "fixed"
    if out["profiled_branches"] != profiled:
        raise ValueError("unexpected path specialization")
    if profiled:
        if not specialized or zero or out["checked_rendezvous"] or not out["fault_bytes"]:
            raise ValueError("missing profile guard")
        mode = "profiled"
    if out["collective_split"] != split:
        raise ValueError("unexpected split barrier policy")
    if split:
        if not specialized or zero or profiled or out["checked_rendezvous"]:
            raise ValueError("incompatible split barrier policy")
        mode = "split"
    if out["checked_rendezvous"]:
        if not specialized or zero:
            raise ValueError((key, out))
        mode = "rendezvous"
    if staged and not (out["schedule"] == "direct_matrix_panels" and
                       out["physical_grid_x"] == 64 and out["physical_block_x"] == 64 and
                       out["required_grid"] == [1, 1, 1]):
        raise ValueError("unexpected staged matrix schedule")
    if out["schedule"] == "serialized_ticket" and not (
            specialized and out["physical_grid_x"] == 1 and out["requires_zero_counter"]
            and out["required_grid"] == [2, 1, 1]):
        raise ValueError((key, out))
    return dict(result, passed=True, mode=mode, schedule=out["schedule"], code_bytes=out["code_bytes"],
                index_check=out["requires_index_check"], exclusive=out["requires_exclusive_buffers"],
                virtual_ticks=out["virtual_ticks"], scatter_audit=out["requires_scatter_audit"],
                fault_check=out["fault_bytes"] > 0, lds_audit=out["requires_lds_audit"])


def summarize(rows):
    by_entry = defaultdict(list)
    for row in rows:
        by_entry[row["key"]].append(row)
    states = {}
    causes = Counter()
    for key, group in sorted(by_entry.items()):
        errors = [r["error"] for r in group if not r["passed"]]
        if errors:
            causes[errors[0]] += 1
        else:
            states[key] = max((r["mode"] for r in group), key=["general", "fixed", "profiled", "split", "rendezvous", "zero_fill"].index)
    n = len(by_entry)
    serialized = sum(any(r.get("schedule") == "serialized_ticket" for r in by_entry[key])
                     for key in states)
    def required(flag):
        return sum(any(r[flag] for r in by_entry[key]) for key in states)
    return states, dict(no_effect_launches=sum(r.get("schedule")=="proven_no_effect" for r in rows),
                        virtual_clocks=required("virtual_ticks"), serialized_tickets=serialized, checked_indices=required("index_check"),
                        exclusive_buffers=required("exclusive"), checked_faults=required("fault_check"),
                        audited_scatters=required("scatter_audit"),
                        audited_lds=required("lds_audit"),
                        launches=sum(r["passed"] for r in rows), passed=len(states),
                        percent=round(100 * len(states) / n, 2),
                        modes=dict(Counter(states.values())), first_rejections=dict(causes.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--cli", type=Path, default=ROOT / "target/release/fabimacptx")
    parser.add_argument("--record", metavar="STEP", help="append a verified improvement")
    parser.add_argument("--results", type=Path, default=ROOT / "target/amd-corpus.jsonl")
    args = parser.parse_args()
    pin = json.loads(PIN.read_text())
    indices = {t: inventory(args.cli, args.corpus, t, pin) for t in TARGETS}
    jobs = fixtures(args.corpus, indices[TARGETS[0]])
    signature = sha("\n".join(sorted(j[1] for j in jobs)).encode())
    data = json.loads(REPORT.read_text()) if REPORT.exists() else dict(
        entries=pin["entries"], fixtures=len(jobs), fixture_sha256=signature, steps=[])
    if signature != data["fixture_sha256"]:
        raise ValueError("PTX or fixture identity changed")
    # Retain the original PTX/fixture pin and independently pin added
    # mathematical expectations. Never replace a supplied check.
    checks = data.setdefault("supplemental_checks", {})
    replay_jobs = []
    for key, identity, body, printf in jobs:
        case = json.loads(body)
        extra = additional_checks(indices[TARGETS[0]][key]["entry"], case)
        if extra:
            digest = sha(json.dumps(extra, sort_keys=True, allow_nan=False).encode())
            if (not args.record and identity not in checks) or checks.setdefault(identity, digest) != digest:
                raise ValueError(f"unrecorded or changed expectation for {key}")
            if case.keys() & extra.keys():
                raise ValueError("cannot replace an existing expectation")
            case.update(extra)
            body = json.dumps(case, allow_nan=False)
        elif identity in checks:
            raise ValueError(f"removed expectation for {key}")
        replay_jobs.append((key, identity, body, printf))
    by_target = {}
    with args.results.open("w") as evidence, ThreadPoolExecutor(max_workers=5) as pool:
        for target in TARGETS:
            def replay(job):
                return evaluate(args.cli, args.corpus, target, indices[target], job)
            rows = list(pool.map(replay, replay_jobs))
            for row in rows:
                print(json.dumps(row), file=evidence)
            states, stats = summarize(rows)
            print(target, stats["passed"], "/", len(indices[target]), stats["modes"], flush=True)
            by_target[target] = (states, stats)
    if by_target[TARGETS[0]] != by_target[TARGETS[1]]:
        raise ValueError("target results differ, inspect evidence")
    old = set(name for step in data["steps"] for name in step["new"])
    if old - states.keys():
        raise ValueError(f"lost entries: {old - states.keys()}")
    new = sorted(states.keys() - old)
    if args.record:
        if not new or any(s["step"] == args.record for s in data["steps"]):
            raise ValueError("need a distinct step with verified gains")
        data["steps"].append(dict(step=args.record, new=new,
                                  **{k: v for k, v in stats.items() if k != "first_rejections"}))
        data["latest"] = stats
        REPORT.write_text(json.dumps(data, indent=2) + "\n")
    elif new or stats != data.get("latest"):
        raise ValueError("coverage changed, inspect results before recording")


if __name__ == "__main__":
    main()
