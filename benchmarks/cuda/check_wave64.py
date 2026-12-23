"""Run the offline wave64, KIR reference and strict O2 G13 comparison on CUDA cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

from check_samples import check
from fixture_runner import digest, encode, identity
from mitigations import RESULTS, track_cases


BASELINE = Path(__file__).with_name("results") / "wave64.json"


def run(args, output):
    counts = Counter()
    entries = set()
    passed = set()
    cases = set()
    exact = set()
    rejected = Counter()
    exercised = Counter()

    def compare(path, name, case, file=None, *, expected_printf=None, seed=None):
        entry = (file or path.name, name)
        entries.add(entry)
        data = encode(case)
        # Identify the original corpus fixture independently of this run's
        # stricter G13 policy. Check the full set against the mitigation log.
        key = identity(dict(file=entry[0], entry=name, ptx_sha256=digest(path.read_bytes()),
                            case_sha256=digest(data), tier="O2", mode="g13", fp="contract",
                            expected_printf=expected_printf, seed=seed))
        if key in cases:
            raise ValueError(f"duplicate case {key}")
        cases.add(key)
        with tempfile.TemporaryDirectory() as tmp:
            case_path = Path(tmp) / "case.json"
            case_path.write_bytes(data)
            proc = subprocess.run(
                [args.cli, "wave64", path, "--kernel", name, "--case", case_path,
                 "--g13", "--compare-g13"], capture_output=True, timeout=480)
        info = json.loads(proc.stdout)
        if (proc.returncode == 0 and info.get("ok") and info.get("kernel") == name
                and info.get("target") == "wave64-sim" and info.get("mode") == "g13"
                and info.get("reference_exact") and info.get("g13_checked")
                and (expected_printf is None or info.get("printf") == expected_printf)):
            exact.add(key)
            passed.add(entry)
            for counter in ("partial_waves", "divergent_branches", "votes", "shuffles",
                            "reductions", "matches", "warp_barriers", "workgroup_barriers",
                            "texture_samples", "surface_addresses", "volatile_accesses",
                            "ordered_accesses", "fences"):
                exercised[counter] += int(info[counter] > 0)
            exercised["shared_above_32k"] += int(info["shared_bytes"] > 32 * 1024)
        elif proc.returncode == 1 and info.get("stage") == "wave64_requirements":
            counts["outside_profile"] += 1
            rejected[info["err"].rsplit(": ", 1)[-1]] += 1
        else:
            counts["failed"] += 1
        print(json.dumps(dict(fixture_id=key, file=entry[0], entry=name, fp="strict", result=info)),
              file=output, flush=True)

    check(args.directory, args.report, compare)
    track_cases(json.loads(RESULTS.read_text()), cases, check=True)
    summary = dict(mode="g13", tier="O2", fp="strict", cases=len(cases), exact=len(exact),
                   exact_pct=round(100 * len(exact) / len(cases), 2),
                   outside_profile=counts["outside_profile"], failed=counts["failed"],
                   entries=len(entries), entries_with_exact_case=len(passed),
                   entry_pct=round(100 * len(passed) / len(entries), 2),
                   exact_fixtures_sha256=digest(encode(sorted(exact))),
                   cases_exercising=dict(exercised), first_rejection=dict(rejected.most_common()))
    print(json.dumps(summary, indent=2))
    if counts["failed"] or not passed:
        raise SystemExit(f"wave64 validation failed, see {args.results}")
    if args.check and summary != json.loads(BASELINE.read_text()):
        raise SystemExit(f"wave64 coverage differs from {BASELINE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--report", type=Path, default=Path("target/cuda-coverage.jsonl"))
    parser.add_argument("--results", type=Path, default=Path("target/wave64.cases.jsonl"))
    parser.add_argument("--check", action="store_true", help="compare with the recorded baseline")
    args = parser.parse_args()
    with args.results.open("w") as output:
        run(args, output)
