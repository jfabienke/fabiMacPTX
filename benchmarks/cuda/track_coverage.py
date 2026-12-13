"""Measure the pinned CUDA Samples corpus and record per-step coverage."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
HISTORY = HERE / "results/coverage.json"
STAGES = ("kir", "nonopaque", "g13")


def scan(directory):
    expected = {"cuda-samples_" + line[:-3].replace("/", "_") + ".ptx"
                for line in (HERE / "samples.txt").read_text().splitlines()}
    if expected != {p.name for p in directory.glob("*.ptx")}:
        raise ValueError("PTX module list differs from samples.txt")
    proc = subprocess.run(["target/release/examples/ptx_coverage", directory],
                          check=True, stdout=subprocess.PIPE)
    return list(map(json.loads, proc.stdout.splitlines()))


def classify(rows):
    states = {}
    for r in rows:
        key = r["file"] + ":" + r["entry"]
        if key in states or r["stage"] not in ("parse", "lower", "codegen", "g13"):
            raise ValueError(f"duplicate or invalid entry {key}")
        if r["opaque"] and r["stage"] == "g13":
            raise ValueError(f"opaque entry reached G13: {key}")
        states[key] = (0 if r["stage"] in ("parse", "lower") else
                       1 if r["opaque"] else 3 if r["stage"] == "g13" else 2)
    if not states:
        raise ValueError("no entries")
    return dict(sorted(states.items()))


def update(history, states, label=None):
    states = dict(sorted(states.items()))
    keys = list(states)
    total = len(keys)
    signature = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    if not history:
        history = dict(samples="0ec046d5e99d7214cc8e9fbac2cc1e66f3019878",
                       nvcc="13.1.80 sm_89 -O3", g13_tier="O2", entries=total,
                       entry_set_sha256=signature, steps=[])
    if signature != history["entry_set_sha256"]:
        raise ValueError("corpus entry list changed, start a separate baseline")
    steps = history["steps"]
    previous = history.get("levels", "0" * total)
    current = "".join(str(v) for v in states.values())
    if steps:
        for i, stage in enumerate(STAGES, start=1):
            count = sum(int(v) >= i for v in previous)
            if steps[-1][stage] != count or steps[-1][stage + "_pct"] != round(100*count/total, 2):
                raise ValueError(f"inconsistent history for {stage}")
    if len(previous) != total or history["entries"] != total:
        raise ValueError("invalid coverage history")
    lost = [k for k, a, b in zip(keys, previous, current) if a > b]
    if lost:
        raise ValueError(f"coverage regression: {lost}")
    step = {"step": label}
    for level, stage in enumerate(STAGES, start=1):
        count = sum(v >= level for v in states.values())
        pct = 100 * count / total
        delta = count - steps[-1][stage] if steps else 0
        print(f"{stage:10} {count}/{total} ({pct:.2f}%) {delta:+d} ({100*delta/total:+.2f} pp)")
        step[stage] = count
        step[stage + "_pct"] = round(pct, 2)
    step["new_g13"] = [k for k, a, b in zip(keys, previous, current) if a < b == "3"]
    if steps:
        for name in step["new_g13"]:
            print("+", name)
    if label:
        if any(s["step"] == label for s in steps):
            raise ValueError("use a unique step name")
        history["steps"].append(step)
        history["levels"] = current
    elif previous != current:
        raise ValueError("coverage improved, record the step with --record NAME")
    return history


def table(history):
    total = history["entries"]
    lines = [f"### CUDA Samples coverage ({total} entries)",
             "| Step | Verified KIR | Without opaque ops | G13 O2 | Change (pp) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    previous = None
    for step in history["steps"]:
        delta = "—" if previous is None else f'{100*(step["g13"]-previous)/total:+.2f}'
        previous = step["g13"]
        metrics = [f'{step[s]} ({step[s + "_pct"]:.2f}%)' for s in STAGES]
        lines.append("| " + " | ".join([step["step"], *metrics, delta]) + " |")
    return "\n".join(lines)


def refresh_table(document, history):
    """Replace only the delimited coverage table, keeping the notes intact."""
    start = document.index("<!-- coverage-table -->") + len("<!-- coverage-table -->")
    end = document.index("<!-- /coverage-table -->", start)
    body = table(history).split("\n", 1)[1]
    return document[:start] + "\n" + body + "\n" + document[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--record", metavar="NAME")
    parser.add_argument("--report", type=Path, default=Path("target/cuda-coverage.jsonl"))
    args = parser.parse_args()
    rows = scan(args.directory)
    args.report.write_text("".join(json.dumps(r) + "\n" for r in rows))
    errors = Counter(r["error"].split(" (got")[0] for r in rows if r["stage"] == "codegen")
    for error, count in errors.most_common(5):
        print(f"{count:4} {error}")
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else {}
    new = update(history, classify(rows), args.record)
    readme = HERE / "README.md"
    document = readme.read_text()
    refreshed = refresh_table(document, new)
    if args.record:
        HISTORY.write_text(json.dumps(new, indent=2) + "\n")
        readme.write_text(refreshed)
    elif refreshed != document:
        raise ValueError("coverage table differs from recorded history")
    print(table(new))
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as summary:
            print(table(new), file=summary)


if __name__ == "__main__":
    main()
