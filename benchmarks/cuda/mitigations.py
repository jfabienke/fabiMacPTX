"""Record a completed offline scan and its matching fixture run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from track_coverage import HERE, HISTORY, classify

RESULTS = HERE / "results/mitigations.json"


def summarize(rows, lines):
    states = classify(rows)
    corpus = json.loads(HISTORY.read_text())
    signature = hashlib.sha256("\n".join(states).encode()).hexdigest()
    if signature != corpus["entry_set_sha256"] or len(rows) != corpus["entries"]:
        raise ValueError("unexpected corpus")
    emitted = [r for r in rows if r["stage"] == "g13"]
    index = {r["entry"]: r["file"] for r in emitted}
    names = [line.removesuffix(" PASS") for line in lines]
    if len(names) < 178 or any(not line.endswith(" PASS") for line in lines):
        raise ValueError("missing or failed fixtures")
    passed = {n if ":" in n else index[n] + ":" + n for n in names}
    if not passed.issubset({r["file"] + ":" + r["entry"] for r in emitted}):
        raise ValueError("unrecognized fixture")
    slots = {r["file"] + ":" + r["entry"] for r in emitted if r["slot_ok"]}
    flags = "".join(str(int(k in passed) + 2 * int(k in slots)) for k in states)
    result = dict(entries=len(states), entry_set_sha256=signature, kir=sum(v >= 1 for v in states.values()),
                nonopaque=sum(v >= 2 for v in states.values()), emitted=len(emitted),
                eligible=len(slots), cases=len(names), simulated=len(passed), flags=flags,
                code_bytes=sum(r["bytes"] for r in emitted),
                median_bytes=statistics.median(r["bytes"] for r in emitted),
                blocked=dict(Counter(r["slot_error"] for r in emitted if not r["slot_ok"])))

    percentages(result)
    return result


def percentages(step):
    for k in ("kir","nonopaque","emitted","eligible","simulated"):
        step[k+"_pct"] = round(100*step[k]/step["entries"],2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base = Path("target") / ("m-" + args.step)
    rows = list(map(json.loads, base.with_suffix(".jsonl").read_text().splitlines()))
    step = summarize(rows, base.with_suffix(".log").read_text().splitlines())
    history = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    if args.check:
        if step != list(history.values())[-1]:
            raise ValueError("eligibility or simulation results differ from the latest step")
    else:
        if args.step in history:
            raise ValueError("duplicate step")
        if history:
            previous = list(history.values())[-1]["flags"]
            if any(int(a) & ~int(b) for a, b in zip(previous, step["flags"], strict=True)):
                raise ValueError("a previously verified entry regressed")
        history[args.step] = step
        RESULTS.write_text(json.dumps(history, indent=2) + "\n")
    for field in ("emitted", "eligible", "simulated"):
        print(f"{field} {step[field]}/{len(rows)} ({100 * step[field] / len(rows):.2f}%)")
    print("Code bytes", step["code_bytes"], "median", step["median_bytes"])


if __name__ == "__main__":
    main()
