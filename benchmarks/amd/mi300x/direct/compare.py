#!/usr/bin/env python3
"""Compare synchronized wall medians for the P0 and P1 dispatch experiments."""
# SPDX-License-Identifier: MIT OR Apache-2.0
import csv
import json
from pathlib import Path
import statistics
import sys

from run import BACKENDS, BATCHES, KINDS, SIZES

P0 = ("hip", "kfd")
BASE = ("kernel", "elements", "batch")
P0_COLUMNS = BASE + ("hip_us", "kfd_us", "hip_over_kfd", "hip_first_ratio", "kfd_first_ratio")
COLUMNS = BASE + ("hip_us", "graph_us", "kfd_us", "agent_us", "hip_over_kfd",
                  "hip_over_agent", "kfd_over_agent", "graph_over_agent", "hip_over_graph")


def is_p0(report):
    return [r["backend"] for r in report["runs"] if r["phase"] == "check"] == list(P0)


def compare(report):
    legacy = is_p0(report)
    backends, kinds = (P0, KINDS[:6]) if legacy else (BACKENDS, KINDS)
    if not legacy and report.get("session") != "passed":
        raise ValueError("missing persistent session qualification")
    order = [(r["backend"], r["phase"]) for r in report["runs"]]
    if order != [(b, "check") for b in backends] + [
            (b, "bench") for b in backends + backends[::-1]]:
        raise ValueError("all preflights and both benchmark orders required")
    if any(r["passed"] != list(kinds) for r in report["runs"]):
        raise ValueError("incomplete kernel qualification")
    keys = [(k, n, b) for k in kinds for n in (SIZES[:1] if k == "exit" else SIZES)
            for b in BATCHES]
    trials = []
    for trial in report["runs"][len(backends):]:
        data = {tuple(row[:3]): row[4] for row in trial["rows"]}
        if len(trial["rows"]) != len(keys) or set(data) != set(keys):
            raise ValueError("unexpected timing matrix")
        if any(type(t) is not int or t <= 0 for t in data.values()):
            raise ValueError("invalid synchronized timing")
        trials.append(data)
    for key in keys:
        batch = key[2]
        times = [statistics.mean((trials[i][key], trials[-i-1][key]))
                 for i in range(len(backends))]
        if legacy:
            hip, kfd = times
            ratios = [hip/kfd, trials[0][key]/trials[1][key], trials[3][key]/trials[2][key]]
        else:
            hip, graph, kfd, agent = times
            ratios = [hip/kfd, hip/agent, kfd/agent, graph/agent, hip/graph]
        yield (*key, *(round(t / batch / 1000, 4) for t in times),
               *(round(r, 4) for r in ratios))


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_text())
    rows = list(compare(report))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(P0_COLUMNS if is_p0(report) else COLUMNS)
    writer.writerows(rows)
