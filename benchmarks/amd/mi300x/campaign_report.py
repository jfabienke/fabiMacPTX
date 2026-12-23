# SPDX-License-Identifier: MIT OR Apache-2.0
"""Validate the complete paired measurement journal before calculating ratios."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

import fp64
import run_corpus


def stats(times, count):
    if (len(times) != count or any(type(t) is not int or t <= 0 for t in times)):
        raise ValueError("missing or nonpositive event samples")
    return statistics.median(times), sorted(times)[math.ceil(.95*count)-1]


def intervals(row, dispatches=1):
    if (row["status"] != "pass" or row["failures"] or row["bad_runs"]
            or row["dispatches"] != dispatches or len(row["samples_us"]) != run_corpus.SAMPLES):
        raise ValueError("failed or incomplete HIP run")
    result = []
    for trial in [row["warmup_us"], *row["samples_us"]]:
        if len(trial) != dispatches or any(t < 0 or not math.isfinite(t) for t in trial):
            raise ValueError("invalid dispatch timing")
        result.append(round(sum(trial)*1000))
    stats(result, run_corpus.SAMPLES+1)
    return result[1:]


def confirm(runs, variants):
    """Freeze a single winner on the slower direction, then test on holdout."""
    control, *choices = variants
    scores = {v: max(runs[0, d, v] for d in range(2)) for v in choices}
    winner = min(scores, key=scores.get)
    if list(scores.values()).count(scores[winner]) != 1:
        return control
    for phase in range(2):
        for d in range(2):
            if 100*runs[phase, d, control] < 103*runs[phase, d, winner]:
                return control
    return winner


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(groups):
    # Fixed policies. A missing alternative uses the measured current row.
    # No per-case fastest-of-N selection or cross-device baseline.
    totals = Counter()
    for times in groups:
        checked = times.get("checked_operands", times["current"])
        panels = times.get("compact_panel", checked)
        words = times.get("compact_words", panels)
        general = times.get("general_operands", words)
        expanded = times.get("large_bounds", general)
        parallel = times.get("parallel_operands", expanded)
        clock = times.get("clock_operands", parallel)
        totals.update(original=times["original"], current=times["current"], checked=checked,
                      checked_wide=times.get("map_wide", checked),
                      checked_packed=times.get("map_packed", checked),
                      checked_panel=panels,
                      checked_panel_wide=times.get("map_wide", panels),
                      checked_panel_packed=times.get("map_packed", panels),
                      checked_panel_words=words,
                      checked_panel_words_wide=times.get("map_wide", words),
                      checked_panel_words_packed=times.get("map_packed", words),
                      with_general=general, with_large=expanded,
                      with_large_wide=times.get("map_wide", expanded),
                      with_large_packed=times.get("map_packed", expanded),
                      with_parallel=parallel, with_clock=clock,
                      with_clock_wide=times.get("map_wide", clock),
                      with_clock_packed=times.get("map_packed", clock))
    return dict(totals)


def summarize_corpus(trials, objective):
    records, sums = [], []
    for direction in (0, 1):
        inputs = {}
        for (domain, phase, sweep, index, mode), (info, samples) in trials.items():
            if domain != "corpus" or sweep != direction:
                continue
            med, p95 = stats(samples, run_corpus.SAMPLES)
            inputs.setdefault(index, {})[mode] = med
            records.append(dict(objective=objective, direction=direction, index=index, entry=info["entry"], variant=mode,
                                p50_ns=med, p95_ns=p95, current_over_variant=None,
                                original_over_variant=None, sha256=info["sha256"]))
        for row in records:
            if row["direction"] == direction:
                times = inputs[row["index"]]
                row.update(current_over_variant=times["current"]/row["p50_ns"],
                           original_over_variant=times["original"]/row["p50_ns"])
        if len(inputs) != 744:
            raise ValueError("incomplete corpus")
        sums.append(aggregate(inputs.values()))
    totals = []
    for label, sample in [("forward", sums[0]), ("reverse", sums[1]),
                          ("mean", {k: (sums[0][k]+sums[1][k])/2 for k in sums[0]})]:
        for mode, value in sample.items():
            totals.append(dict(objective=objective, sweep=label, policy=mode, cases=744, sum_p50_ns=value,
                               original_over_policy=sample["original"]/value,
                               current_over_policy=sample["current"]/value))
    return records, totals


def summarize_groups(trials):
    times, variants, rows = defaultdict(dict), defaultdict(list), []
    for (domain, phase, sweep, group, mode), (info, samples) in trials.items():
        if domain == "corpus":
            continue
        med, p95 = stats(samples, fp64.SAMPLES if domain == "structured" else run_corpus.SAMPLES)
        times[group][phase, sweep, mode] = med
        if mode not in variants[group]:
            variants[group].append(mode)
        rows.append(dict(group=group, input=phase, direction=sweep, variant=mode,
                         p50_ns=med, p95_ns=p95, logical_GB_s=info["logical_bytes"]/med,
                         TFLOP_s=info["flops"]/(1000*med) if info.get("flops") else "",
                         sha256=info["sha256"]))
    decisions = {g: confirm(runs, variants[g]) for g, runs in times.items()}
    for row in rows:
        g, phase, d = row["group"], row["input"], row["direction"]
        row["control_over_variant"] = times[g][phase, d, variants[g][0]]/row["p50_ns"]
        row["confirmed_choice"] = decisions[g]
    return rows, decisions


def report(folder, expected, fingerprint):
    folder = Path(folder)
    state = json.loads((folder/"device.json").read_text())
    if state["campaign"] != fingerprint:
        raise ValueError("wrong campaign")
    signature = sha256(json.dumps(state["device"], sort_keys=True).encode()).hexdigest()
    if state["stack"] != signature or state["kind"] not in ("hardware", "simulation"):
        raise ValueError("device mismatch")
    trials, replay = {}, {}
    with (folder/"trials.jsonl").open() as stream:
        for record, (key, info) in zip(map(json.loads, stream), expected, strict=True):
            if (record["key"] != list(key) or record["info"] != info or key in trials
                    or record["stack"] != state["stack"]):
                raise ValueError(("mismatched run", key))
            raw = record["raw"]
            if key[0] == "structured":
                if (raw["name"] != info["name"] or raw["batch"] != info["batch"]
                        or raw.get("flops", raw.get("elements")) != info["work"]):
                    raise ValueError("wrong structured workload")
                samples = raw["ns"]
            else:
                samples = intervals(raw, info["dispatches"])
                if key[0] == "corpus":
                    replay[key] = info, raw["replay_ns"]
            trials[key] = info, samples
    corpus, totals = summarize_corpus(trials, "hip_events")
    full, full_totals = summarize_corpus(replay, "checked_replay")
    corpus.extend(full)
    totals.extend(full_totals)
    details, decisions = summarize_groups(trials)
    subsets = []
    for objective in ("hip_events", "checked_replay"):
        for direction in (0, 1):
            pairs = {(r["index"], r["variant"]): r["p50_ns"] for r in corpus
                     if r["objective"] == objective and r["direction"] == direction}
            for mode in ("checked_operands", "compact_panel", "compact_words",
                         "general_operands", "large_bounds", "parallel_operands",
                         "clock_operands", "map_wide", "map_packed"):
                matched = [(pairs[i, "current"], t) for (i, v), t in pairs.items() if v == mode]
                subsets.append(dict(objective=objective, direction=direction, variant=mode,
                                    cases=len(matched), faster=sum(a>b for a, b in matched),
                                    slower=sum(a<b for a, b in matched),
                                    current_over_variant=sum(a for a, _ in matched)/sum(b for _, b in matched)))
    write_csv(folder/"alternatives.csv", subsets)
    write_csv(folder/"corpus.csv", corpus)
    write_csv(folder/"totals.csv", totals)
    write_csv(folder/"structured_and_maps.csv", details)
    (folder/"choices.json").write_text(json.dumps(decisions, indent=2))
    return totals
