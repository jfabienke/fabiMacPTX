# Shared conformance extension · 23 December 2026

[Release records](semantics.jsonl) · [Paired medians](semantics-paired.json) · [AMD corpus report](../../amd/mi300x/results/gfx950-eligibility-2026-12-23/README.md)

All 16 fixtures passed the independent host oracle, KIR interpreter and
decoded replay on G13, gfx942 and gfx950. Three invalid bindings were
rejected and all three SM ID diagnostics matched. The gfx950 composition
experiment found 15 eligible bindings and replayed all 17 alternatives.
No hardware checks ran. See the [fixture descriptions](../README.md)
for the six new cases. The separate release/acquire test covers local
ordering and admission. It does not explore concurrent memory outcomes.

## Host regression check

Compare the previous ten fixtures against the same ten in the expanded
driver. Use the exact executables identified by [previous](evidence.jsonl)
and current release records on Mac13,2. Check all incumbent object,
descriptor, decoded image, launch contract and oracle digests. Allow
new alternative programs. For each target and case run the two drivers
in ABBA BAAB order. Each invocation samples 501 iterations on G13 or
121 on CDNA. Pool by case and driver, then sum the ten case medians.
Positive changes mean longer host time.

| Target | Uncached default compile | Checked default replay | Cache hit |
|---|---:|---:|---:|
| G13 O3 strict | 0.00% | +0.32% | 0.00% |
| gfx942 reusable | −0.53% | −0.24% | +0.11% |
| gfx950 reusable | −1.00% | −1.37% | −0.50% |

An initial comparison of separate runs suggested a 12.7% G13 compile
increase. That increase disappeared when alternating executables. The
small remaining changes are timing observations. No GPU speedup is
inferred. The [31-trial records](semantics.jsonl) cover the full new
fixture matrix separately. Optional candidate generation and replay
are outside these default timing intervals.
