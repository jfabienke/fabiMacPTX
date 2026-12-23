# Checked operands on gfx950 · 23 December 2026

[Design](../../../../../docs/amd-auto-composition.md) · [Alternatives](alternatives.csv) · [Hardware plan](../../campaign.md)

## Coverage

Both gfx942 and gfx950 passed 634/634 pinned PTX entries and 744/744
decoded launches each. Across 1,488 launches all incumbent fingerprints,
code sizes and schedules matched the original default run. Each comparison
also compiled in a separate process with only the source, entry, target,
logical block and shuffle policy. The 100 explicit zero-fill entries retain
that policy. No runtime values informed lowering.

On gfx950, **446/653 profiles (68.30%)** have at least one alternative.
They span 439 distinct entries and **483/744 launches (64.92%)**.
All 491 extra decoded comparisons matched both the incumbent and KIR.
These are 475 checked-operand evaluations and two vector alternatives
on each of eight launches. No new gfx942 routes or hardware wins are claimed.

| Experiment | Profiles emitting variants | Launches checked | Extra decoded passes | Decision |
|---|---:|---:|---:|---|
| [Prior policy](../gfx950-composition-2026-12-21/README.md) | 46 | 58 | 66 | Control |
| Dispatch operands | 253 | 142 | 150 | Rejected. Dynamic shared memory blocked 126 launches. |
| Validate full launch contract and filter static regressions | 166 | 181 | 189 | Keep |
| Broader local expression reuse | 128 | 141 | 149 | Reject. Fewer qualifying profiles. |
| Aligned final-byte check | 447 | 484 | 492 | Two linked profiles lacked replay. One large compile nearly doubled. |
| Reuse module loader and cap speculative compilation | **446** | **483** | **491** | Offline pass |

The final policy retains all 46 previous profiles. Of 400 new profiles,
178 were classified as general, 216 as subgroup and six as matrix. They
gain cheaper arithmetic around the original algorithm. No additional
shuffle, reduction or matrix algorithm is inferred. The remaining 207
profiles classify as general (168), subgroup (30) or matrix (9). Five
reusable profiles exceed the 512 KiB speculative limit, including one
previously emitted in the uncapped bounds experiment.

## What changed

The optional route can use immutable workgroup ID, grid and length
registers in straight-line code. Counters, guards and predicated regions
exclude this forwarding. For aligned power-of-two global memory accesses,
`offset | (width - 1)` gives the inclusive last byte. An unsigned comparison
against length replaces two range tests. The high address word, alignment,
active mask and fault checks remain mandatory.

Dynamic shared memory is checked against the reusable launch contract.
Profile identity includes its size. Two indirect global-data profiles
use the original module loader to relocate parameters, restore initial
globals and compare the full module output. They remain comparison-only.

The 438 checked-operand profiles all shrink in instruction count. Their
[P10 control records](../gfx950-p10-2026-12-21/profiles.csv) match the
current incumbent fingerprints. Counting each profile once gives
1,848,683 → 1,801,243 instructions (−2.57%), 8,703,136 → 8,512,684 code
bytes (−2.19%) and 78,218 waits in both. The eight map profiles have
different physical geometry and are excluded from these totals.
Static counts cannot establish a GPU speedup.

## Host cost

[Exploratory steps](steps.csv) and [confirmation](confirm.csv) use
Mac13,2, release Rust 1.100.0. Select the five largest distinct entries by
incumbent code size. Time a fresh `amd compile` process with the pinned
target, entry, block and routing flags. Rotate executable order per round,
discard one warmup, then sum the five per-entry medians over five rounds.
Each invocation must reproduce the incumbent fingerprint. Names ending
in `_off` omit composition. All other runs use `--compose compare`.

| Stage | Exploratory sum (ms) | Confirmation sum (ms) |
|---|---:|---:|
| Original default | 2,798.67 | 2,921.10 |
| Original comparison | 2,811.84 | 2,902.73 |
| Dispatch operands | 2,850.90 | — |
| Checked launch and static filter | 2,863.16 | — |
| Local reuse | 2,815.59 | — |
| Uncapped bounds | 3,034.79 | 3,162.11 |
| Final comparison | — | 2,883.09 |
| Final default | — | 2,911.94 |

Interval Newton fell from 501.77 ms uncapped to 258.21 ms capped
(original default 257.49 ms). The two final sums are within 1% of their
respective controls. This sample stresses large programs. Smaller eligible
programs still pay for an extra compile in comparison mode.

### Cost when both objects are built

The [eligible sample](eligible.csv) sorts the 438 checked profiles by
incumbent bytes and fixture ID, taking the entries at the 10th, 30th,
50th, 70th and 90th percentiles (floor indices). Use the same rotating
order and sum of medians over 15 rounds after warmup. Default compilation
went from 250.86 to 251.22 ms (+0.14%). Comparison mode went from 438.89
to 453.29 ms (+3.28%). Requesting alternatives took **1.80×** the new
default compilation time on these five profiles. Keep this research
mode opt-in and reuse the resulting package for repeated dispatches.

## Reproduce

Use the [pinned corpus](../../../../../docs/amd-general-coverage.md#reproduce)
and a default release build. Run from the repository root.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/general.py target/cuda-corpus --results target/default.jsonl
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare --results target/compare.jsonl
python3 -B benchmarks/amd/compare_composition.py target/default.jsonl target/compare.jsonl target/alternatives.csv
cargo test --offline -p amd-codegen --test compose
```

The original offline rehearsal checked 4,246 planned records.
The [next comparison](../gfx950-ordered-2026-12-23/README.md) expanded
coverage and the [benchmark campaign](../../campaign.md).
Measured selection still requires fresh evidence for the exact artifacts,
device, stack, bindings and objective.
