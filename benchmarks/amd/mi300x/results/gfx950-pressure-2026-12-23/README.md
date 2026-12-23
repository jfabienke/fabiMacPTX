# Register pressure and spill traffic on gfx950

23 December 2026 · [Prior comparison](../gfx950-votes-clocks-2026-12-23/README.md) · [Per-profile data](profiles.csv) · [Stage totals](stages.csv) · [All alternatives](alternatives.csv)

## Offline coverage

Both gfx942 and gfx950 compiled **634/634** pinned CUDA Samples entries
and passed **744/744** decoded launches each. All 1,488 default HSACO
fingerprints matched the prior replay. Compilation used only the entry,
target, block and shuffle policy. Replay supplied the launch inputs.

On gfx950, 24 comparison profiles changed across 30 launches. Alternatives
still cover 643/653 profiles, 624 entries and 734 launches. All **742**
comparisons passed, including both alternatives for eight vector adds.
Ten exit-only profiles retain their original code. The multi-device CG
profile now qualifies for `checked_operands` instead of `compact_words`.

## Spill traffic

The former report returned zero spills even when code used scratch slots.
The corrected counters preserved the original code fingerprints. Ten
profiles used actual slots and an eleventh only recreated values.
These totals count instructions emitted once per profile. Runtime loop
counts, active lanes and memory transactions are outside this measurement.

| Stage on the same 11 alternatives | Instructions | Reloads | Stores | Waits |
|---|---:|---:|---:|---:|
| Prior code with corrected counters | 353,385 | 16,630 | 6,117 | 29,096 |
| Low LDS slots first | 353,385 | 16,630 | 6,117 | 29,096 |
| Direct reload reuse | 339,403 | 14,013 | 6,116 | 26,478 |
| Associative reuse | 336,763 | 12,760 | 6,116 | 25,225 |
| Break lifetime ties by use count | 336,729 | 12,743 | 6,116 | 25,208 |
| Bounded use weighting and fourth reload register | 335,000 | 11,905 | 6,077 | 24,331 |

Spill transfers fell **20.95%**, instructions **5.20%** and waits **16.38%**.
The number of spilled words changed only from 3,739 to 3,738. Repeated
materializations fell from 9,899 to 1,006. Three of four 64 KiB LDS
reservations fell to 48, 24 and 48 KiB. Global frame sizes did not change.
The direct, associative and bounded stages each passed all 14 affected
decoded launches.

Unbounded use penalties of 128, 16 and 4 lost alternatives. Blank totals
in `stages.csv` mark incomplete cohorts. The final scan discounts a
value's end position by 16 steps per static use and retries with tie
breaking alone if the spill count exceeds the control's budget.

## Register allocation boundaries

On 47 nonserial profiles near eight-VGPR boundaries, unconditional
packing and delayed materialization each lost three alternatives.
The bounded trial retained all 47. **13** used one fewer group each,
with 14 fewer instructions in aggregate and unchanged waits. No changed
profile increased instructions, code bytes, VGPRs, LDS or spill traffic.
Actual occupancy depends on other resources and hardware scheduling.

## Host timing

Release CLI, gfx950, `--compose compare`, fresh process per compile,
one warmup and three measured rounds in rotating order. Sum of per-profile
medians in milliseconds. Use each CSV's profile number with the index
in its cohort in `profiles.csv`. Compare within a run.

| Cohort | Earlier | Later |
|---|---:|---:|
| [11 pressure profiles, add counters](counters-bench.csv) | 9,018.814 | 9,033.199 |
| [Four profiles, low LDS slots](lds-bench.csv) | 597.377 | 599.977 |
| [11 pressure profiles, counters to final](final-bench.csv) | 8,723.181 | 8,608.747 |
| [47 boundary profiles, counters to final](edge-bench.csv) | 7,132.886 | 7,161.439 |

The [intermediate run](steps-bench.csv) on pressure profiles 0, 1, 2
and 5 measured 591.168, 590.616, 481.536, 482.097, 480.583 and
480.687 ms in the order of the spill table. Small differences are
inconclusive. These measurements include startup, parsing, generation
and verification.

## Reproduce

Use the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For individual entries, split `entry` at the colon, convert `block` to
comma-separated dimensions, use `--reusable` for reusable profiles and
add `--zero-inactive-down` for `zero_fill`.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --cli target/release/fabimacptx --results target/pressure-replay.jsonl
cargo test --offline -p amd-codegen --lib general::schedule
```

The [MI350X package](../../campaign.md) passed a simulated rehearsal of
4,748 timing records. Hardware measurements are pending. No new schedule
has been promoted to the default.
