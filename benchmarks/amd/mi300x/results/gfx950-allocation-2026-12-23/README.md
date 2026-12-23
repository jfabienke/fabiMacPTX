# P6 register allocation on gfx950

23 December 2026 · [P5 baseline](../gfx950-bounds-2026-12-23/README.md) · [Per-profile measurements](profiles.csv) · [Trials](stages.csv) · [All alternatives](alternatives.csv)

## Outcome

The first alternative for each of 643 eligible profiles now contains
**564 fewer spill reloads (4.74%)** and **564 fewer waits**. Combined
spill reads and writes fall from 17,982 to 17,418 (3.14%). Across all
643 profiles, instructions fall from 3,884,601 to 3,883,372 (0.032%).
These counts include each emitted instruction once. A loop's trip count
and the number of active lanes are unknown at compile time.

Eleven profiles changed across 14 launches. Ten use memory-backed
spills and one only recreates values. Nine emit fewer instructions.
Two have different register assignments with equal counts. No profile
increases code size, instructions, waits, SGPRs, VGPRs, spill words, spill
traffic, frame size or LDS use. The 10 spilling profiles still use 252
VGPRs each. There is no measured occupancy or hardware speedup.

## Cumulative measurements

The table covers the same eleven profiles throughout. All stages keep
6,077 spill stores, 3,738 spilled words and the same frame and LDS sizes.

| Build | Instructions | Bytes | Waits | Reloads | Recreated values | Host ms |
|---|---:|---:|---:|---:|---:|---:|
| P5 baseline | 329,696 | 1,558,436 | 22,781 | 11,905 | 1,003 | 8,570.754 |
| P6.1 Retain the latest spill result | 329,248 | 1,555,752 | 22,558 | 11,682 | 1,001 | 8,619.763 |
| P6.2 Evict by next use | 328,511 | 1,551,472 | 22,225 | 11,349 | 930 | 8,620.900 |
| P6.3 Inline the last use on a cache miss | 328,490 | 1,551,388 | 22,225 | 11,349 | 909 | 8,637.789 |
| P6.4 Read cached loop snapshots | 328,474 | 1,551,292 | 22,217 | 11,341 | 909 | 8,551.635 |
| P6.5 Reuse dying inputs in the pressure scan | 328,467 | 1,551,252 | 22,217 | 11,341 | 876 | 8,581.385 |

P6.1 keeps a short register-resident part of a spilled value's lifetime
in v7. P6.2 accounts for the largest gain, another 333 reloads removed.
Both keep the original backing slots. P6.3 uses only encodable first
operands and preserves cache hits. P6.4 consumes loop snapshots before
invalidating the cache at the backedge. P6.5 accounts for the emitter's
existing operand release order when estimating peak pressure. It does
not reorder memory operations.

[Compiler timings](focus-bench.csv) include a fresh CLI process, parsing
and comparison compilation for each run. Each profile warmed up once
per build, then ran three timed trials with rotating order. Sum the
per-profile medians to reproduce the table. The sum changed by +0.12%
relative to P5. Three trials are insufficient to establish a small
compile-time speedup or slowdown.

## Rejected experiments

* Weighting eviction distance by rematerialization cost (`weight`) removed
  two extra reloads but raised instruction counts on three profiles.
* Directly substituting inline operands (`direct`) and restricting this to
  the last use (`last`) caused extra reloads by skipping cache-hit updates.
  The accepted `miss` variant checks the cache first. Extended literal
  sources failed encoding in an initial probe and are excluded.
* Delaying constants (`late`) added 15 instructions and three waits on one
  profile. Hoisting private reloads (`hoist`) changed no binary relative
  to the pressure-aware handoff (`dying`). Only the handoff was retained.

Each trial in [stages.csv](stages.csv) compares against its named parent.
The regression count tracks instruction and byte counts, waits, both
register classes, spills, memory traffic, frame and LDS sizes. Recreated
values are recorded separately.

## Correctness and reproduction

Both gfx942 and gfx950 compile **634/634** pinned entries without cases
and pass **744/744** decoded launches each. Every control fingerprint
matches P5 at `8a5bc48`. On gfx950, all **742/742** alternative
comparisons passed across 734 launches, 624 entries and 643 profiles.
Ten exit-only profiles have no alternative and eight vector adds have two.
Each retained intermediate build also passed replay on all launches
changed from the preceding stage (10, 14, 3, 4 and 8 respectively).
The [MI350X campaign](../../campaign.md) passed its offline rehearsal
of 4,748 records. Physical qualification remains pending.

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For an individual row split the entry at the colon, pass a comma-separated
block shape and add `--zero-inactive-down` in zero-fill mode.

```sh
cargo test --offline -p amd-codegen --lib general::schedule
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --target gfx950 --reusable \
  --block "$block" --entry "$symbol" --compose compare
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --cli target/release/fabimacptx --results target/p6-replay.jsonl
```
