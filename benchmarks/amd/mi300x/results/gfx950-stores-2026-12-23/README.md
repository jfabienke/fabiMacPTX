# Store scheduling on gfx950

23 December 2026 · [P3 load scheduling](../gfx950-waits-2026-12-23/README.md) · [Changed profiles](profiles.csv) · [All alternatives](alternatives.csv)

## Offline results

P4 removes **1,940 waits** and **2,628 instructions in total** across
116 comparison profiles covering 127 launches. Waits fell 3.11% on
those profiles and 1.04% across the first alternative of all 643 eligible
profiles. No profile increased register use, spill words, LDS or global
frame size. These are static counts. Hardware speedups remain unmeasured.

Both gfx942 and gfx950 compiled **634/634** pinned CUDA Samples entries.
Each passed **744/744** decoded launches. All 1,488 control fingerprints
matched P3. On gfx950, alternatives retained 643/653 profiles, 624 entries
and 734 launches. All **742/742** decoded comparisons passed. Eight vector
adds offer two alternatives each. Ten exit-only profiles use their controls.

## Measurements by step

| Operation on six spill-heavy profiles | Instructions | Code bytes | Waits | Host ms |
|---|---:|---:|---:|---:|
| P3 | 232,731 | 1,111,484 | 18,546 | 7,279.242 |
| P4.1 Group disjoint private writes | 231,215 | 1,105,420 | 17,030 | 7,639.897 |
| P4.2 Combine aligned pairs | 230,964 | 1,103,412 | 17,030 | 7,340.499 |

The initial nonserial trial changed none of these profiles. All 1,997
adjacent unmasked store pairs in the scan targeted private spill storage.
The revised pass groups at most four distinct words in one physical
lane's frame. It accounts for their waits separately and preserves the
user memory drains in ordered kernels. All six intermediate P4.1 objects
passed focused decoded replay. Private store waits fell from 5,352 to
3,836 (**28.33%**).

Only consecutive even-based VGPR pairs with an aligned offset and frame
stride can issue one double-word write. LLVM disassembled **251**
`global_store_dwordx2` instructions across five profiles. Expanding them
back to scalar writes recovered all 5,352 original source register and
slot offset pairs in order. The sixth profile had a 740-byte stride and
kept scalar writes. The number of bytes written stayed the same.

| Operation on 110 other profiles | Instructions | Code bytes | Waits | Host ms |
|---|---:|---:|---:|---:|
| P3 | 658,650 | 3,202,396 | 43,877 | 4,745.315 |
| P4.3 Share a masked store wait | 658,226 | 3,200,700 | 43,453 | 4,742.640 |
| P4.4 Fold the upper address | 657,789 | 3,198,952 | 43,453 | 4,722.699 |

Of 522 adjacent masked store pairs, 424 shared a wait. Each pair came
from one checked eight-byte write. The compiler keeps two four-byte
stores under the same mask and drains before restoring EXEC. Encoding
the upper word with an immediate displacement removed 437 address
instructions, including sites where the stores retained separate waits.

## Timing and reproduction

Release CLI, `--target gfx950 --reusable --compose compare`, fresh process
per compile. Rotate three builds through one warmup and three measured
rounds. Each cell sums per-profile medians including process startup,
parsing, compilation and verification. Use cohort and index in
[profiles.csv](profiles.csv) to join the [six private-frame profiles](high-bench.csv)
and [110 output profiles](outputs-bench.csv). The middle build is
`private` or `masked` respectively. The final build includes both paths.

Across all 116 changed profiles, summed compile time rose from
12.0246 s to 12.0632 s (**+0.32%**). On the six spill-heavy profiles,
the intermediate grouping-only build took 4.95% longer than P3.
The final build narrowed that to 0.84%. Treat small differences as
provisional. Host timings do not establish device throughput.

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For a focused compile, split the entry at the colon, pass comma-separated
block dimensions, and add `--zero-inactive-down` for `zero_fill`.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --target gfx950 --reusable \
  --block "$block" --entry "$symbol" --compose compare
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --cli target/release/fabimacptx --results target/stores-replay.jsonl
cargo test --offline -p amd-codegen --lib general::schedule
```

To reproduce [the decoded counts](memory.jsonl), pipe one HSACO path
per line into `cargo run --release --offline -p amd-codegen --example memory_counts`.
Use the first variant of each unique entry, block and mode in the
campaign's `current/manifest.json`. The two rows use P3 and P4 in order.
These spill counters cover global scratch only. The CLI counts LDS
spill words as well.

The [MI350X package](../../campaign.md) passed its offline rehearsal of
4,748 timing records and plans 82,160 dispatches. Physical execution
is pending. All new code generation remains opt-in.
