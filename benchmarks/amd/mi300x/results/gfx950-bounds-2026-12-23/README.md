# P5 global address checks on gfx950

23 December 2026 · [P4 stores](../gfx950-stores-2026-12-23/README.md) · [Changed profiles](profiles.csv) · [All alternatives](alternatives.csv)

## Offline outcome

Against P4, P5 removes **41,397 instructions (1.05%)**, **167,100 code
bytes (0.89%)** and **20 waits** from the first alternative of each of
643 eligible profiles. A profile identifies a PTX entry, logical block and
shuffle mode. Counting the first choice once prevents eight vector adds
with two schedules from being weighted twice.

Of 586 changed profiles across 569 entries and 669 launches, 573 improve
at least one of instruction count, code size, waits or VGPRs. The other
13 tie on those metrics. No profile increases any of them, SGPRs, LDS,
spill count, frame size or spill traffic. Two segmentation-tree profiles
each rematerialize two more values. Across all profiles rematerializations
fall from 1,006 to 1,003. Eight profiles drop an eight-VGPR allocation
group. These are static counts. Physical performance is pending.

| Release build | Instructions | Code bytes | Waits | Sum of VGPR counts | Sample host ms |
|---|---:|---:|---:|---:|---:|
| P4 | 3,925,998 | 18,880,824 | 184,736 | 26,432 | 2,081.653 |
| P5.1 Foldable literals and rounded dynamic lengths | 3,885,035 | 18,715,580 | 184,716 | 26,211 | 2,073.245 |
| P5.2 Reuse adjacent identical predicates | 3,884,601 | 18,713,724 | 184,716 | 26,211 | 2,076.430 |

* **P5.1** keeps P4's final-byte check for a literal address word.
  Otherwise it rounds down the runtime length to the access width and
  normalizes high bits, misalignment and range failure together. Four
  profiles switch from `compact_words` to `checked_operands`. The largest
  reduction is `scalarProd`, from 27,117 to 24,431 instructions.
* **P5.2** saves 434 more instructions and 1,856 bytes on 23 profiles.
  Only the pure fault predicate can be reused. Both address registers and
  the width must match within 48 steps in straight-line code. Memory
  operations and per-access fault masks remain independent. All 26
  launches affected by this step also passed decoded replay with P5.1.

## Measurements between changes

[Stage totals](stages.csv) cover 653 profiles per build. Compare totals
only for equal coverage. The `worse` column counts profiles that increase
any tracked resource except rematerializations relative to P4 among
profiles with alternatives in both builds.

| Trial | Eligible | Worse | Sample host ms | Decision |
|---|---:|---:|---:|---|
| combined | 633 | 17 | 2,142.210 | Separate range and normalized alignment tests lost 10 profiles. |
| limit | 643 | 25 | 2,082.159 | Rounding the length restored coverage. |
| reuse | 626 | 24 | 2,117.923 | Broad limit sharing lost 17 profiles. |
| normalize | 643 | 15 | 2,083.974 | Normalize once after combining range and alignment. |
| inline | 643 | 20 | 2,086.257 | A ternary limit instruction increased total waits by 35. |
| constant | 643 | 0 | 2,073.245 | Preserve independently foldable literal checks. |
| final | 643 | 0 | 2,076.430 | Add local exact reuse. |

[Timing samples](sample-bench.csv) use [27 reusable profiles](sample.csv)
selected from 20 evenly spaced ranks by prior instruction count, the
family switches and every sixth exact-reuse change, deduplicated.
Each fresh CLI process compiled the control and comparison. Rotate
build order, warm each once and sum per-profile medians of three timed
runs including startup. Final elapsed time was 0.25% lower than P4.
One radix-sort profile accounts for about 60% of the total. Treat this
small difference as noise. No device timing was collected.

## Verification and reproduction

Both gfx942 and gfx950 compile **634/634** entries without case data.
All **744/744** decoded launches per target pass, with all 1,488 control
fingerprints unchanged from P4. On gfx950, 651 alternative binaries
across 643 profiles cover 624 entries and 734 launches. All **742/742**
alternative comparisons passed. Ten exit-only profiles have no alternative.
The [campaign](../../campaign.md) keeps the default and opt-in programs
separate. No automatic selection changed.

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For a focused compilation split the entry at the colon, pass a comma-separated
block and append `--zero-inactive-down` in zero-fill mode.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --target gfx950 --reusable \
  --block "$block" --entry "$symbol" --compose compare
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --cli target/release/fabimacptx --results target/bounds-replay.jsonl
cargo test --offline -p amd-codegen --lib --test compose
```
