# Global load wait grouping on gfx950

23 December 2026 · [P2 register pressure](../gfx950-pressure-2026-12-23/README.md) · [Profiles](profiles.csv) · [All alternatives](alternatives.csv)

## Offline results

The final pass removed **608 waits** and **2,432 code bytes** across
181 reusable profiles covering 213 launches. Static waits fell 0.81%
on those profiles and 0.32% across the first alternative of all 643
eligible profiles. Each changed profile preserved its VGPRs, SGPRs,
spill traffic, LDS and global frame size. GPU timing is pending.

Both gfx942 and gfx950 compiled **634/634** PTX entries and passed
**744/744** decoded launches each. Every default HSACO fingerprint
matched the prior run. The alternative route retained 643/653 gfx950
profiles, 624 entries, 734 launches and **742/742** decoded comparisons.
Eight vector adds have two alternatives each. Ten exit-only profiles
retain the original program.

## Experiments

Totals use the first alternative per profile so each profile counts once.
The ten-profile timing sample includes the largest wait changes from each
trial. Columns in [profiles.csv](profiles.csv) follow the build IDs below.

| Build | Change | Instructions | Waits | Sum of VGPR counts | Sample host ms |
|---|---|---:|---:|---:|---:|
| base | P2 | 3,929,234 | 187,284 | 26,432 | 1,221.211 |
| labels | Relocate branches and scoped barriers | 3,929,007 | 187,057 | 26,432 | 1,191.252 |
| advance | Also hoist a later independent read | 3,929,004 | 187,054 | 26,432 | 1,201.665 |
| guarded | Start from labels and combine masked pairs | 3,928,628 | 186,675 | 26,433 | 1,188.537 |
| final | Preserve P2 register grouping | 3,928,626 | 186,676 | 26,432 | 1,196.426 |

* **Labels** removed 227 waits across 81 profiles. The scheduler records
  source and target indices during emission. Each deleted wait shrinks
  a crossing branch by one dword in absolute distance. No pending load
  crosses a branch or barrier.
* **Advance** saved only three additional waits. We dropped the extra
  reordering and its dependency checks.
* **Guarded** lets two independent 32-bit loads under one mask share the
  drain before EXEC restoration. Reject destination overlap, a dependent
  address and mismatched bases. Stores retain individual waits.
* **Final** gives up one wait saving to retain Mandelbrot's 104 VGPRs
  instead of 105. The register decision compares both schedules before
  the new grouping. The final gate evaluates emitted code.

A separate comparison decoded the first alternative from each of the
643 paired profiles. After excluding full VMEM waits, all 906 branch
targets and 8,975 barriers matched by instruction position. Three profiles
reordered independent ALU instructions through the existing gap filler.
Their instruction multisets and memory access order matched. Immediate
waits following global loads fell from 77,097 to 76,716.

## Timing and reproduction

Release CLI, fresh process per compile, one warmup, three timed rounds
with rotating build order. Times include process startup, parsing,
compilation and verification. Sum each profile's median within the run.
Use the sample and changed indices in [profiles.csv](profiles.csv) to
join [trial timings](sample-bench.csv) and [all changed profiles](changed-bench.csv).

Across all 181 changed profiles, summed host compile time rose from
12,676.455 to 12,762.926 ms (**+0.68%**). The ten-profile sample moved
in the opposite direction. Use the larger cohort for budgeting and
treat the small timing difference as provisional.

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For individual rows split the entry at the colon, pass comma-separated
block dimensions, and add `--zero-inactive-down` for `zero_fill`.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --target gfx950 --reusable \
  --block "$block" --entry "$symbol" --compose compare
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --cli target/release/fabimacptx --results target/waits-replay.jsonl
cargo test --offline -p amd-codegen --lib general::schedule
```

The [MI350X package](../../campaign.md) passed its offline rehearsal of
4,748 timing records and plans 82,160 dispatches. Physical execution
remains outstanding. No alternative has been promoted to the default.
