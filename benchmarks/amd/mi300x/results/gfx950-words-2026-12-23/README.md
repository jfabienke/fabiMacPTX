# Private LDS retries and compact integer arithmetic on gfx950

23 December 2026 · [Previous comparison](../gfx950-panels-2026-12-23/README.md) · [New profiles](new.csv) · [Updated alternatives](updated.csv) · [Per-step measurements](steps.csv)

## Offline coverage

Both gfx942 and gfx950 compile **634/634** pinned CUDA Samples PTX entries
and pass **744/744** decoded cases each. Every default HSACO fingerprint
matches the previous run. A fresh process compiles each program without
the launch case, parameter values or memory images. The replay checks
the resulting object identities and compares outputs against the KIR
interpreter. The additional optimization schedules target gfx950 only.

| gfx950 comparison | Previous | Current |
|---|---:|---:|
| Entry, block and shuffle profiles with alternatives | 600/653 | **620/653 (94.95%)** |
| Distinct entries with alternatives | 583/634 | 603/634 |
| Launch cases with alternatives | 677/744 | 700/744 |
| Extra decoded comparisons passed | 685 | 708 |

The [628 alternatives](alternatives.csv) cover 592 checked-operand
profiles, 11 compact-word profiles, nine matrix profiles and eight
vector-add profiles with two schedules each. Repeated launch cases
increase the comparison count. No hardware speedup or new default is
inferred from successful decoding.

## What changed

* Preserve the selected policy after private-address lowering requests
  local data share (LDS) storage. Rebuild the layout and discard temporary
  register IDs from the failed attempt. This also shortened 12 existing
  alternatives from 322,706 to 316,878 instructions in aggregate.
* Try `compact_words` if the bounds policy yields no acceptable alternative.
  Replace known power-of-two 64-bit products with paired shifts. Combine
  high address and alignment bits before testing for a fault. Keep the
  original length check. Reuse the hardware thread ID unless a loop
  writes to its virtual register. Retain common subexpression elimination
  when arithmetic simplification brings a straight-line program below
  the usual threshold.
* Keep all clock-reading paths excluded except regional polling. Its
  logical timer advances once per active KIR instruction before machine
  scheduling. The three polling profiles retain dispatch reads, original
  span checks and wait counts. No subgroup collective is replaced.
* Share the initial lowering between the control and bounds candidate.
  Remap explicit span checks, reject escaping temporary values and verify
  the two binaries independently. Keep the same dispatch contract and
  limits on register use, spills, waits and instruction count.

## Focused experiments

The 17 general and three subgroup profiles cover 23 launches. Each row
reports the alternatives admitted at that step. The direct-ID and lane
experiments isolate individual effects and are separate branches of the
experiment. Savings sum static instructions once per profile, counting
unchanged cases as zero.

| Development build | Profiles | Decoded launches | Instructions saved |
|---|---:|---:|---:|
| Previous compiler, base | 0 | 0 | 0 |
| Power-of-two products, shift | 1 | 1 | 359 |
| Add fault-bit combining, flags | 2 | 2 | 1,129 |
| Add direct thread ID, tid | 5 | 5 | 1,451 |
| Direct ID alone, direct | 17 | 17 | 334 |
| Shifts, direct ID and regional polling, lane | 8 | 11 | 753 |
| Combine changes and retain policies on retry, retry | 18 | 21 | 3,360 |
| Retain expression sharing, cse | 20 | 23 | 3,452 |
| Reuse private layout, final | 20 | 23 | 3,452 |
| Share control lowering, shared | 20 | 23 | 3,452 |

Across the 20 new profiles, static instructions fell from 184,820 to
181,368 and code bytes from 867,712 to 854,400. Five used fewer VGPRs.
Wait counts stayed at 8,574. Three IPC kernels saved just one instruction
each. The larger changes include conjugate gradient (37,251 → 36,217)
and Sobol initialization (4,008 → 3,594).

## Host benchmark

The [initial sweep](compile.csv) identified a 15.2% comparison compile
time increase when lowering each policy independently. The [paired
rerun](paired.csv) tested sharing, with one warmup and five measured
rounds per policy. Both runs used five concurrent workers on an M1 Ultra,
rotated policy order, verified binary fingerprints and included process
startup. The first run used three measured rounds. Each number below is
the sum of per-profile median times across the same 20 profiles.

| Release CLI | Previous | Independent lowering | Shared lowering |
|---|---:|---:|---:|
| Default | 1.113 s | — | 1.104 s |
| `--compose compare` | 1.961 s | 2.289 s | **1.664 s** |

The paired comparison improved **1.18×** overall. The default difference
is small. New alternatives can cost more to compile on individual cases,
particularly the three regional polling workloads. No GPU time enters
these figures. The development labels identify intermediate builds. The current CLI
exposes the shared implementation through comparison mode.

## Reproduction and limits

Follow the [pinned corpus commands](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For a focused measurement run the release CLI with the PTX filename and
entry from `new.csv` and the corresponding comma-separated block dimensions.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --entry "$symbol" \
  --target gfx950 --reusable --block "$block" --compose compare
cargo test --offline -p amd-codegen --lib
cargo test --offline -p amd-codegen --test compose
```

[33 profiles](remaining.csv) have no alternative. These comprise 13 on the
general route, ten minimal exits, two parallel schedules, five exceeding
the 512 KiB speculation budget and three clock readers. All retain their
default program. The [hardware campaign](../../campaign.md) includes all
708 comparisons in both run orders. Physical qualification is pending.
