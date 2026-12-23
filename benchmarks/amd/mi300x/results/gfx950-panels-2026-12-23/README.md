# Compact matrix panels on gfx950

23 December 2026 · [Previous run](../gfx950-ordered-2026-12-23/README.md) · [Per-kernel measurements](profiles.csv) · [Compile times](compile.csv) · [Hardware campaign](../../campaign.md)

## Coverage

Both gfx942 and gfx950 compiled **634/634** pinned CUDA Samples PTX entries
and passed **744/744** decoded cases each. All 1,488 default object
fingerprints matched the previous run. Compilation used only the entry,
target, block and shuffle policy. The harness independently compiled
each entry without its launch case and checked the replay object identities.

On gfx950, `--compose compare` now offers [alternatives](alternatives.csv)
for **600/653 profiles (91.88%)**, up from 591. Profiles distinguish
entry, block and shuffle mode. These cover 583 distinct entries and
677 launches. All 685 extra comparisons passed, including 660 checked
operands, 16 vector schedules and nine compact panels. The gfx942 run
checks defaults only. No new schedule is enabled by default.

## Why these nine kernels

For these staged GEMMs the compiler already proves which global words
supply each shared fragment and where every result goes. It emits
64 wave64 jobs for an 8×8 tile grid with no hardware LDS allocation.
The alternative reuses dead registers for group coordinates, skips
accumulator clears overwritten by scaled C and retains panel addresses
across the inner loop. Each operand has its own base. Displacements
reserve room for the second TF32 slice. The verifier accepts the new
coordinate pair only for the runtime-scaled gfx950 tile layout.

Both objects use the same verified panel plan and separate binary checks.
The full loader preserves scale parameters, grid mapping and accumulation
order. Flat measured selection cannot install these alternatives.
The reduced fixtures run one source CTA of 256 threads with 98,304 bytes
of requested dynamic shared memory and logical grid X of 1,024, 4,096
or 16,384. They do not measure complete CUDA applications.

| Step | Instructions across nine objects | Code bytes | VGPRs per kernel | Waits | Host compile time |
|---|---:|---:|---:|---:|---:|
| Previous compare, control only | 200,323 | 1,093,960 | 28 | 7,490 | 35.917 s |
| Reuse registers and remove dead clears | 200,287 | 1,093,816 | 20–24 | 7,490 | 36.085 s |
| Reuse addresses and fold displacements | 111,989 | 696,080 | 20–24 | 7,490 | 36.081 s |
| Share one staging proof across both objects | 111,989 | 696,080 | 20–24 | 7,490 | 18.245 s |

Each step passed all nine decoded cases. Address reuse and shared
compilation gave identical final object fingerprints. The alternative
uses 44.1% fewer static instructions and 36.4% fewer code bytes across
the set. All nine have zero spills. The final FP64 cases use 24 VGPRs,
the other six use 20. Hardware occupancy and throughput remain unmeasured.

## Timing method

On an M1 Ultra, run one worker per entry with rotating policy order.
Use release binaries, one warmup and three measured launches per policy.
Sum per-entry median wall times including process startup. This sum
compares host compilation work under concurrency. It is neither elapsed
batch time nor GPU time. The comparison path improved 1.97×. With
composition disabled, the sums were 18.2837 s before and 18.2846 s
after. Such a small difference is within run-to-run variation.

Use each entry from `profiles.csv` with the matching PTX file and symbol.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --reusable --entry "$symbol" \
  --target gfx950 --block 256,1,1 --compose compare
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare \
  --results target/compare.jsonl
```

Omit `--compose compare` for the two `_off` timing rows per trial.
The historical step labels identify development builds. The final
compiler exposes the last comparison and the default.

## Remaining profiles

Of the [53 profiles without alternatives](remaining.csv), 25 use other
schedules, five exceed the 512 KiB limit and three read the clock.
The remaining source families include 17 general and three subgroup
profiles. Review their dataflow and participation conditions individually.
The offline hardware rehearsal checked 4,634 simulated timing records.
Physical MI350X validation remains pending.
