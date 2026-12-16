# Native KIR optimization on G13

On 16 December 2026, the opt-in `o3-native` build delivered a **1.14×
speedup over the original Native KIR** on the 48-core M1 Ultra
(Mac13,2, AGXG13X, build 26B131). These are geometric means of per-case
median GPU speedups, weighting each size equally. The comparison with
hand-written Metal depends heavily on when the compiler learns the width.

The [next experiment](cooperative.md) revisited all nine fixed-width
cases with SIMD-group matrix tiles and paired loads. KIR led by 1.16×
in that run. This page preserves the original measurements.

## Results

Each ratio divides the comparison time by tuned KIR time. Values above
1 favor KIR. The full suite uses the original Metal programs for 21 cases
and a matching one-warp algorithm on both sides for the two batched sums.

| Comparison | Cases | KIR speedup | KIR wins |
|---|---:|---:|---:|
| Original Native KIR, full suite | 23 | 1.14× | 19, plus 2 ties |
| Original Native KIR, changed shaders | 11 | 1.30× | 11 |
| Original Native KIR, compiler changes only | 9 | 1.24× | 9 |
| Metal with the original runtime parameters | 23 | 2.09× | 23 |
| Metal with a function constant for width, separate run | 9 | 0.82× | 2 |

### Median GPU time

| Work per launch | Original KIR (µs) | Tuned KIR (µs) | Metal (µs) | vs original | vs Metal |
|---|---:|---:|---:|---:|---:|
| Sum 16,384 values | 23.042 | 14.083 | 60.000 | 1.64× | 4.26× |
| Sum 32,768 values | 34.417 | 21.875 | 110.625 | 1.57× | 5.06× |
| Sum 64 rows of 256 | 7.000 | 6.791 | 11.542 | 1.03× | 1.70× |
| Sum 1,024 rows of 256 | 24.084 | 9.417 | 23.625 | 2.56× | 2.51× |
| GEMM 128², one output per thread | 43.334 | 32.500 | 112.750 | 1.33× | 3.47× |
| GEMM 128², four outputs per thread | 84.792 | 78.500 | 108.458 | 1.08× | 1.38× |

In the [full run](results/tuned-metal.csv), all 20,907 timed dispatches
passed verification. The GPU recovery counter stayed at 1. Tuned KIR led
Metal in 69 of 69 individual median comparisons, 18 of 23 cases at p90
and 15 at p99. Tail measurements varied considerably. The 12 byte-identical
vector and FMA controls ranged from 0.97× to 1.02× against original KIR.
Treat small differences with caution. The 11 changed cases improved in
31 of 33 individual rounds.

### Fixed-width Metal control

The [second run](results/fixed-metal.csv) rotated tuned KIR, the same
Metal kernels and Metal with `n` supplied as a function constant. The
[Metal runner](scaling_metal.m) changes only the width declaration and
binding. This covers the three single-row sums and six matrix products
where KIR specializes the loop. The other programs have no such loop.
All 8,181 timed dispatches passed.

| Work per launch | Tuned KIR (µs) | Runtime width Metal (µs) | Fixed width Metal (µs) | KIR vs fixed |
|---|---:|---:|---:|---:|
| Sum 16,384 values | 14.334 | 59.750 | 14.500 | 1.01× |
| Sum 32,768 values | 22.209 | 111.375 | 19.250 | 0.87× |
| GEMM 128², one output per thread | 32.917 | 112.792 | 27.250 | 0.83× |
| GEMM 128², four outputs per thread | 77.792 | 115.500 | 40.000 | 0.51× |

In these same nine cases, KIR led runtime-width Metal by 2.32×.
Fixed-width Metal led KIR by 1.22× and won all six matrix cases in
every round. Both implementations ran the one-output GEMM faster
than the four-output variant at each size.

### Follow-up on matrix throughput

The [loop experiment](results/strip-metal.csv) kept a backedge and
overlapped loads across 16 iterations of one-output GEMM or eight
iterations of four-output GEMM. All 5,454 timed dispatches passed.

| 128² product | Tuned KIR (µs) | Longer loop body (µs) | Fixed width Metal (µs) |
|---|---:|---:|---:|
| One output per thread | 33.000 | 31.291 | 27.125 |
| Four outputs per thread | 78.375 | 77.708 | 40.875 |

The longer body improved one-output GEMM by 1.015–1.071×. Four-output
GEMM slowed down at 32² and 64². The six-case geometric mean was 1.004×
against tuned KIR, so `o3-strip` remains a separate experiment. Fixed-width
Metal won all 18 rounds. Every variant here still issues the same
number of scalar global loads as its original kernel. The subsequent
[matrix tiles](cooperative.md#matrix-tiles) reduced those counts.

### Cost of specialization

The CLI records one compiler timing per path and round. The median for
the 16K sum rose from 504 to 1,393 µs and the 32K sum from 494 to 2,551 µs.
Dividing extra compilation time by GPU time saved gives about 100 and
165 launches to break even, respectively, if the shader is reused.
These are estimates from three compilations per case. They exclude parsing,
validation and host submission. The 1,024-row kernel improved both compilation
(478 to 357 µs) and GPU time.

## What changed

Each experiment remeasured the original Native KIR and hand-written Metal
controls. Each speedup below divides the original Native KIR median GPU time
by the experimental median in the same run. Intermediate rows cover different
kernels, so use the [final table](results/tuned-metal.csv) for the suite result.

| Step | Scope | Observation |
|---|---|---|
| [Wider loads](results/window-metal.csv) | Two long reductions and three one-output GEMMs | Issuing up to 16 independent loads instead of eight improved all five by 1.12–1.24×. |
| [Full unrolling](results/pipeline-metal.csv) | Eight loop cases | Overlapping arithmetic with the next loads improved the 16K reduction by 1.43×. Four-output 128² GEMM grew to 26,786 shader bytes and slowed from 84.79 to 118.79 µs. |
| [Compact loops](results/compact-metal.csv) | All 11 reduction and matrix cases | Using uniform buffer bases and retaining multi-stream loops brought the same GEMM down to 78.29 µs and 798 bytes. The two long sums improved by 1.56–1.64×. |
| [One warp per row](results/warp-metal.csv) | Two batched sums | The 1,024-row sum fell from 23.96 to 9.38 µs. Hand-written Metal using the same new algorithm took 25.83 µs. |

### Compiler decisions

The opt-in `o3-native` feature extends `o3-launch` on G13. It preserves strict
FP32 evaluation order. The [loop pass](../../crates/agx-codegen/src/regions/stream.rs)
only expands a counted loop with one relaxed global load when the exact
positive bound is divisible by its step. It caps expansion at 128 iterations
and 8,192 KIR instructions. The [scheduler](../../crates/agx-codegen/src/regions/optimize.rs)
keeps at most eight loads in each of two physical slots. It waits on reads
and overwrites, draining both slots before stores, masks and barriers.
The matrix kernels retain loops with grouped loads. Aligned pointer parameters
can address global memory directly through uniform register pairs.

The compiler infers control flow from immutable scalar arguments and
thread indices. Branch analysis skips instructions unrelated to the
predicates. When `launch_specialized` is true, compile again if a scalar
argument or threadgroup shape changes. Buffer addresses remain relocatable.

### Algorithm change

For 256-element rows in batches divisible by eight, the [Rust kernel](../../crates/kir/examples/native_scaling.rs)
uses one 32-lane warp per row. Each lane loads eight inputs. It combines
the first three levels of the original FP32 addition tree in registers
and the other five with XOR shuffles. This removes shared memory and
the threadgroup barrier. A regression test compares the exact output
against the original tree on cancellation-sensitive inputs.

This is an explicit [KIR kernel](workloads/warp_rows.kir) with a matching
[Metal implementation](workloads/warp_rows.metal). The benchmark selects it
for the two batched cases. The original kernel uses one group per row.
The two new paths use eight rows per group. Every launch uses 256 threads
per group. The other 21 cases retain their original geometry and source.
The 12 vector and FMA cases also retain identical G13 shader bytes.

## Protocol

Across all seven experiments, 58,176 timed dispatches passed full-buffer
checks. The 23-case comparison uses the `o3-launch` build as the original
Native KIR baseline. The [earlier PTX comparison](native-scaling.md)
used that same baseline. These new runs did not time PTX.

The [runner](native_steps.py) rotates all three paths across three rounds,
reversing case order in round two. Every case gets one verification dispatch
and 101 timed launches per path and round. Every dispatch restores the input
and checks the complete output including guards. The reported percentiles
are medians of the three per-round percentiles. The [raw records](results/tuned-metal.jsonl)
include the order, launch geometry, source and shader evidence hashes, and
G13 compiler times. Metal uses safe math. Both G13 paths use `--g13 --O3 --fp strict`
with `--sb batch0` for reductions and matrix products.

GPU timings exclude compilation, reset, host verification and readback.
Direct IOGPU completion timestamps and Metal command-buffer GPU intervals
can have different fixed costs. These results apply to the measured kernels
and sizes on this host. They do not measure MPS, NVIDIA hardware or total
application time.

## Reproduction

Run from the repository root. Regenerate the summary and verify the source
and recorded rounds without hardware access.

```sh
cargo test --offline -p kir --example native_scaling
cargo test --offline --workspace --features fabimacptx-cli/o3-native
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_native_steps.py'
python3 -B benchmarks/cuda/native_steps.py tuned --summary benchmarks/cuda/results/tuned-metal.jsonl
python3 -B benchmarks/cuda/native_steps.py fixed --summary benchmarks/cuda/results/fixed-metal.jsonl
python3 -B benchmarks/cuda/native_steps.py strip --summary benchmarks/cuda/results/strip-metal.jsonl
```

Build both versions and run independent offline replay. These comparisons
use Native KIR throughout and do not need a CUDA toolkit.

```sh
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/final --features live-iogpu,o3-launch
python3 -B benchmarks/cuda/native_scaling.py --prepare
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/tuned --features live-iogpu,o3-native
python3 -B benchmarks/cuda/native_steps.py tuned --prepare
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/native/metal
```

Direct IOGPU can reset the GPU or panic macOS. On the dedicated Mac13,2 only,
follow the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop if a check fails or the recovery counter increases.

```sh
python3 -B benchmarks/cuda/native_steps.py tuned --live --smoke
python3 -B benchmarks/cuda/native_steps.py tuned --live > target/scale-opt/tuned/live.jsonl
python3 -B benchmarks/cuda/native_steps.py fixed --live --smoke
python3 -B benchmarks/cuda/native_steps.py fixed --live > target/scale-opt/tuned/fixed.jsonl
```

To replay an intermediate step, substitute its name for `tuned` in the
target directory and runner commands. Use `live-iogpu,o3-launch,agx-codegen/o3-window`
for `window` or `live-iogpu,o3-launch,agx-codegen/o3-pipeline` for `pipeline`.
Both `compact` and `warp` use the final feature list.
The `strip` follow-up uses `live-iogpu,o3-native,agx-codegen/o3-strip`
and also requires the prepared `tuned` build and the Metal runner.
