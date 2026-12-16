# Optimized Direct G13 versus native Metal

This is the baseline for the [O3 launch specialization comparison](metal-parity.md),
which reruns all 23 cases after further compiler optimizations.

Direct G13 won all 12 vector-add and FMA cases by a geometric mean of
**1.94×**. Metal won all 11 optimized reduction and matrix cases by a
geometric mean of **1.32×**, including all 33 individual rounds for those
cases. All 13,938 timed dispatches passed byte-for-byte checks. The GPU
recovery counter stayed at 1.

## Median GPU times

| Work per launch | Direct G13 (µs) | Metal (µs) | Faster path |
|---|---:|---:|---:|
| Add 1,048,565 pairs | 24.750 | 79.083 | G13 3.20× |
| 262,144 lanes × 128 dependent FMAs | 34.083 | 56.958 | G13 1.67× |
| 262,144 lanes × four 32-FMA chains | 26.500 | 57.834 | G13 2.18× |
| Sum 256 values | 11.458 | 9.125 | Metal 1.26× |
| Sum 16,384 values | 68.917 | 59.917 | Metal 1.15× |
| Sum 32,768 values | 125.375 | 110.625 | Metal 1.13× |
| Sum 64 rows of 256 | 11.584 | 10.500 | Metal 1.10× |
| Sum 1,024 rows of 256 | 47.333 | 26.375 | Metal 1.79× |
| GEMM 32², one output per thread | 41.166 | 31.042 | Metal 1.33× |
| GEMM 64², one output per thread | 65.083 | 43.875 | Metal 1.48× |
| GEMM 128², one output per thread | 120.875 | 112.708 | Metal 1.07× |
| GEMM 32², four outputs per thread | 60.084 | 33.083 | Metal 1.82× |
| GEMM 64², four outputs per thread | 100.583 | 62.292 | Metal 1.61× |
| GEMM 128², four outputs per thread | 125.959 | 114.375 | Metal 1.10× |

The closest result was single-output 128² GEMM. G13 reached 34.70 GFLOP/s
against Metal's 37.21 GFLOP/s. Metal's lead on this case was 1.42× in the
earlier run. The four-output G13 variant was less stable, with round medians
of 125.583, 188.166 and 125.959 µs. One output per thread remained faster
in every round at every size.

The largest batched reduction left 20.958 µs per launch to recover. It
already runs 1,024 independent groups, each reading exactly one element
per thread. Investigate the shuffle and shared-memory reduction sequence
on this case separately from the single-group loop in the scalar sum.

## How to read the comparison

On 16 December 2026 the 48-core M1 Ultra (Mac13,2, AGXG13X, build 26B131)
ran [hand-written Metal](workloads/scaling.metal) with safe math and
PTX → KIR → Direct IOGPU with `--g13 --O3 --fp strict`. The latter used
indexed addresses and shorter XOR shuffles, plus `--sb batch0` for matrix
products. The [O3 experiments](region-steps.md) measured each change
separately. Vector and FMA shader bytes matched the [original study](scaling.md).

Each pair used the same algorithm, input bytes, 256-thread blocks, grid and
expected FP32 output. Each path ran a verification launch and 101 timed
launches per round. Three rounds alternated the starting path and reversed
case order in round two. Every replay restored its inputs and checked the
entire arena including guards. The table uses the median of three per-round
p50 values. The [full CSV](results/m1-ultra-o3-metal.csv) also gives p90,
p99 and effective throughput. A `metal_over_g13` value above one favors G13.

Direct IOGPU uses GPU completion timestamps. Metal uses command-buffer GPU
start and end times. These intervals include different fixed costs, especially
on small dispatches. Timing excludes compilation, validation, input reset and
readback. Both matrix implementations use simple FP32 kernels. The comparison
covers neither MPS library GEMM nor NVIDIA hardware.

## Reproduction

Rebuild the table from the [recorded pairs](results/m1-ultra-o3-metal.jsonl)
offline. The validator combines the original pins and the final O3 pins,
then checks kernel identities, launch order, dimensions, and both results.

```sh
python3 -B benchmarks/cuda/scaling_summary.py --optimized \
  benchmarks/cuda/results/m1-ultra-o3-metal.jsonl benchmarks/cuda/results/scaling-pins.json
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_scaling.py'
```

For a new run, prepare the [pinned corpus](scaling.md#reproduction) first.
The offline command regenerates the reviewed shaders and expected outputs
under `target/scale-opt/vs-metal`.

```sh
cargo build --release -p fabimacptx-cli --target-dir target/scale-opt/both \
  --features live-iogpu,agx-codegen/o3-indexed,agx-codegen/o3-butterfly
python3 -B benchmarks/cuda/scaling.py --optimized
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/vs-metal/metal
```

Direct IOGPU can reset the GPU or panic macOS. On the dedicated Mac13,2
only, follow the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop if any check fails or the recovery counter increases.

```sh
python3 -B benchmarks/cuda/scaling.py --optimized --live --smoke
python3 -B benchmarks/cuda/scaling.py --optimized --live > target/scale-opt/vs-metal/live.jsonl
```
