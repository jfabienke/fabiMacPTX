# O3 launch specialization versus native Metal

The [three-way follow-up](native-scaling.md) adds kernels built directly
with Native KIR and remeasures both paths below.

On 16 December 2026, Direct G13 had lower median GPU time than hand-written
Metal in **23 of 23 FP32 cases** on the 48-core M1 Ultra. The geometric mean
speedup was **1.83×**, weighting each size equally. On the 11 cases Metal
won in the [previous comparison](region-metal.md), G13 now led by 1.71×.
All 13,938 timed dispatches passed full-buffer and guard checks. The GPU
recovery counter stayed at 1.

## Results

| Work per launch | Direct G13 p50 (µs) | Metal p50 (µs) | G13 speedup |
|---|---:|---:|---:|
| Add 1,048,565 pairs | 24.792 | 71.542 | 2.89× |
| 262,144 lanes × 128 dependent FMAs | 34.167 | 53.792 | 1.57× |
| 262,144 lanes × four 32-FMA chains | 26.625 | 56.333 | 2.12× |
| Sum 256 values | 6.791 | 9.000 | 1.33× |
| Sum 16,384 values | 24.333 | 59.667 | 2.45× |
| Sum 32,768 values | 36.000 | 110.375 | 3.07× |
| Sum 64 rows of 256 | 7.042 | 10.625 | 1.51× |
| Sum 1,024 rows of 256 | 23.166 | 26.125 | 1.13× |
| GEMM 32², one output per thread | 17.083 | 31.500 | 1.84× |
| GEMM 64², one output per thread | 25.959 | 59.875 | 2.31× |
| GEMM 128², one output per thread | 43.208 | 112.625 | 2.61× |
| GEMM 32², four outputs per thread | 28.208 | 33.250 | 1.18× |
| GEMM 64², four outputs per thread | 47.708 | 62.208 | 1.30× |
| GEMM 128², four outputs per thread | 88.875 | 115.000 | 1.29× |

The [full table](results/uniform-metal.csv) includes p90, p99 and logical
throughput. G13 won 68 of 69 [round pairs](results/uniform-metal.jsonl).
Metal won round three of the 1,024-lane four-chain FMA. G13 led in 21/23
cases at p90 and 19/23 at p99. Tail latency still varies substantially.
For example, the 1,024-row reduction reached 2.18 ms at p99 on G13 and
1.50 ms on Metal.

## Compiler changes and measurements

Each step was measured against Metal. The final table uses a fresh run of
one release build across the entire suite. Earlier rounds are kept separately.

| Step | Scope | Observation |
|---|---|---|
| [Stream](results/stream-metal.csv) | 11 cases | Grouping up to eight independent loads won five cases. The 1,024-row sum slowed to 51.50 µs. |
| [Wide](results/wide-metal.csv) | Four-output GEMM | Two scoreboard slots overlapped ten loads. G13 won at 64² and 128², trailing by 0.33 µs at 32². |
| [Launch](results/launch-metal.csv) | Three short reductions | Proving a single iteration and full warp participation cut the shader from 399 to 153 instructions. The 1,024-row sum took 33.08 µs. |
| [Structured](results/structured-metal.csv) | Three short reductions | Replacing per-lane block numbers with nested masks cut the shader to 94 instructions. G13 won all three. |
| [Uniform](results/uniform-metal.csv) | All 23 cases | Uniform matrix loop counts allowed direct loop control. Four-output 32² GEMM took 28.21 µs. |

[Loop lowering](../../crates/agx-codegen/src/regions/stream.rs) preserves
floating-point order and uses the original loop when the bound does not
cover complete groups. [Launch specialization](../../crates/agx-codegen/src/regions/launch.rs)
uses scalar arguments and thread indices. It never reads buffer contents.
The CPU reference interprets the original program. The Tier-1 simulator and
independent silicon decoder verify generated code before hardware timing.

## Scope and reproducibility

The host was Mac13,2, AGXG13X, build 26B131. The [Metal source](workloads/scaling.metal)
uses safe math. Both paths use the same PTX-equivalent algorithms, inputs,
256-thread blocks, grids and expected outputs as the [scaling study](scaling.md).
Each of three rounds alternates the starting backend. Round two reverses
case order. Each path runs one verification dispatch and 101 timed launches
per case and round. The reported percentiles are medians of the three
per-round percentiles. Speedup divides Metal p50 by G13 p50.

GPU completion timestamps on Direct IOGPU and command-buffer GPU intervals
on Metal can include different fixed costs. Compilation, validation, input
reset and readback are excluded. Results cover these kernels and sizes on
this Mac. They do not establish parity with MPS, other GPUs or arbitrary
PTX. The default compiler and its earlier 634-entry hardware qualification
remain separate.

Regenerate the table offline and test the saved evidence.

```sh
python3 -B benchmarks/cuda/region_parity.py uniform --summary benchmarks/cuda/results/uniform-metal.jsonl
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_region_parity.py'
cargo test --offline --workspace --features fabimacptx-cli/o3-launch
```

For offline use, build with `cargo build --release -p fabimacptx-cli --features o3-launch`
and run `eval` with a case and `--g13 --O3 --fp strict --sb batch0`.
When `launch_specialized` is true in the CLI output, reuse the shader only
with the same scalar arguments and threadgroup dimensions. Buffer addresses
remain relocatable. Recompile for a changed launch.

To reproduce the hardware run, first prepare the [pinned corpus](scaling.md#reproduction).
The matrix and reduction cases use `--sb batch0`. Vector and FMA cases
retain their original shader bytes and default scoreboard policy.

```sh
cargo build --release -p fabimacptx-cli --target-dir target/scale-opt/uniform --features live-iogpu,o3-launch
python3 -B benchmarks/cuda/region_parity.py uniform --prepare
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/uniform/metal
```

Direct IOGPU can reset the GPU or panic macOS. On the dedicated Mac13,2 only,
follow the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop if a check fails or the recovery counter increases.

```sh
python3 -B benchmarks/cuda/region_parity.py uniform --live --smoke
python3 -B benchmarks/cuda/region_parity.py uniform --live > target/scale-opt/uniform/live.jsonl
```

For an intermediate step, substitute the stage name for `uniform` in the
paths and commands above. Keep `live-iogpu` for hardware runs and replace
`o3-launch` with the corresponding feature list.

| Stage | Cargo features |
|---|---|
| `stream` | `agx-codegen/o3-stream,agx-codegen/o3-butterfly` |
| `wide` | `agx-codegen/o3-wide,agx-codegen/o3-butterfly` |
| `launch` | `kir-eval/o3-launch` |
| `structured` | `kir-eval/o3-launch,agx-codegen/o3-structured` |
