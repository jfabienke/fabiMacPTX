# Native KIR, PTX and Metal on the M1 Ultra

See the [optimization follow-up](native-optimization.md) for a fresh
comparison of these Native KIR kernels against the tuned release and Metal.

On 16 December 2026, Native KIR beat hand-written Metal on median GPU
time in **23 of 23 FP32 cases** on the 48-core M1 Ultra (Mac13,2, AGXG13X,
build 26B131). The geometric mean speedup over Metal was **1.87×** for
Native KIR and **1.85×** for PTX on G13, weighting each case equally.
All 20,907 timed dispatches passed full-buffer checks. The GPU recovery
counter stayed at 1.

## Median GPU time

| Work per launch | Native KIR (µs) | PTX on G13 (µs) | Metal (µs) | Native vs Metal | Native vs PTX |
|---|---:|---:|---:|---:|---:|
| Add 262,133 pairs | 11.750 | 11.417 | 58.125 | 4.95× | 0.97× |
| Add 1,048,565 pairs | 24.792 | 24.792 | 80.042 | 3.23× | 1.00× |
| 262,144 lanes × 128 dependent FMAs | 34.291 | 34.208 | 59.000 | 1.72× | 1.00× |
| 262,144 lanes × four 32-FMA chains | 26.542 | 26.459 | 57.500 | 2.17× | 1.00× |
| Sum 16,384 values | 23.208 | 24.417 | 59.500 | 2.56× | 1.05× |
| Sum 32,768 values | 34.792 | 36.042 | 110.500 | 3.18× | 1.04× |
| Sum 1,024 rows of 256 | 24.125 | 24.250 | 25.708 | 1.07× | 1.01× |
| GEMM 128², one output per thread | 43.333 | 43.208 | 112.250 | 2.59× | 1.00× |
| GEMM 64², four outputs per thread | 45.542 | 48.209 | 62.125 | 1.36× | 1.06× |
| GEMM 128², four outputs per thread | 84.625 | 88.500 | 110.625 | 1.31× | 1.05× |

Across the [23 cases](results/native-vs-metal.csv), Native KIR led PTX
in 13, tied in two and trailed in eight. Its geometric mean advantage
was **1.012×**. In 19 cases the ratio was within 5% of parity. The most
consistent gains were in single-row reductions (all nine rounds) and
four-output GEMM (eight of nine rounds). One-output GEMM was faster in
absolute terms than four-output GEMM at every tested size on all paths.

Native KIR beat Metal in 67 of 69 individual rounds. Metal won the largest
vector addition in round one and the smallest four-output GEMM in round three.
For that vector addition, Metal varied from 24.542 to 81.875 µs across
rounds. At p90 and p99, Native KIR beat Metal in 20 and 13 cases and PTX
in 14 and nine cases, respectively. Three rounds give limited evidence
for small differences or tail latency.

## Programs

The [Rust example](../../crates/kir/examples/native_scaling.rs) constructs
all six kernels without a PTX frontend. It emits the [verified KIR module](workloads/scaling.kir)
used for the hardware comparison. The first three kernels use the typed Rust
builder. The remaining three construct KIR blocks directly for loops, shuffles
and shared memory. The same row kernel handles single and batched reductions.

| Kernel | Work per launch | Native KIR instructions | PTX path instructions |
|---|---|---:|---:|
| `VecAdd_kernel` | Add all pairs except the last 11 | 17 | 17 |
| `fma_serial` | 128 dependent FMAs per lane | 139 | 140 |
| `fma_four` | Four independent chains of 32 FMAs per lane | 145 | 147 |
| `row_sum` | One or more rows of 256 elements | 91 | 94 |
| `row_sum` | One row of 16,384 or 32,768 elements | 338 | 399 |
| `gemm` | One output per thread | 99 | 100 |
| `gemm4` | Four rows per thread, reusing one column value | 139 | 164 |

Counts are static instructions in the decoded G13 shader. Both G13 paths
execute the same number of global loads, stores, barriers and loop backedges.
The [Native KIR evidence](results/native-pins.json) records the shader,
launch bindings, guarded input and complete output for each size.

## Measurement protocol

The [runner](native_scaling.py) rotates all three paths so each runs first,
second and third once per case. Round two reverses the order of the 23 cases.
Each path performs one verification dispatch followed by 101 timed dispatches
per round. Each reported percentile is the median of three round percentiles.
Speedups divide the baseline time by Native KIR time. Values above 1 favor Native KIR.

Both G13 paths use the same release CLI, Direct IOGPU transport,
`--g13 --O3 --fp strict` and the opt-in `o3-launch` feature. Reductions and
matrix products also use `--sb batch0`. The [Metal control](workloads/scaling.metal)
uses safe math. All paths use the [same fixtures](scaling.py), 256-thread
groups and exact full-buffer checks including inactive lanes and guards.

The measurements cover GPU time. They exclude program construction, compilation,
host validation, resets and readback. Metal command-buffer GPU intervals and
Direct IOGPU completion timestamps may include different fixed costs. These
figures apply to these kernels and sizes on this host. They do not measure
the persistent Rust runtime, MPS or an NVIDIA GPU.

## Reproduction

From the repository root, verify the Native KIR source and regenerate the
[summary](results/native-vs-metal.csv) from the [raw rounds](results/native-vs-metal.jsonl)
without hardware access.

```sh
cargo test --offline -p kir --example native_scaling
cargo run --offline --release -p kir --example native_scaling | cmp - benchmarks/cuda/workloads/scaling.kir
python3 -B benchmarks/cuda/native_scaling.py --summary benchmarks/cuda/results/native-vs-metal.jsonl
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_native_scaling.py'
```

For fresh timings, first prepare the [PTX corpus](scaling.md#reproduction).
Both offline preparation passes check the interpreter, simulator and
independent G13 instruction replay against the reviewed inputs.

```sh
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/uniform --features live-iogpu,o3-launch
python3 -B benchmarks/cuda/region_parity.py uniform --prepare
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/final --features live-iogpu,o3-launch
python3 -B benchmarks/cuda/native_scaling.py --prepare
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/native/metal
```

Direct IOGPU can reset the GPU or panic macOS. Use only the dedicated
Mac13,2 with the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop if any check fails or the recovery counter increases.

```sh
python3 -B benchmarks/cuda/native_scaling.py --live --smoke
python3 -B benchmarks/cuda/native_scaling.py --live > target/scale-opt/native/live.jsonl
```
