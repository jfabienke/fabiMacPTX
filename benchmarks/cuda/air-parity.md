# O3 AIR to G13 versus Apple Metal

On 16 December 2026, the optimized AIR → KIR → G13 path led Apple's
`.metallib` and runtime source paths in **23 of 23 median GPU times**.
The geometric mean speedup was **1.92×** against each control on the
48-core M1 Ultra. Fresh binary AIR builds retained a **2.97×** advantage
on the six original compiler cases and **2.94×** over all eight distinct
G13 shaders.

These results apply to the [six scaling kernels](workloads/scaling.metal)
and the opt-in build below. The same [AIR](workloads/scaling.ll) now
produces eight shaders because the three row widths specialize differently.
The Metal controls use ordinary buffer arguments. Neither uses function
constants. KIR can use the scalar arguments and block dimensions known at
dispatch. Recompile for different bindings when the CLI reports
`launch_specialized: true`.

## GPU results

Each ratio divides the indicated control's time by the final KIR time.
Larger values favor KIR. Each case contributes equally to the geometric
mean. The earlier KIR column compares separate runs on this Mac.
Each Metal column uses controls measured alongside the optimized shaders.

| Workload | Cases | Earlier AIR via KIR | Apple library | Apple runtime MSL |
|---|---:|---:|---:|---:|
| Vector addition | 4 | 1.62× | 2.37× | 2.30× |
| Serial FMA | 4 | 7.23× | 1.49× | 1.50× |
| Four FMA chains | 4 | 3.79× | 1.66× | 1.66× |
| Row reduction | 3 | 5.67× | 3.12× | 3.13× |
| Batched reduction | 2 | 5.94× | 1.27× | 1.33× |
| GEMM | 3 | 4.06× | 2.73× | 2.71× |
| Four-row GEMM | 3 | 3.07× | 1.38× | 1.38× |
| **Overall** | **23** | **3.93×** | **1.92×** | **1.92×** |

The narrowest lead was 1,024 rows of 256 inputs. KIR took 22.500 µs,
Apple's library took 23.500 µs and runtime MSL took 25.708 µs. KIR
trailed the library in two individual rounds here. Treat this as near
parity. The largest lead was the single 32,768-element sum at 21.583 µs
against the library's 110.542 µs.

KIR led on 66 of 69 round medians against the library and 67 against
runtime MSL. It led the library in 18 of 23 p90s and 14 of 23 p99s.
Tail latency remains variable. Direct submission uses completion timestamps
and Metal uses command-buffer GPU start and end times. The intervals have
different fixed overheads. They exclude compilation, host submission,
memory reset and readback.

## What changed

| Release feature | GPU wins vs library | GPU speedup | Fresh AIR build speedup, six cases |
|---|---:|---:|---:|
| [o3-cooperative baseline](air-metal.md) | 4/23 | 0.51× | 2.99× |
| [o3-loops](results/air-loops.csv) | 22/23 | 1.87× | 3.02× |
| [o3-immediates](results/air-immediates.csv) | 23/23 | 1.92× | 2.97× |

1. [Loop normalization](../../crates/agx-codegen/src/regions/loops.rs)
   positions self-loops before their exits and expands bounded integer
   recurrences. It keeps the original FP32 order, including all 128 FMAs.
   Constant XOR distances replace dynamic gathers. The [address matcher](../../crates/agx-codegen/src/regions/indexed.rs)
   accepts a literal 64-bit scale and shared zero extensions.
   The [launch pass](../../crates/agx-codegen/src/regions/launch.rs) proves
   exact positive trip ranges before reusing the load scheduler. GEMM issues
   eight original iterations per latch, four-row GEMM two. This stage uses
   `--sb batch0` to enable launch specialization. The baseline used `rr8`.
2. [Immediate shuffle lowering](../../crates/agx-codegen/src/regions/warp.rs)
   omits register operands for constant exchanges with proven full participation.
   A power-of-two 64-bit multiply transfers the carry with a shift. These
   changes removed 50 instructions from each reduction, taking the short
   shader from 123 to 73. The other 18 cases kept identical code and bindings.

## Compilation

The [build measurements](results/air-immediates-builds.csv) use seven
rounds, alternating original exports and fresh names. A fresh export
changes the symbol and keeps the arithmetic. System caches remain enabled.
The first row repeats the [original protocol](air-metal.md#compilation).
The remaining rows include the two longer reductions.

| Request | KIR | Apple | Apple time / KIR time |
|---|---:|---:|---:|
| Fresh binary AIR, original six cases | 21.91 ms | 65.17 ms | 2.97× |
| Fresh binary AIR, all eight | 22.24 ms | 65.42 ms | 2.94× |
| Fresh MSL through AIR vs runtime source | 57.33 ms | 65.27 ms | 1.14× |
| Original export from binary AIR | 22.31 ms | 21.48 ms | 0.96× |
| Original export from prepared text or library in memory | 0.942 ms | 1.234 ms | 1.31× |
| Identical build request with the Rust cache enabled | 1.234 µs | 35.119 µs | 28.46× |

Binary totals include `llvm-dis` or `metallib` and one in-process build.
The source total adds Apple's `metal -c -fno-fast-math` frontend on the
KIR side. Sum the measured stages per request, take medians per case,
then geometric means. For previously seen source, Apple's runtime cache
is much faster than repeating our external tools (1.98 vs 57.15 ms).
Applications can hold the pipeline or reuse prepared AIR and a Rust
compiler session. A repeat here requests another build.

The extra optimization has a cost. On the original six inputs a fresh
in-memory KIR build rose from 0.613 to 0.726 ms. On the 32K sum the
original-name in-memory build took 2.571 ms against Apple's 1.228 ms.
Reuse matters most on these long unrolled bodies. The
[intermediate build results](results/air-loops-builds.csv) separate the two steps.

## Validation and reproduction

Both optimized builds ran three rotating rounds with one verification
and 101 timed launches per case per path on Mac13,2, AGXG13X, build
26B131. All **41,814 timed dispatches** matched every byte and guard.
The recovery count stayed at 1. The [loop records](results/air-loops.jsonl)
and [final records](results/air-immediates.jsonl) use the same object and
library hashes as the baseline. Independent replay checked exact loop
counts, bindings, traffic and final memory before hardware submission.
The [Rust tests](../../crates/agx-codegen/tests/air_loops.rs) also cover
cancellation, zero trips, incomplete steps, wide products and fallback.

A separate [Instruments trace](results/air-immediates-gemm32-trace.csv)
for 32×32 GEMM matched the CLI at p50, p90 and p99 (14.167, 23.041
and 2,474.042 µs). Its median submit-to-start latency was 90.250 µs.
Trace samples are excluded from the comparison.

Rebuild the tables offline from the repository root.

```sh
for stage in loops immediates; do
  python3 -B benchmarks/cuda/air_metal.py --stage "$stage" \
    --summary "benchmarks/cuda/results/air-$stage.jsonl"
  python3 -B benchmarks/cuda/air_compile.py --stage "$stage" \
    --summary "benchmarks/cuda/results/air-$stage-builds.jsonl"
done
python3 -B -m unittest discover -s benchmarks/cuda -p test_air_metal.py
cargo test --offline -p agx-codegen --features o3-immediates --test air_loops
```

For new measurements, build the public Metal runner, AIR object and
library under `target/air/bench` and `target/air` as in the
[baseline procedure](air-metal.md#reproduction). Use `stage=loops`
and `out=target/air/loops` for the intermediate build.

```sh
stage=immediates
out=target/air/fast
cargo build --offline --release -p fabimacptx-cli --features "o3-$stage,live-iogpu" \
  --target-dir "$out" --bin fabimacptx --example compile_scaling
python3 -B benchmarks/cuda/air_metal.py --stage "$stage" --prepare
python3 -B benchmarks/cuda/air_compile.py --stage "$stage" --smoke > "$out/build-smoke.jsonl" &&
  python3 -B benchmarks/cuda/air_compile.py --stage "$stage" --measure > "$out/builds.jsonl"
```

Only run Direct IOGPU on the dedicated M1 Ultra after checking the
[four hardware gates](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop on any validation failure or GPU recovery. Use the same stage
argument with the [Instruments procedure](region-steps.md#reproduction).

```sh
export FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW=Mac13,2
python3 -B benchmarks/cuda/air_metal.py --stage "$stage" --smoke > "$out/smoke.jsonl" &&
  python3 -B benchmarks/cuda/air_metal.py --stage "$stage" --live > "$out/live.jsonl"
```
