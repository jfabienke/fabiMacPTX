# AIR to G13 versus Apple Metal on the M1 Ultra

The [optimized follow-up](air-parity.md) uses the same inputs and Apple
controls. It adds bounded unrolling and launch specialization. The
measurements below describe the generic baseline.

On 16 December 2026, Apple's backend ran **1.95× faster** across 23 cases
using the same AIR input. Apple's runtime Metal source path ran **1.96×
faster**. Direct AIR won all four vector additions. Apple won the other
19 cases with either control.

All **20,907 timed dispatches** on the 48-core M1 Ultra matched the full
expected buffer contents and guards. The GPU recovery counter stayed at 1.
These results cover six imported kernels on Mac13,2, macOS build 26B131.
The [hand-optimized Native KIR results](cooperative.md) use different programs.

## GPU execution

Each ratio is the geometric mean of Apple GPU time divided by Direct AIR
GPU time. Every input size has equal weight in the overall figure.
A value above 1 means Direct AIR was faster.

| Workload | Cases | Direct wins vs library | Apple library / Direct | Apple source / Direct |
|---|---:|---:|---:|---:|
| Vector addition | 4 | 4 | 1.65× | 1.71× |
| Serial FMA | 4 | 0 | 0.21× | 0.21× |
| Four FMA chains | 4 | 0 | 0.49× | 0.46× |
| Row reduction | 3 | 0 | 0.55× | 0.55× |
| Batched reduction | 2 | 0 | 0.23× | 0.24× |
| Matrix multiply | 3 | 0 | 0.67× | 0.67× |
| Four-row matrix multiply | 3 | 0 | 0.45× | 0.45× |
| **Overall** | **23** | **4** | **0.513×** | **0.511×** |

The best Direct AIR result was vector addition at 262,144 elements,
23.875 µs against 60.750 µs for Apple's library. The largest deficit was
batched reduction at the same size, 192.625 µs against 26.084 µs.
The 1,024-element vector-add margin over the library was only 0.208 µs.
Treat small differences cautiously. The direct path won 13 of the 69
individual round comparisons against the library.

### Where to optimize first

1. **Specialize reduction shuffles.** The AIR reduction carries the XOR
   distance as a loop variable. Its two shuffle loop bodies each contain
   32 broadcasts in the [generic gather](../../crates/agx-codegen/src/regions/warp.rs).
   Unrolling the fixed sequences would expose immediate offsets to the
   existing butterfly lowering. Remeasure both reduction shapes.
2. **Reduce loop overhead.** The serial FMA loop spans 28 encoded
   instructions with one FMA. At 262,144 elements Direct AIR took
   341.417 µs against Apple's 55.125 µs. Test bounded unrolling and
   control-flow simplification while preserving the explicit FMA order.
3. **Check matrix addressing and register pressure.** The four-row kernel
   took 252.042 µs for a 128×128 matrix against Apple's 115.583 µs.
   Compare invariant address hoisting and indexed loads one step at a time.

The instruction counts describe the emitted G13 code. Isolating how much
time each pattern costs requires controlled changes and new hardware runs.

## How the GPU runs were checked

The [six kernels](workloads/scaling.metal) use 256 threads per group.
`batch_sum` reuses `row_sum` with one group per 256 inputs. All three paths
use the same grids, input values, buffer offsets, width argument and
independent FP32 reference. No path uses a function constant.

- **Direct AIR** imports [AIR text](workloads/scaling.ll) into KIR, compiles
  with release `o3-cooperative --g13 --O3 --fp strict --sb rr8` and submits
  through Direct IOGPU. This configuration uses generic G13 lowering.
- **Apple library** runs Apple's `metallib` on the same binary AIR object,
  then loads the library and creates a Metal pipeline. The binary object
  and text produced identical verified KIR. The measurements retain the
  hashes of the object and library.
- **Apple source** uses Metal's runtime source compiler with safe math on
  the original MSL. It creates a new pipeline before timing GPU work.

The [offline checker](air_metal.py) replayed the actual G13 instruction
bytes. It compared each case's bindings, memory traffic and full output
arena against the existing scaling references. It also checked the AIR
loops, including the warp-specific final reduction. The [pins](results/air-pins.json)
bind the shader, descriptor, uniforms, launch case and expected arena.
The direct runner requires the reviewed bytes and bindings before dispatch.

Each path ran one validation launch and 101 timed launches per round.
The three rounds rotate which path goes first and reverse case order in
round two. Each result is the median of three per-round medians. Ratios
above one favor Direct AIR. The [CSV](results/m1-ultra-air.csv) includes
p90 and p99 and the [raw records](results/m1-ultra-air.jsonl) preserve each
round. Direct IOGPU uses GPU completion timestamps. Metal uses command-buffer
GPU start and end times. These intervals include different fixed costs.
Compilation, CPU simulation, host submission and readback are outside
the GPU timers.

### Instruments cross-check

A separate Metal System Trace for the 32×32 AIR GEMM captured one validation
launch and [101 timed compute intervals](results/air-gemm32-trace.csv).
The Instruments and CLI medians were both 53.458 µs. Their p90s were
109.958 and 109.959 µs respectively, and both p99s were 757.458 µs.
The AIR trace check allows a 1 ns difference and retains the exported values.
Median submit-to-start latency was another 90.334 µs. Fragment work was
active at the start of 11 of the 12 intervals over 100 µs. This observation
does not establish causality. No trace samples enter the benchmark.

## Compilation

The [build experiment](air_compile.py) measures one request for a selected
entry in a six-entry module. Every size of a given entry emitted the same
shader, so we used the smallest fixture for each of the six entries.
Each path ran in its own process. Seven rounds rotate the path order and
alternate originals and fresh names. A fresh name changes the selected
export and leaves the arithmetic unchanged. Separate new names prevent one
Apple path from warming the other by name. System caches were left intact.

| Work per request | Direct AIR | Apple control | Apple time / Direct time |
|---|---:|---:|---:|
| Fresh export, binary AIR through offline preparation and pipeline build | 21.79 ms | 65.05 ms via metallib | 2.99× |
| Original export, same binary AIR workflow | 21.97 ms | 21.24 ms via metallib | 0.97× |
| Fresh MSL through the binary AIR workflow vs runtime Metal source | 56.60 ms | 65.64 ms | 1.16× |
| Fresh export, prepared text or library already in memory | 0.613 ms | 45.05 ms via metallib | 73.44× |
| Original export, first request in a process with prepared input | 0.622 ms | 1.189 ms via metallib | 1.91× |
| Identical original-name build request with the Rust cache enabled | 1.25 µs | 36.06 µs via metallib | 28.87× |

The first two rows include `llvm-dis` or `metallib`, each invoked once per
object, followed by one in-process build. The source row adds
`metal -c -fno-fast-math` to the direct path. These totals sum the measured
stages per request before taking medians. External command times include
launch and file I/O. For fresh exports the Apple frontend cost 34.72 ms and
`llvm-dis` cost 21.14 ms. Pre-disassembling once removes that repeated cost.
The Rust compiler does not compile MSL itself.

Prepared requests include Rust parsing, verification and code generation,
or Apple library loading, function lookup and pipeline creation. They
exclude input file reads, process startup, fixture preparation, device
acquisition and verification. Each process makes 23 requests. The repeat
statistic uses the middle 21. The Rust cache returned 22 hits after
one miss. Disabling it raised the original-name repeat to 332.30 µs.
Apple's runtime source API took 45.90 µs on an identical repeat. Holding
an existing executable or pipeline lets an application skip both build APIs.

Each Rust build matched the reviewed shader bytes and USC descriptor.
Both Metal paths dispatched and checked the first and last pipelines in
each session. The [build CSV](results/air-builds.csv) gives per-entry
medians in microseconds. [Raw build samples](results/air-builds.jsonl)
are in nanoseconds.

## Reproduction

Run from the repository root. The summaries and regression tests work offline.

```sh
cd benchmarks/cuda
python3 -B air_metal.py --summary results/m1-ultra-air.jsonl
python3 -B air_compile.py --summary results/air-builds.jsonl
python3 -B -m unittest test_air_metal
cd ../..
```

For new measurements use the M1 Ultra, Xcode with the Metal component,
`llvm-dis` on PATH and release Rust. This run used Apple metal 32023.864,
AIR 2.8 and LLVM 23.1.5. If the Metal tools are in a separate toolchain,
pass its `usr/bin` directory to `air_compile.py --toolchain` and invoke
`metal` and `metallib` from that directory in the following commands.

```sh
out=target/air/bench
mkdir -p "$out"
cargo build --offline --release -p fabimacptx-cli --features o3-cooperative,live-iogpu \
  --target-dir "$out"
cargo build --offline --release -p fabimacptx-cli --example compile_scaling \
  --features o3-cooperative --target-dir "$out"
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o "$out/metal"
xcrun -sdk macosx metal -fno-fast-math -c benchmarks/cuda/workloads/scaling.metal \
  -o target/air/scaling.air
xcrun -sdk macosx metallib target/air/scaling.air -o "$out/scaling.metallib"
python3 -B benchmarks/cuda/air_metal.py --prepare
python3 -B benchmarks/cuda/air_compile.py --smoke > "$out/compile-smoke.jsonl"
python3 -B benchmarks/cuda/air_compile.py --measure > "$out/compile.jsonl"
```

The preparation step replays all 23 shaders without submitting them.
Only the public Metal controls open a device during the build comparison.
Use the [dedicated-host gates](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only)
before the Direct IOGPU steps. A mismatched command stream may reset the GPU
or panic macOS. Stop on any failed validation or increase in recovery count.

```sh
export FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW=Mac13,2
python3 -B benchmarks/cuda/air_metal.py --smoke > "$out/smoke.jsonl" &&
  python3 -B benchmarks/cuda/air_metal.py --live > "$out/live.jsonl"
```

For a separate trace follow the [Instruments procedure](region-steps.md#reproduction)
with `region_trace.py --air live-record` and `region_trace.py --air extract`.
Keep the raw system trace local.
