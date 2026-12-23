# PTX, AIR and Native KIR on the M1 Ultra

These measurements are the baseline for the [frontend optimization
follow-up](frontend-optimization.md). It covers the faster PTX parser,
shared verifier and the common G13 vector-add shader.

Native KIR was **1.034× faster than PTX** and **1.063× faster than AIR**
on median GPU execution time. For a first build from six-entry text
modules, KIR was **2.32× faster than PTX** and **1.06× faster than AIR**.
AIR had the lowest uncached repeat build time. All three paths ran on
Apple G13 through Direct IOGPU.

## Compilation

Times in µs. The first three rows contain the same six kernel entries.
The last row shows how much the comparison changes with the original
PTX packaging. The [per-case build table](results/frontend-build.csv)
uses `ptx6` for the six-entry module and `ptx` for the original files.

| Input | First build | Uncached repeat | Parse and lower | After parsing | Cache hit |
|---|---:|---:|---:|---:|---:|
| PTX, six entries | 1,775 | 1,297 | 874 | 295 | 2.77 |
| AIR, six entries | 809 | 485 | 202 | 243 | 2.87 |
| Native KIR, six entries | 765 | 496 | 193 | 236 | 3.36 |
| PTX, original files | 1,098 | 670 | 358 | 279 | 2.65 |

The two stage columns break down uncached repeats. The combined PTX
module took 4.53× as long to parse, lower and verify as the native KIR
text. The original PTX files have one or four entries. For example, the
standalone 1,172-byte VecAdd module built in 249 µs on first request.
The 18,631-byte PTX bundle took 1,293 µs for the same shader. AIR and
KIR used 22,671-byte and 30,806-byte modules respectively.

KIR led AIR on 15 of 23 uncached cases. AIR's eight FMA cases reversed
the aggregate result. For four FMA chains, the stage after parsing
took 307 µs for AIR and 602 µs for KIR. Cached calls still compare
source text, resolve bindings and return the compiled artifact. Retaining
an executable for dispatch avoids this request entirely.

## GPU execution

Native KIR led PTX on 16 of 23 case medians. It led AIR in 22 and
tied once. Ratios divide the other frontend's time by KIR time. Values
above 1× favor KIR. Times are geometric means of case medians in µs.

| Workload | Cases | PTX | AIR | KIR | KIR vs PTX | KIR vs AIR |
|---|---:|---:|---:|---:|---:|---:|
| Vector add | 4 | 10.54 | 12.34 | 10.61 | 0.99× | 1.16× |
| Serial FMA | 4 | 12.81 | 13.23 | 12.82 | 1.00× | 1.03× |
| Four FMA chains | 4 | 11.25 | 11.93 | 11.16 | 1.01× | 1.07× |
| Row sum | 3 | 13.69 | 12.62 | 12.13 | 1.13× | 1.04× |
| Batched sum | 2 | 12.39 | 12.57 | 12.39 | 1.00× | 1.01× |
| GEMM | 3 | 23.23 | 22.31 | 21.06 | 1.10× | 1.06× |
| Four-row GEMM | 3 | 45.36 | 45.12 | 43.88 | 1.03× | 1.03× |
| **Overall** | **23** | **15.52** | **15.96** | **15.01** | **1.034×** | **1.063×** |

KIR's lead across individual rounds ranged from 1.013–1.053× over PTX
and 1.055–1.070× over AIR. PTX was within 5% of KIR on 15 cases.
The [per-case results](results/frontend-gpu.csv) include p90 and p99.
Individual outliers reached milliseconds. Even medians varied for
four-row GEMM at width 64, where PTX ranged from 31.9 to 47.9 µs
against 42.2 to 42.6 µs for KIR. Treat small leads cautiously.

Two useful starting points for optimization are visible in the final G13 traces.

- **AIR vector addition** emits 57 instructions against 16 for PTX
  and KIR. At 1,048,576 elements, AIR took 29.17 µs against KIR's
  24.79 µs. Inspect address and bounds-check lowering first.
- **PTX row sum** at 32,768 elements emits 724 instructions against
  596 from AIR and 464 from KIR. It took 24.04 µs against 21.54 µs
  and 20.08 µs respectively. Inspect the expanded reduction body.

These are static instruction counts. They identify differences to
investigate but do not establish which instructions caused the gaps.

## What we compared

All three paths target the same 48-core AGXG13X on Mac13,2, macOS build
26B131. We measured them on 17 December 2026 using one release build
with `o3-immediates`, O3, strict FP32 and batch-slot-zero scoreboarding.
PTX and AIR lower to KIR. The [native module](workloads/scaling.kir)
comes from the [Rust builder](../../crates/kir/examples/native_scaling.rs).
The experiment starts with textual IR in memory. It excludes compiling
CUDA C++ or MSL, disassembling binary AIR and constructing KIR in Rust.

The six entries implement seven workload families. Single-row and batched
sums share one entry. All 23 cases use identical inputs, exact expected
outputs, 256-thread blocks and the same grid per case. The runs retain the
same work decomposition, including the shared-memory reduction. They omit
the separate warp, paired-load and tiled algorithms.

### GPU timing

The [runner](frontends.py) rotated the three frontends through all three
positions for each case. Each CLI invocation verified one dispatch before
101 timed repeats. The GPU clock covers one Direct IOGPU command. It
excludes compilation, host submission, resetting memory and verification.
This is a single-dispatch comparison. The [eight-dispatch benchmark](../metal/adapter-native.md)
requires a separate static proof for sharing X/Y across distinct Z outputs.
The original proof succeeded on 23 AIR, 19 native KIR and eight PTX
cases. It could not establish the bounds for KIR VecAdd or for PTX
outside the FMA families. All 69 passed the independent full-arena
checks used here. The [resident-buffer follow-up](frontend-access.md)
covers all 69 cases with the canonical build. The resident adapter
allowlist is unchanged.

Before submission, the independent G13 decoder checked the final bytes
against the interpreter, Tier-1 simulator and guarded fixture. All three
formats matched on memory traffic, loop counts and full output. The CLI
required the [reviewed shader and binding identities](results/frontend-pins.json).
Each repeat restored the original data and checked the complete result
and guards. The [raw GPU records](results/frontend-gpu.jsonl) cover 20,907
timed executions plus 207 qualification launches. A separate smoke run
covered all seven small cases. Recovery count stayed at 1 and the last
recovery timestamp stayed unchanged.

### Compiler timing

The [Rust timer](../../crates/kir-metal/examples/frontends.rs) uses
`Compiler::parse` followed by `compile_arena` with the exact launch layout.
The first stage includes lowering and verification. The second includes
binding, optimization, Tier-1 and silicon emission, metrics and uniform
packing. A caller holding a parsed KIR module skips the first stage.
The timer excludes file I/O, output checks, the optional split-buffer
proof and GPU work.

For a matched six-entry comparison the offline timer joins the NVCC
entry bodies under the VecAdd PTX header in the same order as AIR and KIR.
It also times each original PTX file. Live launches always use those
original files. The combined PTX, original PTX and GPU runner must agree
on shader bytes, descriptor, uniforms and relocations for each case.

Each of eight rotating rounds measures four variants. For each variant
and case, one fresh process makes 22 requests with the cache disabled.
A second starts with an empty cache and checks one miss followed by
21 identical hits in both caches. First build uses that miss. Uncached
and cached repeats exclude the first call in their respective processes.
The [raw build records](results/frontend-build.jsonl) retain both stage
durations. Total time is computed per request before taking medians.

All summaries use medians within each process, then medians across rounds
per case, then geometric means across equally weighted cases. Component
medians need not sum to the total.

## Reproduce

From the repository root, summarize the recorded measurements offline.

```sh
python3 -B benchmarks/cuda/frontends.py build benchmarks/cuda/results/frontend-build.jsonl
python3 -B benchmarks/cuda/frontends.py gpu benchmarks/cuda/results/frontend-gpu.jsonl
```

For new runs, use the [pinned CUDA Samples vectorAddDrv PTX](scaling.md#reproduction) in
`target/cuda-corpus`. The two other PTX modules, [AIR](workloads/scaling.ll)
and Native KIR are in `workloads/`. Use fresh output filenames.

```sh
d=target/frontend-comparison
cargo build --offline --release -p kir-metal --features live-iogpu \
  --example frontends --target-dir "$d"
cargo build --offline --release -p fabimacptx-cli \
  --features o3-immediates,live-iogpu --target-dir "$d"
python3 -B benchmarks/cuda/frontends.py prepare
python3 -B benchmarks/cuda/frontends.py build "$d/build.jsonl" --run --csv "$d/build.csv"
```

The following commands require the [live gates](../../README.md) on the
dedicated Mac. Check the smoke results and recovery counters before the full run.

```sh
python3 -B benchmarks/cuda/frontends.py smoke "$d/smoke.jsonl" --run
python3 -B benchmarks/cuda/frontends.py gpu "$d/gpu.jsonl" --run --csv "$d/gpu.csv"
```
