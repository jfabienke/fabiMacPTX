# FP32 scaling on the 48-core M1 Ultra

On 15 December 2026, Direct G13 had lower median GPU time on all 12
vector-add and FMA cases. Hand-written Metal had lower medians on all 11
reduction and matrix cases. All 13,938 timed dispatches passed full-arena
checks. The GPU recovery counter stayed at 1.

The [O3 follow-up](region-steps.md) measures indexed addressing, shorter
shuffle sequences and paired loads against fresh Direct G13 baselines on
the 11 reduction and matrix cases. It also examines tail latency in Instruments.
See the [optimized O3 versus Metal results](region-metal.md) for the new
paired timings on all 23 cases.

## Largest cases

| Work per launch | Direct G13 p50 | Metal p50 | Faster path | G13 effective rate |
|---|---:|---:|---:|---:|
| Add 1,048,565 pairs | 24.708 µs | 85.000 µs | G13 3.44× | 509.26 GB/s |
| 262,144 lanes × 128 dependent FMAs | 34.167 µs | 56.625 µs | G13 1.66× | 1.96 TFLOP/s |
| 262,144 lanes × four 32-FMA chains | 26.416 µs | 59.917 µs | G13 2.27× | 2.57 TFLOP/s |
| Sum 32,768 values to one result | 133.958 µs | 84.708 µs | Metal 1.58× | 0.98 GB/s |
| Sum 1,024 independent rows of 256 | 58.792 µs | 26.625 µs | Metal 2.21× | 17.91 GB/s |
| 128 × 128 matrix product, one output per thread | 158.791 µs | 111.750 µs | Metal 1.42× | 26.41 GFLOP/s |
| Same matrix product, four outputs per thread | 267.375 µs | 115.125 µs | Metal 2.32× | 15.69 GFLOP/s |

The [full table](results/m1-ultra-scaling.csv) includes p90 and p99 for
each size. In the [round data](results/m1-ultra-scaling.jsonl), the
`buf_gbs` field uses allocated buffer sizes. Use the table for logical
throughput. Latency varied substantially. At the largest add size G13's
median per-round p99 reached 1.836 ms versus 1.107 ms for Metal.

## What scaled

- **Vector addition.** Effective G13 throughput rose from 108.46 GB/s at
  65,525 active elements to 267.71 GB/s at 262,133 and 509.26 GB/s at
  1,048,565. The latter is about 64% of Apple's [800 GB/s memory bandwidth
  specification](https://support.apple.com/en-lamr/111900). Logical bytes
  alone cannot establish DRAM utilization.
- **Arithmetic.** At 262,144 lanes, four independent chains took 23% less
  G13 time than a single chain with the same FMA count. The faster probe
  reached roughly 16% of the [15.9 TFLOP/s FP32 estimate](https://www.gpu-monkey.com/en/benchmark-apple_m1_ultra_48_core_gpu-fp32).
  Each thread still transfers three floats. These dispatches include memory
  and scheduling costs.
- **Reductions.** Each 256-thread group uses shuffle exchanges, eight
  shared partial sums and a barrier. A single group sums the entire input
  in the scalar test. The loop verifier rejected 65,536 inputs at 255
  backedges, so this series stops at 32,768. The batch test exposes more
  parallelism and returns one sum per row. The next experiment should use
  a second dispatch to reduce those sums to one scalar and time both passes.
- **Matrix multiplication.** All outputs were checked at N = 32, 64 and
  128. At 128, reusing B across four rows cut replayed input loads from
  4,194,304 to 2,621,440 (37.5%) but increased G13 time by 68%.
  The variant launched 16 blocks instead of 64 and increased the compiler's
  reported register count from 36 to 42. The static integer instruction
  count rose from 148 to 333. These counts suggest testing cheaper address
  generation and more concurrent blocks before adopting this transformation.
  Both implementations are simple FP32 kernels. Neither uses a vendor GEMM
  library or Tensor Core instructions.

## Measurement protocol

The host was a 48-core M1 Ultra, Mac13,2, macOS build 26B131, AGXG13X.
The [CUDA source](workloads/scaling.cu) and [four-row kernel](workloads/blocked.cu)
used CUDA 13.1.80 NVCC in OrbStack, targeting `sm_80` with `-O3 --fmad=false`
and explicit fused operations. Vector addition used the pinned `sm_89`
CUDA Samples `vectorAddDrv` PTX. The Apple backend compiled PTX through
KIR with `--g13 --O3 --fp strict`. The [Metal control](workloads/scaling.metal)
used safe math and the same algorithms, dimensions, inputs and guarded memory
layout. No NVIDIA GPU was timed in this run.

Each pair used one verification dispatch followed by 101 timed launches on each
path, across three rounds. The second round reversed the case order. Each case
alternated its starting backend between rounds. Every replay restored the inputs
and checked all output bytes, inputs and guard regions. The benchmark excludes
compilation, CPU validation, input reset and readback. Direct IOGPU uses GPU
completion timestamps and Metal uses command-buffer GPU start and end times.
These measure the two execution paths and can include different fixed costs.

Each reported percentile is the median of the three per-round percentiles.
Speedups use the two median p50 times. Effective bandwidth counts logical
reads and writes, including only active vector lanes and excluding the unused
second input of the reduction. Matrix rates count 2N³ operations. The FMA
probes count 256 and 259 operations per lane, respectively. Their formulas
differ, so the comparison shows the cost of the two instruction patterns.
The largest vector case moves about 12 MiB per launch and may benefit from
cache reuse. A sustained DRAM bandwidth test would need larger working sets.

## Reproduction

Run from the repository root with the [pinned sample corpus](README.md)
in `target/cuda-corpus`. The offline pass runs the interpreter, simulator and
independent silicon replay. It records exact shader bytes, bindings, input and
expected arena hashes in `target/g13-scale`. The aggregate digest must match
the [reviewed evidence](results/scaling-pins.json) before hardware use.

```sh
cargo build --release -p fabimacptx-cli
python3 -B benchmarks/cuda/scaling.py
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_scaling.py'
```

On the dedicated M1 Ultra only, follow the [four hardware opt-ins](../../README.md)
and set both required environment variables. Direct IOGPU can reset the GPU
or panic macOS. Run the small checks first and stop on any failure.

```sh
cargo build --release -p fabimacptx-cli --features live-iogpu
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/g13-scale/metal
python3 -B benchmarks/cuda/scaling.py --live --smoke
python3 -B benchmarks/cuda/scaling.py --live > target/g13-scale/live.jsonl
```

Regenerate the table from the saved results without GPU access.

```sh
python3 -B benchmarks/cuda/scaling_summary.py \
  benchmarks/cuda/results/m1-ultra-scaling.jsonl benchmarks/cuda/results/scaling-pins.json
```
