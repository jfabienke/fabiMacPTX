# P13 pointwise FP32 fusion

`AmdCompiler::compile_fused_f32_launch` composes verified pointwise stages
in order with KIR's `then_many`. The caller supplies the same disjoint
FP32 input X and mutable Y throughout. Only the final Y may be observed.
Each instruction retains its original rounding. The allocator reuses a
temporary tuple on its final read, including repeated operands, while
reserving X and Y. The existing single-kernel compiler remains available.

## Measurements

Each stage computes `y = fma(x, x + x*y, x)` with three FP32 operations.
The separate control compiles one stage once and dispatches it repeatedly.
The middle step fuses stages using the existing packed compiler. The
last step adds temporary reuse. All use 128 threads, four elements per
thread and 16-byte alignment.

| Stages | Strategy | Instructions per wave across launches | VGPRs | Requested MiB | Compile µs |
|---|---|---:|---:|---:|---:|
| 2 | Separate | 34 | 24 | 384 | 32.5 |
| 2 | Fused | 23 | 36 | 192 | 49.5 |
| 2 | Reuse | 23 | 16 | 192 | 50.8 |
| 4 | Separate | 68 | 24 | 768 | 32.3 |
| 4 | Fused | 35 | 60 | 192 | 71.4 |
| 4 | Reuse | 35 | 16 | 192 | 72.8 |

The table uses 16,777,216 elements. [First sweep](steps.csv) and
[packaged sweep](measurements.csv) also include 65,536. Compiler times
are medians of 21 warm release builds on Apple M1 Ultra. Requested bytes
count two reads and one write per element per launch before caching.
GPU times remain pending.

## Verification and reproduction

```sh
cargo test --release --offline -p kir-runtime --test amd_native fused_fp32
python3 -B benchmarks/amd/mi300x/fusion.py --package
```

Tests include a 36-stage chain with different operators, duplicate
operands and overlapping live ranges across scalar, wide and packed
schedules. Each sampled binary executes decoded FP32 inputs against a
host reference. The HIP suite uses exactly representable inputs for
repeated updates and verifies both separate and fused results.

On a dedicated MI350X HIP host, extract `target/amd-p13/bundle.tar.xz`.
Run `python3 -B fusion.py --live` followed by
`python3 -B fusion.py --report results.json`. HIP events cover entire
chains in both sweep directions. Host dispatch gaps can affect small
kernels. The separate timing includes every launch in the chain.
