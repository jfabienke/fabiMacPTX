# P8 packed FP32 arithmetic on gfx950

The explicit Rust pointwise API compiles verified KIR over two disjoint
FP32 buffers. Scalar assigns one element to a work item. Wide and packed
both assign four and use identical 128-bit memory operations. Packed
uses two adjacent VGPRs per source and destination. KIR add, multiply and
explicit FMA map independently. No multiply-add contraction is introduced.

## Measurements

[Build steps](steps.csv) record 16 scalar and wide controls, then all
24 cases with packing enabled. The controls stayed byte-identical.
[Final sweep](measurements.csv) covers 65,536 and 16,777,216 elements
with 128 threads per group. LLVM checks instruction counts for each HSACO.
The table compares wide and packed for the larger input.

| Operation | Instructions | Code bytes | VGPRs | Compile µs | Total wave instructions |
|---|---:|---:|---:|---:|---:|
| Add | 15 → 13 | 76 → 76 | 16 | 29.29 → 28.33 | 983,040 → 851,968 |
| Multiply | 15 → 13 | 76 → 76 | 16 | 29.33 → 27.83 | 983,040 → 851,968 |
| FMA | 15 → 13 | 92 → 76 | 16 | 29.00 → 28.58 | 983,040 → 851,968 |
| 12 FMAs | 59 → 35 | 444 → 252 | 60 | 63.38 → 46.75 | 3,866,624 → 2,293,760 |

Compile times are Apple M1 Ultra medians over 21 release compiles after
warm-up. Each arithmetic operation issues half as many wave instructions.
Memory traffic stays fixed. The static savings may have little impact on
bandwidth-bound cases. Physical timing and exceptional FP values remain
unqualified. Automatic selection and the general PTX path stay unchanged.

## Reproduction

Run these commands at the repository root.

```sh
cargo test --offline -p amd-isa -p kir-runtime
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
python3 -B benchmarks/amd/mi300x/packed.py --package
```

The example decodes and executes 1,024 elements per binary and compares
raw FP32 results with a host calculation. The runtime test also checks
a mixed expression, distinct adjacent elements, missing waits, invalid
geometry and unsupported targets.

Extract `target/amd-p8/bundle.tar.xz` on a dedicated MI350X host with HIP,
rocBLAS and g++. Run `python3 -B packed.py --live` and then
`python3 -B packed.py --report results.json`. Both sweeps use three
warm-up batches and 15 HIP event samples of ten launches per case.
Repeated updates use exact integer-valued inputs to check the in/out
buffer before and after timing. Compare packed to wide to isolate ALU
selection and wide to scalar to isolate vectorized memory access.
