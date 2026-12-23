# P12 small-format matrix products

The structured Rust compiler targets gfx950 with one full wave per 16×16
output tile. Inputs share one format. INT8 uses signed products and an
INT32 accumulator. FP8 E4M3, FP6 E2M3 and FP4 E2M1 use FP32 accumulators
and unit scales. See AMD's [matrix layout and format selectors](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=58).
Mixed formats, explicit block scaling, quantization and automatic PTX
selection remain outside this API.

## Measurements

At N = 2048, the matched FP16 K32 control and all candidates compute
the same dense product. The table counts wave instructions and requested
input bytes before caching, excluding the common 16 MiB output. The first
build reserved maximum-width operands. The second sizes VGPR tuples
according to format. FP6 uses three 8-byte loads per operand to preserve
alignment in its dense 24-byte layout.

| Input | Wave MFMA | Wave loads | Input MiB | VGPRs before → after | Pack ms |
|---|---:|---:|---:|---:|---:|
| FP16 | 1,048,576 | 2,097,152 | 2,048 | 28 → 28 | 5.33 |
| INT8 | 524,288 | 1,048,576 | 1,024 | 36 → 28 | 7.63 |
| FP8 | 262,144 | 1,048,576 | 1,024 | 36 → 36 | 9.56 |
| FP6 | 262,144 | 1,572,864 | 768 | 36 → 32 | 10.65 |
| FP4 | 262,144 | 524,288 | 512 | 36 → 28 | 10.19 |

[Initial builds](steps.csv) and [final builds](measurements.csv)
include N = 512, 1024 and 2048. Times on Apple M1 Ultra are medians
of 21 warm release compiles including artifact cloning and five warm
input packs producing bytes. CPU packing can dominate short runs.
Device performance and silicon rounding behavior remain unverified.

## Verification

```sh
cargo test --release --offline -p amd-codegen --test lowp
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
python3 -B benchmarks/amd/mi300x/lowp.py --package
```

Decoded tests cover dense signed matrices, fractional values, a second
K128 iteration and FP8 half-fragment ordering. They use exactly
representable products. The simulator models arithmetic with sequential
FP32 fused operations. Bit agreement for arbitrary floating inputs is
unproven. The LLVM comparison checks instruction bytes only.

Extract `target/amd-p12/bundle.tar.xz` on a dedicated MI350X HIP host.
Run `python3 -B lowp.py --live` and `python3 -B lowp.py --report results.json`.
Each object runs a permutation matrix times a signed dense matrix.
The host checks all outputs, guards and input immutability before
and after timing. The report uses INT8 TOP/s and floating TFLOP/s.
Ratios compare elapsed time against the one-wave FP16 control at the
same N. Packing and transfers are excluded.
