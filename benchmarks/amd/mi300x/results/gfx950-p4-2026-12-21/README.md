# P4 CDNA4 FP16 and BF16 matrix schedules

**Offline validation passed. MI350X timing is pending.** The K32 schedules
are explicit options for cooperative GEMM. Automatic selection, CUDA tensor
instructions and the general PTX compiler retain their existing behavior.

## Matched measurements

Each step computes the same square product with 128 threads per block,
FP32 accumulation and 64 K values per loop. A tile is 16×16. Prefetch
uses two register banks. The single-bank variants reuse the source registers
and give up overlap between loads and arithmetic.

| Step | Tiles per wave | Banks | Code bytes | VGPRs | MFMA | Loads | Loop waits | Input MiB | Compile µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K16 control | 2×2 | 2 | 692 | 48 | 2,097,152 | 2,097,152 | 524,288 | 1,024 | 96 |
| K32 | 2×2 | 2 | 540 | 64 | 1,048,576 | 1,048,576 | 262,144 | 1,024 | 80 |
| K32 single | 2×2 | 1 | 540 | 48 | 1,048,576 | 1,048,576 | 262,144 | 1,024 | 82 |
| K32 larger tile | 4×4 | 2 | 1,420 | 144 | 1,048,576 | 524,288 | 65,536 | 512 | 178 |
| K32 larger tile single | 4×4 | 1 | 1,420 | 112 | 1,048,576 | 524,288 | 65,536 | 512 | 177.5 |

MFMA, global loads and loop waits count wave instructions for one 2048²
product, computed from LLVM disassembly, loop trips and grid size. Input
MiB counts requested bytes before caching. Actual HBM traffic, occupancy
and GPU time require hardware measurements. Both precisions produced the
same counts. No variant uses LDS or spills.

[All 30 measurements](measurements.csv) cover 512², 1024² and 2048².
Compile time is the median across six per-case medians on the development Mac.
Each case used one warm-up and 21 timed release compilations including
verification. Packing, file I/O and simulation were outside the timer.
Every repeat emitted identical bytes. All six control binaries matched the
pre-change sweep and the SHA-256 fingerprints in the previous MI350X
[panels run](../mi350x-p3-2026-12-20/panels.json). At 2048² those K16
objects previously delivered 228.76 TFLOP/s for FP16 and 228.27 for BF16.
The live harness remeasures these controls alongside K32.

The largest trade-off is parallelism. At 512² the 4×4 variant launches
only 32 workgroups versus 128 for 2×2. At 2048² the figures are 512 and
2,048. Evaluate each size separately before selecting a default.

## Correctness and limits

- The [CDNA4 ISA, section 7.1](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=60)
  describes the K32 source layout. Each lane loads eight adjacent 16-bit
  values in four VGPRs. The two-buffer ABI uses 128-bit loads and FP32 stores.
  Use `MatrixProgram::pack_inputs` and align the input to 16 bytes.
- Complete decoded products at N = 32, 64 and 128 were checked against
  independent references. Packaging executes the first two waves of each
  large binary, including the last K panel, and checks untouched output.
  These exact fixtures do not characterize internal MFMA rounding.
- The general CUDA Samples replay matched P3 byte for byte on both gfx942
  and gfx950, with 634 entries and 744 cases per target. Those cases give
  regression coverage for existing paths. They do not exercise K32.

## Reproduce

From the repository root with LLVM tools on PATH, run

```sh
cargo test --offline -p amd-codegen --test matrix
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
python3 -B benchmarks/amd/mi300x/matrix.py --package --p4
```

Extract `target/amd-p4/bundle.tar.xz` into an empty directory on a dedicated
MI350X host with HIP, rocBLAS and g++. From that directory run

```sh
python3 -B matrix.py --live
python3 -B matrix.py --report results.json
```

The harness checks the same fractional inputs and all output bytes against
a host product, input immutability and guards before and after timing.
It runs forward and reverse sweeps with three warm-ups and 15 HIP event
samples per case per sweep. Ratios divide K16 time by candidate time using
the mean of the two medians. Kernel timings exclude host packing and copies.
Keep K16 as the default until the hardware results justify a change.
