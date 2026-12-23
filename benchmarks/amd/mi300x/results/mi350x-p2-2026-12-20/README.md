# MI350X P2.2–P2.5 hardware results

On 20 December 2026 one MI350X passed 76 trials across 31 native KIR
programs, three Clang controls and four rocBLAS calls, in forward and
reverse order. The [raw report](results.json) contains the launch shapes,
code hashes, resource counts and every timing sample. Its SHA-256 is
`622f14e93f86b92bc1d900f940165dd35b2c1876ef9640f177f976e475328c58`.

## P2.2 and P2.3 — FP64 instructions and scheduling

Each of 1,048,576 work items runs 1,024 fused updates per accumulator and
sums the accumulators in order. Rates count two FLOPs per update, excluding
initialization and final addition. All native variants had zero spills.

| Chains | Unroll | Schedule | VGPRs | KIR TFLOP/s | Clang TFLOP/s |
|---:|---:|---|---:|---:|---:|
| 4 | 8 | Serial within unroll | 16 | 57.84 | — |
| 4 | 8 | Interleaved | 16 | 57.64 | 57.53 |
| 8 | 8 | Interleaved | 24 | 61.78 | 61.99 |
| 16 | 1 | Interleaved | 40 | 63.63 | — |
| 16 | 4 | Interleaved | 40 | 64.65 | — |
| 16 | 8 | Interleaved | 40 | 64.67 | 64.76 |
| 16 | 16 | Interleaved | 40 | 65.58 | — |
| 24 | 8 | Interleaved | 56 | 64.83 | — |
| 32 | 8 | Interleaved | 72 | 68.74 | — |

The 60 and 65 TFLOP/s goals were both met. At matched chain counts and
unroll, native throughput was within 0.4% of Clang. The 32-chain peak has
no matched Clang control. More chains change the amount of work and the
result. The compiler preserves the requested count. Interleaving alone
gave no clear benefit at four chains.

## P2.4 and P2.5 — Cache reuse, software pipelining and DGEMM

All rates below are TFLOP/s using 2N³. One work item computes a square
register tile. Consecutive lanes cover adjacent output column tiles,
reusing the same A entries. The pipelined schedules alternate two banks
of input registers and prefetch within groups of four K slices. The 8×8
pipeline uses 200 VGPRs versus 168 for the plain 8×8 schedule.

| N | 1×1 | 2×2 | 4×4 | 4×4 pipelined | 8×8 | 8×8 pipelined | rocBLAS | rocBLAS / best KIR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2.04 | **3.79** | 2.89 | 3.48 | 1.54 | 2.18 | 11.19 | 2.96× |
| 1024 | 1.88 | **6.55** | 5.71 | 6.22 | 4.00 | 5.06 | 29.50 | 4.51× |
| 2048 | 2.12 | 7.13 | 17.41 | 17.25 | 15.93 | **19.73** | 60.28 | 3.06× |

At 2048², tiling and prefetch reduced 8,106.42 µs to 870.95 µs, a 9.31×
speedup. Prefetch alone improved the 8×8 tile by 1.24×. Larger tiles leave
less parallelism on smaller grids. KIR uses vector FMA and global loads.
Shared workgroup tiles and matrix instructions remain future work.

Both implementations compute C = AB with alpha 1 and beta 0. The input
packs column-major A then row-major B. Output is row-major C. rocBLAS
computes the transposed result with the same buffers. Packing, allocation,
compilation and transfer time are excluded. The host checks every output
with small integer operands and exact intermediate sums.

## Scientific kernels

For 8,388,608 doubles per vector, native DAXPY took 29.01 µs versus
31.10 µs for rocBLAS, a 1.07× speedup. Its effective bandwidth was
6.94 TB/s counting two reads and one write. One heat-equation step took
23.04 µs at 1.46 TFLOP/s, including the two halo reads. FP64 in-place
addition and multiplication took 28.96 and 29.08 µs respectively.
These working sets can benefit from cache. See [P2.1](../mi350x-p21-2026-12-20/README.md)
for larger memory transfers.

## Method and reproduction

- Runpod MI350X, 256 CUs, wave64, `gfx950:sramecc+:xnack-`, ROCm 7.1.1,
  rocBLAS 5.1.1.f322e9ab61 and Clang 23.1.5. HIP reported a generic
  device name. The harness checked architecture, wave width and CU count.
- Native and Clang HSACOs use 128 threads per block. The host checks
  input immutability, complete outputs and four 256-byte canaries after
  one launch and again after timing. Each sweep uses three warmup batches
  and 15 HIP-event samples. Batches contain one DGEMM or ten vector launches.
  Rates use the arithmetic mean of the two per-launch medians. One device
  and two sweeps give limited evidence for small differences.
- From the repository root run `python3 -B benchmarks/amd/mi300x/fp64.py --package`.
  Extract `target/amd-fp64/bundle.tar.xz` into an empty directory on
  a dedicated Linux MI350X with hipcc, g++, Python 3 and rocBLAS.
  Run `python3 -B fp64.py --live` there and retain `results.json`.
  The manifest's `compile_us` records single local release builds of individual
  kernels. These are diagnostic samples, unsuitable for compiler rankings.

## Separate Linux CUDA smoke test

After timing, the unchanged fabiGPU C example `cuda_ptx_saxpy_c.c`
compiled on Linux against AMDA's `libcuda.so.1` and loaded embedded PTX.
With `AMDA_BACKEND=kfd` and the HIP device matched to the KFD render node,
all 32 outputs matched the host reference. See the [log excerpt](cuda.log.txt).
The program hardcodes a macOS dylib name in its success message.
The [script](../../cuda_smoke.sh) shows the Linux link command.

To reproduce, start with a fresh unpacked FP64 bundle and Rust 1.100.0,
Cargo, a C compiler and curl. Copy `cuda_smoke.sh`, `direct/run.py` as
`direct_probe.py`, and the sibling project's
`crates/agx-cuda-shim/examples/cuda_ptx_saxpy_c.c` into it. Run
`bash cuda_smoke.sh` with network access to the pinned AMDA source.
The script checks both source digests and builds AMDA offline. This tests
AMDA's CUDA driver and PTX compiler. KIR generated the separate native
FP64 objects. Prebuilt NVIDIA executables, SASS and other CUDA programs
were outside this test.
