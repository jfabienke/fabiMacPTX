# MI350X cooperative matrix results

On 20 December 2026 native KIR met the 90% rocBLAS throughput target at
all three DGEMM sizes. We selected schedules using integer inputs, then
repeated the comparison twice with a different seed and fractional inputs.
Across four runs, all 414 trials passed. Each trial covers one implementation
and size in one sweep direction.

## Automatic DGEMM selection

A and B are packed once, C = A × B, alpha 1 and beta 0. Higher is better.
Ratios use the rocBLAS or P2 elapsed time divided by the native time **in
the same run**. P2 uses the fastest register tile from its original study.

| Square N | P2 TFLOP/s | P3 TFLOP/s | rocBLAS TFLOP/s | P3 vs P2 | P3 vs rocBLAS | Repeat vs rocBLAS |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3.775 | 14.339 | 11.185 | 3.80× | 1.282× | 1.149× |
| 1024 | 6.564 | 37.530 | 29.522 | 5.72× | 1.271× | 1.267× |
| 2048 | 19.761 | 58.554 | 57.832 | 2.96× | 1.012× | 0.995× |

The first six columns come from [holdout.json](holdout.json). The last
uses [panels.json](panels.json), with P3 at 12.662, 37.282 and 58.526
TFLOP/s respectively. Treat 2048² as parity. The small differences change
sign across allocations. No repeated trial was used to retune the selector.

## What changed at each step

1. **P3.1 — Shared memory.** Two waves publish an eight-deep panel of
   doubles with LDS reads, writes, counter waits and workgroup barriers.
   A 16×16 tile reached 15.53 TFLOP/s at 2048² in [sweep.json](sweep.json).
2. **P3.2 — Tiling.** Padding alone gave 15.96 TFLOP/s in that sweep.
   Four waves computing a 64×64 tile with 4×4 outputs per thread reached
   29.72 TFLOP/s in the final run. Staging four successive panels and
   overlapping reads raised this to **33.27 TFLOP/s** using vector FMA.
   The 30 TFLOP/s goal was met without matrix instructions.
3. **P3.3 — Native MFMA.** One FP64 instruction computes a 16×16×4
   product with a wave-distributed accumulator. A one-tile wave without
   prefetch measured 26.37 TFLOP/s at 2048² in the first sweep.
4. **P3.4 — Matrix tiling.** Four independent 16×16 accumulators per
   wave raised that figure to 55.49 TFLOP/s. The hybrid four-wave
   LDS/MFMA kernel reached 53.34 TFLOP/s in [burst.json](burst.json).
5. **P3.5 — Pipelining.** Alternating two input banks over eight K
   fragments with 64 threads per block reached 59.33 TFLOP/s at 2048².
   Staging eight fragments per bank improved the 1024² case from 24.01
   TFLOP/s in the first sweep to 38.79 TFLOP/s in the second.
6. **P3.6 — Selection.** At 512² the compiler chooses 128 threads and
   one 16×16 accumulator per wave. At 1024² it uses 64 threads and a 2×2
   array of accumulators. Both use eight-fragment bursts. At 2048² it
   uses 64 threads and a 4×4 array with single-fragment prefetch. All
   three automatic object hashes match the selected sweep binaries.
7. **P3.7 — Other precisions.** In the repeat at 2048² native FP32
   reached 100.41 TFLOP/s, FP16 reached 228.76 and BF16 reached 228.27.
   Each uses FP32 accumulation. The rocBLAS control measured DGEMM only.

## Measurement boundaries

Each allocation exposed one MI350X, gfx950, wave64, 256 CUs, ROCm 7.1.1
and rocBLAS 5.1.1.f322e9ab61. HIP loads Rust-generated HSACOs. The reference
calls column-major rocBLAS on the same buffers using the transpose identity.
We timed resident kernels with HIP events, three warmups and 15 individual
launches per direction. Divide 2N³ by the mean of the two median times.
Inputs, output and four 256-byte canaries are checked before and after timing.
Compilation, packing, uploads, downloads and CPU reference time are excluded.

The first two runs used seed 350 and integers in [−15,15]. Both validation
runs used seed 8350 and multiples of 1/8 in [−3.875,3.875]. These data keep
intermediate sums exact even in FP32. Every element was compared bitwise
with an independent host product. The simulator models lane placement and
mathematical reduction. Arbitrary rounding, NaN propagation and subnormal
behavior still need a separate conformance study. This experiment covers
square, packed matrices and three sizes on one GPU model.

## Reproduce

From the repository root with Rust, Python 3 and AMDGPU LLVM tools on PATH,
run one command per bundle. Each replaces `target/amd-matrix/bundle.tar.xz`.

```sh
python3 -B benchmarks/amd/mi300x/matrix.py --package
python3 -B benchmarks/amd/mi300x/matrix.py --package --holdout
python3 -B benchmarks/amd/mi300x/matrix.py --package --panels
```

Extract the desired bundle in a fresh directory on a dedicated Linux MI350X
with hipcc, g++, Python 3 and rocBLAS. Run `python3 -B matrix.py --live`
and save `results.json`. To inspect any saved report locally, run

```sh
python3 -B benchmarks/amd/mi300x/matrix.py --report \
  benchmarks/amd/mi300x/results/mi350x-p3-2026-12-20/holdout.json
```

The current default sweep includes the variants added during tuning.
The initial sweep predates register setup changes. The single-panel
baseline used different staging registers in the first holdout. All 108
current native benchmark binaries match a hardware-tested SHA-256 from
the burst sweep or final panel run.

| Report | Trials | Runpod pod, terminated |
|---|---:|---|
| [Initial sweep](sweep.json) | 108 | `rxk1d6jb61yq9g` |
| [Burst sweep](burst.json) | 180 | `0f7nqyelfcrfxu` |
| [Automatic selection](holdout.json) | 48 | `sixr047garn88k` |
| [Panel overlap and repeat](panels.json) | 78 | `a42fqywnz6np1e` |

Each pod used one MI350X at $5.49/hour. The report manifests preserve
the exact object hashes, compiler resource counts and launch dimensions.
