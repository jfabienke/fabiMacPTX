# P2.1 MI350X vectorized KIR results

On 20 December 2026 UTC, native KIR copy reached **6.25 TB/s** at 1 GiB
per buffer. Four words per work item improved copy by **1.91×** and wrapping
accumulation by **1.22×** over scalar KIR. Both wide kernels came within
0.5% of the corresponding Clang control at that size.

## Effective bandwidth

All columns use the same GPU, HIP streams and HIP event timing. Speedup
divides scalar elapsed time by wide KIR elapsed time. The scalar and
Clang objects match the [previous baseline](../mi350x-throughput-2026-12-20/README.md)
by SHA-256. All six measurements per size come from this run.

| Per buffer | Kernel | Scalar KIR (TB/s) | Wide KIR (TB/s) | Clang uint4 (TB/s) | Speedup |
|---:|---|---:|---:|---:|---:|
| 64 MiB | Copy | 3.953 | 6.630 | 6.629 | 1.68× |
| 512 MiB | Copy | 3.357 | 6.228 | 6.155 | 1.85× |
| 1 GiB | Copy | 3.266 | 6.251 | 6.280 | 1.91× |
| 64 MiB | Accumulate | 5.549 | 6.822 | 6.796 | 1.23× |
| 512 MiB | Accumulate | 4.736 | 5.760 | 5.749 | 1.22× |
| 1 GiB | Accumulate | 4.668 | 5.671 | 5.673 | 1.22× |

At 1 GiB, copy fell from 657.48 to 343.56 µs per launch. Accumulation
fell from 690.13 to 567.97 µs. Effective bandwidth counts two buffer
lengths for copy and three for accumulation. Cache effects are included.
The two sweep orders and single device limit conclusions about small
differences between the wide implementations.

The Clang FP64 controls reached 59.60, 64.15 and 65.32 TFLOP/s with 4, 8
and 16 independent chains. KIR FP64 lowering remains future work.

## Validation and reproduction

- One Runpod MI350X, `gfx950:sramecc+:xnack-`, ROCm 7.1.1, 256 CUs,
  block size 128. All 42 trials passed. Each trial checks a single launch,
  then 30 warmups and 21 samples of ten launches. Input, output and guards
  are checked against host references. Rates use the mean of the forward
  and reverse per-launch median times.
- The [direct worker](../../direct/README.md) passed its separate KFD smoke
  test using the same wide copy and accumulation objects plus wide select.
  Ten data objects each ran three requests at ten launches per request.
  The worker rejected an unknown object and three incomplete wide launches.
  KFD and worker IPC timings are outside this comparison.
- Follow the [packaging and live instructions](../mi350x-throughput-2026-12-20/README.md#reproduce).
  The updated harness adds `copy_kir4` and `accumulate_kir4`. For the KFD
  check, run the direct bundle's gated `run.py --live` separately.
- [Raw report](results.json) SHA-256
  `7244e272b2717c2414b1f81971b3fb4d39abb2dad4c9b371f732a59f32ed4ec3`.
