# AMD08 MI350X hardware qualification

On 19 December 2026 UTC, one Runpod MI350X passed [114 preflight cases](preflight.json).
The [full run](full.json) repeated those cases and added 60 timed configurations.
All 174 passed with intact guards and inputs, no cleanup errors and no skips.
All 18 objects passed five load/unload cycles each. This covers minimal exit,
`u32` copy and four wrapping subgroup sums on this device and software stack.

## GPU time at 16,777,216 elements

Median microseconds per launch. Ratios divide reference time by native time,
so values above 1 favor native KIR.

| Kernel | Native KIR | Clang + LLD | HIP C++ | Clang / native | HIP / native |
|---|---:|---:|---:|---:|---:|
| Copy | 33.622 | 33.210 | 33.366 | 0.99× | 0.99× |
| Logical32 ReadLane | 46.745 | 43.279 | 183.894 | 0.93× | 3.93× |
| Logical32 Butterfly | 35.630 | 35.552 | 37.192 | 1.00× | 1.04× |
| Native64 ReadLane | 46.062 | 46.383 | 184.754 | 1.01× | 4.01× |
| Native64 Butterfly | 35.532 | 36.240 | 38.217 | 1.02× | 1.08× |

Butterfly was the fastest native schedule at both widths, beating native
ReadLane by 1.31× and 1.30× respectively. The large ReadLane ratios apply
only to the HIP reference's explicit shuffle loops. Clang beat native KIR
on copy and logical32 ReadLane.

The harness measured 21 HIP event batches after 10 warmups. Each batch
ran 100 launches at 256 and 16,384 elements or 20 launches at 1,048,576
and 16,777,216 elements. Buffers were reused. Host enqueue gaps can affect
short kernels. Small differences in this single run may be noise.
Compilation and host transfers were outside the timed interval.

## Reproduction and scope

Follow the [MI350X runbook](../../README.md#mi350x) with `--target gfx950`
and `--block-x 128`. The two successful stages took about 32 and 57 seconds
including setup on the running host.

- Runpod listed the GPU as MI350X. HIP reported the generic name AMD Radeon
  Graphics, `gfx950:sramecc+:xnack-`, wave64, 256 CUs and 163,840 bytes
  of shared memory per block.
- The host used `rocm/dev-ubuntu-24.04:7.1.1-complete` with AMDGPU driver
  `7.1.3.31500000`. HIP references were compiled on the host. Clang 23.1.5
  and LLD built the controls locally.
- The [bundle manifest](bundle_manifest.json) records base revision
  `3e66b50` plus file hashes. The port was in the working tree at test time.
  The uploaded archive had SHA-256
  `f439a2596dcf5ad926317a72e72088d7a2b48592989564d7a8f176199ec734b2`.
  Both reports record each loaded object's SHA-256.

Two loader issues surfaced before the passing runs. This hipcc emitted a
Clang offload bundle, so the harness extracts and verifies its single AMDGPU
image. ROCm also rejected native objects missing static ELF symbol and string
tables. Stripping the Clang control reproduced the loader error. The writer
now emits both tables and the verifier checks them against the dynamic tables.
