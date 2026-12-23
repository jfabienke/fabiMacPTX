# MI350X memory throughput and FP64

One Runpod MI350X ran 15 configurations in forward and reverse order on
20 December 2026 UTC. All 30 trials passed. The [raw report](results.json)
contains individual HIP event times in nanoseconds per launch, device details,
and source and object SHA-256 digests.

## Effective bandwidth

The two KIR objects match the [P1 run](../mi350x-p1-2026-12-20/README.md)
byte for byte. All kernels used HIP streams with resident, disjoint buffers.
The [Clang controls](../../throughput.cl) process four adjacent words per
work item. Disassembly confirmed one 32-bit word per KIR memory instruction
and four per wide control instruction.

| Per buffer | Kernel | Native KIR (TB/s) | Clang uint4 (TB/s) | Control / KIR |
|---:|---|---:|---:|---:|
| 64 MiB | Copy | 4.001 | 6.610 | 1.65× |
| 512 MiB | Copy | 3.365 | 6.236 | 1.85× |
| 1 GiB | Copy | 3.267 | 6.275 | 1.92× |
| 64 MiB | Accumulate | 5.423 | 6.807 | 1.26× |
| 512 MiB | Accumulate | 4.733 | 5.750 | 1.21× |
| 1 GiB | Accumulate | 4.667 | 5.677 | 1.22× |

For each launch, copy counts one read and one write. Accumulation counts
two reads and one write for wrapping `y[i] += x[i]`. Divide those useful
bytes by elapsed seconds and 10¹². The result includes cache effects.
Hardware HBM traffic counters were unavailable. AMD rates the MI350X at
[8 TB/s peak](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html).

The wide control changes instruction width, indexing and work-item count
together. The observed gap motivates a native KIR vectorization experiment.
The timing method differs from P1's synchronized host wall measurements.

## FP64 vector arithmetic

These are Clang-compiled controls. Native KIR's AMD lowering currently
supports integer payloads. Each of 1,048,576 work items updates independent
FP64 accumulators with 1,024 fused multiply-adds each and stores their sum.
The counts include two FLOPs per FMA and exclude the final reduction.
Disassembly confirmed `v_fma_f64` loops unrolled eight times.

| Chains | Forward TFLOP/s | Reverse TFLOP/s | Combined TFLOP/s | Peak fraction |
|---:|---:|---:|---:|---:|
| 4 | 59.33 | 59.85 | 59.59 | 82.6% |
| 8 | 64.25 | 63.51 | 63.88 | 88.6% |
| 16 | 65.13 | 65.16 | 65.15 | 90.4% |

The denominator is AMD's [72.1 TFLOP/s FP64 vector peak](https://rocm.docs.amd.com/en/docs-7.2.4/how-to/rocm-for-ai/inference-optimization/workload.html).
This measures arithmetic throughput. DGEMM, matrix instructions and
end-to-end application performance require separate workloads.

## Reproduce

From the repository root with Rust, AMDGPU Clang, LLD and llvm-objdump
installed, run

```sh
python3 -B -m unittest discover -s benchmarks/amd/mi300x
python3 -B benchmarks/amd/mi300x/throughput.py --package
shasum -a 256 target/amd-throughput/throughput.tar.xz
```

Transfer the archive to a dedicated Linux MI350X with one visible GPU.
Verify its digest, extract it in a fresh directory, then run
`python3 -B throughput.py --live`. Save `results.json` before teardown.
The measured configuration used Clang 23.1.5, ROCm 7.1.1,
`gfx950:sramecc+:xnack-`, 256 CUs, wave64 and 128 threads per block.

The runner checks a single launch and the full warmup and timing sequence
against CPU references, including libm FMA, unchanged inputs and 256-byte
guards. Each trial warms up with 30 launches and records 21 batches of 10.
The combined rate divides work by the mean of the two per-launch median
times. Allocation, host transfers and correctness checks are outside timing.

Report SHA-256 `5fd4aaada8577961473957bc8d9ad842dd14b8a0159dce94c791238a642cd87a`.
