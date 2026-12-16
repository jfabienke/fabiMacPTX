# FP32 vector addition on Apple G13 and NVIDIA GPUs

The M1 Ultra took **6.834 µs** to add 50,000 pairs of floats through
PTX → KIR → Direct IOGPU. This matches the operation and launch dimensions
of NVIDIA's CUDA Samples `vectorAdd` example. The public runs use different
builds, inputs and timing methods. The ratios below describe those runs only.

## Same launch dimensions

All rows use 196 blocks of 256 threads with 176 inactive lanes. Times exclude
host transfers. The last column divides the reported GPU time by 6.834 µs.
Values above 1 favor G13.

| Device | Measurement | GPU time | Time / G13 |
|---|---|---:|---:|
| [M1 Ultra, macOS](m1-ultra-vector-add-50000.jsonl) | Direct IOGPU, median of three p50s | 6.834 µs | 1.00× |
| [Jetson AGX Orin](https://forums.developer.nvidia.com/t/nsight-compute-for-jetson-orin/222987) | Linux, Nsight Compute, CUDA 11.4 | 17.63 µs | 2.58× |
| [Jetson Nano](https://forums.developer.nvidia.com/t/remote-profiling-jetson-nano-not-working-from-nvidia-visiual-profiler/82049) | Linux, nvprof, CUDA 10.0 | 38.657 µs | 5.66× |
| [Jetson TX2](https://forums.developer.nvidia.com/t/nvprof-incompatible-cuda-driver-version-on-tx2/58033) | Ubuntu, nvprof, CUDA 8.0 | 87.120 µs | 12.75× |

The [A100 SXM4 80 GB profile](https://github.com/ForceInjection/forceinjection.github.io/blob/main/02_gpu_programming/04_profiling/06_nsight_compute_cli.md)
reports 4,309 elapsed cycles at 1.12 GHz. Dividing gives **about 3.85 µs**
or a **1.78×** estimated advantage for the A100. The profiler reports just
0.23 waves per SM. This small launch leaves much of the GPU idle.
An [RTX 4060 Laptop profile](https://www.cnblogs.com/zhaoweiwei/p/19058528/NsightCompute)
reports 3.97 µs (1.72× faster than G13). The host OS is unconfirmed.

## Apple measurement

The [fixture generator](../run.py) used the pinned `vectorAddDrv` PTX
entry `VecAdd_kernel`, 50,176 lanes and a custom tail of 176. The default
tail of 11 would change the workload. The [guarded runner](../guarded.py)
used O3 and strict floating point. Each round timed 101 dispatches.
All three rounds passed with zero ULP error, intact guards and no recoveries.
The per-round medians were 6.791, 6.834 and 6.834 µs. Two rounds had p99
above 2 ms, so the median alone understates latency variability.

## Larger arrays

| Device | Elements as reported | Implementation | Effective bandwidth |
|---|---:|---|---:|
| [RTX 4090, RunPod](https://github.com/dagc-ai/ai-infra-learning) | 16M | Triton | 924 GB/s |
| [RTX 5090, Ubuntu x86-64](https://github.com/arpitsinghgautam/nano-triton/blob/main/docs/OVERVIEW.md) | 64M | Triton | 1,562 GB/s |
| [H100 80 GB](https://www.stanleyjacob.dev/classes/parallel-computing) | 268,435,456 | CUDA, one thread per element | 2,785.3 GB/s (1.157 ms) |

Only the RTX 5090 source explicitly identifies Ubuntu in this group.
Streaming bandwidth cannot predict the time for a 600,000-byte addition.
For a controlled comparison, use the [matched timing procedure](../README.md#matched-timings)
with identical PTX, case hashes and iteration counts. Its standard 18 cases
use different sizes from the 50,000-element sample. The pinned sample targets
`sm_89`. On A100, omit `--samples` on both hosts to compare the 16
`sm_80` pointwise cases.
