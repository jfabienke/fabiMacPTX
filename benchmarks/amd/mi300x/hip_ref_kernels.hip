// SPDX-License-Identifier: MIT OR Apache-2.0
// Independently written HIP C++ reference kernels for AMD08 MI300X (gfx942) qualification.
//
// Compiled on the MI300X host into one HSACO code object per kernel using:
//   hipcc --genco --offload-arch=gfx942:sramecc+ -O2 -DKERNEL_<KIND>=1 -DBLOCK_X=128 \
//     hip_ref_kernels.hip -o hip_ref/<kind>_gfx942.hsaco
//
// Uses standard HIP lane shuffle primitives (__shfl_xor / __shfl) rather than our native Rust
// backend or OpenCL builtins, providing an independent third hardware reference alongside the
// host CPU oracle and Clang+LLD OpenCL C controls.

#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef BLOCK_X
#define BLOCK_X 128
#endif

#if defined(KERNEL_EXIT)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main() {}
#endif

#if defined(KERNEL_COPY)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ y) {
    uint32_t i = blockIdx.x * static_cast<uint32_t>(BLOCK_X) + threadIdx.x;
    y[i] = x[i];
}
#endif

#if defined(KERNEL_SUM_L32_READLANE)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ y) {
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * static_cast<uint32_t>(BLOCK_X) + tid;
    uint32_t v = x[i];
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    #pragma unroll
    for (int lane = 0; lane < 32; ++lane) {
        lo += __shfl(v, lane, 64);
    }
    #pragma unroll
    for (int lane = 32; lane < 64; ++lane) {
        hi += __shfl(v, lane, 64);
    }
    y[i] = (tid & 32u) ? hi : lo;
}
#endif

#if defined(KERNEL_SUM_L32_BUTTERFLY)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ y) {
    uint32_t i = blockIdx.x * static_cast<uint32_t>(BLOCK_X) + threadIdx.x;
    uint32_t v = x[i];
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    y[i] = v;
}
#endif

#if defined(KERNEL_SUM_N64_READLANE)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ y) {
    uint32_t i = blockIdx.x * static_cast<uint32_t>(BLOCK_X) + threadIdx.x;
    uint32_t v = x[i];
    uint32_t acc = 0u;
    #pragma unroll
    for (int lane = 0; lane < 64; ++lane) {
        acc += __shfl(v, lane, 64);
    }
    y[i] = acc;
}
#endif

#if defined(KERNEL_SUM_N64_BUTTERFLY)
extern "C" __global__ __launch_bounds__(BLOCK_X, 1) void kir_main(
    const uint32_t* __restrict__ x,
    uint32_t* __restrict__ y) {
    uint32_t i = blockIdx.x * static_cast<uint32_t>(BLOCK_X) + threadIdx.x;
    uint32_t v = x[i];
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    uint32_t lo = __shfl(v, 0, 64);
    uint32_t hi = __shfl(v, 32, 64);
    y[i] = lo + hi;
}
#endif
