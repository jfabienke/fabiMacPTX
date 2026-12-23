// SPDX-License-Identifier: MIT OR Apache-2.0
// Clang controls for a single gfx950. Same two-pointer ABI as the KIR data kernels.
#ifdef CHAINS
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double word;
#else
typedef uint4 word;
#endif

__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void kir_main(__global const word *restrict x, __global word *restrict y) {
    uint i = __builtin_amdgcn_workgroup_id_x() * 128u + __builtin_amdgcn_workitem_id_x();
#ifdef CHAINS
    double a[CHAINS];
    double scale = x[i];
    #pragma unroll
    for (int j = 0; j < CHAINS; ++j) a[j] = j + 1;
    #pragma unroll 8
    for (int t = 0; t < STEPS; ++t) {
        #pragma unroll
        for (int j = 0; j < CHAINS; ++j)
            a[j] = __builtin_fma(a[j], scale, scale);
    }
    double sum = 0;
    #pragma unroll
    for (int j = 0; j < CHAINS; ++j) sum += a[j];
    y[i] = sum;
#elif defined(ACCUMULATE)
    y[i] += x[i];
#else
    y[i] = x[i];
#endif
}
