#include <metal_stdlib>
using namespace metal;

// Same FP32 tree as row_sum for 256-element rows. One warp per row.
kernel void warp_rows(device const float *x [[buffer(0)]],
                      device float *z [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint base = (i >> 2) * 32 + (i & 3);
    float v[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) v[j] = 0.0f + x[base + 4*j];
    #pragma unroll
    for (uint half_width = 4; half_width; half_width >>= 1) {
        #pragma unroll
        for (uint j = 0; j < half_width; ++j) v[j] += v[j + half_width];
    }
    float s = v[0];
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    s += simd_shuffle_xor(s, 16);
    s += simd_shuffle_xor(s, 8);
    s += simd_shuffle_xor(s, 4);
    if ((i & 31) == 0) z[i >> 5] = s;
}
