#include <metal_stdlib>
using namespace metal;

// Each lane still adds columns t, t+256, ... of one row, in that order.
kernel void row_sum(device const float2 *x [[buffer(0)]], device const float *y [[buffer(1)]],
                    device float *z [[buffer(2)]], constant uint &n [[buffer(3)]],
                    uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    bool odd = (t & 1) != 0;
    uint start = g*n + t + (odd ? 255 : 0);
    float s = 0;
    #pragma unroll
    for (uint k = 0; k < n; k += 512) {
        float2 pair = x[(start + k) >> 1];
        float other = simd_shuffle_xor(odd ? pair.x : pair.y, ushort(1));
        s += odd ? other : pair.x;
        s += odd ? pair.y : other;
    }
    for (ushort j = 16; j; j >>= 1)
        s += simd_shuffle_xor(s, j);
    threadgroup float partial[8];
    if ((t & 31) == 0) partial[t >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        s = partial[t & 7];
        for (ushort j = 4; j; j >>= 1)
            s += simd_shuffle_xor(s, j);
        if (!t) z[g] = s;
    }
}
