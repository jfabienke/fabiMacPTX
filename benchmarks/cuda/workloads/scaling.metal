#include <metal_stdlib>
using namespace metal;

#define KERNEL(name) kernel void name(device const float *x [[buffer(0)]], \
    device const float *y [[buffer(1)]], device float *z [[buffer(2)]], \
    constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]], \
    uint t [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]])

KERNEL(VecAdd_kernel) {
    if (i < n) z[i] = x[i] + y[i];
}

KERNEL(fma_serial) {
    float a = x[i], b = y[i], s = a;
    #pragma unroll
    for (int k = 0; k < 128; ++k)
        s = fma(a, b, s);
    z[i] = s;
}

KERNEL(fma_four) {
    float a = x[i], b = y[i], p = a, q = b, r = -a, s = -b;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        p = fma(a, b, p);
        q = fma(a, a, q);
        r = fma(b, b, r);
        s = fma(-a, b, s);
    }
    z[i] = (p + q) + (r + s);
}

KERNEL(row_sum) {
    float s = 0;
    for (uint k = 0; k < n; k += 256)
        s += x[g*n + k + t];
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

KERNEL(gemm) {
    uint col = i & (n - 1), base = i - col;
    float s = 0;
    for (uint k = 0; k < n; ++k)
        s = fma(x[base+k], y[k*n+col], s);
    z[i] = s;
}

KERNEL(gemm4) {
    uint col = i & (n - 1), base = 4 * (i - col);
    float p = 0, q = 0, r = 0, s = 0;
    for (uint k = 0; k < n; ++k) {
        float b = y[k*n + col];
        p = fma(x[base+k], b, p);
        q = fma(x[base+n+k], b, q);
        r = fma(x[base+2*n+k], b, r);
        s = fma(x[base+3*n+k], b, s);
    }
    z[base+col] = p;
    z[base+n+col] = q;
    z[base+2*n+col] = r;
    z[base+3*n+col] = s;
}
