#include <metal_stdlib>
using namespace metal;

// Each SIMD group owns 32 adjacent columns and cooperatively fetches
// one or four contiguous rows of the left operand in tiles of depth 32.
template <uint Rows>
inline void product(device const float *x, device const float *y, device float *z,
                    uint width, uint i, uint lane) {
    uint col = i & (width - 1);
    uint base = Rows * (i - col);
    float sums[Rows] = {};
    for (uint k = 0; k < width; k += 32) {
        float left[Rows];
        #pragma unroll
        for (uint r = 0; r < Rows; ++r)
            left[r] = x[base + r * width + k + lane];
        #pragma unroll
        for (uint j = 0; j < 32; ++j) {
            float b = y[(k + j) * width + col];
            #pragma unroll
            for (uint r = 0; r < Rows; ++r)
                sums[r] = fma(simd_broadcast(left[r], ushort(j)), b, sums[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r)
        z[base + r * width + col] = sums[r];
}

#define TILE(name, rows) kernel void name(device const float *x [[buffer(0)]], \
    device const float *y [[buffer(1)]], device float *z [[buffer(2)]], \
    constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { product<rows>(x, y, z, n, i, lane); }

TILE(gemm, 1)
TILE(gemm4, 4)
