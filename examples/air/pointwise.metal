#include <metal_stdlib>
using namespace metal;

kernel void vec_add(device const float *x [[buffer(0)]],
                    device const float *y [[buffer(1)]],
                    device float *z [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    z[i] = x[i] + y[i];
}

kernel void saxpy(device const float *x [[buffer(0)]],
                  device float *y [[buffer(1)]],
                  constant float &a [[buffer(2)]],
                  constant uint &n [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = fma(a, x[i], y[i]);
}
