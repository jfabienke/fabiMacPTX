// Fixed ABI across the suite. Unused arguments let each backend use identical fixtures.
#define POINTWISE(NAME, EXPR)                                                \
extern "C" __global__ void NAME(const float *x, const float *y, float *z,     \
                                  int n, float a, float b) {                 \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                           \
    if (i < n) z[i] = (EXPR);                                                \
}

POINTWISE(copy_f32, x[i])
POINTWISE(scale, a * x[i])
POINTWISE(add, x[i] + y[i])
POINTWISE(triad, fmaf(a, y[i], x[i]))
POINTWISE(saxpy, fmaf(a, x[i], y[i]))
POINTWISE(axpby, fmaf(a, x[i], b * y[i]))
POINTWISE(square, x[i] * x[i])
POINTWISE(increment, x[i] + 1.0f)
