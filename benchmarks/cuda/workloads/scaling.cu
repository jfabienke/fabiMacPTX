// Fixed 256-thread blocks. Launch exactly one thread per output except for sums.
#define KERNEL(name) extern "C" __global__ void name(const float *x, const float *y, float *z, int n)
#define INDEX (blockIdx.x * 256 + threadIdx.x)

KERNEL(fma_serial) {
    unsigned i = INDEX;
    float a = x[i], b = y[i], s = a;
    #pragma unroll
    for (int k = 0; k < 128; ++k)
        s = fmaf(a, b, s);
    z[i] = s;
}

KERNEL(fma_four) {
    unsigned i = INDEX;
    float a = x[i], b = y[i], p = a, q = b, r = -a, s = -b;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        p = fmaf(a, b, p);
        q = fmaf(a, a, q);
        r = fmaf(b, b, r);
        s = fmaf(-a, b, s);
    }
    z[i] = (p + q) + (r + s);
}

// One complete independent sum per block. n is the row width.
KERNEL(row_sum) {
    unsigned t = threadIdx.x;
    float s = 0;
    #pragma unroll 1
    for (int k = 0; k < n; k += 256)
        s += x[blockIdx.x * n + k + t];
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, i);
    __shared__ float partial[8];
    if ((t & 31) == 0) partial[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        s = partial[t & 7];
        #pragma unroll
        for (int i = 4; i; i >>= 1)
            s += __shfl_xor_sync(0xffffffff, s, i);
        if (!t) z[blockIdx.x] = s;
    }
}

// One complete row-major square C = A B per launch.
KERNEL(gemm) {
    unsigned i = INDEX;
    unsigned col = i & (n - 1), base = i - col;
    float s = 0;
    #pragma unroll 1
    for (int k = 0; k < n; ++k)
        s = fmaf(x[base + k], y[k * n + col], s);
    z[i] = s;
}
