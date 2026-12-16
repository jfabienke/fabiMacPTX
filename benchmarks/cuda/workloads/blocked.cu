// Four rows per thread reuse the B load. N is a multiple of 32 and a power of two.
extern "C" __global__ void gemm4(const float *x, const float *y, float *z, int n) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    unsigned col = i & (n - 1), base = 4 * (i - col);
    float p = 0, q = 0, r = 0, s = 0;
    #pragma unroll 1
    for (int k = 0; k < n; ++k) {
        float b = y[k * n + col];
        p = fmaf(x[base + k], b, p);
        q = fmaf(x[base + n + k], b, q);
        r = fmaf(x[base + 2*n + k], b, r);
        s = fmaf(x[base + 3*n + k], b, s);
    }
    z[base + col] = p;
    z[base + n + col] = q;
    z[base + 2*n + col] = r;
    z[base + 3*n + col] = s;
}
