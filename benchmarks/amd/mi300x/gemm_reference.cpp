// SPDX-License-Identifier: MIT OR Apache-2.0
// Independent host row update. Small integers make every intermediate exact.
#include <cstddef>
#include <random>

extern "C" void reference(int n, double *packed, double *out) {
    std::mt19937 rng(350);
    for (int i = 0; i < 2 * n * n; ++i)
        packed[i] = static_cast<int>(rng() % 31) - 15;
    for (int i = 0; i < n; ++i) {
        double *row = out + i * n;
        for (int k = 0; k < n; ++k) {
            double a = packed[k * n + i];
            const double *b = packed + n * n + k * n;
            for (int j = 0; j < n; ++j)
                row[j] += a * b[j];
        }
    }
}

extern "C" void holdout(int n, double *packed, double *out) {
    std::mt19937 rng(8350);
    for (int i = 0; i < 2 * n * n; ++i)
        packed[i] = (static_cast<int>(rng() % 63) - 31) * 0.125;
    // Independent loop order from the original sweep.
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i) {
            double a = packed[k*n+i];
            for (int j = 0; j < n; ++j)
                out[i*n+j] += a * packed[n*n+k*n+j];
        }
}

// Inputs are small integers or multiples of 1/8, exactly
// representable in every input format. Narrow in a separate untimed step.
#include <cstdint>
#include <cstring>

extern "C" void narrow(int n, int kind, int group, const double *x, const double *c,
                       void *input, float *result) {
    for (int i=0; i<n*n; ++i) result[i] = static_cast<float>(c[i]);
    for (int i=0; i<2*n*n; ++i) {
        float v = static_cast<float>(x[i]);
        if (kind == 0) {
            static_cast<float *>(input)[i] = v;
        } else {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            uint16_t word = bits >> 16;
            if (kind == 1 && v != 0)
                word = (word & 0x8000) | (((bits >> 23 & 255) - 112) << 10) | ((bits >> 13) & 1023);
            int k = i / n;
            // Reference arrays are A[k,i], B[k,j]. Group 1 requests A[i,k], B[k,j].
            int dst = group == 1 ? (i < n*n ? (i%n)*n+k : i)
                                 : ((k/group)*n + i%n)*group + k%group;
            static_cast<uint16_t *>(input)[dst] = word;
        }
    }
}
