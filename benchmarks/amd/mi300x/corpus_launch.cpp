// SPDX-License-Identifier: MIT OR Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

// Prepare argument pointers before recording the first event. The Python
// controller only reads timestamps once the complete sequence has finished.
extern "C" int dispatch(hipFunction_t f, hipStream_t stream, unsigned count,
                        unsigned argc, const unsigned *geometry,
                        uint64_t *words, hipEvent_t *events) {
    if (!count || count > 128 || argc > 32) return hipErrorInvalidValue;
    void *args[128][32];
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < argc; ++j)
            args[i][j] = words + i * argc + j;
    auto rc = hipEventRecord(events[0], stream);
    for (unsigned i = 0; i < count && rc == hipSuccess; ++i) {
        rc = hipModuleLaunchKernel(f, geometry[2*i], 1, 1, geometry[2*i+1], 1, 1,
                                   0, stream, argc ? args[i] : nullptr, nullptr);
        if (rc != hipSuccess) return rc;
        rc = hipEventRecord(events[i+1], stream);
    }
    return rc;
}
