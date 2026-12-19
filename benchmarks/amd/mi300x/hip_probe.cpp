// SPDX-License-Identifier: MIT OR Apache-2.0
// Host-compiled ROCm HIP probe using the installed host's own <hip/hip_runtime.h> headers.
// Avoids brittle C struct/enum ABI assumptions across ROCm versions.
//
// Usage:
//   hip_probe device [DEVICE_ID]
//   hip_probe func <DEVICE_ID> <HSACO_PATH> <ENTRY_NAME>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void print_json_escaped(const char* s) {
    std::putchar('"');
    for (; s && *s; ++s) {
        unsigned char c = static_cast<unsigned char>(*s);
        if (c == '"' || c == '\\') {
            std::putchar('\\');
            std::putchar(static_cast<char>(c));
        } else if (c >= 0x20 && c < 0x7f) {
            std::putchar(static_cast<char>(c));
        } else {
            std::printf("\\u%04x", static_cast<unsigned>(c));
        }
    }
    std::putchar('"');
}

static int probe_device(int device_id) {
    hipError_t err = hipInit(0);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipInit failed: %d (%s)\n", static_cast<int>(err), hipGetErrorString(err));
        return 1;
    }
    int count = 0;
    err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipGetDeviceCount failed: %d (%s)\n", static_cast<int>(err), hipGetErrorString(err));
        return 1;
    }
    if (device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "device_id %d out of range (device_count=%d)\n", device_id, count);
        return 2;
    }
    err = hipSetDevice(device_id);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice failed: %d (%s)\n", static_cast<int>(err), hipGetErrorString(err));
        return 1;
    }

    int runtime_ver = 0;
    int driver_ver = 0;
    (void)hipRuntimeGetVersion(&runtime_ver);
    (void)hipDriverGetVersion(&driver_ver);

    hipDeviceProp_t prop{};
    err = hipGetDeviceProperties(&prop, device_id);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipGetDeviceProperties failed: %d (%s)\n", static_cast<int>(err), hipGetErrorString(err));
        return 1;
    }

    char pci[64] = {0};
    (void)hipDeviceGetPCIBusId(pci, sizeof(pci), device_id);

    std::printf("{\n");
    std::printf("  \"device_count\": %d,\n", count);
    std::printf("  \"device_id\": %d,\n", device_id);
    std::printf("  \"name\": "); print_json_escaped(prop.name); std::printf(",\n");
    std::printf("  \"gcn_arch_name\": "); print_json_escaped(prop.gcnArchName); std::printf(",\n");
    std::printf("  \"pci_bus_id\": "); print_json_escaped(pci); std::printf(",\n");
    std::printf("  \"warp_size\": %d,\n", prop.warpSize);
    std::printf("  \"max_threads_per_block\": %d,\n", prop.maxThreadsPerBlock);
    std::printf("  \"max_threads_dim\": [%d, %d, %d],\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    std::printf("  \"max_grid_size\": [%d, %d, %d],\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    std::printf("  \"shared_mem_per_block\": %zu,\n", prop.sharedMemPerBlock);
    std::printf("  \"regs_per_block\": %d,\n", prop.regsPerBlock);
    std::printf("  \"multi_processor_count\": %d,\n", prop.multiProcessorCount);
    std::printf("  \"total_global_mem\": %zu,\n", prop.totalGlobalMem);
    std::printf("  \"clock_rate_khz\": %d,\n", prop.clockRate);
    std::printf("  \"memory_clock_rate_khz\": %d,\n", prop.memoryClockRate);
    std::printf("  \"memory_bus_width_bits\": %d,\n", prop.memoryBusWidth);
    std::printf("  \"ecc_enabled\": %s,\n", prop.ECCEnabled ? "true" : "false");
    std::printf("  \"hip_runtime_version\": %d,\n", runtime_ver);
    std::printf("  \"hip_driver_version\": %d\n", driver_ver);
    std::printf("}\n");
    return 0;
}

static int probe_func(int device_id, const char* hsaco_path, const char* entry_name) {
    hipError_t err = hipInit(0);
    if (err != hipSuccess) return 1;
    err = hipSetDevice(device_id);
    if (err != hipSuccess) return 1;

    hipModule_t mod = nullptr;
    err = hipModuleLoad(&mod, hsaco_path);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipModuleLoad(%s) failed: %d (%s)\n", hsaco_path, static_cast<int>(err), hipGetErrorString(err));
        return 3;
    }

    hipFunction_t fn = nullptr;
    err = hipModuleGetFunction(&fn, mod, entry_name);
    if (err != hipSuccess) {
        (void)hipModuleUnload(mod);
        std::fprintf(stderr, "hipModuleGetFunction(%s) failed: %d (%s)\n", entry_name, static_cast<int>(err), hipGetErrorString(err));
        return 4;
    }

    int max_threads = 0;
    int shared_bytes = 0;
    int local_bytes = 0;
    int num_regs = 0;
    (void)hipFuncGetAttribute(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    (void)hipFuncGetAttribute(&shared_bytes, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    (void)hipFuncGetAttribute(&local_bytes, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    (void)hipFuncGetAttribute(&num_regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, fn);

    err = hipModuleUnload(mod);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipModuleUnload failed: %d (%s)\n", static_cast<int>(err), hipGetErrorString(err));
        return 5;
    }

    std::printf("{\n");
    std::printf("  \"hsaco\": "); print_json_escaped(hsaco_path); std::printf(",\n");
    std::printf("  \"entry\": "); print_json_escaped(entry_name); std::printf(",\n");
    std::printf("  \"max_threads_per_block\": %d,\n", max_threads);
    std::printf("  \"shared_size_bytes\": %d,\n", shared_bytes);
    std::printf("  \"local_size_bytes\": %d,\n", local_bytes);
    std::printf("  \"num_regs\": %d\n", num_regs);
    std::printf("}\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: hip_probe device [id] | hip_probe func <id> <hsaco> <entry>\n");
        return 2;
    }
    if (std::strcmp(argv[1], "device") == 0) {
        int id = (argc >= 3) ? std::atoi(argv[2]) : 0;
        return probe_device(id);
    }
    if (std::strcmp(argv[1], "func") == 0 && argc >= 5) {
        return probe_func(std::atoi(argv[2]), argv[3], argv[4]);
    }
    std::fprintf(stderr, "invalid arguments\n");
    return 2;
}
