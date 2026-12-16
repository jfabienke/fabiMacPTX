// Standalone CUDA Driver baseline. run.py supplies the same PTX and fixture as G13.
#include <cuda.h>
#include "reference.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver failure");
    }
}

struct Device {
    CUdevice device;
    CUcontext context;
    int driver = 0;
    char name[256] = {};

    Device() {
        check(cuInit(0));
        check(cuDeviceGet(&device, 0));
        check(cuDevicePrimaryCtxRetain(&context, device));
        check(cuCtxSetCurrent(context));
        check(cuDriverGetVersion(&driver));
        check(cuDeviceGetName(name, sizeof(name), device));
        for (char &ch : name)
            if (ch && (ch < 32 || ch == '"' || ch == '\\')) ch = '_';
    }
};

static int reference(int argc, char **argv) {
    Reference request(argc, argv, std::cin);
    Device gpu;
    int major = 0, minor = 0;
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu.device));
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu.device));
    CUmodule module;
    CUfunction kernel;
    check(cuModuleLoad(&module, argv[2]));
    check(cuModuleGetFunction(&kernel, module, argv[3]));
    CUdeviceptr base;
    check(cuMemAlloc(&base, request.arena.size()));
    check(cuMemcpyHtoD(base, request.arena.data(), request.arena.size()));
    // Use the driver's offsets and an explicit byte length. Never ask
    // cuLaunchKernel to walk a pointer array of unknown signature length.
    std::vector<uint8_t> params;
    for (size_t i = 0; i < request.args.size(); ++i) {
        const auto &arg = request.args[i];
        size_t offset = 0, width = 0;
        check(cuFuncGetParamInfo(kernel, i, &offset, &width));
        if (width != (arg.bytes ? sizeof(CUdeviceptr) : sizeof(uint32_t)))
            throw std::runtime_error("wrong reference parameter width");
        params.resize(offset + width);
        if (arg.bytes) {
            const CUdeviceptr ptr = base + arg.value;
            std::memcpy(params.data()+offset, &ptr, width);
        } else {
            const auto scalar = static_cast<uint32_t>(arg.value);
            std::memcpy(params.data()+offset, &scalar, width);
        }
    }
    size_t size = params.size();
    void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, params.data(),
                     CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    const auto &g = request.grid;
    const auto &b = request.block;
    check(cuLaunchKernel(kernel, g[0], g[1], g[2], b[0], b[1], b[2],
                         request.shared, nullptr, nullptr, extra));
    check(cuCtxSynchronize());
    check(cuMemcpyDtoH(request.arena.data(), base, request.arena.size()));
    check(cuMemFree(base));
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(gpu.device));
    const auto output = request.unpack();
    // One JSON header followed by raw buffers, in argument order.
    std::cout << R"({"dev":")" << gpu.name << R"(","driver":)" << gpu.driver
              << R"(,"sm":)" << major*10 + minor
              << R"(,"guards":true,"bytes":)" << output.size() << "}" << std::endl;
    std::cout.write(reinterpret_cast<const char *>(output.data()), output.size());
    return std::cout ? 0 : 1;
}

int main(int argc, char **argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "--reference") return reference(argc, argv);
    if (argc != 8) throw std::runtime_error("expected PTX entry lanes active iters a b");
    const int lanes = std::stoi(argv[3]), reps = std::stoi(argv[5]);
    int active = std::stoi(argv[4]);
    float a = std::stof(argv[6]), b = std::stof(argv[7]);
    if (lanes < 256 || lanes > 1048576 || lanes % 256 || active < 1 ||
        active > lanes || reps < 1 || reps > 128)
        throw std::runtime_error("invalid launch shape");

    std::vector<uint32_t> initial(3 * lanes + 4, 0x7fc00001);
    std::fill(initial.end() - 4, initial.end(), 0xdeadbeef);
    std::cin.read(reinterpret_cast<char *>(initial.data()), 8 * lanes);
    auto expected = initial, got = initial;
    std::cin.read(reinterpret_cast<char *>(expected.data() + 2 * lanes), 4 * lanes);
    if (!std::cin || std::cin.peek() != EOF) throw std::runtime_error("bad fixture length");

    Device gpu;
    const auto device = gpu.device;
    const auto driver = gpu.driver;
    const auto &name = gpu.name;

    CUmodule module;
    CUfunction kernel;
    const auto start = Clock::now();
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&kernel, module, argv[2]));
    const auto load = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start);
    CUdeviceptr x;
    const auto bytes = initial.size() * sizeof(uint32_t);
    check(cuMemAlloc(&x, bytes));
    CUdeviceptr y = x + 4 * lanes, z = y + 4 * lanes;
    // The sample's function signature consumes just the first four arguments.
    void *args[] = {&x, &y, &z, &active, &a, &b};
    CUevent begin, end;
    check(cuEventCreate(&begin, CU_EVENT_DEFAULT));
    check(cuEventCreate(&end, CU_EVENT_DEFAULT));
    std::vector<long long> ns;
    for (int i = 0; i <= reps; ++i) {
        check(cuMemcpyHtoD(x, initial.data(), bytes));
        check(cuEventRecord(begin, nullptr));
        check(cuLaunchKernel(kernel, lanes/256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        check(cuEventRecord(end, nullptr));
        check(cuEventSynchronize(end));
        float ms = 0;
        check(cuEventElapsedTime(&ms, begin, end));
        check(cuMemcpyDtoH(got.data(), x, bytes));
        if (got != expected) throw std::runtime_error("arena or guard mismatch");
        if (i) ns.push_back(static_cast<long long>(ms * 1e6 + 0.5));
    }
    check(cuEventDestroy(begin));
    check(cuEventDestroy(end));
    check(cuMemFree(x));
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(device));
    std::sort(ns.begin(), ns.end());
    std::cout << R"({"dev":")" << name << R"(","driver":)" << driver
              << R"(,"module_lookup_us":)" << load.count()
              << R"(,"ok":true,"guards":true,"mismatches":0,"iters":)" << reps
              << R"(,"min_ns":)" << ns.front() << R"(,"p50_ns":)" << ns[reps/2]
              << R"(,"p90_ns":)" << ns[9*reps/10] << R"(,"p99_ns":)" << ns[99*reps/100]
              << "}" << std::endl;
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
