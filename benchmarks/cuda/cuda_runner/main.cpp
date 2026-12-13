// Standalone CUDA Driver baseline. run.py supplies the same PTX and fixture as G13.
#include <cuda.h>
#include <algorithm>
#include <chrono>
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

int main(int argc, char **argv) try {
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

    check(cuInit(0));
    CUdevice device;
    CUcontext context;
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    int driver = 0;
    char name[256] = {};
    check(cuDriverGetVersion(&driver));
    check(cuDeviceGetName(name, sizeof(name), device));
    for (char &ch : name)
        if (ch && (ch < 32 || ch == '"' || ch == '\\')) ch = '_';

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
