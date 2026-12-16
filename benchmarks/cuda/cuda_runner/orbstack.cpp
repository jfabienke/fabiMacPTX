// SPDX-License-Identifier: MIT OR Apache-2.0
// Guest-side correctness checks for fabiGPU's pointer-array Driver API.
#include <cuda.h>
#include "reference.hpp"
#include <iostream>
#include <string>

static void check(const char *stage, CUresult status) {
    if (status != CUDA_SUCCESS)
        throw std::runtime_error(std::string(stage) + " " + std::to_string(status));
}

int main(int argc, char **argv) try {
    if (argc < 4) throw std::runtime_error("missing module size");
    const auto size = Reference::number(argv[2]);
    if (!size || size > (4u << 20)) throw std::runtime_error("invalid PTX size");
    std::string source(size, '\0');
    if (!std::cin.read(source.data(), size) || source.find('\0') != std::string::npos)
        throw std::runtime_error("invalid PTX payload");
    Reference request(argc, argv, std::cin);
    CUdevice dev;
    CUcontext context;
    char name[256] = {};
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr prefix, base;
    check("init", cuInit(0));
    check("device", cuDeviceGet(&dev, 0));
    check("context", cuDevicePrimaryCtxRetain(&context, dev));
    check("name", cuDeviceGetName(name, sizeof(name), dev));
    if (std::string_view(name).substr(0, 6) != "Apple " &&
        std::string_view(name) != "G13 Tier-1 simulator")
        throw std::runtime_error("unexpected guest device");
    check("module", cuModuleLoadData(&module, source.c_str()));
    check("function", cuModuleGetFunction(&kernel, module, argv[3]));
    // The server binds the lowest pointer argument as an allocation base.
    // Keep the leading guard immediately before it in a separate allocation.
    constexpr auto guard = Reference::guard;
    const auto payload = request.arena.size() - guard;
    auto *data = request.arena.data();
    check("guard", cuMemAlloc_v2(&prefix, guard));
    check("alloc", cuMemAlloc_v2(&base, payload));
    if (prefix + guard != base) throw std::runtime_error("noncontiguous guard");
    check("upload", cuMemcpyHtoD_v2(prefix, data, guard));
    check("upload", cuMemcpyHtoD_v2(base, data + guard, payload));

    // The pinned entries take only 64-bit pointers and 32-bit scalars.
    // The client copies the low bytes specified by the server on little-endian Linux.
    std::vector<uint64_t> values(request.args.size());
    std::vector<void *> params(request.args.size()+1);
    for (size_t i = 0; i < request.args.size(); ++i) {
        const auto &arg = request.args[i];
        values[i] = arg.value + (arg.bytes ? prefix : 0);
        params[i] = &values[i];
    }
    const auto &g = request.grid;
    const auto &b = request.block;
    check("launch", cuLaunchKernel(kernel, g[0], g[1], g[2], b[0], b[1], b[2],
                                  request.shared, nullptr, params.data(), nullptr));
    check("sync", cuCtxSynchronize());
    check("download", cuMemcpyDtoH_v2(data, prefix, guard));
    check("download", cuMemcpyDtoH_v2(data + guard, base, payload));
    check("free", cuMemFree_v2(base));
    check("free", cuMemFree_v2(prefix));
    check("unload", cuModuleUnload(module));
    check("release", cuDevicePrimaryCtxRelease_v2(dev));
    const auto output = request.unpack();
    for (char &ch : name)
        if (ch && (ch < 32 || ch == '"' || ch == '\\')) ch = '_';
    std::cout << R"({"dev":")" << name << R"(","guards":true,"bytes":)" << output.size() << "}\n";
    std::cout.write(reinterpret_cast<const char *>(output.data()), output.size());
    return std::cout ? 0 : 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
