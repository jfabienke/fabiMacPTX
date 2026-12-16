// Standalone Metal control. Input is two complete guarded arenas from scaling.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef KIR_ADAPTER
#import "../metal/adapter-client.h"
#endif
#include <time.h>

static void check(BOOL condition, NSString *message) {
    if (!condition) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static id<MTLComputePipelineState> build(id<MTLDevice> device, NSString *src, dispatch_data_t binary,
                                          NSData *air, NSString *entry,
                                          uint32_t width, BOOL fixed, NSMutableArray *builds) {
    NSError *err = nil;
    uint64_t start = now();
    id<MTLLibrary> lib;
    if (air) {
#ifdef KIR_ADAPTER
        lib = [device newLibraryWithAIR:air error:&err];
#else
        return nil;
#endif
    } else if (binary) {
        lib = [device newLibraryWithData:binary error:&err];
    } else {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        lib = [device newLibraryWithSource:src options:opts error:&err];
    }
    uint64_t library = now();
    check(lib != nil, err.localizedDescription);
    id<MTLFunction> fn;
    if (fixed) {
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValue:&width type:MTLDataTypeUInt atIndex:0];
        fn = [lib newFunctionWithName:entry constantValues:values error:&err];
    } else {
        fn = [lib newFunctionWithName:entry];
    }
    uint64_t function = now();
    check(fn != nil, err.localizedDescription ?: @"unknown kernel");
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&err];
    uint64_t end = now();
    check(pipeline != nil, err.localizedDescription);
    check(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 256,
          @"unsupported SIMD geometry");
    if (builds) [builds addObject:@[@(library-start), @(function-library), @(end-function)]];
    return pipeline;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSData *air = nil;
#ifdef KIR_ADAPTER
        if (argc == 10 && [@(argv[8]) isEqualToString:@"--air"]) {
            air = [NSData dataWithContentsOfFile:@(argv[9])];
            check(air.length > 0, @"missing textual AIR");
            argc -= 2;
        }
#endif
        dispatch_data_t binary = nil;
        if (argc >= 10 && [@(argv[argc-2]) isEqualToString:@"--metallib"]) {
            NSData *data = [NSData dataWithContentsOfFile:@(argv[argc-1])];
            check(data.length > 0, @"missing metallib");
            binary = dispatch_data_create(data.bytes, data.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            argc -= 2;
        }
        BOOL profile = (argc == 11 || argc == 12) && [@(argv[argc-3]) isEqualToString:@"--compile"];
        NSString *exported = profile ? @(argv[argc-2]) : nil;
        NSString *next = profile ? @(argv[argc-1]) : nil;
        if (profile) argc -= 3;
        BOOL tiled = argc == 9 && [@(argv[8]) isEqualToString:@"--tiled"];
        BOOL paired = argc == 9 && [@(argv[8]) isEqualToString:@"--paired"];
        BOOL fixed = tiled || paired || (argc == 9 && [@(argv[8]) isEqualToString:@"--fixed-width"]);
        check(argc == 8 || fixed, @"usage: scaling-metal entry blocks width reps x_offset y_offset z_offset [--fixed-width|--tiled|--paired] [--compile entry next-entry] [--metallib file]");
        NSUInteger blocks = strtoul(argv[2], NULL, 10), reps = strtoul(argv[4], NULL, 10);
        uint32_t width = (uint32_t)strtoul(argv[3], NULL, 10);
        check(blocks && blocks <= 4096 && width && width <= (1u<<20) && reps && reps <= 128,
              @"invalid dimensions");
        check(!binary || !fixed, @"expected unspecialized metallib");
        if (profile) check(reps == 1 && (!binary || [exported isEqualToString:next]),
                           @"expected two validation launches");
        NSData *fixture = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        NSUInteger bytes = fixture.length / 2;
        check(bytes && bytes * 2 == fixture.length, @"incomplete fixture");
        NSError *err = nil;
        NSString *path = [@(argv[1]) isEqualToString:@"warp_rows"]
            ? @"benchmarks/cuda/workloads/warp_rows.metal" : @"benchmarks/cuda/workloads/scaling.metal";
        if (tiled) {
            BOOL four = [@(argv[1]) isEqualToString:@"gemm4"];
            check((four || [@(argv[1]) isEqualToString:@"gemm"]) &&
                  (width == 32 || width == 64 || width == 128) &&
                  blocks * 256 * (four ? 4 : 1) == width * width, @"invalid tile geometry");
            path = @"benchmarks/cuda/workloads/tile.metal";
        } else if (paired) {
            check([@(argv[1]) isEqualToString:@"row_sum"] && blocks == 1 &&
                  (width == 16384 || width == 32768), @"invalid paired sum geometry");
            path = @"benchmarks/cuda/workloads/pairs.metal";
        }
        NSString *src = (binary || air) ? nil : [NSString stringWithContentsOfFile:path
                                                encoding:NSUTF8StringEncoding error:&err];
        check(binary || air || src != nil, err.localizedDescription);
        if (fixed) {
            // Keep the reviewed arithmetic and buffer layout. Bind the same
            // width as a Metal function constant before pipeline creation.
            check([src containsString:@"constant uint &n [[buffer(3)]]"], @"missing width parameter");
            src = [src stringByReplacingOccurrencesOfString:@"constant uint &n [[buffer(3)]]"
                                                 withString:@"constant uint &runtimeWidth [[buffer(3)]]"];
            src = [src stringByReplacingOccurrencesOfString:@"using namespace metal;"
                                                 withString:@"using namespace metal;\nconstant uint n [[function_constant(0)]];"];
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        check(device != nil, @"Metal unavailable");
#ifdef KIR_ADAPTER
        BOOL offline = device.mode != KIRLive;
#else
        BOOL offline = NO;
#endif
        NSString *entry = binary && profile ? exported : @(argv[1]);
        NSString *pattern = tiled ? @"TILE(%@," : paired ? @"void %@(" : @"KERNEL(%@)";
        if (profile && ![exported isEqualToString:entry]) {
            // Change only the selected entry name, leaving math and bindings intact.
            NSString *original = [NSString stringWithFormat:pattern, entry];
            check([src containsString:original], @"missing exported kernel");
            src = [src stringByReplacingOccurrencesOfString:original
                                                 withString:[NSString stringWithFormat:pattern, exported]];
            entry = exported;
        }
        NSMutableArray *builds = profile ? [NSMutableArray array] : nil;
        id<MTLComputePipelineState> pipeline = build(device, src, binary, air, entry, width, fixed, builds);
        id<MTLComputePipelineState> another = nil;
        if (profile) {
            for (int i = 0; i < 21; ++i) @autoreleasepool {
                build(device, src, binary, air, entry, width, fixed, builds);
            }
            NSString *changed = [src stringByReplacingOccurrencesOfString:[NSString stringWithFormat:pattern, entry]
                                                               withString:[NSString stringWithFormat:pattern, next]];
            another = build(device, changed, binary, air, next, width, fixed, builds);
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> data = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(data != nil && queue != nil, @"Metal allocation failed");
        NSMutableArray *times = [NSMutableArray array];
        for (NSUInteger j = 0; j <= reps; ++j) @autoreleasepool {
            memcpy(data.contents, fixture.bytes, bytes);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(profile && j == 1) ? another : pipeline];
            for (NSUInteger k = 0; k < 3; ++k) {
                NSUInteger off = strtoul(argv[5+k], NULL, 10);
                check(off < bytes && !(off % 256), @"invalid buffer offset");
                [enc setBuffer:data offset:off atIndex:k];
            }
            [enc setBytes:&width length:sizeof(width) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blocks,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
            uint64_t start = offline ? now() : 0;
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t wall = offline ? now() - start : 0;
            check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"dispatch failed");
            check(memcmp(data.contents, (const uint8_t *)fixture.bytes + bytes, bytes) == 0,
                  @"Metal arena mismatch");
            check(offline || cb.GPUEndTime > cb.GPUStartTime, @"missing timestamps");
            if (j) [times addObject:offline ? @(wall) : @(llround((cb.GPUEndTime-cb.GPUStartTime)*1e9))];
        }
        NSDictionary *row = @{@"dev":device.name, @"verified":@YES, (offline ? @"wall_ns" : @"ns"):times, @"metallib":(binary ? @YES : @NO),
                              @"fixed_width":@(fixed ? width : 0), @"tiled":@(tiled), @"paired":@(paired)};
        if (air || profile) {
            NSMutableDictionary *report = [row mutableCopy];
            if (air) report[@"text_air"] = @YES;
            if (profile) {
                report[@"builds_ns"] = builds;
                report[@"entry"] = entry;
                report[@"next"] = next;
            }
            row = report;
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:row options:0 error:&err];
        check(json != nil, err.localizedDescription);
        fwrite(json.bytes, 1, json.length, stdout);
    }
}
