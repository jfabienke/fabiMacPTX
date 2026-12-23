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

#ifdef KIR_ADAPTER
static uintptr_t verifyResident(id<KIRResidentBuffer> buffer, NSData *fixture, NSUInteger outputOffset, uintptr_t previous) {
    __block uintptr_t address = 0;
    BOOL ok = [buffer withContents:^(const void *ptr, NSUInteger length) {
        address = (uintptr_t)ptr;
        check(address && (!previous || address == previous), @"resident mapping changed");
        NSUInteger size = fixture.length / 2;
        check((!outputOffset || (size > 256 && outputOffset < size - 256)) &&
              length == (outputOffset ? size - outputOffset - 256 : size) && length == buffer.length &&
              !memcmp(ptr, (const uint8_t *)fixture.bytes + size + outputOffset, length), @"resident readback mismatch");
        if (!previous) {
            NSError *error = nil;
            check(![buffer dispatchWithError:&error] && error, @"submit during read");
        }
    }];
    check(ok && address, @"missing verified resident output");
    return address;
}
#endif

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

#include "../metal/adapter_pipeline.h"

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
        BOOL offline = device.mode == KIRSimulate || device.mode == KIRQualify;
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
        BOOL latency = getenv("KIR_MEASURE_LATENCY") != NULL;
        check(!latency || !profile, @"select compile or dispatch profiling");
        NSMutableArray *dispatches = latency ? [NSMutableArray array] : nil;
        NSMutableArray *builds = profile || latency ? [NSMutableArray array] : nil;
        uint64_t begin = latency ? now() : 0, first = 0;
#ifdef KIR_ADAPTER
        uint64_t deferred = 0, published = 0;
        BOOL capture = getenv("KIR_CAPTURE_REPLAY") != NULL;
        BOOL mapped = getenv("KIR_RESIDENT_REPLAY") != NULL;
        BOOL split = getenv("KIR_RESIDENT_OUTPUT") != NULL;
        NSUInteger outputOffset = split ? strtoul(argv[7], NULL, 10) : 0;
        check(!split || (mapped && outputOffset), @"output view requires mapped replay with Z");
        const char *group = getenv("KIR_RESIDENT_COUNT");
        NSUInteger count = group ? strtoul(group, NULL, 10) : 1;
        BOOL separate = getenv("KIR_RESIDENT_SEPARATE") != NULL;
        check(!separate || (mapped && count > 1), @"separate calls require a group");
        check(count && count <= 128 && (mapped || !group), @"invalid resident count");
        check(!(capture && mapped) && (!(capture || mapped) || (latency && device.mode == KIRReplay)),
              @"select one replay latency mode");
        id<KIRResidentBuffer> resident = nil;
        uintptr_t address = 0;
        uint64_t restored = 0, filled = 0;
        id<KIRReplayPlan> plan = nil;
        CFTimeInterval previousEnd = 0;
#endif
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
        const char *experiment = getenv("KIR_BENCH_PIPELINE");
        if (experiment) {
            check(latency && !profile && !fixed && (air || binary), @"expected a precompiled pipeline");
            PipelineLaunch job = {.blocks=blocks, .width=width};
            for (NSUInteger k=0;k<3;++k) job.offsets[k] = strtoul(argv[5+k],NULL,10);
            return comparePipeline(@(experiment),device,queue,pipeline,data,fixture,&job,reps,builds.firstObject,begin);
        }
        NSMutableArray *times = [NSMutableArray array];
        for (NSUInteger j = 0; j <= reps; ++j) @autoreleasepool {
#ifdef KIR_ADAPTER
            if (resident) {
                uint64_t gpu = 0, uploaded = 0, regenerated = 0;
                uint64_t start = now();
                BOOL ok = YES;
                if (separate) {
                    // Same output consumption as the grouped run. Only the
                    // number of synchronous caller/worker handoffs differs.
                    for (NSUInteger i = 0; i < count; ++i) {
                        ok = [resident dispatchWithError:&err];
                        if (!ok) break;
                        gpu += resident.gpuNanoseconds;
                        uploaded += resident.replayUploadedBytes;
                        regenerated += resident.replayFilledBytes;
                    }
                } else {
                    ok = count == 1 ? [resident dispatchWithError:&err] : [resident dispatchCount:count error:&err];
                }
                uint64_t end = now();
                check(ok, err.localizedDescription ?: @"resident dispatch failed");
                if (!separate) {
                    gpu = resident.gpuNanoseconds;
                    uploaded = resident.replayUploadedBytes;
                    regenerated = resident.replayFilledBytes;
                }
                verifyResident(resident, fixture, outputOffset, address);
                check(resident.completedDispatches == (separate ? 1 : count) && gpu >= count &&
                      resident.GPUEndTime > resident.GPUStartTime && resident.GPUEndTime > previousEnd,
                      @"missing fresh resident GPU interval");
                if (j == 1) {
                    restored = uploaded;
                    filled = regenerated;
                }
                check(uploaded == restored && regenerated == filled,
                      @"inconsistent resident restoration");
                previousEnd = resident.GPUEndTime;
                [dispatches addObject:@(end - start)];
                [times addObject:@(gpu)];
                continue;
            }
            if (plan) {
                uint64_t start = now();
                NSData *result = [plan replayWithError:&err];
                uint64_t end = now();
                check(result != nil, err.localizedDescription ?: @"replay failed");
                check(result.length == bytes &&
                      !memcmp(result.bytes, (const uint8_t *)fixture.bytes + bytes, bytes),
                      @"captured readback mismatch");
                check(plan.GPUEndTime > plan.GPUStartTime && plan.GPUEndTime > previousEnd,
                      @"missing fresh GPU interval");
                check(plan.replayUploadedBytes == published, @"unexpected restoration size");
                previousEnd = plan.GPUEndTime;
                [dispatches addObject:@(end - start)];
                [times addObject:@(llround((plan.GPUEndTime - plan.GPUStartTime)*1e9))];
                continue;
            }
#endif
            memcpy(data.contents, fixture.bytes, bytes);
            uint64_t encode = latency ? now() : 0;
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
            uint64_t start = offline || latency ? now() : 0;
#ifdef KIR_ADAPTER
            if (mapped) resident = split ? [cb commitResidentOutputWithError:&err] : [cb commitResidentWithError:&err];
            else if (capture) plan = [cb commitAndCaptureReplayWithError:&err];
            else
#endif
                [cb commit];
            [cb waitUntilCompleted];
            uint64_t end = offline || latency ? now() : 0;
            uint64_t wall = end - start;
            if (latency) {
                if (!j) first = end - begin;
                [dispatches addObject:@(end - encode)];
            }
            check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"dispatch failed");
#ifdef KIR_ADAPTER
            if (capture) {
                check(plan != nil, err.localizedDescription ?: @"capture failed");
                previousEnd = cb.GPUEndTime;
            }
            if (latency && device.mode == KIRReplay) {
                if (!j) {
                    deferred = cb.replayCompileNanoseconds;
                    published = cb.replayPublishedBytes;
                }
                check(j ? cb.replayCompileNanoseconds == 0 : deferred > 0, @"unexpected replay compilation");
                check(cb.replayUploadedBytes == (j ? published : bytes) &&
                      cb.replayPublishedBytes == published && published <= bytes, @"unexpected replay transfers");
            }
            if (mapped) {
                check(resident && resident.completedDispatches == 1 && !published &&
                      !resident.replayFilledBytes && resident.replayUploadedBytes == bytes &&
                      !memcmp(data.contents, fixture.bytes, bytes), @"resident source was modified");
                check(![resident dispatchCount:0 error:NULL] && ![resident dispatchCount:129 error:NULL],
                      @"accepted out-of-range group");
                address = verifyResident(resident, fixture, outputOffset, 0);
                check(address != (uintptr_t)data.contents, @"unexpected source alias");
                previousEnd = cb.GPUEndTime;
            } else
#endif
                check(memcmp(data.contents, (const uint8_t *)fixture.bytes + bytes, bytes) == 0,
                      @"Metal arena mismatch");
#ifdef KIR_ADAPTER
            // Verify that subsequent launches do not depend on the caller's
            // mutable buffer or the lifetime of the original encoded command.
            if (capture || mapped) {
                memset(data.contents, 0x5a, bytes);
                data = nil;
            }
#endif
            check(offline || cb.GPUEndTime > cb.GPUStartTime, @"missing timestamps");
            if (j) [times addObject:offline ? @(wall) : @(llround((cb.GPUEndTime-cb.GPUStartTime)*1e9))];
        }
        NSDictionary *row = @{@"dev":device.name, @"verified":@YES, (offline ? @"wall_ns" : @"ns"):times, @"metallib":(binary ? @YES : @NO),
                              @"fixed_width":@(fixed ? width : 0), @"tiled":@(tiled), @"paired":@(paired)};
        if (air || profile || latency) {
            NSMutableDictionary *report = [row mutableCopy];
            if (air) report[@"text_air"] = @YES;
            if (latency) {
                report[@"setup_ns"] = builds.firstObject;
                report[@"first_result_ns"] = @(first);
                report[@"dispatch_ns"] = dispatches;
#ifdef KIR_ADAPTER
                if (device.mode == KIRReplay) {
                    report[@"deferred_compile_ns"] = @(deferred);
                    report[@"arena_bytes"] = @(bytes);
                    report[@"warm_upload_bytes"] = @(mapped ? restored : published);
                    report[@"publish_bytes"] = @(capture ? 0 : published);
                    if (mapped) {
                        report[@"mapped"] = @YES;
                        if (split) report[@"output_view_bytes"] = @(resident.length);
                        report[@"first_publish_bytes"] = @(published);
                        report[@"warm_fill_bytes"] = @(filled);
                        report[@"commands_per_sample"] = @(count);
                        report[@"requests_per_sample"] = @(separate ? count : 1);
                    }
                    if (capture) {
                        report[@"captured"] = @YES;
                        report[@"capture_output_bytes"] = @(bytes);
                    }
                }
#endif
            }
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
