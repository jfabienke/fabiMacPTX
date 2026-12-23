// Included by the two scaling clients. Use identical input bytes and check
// every command, including both lanes of an independent pipeline.
typedef struct {
    NSUInteger blocks, offsets[3];
    uint32_t width;
} PipelineLaunch;

static void encodeWork(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> data,
                       const PipelineLaunch *job) {
    for (NSUInteger i = 0; i < 3; ++i)
        [encoder setBuffer:data offset:job->offsets[i] atIndex:i];
    [encoder setBytes:&job->width length:sizeof(job->width) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(job->blocks,1,1)
           threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}

static id<MTLCommandBuffer> encodeGroup(id<MTLCommandQueue> queue,
        id<MTLComputePipelineState> kernel, NSArray<id<MTLBuffer>> *buffers,
        NSUInteger lane, NSUInteger count, const PipelineLaunch *job) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    check(encoder != nil, @"no compute encoder");
    [encoder setComputePipelineState:kernel];
    for (NSUInteger i = 0; i < count; ++i) encodeWork(encoder, buffers[lane+i], job);
    [encoder endEncoding];
    return command;
}

#ifndef KIR_ADAPTER
static uint64_t metalWait(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    check(cmd.status == MTLCommandBufferStatusCompleted && cmd.GPUEndTime > cmd.GPUStartTime,
          cmd.error.localizedDescription ?: @"missing completed Metal command");
    return llround((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9);
}

static void restoreZ(id<MTLBuffer> buffer, NSData *fixture, NSUInteger z) {
    memset_pattern4((uint8_t *)buffer.contents + z, (const uint8_t *)fixture.bytes + z,
                    buffer.length-z-256);
}

static void checkArena(id<MTLBuffer> buffer, NSData *fixture) {
    check(!memcmp(buffer.contents, (const uint8_t *)fixture.bytes + buffer.length, buffer.length),
          @"Metal pipeline arena mismatch");
}
#endif

#include "adapter_native.h"

static int comparePipeline(NSString *variant, id<MTLDevice> device, id<MTLCommandQueue> queue,
        id<MTLComputePipelineState> kernel, id<MTLBuffer> data, NSData *fixture,
        const PipelineLaunch *job, NSUInteger reps, NSArray *setup, uint64_t begin) {
    const char *group = getenv("KIR_BENCH_GROUP");
    NSUInteger count = group ? strtoul(group, NULL, 10) : 0;
    NSUInteger bytes = data.length, z = job->offsets[2];
    check(count >= 2 && count <= 16 && bytes > 256 && z < bytes-256 && !(z%256) &&
          !(bytes%4) && fixture.length == 2*bytes, @"invalid pipeline layout");
    for (NSUInteger i = 0; i < 3; ++i)
        check(job->offsets[i] < bytes && !(job->offsets[i]%256), @"invalid binding");
    if ([@[@"native",@"host",@"metal-independent",@"metal-shared"] containsObject:variant])
        return compareNative(variant,device,queue,kernel,data,fixture,job,reps,setup,begin,count);
    memcpy(data.contents, fixture.bytes, bytes);
    id<MTLCommandBuffer> cmd = encodeGroup(queue,kernel,@[data],0,1,job);
    uint64_t compile = 0, prime, first;
    NSMutableArray *singles = [NSMutableArray array], *groups = [NSMutableArray array];
    NSMutableArray *intervals = [NSMutableArray array], *native = [NSMutableArray array];
    NSMutableArray *nativeSingles = [NSMutableArray array];
#ifdef KIR_ADAPTER
    NSDictionary *modes = @{@"prefetch":@(KIRPipelinePrefetch), @"overlap":@(KIRPipelineOverlap),
                            @"batch":@(KIRPipelineBatch)};
    BOOL serial = [variant isEqualToString:@"serial"];
    check(serial || modes[variant], @"unknown KIR pipeline");
    NSError *err = nil;
    id<KIRResidentBuffer> resident = serial ? [cmd commitResidentOutputWithError:&err] :
        [cmd commitResidentPipeline:[modes[variant] unsignedIntValue] error:&err];
    first = now() - begin;
    check(resident && cmd.status == MTLCommandBufferStatusCompleted,
          err.localizedDescription ?: @"pipeline creation failed");
    compile = cmd.replayCompileNanoseconds;
    check(compile && resident.completedDispatches == 1 && resident.replayUploadedBytes == bytes &&
          !cmd.replayPublishedBytes && !memcmp(data.contents,fixture.bytes,bytes), @"invalid first result");
    uintptr_t address = verifyResident(resident,fixture,z,0);
    memset(data.contents,0x5a,bytes);
    uint64_t start = now();
    check([resident dispatchCount:2 error:&err],err.localizedDescription ?: @"prime failed");
    prime = now()-start;
    check(resident.completedDispatches == 2 && resident.replayUploadedBytes == (serial ? 0 : bytes),
          @"unexpected second arena upload");
    verifyResident(resident,fixture,z,address);
    uint64_t fill = resident.replayFilledBytes / (serial ? 2 : 1);
    CFTimeInterval previous = resident.GPUEndTime;
    for (NSUInteger j=0; j<reps; ++j) @autoreleasepool {
        for (NSUInteger n=1; n<=count; n+=count-1) {
            start = now();
            BOOL ok = [resident dispatchCount:n error:&err];
            uint64_t elapsed = now()-start;
            check(ok, err.localizedDescription ?: @"resident group failed");
            check(resident.completedDispatches == n && !resident.replayUploadedBytes &&
                  resident.replayFilledBytes == n*fill && resident.gpuNanoseconds >= n &&
                  resident.GPUEndTime > resident.GPUStartTime && resident.GPUEndTime > previous,
                  @"invalid pipeline completion");
            previous = resident.GPUEndTime;
            verifyResident(resident,fixture,z,address);
            [(n == 1 ? singles : groups) addObject:@(elapsed)];
            if (n != 1) [intervals addObject:@(resident.gpuNanoseconds)];
        }
    }
#else
    BOOL batched = [variant isEqualToString:@"metal-batch"];
    check(batched || [variant isEqualToString:@"metal-pair"], @"unknown Metal control");
    metalWait(cmd);
    first = now() - begin;
    checkArena(data,fixture);
    for (NSUInteger off=z; off<bytes-256; off+=4)
        check(!memcmp((const uint8_t *)fixture.bytes+z,(const uint8_t *)fixture.bytes+off,4),
              @"expected uniform initial Z");
    uint64_t start = now();
    NSMutableArray *storage = [NSMutableArray arrayWithObject:data];
    for (NSUInteger i=1; i<(batched ? count : 2); ++i) {
        id<MTLBuffer> next = [device newBufferWithBytes:fixture.bytes length:bytes
                                              options:MTLResourceStorageModeShared];
        check(next != nil,@"missing independent Metal arena");
        [storage addObject:next];
    }
    NSArray *buffers = [storage copy];
    NSArray *queues = batched ? @[queue] : @[queue,[device newCommandQueue]];
    for (NSUInteger i=0; i<2; ++i) {
        restoreZ(buffers[i],fixture,z);
        metalWait(encodeGroup(queues[batched ? 0 : i],kernel,buffers,i,1,job));
        checkArena(buffers[i],fixture);
    }
    prime = now()-start;
    for (NSUInteger j=0; j<reps; ++j) @autoreleasepool {
        start = now();
        restoreZ(data,fixture,z);
        uint64_t issue = now();
        metalWait(encodeGroup(queue,kernel,buffers,0,1,job));
        uint64_t singleNative = now()-issue;
        checkArena(data,fixture);
        [singles addObject:@(now()-start)];
        [nativeSingles addObject:@(singleNative)];
        uint64_t gpu;
        start = now();
        if (batched) {
            // Independent buffers let one Metal encoder issue every dispatch
            // without any intervening CPU reads or writes.
            dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {restoreZ(buffers[i],fixture,z);});
            issue = now();
            gpu = metalWait(encodeGroup(queue,kernel,buffers,0,count,job));
            uint64_t raw = now()-issue;
            dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {checkArena(buffers[i],fixture);});
            [native addObject:@(raw)];
        } else {
            uint64_t sums[2] = {0,0};
            uint64_t *totals = sums;
            dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t lane) {
                for (NSUInteger i=lane; i<count; i+=2) @autoreleasepool {
                    restoreZ(buffers[lane],fixture,z);
                    totals[lane] += metalWait(encodeGroup(queues[lane],kernel,buffers,lane,1,job));
                    checkArena(buffers[lane],fixture);
                }
            });
            gpu = sums[0]+sums[1];
        }
        [groups addObject:@(now()-start)];
        [intervals addObject:@(gpu)];
    }
#endif
    NSDictionary *row = @{@"variant":variant, @"dev":device.name, @"verified":@YES, @"arena_bytes":@(bytes),
        @"setup_ns":setup, @"compile_ns":@(compile), @"first_ns":@(first), @"prime_ns":@(prime),
        @"count":@(count), @"single_ns":singles, @"group_ns":groups, @"gpu_ns":intervals,
        @"native_single_ns":nativeSingles, @"native_group_ns":native};
    NSData *encoded = [NSJSONSerialization dataWithJSONObject:row options:0 error:NULL];
    check(encoded.length > 0,@"missing benchmark data");
    [[NSFileHandle fileHandleWithStandardOutput] writeData:encoded];
    return 0;
}
