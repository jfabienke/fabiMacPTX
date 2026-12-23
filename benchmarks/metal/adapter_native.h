// Fixed-width group comparison. Each client pays for exactly count launches
// on the cold path and on every warm request. No extra single-launch plan.
static int compareNative(NSString *variant, id<MTLDevice> device, id<MTLCommandQueue> queue,
        id<MTLComputePipelineState> kernel, id<MTLBuffer> data, NSData *fixture,
        const PipelineLaunch *job, NSUInteger reps, NSArray *setup, uint64_t begin, NSUInteger count) {
    NSUInteger bytes = data.length, z = job->offsets[2], prefix = z - 256;
    check(count <= 8 && z >= 512 && job->offsets[0] < prefix && job->offsets[1] < prefix,
          @"invalid fixed batch");
    memcpy(data.contents, fixture.bytes, bytes);
    uint64_t compile = 0, first = 0, uploaded = 0, filled = 0;
    NSMutableArray *groups = [NSMutableArray array], *intervals = [NSMutableArray array];
    NSMutableArray *raw = [NSMutableArray array];
#ifdef KIR_ADAPTER
    BOOL batched = [variant isEqualToString:@"native"];
    check(batched || ([variant isEqualToString:@"host"] && count >= 3), @"host control needs 3 launches");
    NSError *err = nil;
    id<MTLCommandBuffer> cmd = encodeGroup(queue,kernel,@[data],0,1,job);
    id<KIRResidentBuffer> buffer = batched ? [cmd commitResidentNativeBatch:count error:&err]
                                         : [cmd commitResidentPipeline:KIRPipelineBatch error:&err];
    check(buffer && cmd.status == MTLCommandBufferStatusCompleted,
          err.localizedDescription ?: @"batch creation failed");
    compile = cmd.replayCompileNanoseconds;
    uploaded = buffer.replayUploadedBytes;
    check(compile && !cmd.replayPublishedBytes && buffer.completedDispatches == (batched ? count : 1)
          && uploaded == bytes + (batched ? (count-1)*(bytes-prefix) : 0), @"cold batch mismatch");
    if (!batched) {
        check([buffer dispatchCount:count-1 error:&err] && buffer.completedDispatches == count-1,
              err.localizedDescription ?: @"host batch failed");
        uploaded += buffer.replayUploadedBytes;
    }
    first = now() - begin;
    check(!memcmp(data.contents,fixture.bytes,bytes), @"source buffer modified");
    memset(data.contents,0x5a,bytes);
    uintptr_t address = verifyResident(buffer,fixture,z,0);
    if (batched) {
        check(![buffer dispatchCount:1 error:&err] && err, @"changed group size accepted");
        verifyResident(buffer,fixture,z,address);
        err = nil;
    }
    CFTimeInterval previous = buffer.GPUEndTime;
    for (NSUInteger j=0; j<reps; ++j) @autoreleasepool {
        uint64_t start = now();
        BOOL ok = batched && j%2 ? [buffer dispatchWithError:&err] : [buffer dispatchCount:count error:&err];
        uint64_t elapsed = now()-start;
        check(ok, err.localizedDescription ?: @"batch failed");
        uint64_t gpu = buffer.gpuNanoseconds;
        if (!j) filled = buffer.replayFilledBytes;
        check(buffer.completedDispatches == count && !buffer.replayUploadedBytes &&
              buffer.replayFilledBytes == filled && filled % count == 0 &&
              buffer.GPUEndTime > buffer.GPUStartTime && buffer.GPUEndTime > previous &&
              gpu >= count && (!batched || (buffer.GPUStartTime >= previous &&
              fabs((buffer.GPUEndTime-buffer.GPUStartTime)*1e9 - (double)gpu) < 2.0)),
              @"invalid batch completion");
        previous = buffer.GPUEndTime;
        verifyResident(buffer,fixture,z,address);
        [groups addObject:@(elapsed)];
        [intervals addObject:@(gpu)];
    }
#else
    BOOL shared = [variant isEqualToString:@"metal-shared"];
    check(shared || [variant isEqualToString:@"metal-independent"], @"invalid Metal control");
    const uint8_t *input = fixture.bytes, *expected = input + bytes;
    if (shared) memset((uint8_t *)data.contents+prefix,0xa5,16);
    NSUInteger skip = shared ? prefix : 0, span = bytes - skip;
    NSUInteger stride = (span+16+16383)&~(NSUInteger)16383;
    id<MTLBuffer> arena = [device newBufferWithLength:stride*count options:MTLResourceStorageModeShared];
    check(arena != nil, @"missing Metal batch storage");
    uint8_t *base = arena.contents;
    for (NSUInteger i=0; i<count; ++i) {
        memcpy(base+i*stride,input+skip,span);
        memset(base+i*stride+span,0xa5,16);
    }
    uploaded = skip+count*span;
    filled = count*(bytes-z-256);
    for (NSUInteger j=0; j<=reps; ++j) @autoreleasepool {
        if (j==1) {
            for (NSUInteger off=z; off<bytes-256; off+=4)
                check(!memcmp(input+z,input+off,4), @"expected repeated initial word");
        }
        uint64_t start = now();
        if (j) dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
            memset_pattern4(base+i*stride+z-skip,input+z,bytes-z-256);
        });
        uint64_t issue = now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        check(encoder != nil, @"no Metal encoder");
        [encoder setComputePipelineState:kernel];
        [encoder setBytes:&job->width length:sizeof(job->width) atIndex:3];
        for (NSUInteger i=0; i<count; ++i) {
            for (NSUInteger k=0; k<2; ++k)
                [encoder setBuffer:shared ? data : arena
                            offset:job->offsets[k]+(shared ? 0 : i*stride) atIndex:k];
            [encoder setBuffer:arena offset:i*stride+z-skip atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(job->blocks,1,1)
                   threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [encoder endEncoding];
        uint64_t gpu = metalWait(cmd);
        uint64_t duration = now()-issue;
        // Give Metal the same chunk sizes as KIR for large comparisons.
        NSUInteger chunk = bytes >= 2*1024*1024 ? 1024*1024 : 384*1024;
        NSUInteger parts = (span+chunk-1)/chunk;
        dispatch_apply(count*parts+(skip+chunk-1)/chunk, DISPATCH_APPLY_AUTO, ^(size_t task) {
            BOOL inputs = task >= count*parts;
            NSUInteger off = (inputs ? task-count*parts : task%parts)*chunk;
            NSUInteger length = inputs ? skip : span;
            const uint8_t *slot = inputs ? data.contents : base+(task/parts)*stride;
            check(!memcmp(slot+off,expected+(inputs ? 0 : skip)+off,MIN(chunk,length-off)),
                  @"Metal batch mismatch");
            if (!off) for (NSUInteger g=0; g<16; ++g)
                check(slot[length+g]==0xa5, @"Metal guard mismatch");
        });
        uint64_t end = now();
        if (!j) { first = end-begin; continue; }
        [groups addObject:@(end-start)];
        [intervals addObject:@(gpu)];
        [raw addObject:@(duration)];
    }
#endif
    NSDictionary *row = @{@"variant":variant, @"dev":device.name, @"verified":@YES,
        @"arena_bytes":@(bytes), @"prefix":@(prefix), @"uploaded":@(uploaded), @"filled":@(filled),
        @"setup_ns":setup, @"compile_ns":@(compile), @"first_ns":@(first), @"count":@(count),
        @"group_ns":groups, @"gpu_ns":intervals, @"native_group_ns":raw};
    NSData *encoded = [NSJSONSerialization dataWithJSONObject:row options:0 error:NULL];
    check(encoded.length > 0,@"missing batch data");
    [[NSFileHandle fileHandleWithStandardOutput] writeData:encoded];
    return 0;
}
