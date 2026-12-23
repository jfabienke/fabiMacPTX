// GPU-free lifecycle, ownership and transactional dispatch checks.
#import "KIRCompute.h"
#include <assert.h>

static id<KIRComputeCommandEncoder> bind(id<KIRCommandBuffer> command,
                                        id<KIRComputePipelineState> pipeline,
                                        id<KIRBuffer> data, float alpha, uint32_t n) {
    id<KIRComputeCommandEncoder> enc = [command computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc setBuffer:data offset:256 atIndex:1];
    [enc setBytes:&alpha length:sizeof(alpha) atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    return enc;
}

static void launch(id<KIRComputeCommandEncoder> enc) {
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
}

static void failed(id<KIRCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    assert(cmd.status == MTLCommandBufferStatusError && cmd.error != nil);
    assert(!cmd.GPUStartTime && !cmd.GPUEndTime);
}

static void captureRejected(id<KIRCommandBuffer> cmd) {
    NSError *err = nil;
    assert(![cmd commitAndCaptureReplayWithError:&err] && err == cmd.error && err);
    assert(cmd.status == MTLCommandBufferStatusError);
    assert(!cmd.GPUStartTime && !cmd.GPUEndTime && !cmd.replayPublishedBytes);
    failed(cmd); // A rejected capture also consumes the command.
}

static void residentRejected(id<KIRCommandBuffer> cmd) {
    NSError *err = nil;
    assert(![cmd commitResidentWithError:&err] && err == cmd.error && err);
    assert(cmd.status == MTLCommandBufferStatusError);
    assert(!cmd.GPUStartTime && !cmd.GPUEndTime && !cmd.replayPublishedBytes);
    failed(cmd);
}

int main(void) {
    @autoreleasepool {
        NSData *air = [NSData dataWithContentsOfFile:@"examples/air/pointwise.ll"];
        id<KIRDevice> device = KIRCreateComputeDevice(KIRSimulate);
        id<KIRDevice> other = KIRCreateComputeDevice(KIRSimulate);
        NSError *err = nil;
        id<KIRLibrary> lib = [device newLibraryWithAIR:air error:&err];
        assert(lib && !err && ![lib newFunctionWithName:@"absent"]);
        id<KIRFunction> fn = [lib newFunctionWithName:@"saxpy"];
        assert(fn && ![other newComputePipelineStateWithFunction:fn error:&err] && err);
        id<KIRComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:NULL];
        id<KIRCommandQueue> queue = [device newCommandQueue];
        float words[128] = {1,2,3,4};
        words[67] = 99;
        id<KIRBuffer> data = [device newBufferWithBytes:words length:sizeof(words) options:MTLResourceStorageModeShared];
        assert(data && pipeline && pipeline.threadExecutionWidth == 32);
        assert(![device newBufferWithLength:128 options:MTLResourceStorageModePrivate]);
        float *host = data.contents;
        id<KIRCommandBuffer> cmd = [queue commandBuffer];
        id<KIRComputeCommandEncoder> enc = bind(cmd, pipeline, data, 2, 3);
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        float alpha = 3;
        [enc setBytes:&alpha length:4 atIndex:2];
        alpha = -1;
        launch(enc);
        assert(host[64] == 0);
        [cmd commit];
        [cmd waitUntilCompleted];
        assert(cmd.status == MTLCommandBufferStatusCompleted && !cmd.error);
        assert(!cmd.GPUStartTime && !cmd.GPUEndTime && data.contents == host);
        assert(host[64] == 5 && host[65] == 10 && host[66] == 15 && host[67] == 99);
        memcpy(words, host, sizeof(words));

        // A bad second ABI must roll back a successful first dispatch.
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        enc = bind(cmd, pipeline, data, 1, 3);
        uint64_t wrong = 0;
        [enc setBytes:&wrong length:8 atIndex:3];
        launch(enc);
        failed(cmd);
        assert(!memcmp(words, host, sizeof(words)));

        cmd = [queue commandBuffer];
        enc = bind(cmd, pipeline, data, 1, 3);
        [enc setBuffer:data offset:data.length atIndex:0];
        failed(cmd);
        cmd = [queue commandBuffer];
        enc = bind(cmd, pipeline, data, 1, 3);
        [enc setBuffer:[other newBufferWithLength:256 options:0] offset:0 atIndex:1];
        failed(cmd);
        cmd = [queue commandBuffer];
        enc = bind(cmd, pipeline, data, 1, 3);
        [enc dispatchThreadgroups:MTLSizeMake(1,2,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        failed(cmd);
        cmd = [queue commandBuffer];
        bind(cmd, pipeline, data, 1, 3);
        failed(cmd);
        assert(!memcmp(words, host, sizeof(words)));

        // Even a valid simulator job cannot be captured.
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        captureRejected(cmd);
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        residentRejected(cmd);
        assert(!memcmp(words, host, sizeof(words)));

        // Replay rejects incomplete encoders and multi-job captures before
        // invoking the backend. The pointwise example has no live launch pin.
        id<KIRDevice> replay = KIRCreateComputeDevice(KIRReplay);
        lib = [replay newLibraryWithAIR:air error:NULL];
        fn = [lib newFunctionWithName:@"saxpy"];
        pipeline = [replay newComputePipelineStateWithFunction:fn error:NULL];
        queue = [replay newCommandQueue];
        data = [replay newBufferWithBytes:words length:sizeof(words) options:MTLResourceStorageModeShared];
        assert(data && pipeline && queue);
        captureRejected([queue commandBuffer]);
        cmd = [queue commandBuffer];
        bind(cmd, pipeline, data, 1, 3);
        captureRejected(cmd);
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        launch(bind(cmd, pipeline, data, 1, 3));
        captureRejected(cmd);
        assert([cmd.error.localizedDescription containsString:@"one KIRReplay dispatch"]);
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        captureRejected(cmd);
        residentRejected([queue commandBuffer]);
        cmd = [queue commandBuffer];
        bind(cmd, pipeline, data, 1, 3);
        residentRejected(cmd);
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        launch(bind(cmd, pipeline, data, 1, 3));
        residentRejected(cmd);
        assert([cmd.error.localizedDescription containsString:@"one KIRReplay dispatch"]);
        cmd = [queue commandBuffer];
        launch(bind(cmd, pipeline, data, 7, 3));
        residentRejected(cmd);
        assert(!memcmp(words, data.contents, sizeof(words)));

        for (uint32_t mode = 0; mode <= 4; ++mode) {
            cmd = [queue commandBuffer];
            launch(bind(cmd, pipeline, data, 7, 3));
            err = nil;
            assert(![cmd commitResidentPipeline:(KIRPipelineMode)mode error:&err]);
            assert(cmd.status == MTLCommandBufferStatusError && err && err == cmd.error);
            assert(!cmd.GPUStartTime && !cmd.GPUEndTime && !cmd.replayPublishedBytes);
            assert(!memcmp(words, data.contents, sizeof(words)));
        }

        // Invalid widths and unreviewed kernels must fail without publishing.
        for (NSUInteger width=0; width<=9; ++width) {
            cmd = [queue commandBuffer];
            launch(bind(cmd, pipeline, data, 7, 3));
            err = nil;
            assert(![cmd commitResidentNativeBatch:width error:&err]);
            assert(cmd.status == MTLCommandBufferStatusError && err && err == cmd.error);
            assert([err.localizedDescription containsString:@"2 to 8"] == (width<2 || width>8));
            assert(!cmd.GPUStartTime && !cmd.GPUEndTime && !cmd.replayPublishedBytes);
            assert(!memcmp(words, data.contents, sizeof(words)));
        }

        const char invalid[] = "MTLB";
        dispatch_data_t bad = dispatch_data_create(invalid, sizeof(invalid), NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        err = nil;
        assert(![device newLibraryWithData:bad error:&err] && err);
        puts("KIR compute adapter offline checks passed");
    }
}
