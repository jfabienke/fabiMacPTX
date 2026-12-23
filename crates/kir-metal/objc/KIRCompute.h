// Opt-in synchronous compute subset. Metal headers supply value types only.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef NS_ENUM(uint32_t, KIRMode) {
    KIRSimulate,        // CPU interpreter and Tier-1 G13 simulator
    KIRQualify,         // additionally match a reviewed launch offline
    KIRLive,            // additionally require all Direct IOGPU gates
    KIRReplay,          // reuse an exact qualification on a persistent gated queue
};

typedef NS_ENUM(uint32_t, KIRPipelineMode) {
    KIRPipelinePrefetch = 1, // restore next arena during current work
    KIRPipelineOverlap,      // join after each pair of commands
    KIRPipelineBatch,        // one worker request per active queue
};

@interface KIRCompileOptions : NSObject
@property MTLMathMode mathMode;
@end

@interface KIRFunctionConstantValues : NSObject
- (void)setConstantValue:(const void *)value type:(MTLDataType)type atIndex:(NSUInteger)index;
@end

@protocol KIRFunction <NSObject>
@end

@protocol KIRLibrary <NSObject>
- (id<KIRFunction>)newFunctionWithName:(NSString *)name;
- (id<KIRFunction>)newFunctionWithName:(NSString *)name
                       constantValues:(KIRFunctionConstantValues *)values error:(NSError **)error;
@end

@protocol KIRComputePipelineState <NSObject>
@property(readonly) NSUInteger threadExecutionWidth;
@property(readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@end

@protocol KIRBuffer <NSObject>
@property(readonly) void *contents;
@property(readonly) NSUInteger length;
@end

@protocol KIRComputeCommandEncoder <NSObject>
- (void)setComputePipelineState:(id<KIRComputePipelineState>)pipeline;
- (void)setBuffer:(id<KIRBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)lanes;
- (void)endEncoding;
@end

// One immutable launch. Each call synchronously executes and verifies a fresh
// GPU job. The returned NSData is the same immutable output on every success.
// A failed call retires the plan. Use one thread per plan.
@protocol KIRReplayPlan <NSObject>
- (NSData *)replayWithError:(NSError **)error;
@property(readonly) CFTimeInterval GPUStartTime;
@property(readonly) CFTimeInterval GPUEndTime;
@property(readonly) uint64_t replayUploadedBytes;
@end

// One pinned launch and its persistent GPU arena. The first result is
// ready on return from commit. Read only inside the synchronous block.
// Never modify or retain the pointer. Use one thread per buffer.
@protocol KIRResidentBuffer <NSObject>
@property(readonly) NSUInteger length;
@property(readonly) CFTimeInterval GPUStartTime;
@property(readonly) CFTimeInterval GPUEndTime;
@property(readonly) uint64_t replayUploadedBytes;
// Bytes restored from an exact repeated word, separate from host copies.
@property(readonly) uint64_t replayFilledBytes;
// Counts and byte totals cover the most recent request. GPUStartTime and
// GPUEndTime describe its last command. gpuNanoseconds sums all intervals.
@property(readonly) uint64_t completedDispatches;
@property(readonly) uint64_t gpuNanoseconds;
- (BOOL)withContents:(void (NS_NOESCAPE ^)(const void *bytes, NSUInteger length))reader;
// Restore the original inputs and verify a fresh GPU command in place.
- (BOOL)dispatchWithError:(NSError **)error;
// Request 1..128 dispatches, or the exact width for native batches.
// Only the final mapping is readable. A failed submission retires the buffer.
- (BOOL)dispatchCount:(NSUInteger)count error:(NSError **)error;
@end

@protocol KIRCommandBuffer <NSObject>
- (id<KIRComputeCommandEncoder>)computeCommandEncoder;
- (void)commit;
// In KIRReplay only, commit exactly one dispatch and capture its original
// inputs. Later changes to the caller's buffer have no effect on the plan.
- (id<KIRReplayPlan>)commitAndCaptureReplayWithError:(NSError **)error;
// One closed KIRReplay dispatch. The source buffer remains unchanged.
- (id<KIRResidentBuffer>)commitResidentWithError:(NSError **)error;
// Reviewed guarded X/Y/Z launches only. Separate GPU allocations for X/Y
// and Z. The returned buffer's length and withContents: cover Z alone.
- (id<KIRResidentBuffer>)commitResidentOutputWithError:(NSError **)error;
// Independent repetitions of a pinned split launch only. The first call
// runs once. The first group qualifies the second queue within its count.
// Groups expose only their last logical Z after all checks on both queues.
// GPU times may overlap. gpuNanoseconds sums individual command intervals.
- (id<KIRResidentBuffer>)commitResidentPipeline:(KIRPipelineMode)mode error:(NSError **)error;
// Commit 2..8 independent repetitions of one reviewed split launch as one
// GPU command. Share X/Y and verify every guarded Z before exposing the last.
// dispatchWithError: repeats the entire group. dispatchCount:error: requires
// the original count. All GPU times describe one interval for the group.
- (id<KIRResidentBuffer>)commitResidentNativeBatch:(NSUInteger)count error:(NSError **)error;
- (void)waitUntilCompleted;
@property(readonly) MTLCommandBufferStatus status;
@property(readonly) NSError *error;
// Zero for simulation and qualification. Live intervals use GPU completion records.
@property(readonly) CFTimeInterval GPUStartTime;
@property(readonly) CFTimeInterval GPUEndTime;
// CPU time for launch binding and G13 compile/cache lookup on replay misses.
@property(readonly) uint64_t replayCompileNanoseconds;
// Logical arena bytes restored to the GPU mapping and published to the
// caller. These exclude comparisons, control data and hardware guard words.
@property(readonly) uint64_t replayUploadedBytes;
@property(readonly) uint64_t replayPublishedBytes;
@end

@protocol KIRCommandQueue <NSObject>
- (id<KIRCommandBuffer>)commandBuffer;
@end

@protocol KIRDevice <NSObject>
@property(readonly) NSString *name;
@property(readonly) KIRMode mode;
- (id<KIRLibrary>)newLibraryWithSource:(NSString *)src options:(KIRCompileOptions *)opts error:(NSError **)error;
- (id<KIRLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error;
- (id<KIRLibrary>)newLibraryWithAIR:(NSData *)disassembly error:(NSError **)error;
- (id<KIRComputePipelineState>)newComputePipelineStateWithFunction:(id<KIRFunction>)function error:(NSError **)error;
- (id<KIRCommandQueue>)newCommandQueue;
- (id<KIRBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id<KIRBuffer>)newBufferWithBytes:(const void *)bytes length:(NSUInteger)length options:(MTLResourceOptions)options;
@end

id<KIRDevice> KIRCreateComputeDevice(KIRMode mode);
