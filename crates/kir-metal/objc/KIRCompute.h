// Opt-in synchronous compute subset. Metal headers supply value types only.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef NS_ENUM(uint32_t, KIRMode) {
    KIRSimulate,        // CPU interpreter and Tier-1 G13 simulator
    KIRQualify,         // additionally match a reviewed launch offline
    KIRLive,            // additionally require all Direct IOGPU gates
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

@protocol KIRCommandBuffer <NSObject>
- (id<KIRComputeCommandEncoder>)computeCommandEncoder;
- (void)commit;
- (void)waitUntilCompleted;
@property(readonly) MTLCommandBufferStatus status;
@property(readonly) NSError *error;
// Zero for simulation and qualification. Live intervals use GPU completion records.
@property(readonly) CFTimeInterval GPUStartTime;
@property(readonly) CFTimeInterval GPUEndTime;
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
