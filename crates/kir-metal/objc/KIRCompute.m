#import "KIRCompute.h"

// Private C ABI. ARC owns the Rust library for the lifetime of every pipeline.
typedef struct AirLibrary AirLibrary;
typedef struct AirReplayPlan AirReplayPlan;
typedef struct { const void *bytes; size_t length, offset; } AirSlot;
typedef struct {
    uint64_t start, end, compile, uploaded, published;
    AirReplayPlan *plan;
    const void *mapped;
    size_t mapped_len;
    uint64_t filled, dispatches, gpu_ns;
} AirTiming;
extern const char *kir_air_error(void);
extern AirLibrary *kir_air_open(const void *, size_t, uint32_t);
extern void kir_air_release(AirLibrary *);
extern size_t kir_air_function(const AirLibrary *, const char *);
extern bool kir_air_dispatch(const AirLibrary *, size_t, uint32_t, uint32_t, void *, size_t,
                             const AirSlot *, size_t, uint32_t, AirTiming *);
extern bool kir_air_plan_run(const AirReplayPlan *, size_t, AirTiming *);
extern void kir_air_plan_release(AirReplayPlan *);

static NSError *failure(NSString *reason) {
    return [NSError errorWithDomain:@"org.fabimacptx.compute" code:1
                            userInfo:@{NSLocalizedDescriptionKey:reason}];
}

static id reject(NSError **error, NSString *reason) {
    if (error) *error = failure(reason);
    return nil;
}

@implementation KIRCompileOptions
- (instancetype)init {
    if ((self = [super init])) _mathMode = MTLMathModeSafe;
    return self;
}
@end

@interface KIRFunctionConstantValues ()
@property BOOL valid, invalid;
@property uint32_t value;
@end

@implementation KIRFunctionConstantValues
- (void)setConstantValue:(const void *)value type:(MTLDataType)type atIndex:(NSUInteger)index {
    if (!value || index || type != MTLDataTypeUInt) {
        _invalid = YES;
        return;
    }
    memcpy(&_value, value, sizeof(_value));
    _valid = YES;
}
@end

@interface KProgram : NSObject
@property AirLibrary *handle;
@end
@implementation KProgram
- (void)dealloc { if (_handle) kir_air_release(_handle); }
@end

@interface KDevice : NSObject <KIRDevice>
@property KIRMode mode;
@property(strong) NSCache *cache;
@end

@interface KBuffer : NSObject <KIRBuffer>
@property(strong) KDevice *device;
@property(strong) NSMutableData *data;
@end
@implementation KBuffer
- (void *)contents { return _data.mutableBytes; }
- (NSUInteger)length { return _data.length; }
@end

@interface KFunction : NSObject <KIRFunction, KIRComputePipelineState>
@property(strong) KDevice *device;
@property(strong) KProgram *program;
@property NSUInteger index;
@end
@implementation KFunction
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
@end

// Function specialization is deliberately narrow. Accept only the explicit
// single uint declaration used by scaling_metal.m and compile the result.
static NSString *const declaration = @"constant uint n [[function_constant(0)]];";

@interface KLibrary : NSObject <KIRLibrary>
@property(strong) KDevice *device;
@property(strong) KProgram *program;
@property(copy) NSString *templateSource;
@end
@implementation KLibrary
- (id<KIRFunction>)newFunctionWithName:(NSString *)name {
    if (!_program || !name.length || strlen(name.UTF8String) != [name lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
        return nil;
    NSUInteger index = kir_air_function(_program.handle, name.UTF8String);
    if (!index) return nil;
    KFunction *fn = [KFunction new];
    fn.device = _device;
    fn.program = _program;
    fn.index = index;
    return fn;
}
- (id<KIRFunction>)newFunctionWithName:(NSString *)name
                       constantValues:(KIRFunctionConstantValues *)values error:(NSError **)error {
    if (!_templateSource || values.invalid || !values.valid)
        return reject(error, @"expected a single uint function constant at index zero");
    NSString *src = [_templateSource stringByReplacingOccurrencesOfString:declaration
        withString:[NSString stringWithFormat:@"constant uint n = %uu;", values.value]];
    id<KIRLibrary> specialized = [_device newLibraryWithSource:src options:nil error:error];
    if (!specialized) return nil;
    return [specialized newFunctionWithName:name] ?: reject(error, @"unknown specialized entry");
}
@end

@interface KBinding : NSObject
@property(strong) KBuffer *buffer;
@property(strong) NSData *bytes;
@property NSUInteger offset;
@end
@implementation KBinding
@end

@interface KDispatch : NSObject
@property(strong) KFunction *pipeline;
@property(copy) NSArray<KBinding *> *bindings;
@property uint32_t groups, lanes;
@end
@implementation KDispatch
@end

@interface KCommand : NSObject <KIRCommandBuffer>
@property(strong) KDevice *device;
@property(strong) KBuffer *arena;
@property(strong) NSMutableArray<KDispatch *> *jobs;
@property BOOL encoding;
@property MTLCommandBufferStatus status;
@property(strong) NSError *error;
@property CFTimeInterval GPUStartTime, GPUEndTime;
@property uint64_t replayCompileNanoseconds;
@property uint64_t replayUploadedBytes;
@property uint64_t replayPublishedBytes;
- (void)fail:(NSString *)reason;
@end

@interface KEncoder : NSObject <KIRComputeCommandEncoder>
@property(strong) KCommand *command;
@property(strong) KFunction *pipeline;
@property(strong) NSMutableDictionary<NSNumber *,KBinding *> *slots;
@property BOOL ended;
@end
@implementation KEncoder
- (BOOL)active {
    if (_ended || !_command.encoding || _command.status != MTLCommandBufferStatusNotEnqueued) {
        [_command fail:@"encoder is closed"];
        return NO;
    }
    return YES;
}
- (void)setComputePipelineState:(id<KIRComputePipelineState>)pipeline {
    if (![self active]) return;
    if (![pipeline isKindOfClass:KFunction.class] || ((KFunction *)pipeline).device != _command.device) {
        [_command fail:@"invalid pipeline or device"];
        return;
    }
    _pipeline = (KFunction *)pipeline;
}
- (void)setBuffer:(id<KIRBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (![self active]) return;
    if (index >= 31 || ![buffer isKindOfClass:KBuffer.class] ||
        ((KBuffer *)buffer).device != _command.device || offset >= buffer.length || offset % 4) {
        [_command fail:@"invalid buffer, device, index or byte offset"];
        return;
    }
    KBinding *binding = [KBinding new];
    binding.buffer = (KBuffer *)buffer;
    binding.offset = offset;
    _slots[@(index)] = binding;
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (![self active]) return;
    if (!bytes || !length || length > 4096 || length % 4 || index >= 31) {
        [_command fail:@"invalid inline bytes"];
        return;
    }
    KBinding *binding = [KBinding new];
    binding.bytes = [NSData dataWithBytes:bytes length:length];
    _slots[@(index)] = binding;
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)lanes {
    if (![self active]) return;
    if (!_pipeline || !groups.width || groups.width > 65536 || !lanes.width || lanes.width > 256 ||
        groups.height != 1 || groups.depth != 1 || lanes.height != 1 || lanes.depth != 1) {
        [_command fail:@"expected a pipeline and a supported 1D launch"];
        return;
    }
    NSMutableArray *bindings = [NSMutableArray array];
    for (NSUInteger i = 0; i < _slots.count; ++i) {
        KBinding *arg = _slots[@(i)];
        if (!arg) { [_command fail:@"missing argument slot"]; return; }
        if (arg.buffer) {
            if (_command.arena && _command.arena != arg.buffer) {
                [_command fail:@"use offsets into one shared buffer per command"];
                return;
            }
            _command.arena = arg.buffer;
        }
        [bindings addObject:arg];
    }
    KDispatch *job = [KDispatch new];
    job.pipeline = _pipeline;
    job.bindings = bindings;
    job.groups = (uint32_t)groups.width;
    job.lanes = (uint32_t)lanes.width;
    [_command.jobs addObject:job];
}
- (void)endEncoding {
    if (![self active]) return;
    _ended = YES;
    _command.encoding = NO;
}
@end

@interface KReplayPlan : NSObject <KIRReplayPlan>
@property AirReplayPlan *handle;
@property(strong) NSData *output;
@property CFTimeInterval GPUStartTime, GPUEndTime;
@property uint64_t replayUploadedBytes;
@end

@implementation KReplayPlan
- (void)dealloc { kir_air_plan_release(_handle); }
- (NSData *)replayWithError:(NSError **)error {
    AirTiming t = {0};
    if (!kir_air_plan_run(_handle, 1, &t)) {
        _GPUStartTime = _GPUEndTime = 0;
        _replayUploadedBytes = 0;
        _output = nil;
        return reject(error, @(kir_air_error()));
    }
    _GPUStartTime = t.start * 1e-9;
    _GPUEndTime = t.end * 1e-9;
    _replayUploadedBytes = t.uploaded;
    return _output;
}
@end

@interface KResidentBuffer : NSObject <KIRResidentBuffer>
@property AirReplayPlan *handle;
@property NSUInteger length;
@property AirTiming timing;
@property uint32_t replayMode;
@property BOOL reading;
@end

@implementation KResidentBuffer
- (void)dealloc { kir_air_plan_release(_handle); }
- (CFTimeInterval)GPUStartTime { return _timing.start * 1e-9; }
- (CFTimeInterval)GPUEndTime { return _timing.end * 1e-9; }
- (uint64_t)replayUploadedBytes { return _timing.uploaded; }
- (uint64_t)replayFilledBytes { return _timing.filled; }
- (uint64_t)completedDispatches { return _timing.dispatches; }
- (uint64_t)gpuNanoseconds { return _timing.gpu_ns; }
- (BOOL)withContents:(void (NS_NOESCAPE ^)(const void *, NSUInteger))reader {
    // Keep the worker alive even when the block releases the last owner.
    __attribute__((objc_precise_lifetime)) KResidentBuffer *owner = self;
    @synchronized (owner) {
        if (!reader || !_timing.mapped || _timing.mapped_len != _length || _reading) return NO;
        _reading = YES;
        @try { reader(_timing.mapped, _length); }
        @finally { _reading = NO; }
        return YES;
    }
}
- (BOOL)dispatchWithError:(NSError **)error {
    return [self dispatchCount:(_replayMode >= 18 ? _replayMode - 16 : 1) error:error];
}
- (BOOL)dispatchCount:(NSUInteger)count error:(NSError **)error {
    @synchronized (self) {
        if (_replayMode >= 18 && count != _replayMode - 16) {
            if (error) *error = failure(@"native batch requires its original count");
            return NO;
        }
        if (!count || count > 128) {
            if (error) *error = failure(@"expected 1 to 128 resident commands");
            return NO;
        }
        if (_reading) {
            if (error) *error = failure(@"resident buffer is being read");
            return NO;
        }
        _timing = (AirTiming){0};
        if (!kir_air_plan_run(_handle, count, &_timing)) {
            if (error) *error = failure(@(kir_air_error()));
            return NO;
        }
        return YES;
    }
}
@end

@implementation KCommand
- (void)fail:(NSString *)reason {
    if (!_error) _error = failure(reason);
    _status = MTLCommandBufferStatusError;
}
- (id<KIRComputeCommandEncoder>)computeCommandEncoder {
    if (_encoding || _status != MTLCommandBufferStatusNotEnqueued) {
        [self fail:@"cannot start another encoder"];
        return nil;
    }
    _encoding = YES;
    KEncoder *encoder = [KEncoder new];
    encoder.command = self;
    encoder.slots = [NSMutableDictionary dictionary];
    return encoder;
}
- (void)commit {
    [self commitCapturing:nil resident:nil];
}
- (id<KIRReplayPlan>)commitAndCaptureReplayWithError:(NSError **)error {
    KReplayPlan *capture = [KReplayPlan new];
    [self commitCapturing:capture resident:nil];
    if (_status == MTLCommandBufferStatusCompleted) return capture;
    if (error) *error = _error;
    return nil;
}
- (id<KIRResidentBuffer>)commitResidentWithError:(NSError **)error {
    return [self residentWithMode:5 error:error];
}
- (id<KIRResidentBuffer>)commitResidentOutputWithError:(NSError **)error {
    return [self residentWithMode:6 error:error];
}
- (id<KIRResidentBuffer>)commitResidentPipeline:(KIRPipelineMode)mode error:(NSError **)error {
    if (mode < KIRPipelinePrefetch || mode > KIRPipelineBatch) {
        [self fail:@"invalid resident pipeline mode"];
        if (error) *error = _error;
        return nil;
    }
    return [self residentWithMode:6 + mode error:error];
}
- (id<KIRResidentBuffer>)commitResidentNativeBatch:(NSUInteger)count error:(NSError **)error {
    if (count < 2 || count > 8) {
        [self fail:@"expected 2 to 8 native dispatches"];
        if (error) *error = _error;
        return nil;
    }
    return [self residentWithMode:16 + (uint32_t)count error:error];
}
- (id<KIRResidentBuffer>)residentWithMode:(uint32_t)mode error:(NSError **)error {
    KResidentBuffer *resident = [KResidentBuffer new];
    resident.replayMode = mode;
    [self commitCapturing:nil resident:resident];
    if (_status == MTLCommandBufferStatusCompleted) return resident;
    if (error) *error = _error;
    return nil;
}
- (void)commitCapturing:(KReplayPlan *)capture resident:(KResidentBuffer *)resident {
    if (_encoding || _status != MTLCommandBufferStatusNotEnqueued || !_jobs.count || !_arena) {
        [self fail:@"expected a closed encoder with work and a shared buffer"];
        return;
    }
    if ((capture || resident) && (_device.mode != KIRReplay || _jobs.count != 1)) {
        [self fail:@"capture requires one KIRReplay dispatch"];
        return;
    }
    _status = MTLCommandBufferStatusCommitted;
    // Rust publishes a single result only on success. A sequence also needs
    // rollback if a later dispatch fails.
    NSMutableData *scratch = _jobs.count == 1 ? _arena.data : [_arena.data mutableCopy];
    uint64_t first = 0, last = 0;
    for (KDispatch *job in _jobs) {
        AirSlot slots[31] = {0};
        for (NSUInteger i = 0; i < job.bindings.count; ++i) {
            KBinding *arg = job.bindings[i];
            slots[i] = (AirSlot){arg.bytes.bytes, arg.bytes.length, arg.offset};
        }
        AirTiming timing = {0};
        if (!kir_air_dispatch(job.pipeline.program.handle, job.pipeline.index, job.groups, job.lanes,
                              scratch.mutableBytes, scratch.length, slots, job.bindings.count,
                              resident ? resident.replayMode : capture ? 4 : _device.mode, &timing)) {
            [self fail:@(kir_air_error())];
            return;
        }
        if (resident) {
            resident.handle = timing.plan;
            resident.length = timing.mapped_len;
            resident.timing = timing;
        } else if (capture) {
            capture.handle = timing.plan;
            capture.output = [NSData dataWithBytes:scratch.bytes length:scratch.length];
        }
        if (!first) first = timing.start;
        last = timing.end;
        _replayCompileNanoseconds += timing.compile;
        _replayUploadedBytes += timing.uploaded;
        _replayPublishedBytes += timing.published;
    }
    if (scratch != _arena.data) memcpy(_arena.contents, scratch.bytes, scratch.length);
    _GPUStartTime = first * 1e-9;
    _GPUEndTime = last * 1e-9;
    _status = MTLCommandBufferStatusCompleted;
}
- (void)waitUntilCompleted {
    if (_status == MTLCommandBufferStatusNotEnqueued) [self fail:@"wait before commit"];
}
@end

@interface KQueue : NSObject <KIRCommandQueue>
@property(strong) KDevice *device;
@end
@implementation KQueue
- (id<KIRCommandBuffer>)commandBuffer {
    KCommand *command = [KCommand new];
    command.device = _device;
    command.jobs = [NSMutableArray array];
    return command;
}
@end

@implementation KDevice
- (NSString *)name {
    return @[@"KIR G13 simulator", @"KIR G13 qualified offline", @"KIR G13 Direct IOGPU",
             @"KIR G13 Direct IOGPU replay"][_mode];
}
- (id<KIRLibrary>)open:(NSData *)data kind:(uint32_t)kind error:(NSError **)error {
    if (!data.length || data.length > (64u << 20)) return reject(error, @"invalid library size");
    NSData *input = [data copy];
    NSArray *key = @[@(kind), input];
    KProgram *program = [_cache objectForKey:key];
    if (!program) {
        program = [KProgram new];
        program.handle = kir_air_open(input.bytes, input.length, kind);
        if (!program.handle) return reject(error, @(kir_air_error()));
        [_cache setObject:program forKey:key cost:input.length];
    }
    KLibrary *lib = [KLibrary new];
    lib.device = self;
    lib.program = program;
    return lib;
}
- (id<KIRLibrary>)newLibraryWithSource:(NSString *)src options:(KIRCompileOptions *)opts error:(NSError **)error {
    if (!src.length || (opts && opts.mathMode != MTLMathModeSafe))
        return reject(error, @"expected nonempty source and safe math");
    if ([src containsString:@"function_constant"]) {
        if (![src containsString:declaration] || [src componentsSeparatedByString:@"function_constant"].count != 2)
            return reject(error, @"unsupported function constant declaration");
        KLibrary *lib = [KLibrary new];
        lib.device = self;
        lib.templateSource = src;
        return lib;
    }
    return [self open:[src dataUsingEncoding:NSUTF8StringEncoding] kind:1 error:error];
}
- (id<KIRLibrary>)newLibraryWithAIR:(NSData *)disassembly error:(NSError **)error {
    return [self open:disassembly kind:0 error:error];
}
- (id<KIRLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (!data || dispatch_data_get_size(data) > (64u << 20)) return reject(error, @"invalid data");
    const void *bytes;
    size_t size;
    __attribute__((objc_precise_lifetime)) dispatch_data_t map = dispatch_data_create_map(data, &bytes, &size);
    if (!map) return reject(error, @"cannot read library");
    NSData *copy = [NSData dataWithBytes:bytes length:size];
    return [self open:copy kind:2 error:error];
}
- (id<KIRComputePipelineState>)newComputePipelineStateWithFunction:(id<KIRFunction>)function error:(NSError **)error {
    if (![function isKindOfClass:KFunction.class] || ((KFunction *)function).device != self)
        return reject(error, @"unknown function or wrong device");
    // O3 needs launch dimensions and parameter values. It runs on first dispatch.
    return (KFunction *)function;
}
- (id<KIRCommandQueue>)newCommandQueue {
    KQueue *queue = [KQueue new];
    queue.device = self;
    return queue;
}
- (id<KIRBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (options != MTLResourceStorageModeShared || !length || length % 4 || length > (256u << 20)) return nil;
    KBuffer *buffer = [KBuffer new];
    buffer.device = self;
    buffer.data = [NSMutableData dataWithLength:length];
    return buffer;
}
- (id<KIRBuffer>)newBufferWithBytes:(const void *)bytes length:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!bytes) return nil;
    id<KIRBuffer> buffer = [self newBufferWithLength:length options:options];
    if (buffer) memcpy(buffer.contents, bytes, length);
    return buffer;
}
@end

id<KIRDevice> KIRCreateComputeDevice(KIRMode mode) {
    if (mode > KIRReplay) return nil;
    KDevice *device = [KDevice new];
    device.mode = mode;
    device.cache = [NSCache new];
    device.cache.countLimit = 16;
    device.cache.totalCostLimit = 64u << 20;
    return device;
}
