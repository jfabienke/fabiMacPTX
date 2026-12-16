#import "KIRCompute.h"

// Private C ABI. ARC owns the Rust library for the lifetime of every pipeline.
typedef struct AirLibrary AirLibrary;
typedef struct { const void *bytes; size_t length, offset; } AirSlot;
typedef struct { uint64_t start, end; } AirTiming;
extern const char *kir_air_error(void);
extern AirLibrary *kir_air_open(const void *, size_t, uint32_t);
extern void kir_air_release(AirLibrary *);
extern size_t kir_air_function(const AirLibrary *, const char *);
extern bool kir_air_dispatch(const AirLibrary *, size_t, uint32_t, uint32_t, void *, size_t,
                             const AirSlot *, size_t, uint32_t, AirTiming *);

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
    if (_encoding || _status != MTLCommandBufferStatusNotEnqueued || !_jobs.count || !_arena) {
        [self fail:@"expected a closed encoder with work and a shared buffer"];
        return;
    }
    _status = MTLCommandBufferStatusCommitted;
    // Keep host addresses stable and publish only after every dispatch succeeds.
    NSMutableData *scratch = [_arena.data mutableCopy];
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
                              _device.mode, &timing)) {
            [self fail:@(kir_air_error())];
            return;
        }
        if (!first) first = timing.start;
        last = timing.end;
    }
    memcpy(_arena.contents, scratch.bytes, scratch.length);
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
    return @[@"KIR G13 simulator", @"KIR G13 qualified offline", @"KIR G13 Direct IOGPU"][_mode];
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
    if (mode > KIRLive) return nil;
    KDevice *device = [KDevice new];
    device.mode = mode;
    device.cache = [NSCache new];
    device.cache.countLimit = 16;
    device.cache.totalCostLimit = 64u << 20;
    return device;
}
