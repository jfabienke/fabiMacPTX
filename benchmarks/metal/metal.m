// Standalone Apple compiler and Metal execution baseline. No Rust crate links Metal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef KIR_ADAPTER
#import "adapter-client.h"
#endif
#include <time.h>

static void require(BOOL ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static int compare(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static id<MTLComputePipelineState> compile(id<MTLDevice> device, NSString *source) {
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
    require(lib != nil, error.localizedDescription);
    id<MTLFunction> fn = [lib newFunctionWithName:@"work"];
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&error];
    require(p != nil, error.localizedDescription);
    return p;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        BOOL generated = argc == 5 && strcmp(argv[4], "kir-msl") == 0;
        require(argc == 4 || generated, @"usage: metal-bench workload elements iterations [kir-msl] < fixture");
        NSString *name = @(argv[1]);
        NSUInteger n = strtoul(argv[2], NULL, 10), reps = strtoul(argv[3], NULL, 10);
        require(n > 0 && n <= (1u<<24) && n % 256 == 0 && reps > 0 && reps <= 128, @"bad dimensions");
        // Match direct replays when paired. Guarded cases always update y in place.
        BOOL paired = getenv("FABIMACPTX_MATCH_REPLAYS") != NULL;
        BOOL guarded = [@[@"repeat", @"forward", @"separate", @"chain"] containsObject:name];
        NSUInteger dispatches = [name isEqual:@"separate"] ? 4 : 1;
        NSDictionary *bodies = @{
            @"repeat": @"if (i>=n-11u) return; a[n+i]=a[i]+(a[i]+a[n+i]);",
            @"forward": @"if (i>=n-11u) return; a[n+i]=a[i]+a[n+i]; a[n+i]=a[i]+a[n+i];",
            @"separate": @"if (i>=n-11u) return; a[n+i]=a[i]+a[n+i];",
            @"chain": @"if (i>=n-11u) return; float x=a[i]; a[n+i]=x+(x+(x+(x+a[n+i])));",
            @"residual": @"a[2*n+i] = a[i] + a[n+i];",
            @"luma": @"a[3*n+i] = fma(s[0], a[i], fma(s[1], a[n+i], s[2]*a[2*n+i]));",
            @"momentum": @"float v = fma(s[0],a[n+i],a[2*n+i]); a[3*n+i]=v; a[4*n+i]=fma(s[1],v,a[i]);",
            @"distance": @"float x=a[i]+s[0], y=a[n+i]+s[1], z=a[2*n+i]+s[2]; a[3*n+i]=fma(x,x,fma(y,y,z*z));"
        };
        NSString *body = bodies[name];
        require(body != nil, @"unknown workload");
        NSString *source = [NSString stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "kernel void work(device float *a [[buffer(0)]],constant float *s [[buffer(1)]],"
             "constant uint &n [[buffer(2)]],uint i [[thread_position_in_grid]]) { %@ }", body];
        NSUInteger planes = guarded ? 2 : [name isEqual:@"momentum"] ? 5 : [name isEqual:@"residual"] ? 3 : 4;
        NSUInteger bytes = n * planes * sizeof(float);
        NSData *fixture = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        NSUInteger offset = 12 + 2 * bytes;
        const uint8_t *raw = fixture.bytes;
        if (generated) {
            require(fixture.length > offset, @"missing KIR shader");
            source = [[NSString alloc] initWithBytes:raw+offset length:fixture.length-offset encoding:NSUTF8StringEncoding];
            require(source != nil, @"invalid shader encoding");
        } else {
            require(fixture.length == offset, @"incomplete benchmark fixture");
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, @"Metal device unavailable");
#ifdef KIR_ADAPTER
        BOOL offline = device.mode == KIRSimulate || device.mode == KIRQualify;
#else
        BOOL offline = NO;
#endif
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, @"Metal command queue unavailable");
        uint64_t start = now();
        id<MTLComputePipelineState> pipeline = compile(device, source);
        uint64_t first = now() - start, builds[21], gpu[128], wall[128];
        for (int i=0; i<21; ++i) @autoreleasepool {
            start = now();
            compile(device, source);
            builds[i] = now() - start;
        }
        id<MTLBuffer> data = [device newBufferWithBytes:raw+12 length:bytes options:MTLResourceStorageModeShared];
        require(data != nil, @"Metal buffer allocation failed");
        uint32_t count = (uint32_t)n;
        for (int i=-1; i<(int)reps; ++i) @autoreleasepool {
            if (paired || guarded) memcpy(data.contents, raw+12, bytes);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (NSUInteger stage=0; stage<dispatches; ++stage) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:data offset:0 atIndex:0];
                [enc setBytes:raw length:12 atIndex:1];
                [enc setBytes:&count length:sizeof(count) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
            }
            start = now();
            [cb commit];
            [cb waitUntilCompleted];
            uint64_t end = now();
            require(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"Metal dispatch failed");
            if (i>=0) {
                require(offline || cb.GPUEndTime > cb.GPUStartTime, @"GPU timestamps unavailable");
                gpu[i] = offline ? 0 : llround((cb.GPUEndTime-cb.GPUStartTime)*1e9);
                wall[i] = end-start;
            }
            if (paired || guarded || i==-1 || i+1==(int)reps) {
                require(memcmp(data.contents,raw+12+bytes,bytes)==0, @"Metal output or input mismatch");
            }
        }
        qsort(builds,21,sizeof(uint64_t),compare);
        qsort(gpu,reps,sizeof(uint64_t),compare);
        qsort(wall,reps,sizeof(uint64_t),compare);
#ifdef KIR_ADAPTER
        NSDictionary *result = @{@"path":@"kir_adapter", @"dispatches":@(dispatches), @"device":device.name,
            @"workload":name, @"n":@(n), @"reps":@(reps), @"library_first_ns":@(first),
            @"library_repeat_ns":@(builds[10]), @"wall_ns":@(wall[reps/2]),
            @"gpu_ns":offline ? [NSNull null] : @(gpu[reps/2]), @"verified":@YES};
#else
        NSDictionary *result = @{@"path":generated ? @"kir_msl" : @"metal", @"dispatches":@(dispatches), @"reset_each":@(paired || guarded), @"device":device.name, @"workload":name,
            @"n":@(n), @"reps":@(reps), @"first_ns":@(first), @"compile_ns":@(builds[10]),
            @"gpu_ns":@(gpu[reps/2]), @"gpu_p90_ns":@(gpu[reps*9/10]), @"wall_ns":@(wall[reps/2]), @"verified":@YES};
#endif
        NSData *json = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
        fwrite(json.bytes,1,json.length,stdout);
        putchar('\n');
    }
}
