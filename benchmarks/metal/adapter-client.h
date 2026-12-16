// Only the opt-in benchmark translation units include these aliases.
#import "KIRCompute.h"

static id<KIRDevice> adapterDevice(void) {
    const char *mode = getenv("KIR_COMPUTE_MODE");
    if (!mode || !strcmp(mode, "simulate")) return KIRCreateComputeDevice(KIRSimulate);
    if (!strcmp(mode, "qualify")) return KIRCreateComputeDevice(KIRQualify);
    if (!strcmp(mode, "live")) return KIRCreateComputeDevice(KIRLive);
    fprintf(stderr, "KIR_COMPUTE_MODE must be simulate, qualify or live\n");
    return nil;
}

#define MTLDevice KIRDevice
#define MTLLibrary KIRLibrary
#define MTLFunction KIRFunction
#define MTLFunctionConstantValues KIRFunctionConstantValues
#define MTLCompileOptions KIRCompileOptions
#define MTLComputePipelineState KIRComputePipelineState
#define MTLCommandQueue KIRCommandQueue
#define MTLCommandBuffer KIRCommandBuffer
#define MTLComputeCommandEncoder KIRComputeCommandEncoder
#define MTLBuffer KIRBuffer
#define MTLCreateSystemDefaultDevice adapterDevice
