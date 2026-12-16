// Observe public Metal discovery and join each device to its I/O Registry entry.
// Standalone macOS probe. No command queue, shader, or direct IOGPU submission.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <string.h>

static void printHierarchy(NSString *name) {
    printf("  hierarchy=%s", name.UTF8String);
    while ((name = CFBridgingRelease(IOObjectCopySuperclassForClass((__bridge CFStringRef)name)))) {
        printf(" > %s", name.UTF8String);
    }
    putchar('\n');
}

static BOOL surveyServices(const char *className, uint64_t defaultID) {
    io_iterator_t iter = IO_OBJECT_NULL;
    kern_return_t result = IOServiceGetMatchingServices(
        kIOMainPortDefault, IOServiceMatching(className), &iter);
    if (result != KERN_SUCCESS) {
        fprintf(stderr, "Cannot enumerate %s (0x%x)\n", className, result);
        return NO;
    }
    unsigned total = 0, accelerators = 0, matchingID = 0;
    BOOL complete = YES;
    io_service_t service;
    while ((service = IOIteratorNext(iter))) {
        uint64_t registryID;
        if (IORegistryEntryGetRegistryEntryID(service, &registryID) == KERN_SUCCESS) {
            matchingID += registryID == defaultID;
        } else {
            complete = NO;
        }
        accelerators += IOObjectConformsTo(service, "IOAccelerator");
        total++;
        IOObjectRelease(service);
    }
    complete &= IOIteratorIsValid(iter);
    IOObjectRelease(iter);
    printf("match=%s total=%u accelerators=%u default=%u complete=%d\n",
           className, total, accelerators, matchingID, complete);
    return complete;
}

// Inspect metadata only. Count each instance selector once across inherited Metal
// protocols and exclude NSObject. Required declarations take precedence.
static void collectSelectors(Protocol *protocol, NSMutableSet *visited,
                             NSMutableSet *required, NSMutableSet *optional) {
    NSString *name = NSStringFromProtocol(protocol);
    if (![name hasPrefix:@"MTL"] || [visited containsObject:name]) return;
    [visited addObject:name];
    unsigned count = 0;
    for (int kind = 0; kind < 2; ++kind) {
        struct objc_method_description *methods =
            protocol_copyMethodDescriptionList(protocol, kind == 1, YES, &count);
        for (unsigned i = 0; i < count; ++i) {
            [(kind ? required : optional) addObject:NSStringFromSelector(methods[i].name)];
        }
        free(methods);
    }
    Protocol *__unsafe_unretained *parents = protocol_copyProtocolList(protocol, &count);
    for (unsigned i = 0; i < count; ++i) {
        collectSelectors(parents[i], visited, required, optional);
    }
    free(parents);
}

static NSSet *instanceMethods(Class cls) {
    NSMutableSet *names = [NSMutableSet set];
    for (; cls; cls = class_getSuperclass(cls)) {
        unsigned count = 0;
        Method *methods = class_copyMethodList(cls, &count);
        for (unsigned i = 0; i < count; ++i) {
            [names addObject:NSStringFromSelector(method_getName(methods[i]))];
        }
        free(methods);
    }
    return names;
}

static NSSet *reportProtocol(NSString *name, NSSet *exclude, NSSet *methods) {
    Protocol *protocol = NSProtocolFromString(name);
    if (!protocol) {
        printf("protocol=%s unavailable\n", name.UTF8String);
        return nil;
    }
    NSMutableSet *required = [NSMutableSet set], *optional = [NSMutableSet set];
    collectSelectors(protocol, [NSMutableSet set], required, optional);
    [optional minusSet:required];
    if (exclude) {
        [required minusSet:exclude];
        [optional minusSet:exclude];
    }
    NSSet *all = [required setByAddingObjectsFromSet:optional];
    printf("protocol=%s%s required=%lu optional=%lu", name.UTF8String,
           exclude ? "-only" : "", (unsigned long)required.count, (unsigned long)optional.count);
    if (methods) {
        [required intersectSet:methods];
        [optional intersectSet:methods];
        printf(" presentRequired=%lu presentOptional=%lu",
               (unsigned long)required.count, (unsigned long)optional.count);
    }
    putchar('\n');
    return all;
}

static BOOL auditProvider(id<MTLDevice> preferred) {
    uint64_t defaultID = preferred.registryID;
    id<MTLDevice> display = CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID());
    printf("mainDisplayDeviceRegistryID=%#llx\n", display.registryID);
    BOOL complete = surveyServices("IOAccelerator", defaultID);
    complete &= surveyServices("IOGPU", defaultID);
    complete &= surveyServices("IOUserService", defaultID);
    printHierarchy(@"IOUserService");
    NSSet *methods = preferred ? instanceMethods(object_getClass(preferred)) : nil;
    NSSet *publicDevice = reportProtocol(@"MTLDevice", nil, methods);
    if (publicDevice) reportProtocol(@"MTLDeviceSPI", publicDevice, methods);
    for (NSString *name in @[@"MTLLibrary", @"MTLFunction", @"MTLComputePipelineState",
                             @"MTLBuffer", @"MTLCommandQueue", @"MTLCommandBuffer",
                             @"MTLComputeCommandEncoder"]) {
        reportProtocol(name, nil, nil);
    }
    return complete && publicDevice != nil;
}

static BOOL describeDevice(id<MTLDevice> device, uint64_t defaultID, BOOL audit) {
    uint64_t registryID = device.registryID;
    Class cls = object_getClass(device);
    const char *image = class_getImageName(cls);
    printf("device=%s registryID=%#llx default=%s class=%s\n  image=%s\n",
           device.name.UTF8String, registryID, registryID == defaultID ? "yes" : "no",
           class_getName(cls), image ? image : "(unknown)");

    CFMutableDictionaryRef match = IORegistryEntryIDMatching(registryID);
    io_service_t service = match ? IOServiceGetMatchingService(kIOMainPortDefault, match)
                                 : IO_OBJECT_NULL;
    if (!service) {
        fprintf(stderr, "No accessible service for %#llx\n", registryID);
        return NO;
    }
    io_name_t name;
    BOOL found = IOObjectGetClass(service, name) == KERN_SUCCESS;
    printf("  service=%s IOAccelerator=%d IOGPU=%d\n", found ? name : "(unknown)",
           IOObjectConformsTo(service, "IOAccelerator"), IOObjectConformsTo(service, "IOGPU"));
    if (audit && found) printHierarchy([NSString stringWithUTF8String:name]);
    for (NSString *key in @[@"CFBundleIdentifier", @"MetalPluginName", @"MetalPluginClassName"]) {
        id value = CFBridgingRelease(IORegistryEntryCreateCFProperty(
            service, (__bridge CFStringRef)key, kCFAllocatorDefault, 0));
        printf("  %s=%s\n", key.UTF8String, value ? [value description].UTF8String : "(absent)");
    }
    IOObjectRelease(service);
    return found;
}

int main(int argc, const char *argv[]) {
    BOOL defaultFirst = NO, audit = NO;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--default-first")) {
            defaultFirst = YES;
        } else if (!strcmp(argv[i], "--audit")) {
            audit = YES;
        } else {
            fprintf(stderr, "usage: %s [--default-first] [--audit]\n", argv[0]);
            return 2;
        }
    }
    @autoreleasepool {
        id<MTLDevice> preferred = defaultFirst ? MTLCreateSystemDefaultDevice() : nil;
        NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
        if (!defaultFirst) {
            preferred = MTLCreateSystemDefaultDevice();
        }
        printf("first=%s count=%lu defaultID=%#llx\n",
               defaultFirst ? "default" : "all", (unsigned long)devices.count, preferred.registryID);
        BOOL matched = NO, complete = YES;
        for (id<MTLDevice> device in devices) {
            matched |= preferred && device.registryID == preferred.registryID;
            complete &= describeDevice(device, preferred.registryID, audit);
        }
        if (audit) complete &= auditProvider(preferred);
        return matched && complete ? 0 : 1;
    }
}
