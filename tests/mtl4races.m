// Small resident workloads. Intentionally unordered accesses never control
// addresses, iteration counts, dispatch sizes, or GPU synchronization.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>

static int fail(const char *message)
{
    fprintf(stderr, "mtl4races: %s\n", message);
    return 1;
}

static BOOL wait_cpu(dispatch_semaphore_t sem)
{
    return !dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
}

API_AVAILABLE(macos(26.0))
static void submit_batch(id<MTL4CommandQueue> queue, const id<MTL4CommandBuffer> *buffers, NSUInteger count,
                         dispatch_semaphore_t complete, atomic_int *errors)
{
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error) atomic_fetch_add(errors, 1);
        dispatch_semaphore_signal(complete);
    }];
    [queue commit:buffers count:count options:options];
}

API_AVAILABLE(macos(26.0))
static void submit(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb,
                   dispatch_semaphore_t complete, atomic_int *errors)
{
    submit_batch(queue, &cb, 1, complete, errors);
}

/* Hold the feedback queue until both commits are issued. The GPU never waits on the gate. */
API_AVAILABLE(macos(26.0))
static int submit_split_batch(id<MTLDevice> device, id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> a,
                              const id<MTL4CommandBuffer> *buffers, NSUInteger count)
{
    dispatch_semaphore_t releaseFeedback = dispatch_semaphore_create(0);
    dispatch_semaphore_t blocked = dispatch_semaphore_create(0);
    dispatch_semaphore_t finished = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    id<MTL4CommandBuffer> warm = [device newCommandBuffer];
    __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    if (!warm || !allocator) return fail("warm-up setup failed");
    [warm beginCommandBufferWithAllocator:allocator];
    [warm endCommandBuffer];
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error) atomic_fetch_add(&errors, 1);
        dispatch_semaphore_signal(blocked);
        wait_cpu(releaseFeedback);
    }];
    [queue commit:&warm count:1 options:options];
    if (!wait_cpu(blocked)) return fail("feedback gate timeout");
    submit(queue, a, finished, &errors);
    submit_batch(queue, buffers, count, finished, &errors);
    dispatch_semaphore_signal(releaseFeedback);
    if (!wait_cpu(finished) || !wait_cpu(finished)) return fail("commit feedback timeout");
    return atomic_load(&errors) ? fail("GPU feedback error") : 0;
}

API_AVAILABLE(macos(26.0))
static int submit_split(id<MTLDevice> device, id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> a,
                        id<MTL4CommandBuffer> b)
{
    return submit_split_batch(device, queue, a, &b, 1);
}

static NSString *const kernels =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void word(const device uint *src [[buffer(0)]], device uint *dst [[buffer(1)]]) { *dst = *src; }\n"
    "kernel void texel(texture2d<float, access::read> src [[texture(0)]], device uint *dst [[buffer(0)]]) {\n"
    "    *dst = uint(src.read(uint2(0)).r * 255.0f);\n"
    "}\n"
    "kernel void rwtexel(texture2d<uint, access::read_write> tex [[texture(0)]]) {\n"
    "    tex.write(tex.read(uint2(0)) + 1u, uint2(0));\n"
    "}\n"
    "struct VOut { float4 position [[position]]; };\n"
    "vertex VOut vtx(uint vid [[vertex_id]]) {\n"
    "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
    "    VOut out; out.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f); return out;\n"
    "}\n"
    "fragment float4 frag(VOut in [[stage_in]], const device uint *data [[buffer(0)]]) {\n"
    "    return float4(float(data[0] & 255u) / 255.0f, 0.0f, 0.0f, 1.0f);\n"
    "}\n"
    "fragment float4 writefrag(VOut in [[stage_in]], device uint *data [[buffer(0)]]) {\n"
    "    if (in.position.x < 1.0f && in.position.y < 1.0f) *data = 42;\n"
    "    return float4(0.0f, 1.0f, 0.0f, 1.0f);\n"
    "}\n"
    "fragment float4 solid() { return float4(0.0f, 1.0f, 0.0f, 1.0f); }\n";

API_AVAILABLE(macos(26.0))
static int commit_and_wait(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb)
{
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    submit(queue, cb, done, &errors);
    if (!wait_cpu(done)) return fail("commit feedback timeout");
    return atomic_load(&errors) ? fail("GPU feedback error") : 0;
}

API_AVAILABLE(macos(26.0))
static BOOL encode_word(id<MTL4CommandBuffer> cb, id<MTLComputePipelineState> pipeline,
                        id<MTL4ArgumentTable> table, id<MTLBuffer> source, id<MTLBuffer> dest, NSString *label)
{
    id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    e.label = label;
    [table setAddress:source.gpuAddress atIndex:0];
    [table setAddress:dest.gpuAddress atIndex:1];
    [e setComputePipelineState:pipeline];
    [e setArgumentTable:table];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    return YES;
}

API_AVAILABLE(macos(26.0))
static int run_consumer_barriers(id<MTLDevice> device, NSString *mode)
{
    BOOL separate = [mode isEqualToString:@"consumer-buffers"] || [mode isEqualToString:@"consumer-commits"];
    BOOL intervening = [mode isEqualToString:@"consumer-intervening"];
    BOOL chain = [mode hasPrefix:@"chain-"];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> a1 = [device newCommandAllocator];
    id<MTL4CommandAllocator> a2 = separate ? [device newCommandAllocator] : a1;
    id<MTL4CommandBuffer> a = [device newCommandBuffer], b = separate ? [device newCommandBuffer] : a;
    if (!queue || !a1 || !a2 || !a || !b) return fail("command setup failed");
    id<MTLLibrary> lib = [device newLibraryWithSource:kernels options:nil error:NULL];
    id<MTLFunction> function = [lib newFunctionWithName:@"word"];
    id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:NULL] : nil;
    MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
    layout.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:layout error:NULL];
    id<MTLBuffer> input = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> data = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> output = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratch = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    BOOL fenceBridge = [mode isEqualToString:@"chain-fence"];
    __attribute__((objc_precise_lifetime)) id<MTLFence> fence = fenceBridge ? [device newFence] : nil;
    if (!pipeline || !table || !input || !data || !output || !scratch || !residency) return fail("work setup failed");
    if (fenceBridge && !fence) return fail("fence creation failed");
    *(uint32_t *)input.contents = 42;
    *(uint32_t *)data.contents = 0;
    for (id<MTLBuffer> buffer in @[input, data, output, scratch]) [residency addAllocation:buffer];
    [residency commit];
    [queue addResidencySet:residency];

    [a beginCommandBufferWithAllocator:a1];
    if (!encode_word(a, pipeline, table, input, intervening ? scratch : data, @"first")) return fail("first encoder failed");
    id<MTL4ComputeCommandEncoder> barrier = [a computeCommandEncoder];
    if (!barrier) return fail("barrier encoder failed");
    if ([mode isEqualToString:@"chain-before-blit"])
        [barrier fillBuffer:scratch range:NSMakeRange(0, 16) value:0];
    [barrier barrierAfterQueueStages:MTLStageDispatch beforeStages:chain ? MTLStageBlit : MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
    if ([mode isEqualToString:@"chain-blit"])
        [barrier fillBuffer:scratch range:NSMakeRange(0, 16) value:0];
    if (fence) [barrier updateFence:fence afterEncoderStages:MTLStageBlit];
    [barrier endEncoding];
    if (chain) {
        id<MTL4ComputeCommandEncoder> bridge = [a computeCommandEncoder];
        if (!bridge) return fail("second barrier encoder failed");
        [bridge barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [bridge endEncoding];
    }
    if (intervening && !encode_word(a, pipeline, table, input, data, @"intervening"))
        return fail("intervening encoder failed");
    if (separate) {
        [a endCommandBuffer];
        [b beginCommandBufferWithAllocator:a2];
    }
    if (!encode_word(b, pipeline, table, data, output, @"last")) return fail("last encoder failed");
    [b endCommandBuffer];

    if ([mode isEqualToString:@"consumer-commits"]) return submit_split(device, queue, a, b);
    if (!separate) return commit_and_wait(queue, a);
    id<MTL4CommandBuffer> const both[] = {a, b};
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block BOOL error = NO;
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        error = feedback.error != nil;
        dispatch_semaphore_signal(done);
    }];
    [queue commit:both count:2 options:options];
    if (!wait_cpu(done)) return fail("commit feedback timeout");
    return error ? fail("GPU feedback error") : 0;
}

/* An encoder copies, then a barrier inside it makes its dispatch wait for the copy, then a queue barrier makes the next
 * encoder's copy wait for the dispatch. The two chain only through a dispatch that both cover: -missing leaves out the
 * inner barrier, -empty the dispatch, -late copies after the inner barrier and -after dispatches before it. -producer ends the first encoder with
 * the queue barrier instead. */
API_AVAILABLE(macos(26.0))
static int run_intra(id<MTLDevice> device, NSString *mode)
{
    BOOL late = [mode hasSuffix:@"-late"], after = [mode hasSuffix:@"-after"], producer = [mode hasSuffix:@"-producer"];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    id<MTLFunction> function = [[device newLibraryWithSource:kernels options:nil error:NULL] newFunctionWithName:@"word"];
    id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:NULL] : nil;
    MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
    layout.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:layout error:NULL];
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    MTLResourceOptions options = MTLResourceStorageModePrivate;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> data = [device newBufferWithLength:64 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> output = [device newBufferWithLength:64 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> in = [device newBufferWithLength:64 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> scratch = [device newBufferWithLength:64 options:options];
    if (!queue || !allocator || !cb || !pipeline || !table || !residency || !data || !output || !in || !scratch)
        return fail("intra-pass setup failed");
    for (id<MTLBuffer> buffer in @[data, output, in, scratch]) [residency addAllocation:buffer];
    [residency commit];
    [queue addResidencySet:residency];
    [table setAddress:in.gpuAddress atIndex:0];
    [table setAddress:scratch.gpuAddress atIndex:1];

    [cb beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> first = [cb computeCommandEncoder];
    if (!late) [first fillBuffer:data range:NSMakeRange(0, 64) value:1];
    if (![mode hasSuffix:@"-missing"] && !after)
        [first barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
    if (late) [first fillBuffer:data range:NSMakeRange(0, 64) value:1];
    if (![mode hasSuffix:@"-empty"]) {
        [first setComputePipelineState:pipeline];
        [first setArgumentTable:table];
        [first dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    if (after) [first barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
    if (producer) [first barrierAfterStages:MTLStageDispatch beforeQueueStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionDevice];
    [first endEncoding];
    id<MTL4ComputeCommandEncoder> second = [cb computeCommandEncoder];
    if (!producer) [second barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageBlit
                                 visibilityOptions:MTL4VisibilityOptionDevice];
    [second copyFromBuffer:data sourceOffset:0 toBuffer:output destinationOffset:0 size:64];
    [second endEncoding];
    [cb endCommandBuffer];
    return commit_and_wait(queue, cb);
}

/* One encoder copies and updates a fence. The next waits for it before its own copies, then a barrier inside it makes
 * its dispatches wait for those: they may read what the first one wrote. -late has the barrier before the wait, which
 * orders nothing. -many has 2,000 such barriers for both stages, which a check that follows every one from every
 * other cannot finish in time. */
API_AVAILABLE(macos(26.0))
static int run_inner(id<MTLDevice> device, NSString *mode)
{
    BOOL late = [mode hasSuffix:@"-late"], many = [mode hasSuffix:@"-many"];
    enum { READS = 64 };
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    id<MTLFunction> function = [[device newLibraryWithSource:kernels options:nil error:NULL] newFunctionWithName:@"word"];
    id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:NULL] : nil;
    MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
    layout.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:layout error:NULL];
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    __attribute__((objc_precise_lifetime)) id<MTLFence> fence = [device newFence];
    NSMutableArray<id<MTLBuffer>> *data = [NSMutableArray new];   /* and two to scribble on */
    for (int i = 0; i < READS + 2; i++) {
        id<MTLBuffer> buffer = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        if (!buffer) return fail("inner barrier buffer failed");
        [data addObject:buffer];
        [residency addAllocation:buffer];
    }
    if (!queue || !allocator || !cb || !pipeline || !table || !residency || !fence) return fail("inner barrier setup failed");
    [residency commit];
    [queue addResidencySet:residency];
    MTLStages both = MTLStageBlit | MTLStageDispatch;
    int reads = many ? READS : 1;

    [cb beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> first = [cb computeCommandEncoder];
    for (int i = 0; i < reads; i++) [first fillBuffer:data[i] range:NSMakeRange(0, 64) value:1];
    [first updateFence:fence afterEncoderStages:MTLStageBlit];
    [first endEncoding];
    id<MTL4ComputeCommandEncoder> second = [cb computeCommandEncoder];
    if (late) [second barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
    [second waitForFence:fence beforeEncoderStages:many ? both : MTLStageBlit];
    for (int i = 0; !late && i < (many ? 2000 : 1); i++) {
        [second fillBuffer:data[READS] range:NSMakeRange(0, 64) value:1];
        [second barrierAfterEncoderStages:many ? both : MTLStageBlit beforeEncoderStages:many ? both : MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [second setComputePipelineState:pipeline];
    [second setArgumentTable:table];
    [table setAddress:data[READS + 1].gpuAddress atIndex:1];
    for (int i = 0; i < reads; i++) {
        [table setAddress:data[i].gpuAddress atIndex:0];
        [second dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        if (many) [second barrierAfterEncoderStages:both beforeEncoderStages:both visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [second endEncoding];
    [cb endCommandBuffer];
    return commit_and_wait(queue, cb);
}

API_AVAILABLE(macos(26.0))
static BOOL binding_access(NSArray<id<MTLBinding>> *bindings, NSUInteger index, MTLBindingAccess access)
{
    for (id<MTLBinding> binding in bindings)
        if (binding.type == MTLBindingTypeBuffer && binding.index == index) return binding.used && binding.access == access;
    return NO;
}

API_AVAILABLE(macos(26.0))
static MTL4LibraryFunctionDescriptor *library_function(id<MTLLibrary> library, NSString *name)
{
    MTL4LibraryFunctionDescriptor *function = [MTL4LibraryFunctionDescriptor new];
    function.library = library;
    function.name = name;
    return function;
}

API_AVAILABLE(macos(26.0))
static id compile_with_defaults(id<MTL4Compiler> compiler, MTL4PipelineDescriptor *desc, BOOL render, BOOL async)
{
    if (!async) {
        if (render) return [compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil error:NULL];
        return [compiler newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                          compilerTaskOptions:nil error:NULL];
    }
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block atomic_int calls = 0;
    __block id result = nil;
    void (^completed)(id, NSError *) = ^(id pipeline, NSError *error) {
        if (atomic_fetch_add(&calls, 1) == 0) result = error ? nil : pipeline;
        dispatch_semaphore_signal(done);
    };
    id<MTL4CompilerTask> task = render
        ? [compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil
            completionHandler:^(id<MTLRenderPipelineState> p, NSError *e) { completed(p, e); }]
        : [compiler newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc compilerTaskOptions:nil
            completionHandler:^(id<MTLComputePipelineState> p, NSError *e) { completed(p, e); }];
    if (!task || task.compiler != compiler) return nil;
    [task waitUntilCompleted];
    if (!wait_cpu(done) || task.status != MTL4CompilerTaskStatusFinished || atomic_load(&calls) != 1) return nil;
    return result;
}

API_AVAILABLE(macos(26.0))
static int run_attachment_stores(id<MTLDevice> device, NSString *mode)
{
    BOOL resolve = [mode hasPrefix:@"store-resolve"];
    BOOL sameResolve = [mode hasSuffix:@"-same"];
    BOOL store = [mode isEqualToString:@"store-depth"];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
        resolve ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatDepth32Float width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> resolveA = resolve ? [device newTextureWithDescriptor:td] : nil;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> resolveB =
        resolve && !sameResolve ? [device newTextureWithDescriptor:td] : resolveA;
    if (resolve) {
        td.textureType = MTLTextureType2DMultisample;
        td.sampleCount = 4;
    }
    __attribute__((objc_precise_lifetime)) id<MTLTexture> target = [device newTextureWithDescriptor:td];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!queue || !allocator || !cb || !target || !residency || (resolve && (!resolveA || !resolveB)))
        return fail("attachment store setup failed");
    [residency addAllocation:target];
    if (resolveA) [residency addAllocation:resolveA];
    if (resolveB != resolveA) [residency addAllocation:resolveB];
    [residency commit];
    [queue addResidencySet:residency];

    [cb beginCommandBufferWithAllocator:allocator];
    for (int pass = 0; pass < 2; pass++) {
        MTL4RenderPassDescriptor *desc = [MTL4RenderPassDescriptor new];
        MTLRenderPassAttachmentDescriptor *attachment = resolve ? desc.colorAttachments[0] : desc.depthAttachment;
        attachment.texture = target;
        attachment.resolveTexture = pass ? resolveB : resolveA;
        attachment.loadAction = MTLLoadActionClear;
        attachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : store ? MTLStoreActionStore : MTLStoreActionDontCare;
        id<MTL4RenderCommandEncoder> draw = [cb renderCommandEncoderWithDescriptor:desc];
        if (!draw) return fail("attachment store encoder creation failed");
        [draw endEncoding];
    }
    [cb endCommandBuffer];
    return commit_and_wait(queue, cb);
}

API_AVAILABLE(macos(26.0))
static int run_stitched(id<MTLDevice> device, NSString *mode)
{
    BOOL writer = [mode hasSuffix:@"-writer"], load = [mode hasSuffix:@"-load"];
    NSUInteger count = load ? 3 : 2;
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTLLibrary> lib = [device newLibraryWithSource:kernels options:nil error:NULL];
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"vtx"];
    pd.fragmentFunction = [lib newFunctionWithName:@"solid"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    __attribute__((objc_precise_lifetime)) id<MTLRenderPipelineState> pipeline =
        lib ? [device newRenderPipelineStateWithDescriptor:pd error:NULL] : nil;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> target = [device newTextureWithDescriptor:td];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!queue || !pipeline || !target || !residency) return fail("stitched pass setup failed");
    uint32_t pixels[16] = {0};
    [target replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:pixels bytesPerRow:16];
    [residency addAllocation:target];
    [residency commit];
    [queue addResidencySet:residency];

    MTL4RenderPassDescriptor *desc = [MTL4RenderPassDescriptor new];
    desc.colorAttachments[0].texture = target;
    desc.colorAttachments[0].loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4CommandBuffer> buffers[3];
    __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocators[3];
    /* Encode in reverse CPU order and submit in pass order. */
    for (NSUInteger i = count; i-- > 0;) {
        buffers[i] = [device newCommandBuffer];
        allocators[i] = [device newCommandAllocator];
        if (!buffers[i] || !allocators[i]) return fail("stitched command setup failed");
        [buffers[i] beginCommandBufferWithAllocator:allocators[i]];
        MTL4RenderEncoderOptions options = MTL4RenderEncoderOptionNone;
        if (i) options |= MTL4RenderEncoderOptionResuming;
        if (i + 1 < count) options |= MTL4RenderEncoderOptionSuspending;
        id<MTL4RenderCommandEncoder> draw = [buffers[i] renderCommandEncoderWithDescriptor:desc options:options];
        if (!draw) return fail("stitched render encoder creation failed");
        draw.label = i ? @"resume" : @"suspend";
        if (i == 0 || i + 1 == count) {
            [draw setRenderPipelineState:pipeline];
            [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [draw endEncoding];
        [buffers[i] endCommandBuffer];
    }
    if (writer) {
        id<MTL4CommandBuffer> other = [device newCommandBuffer];
        __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        if (!other || !allocator) return fail("writer setup failed");
        [other beginCommandBufferWithAllocator:allocator];
        id<MTL4RenderCommandEncoder> draw = [other renderCommandEncoderWithDescriptor:desc];
        if (!draw) return fail("writer encoder creation failed");
        draw.label = @"outside writer";
        [draw endEncoding];
        [other endCommandBuffer];
        return submit_split_batch(device, queue, other, buffers, count);
    }
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    submit_batch(queue, buffers, count, done, &errors);
    if (!wait_cpu(done)) return fail("stitched commit feedback timeout");
    return atomic_load(&errors) ? fail("stitched GPU feedback error") : 0;
}

API_AVAILABLE(macos(26.0))
static int run_mixed_event(id<MTLDevice> device, NSString *mode)
{
    BOOL legacyWrites = [mode hasPrefix:@"mixed-3to4"];
    BOOL early = [mode hasSuffix:@"-early"];
    uint64_t value = early ? 1 : 2;
    id<MTLCommandQueue> legacy = [device newCommandQueue];
    id<MTL4CommandQueue> modern = [device newMTL4CommandQueue];
    id<MTLCommandBuffer> oldCB = [legacy commandBuffer];
    id<MTL4CommandBuffer> newCB = [device newCommandBuffer];
    __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    __attribute__((objc_precise_lifetime)) id<MTLEvent> event = [device newEvent];
    __attribute__((objc_precise_lifetime)) id<MTLSharedEvent> gate = [device newSharedEvent];
    MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> data = [device newBufferWithLength:16 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> result = [device newBufferWithLength:16 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!oldCB || !modern || !newCB || !allocator || !event || !gate || !data || !result || !residency)
        return fail("mixed event setup failed");
    memset(data.contents, 0, data.length);
    memset(result.contents, 0, result.length);
    [residency addAllocation:data];
    [residency addAllocation:result];
    [residency commit];
    [modern addResidencySet:residency];

    if (legacyWrites) {
        [oldCB encodeSignalEvent:event value:1];
        [oldCB encodeWaitForEvent:gate value:1];
    } else [oldCB encodeWaitForEvent:event value:value];
    id<MTLBlitCommandEncoder> b = [oldCB blitCommandEncoder];
    if (!b) return fail("Metal 3 blit encoder creation failed");
    b.label = legacyWrites ? @"Metal 3 writer" : @"Metal 3 reader";
    if (legacyWrites) [b fillBuffer:data range:NSMakeRange(0, 16) value:0x5A];
    else [b copyFromBuffer:data sourceOffset:0 toBuffer:result destinationOffset:0 size:16];
    [b endEncoding];
    if (legacyWrites) [oldCB encodeSignalEvent:event value:2];

    [newCB beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> c = [newCB computeCommandEncoder];
    if (!c) return fail("Metal 4 blit encoder creation failed");
    c.label = legacyWrites ? @"Metal 4 reader" : @"Metal 4 writer";
    if (!legacyWrites) [c fillBuffer:data range:NSMakeRange(0, 16) value:0x5A];
    else [c copyFromBuffer:data sourceOffset:0 toBuffer:result destinationOffset:0 size:16];
    [c endEncoding];
    [newCB endCommandBuffer];

    /* Hold the writer behind a CPU signal until both sides are submitted,
     * so the early-value case cannot pass by CPU completion ordering. */
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    if (legacyWrites) {
        [oldCB commit];
        [modern waitForEvent:event value:value];
        submit(modern, newCB, done, &errors);
    } else {
        [modern signalEvent:event value:1];
        [modern waitForEvent:gate value:1];
        submit(modern, newCB, done, &errors);
        [modern signalEvent:event value:2];
        [oldCB commit];
    }
    gate.signaledValue = 1;
    [oldCB waitUntilCompleted];
    if (!wait_cpu(done) || atomic_load(&errors) || oldCB.status != MTLCommandBufferStatusCompleted)
        return fail("mixed event GPU execution failed");
    if (!early && *(const uint32_t *)result.contents != 0x5A5A5A5A)
        return fail("mixed event synchronized copy mismatch");
    return 0;
}

/* A Metal 3 reader committed behind an enqueued, uncommitted command buffer starts only once that one is committed.
 * The Metal 4 writes finish before then, or (-early) the first one's feedback is held back past it. */
API_AVAILABLE(macos(26.0))
static int run_mixed_held(id<MTLDevice> device, NSString *mode)
{
    enum { Writes = 4 };   /* only the first conflicts; the others make an unfixed scan() keep it */
    BOOL early = [mode hasSuffix:@"-early"];
    dispatch_queue_t feedback = dispatch_queue_create("feedback", NULL);
    MTL4CommandQueueDescriptor *desc = [MTL4CommandQueueDescriptor new];
    (void)CFBridgingRetain(desc);   /* its dealloc over-releases feedbackQueue (macOS 26.6): keep it */
    desc.feedbackQueue = feedback;
    id<MTL4CommandQueue> modern = [device newMTL4CommandQueueWithDescriptor:desc error:NULL];
    id<MTLCommandQueue> legacy = [device newCommandQueue];
    MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> data = [device newBufferWithLength:256 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> output = [device newBufferWithLength:64 options:options];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    id<MTLCommandBuffer> first = [legacy commandBuffer], reader = [legacy commandBuffer];
    if (!modern || !first || !reader || !data || !output || !residency) return fail("held reader setup failed");
    [residency addAllocation:data];
    [residency commit];
    [modern addResidencySet:residency];

    [first enqueue];
    id<MTLBlitCommandEncoder> blit = [reader blitCommandEncoder];
    blit.label = @"Metal 3 reader";
    [blit copyFromBuffer:data sourceOffset:0 toBuffer:output destinationOffset:0 size:64];
    [blit endEncoding];
    [reader commit];

    dispatch_semaphore_t release = dispatch_semaphore_create(0), done = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    __block BOOL timely = YES;
    if (early) dispatch_async(feedback, ^{ timely = wait_cpu(release); });
    NSMutableArray *allocators = [NSMutableArray new];
    for (int i = 0; i < Writes; i++) {
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        if (!allocator || !cb) return fail("held reader command setup failed");
        [allocators addObject:allocator];
        [cb beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc.label = @"Metal 4 writer";
        [enc fillBuffer:data range:NSMakeRange(64 * i, 64) value:1];
        [enc endEncoding];
        [cb endCommandBuffer];
        submit(modern, cb, done, &errors);
        if (early) continue;
        if (!wait_cpu(done)) return fail("held reader feedback timeout");
        dispatch_sync(feedback, ^{});   /* every feedback handler of this commit has run */
    }
    [first commit];
    if (early) {
        dispatch_semaphore_signal(release);
        for (int i = 0; i < Writes; i++) if (!wait_cpu(done)) return fail("held feedback timeout");
    }
    [reader waitUntilCompleted];
    if (!timely) return fail("feedback was not held to the end");
    return atomic_load(&errors) || reader.status != MTLCommandBufferStatusCompleted ? fail("GPU execution error") : 0;
}

/* A writer signals 1 and its completion feedback is held back. The CPU then sets the event to 2, or (-same) to 1. A
 * waiter for 1 completes, then another queue reads. Set to 2, only the signal can have released the waiter, so the
 * write has finished; set to 1, the CPU may have.
 * cpu-wait: the CPU waits for the signal instead, which shows that the write has finished. Not if the signal came before
 * the write (-early), and not without the wait (-none). Nor if another object for the same event released the wait
 * (-shared): the write has not even started, and its signal would be a higher one. */
API_AVAILABLE(macos(26.0))
static int run_event_set(id<MTLDevice> device, NSString *mode)
{
    BOOL same = [mode hasSuffix:@"-same"], cpu = [mode hasPrefix:@"cpu-wait"], early = [mode hasSuffix:@"-early"],
         shared = [mode hasSuffix:@"-shared"];
    dispatch_queue_t feedback[] = {dispatch_queue_create("held feedback", NULL), dispatch_queue_create("feedback", NULL)};
    id<MTL4CommandQueue> queues[3];   /* writer, waiter, reader */
    MTL4CommandQueueDescriptor *desc = [MTL4CommandQueueDescriptor new];
    (void)CFBridgingRetain(desc);   /* its dealloc over-releases feedbackQueue (macOS 26.6): keep it */
    __attribute__((objc_precise_lifetime)) id<MTLSharedEvent> event = [device newSharedEvent];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> data =
        [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> other =
        [device newBufferWithLength:128 options:MTLResourceStorageModePrivate];
    if (!event || !residency || !data || !other) return fail("event set setup failed");
    [residency addAllocation:data];
    [residency addAllocation:other];
    [residency commit];
    __attribute__((objc_precise_lifetime)) id<MTLSharedEvent> gate = [device newSharedEvent];
    __attribute__((objc_precise_lifetime)) id<MTLSharedEvent> twin =
        shared ? [device newSharedEventWithHandle:[event newSharedEventHandle]] : nil;
    if (!gate || (shared && !twin)) return fail("event set event setup failed");
    dispatch_semaphore_t release = dispatch_semaphore_create(0), held = dispatch_semaphore_create(0);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block atomic_int errors = 0;
    __block BOOL timely = NO;
    dispatch_async(feedback[0], ^{ timely = wait_cpu(release); });
    NSMutableArray *allocators = [NSMutableArray new];
    for (int i = 0; i < 3; i++) {
        if (cpu && i == 1) continue;   /* no waiter on the GPU */
        desc.feedbackQueue = feedback[i > 0];
        queues[i] = [device newMTL4CommandQueueWithDescriptor:desc error:NULL];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        if (!queues[i] || !allocator || !cb) return fail("event set command setup failed");
        [allocators addObject:allocator];
        [queues[i] addResidencySet:residency];
        [cb beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (i < 2) [enc fillBuffer:i ? other : data range:NSMakeRange(0, 64) value:1];
        else [enc copyFromBuffer:data sourceOffset:0 toBuffer:other destinationOffset:64 size:64];
        [enc endEncoding];
        [cb endCommandBuffer];
        if (i == 1) [queues[i] waitForEvent:event value:1];
        if (!i && early) [queues[i] signalEvent:event value:1];
        if (shared) [queues[i] waitForEvent:gate value:1];   /* the write and the read start together */
        submit(queues[i], cb, i ? done : held, &errors);
        if (!i) {
            if (!early) [queues[i] signalEvent:event value:shared ? 2 : 1];
            if (shared) twin.signaledValue = 1;
            if (cpu) {
                if (![mode hasSuffix:@"-none"] && ![event waitUntilSignaledValue:1 timeoutMS:5000])
                    return fail("event was not signaled");
                continue;
            }
            for (int spin = 0; spin < 5000 && event.signaledValue < 1; spin++) usleep(1000);
            if (event.signaledValue < 1) return fail("event was not signaled");
            event.signaledValue = same ? 1 : 2;
            continue;
        }
        if (i == 2) gate.signaledValue = 1;
        if (!wait_cpu(done)) return fail("event set feedback timeout");
        dispatch_sync(feedback[1], ^{});   /* every feedback handler of this commit has run */
    }
    dispatch_semaphore_signal(release);
    if (!wait_cpu(held)) return fail("held feedback timeout");
    if (!timely) return fail("feedback was not held to the end");
    return atomic_load(&errors) ? fail("GPU feedback error") : 0;
}

API_AVAILABLE(macos(26.0))
static int run_event_churn(id<MTLDevice> device)
{
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> buffer =
        [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!queue || !cb || !allocator || !buffer || !residency) return fail("event churn setup failed");
    [residency addAllocation:buffer];
    [residency commit];
    [queue addResidencySet:residency];
    NSMutableArray<id<MTLEvent>> *events = [NSMutableArray arrayWithCapacity:5000];
    /* Keep 5,000 distinct allocations live, but submit in batches so each
     * wait retires before encoding the next batch. */
    for (unsigned i = 0; i < 5000; i += 25) @autoreleasepool {
        for (unsigned j = 0; j < 25; j++) {
            id<MTLEvent> event = [device newEvent];
            if (!event) return fail("event churn allocation failed");
            [events addObject:event];
            [queue signalEvent:event value:1];
            [queue waitForEvent:event value:1];
        }
        [cb beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> blit = [cb computeCommandEncoder];
        if (!blit) return fail("event churn encoder creation failed");
        [blit fillBuffer:buffer range:NSMakeRange(0, 16) value:0x5A];
        [blit endEncoding];
        [cb endCommandBuffer];
        if (commit_and_wait(queue, cb)) return 1;
        [allocator reset];
    }
    [events removeAllObjects];
    puts("5000 events signaled, waited, and released");
    return run_mixed_event(device, @"mixed-3to4");
}

/* A clear-and-store pass followed by a load-and-store pass with Fragment synchronization. */
API_AVAILABLE(macos(26.0))
static int run_attachments(id<MTLDevice> device, NSString *mode)
{
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    if (!queue || !allocator || !cb) return fail("command setup failed");
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kernels options:nil error:&error];
    MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [library newFunctionWithName:@"vtx"];
    rd.fragmentFunction = [library newFunctionWithName:@"solid"];
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipeline = library ? [device newRenderPipelineStateWithDescriptor:rd error:&error] : nil;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [device newTextureWithDescriptor:td];
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!pipeline || !target || !residency) return fail("render setup failed");
    [residency addAllocation:target];
    [residency commit];
    [queue addResidencySet:residency];

    BOOL fences = [mode hasPrefix:@"load-fence-"], drawless = [mode hasSuffix:@"-drawless"] || [mode hasSuffix:@"-intra"];
    BOOL early = ![mode hasSuffix:@"-late"], producer = [mode hasPrefix:@"load-producer"];
    BOOL multiple = [mode hasSuffix:@"-multiple"];
    BOOL before = [mode hasSuffix:@"-before"];         /* producer sync before the pass's draw */
    BOOL split = [mode hasSuffix:@"-split"];           /* waits before and between draws */
    BOOL intra = [mode hasSuffix:@"-intra"];           /* wait before Vertex, then a Vertex to Fragment barrier */
    BOOL splitLate = [mode hasSuffix:@"-late-split"];  /* the early wait's update misses the store */
    __attribute__((objc_precise_lifetime)) id<MTLFence> first = fences ? [device newFence] : nil;
    __attribute__((objc_precise_lifetime)) id<MTLFence> second = (multiple || split) ? [device newFence] : nil;
    if ((fences && !first) || ((multiple || split) && !second)) return fail("fence creation failed");
    [cb beginCommandBufferWithAllocator:allocator];
    for (int pass = 0; pass < 2; pass++) {
        MTL4RenderPassDescriptor *desc = [MTL4RenderPassDescriptor new];
        desc.colorAttachments[0].texture = target;
        desc.colorAttachments[0].loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
        /* The producer-early cases race on the load; keep the consumer's store out of the verdict. */
        desc.colorAttachments[0].storeAction = (pass && (before || intra)) ? MTLStoreActionDontCare : MTLStoreActionStore;
        id<MTL4RenderCommandEncoder> draw = [cb renderCommandEncoderWithDescriptor:desc];
        if (!draw) return fail("render encoder creation failed");
        draw.label = pass ? @"load" : @"clear";
        [draw setRenderPipelineState:pipeline];
        if (!pass && (before || splitLate)) {
            if (first) [draw updateFence:first afterEncoderStages:MTLStageFragment];
            if (producer) [draw barrierAfterStages:MTLStageFragment beforeQueueStages:MTLStageFragment
                                  visibilityOptions:MTL4VisibilityOptionDevice];
        }
        if (pass && early) {
            if (first) [draw waitForFence:first beforeEncoderStages:intra ? MTLStageVertex : MTLStageFragment];
            if (intra) [draw barrierAfterEncoderStages:MTLStageVertex beforeEncoderStages:MTLStageFragment
                                     visibilityOptions:MTL4VisibilityOptionDevice];
            else if (first) ;
            else if (!producer) [draw barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment
                        visibilityOptions:MTL4VisibilityOptionDevice];
            if (!split && second) [draw waitForFence:second beforeEncoderStages:MTLStageFragment];
        }
        if (!drawless) [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (pass && early && split) {
            [draw waitForFence:second beforeEncoderStages:MTLStageFragment];
            [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        if (pass && !early) {
            if (first) [draw waitForFence:first beforeEncoderStages:MTLStageFragment];
            else [draw barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment
                        visibilityOptions:MTL4VisibilityOptionDevice];
            [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        if (!pass) {
            if (!before && !splitLate && first) [draw updateFence:first afterEncoderStages:MTLStageFragment];
            if (second) [draw updateFence:second afterEncoderStages:MTLStageFragment];
            if (producer && !before) [draw barrierAfterStages:MTLStageFragment beforeQueueStages:MTLStageFragment
                                  visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [draw endEncoding];
    }
    [cb endCommandBuffer];
    int failed = commit_and_wait(queue, cb);
    if (!failed) printf("case %s: submitted successfully\n", mode.UTF8String);
    return failed;
}

/* Binding access from pipeline reflection: each mode is one queue and one command buffer. */
API_AVAILABLE(macos(26.0))
static int run_reflection(id<MTLDevice> device, NSString *mode)
{
    BOOL copyRender = [mode hasPrefix:@"copy-render"], copyCompute = [mode hasPrefix:@"copy-compute"];
    BOOL render = [mode hasPrefix:@"fragment"] || copyRender;
    BOOL compiler = [mode isEqualToString:@"compiler-race"] || copyCompute;
    BOOL app = [mode isEqualToString:@"reflect-app"];
    BOOL async = [mode hasSuffix:@"-async"];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    if (!queue || !allocator || !cb) return fail("command setup failed");
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kernels options:nil error:&error];
    if (!library) return fail(error.localizedDescription.UTF8String ?: "shader compilation failed");

    __attribute__((objc_precise_lifetime)) id<MTLBuffer> source = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> first = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> second = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (!source || !first || !second) return fail("buffer allocation failed");
    memset(source.contents, 0, 64);
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!residency) return fail("residency allocation failed");
    [residency addAllocation:source];
    [residency addAllocation:first];
    [residency addAllocation:second];

    MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
    layout.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> one = [device newArgumentTableWithDescriptor:layout error:&error];
    id<MTL4ArgumentTable> two = [device newArgumentTableWithDescriptor:layout error:&error];
    if (!one || !two) return fail("argument table creation failed");
    [one setAddress:source.gpuAddress atIndex:0];
    [one setAddress:first.gpuAddress atIndex:1];
    [two setAddress:source.gpuAddress atIndex:0];
    [two setAddress:(compiler ? first : second).gpuAddress atIndex:1];

    __attribute__((objc_precise_lifetime)) id<MTLRenderPipelineState> renderPipeline = nil;
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> computePipeline = nil;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> target = nil;
    [cb beginCommandBufferWithAllocator:allocator];
    if (render) {
        if (copyRender) {
            id<MTL4Compiler> c = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
            MTL4RenderPipelineDescriptor *rd = [MTL4RenderPipelineDescriptor new];
            MTL4LibraryFunctionDescriptor *vertex = library_function(library, @"vtx");
            MTL4LibraryFunctionDescriptor *fragment = library_function(library, @"writefrag");
            rd.vertexFunctionDescriptor = vertex;
            rd.fragmentFunctionDescriptor = fragment;
            MTL4FunctionDescriptor *originalVertex = rd.vertexFunctionDescriptor;
            MTL4FunctionDescriptor *originalFragment = rd.fragmentFunctionDescriptor;
            rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            MTL4PipelineOptions *options = [MTL4PipelineOptions new];
            rd.options = options;
            renderPipeline = compile_with_defaults(c, rd, YES, async);
            if (rd.options != options || options.shaderReflection != MTL4ShaderReflectionNone ||
                rd.vertexFunctionDescriptor != originalVertex || rd.fragmentFunctionDescriptor != originalFragment ||
                rd.colorAttachments[0].pixelFormat != MTLPixelFormatRGBA8Unorm)
                return fail("the app's render descriptor changed");
            printf("pipeline reflection: %s\n", renderPipeline.reflection ? "present" : "nil");
        } else {
            MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
            rd.vertexFunction = [library newFunctionWithName:@"vtx"];
            rd.fragmentFunction = [library newFunctionWithName:@"frag"];
            rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            renderPipeline = [device newRenderPipelineStateWithDescriptor:rd error:&error];
        }
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:4 height:4 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        target = [device newTextureWithDescriptor:td];
        if (!renderPipeline || !target) return fail("render setup failed");
        [residency addAllocation:target];
        [residency commit];
        [queue addResidencySet:residency];

        if (!copyRender) {
            id<MTL4ComputeCommandEncoder> fill = [cb computeCommandEncoder];
            if (!fill) return fail("fill encoder creation failed");
            fill.label = @"write";
            [fill fillBuffer:source range:NSMakeRange(0, 64) value:0x40];
            [fill endEncoding];
        }
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTL4RenderCommandEncoder> draw = [cb renderCommandEncoderWithDescriptor:pass];
        if (!draw) return fail("render encoder creation failed");
        draw.label = @"draw";
        MTLStages before = [mode isEqualToString:@"fragment-only"] ? MTLStageFragment : MTLStageVertex;
        if (!copyRender)
            [draw barrierAfterQueueStages:MTLStageBlit beforeStages:before visibilityOptions:MTL4VisibilityOptionDevice];
        [draw setRenderPipelineState:renderPipeline];
        [draw setArgumentTable:one atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];
        if (copyRender) {
            id<MTLFunction> function = [library newFunctionWithName:@"word"];
            computePipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (!computePipeline || !encode_word(cb, computePipeline, two, source, first, @"read"))
                return fail("read encoder setup failed");
        }
    } else {
        [residency commit];
        [queue addResidencySet:residency];
        id<MTLFunction> function = [library newFunctionWithName:@"word"];
        if (compiler || app) {
            id<MTL4Compiler> c = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
            MTL4LibraryFunctionDescriptor *fd = library_function(library, @"word");
            MTL4ComputePipelineDescriptor *cd = [MTL4ComputePipelineDescriptor new];
            cd.computeFunctionDescriptor = fd;
            MTL4FunctionDescriptor *originalFunction = cd.computeFunctionDescriptor;
            MTL4PipelineOptions *options = app || copyCompute ? [MTL4PipelineOptions new] : nil;
            if (app) options.shaderReflection = MTL4ShaderReflectionBindingInfo;
            cd.options = options;
            computePipeline = copyCompute ? compile_with_defaults(c, cd, NO, async)
                : [c newComputePipelineStateWithDescriptor:cd compilerTaskOptions:nil error:&error];
            if (!computePipeline) return fail("compiler pipeline creation failed");
            // fencepost compiles a copy: the app's descriptor must be as it left it.
            if (cd.options != options || cd.computeFunctionDescriptor != originalFunction ||
                options.shaderReflection != (app ? MTL4ShaderReflectionBindingInfo : MTL4ShaderReflectionNone))
                return fail("the app's pipeline descriptor changed");
            if (copyCompute) printf("pipeline reflection: %s\n", computePipeline.reflection ? "present" : "nil");
            if (app && (!binding_access(computePipeline.reflection.bindings, 0, MTLBindingAccessReadOnly) ||
                        !binding_access(computePipeline.reflection.bindings, 1, MTLBindingAccessReadWrite)))
                return fail("compiler reflection the app asked for is missing");
        }
        if (app) {
            MTLComputePipelineReflection *reflection = nil;
            id<MTLComputePipelineState> own = [device newComputePipelineStateWithFunction:function
                options:MTLPipelineOptionBindingInfo reflection:&reflection error:&error];
            if (!own || !binding_access(reflection.bindings, 0, MTLBindingAccessReadOnly) ||
                !binding_access(reflection.bindings, 1, MTLBindingAccessReadWrite))
                return fail("device reflection the app asked for is missing");
            reflection = nil;
            own = [device newComputePipelineStateWithFunction:function options:MTLPipelineOptionNone
                                                   reflection:&reflection error:&error];
            if (!own || !binding_access(reflection.bindings, 0, MTLBindingAccessReadOnly) ||
                !binding_access(reflection.bindings, 1, MTLBindingAccessReadWrite))
                return fail("device reflection without explicit binding info lacks expected bindings");
        }
        if (!computePipeline) computePipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!computePipeline) return fail("pipeline creation failed");
        for (int pass = 0; pass < (app ? 1 : 2); pass++) {
            id<MTL4ComputeCommandEncoder> encoder = [cb computeCommandEncoder];
            if (!encoder) return fail("encoder creation failed");
            encoder.label = pass ? @"second" : @"first";
            [encoder setComputePipelineState:computePipeline];
            [encoder setArgumentTable:pass ? two : one];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
        }
    }
    [cb endCommandBuffer];
    int failed = commit_and_wait(queue, cb);
    if (!failed) printf("case %s: submitted successfully\n", mode.UTF8String);
    return failed;
}

API_AVAILABLE(macos(26.0))
static int run_rw_texture(id<MTLDevice> device)
{
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    if (!queue || !allocator || !cb) return fail("command setup failed");

    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kernels options:nil error:&error];
    id<MTLFunction> function = [lib newFunctionWithName:@"rwtexel"];
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> pipeline = function
        ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline) return fail(error.localizedDescription.UTF8String ?: "texture shader setup failed");
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
        width:1 height:1 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
    layout.maxTextureBindCount = 1;
    id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:layout error:NULL];
    if (!texture || !residency || !table) return fail("texture work setup failed");

    uint32_t initial = 0;
    [texture replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&initial bytesPerRow:sizeof initial];
    [table setTexture:texture.gpuResourceID atIndex:0];
    [residency addAllocation:texture];
    [residency commit];
    [queue addResidencySet:residency];
    [cb beginCommandBufferWithAllocator:allocator];
    for (int pass = 0; pass < 2; pass++) {
        id<MTL4ComputeCommandEncoder> encoder = [cb computeCommandEncoder];
        if (!encoder) return fail("texture encoder creation failed");
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:table];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];
    }
    [cb endCommandBuffer];
    return commit_and_wait(queue, cb);
}

API_AVAILABLE(macos(26.0))
API_AVAILABLE(macos(26.0))
static int run_alias(id<MTLDevice> device, NSString *mode)
{
    /* Two buffers placed over the same heap memory, filled by two encoders of one command buffer;
     * "alias-barrier" orders them with a queue barrier. */
    BOOL barrier = [mode isEqualToString:@"alias-barrier"];
    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandBuffer> cb = [device newCommandBuffer];
    __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:64 options:options];
    MTLHeapDescriptor *desc = [MTLHeapDescriptor new];
    desc.type = MTLHeapTypePlacement; desc.storageMode = MTLStorageModePrivate;
    desc.hazardTrackingMode = MTLHazardTrackingModeUntracked; desc.size = sa.size;
    __attribute__((objc_precise_lifetime)) id<MTLHeap> heap = [device newHeapWithDescriptor:desc];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> a = [heap newBufferWithLength:64 options:options offset:0];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> b = [heap newBufferWithLength:64 options:options offset:0];
    __attribute__((objc_precise_lifetime)) id<MTLResidencySet> residency =
        [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!queue || !cb || !allocator || !heap || !a || !b || !residency) return fail("alias setup failed");
    [residency addAllocation:heap];
    [residency commit];
    [queue addResidencySet:residency];
    [cb beginCommandBufferWithAllocator:allocator];
    id<MTL4ComputeCommandEncoder> first = [cb computeCommandEncoder];
    if (!first) return fail("alias encoder creation failed");
    first.label = @"alias first";
    [first fillBuffer:a range:NSMakeRange(0, 64) value:1];
    [first endEncoding];
    id<MTL4ComputeCommandEncoder> second = [cb computeCommandEncoder];
    if (!second) return fail("alias encoder creation failed");
    second.label = @"alias second";
    if (barrier)
        [second barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    [second fillBuffer:b range:NSMakeRange(0, 64) value:2];
    [second endEncoding];
    [cb endCommandBuffer];
    return commit_and_wait(queue, cb);
}

static int run(id<MTLDevice> device, NSString *mode)
{
    BOOL split = [mode hasPrefix:@"commits"];
    BOOL color = [mode hasPrefix:@"color"];
    BOOL mutate = [mode isEqualToString:@"mutate"];
    BOOL placement = [mode isEqualToString:@"placement"];
    BOOL order = [mode isEqualToString:@"order"], partial = [mode isEqualToString:@"partial"];
    BOOL shader = color || mutate || placement || partial || [mode isEqualToString:@"disjoint"] ||
                  [mode isEqualToString:@"overlap"];
    BOOL use_fence = [mode hasPrefix:@"fence"];
    if ([@[@"const-shared", @"fragment-only", @"fragment-vertex", @"reflect-app", @"compiler-race"] containsObject:mode])
        return run_reflection(device, mode);
    if ([mode hasPrefix:@"copy-"]) return run_reflection(device, mode);
    if ([mode isEqualToString:@"rw-texture"]) return run_rw_texture(device);
    if ([mode hasPrefix:@"load-"]) return run_attachments(device, mode);
    if ([mode hasPrefix:@"store-"]) return run_attachment_stores(device, mode);
    if ([mode hasPrefix:@"stitched"]) return run_stitched(device, mode);
    if ([mode hasPrefix:@"event-set"] || [mode hasPrefix:@"cpu-wait"]) return run_event_set(device, mode);
    if ([mode hasPrefix:@"mixed-held"]) return run_mixed_held(device, mode);
    if ([mode hasPrefix:@"mixed-"]) return run_mixed_event(device, mode);
    if ([mode isEqualToString:@"event-churn"]) return run_event_churn(device);
    if ([mode hasPrefix:@"alias-"]) return run_alias(device, mode);
    if ([mode hasPrefix:@"intra-fence"]) return run_inner(device, mode);
    if ([mode hasPrefix:@"intra-"]) return run_intra(device, mode);
    if ([mode hasPrefix:@"consumer-"] || [mode hasPrefix:@"chain-"]) return run_consumer_barriers(device, mode);

    id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
    id<MTL4CommandAllocator> nextAllocator = split ? [device newCommandAllocator] : allocator;
    id<MTL4CommandBuffer> a = [device newCommandBuffer], b = split ? [device newCommandBuffer] : a;
    if (!queue || !allocator || !nextAllocator || !a || !b) return fail("command setup failed");
    a.label = @"producer";
    if (split) b.label = @"consumer";

    __attribute__((objc_precise_lifetime)) id<MTLHeap> heap = nil;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> source = nil;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> secondSource = nil;
    id<MTLBuffer> result = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (placement) {
        MTLResourceOptions options = MTLResourceStorageModePrivate;
        MTLSizeAndAlign align = [device heapBufferSizeAndAlignWithLength:64 options:options];
        MTLHeapDescriptor *desc = [MTLHeapDescriptor new];
        desc.type = MTLHeapTypePlacement; desc.storageMode = MTLStorageModePrivate; desc.size = align.size;
        heap = [device newHeapWithDescriptor:desc];
        source = [heap newBufferWithLength:64 options:options offset:0];
    } else source = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (!source || !result) return fail("buffer allocation failed");
    if (!placement) memset(source.contents, 0, source.length);
    memset(result.contents, 0, result.length);
    if (mutate) {
        secondSource = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!secondSource) return fail("second buffer allocation failed");
        *(uint32_t *)source.contents = 11;
        *(uint32_t *)secondSource.contents = 22;
    }

    id<MTLTexture> texture = nil;
    __attribute__((objc_precise_lifetime)) id<MTLTexture> view = nil;
    MTL4RenderPassDescriptor *pass = nil;
    if (color) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:16 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        texture = [device newTextureWithDescriptor:td];
        view = [texture newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
        if (!texture || !view) return fail("texture or view allocation failed");
        pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 0, 1);
    }

    id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
    if (!residency) return fail("residency allocation failed");
    [residency addAllocation:heap ?: (id<MTLAllocation>)source];
    [residency addAllocation:result];
    if (secondSource) [residency addAllocation:secondSource];
    if (texture) [residency addAllocation:texture];
    [residency commit];
    [queue addResidencySet:residency];

    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> pipeline = nil;
    id<MTL4ArgumentTable> args = nil;
    if (shader) {
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kernels options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:color ? @"texel" : @"word"];
        if (!function) return fail(error.localizedDescription.UTF8String ?: "shader compilation failed");
        pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) return fail(error.localizedDescription.UTF8String ?: "pipeline creation failed");
        MTL4ArgumentTableDescriptor *layout = [MTL4ArgumentTableDescriptor new];
        layout.maxBufferBindCount = color ? 1 : 2;
        layout.maxTextureBindCount = color ? 1 : 0;
        args = [device newArgumentTableWithDescriptor:layout error:&error];
        if (!args) return fail("argument table creation failed");
        if (color) [args setTexture:view.gpuResourceID atIndex:0];
        else {
            NSUInteger offset = [mode isEqualToString:@"disjoint"] || [mode isEqualToString:@"overlap"] ? 16 : 0;
            [args setAddress:source.gpuAddress + offset atIndex:0];
        }
        [args setAddress:result.gpuAddress atIndex:color ? 0 : 1];
    }

    __attribute__((objc_precise_lifetime)) id<MTLFence> fence = use_fence ? [device newFence] : nil;
    if (use_fence && !fence) return fail("fence creation failed");
    [a beginCommandBufferWithAllocator:allocator];
    if (color) {
        id<MTL4RenderCommandEncoder> render = [a renderCommandEncoderWithDescriptor:pass];
        if (!render) return fail("render encoder creation failed");
        render.label = @"clear";
        [render endEncoding];
    } else if (!mutate) {
        id<MTL4ComputeCommandEncoder> fill = [a computeCommandEncoder];
        if (!fill) return fail("producer encoder creation failed");
        fill.label = @"write";
        NSUInteger start = [mode isEqualToString:@"overlap"] ? 16 : 0;
        [fill fillBuffer:source range:NSMakeRange(start, 16) value:0x5A];
        if ([mode isEqualToString:@"producer"])
            [fill barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        if (fence) [fill updateFence:fence afterEncoderStages:MTLStageBlit];
        [fill endEncoding];
    }
    if (order || partial) {
        void (*declare_barrier)(id) = dlsym(RTLD_DEFAULT, "fencepost_barrier");
        if (!declare_barrier) return fail("fencepost_barrier is missing");
        declare_barrier(a);
    }
    if (split) {
        [a endCommandBuffer];
        [b beginCommandBufferWithAllocator:nextAllocator];
    }

    id<MTL4ComputeCommandEncoder> read = [b computeCommandEncoder];
    if (!read) return fail("consumer encoder creation failed");
    read.label = mutate ? @"mutate" : @"read";
    if ([mode isEqualToString:@"fence"]) [read waitForFence:fence beforeEncoderStages:MTLStageBlit];
    if ([mode isEqualToString:@"commits-barrier"])
        [read barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    if (color || placement || partial) {
        MTLStages after = placement || partial ? MTLStageBlit
            : [mode isEqualToString:@"color-fragment"] ? MTLStageFragment : MTLStageVertex;
        [read barrierAfterQueueStages:after beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    }
    if (shader) {
        [read setComputePipelineState:pipeline];
        [read setArgumentTable:args];
        [read dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        if (mutate) {
            [args setAddress:secondSource.gpuAddress atIndex:0];
            [args setAddress:result.gpuAddress + 16 atIndex:1];
            [read dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    } else if (!order) [read copyFromBuffer:source sourceOffset:0 toBuffer:result destinationOffset:0 size:16];
    if (order || partial) [read fillBuffer:result range:NSMakeRange(32, 16) value:0];
    [read endEncoding];
    [b endCommandBuffer];

    int failed = split ? submit_split(device, queue, a, b) : commit_and_wait(queue, b);
    if (failed) return failed;

    uint32_t *words = result.contents;
    if (mutate && (words[0] != 11 || words[4] != 22)) return fail("argument-table snapshot mismatch");
    if ([mode isEqualToString:@"color-fragment"] && words[0] != 255) return fail("texture result mismatch");
    if ([mode isEqualToString:@"disjoint"] && words[0]) return fail("disjoint range result mismatch");
    if ((placement || partial || [mode isEqualToString:@"producer"] || [mode isEqualToString:@"fence"] ||
         [mode isEqualToString:@"commits-barrier"]) && words[0] != 0x5A5A5A5A)
        return fail("synchronized copy mismatch");
    printf("case %s: submitted successfully\n", mode.UTF8String);
    return 0;
}

int main(int argc, const char **argv)
{
    @autoreleasepool {
        NSString *mode = argc == 2 ? [NSString stringWithUTF8String:argv[1]] : nil;
        if (!mode || ![@[@"producer", @"fence", @"fence-missing", @"commits", @"commits-barrier", @"color-fragment",
                        @"color-vertex", @"mutate", @"disjoint", @"overlap", @"placement", @"order", @"partial",
                        @"const-shared", @"fragment-only", @"fragment-vertex", @"reflect-app", @"compiler-race",
                        @"load-early", @"load-late", @"load-fence-early", @"load-fence-late", @"load-fence-drawless",
                        @"load-fence-multiple", @"load-fence-before", @"load-fence-split",
                        @"load-fence-late-split", @"load-producer", @"load-producer-before",
                        @"store-depth-discard", @"store-depth", @"store-resolve-separate", @"store-resolve-same",
                        @"stitched", @"stitched-load", @"stitched-writer",
                        @"mixed-3to4", @"mixed-3to4-early", @"mixed-4to3", @"mixed-4to3-early",
                        @"mixed-held", @"mixed-held-early", @"event-set", @"event-set-same",
                        @"cpu-wait", @"cpu-wait-early", @"cpu-wait-none", @"cpu-wait-shared",
                        @"event-churn", @"alias-placed", @"alias-barrier",
                        @"consumer-buffer", @"consumer-buffers", @"consumer-commits",
                        @"consumer-intervening", @"chain-empty", @"chain-before-blit", @"chain-blit", @"chain-fence",
                        @"intra-chain", @"intra-producer", @"intra-missing", @"intra-empty", @"intra-late",
                        @"intra-after", @"intra-fence", @"intra-fence-late", @"intra-fence-many", @"load-fence-intra",
                        @"copy-compute", @"copy-compute-async", @"copy-render", @"copy-render-async", @"rw-texture"]
                       containsObject:mode])
            return fail("expected a named Metal 4 race case");
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device && [device supportsFamily:MTLGPUFamilyMetal4]) return run(device, mode);
        }
        return fail("Metal 4 unavailable");
    }
}
