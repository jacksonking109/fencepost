/* Fuzzes fencepost's Metal 4 path: random valid programs on two MTL4 command queues, with
 * fencepost's hooks installed in the same translation unit (see fuzz_hooks.m).
 *
 * Validity and no-hang rules:
 *  - every command buffer has its own allocator, used once per input and reset only after the
 *    previous input's work has finished (each input ends by waiting on a queue signal);
 *  - encoders open and close within one operation; a command buffer is ended before commit;
 *  - fences are per queue, and a fence wait and update in one encoder differ;
 *  - event i is signalled only from queue i (queue-level signalEvent), values only rise, and a
 *    queue-level wait asks only for a value already signalled.
 * A sanitizer report in fencepost code, or a queue that doesn't drain in 5 s, is a finding. */
#define FENCEPOST_FUZZ
#define FENCEPOST_TEST_HOOKS
#include "../src/fencepost.m"

API_AVAILABLE(macos(26.0)) static id<MTL4CommandQueue> z_q[2];
enum { MAX_CBS = 6, MAX_OPS = 32, NBUF = 3, NFENCE = 3, NEVENT = 2 };

static id<MTLDevice> z_dev;
static id<MTL4CommandBuffer> z_cb[MAX_CBS] API_AVAILABLE(macos(26.0));
static id<MTL4CommandAllocator> z_alloc[MAX_CBS] API_AVAILABLE(macos(26.0));
static id<MTL4ArgumentTable> z_table[NBUF] API_AVAILABLE(macos(26.0));
static id<MTLBuffer> z_buf[NBUF];
static id<MTLTexture> z_target;
static id<MTLFence> z_fence[2][NFENCE];
static id<MTLSharedEvent> z_event[NEVENT], z_drain[2];
static uint64_t z_event_value[NEVENT], z_drain_value[2];
static id<MTLComputePipelineState> z_cpso;
static id<MTLRenderPipelineState> z_rpso;
static int z_ok;

typedef struct { const uint8_t *p; size_t n; } input;
static unsigned take(input *in, unsigned range)
{
    if (!in->n || range <= 1) return 0;
    unsigned v = *in->p++ % range;
    in->n--;
    return v;
}

static NSString *label(input *in)
{
    unsigned n = take(in, 24);
    char bytes[24];
    for (unsigned i = 0; i < n; i++) bytes[i] = (char)take(in, 256);
    return [[[NSString alloc] initWithBytes:bytes length:n encoding:NSISOLatin1StringEncoding] autorelease];
}

static const char *k_shaders =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = i; }\n"
    "vertex float4 v(uint id [[vertex_id]]) { return float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0, 1); }\n"
    "fragment float4 f() { return float4(0.25, 0.5, 0.75, 1); }\n";

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    mkdir("/tmp/fpfuzz", 0700);
    setenv("FENCEPOST_LOG", "/tmp/fpfuzz/log-mtl4.txt", 0);
    setenv("FENCEPOST_TRACE", "/tmp/fpfuzz/mtl4", 0);
    setenv("FENCEPOST_RING", "3", 0);
    setenv("FENCEPOST_RING_MB", "8", 0);
    setenv("FENCEPOST_TRIGGER_FILE", "", 0);
    setenv("FENCEPOST_MAX_REPORTS", "5", 0);
    fp_init();
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            z_dev = [fp_MTLCreateSystemDefaultDevice() retain];
            if (!z_dev || ![z_dev supportsFamily:MTLGPUFamilyMetal4]) {
                fprintf(stderr, "fuzz_mtl4: no Metal 4 device; every input is a no-op\n");
                return 0;
            }
            NSError *error = nil;
            id<MTLResidencySet> residency = [z_dev newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease]
                                                                         error:&error];
            MTL4ArgumentTableDescriptor *layout = [[MTL4ArgumentTableDescriptor new] autorelease];
            layout.maxBufferBindCount = 1;
            for (int i = 0; i < NBUF; i++) {
                z_buf[i] = [z_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
                z_table[i] = [z_dev newArgumentTableWithDescriptor:layout error:&error];
                [z_table[i] setAddress:z_buf[i].gpuAddress atIndex:0];
                [residency addAllocation:z_buf[i]];
            }
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModePrivate;
            z_target = [z_dev newTextureWithDescriptor:td];
            [residency addAllocation:z_target];
            [residency commit];
            for (int q = 0; q < 2; q++) {
                z_q[q] = [z_dev newMTL4CommandQueue];
                [z_q[q] addResidencySet:residency];
                z_drain[q] = [z_dev newSharedEvent];
                for (int i = 0; i < NFENCE; i++) z_fence[q][i] = [z_dev newFence];
            }
            for (int i = 0; i < NEVENT; i++) z_event[i] = [z_dev newSharedEvent];
            for (int i = 0; i < MAX_CBS; i++) { z_cb[i] = [z_dev newCommandBuffer]; z_alloc[i] = [z_dev newCommandAllocator]; }
            id<MTLLibrary> lib = [z_dev newLibraryWithSource:@(k_shaders) options:nil error:&error];
            if (!lib) { NSLog(@"%@", error); abort(); }
            z_cpso = [z_dev newComputePipelineStateWithFunction:[[lib newFunctionWithName:@"k"] autorelease] error:&error];
            MTLRenderPipelineDescriptor *rd = [[[MTLRenderPipelineDescriptor alloc] init] autorelease];
            rd.vertexFunction = [[lib newFunctionWithName:@"v"] autorelease];
            rd.fragmentFunction = [[lib newFunctionWithName:@"f"] autorelease];
            rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            z_rpso = [z_dev newRenderPipelineStateWithDescriptor:rd error:&error];
            if (!z_cpso || !z_rpso || !residency) { NSLog(@"%@", error); abort(); }
            [lib release];
            [residency release];
            z_ok = 1;
        }
    }
    return 0;
}

typedef struct { int queue, state; } cbslot;   /* state: 0 unused, 1 open, 2 ended, 3 committed */

API_AVAILABLE(macos(26.0))
static void fences(input *in, int queue, id<MTLFence> *wait, id<MTLFence> *update)
{
    unsigned w = take(in, NFENCE + 1), u = take(in, NFENCE + 1);
    *wait = w ? z_fence[queue][w - 1] : nil;
    *update = u && u != w ? z_fence[queue][u - 1] : nil;
}

API_AVAILABLE(macos(26.0))
static void op_compute(input *in, id<MTL4CommandBuffer> cb, int queue)
{
    id<MTLFence> wait, update;
    fences(in, queue, &wait, &update);
    id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (take(in, 2)) e.label = label(in);
    if (wait) [e waitForFence:wait beforeEncoderStages:MTLStageDispatch];
    MTLStages stages[] = { MTLStageDispatch, MTLStageBlit, MTLStageDispatch | MTLStageBlit };
    switch (take(in, 3)) {
    case 1: [e barrierAfterQueueStages:stages[take(in, 3)] beforeStages:MTLStageDispatch
                     visibilityOptions:take(in, 2) ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone]; break;
    case 2: [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionNone]; break;
    }
    unsigned n = take(in, 3);
    for (unsigned i = 0; i < n; i++) {
        unsigned b = take(in, NBUF);
        [e setComputePipelineState:z_cpso];
        [e setArgumentTable:z_table[b]];
        [e dispatchThreads:MTLSizeMake(64 * (1 + take(in, 16)), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (take(in, 2))
            [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
    }
    if (take(in, 2)) {   /* compute encoders also do blits in Metal 4 */
        NSUInteger len = 16 * (1 + take(in, 64));
        unsigned a = take(in, NBUF), b = (a + 1 + take(in, NBUF - 1)) % NBUF;
        [e copyFromBuffer:z_buf[a] sourceOffset:0 toBuffer:z_buf[b] destinationOffset:4096 - len size:len];
    }
    if (update) [e updateFence:update afterEncoderStages:take(in, 2) ? MTLStageDispatch : MTLStageBlit];
    [e endEncoding];
}

API_AVAILABLE(macos(26.0))
static void op_render(input *in, id<MTL4CommandBuffer> cb, int queue)
{
    id<MTLFence> wait, update;
    fences(in, queue, &wait, &update);
    MTL4RenderPassDescriptor *pass = [[MTL4RenderPassDescriptor new] autorelease];
    pass.colorAttachments[0].texture = z_target;
    pass.colorAttachments[0].loadAction = (MTLLoadAction)take(in, 3);
    pass.colorAttachments[0].storeAction = take(in, 2) ? MTLStoreActionStore : MTLStoreActionDontCare;
    id<MTL4RenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    if (take(in, 2)) e.label = label(in);
    MTLStages before[] = { MTLStageVertex, MTLStageFragment };
    if (wait) [e waitForFence:wait beforeEncoderStages:before[take(in, 2)]];
    unsigned n = take(in, 3);
    for (unsigned i = 0; i < n; i++) {
        [e setRenderPipelineState:z_rpso];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (take(in, 2))
        [e barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageVertex visibilityOptions:MTL4VisibilityOptionNone];
    if (update) [e updateFence:update afterEncoderStages:take(in, 2) ? MTLStageVertex : MTLStageFragment];
    [e endEncoding];
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (!z_ok) return 0;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            input in = { data, size };
            cbslot cbs[MAX_CBS];
            memset(cbs, 0, sizeof cbs);
            int ncb = 0;
            for (int i = 0; i < MAX_CBS; i++) [z_alloc[i] reset];   /* the last input drained both queues */

            for (int op = 0; op < MAX_OPS && in.n; op++) {
                unsigned kind = take(&in, 10);
                if (kind == 0 || ncb == 0) {
                    if (ncb == MAX_CBS) continue;
                    cbslot *s = &cbs[ncb];
                    s->queue = (int)take(&in, 2);
                    [z_cb[ncb] beginCommandBufferWithAllocator:z_alloc[ncb]];
                    if (take(&in, 2)) z_cb[ncb].label = label(&in);
                    s->state = 1;
                    ncb++;
                    continue;
                }
                int i = (int)take(&in, (unsigned)ncb);
                cbslot *s = &cbs[i];
                id<MTL4CommandBuffer> cb = z_cb[i];
                switch (kind) {
                case 1: if (s->state == 1) op_compute(&in, cb, s->queue); break;
                case 2: if (s->state == 1) op_render(&in, cb, s->queue); break;
                case 3: if (s->state == 1) { [cb endCommandBuffer]; s->state = 2; } break;
                case 4: {                                   /* commit 1-3 ended buffers of one queue */
                    id<MTL4CommandBuffer> list[3];
                    NSUInteger count = 0;
                    for (int j = i; j < ncb && count < 3; j++)
                        if (cbs[j].state == 2 && cbs[j].queue == s->queue) { list[count++] = z_cb[j]; cbs[j].state = 3; }
                    if (!count) break;
                    if (take(&in, 2)) {
                        MTL4CommitOptions *options = [[MTL4CommitOptions new] autorelease];
                        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) { (void)feedback.GPUStartTime; }];
                        [z_q[s->queue] commit:list count:count options:options];
                    } else [z_q[s->queue] commit:list count:count];
                    break;
                }
                case 5: {                                   /* signal this queue's event */
                    int q = s->queue;
                    [z_q[q] signalEvent:z_event[q] value:++z_event_value[q]];
                    break;
                }
                case 6: {                                   /* wait for an already signalled value */
                    int e = (int)take(&in, NEVENT);
                    if (z_event_value[e]) [z_q[s->queue] waitForEvent:z_event[e] value:1 + take(&in, (unsigned)z_event_value[e])];
                    break;
                }
                case 7: if (take(&in, 4) == 0) fencepost_trigger("fuzz"); else fencepost_flush(); break;
                case 8: if (s->state == 1) fencepost_barrier(cb); break;
                case 9: if (s->state == 1) fencepost_frame(cb); break;
                }
            }
            /* End and commit what is left, in order per queue, then drain both queues. */
            for (int i = 0; i < ncb; i++) if (cbs[i].state == 1) { [z_cb[i] endCommandBuffer]; cbs[i].state = 2; }
            for (int i = 0; i < ncb; i++)
                if (cbs[i].state == 2) { id<MTL4CommandBuffer> one = z_cb[i]; [z_q[cbs[i].queue] commit:&one count:1]; }
            for (int q = 0; q < 2; q++) {
                [z_q[q] signalEvent:z_drain[q] value:++z_drain_value[q]];
                if (![z_drain[q] waitUntilSignaledValue:z_drain_value[q] timeoutMS:5000]) {
                    fprintf(stderr, "fuzz_mtl4: queue %d did not drain in 5 s\n", q);
                    abort();
                }
            }
            fencepost_flush();
        }
    }
    return 0;
}
