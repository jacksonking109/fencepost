/* Fuzzes fencepost's hook layer: each input is a short program of Metal operations, run on real
 * Metal objects with fencepost's hooks installed (same translation unit, so ASan/UBSan and coverage
 * see fencepost's code).
 *
 * Every generated program is valid Metal and cannot hang the GPU:
 *  - each encoder is created, filled and ended in one operation, so none is left open;
 *  - fence wait and update in one encoder always use different fences, and each queue has its own
 *    fences (a fence orders work within one queue only; the validation layer does not catch this);
 *  - an event wait only asks for a value whose signal sits in an already committed command buffer;
 *    each event is signalled from one queue only, and the signal is encoded at commit time, so the
 *    values rise in commit order (= execution order on that queue) and the event never goes down;
 *  - no shared-event gates; at the end every command buffer is committed and waited on.
 * A sanitizer report in fencepost code, or a hang (libFuzzer -timeout), is a finding.
 * Run with MTL_DEBUG_LAYER=1: a validation abort means this generator made invalid Metal. */
#define FENCEPOST_FUZZ
#define FENCEPOST_TEST_HOOKS
#include "../src/fencepost.m"

enum { MAX_CBS = 8, MAX_OPS = 32, NTEX = 4, NBUF = 3, NFENCE = 3, NEVENT = 2 };

static id<MTLDevice> z_dev;
static id<MTLCommandQueue> z_q[2];
static id<MTLTexture> z_tex[NTEX];          /* 0,1 tracked; 2,3 untracked */
static id<MTLBuffer> z_buf[NBUF];           /* 0 tracked; 1,2 untracked */
static id<MTLFence> z_fence[2][NFENCE];   /* per queue */
static id<MTLSharedEvent> z_event[NEVENT];  /* event i is signalled only from queue i */
static uint64_t z_event_next[NEVENT];       /* next value to signal; values only grow across runs */
static id<MTLComputePipelineState> z_cpso;
static id<MTLRenderPipelineState> z_rpso;

static const char *k_shaders =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = i; }\n"
    "vertex float4 v(uint id [[vertex_id]]) { return float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0, 1); }\n"
    "fragment float4 f() { return float4(0.25, 0.5, 0.75, 1); }\n";

typedef struct { const uint8_t *p; size_t n; } input;
static unsigned take(input *in, unsigned range)   /* 0..range-1; 0 once the input runs out */
{
    if (!in->n || range <= 1) return 0;
    unsigned v = *in->p++ % range;
    in->n--;
    return v;
}

typedef struct {
    id<MTLCommandBuffer> cb;
    int queue, committed, signal;   /* signal: encode this queue's event signal at commit */
} cbslot;

static uint64_t z_safe[NEVENT];    /* highest value signalled by a committed cb */

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    mkdir("/tmp/fpfuzz", 0700);
    setenv("FENCEPOST_LOG", "/tmp/fpfuzz/log.txt", 0);
    setenv("FENCEPOST_TRACE", "/tmp/fpfuzz/ring", 0);
    setenv("FENCEPOST_RING", "3", 0);
    setenv("FENCEPOST_RING_MB", "8", 0);
    setenv("FENCEPOST_TRIGGER_FILE", "", 0);
    setenv("FENCEPOST_MAX_REPORTS", "5", 0);
    fp_init();
    @autoreleasepool {
        z_dev = [fp_MTLCreateSystemDefaultDevice() retain];
        if (!z_dev) abort();
        for (int i = 0; i < 2; i++) z_q[i] = [z_dev newCommandQueue];
        for (int i = 0; i < NTEX; i++) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModePrivate;
            d.hazardTrackingMode = i < 2 ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
            z_tex[i] = [z_dev newTextureWithDescriptor:d];
        }
        for (int i = 0; i < NBUF; i++)
            z_buf[i] = [z_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate |
                        (i ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked)];
        for (int q = 0; q < 2; q++) for (int i = 0; i < NFENCE; i++) z_fence[q][i] = [z_dev newFence];
        for (int i = 0; i < NEVENT; i++) { z_event[i] = [z_dev newSharedEvent]; z_event_next[i] = 1; }
        NSError *error = nil;
        id<MTLLibrary> lib = [z_dev newLibraryWithSource:@(k_shaders) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); abort(); }
        z_cpso = [z_dev newComputePipelineStateWithFunction:[[lib newFunctionWithName:@"k"] autorelease] error:&error];
        MTLRenderPipelineDescriptor *rd = [[[MTLRenderPipelineDescriptor alloc] init] autorelease];
        rd.vertexFunction = [[lib newFunctionWithName:@"v"] autorelease];
        rd.fragmentFunction = [[lib newFunctionWithName:@"f"] autorelease];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        z_rpso = [z_dev newRenderPipelineStateWithDescriptor:rd error:&error];
        if (!z_cpso || !z_rpso) { NSLog(@"%@", error); abort(); }
        [lib release];
    }
    return 0;
}

static NSString *label(input *in)
{
    unsigned n = take(in, 24);
    char bytes[24];
    for (unsigned i = 0; i < n; i++) bytes[i] = (char)take(in, 256);
    /* Latin-1 accepts every byte, so labels carry arbitrary code points, controls included. */
    return [[[NSString alloc] initWithBytes:bytes length:n encoding:NSISOLatin1StringEncoding] autorelease];
}

/* Pick two different fences (or none) for one encoder's wait and update. */
static void fences(input *in, int queue, id<MTLFence> *wait, id<MTLFence> *update)
{
    unsigned w = take(in, NFENCE + 1), u = take(in, NFENCE + 1);
    *wait = w ? z_fence[queue][w - 1] : nil;
    *update = u && u != w ? z_fence[queue][u - 1] : nil;
}

static void op_render(input *in, id<MTLCommandBuffer> cb, int queue)
{
    unsigned target = take(in, NTEX), other = (target + 1 + take(in, NTEX - 1)) % NTEX;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = z_tex[target];
    rp.colorAttachments[0].loadAction = (MTLLoadAction)take(in, 3);      /* DontCare, Load, Clear */
    rp.colorAttachments[0].storeAction = take(in, 2) ? MTLStoreActionStore : MTLStoreActionDontCare;
    id<MTLFence> wait, update;
    fences(in, queue, &wait, &update);
    MTLRenderStages stages[] = { MTLRenderStageVertex, MTLRenderStageFragment,
                                 MTLRenderStageVertex | MTLRenderStageFragment };
    if (take(in, 2)) {
        id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
        if (take(in, 2)) pe.label = label(in);
        unsigned subs = 1 + take(in, 3);
        for (unsigned i = 0; i < subs; i++) {
            id<MTLRenderCommandEncoder> e = [pe renderCommandEncoder];
            if (i == 0 && wait) [e waitForFence:wait beforeStages:stages[take(in, 3)]];
            if (take(in, 2)) { [e setRenderPipelineState:z_rpso]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
            if (take(in, 2)) [e useResource:z_tex[other] usage:MTLResourceUsageRead stages:stages[take(in, 3)]];
            if (i == subs - 1 && update) [e updateFence:update afterStages:stages[take(in, 3)]];
            [e endEncoding];
        }
        [pe endEncoding];
        return;
    }
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (take(in, 2)) e.label = label(in);
    if (wait) [e waitForFence:wait beforeStages:stages[take(in, 3)]];
    if (take(in, 2)) { [e setRenderPipelineState:z_rpso]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
    if (take(in, 2)) [e useResource:z_tex[other] usage:MTLResourceUsageRead stages:stages[take(in, 3)]];
    if (take(in, 2)) [e useResource:z_buf[take(in, NBUF)] usage:MTLResourceUsageRead stages:stages[take(in, 3)]];
    if (take(in, 2)) fencepost_exempt(e);
    if (update) [e updateFence:update afterStages:stages[take(in, 3)]];
    [e endEncoding];
}

static void op_compute(input *in, id<MTLCommandBuffer> cb, int queue)
{
    id<MTLFence> wait, update;
    fences(in, queue, &wait, &update);
    id<MTLComputeCommandEncoder> e = take(in, 2) ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                                 : [cb computeCommandEncoder];
    if (take(in, 2)) e.label = label(in);
    if (wait) [e waitForFence:wait];
    if (take(in, 2)) {
        [e setComputePipelineState:z_cpso];
        [e setBuffer:z_buf[take(in, NBUF)] offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(64 * (1 + take(in, 16)), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    if (take(in, 2)) [e useResource:z_tex[take(in, NTEX)] usage:take(in, 2) ? MTLResourceUsageRead : MTLResourceUsageWrite];
    if (take(in, 2)) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (update) [e updateFence:update];
    [e endEncoding];
}

static void op_blit(input *in, id<MTLCommandBuffer> cb, int queue)
{
    id<MTLFence> wait, update;
    fences(in, queue, &wait, &update);
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    if (take(in, 2)) e.label = label(in);
    if (wait) [e waitForFence:wait];
    switch (take(in, 3)) {
    case 0: {
        NSUInteger off = 4 * take(in, 512), len = 4 * (1 + take(in, 256));
        if (off + len > 4096) len = 4096 - off;
        if (len) [e fillBuffer:z_buf[take(in, NBUF)] range:NSMakeRange(off, len) value:(uint8_t)take(in, 256)];
        break;
    }
    case 1: {
        unsigned a = take(in, NTEX), b = (a + 1 + take(in, NTEX - 1)) % NTEX;
        [e copyFromTexture:z_tex[a] toTexture:z_tex[b]];
        break;
    }
    case 2: {
        unsigned a = take(in, NBUF), b = (a + 1 + take(in, NBUF - 1)) % NBUF;
        NSUInteger len = 16 * (1 + take(in, 64));
        [e copyFromBuffer:z_buf[a] sourceOffset:0 toBuffer:z_buf[b] destinationOffset:4096 - len size:len];
        break;
    }
    }
    if (update) [e updateFence:update];
    [e endEncoding];
}

static void commit(cbslot *s)
{
    if (s->committed || !s->cb) return;
    if (s->signal) {
        uint64_t v = z_event_next[s->queue]++;
        [s->cb encodeSignalEvent:z_event[s->queue] value:v];
        z_safe[s->queue] = v;
    }
    [s->cb commit];
    s->committed = 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    @autoreleasepool {
        input in = { data, size };
        cbslot cbs[MAX_CBS];
        int ncb = 0;
        memset(cbs, 0, sizeof cbs);
        for (int i = 0; i < NEVENT; i++) z_safe[i] = z_event[i].signaledValue;

        for (int op = 0; op < MAX_OPS && in.n; op++) {
            unsigned kind = take(&in, 12);
            if (kind == 0 || ncb == 0) {               /* new command buffer */
                if (ncb == MAX_CBS) continue;
                cbslot *s = &cbs[ncb++];
                s->queue = (int)take(&in, 2);
                s->cb = take(&in, 2) ? [z_q[s->queue] commandBuffer] : [z_q[s->queue] commandBufferWithUnretainedReferences];
                if (take(&in, 2)) s->cb.label = label(&in);
                continue;
            }
            cbslot *s = &cbs[take(&in, (unsigned)ncb)];
            if (!s->cb) continue;                       /* dropped */
            int open = !s->committed;
            switch (kind) {
            case 1: if (open) op_render(&in, s->cb, s->queue); break;
            case 2: if (open) op_compute(&in, s->cb, s->queue); break;
            case 3: if (open) op_blit(&in, s->cb, s->queue); break;
            case 4:                                       /* signal this queue's event */
                if (open) s->signal = 1;
                break;
            case 5: {                                     /* wait for a value already committed */
                int e = (int)take(&in, NEVENT);
                if (open && z_safe[e]) [s->cb encodeWaitForEvent:z_event[e] value:1 + take(&in, (unsigned)z_safe[e])];
                break;
            }
            case 6: commit(s); break;
            case 7:
                if (s->committed) { if (take(&in, 2)) [s->cb waitUntilScheduled]; else [s->cb waitUntilCompleted]; }
                break;
            case 8: if (open) fencepost_frame(s->cb); break;
            case 9: if (open) fencepost_barrier(s->cb); break;
            case 10: if (take(&in, 4) == 0) fencepost_trigger("fuzz"); else fencepost_flush(); break;
            case 11: if (open && take(&in, 2)) s->cb = nil; break;   /* drop without committing */
            }
        }
        for (int i = 0; i < ncb; i++) commit(&cbs[i]);
        for (int i = 0; i < ncb; i++) if (cbs[i].cb) [cbs[i].cb waitUntilCompleted];
        fencepost_flush();
    }
    return 0;
}
