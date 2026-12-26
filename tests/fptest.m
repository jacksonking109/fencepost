/* fencepost self-test: small Metal programs with and without the synchronisation they
 * need, each with the number of races fencepost must report. No shaders: render passes
 * that clear, compute encoders that declare resources with useResource, blits.
 *
 *   DYLD_INSERT_LIBRARIES=out/libfencepost.dylib out/fptest
 *
 * Command buffers that must stay in flight wait on a "gate" event the CPU opens at the end. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> q1, q2;
static NSMutableArray *gates, *cbs;
static int (*fp_stats)(long *, int);
static void (*fp_flush)(void);
static void (*fp_barrier)(id);
static void (*fp_exempt)(id);
static void (*fp_frame)(id);
static long base[4];
enum { S_RACE = 0, S_POSS = 1, S_ORDER = 15, S_PARTIAL = 17,   /* fencepost's counter indices */
       S_FRAMES = 22, S_FRAME_ENC = 23, S_FRAME_CHAIN = 24, S_GPU_IDLE = 25,
       S_INDIRECT = 31, S_INDIRECT_EMPTY = 32, S_INDIRECT_ACC = 33 };
static int fails, total;
static id<MTLTexture> scratch;   /* tracked: a render target for passes that only read */

static id<MTLTexture> tex(int untracked, int levels)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:64 height:64 mipmapped:levels > 1];
    d.mipmapLevelCount = levels;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
    return [dev newTextureWithDescriptor:d];
}
static id<MTLTexture> level_view(id<MTLTexture> t, NSUInteger level)
{
    return [t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D
                                     levels:NSMakeRange(level, 1) slices:NSMakeRange(0, 1)];
}
static id<MTLBuffer> buf(void)
{
    return [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
}

static id<MTLCommandBuffer> newcb(id<MTLCommandQueue> q, int gated)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (gated) {
        id<MTLSharedEvent> g = [dev newSharedEvent];
        [gates addObject:g];
        [cb encodeWaitForEvent:g value:1];
    }
    [cbs addObject:cb];
    return cb;
}

/* render pass that clears t and stores it: a write in the fragment stage */
static void rclear(id<MTLCommandBuffer> cb, id<MTLTexture> t, id<MTLFence> upd, MTLRenderStages after,
                   id<MTLFence> wait, MTLRenderStages before)
{
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (wait) [e waitForFence:wait beforeStages:before];
    if (upd) [e updateFence:upd afterStages:after];
    [e endEncoding];
}
/* render pass that reads r in the given stages (target: a tracked scratch texture) */
static void ruse(id<MTLCommandBuffer> cb, id r, MTLRenderStages stages, id<MTLFence> wait, MTLRenderStages before)
{
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = scratch;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (wait) [e waitForFence:wait beforeStages:before];
    [e useResource:r usage:MTLResourceUsageRead stages:stages];
    [e endEncoding];
}
static void cuse(id<MTLCommandBuffer> cb, id r, MTLResourceUsage u, id<MTLFence> wait, id<MTLFence> upd)
{
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (wait) [e waitForFence:wait];
    [e useResource:r usage:u];
    if (upd) [e updateFence:upd];
    [e endEncoding];
}
static void bfill(id<MTLCommandBuffer> cb, id<MTLBuffer> b, NSUInteger off, NSUInteger len, id<MTLFence> wait, id<MTLFence> upd)
{
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    if (wait) [e waitForFence:wait];
    if (b) [e fillBuffer:b range:NSMakeRange(off, len) value:0];
    if (upd) [e updateFence:upd];
    [e endEncoding];
}

/* The verdict is in: let the gated command buffers go. Metal times out a wait after about 5 seconds, and
 * ignores a queue that has had too many errors. While g_hold is set, a new gate holds q1 and q2, so that no test
 * passes only because its first command buffer had completed. */
static int g_hold = 1;
static void open_gates(void)
{
    for (id<MTLSharedEvent> g in gates) if (g.signaledValue < 1) g.signaledValue = 1;
    [gates removeAllObjects];
    if (g_hold) { [newcb(q1, 1) commit]; [newcb(q2, 1) commit]; }
}

static void check4(const char *name, long want_races, long want_possible, long want_order, long want_partial)
{
    long s[40];
    const int idx[4] = { S_RACE, S_POSS, S_ORDER, S_PARTIAL };
    const long want[4] = { want_races, want_possible, want_order, want_partial };
    long got[4];
    int ok = 1;
    fp_flush();
    fp_stats(s, 40);
    for (int i = 0; i < 4; i++) { got[i] = s[idx[i]] - base[i]; base[i] = s[idx[i]]; if (got[i] != want[i]) ok = 0; }
    total++;
    if (!ok) fails++;
    fprintf(stderr, "%s %-58s races %ld/%ld, possible %ld/%ld, order %ld/%ld, partial %ld/%ld (got/want)\n\n",
            ok ? "[ok]  " : "[FAIL]", name, got[0], want[0], got[1], want[1], got[2], want[2], got[3], want[3]);
    open_gates();
}
#define check(name, r, p) check4(name, r, p, 0, 0)

/* frames finished since the last call, and the encoders and longest chain of the last one */
static void checkframe(const char *name, long want_frames, long want_enc, long want_chain)
{
    static long frames0;
    long s[40];
    fp_flush();
    fp_stats(s, 40);
    long got = s[S_FRAMES] - frames0;
    frames0 = s[S_FRAMES];
    int ok = got == want_frames && s[S_FRAME_ENC] == want_enc && s[S_FRAME_CHAIN] == want_chain;
    total++;
    if (!ok) fails++;
    fprintf(stderr, "%s %-58s frames %ld/%ld, encoders %ld/%ld, chain %ld/%ld (got/want)\n\n", ok ? "[ok]  " : "[FAIL]",
            name, got, want_frames, s[S_FRAME_ENC], want_enc, s[S_FRAME_CHAIN], want_chain);
    open_gates();
}

#define MAIN_VIS 0
#define FRAG MTLRenderStageFragment
#define VERT MTLRenderStageVertex
#define RD MTLResourceUsageRead

static int attachment_tests(void)
{
    MTLTextureDescriptor *depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
        width:64 height:64 mipmapped:NO];
    depthDesc.usage = MTLTextureUsageRenderTarget;
    depthDesc.storageMode = MTLStorageModePrivate;
    depthDesc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    MTLTextureDescriptor *msaaDesc = [depthDesc copy];
    msaaDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    msaaDesc.textureType = MTLTextureType2DMultisample;
    msaaDesc.sampleCount = 4;
    const struct {
        const char *name;
        MTLStoreAction action;
        BOOL deferred, load, sameResolve;
        long races;
    } cases[] = {
        { "depth clear discard", MTLStoreActionDontCare, NO, NO, NO, 0 },
        { "depth clear store", MTLStoreActionStore, NO, NO, NO, 1 },
        { "depth clear deferred discard", MTLStoreActionDontCare, YES, NO, NO, 0 },
        { "depth clear deferred store", MTLStoreActionStore, YES, NO, NO, 1 },
        { "depth load deferred discard still reads", MTLStoreActionDontCare, YES, YES, NO, 1 },
        { "MSAA resolve to separate targets", MTLStoreActionMultisampleResolve, NO, NO, NO, 0 },
        { "deferred MSAA resolve to separate targets", MTLStoreActionMultisampleResolve, YES, NO, NO, 0 },
        { "deferred MSAA resolve writes the target", MTLStoreActionMultisampleResolve, YES, NO, YES, 1 },
    };
    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) {
        BOOL resolve = cases[i].action == MTLStoreActionMultisampleResolve;
        id<MTLTexture> target = [dev newTextureWithDescriptor:resolve ? msaaDesc : depthDesc];
        id<MTLTexture> resolveA = resolve ? tex(1, 1) : nil;
        id<MTLTexture> resolveB = resolve && !cases[i].sameResolve ? tex(1, 1) : resolveA;
        id<MTLCommandBuffer> cb = [q1 commandBuffer];
        if (!target || !cb || (resolve && (!resolveA || !resolveB))) return 1;
        for (int pass = 0; pass < 2; pass++) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            MTLRenderPassAttachmentDescriptor *att = resolve ? rp.colorAttachments[0] : rp.depthAttachment;
            BOOL load = pass && cases[i].load;
            BOOL deferred = cases[i].deferred && (pass || !cases[i].load);
            MTLStoreAction action = !pass && cases[i].load ? MTLStoreActionStore : cases[i].action;
            att.texture = target;
            att.resolveTexture = pass ? resolveB : resolveA;
            att.loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear;
            att.storeAction = deferred ? MTLStoreActionUnknown : action;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            if (!enc) return 1;
            if (deferred && resolve) [enc setColorStoreAction:action atIndex:0];
            if (deferred && !resolve) [enc setDepthStoreAction:action];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s: status %lu, %s\n", cases[i].name, (unsigned long)cb.status, cb.error.description.UTF8String ?: "no error");
            return 1;
        }
        check(cases[i].name, cases[i].races, 0);
        if (resolveB != resolveA) [resolveB release];
        [resolveA release];
        [target release];
    }
    [msaaDesc release];
    return 0;
}

int main(void)
{
    @autoreleasepool {
        fp_stats = (int (*)(long *, int))dlsym(RTLD_DEFAULT, "fencepost_stats");
        fp_flush = (void (*)(void))dlsym(RTLD_DEFAULT, "fencepost_flush");
        fp_barrier = (void (*)(id))dlsym(RTLD_DEFAULT, "fencepost_barrier");
        fp_exempt = (void (*)(id))dlsym(RTLD_DEFAULT, "fencepost_exempt");
        fp_frame = (void (*)(id))dlsym(RTLD_DEFAULT, "fencepost_frame");
        if (!fp_stats || !fp_flush || !fp_barrier || !fp_exempt || !fp_frame) {
            fprintf(stderr, "fencepost is not loaded: run with DYLD_INSERT_LIBRARIES=out/libfencepost.dylib\n");
            return 2;
        }
        dev = MTLCreateSystemDefaultDevice();
        q1 = [dev newCommandQueue];
        q2 = [dev newCommandQueue];
        gates = [NSMutableArray array];
        cbs = [NSMutableArray array];
        scratch = tex(0, 1);
        id<MTLCommandBuffer> a, b;
        id<MTLTexture> t;
        id<MTLFence> f, f2;
        id<MTLSharedEvent> ev;
        id<MTLBuffer> bb;

        /* a command buffer that completed before the next was committed orders them */
        t = tex(1, 1);
        a = newcb(q1, 0); rclear(a, t, nil, 0, nil, 0); [a commit];
        [a waitUntilScheduled];
        [a waitUntilCompleted];
        usleep(50000);   /* let the completed handlers run */
        b = newcb(q1, 0); cuse(b, t, RD, nil, nil); [b commit]; [b waitUntilCompleted];
        check("completed before commit: ordered", 0, 0);

        t = tex(1, 1);
        a = newcb(q1, 0); rclear(a, t, nil, 0, nil, 0); cuse(a, t, RD, nil, nil); [a commit];
        check("render writes, compute reads, no fence", 1, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, FRAG, nil, 0); cuse(a, t, RD, f, nil); [a commit];
        check("render writes, fence, compute reads", 0, 0);

        t = tex(1, 1); f = [dev newFence]; f2 = [dev newFence];
        a = newcb(q1, 0); bfill(a, nil, 0, 0, nil, f2); rclear(a, t, f, FRAG, nil, 0); cuse(a, t, RD, f2, nil); [a commit];
        check("reader waits on the wrong fence", 1, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, VERT, nil, 0); cuse(a, t, RD, f, nil); [a commit];
        check("fence updated after vertex only; write is in fragment", 1, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, FRAG, nil, 0); ruse(a, t, VERT, f, FRAG); [a commit];
        check("vertex-stage read, wait only before fragment", 1, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, FRAG, nil, 0); ruse(a, t, FRAG, f, FRAG); [a commit];
        check("fragment-stage read, wait before fragment", 0, 0);

        t = tex(1, 1);
        a = newcb(q1, 0); cuse(a, t, RD, nil, nil); rclear(a, t, nil, 0, nil, 0); [a commit];
        check("compute reads, render overwrites, no fence (WAR)", 1, 0);

        bb = buf();
        a = newcb(q1, 0); bfill(a, bb, 0, 256, nil, nil); bfill(a, bb, 128, 256, nil, nil); [a commit];
        check("two fills overlap, no fence (WAW)", 1, 0);

        bb = buf();
        a = newcb(q1, 0); bfill(a, bb, 0, 256, nil, nil); bfill(a, bb, 256, 256, nil, nil); [a commit];
        check("two fills, disjoint ranges", 0, 0);

        t = tex(1, 2);
        a = newcb(q1, 0); rclear(a, level_view(t, 0), nil, 0, nil, 0); cuse(a, level_view(t, 1), RD, nil, nil); [a commit];
        check("write mip 0 through a view, read mip 1 through a view", 0, 0);

        t = tex(1, 2);
        a = newcb(q1, 0); rclear(a, level_view(t, 0), nil, 0, nil, 0); cuse(a, level_view(t, 0), RD, nil, nil); [a commit];
        check("write mip 0 through a view, read mip 0 through another", 1, 0);

        t = tex(1, 1); f = [dev newFence]; f2 = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, FRAG, nil, 0); bfill(a, nil, 0, 0, f, f2); cuse(a, t, RD, f2, nil); [a commit];
        check("ordered through a chain of two fences", 0, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); rclear(a, t, f, FRAG, nil, 0); bfill(a, nil, 0, 0, nil, f); cuse(a, t, RD, f, nil); [a commit];
        check("fence re-updated by an unrelated encoder before the wait", 1, 0);

        t = tex(0, 1);
        a = newcb(q1, 0); rclear(a, t, nil, 0, nil, 0); cuse(a, t, RD, nil, nil); [a commit];
        check("tracked texture: Metal orders it, not reported", 0, 0);

        bb = buf();
        a = newcb(q1, 0); cuse(a, bb, RD | MTLResourceUsageWrite, nil, nil); cuse(a, bb, RD | MTLResourceUsageWrite, nil, nil); [a commit];
        check("two read+write declarations, no fence: possible only", 0, 1);

        /* from here q1's command buffers stay in flight */
        t = tex(1, 1);
        a = newcb(q1, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
        b = newcb(q1, 0); cuse(b, t, RD, nil, nil); [b commit];
        check("across command buffers, first still running, no fence", 1, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 1); rclear(a, t, f, FRAG, nil, 0); [a commit];
        b = newcb(q1, 0); cuse(b, t, RD, f, nil); [b commit];
        check("across command buffers with a fence", 0, 0);

        t = tex(1, 1); ev = [dev newSharedEvent];
        a = newcb(q1, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
        b = newcb(q2, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
        check("across queues, event signal then wait", 0, 0);

        t = tex(1, 1); ev = [dev newSharedEvent];
        a = newcb(q1, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
        b = newcb(q2, 0); cuse(b, t, RD, nil, nil); [b commit];
        check("across queues, signal but no wait", 1, 0);

        t = tex(1, 1); ev = [dev newSharedEvent];
        b = newcb(q2, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
        a = newcb(q1, 0); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
        check("across queues, wait committed before the signal", 0, 0);

        /* The producer completes after the waiter is committed but before the signal is: the
         * signal no longer names it, yet it still runs before the signal and so before the read. */
        {   /* fresh queues: q1 and q2 hold gated work until the end, and a waitUntilCompleted
             * behind it would never return */
            id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            ((id<MTLSharedEvent>)gates.lastObject).signaledValue = 1;   /* a's gate */
            [a waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            a = newcb(qa, 0); [a encodeSignalEvent:ev value:1]; [a commit];
            check("across queues, producer done between the wait and the signal", 0, 0);
        }

        /* The CPU sets the value the consumer waits for, after the producer completed: the
         * consumer runs after the set, so after the producer. Set first, they can overlap. */
        {
            id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            ((id<MTLSharedEvent>)gates.lastObject).signaledValue = 1;   /* a's gate */
            [a waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            ev.signaledValue = 1;
            check("CPU sets the waited value after the producer completed", 0, 0);

            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            ev.signaledValue = 1;   /* a is still held by its gate */
            check("CPU sets the waited value while the producer runs", 1, 0);

            /* The consumer is committed but held behind an uncommitted command buffer on its queue
             * when the CPU sets the value: fencepost has not taken it in yet. Fresh queues: the
             * control above leaves a gated command buffer on qa until the end. */
            qa = [dev newCommandQueue]; qb = [dev newCommandQueue];
            id<MTLCommandBuffer> hold = [qb commandBuffer];
            [hold enqueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
            ((id<MTLSharedEvent>)gates.lastObject).signaledValue = 1;   /* a's gate */
            [a waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            ev.signaledValue = 1;
            [hold commit];
            check("CPU sets the waited value while the consumer is held behind its queue", 0, 0);

            /* The same hold with no event: the reader cannot start before hold is committed. */
            for (int running = 0; running < 2; running++) {
                hold = [qb commandBuffer];
                [hold enqueue];
                t = tex(1, 1);
                b = newcb(qb, 0); cuse(b, t, RD, nil, nil); [b commit];
                a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
                if (!running) {
                    ((id<MTLSharedEvent>)gates.lastObject).signaledValue = 1;   /* a's gate */
                    [a waitUntilCompleted];
                    usleep(50000);   /* let the completed handlers run */
                }
                [hold commit];
                check(running ? "held reader let go while the writer still runs"
                              : "held reader let go after the writer completed", running, 0);
            }
        }

        /* A waiter's completion is passed back to the signal that released it and to the work
         * before that signal, even while the signalling command buffer itself is still running. */
        {
            id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue], qc = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            id<MTLSharedEvent> hold = [dev newSharedEvent];
            [gates addObject:hold];
            a = newcb(qa, 0); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1];
            [a encodeWaitForEvent:hold value:1]; [a commit];   /* still running after the signal */
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, tex(1, 1), RD, nil, nil); [b commit];
            [b waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
            check("a waiter completed: the work before its signal is done", 0, 0);
            hold.signaledValue = 1;

            /* Control: the CPU set the value, so the waiter's completion says nothing of the
             * producer, which is still held by its gate. */
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, tex(1, 1), RD, nil, nil); [b commit];
            ev.signaledValue = 1;
            [b waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
            check("a waiter released by the CPU: the producer is not done", 1, 0);

            /* Control: the waiter is bound to the signal (analysed first), then the CPU sets the
             * value with no commit in between, so the set and the completion share a tick. */
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
            fp_flush();
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, tex(1, 1), RD, nil, nil); [b commit];
            fp_flush();
            ev.signaledValue = 1;
            [b waitUntilCompleted];
            usleep(50000);   /* let the completed handlers run */
            b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
            check("a waiter bound to the signal, released by the CPU: not done", 1, 0);

            /* The CPU saw the value (waitUntilSignaledValue): the one signal that reaches it has run,
             * and the work before it. qb and qc are free again; qa stays held. */
            for (int k = 0; k < 3; k++) {
                t = tex(1, 1); ev = [dev newSharedEvent];
                id<MTLSharedEvent> mid = [dev newSharedEvent];
                [gates addObject:mid];
                id<MTLCommandBuffer> p = newcb(qb, 0); rclear(p, t, nil, 0, nil, 0);
                [p encodeSignalEvent:ev value:1]; [p encodeWaitForEvent:mid value:1]; [p commit];
                if (k == 1) { b = newcb(qc, 0); [b encodeSignalEvent:ev value:1]; [b commit]; }
                if (k == 2) ev.signaledValue = 1;
                [ev waitUntilSignaledValue:1 timeoutMS:5000];
                b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
                check(k == 0 ? "the CPU saw the value: the work before its one signal is done"
                      : k == 1 ? "the CPU saw the value, signalled by two queues: neither is known done"
                               : "the CPU saw the value it had set itself: the producer is not known done",
                      k == 0 ? 0 : 1, 0);
                mid.signaledValue = 1;
                [p waitUntilCompleted];
            }

            /* Set before the signal is even committed, the higher value is what the CPU sees: the work is not done. */
            {
                t = tex(1, 1); ev = [dev newSharedEvent];
                id<MTLSharedEvent> mid = [dev newSharedEvent];
                [gates addObject:mid];
                ev.signaledValue = 2;
                b = newcb(qb, 0); [b encodeWaitForEvent:mid value:1]; [b commit];   /* holds the queue */
                id<MTLCommandBuffer> p = newcb(qb, 0); rclear(p, t, nil, 0, nil, 0);
                [p encodeSignalEvent:ev value:1]; [p commit];
                [ev waitUntilSignaledValue:1 timeoutMS:5000];
                b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
                check("the CPU had set higher before the signal was committed: it is not known done", 1, 0);
                mid.signaledValue = 1;
                [p waitUntilCompleted];
            }

            /* The CPU sets a higher value once the signal has run. Values only rise, so the signal still got to 1
             * first: a waiter for 1 that completes, or a CPU wait for 1, shows that the work before it is done. */
            for (int k = 0; k < 2; k++) {
                t = tex(1, 1); ev = [dev newSharedEvent];
                id<MTLSharedEvent> mid = [dev newSharedEvent];
                [gates addObject:mid];
                id<MTLCommandBuffer> p = newcb(qb, 0); rclear(p, t, nil, 0, nil, 0);
                [p encodeSignalEvent:ev value:1]; [p encodeWaitForEvent:mid value:1]; [p commit];
                for (int i = 0; i < 5000 && ev.signaledValue < 1; i++) usleep(1000);
                if (ev.signaledValue < 1) check("setup: the signal of 1 ran before the CPU set 2", -1, 0);
                ev.signaledValue = 2;
                if (k) [ev waitUntilSignaledValue:1 timeoutMS:5000];
                else {
                    b = newcb(qa, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, tex(1, 1), RD, nil, nil); [b commit];
                    [b waitUntilCompleted];
                    usleep(50000);   /* let the completed handlers run */
                }
                b = newcb(qc, 0); cuse(b, t, RD, nil, nil); [b commit];
                check(k ? "the CPU saw the value, then set higher: its signal came first"
                        : "a waiter completed after a higher CPU set: its signal came first", 0, 0);
                mid.signaledValue = 1;
                [p waitUntilCompleted];
            }
        }

        /* The signal is 1,100 encoders after the producer, more than a declared barrier looks
         * back over: it still follows the producer. */
        {
            id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0);
            for (int i = 0; i < 1100; i++) [[a computeCommandEncoder] endEncoding];
            [a encodeSignalEvent:ev value:1]; [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            check("event signal 1,100 encoders after the producer", 0, 0);

            /* R6: a reader analysed at commit and held is followed by 520
             * chained readers and a write on qb. The full read list must keep the unordered reader. */
            id<MTLTexture> t2 = tex(1, 1);
            id<MTLFence> chain = [dev newFence];
            a = newcb(qa, 1); cuse(a, t2, RD, nil, nil); [a commit];
            b = newcb(qb, 0);
            for (int i = 0; i < 520; i++) cuse(b, t2, RD, i ? chain : nil, chain);
            cuse(b, t2, MTLResourceUsageWrite, chain, nil); [b commit];
            check("a held reader pushed out of a full resource history by 520 chained readers", 1, 0);

            /* Placement heaps: resources placed over the same memory alias. */
            MTLResourceOptions popt = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
            MTLSizeAndAlign bsa = [dev heapBufferSizeAndAlignWithLength:4096 options:popt];
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                          width:64 height:64 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            MTLSizeAndAlign tsa = [dev heapTextureSizeAndAlignWithDescriptor:td];
            NSUInteger step = MAX(MAX(bsa.size, bsa.align), MAX(tsa.size, tsa.align));
            step = (step + tsa.align - 1) / tsa.align * tsa.align;
            step = (step + bsa.align - 1) / bsa.align * bsa.align;
            for (int k = 0; k < 6; k++) {
                MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                hd.type = MTLHeapTypePlacement;
                hd.storageMode = MTLStorageModePrivate;
                hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                hd.size = 2 * step;
                id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
                id<MTLBuffer> pa = [heap newBufferWithLength:4096 options:popt offset:0];
                id<MTLBuffer> pb = [heap newBufferWithLength:4096 options:popt offset:k == 1 ? step : 0];
                id<MTLTexture> ta = [heap newTextureWithDescriptor:td offset:0];
                id<MTLTexture> tb = [heap newTextureWithDescriptor:td offset:0];
                if (!heap || !pa || !pb || !ta || !tb) { fprintf(stderr, "fptest: placement heap setup failed\n"); exit(1); }
                id<MTLFence> f = [dev newFence];
                a = newcb(qa, 1);
                if (k == 0 || k == 1) bfill(a, pa, 0, 4096, nil, nil);
                if (k == 2) { bfill(a, pa, 0, 4096, nil, f); bfill(a, pb, 0, 4096, f, nil); }
                if (k == 3) cuse(a, ta, MTLResourceUsageWrite, nil, nil);
                if (k == 4) bfill(a, pa, 0, 4096, nil, nil);
                if (k == 5) bfill(a, pa, 0, 4096, nil, nil);
                [a commit];
                b = newcb(qb, 0);
                if (k == 0 || k == 1) bfill(b, pb, 0, 4096, nil, nil);
                if (k == 3) cuse(b, tb, MTLResourceUsageWrite, nil, nil);
                if (k == 4) cuse(b, ta, MTLResourceUsageWrite, nil, nil);
                if (k == 5) bfill(b, pa, 0, 4096, nil, nil);
                [b commit];
                static const char *const names[] = {
                    "two buffers placed over the same heap memory, unordered",
                    "control: two buffers placed apart in one heap",
                    "control: aliased buffers ordered by a fence",
                    "two textures placed over the same heap memory, unordered",
                    "a buffer and a texture placed over the same memory",
                    "one placed buffer written twice: reported once" };
                check(names[k], k == 1 || k == 2 ? 0 : 1, 0);
            }
        }

        /* Which signal releases a wait. An event's value only rises, so the lowest satisfying value
         * is reached first, whichever was committed first; the CPU value counts too. */
        {
            id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue], qc = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qb, 0); [a encodeWaitForEvent:ev value:1]; cuse(a, t, MTLResourceUsageWrite, nil, nil);
            [a encodeSignalEvent:ev value:2]; [a commit];
            b = newcb(qc, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            a = newcb(qa, 0); [a encodeSignalEvent:ev value:1]; [a commit];
            check("two waits released by the same signal; a higher one committed first", 1, 0);

            t = tex(1, 1); ev = [dev newSharedEvent];
            ev.signaledValue = 1;
            a = newcb(qa, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
            b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            check("the CPU set the waited value before the GPU signal was committed", 1, 0);

            id<MTLSharedEvent> e2 = [dev newSharedEvent];
            id<MTLCommandQueue> qd = [dev newCommandQueue], qe = [dev newCommandQueue], qf = [dev newCommandQueue];
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qd, 1); rclear(a, t, nil, 0, nil, 0);
            [a encodeSignalEvent:e2 value:1]; [a encodeSignalEvent:ev value:1]; [a commit];
            b = newcb(qe, 0); [b encodeWaitForEvent:e2 value:1]; [b encodeSignalEvent:ev value:1]; [b commit];
            b = newcb(qf, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            check("either of two signals may release the wait; both follow the producer", 0, 0);

            /* Only a higher value is known and it has not run: the wait is deferred. Past the
             * pending timeout it binds to that signal rather than going uncertain.
             * The queues above are held until the end, which this case does not mind; reusing them
             * keeps the program within fencepost's 32 tracked queues. */
            t = tex(1, 1); ev = [dev newSharedEvent];
            a = newcb(qd, 1); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:5]; [a commit];
            b = newcb(qe, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil); [b commit];
            for (int k = 0; k < 300; k++) [newcb(qf, 0) commit];
            check("a wait released only by a higher, unrun signal binds at the timeout", 0, 0);
        }

        /* The consumer's own signal is behind its wait. The independent
         * producer is committed immediately, with no CPU wait in between. */
        t = tex(1, 1); ev = [dev newSharedEvent];
        b = newcb(q2, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, t, RD, nil, nil);
        [b encodeSignalEvent:ev value:2]; [b commit];
        a = newcb(q1, 0); rclear(a, t, nil, 0, nil, 0); [a encodeSignalEvent:ev value:1]; [a commit];
        check("wait then signal the same event: use the other queue", 0, 0);

        t = tex(1, 1); f = [dev newFence];
        a = newcb(q1, 0); b = newcb(q1, 0);
        [a enqueue]; [b enqueue];
        cuse(b, t, RD, f, nil); [b commit];   /* committed first, but enqueued second */
        rclear(a, t, f, FRAG, nil, 0); [a commit];
        check("fence resolved in enqueue order, not commit order", 0, 0);

        {   /* the app learns of the completion before fencepost's own handler runs, and drops the fence */
            id<MTLBuffer> done = buf();
            g_hold = 0; open_gates();
            dispatch_semaphore_t known = dispatch_semaphore_create(0);
            a = newcb(q1, 0); bfill(a, done, 0, 64, nil, nil);
            [a addCompletedHandler:^(id<MTLCommandBuffer> cb) { (void)cb; dispatch_semaphore_signal(known); usleep(50000); }];
            [a commit]; dispatch_semaphore_wait(known, DISPATCH_TIME_FOREVER);
            b = newcb(q1, 0); cuse(b, done, RD, nil, nil); [b commit];
            check("completion the app's handler already reported needs no fence", 0, 0);
            done = buf();
            a = newcb(q1, 0); bfill(a, done, 0, 64, nil, nil);
            [a addCompletedHandler:^(id<MTLCommandBuffer> cb) { (void)cb; usleep(50000); }];
            [a commit]; while (a.status < MTLCommandBufferStatusCompleted) usleep(100);
            b = newcb(q1, 0); cuse(b, done, RD, nil, nil); [b commit];
            g_hold = 1;
            check("completion seen in the command buffer's status needs no fence", 0, 0);
        }

        /* declared barriers (fencepost_barrier); each on its own queue, the reads hit a
         * tracked texture so only the ordering is judged */
        id<MTLFence> f0;
        t = tex(1, 1); f = [dev newFence];
        a = newcb([dev newCommandQueue], 0); rclear(a, t, f, FRAG, nil, 0); fp_barrier(a); cuse(a, scratch, RD, f, nil); [a commit];
        check4("barrier, then a wait on the fence the writer updated", 0, 0, 0, 0);

        t = tex(1, 1);
        a = newcb([dev newCommandQueue], 0); rclear(a, t, nil, 0, nil, 0); fp_barrier(a); cuse(a, scratch, RD, nil, nil); [a commit];
        check4("barrier, encoder after it waits for nothing", 0, 0, 1, 0);

        t = tex(1, 1); f0 = [dev newFence]; f = [dev newFence];
        a = newcb([dev newCommandQueue], 0); bfill(a, nil, 0, 0, nil, f0); rclear(a, t, f, FRAG, nil, 0); fp_barrier(a);
        cuse(a, scratch, RD, f, nil); [a commit];
        check4("barrier, after-encoder follows the last one but not the one before", 0, 0, 1, 0);

        t = tex(1, 1); f0 = [dev newFence]; f = [dev newFence];
        a = newcb([dev newCommandQueue], 0); bfill(a, nil, 0, 0, nil, f0); rclear(a, t, f, FRAG, f0, VERT); fp_barrier(a);
        cuse(a, scratch, RD, f, nil); [a commit];
        check4("barrier, everything before chained into the waited fence", 0, 0, 0, 0);

        f = [dev newFence];
        a = newcb([dev newCommandQueue], 0); cuse(a, scratch, RD, nil, f); fp_barrier(a); ruse(a, scratch, VERT, f, FRAG); [a commit];
        check4("barrier, render after it waits only before fragment", 0, 0, 0, 1);

        {   /* an exempt encoder (fencepost_exempt) is not required before a barrier */
            id<MTLCommandBuffer> c = newcb([dev newCommandQueue], 0);
            id<MTLBlitCommandEncoder> e = [c blitCommandEncoder]; fp_exempt(e); [e endEncoding];
            fp_barrier(c); cuse(c, scratch, RD, nil, nil); [c commit];
            check4("barrier after an exempt encoder, nothing waited for", 0, 0, 0, 0);
        }

        t = tex(1, 1); f = [dev newFence];
        { id<MTLCommandQueue> qb = [dev newCommandQueue];
          a = newcb(qb, 1); rclear(a, t, f, FRAG, nil, 0); [a commit];
          b = newcb(qb, 0); fp_barrier(b); cuse(b, scratch, RD, f, nil); [b commit]; }
        check4("barrier at the start of the next command buffer, fenced", 0, 0, 0, 0);

        t = tex(1, 1);
        { id<MTLCommandQueue> qb = [dev newCommandQueue];
          a = newcb(qb, 1); rclear(a, t, nil, 0, nil, 0); [a commit];
          b = newcb(qb, 0); fp_barrier(b); cuse(b, scratch, RD, nil, nil); [b commit]; }
        check4("barrier at the start of the next command buffer, not fenced", 0, 0, 1, 0);

        /* frames (fencepost_frame): the encoders in each, and the longest chain of them the
         * synchronisation forces to run one after another */
        { id<MTLCommandQueue> qf = [dev newCommandQueue];
          id<MTLFence> f1 = [dev newFence], f2 = [dev newFence];
          a = newcb(qf, 0); fp_frame(a); [a commit];   /* ends a frame holding every test above */
          a = newcb(qf, 0); bfill(a, nil, 0, 0, nil, f1); cuse(a, scratch, RD, f1, f2); cuse(a, scratch, RD, f2, nil);
          cuse(a, scratch, RD, nil, nil); fp_frame(a); [a commit]; }
        checkframe("frame: a fenced chain of 3 and one free encoder", 2, 4, 3);

        { id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
          id<MTLSharedEvent> ev = [dev newSharedEvent];
          a = newcb(qa, 0); cuse(a, scratch, RD, nil, nil); cuse(a, scratch, RD, nil, nil);
          [a encodeSignalEvent:ev value:1]; [a commit];
          b = newcb(qb, 0); [b encodeWaitForEvent:ev value:1]; cuse(b, scratch, RD, nil, nil); fp_frame(b); [b commit]; }
        checkframe("frame: two free encoders, then one after an event", 1, 3, 2);

        { id<MTLCommandQueue> qa = [dev newCommandQueue], qb = [dev newCommandQueue];
          id<MTLFence> f1 = [dev newFence];
          a = newcb(qa, 0); bfill(a, nil, 0, 0, nil, f1); cuse(a, scratch, RD, f1, nil); [a commit];
          b = newcb(qb, 0); fp_frame(b); [b commit];   /* the frame ends on another queue */
          a = newcb(qa, 0); cuse(a, scratch, RD, f1, nil); fp_frame(a); [a commit]; }
        checkframe("frame: a fence wait across frames is not part of the chain", 2, 1, 1);

        g_hold = 0; open_gates();
        for (id<MTLCommandBuffer> c in cbs) [c waitUntilCompleted];
        for (id<MTLCommandBuffer> c in cbs)
            if (c.status != MTLCommandBufferStatusCompleted)
                fprintf(stderr, "command buffer %lu of %lu: %s\n", (unsigned long)[cbs indexOfObject:c], (unsigned long)cbs.count,
                        c.error.description.UTF8String ?: "no error");
        {   /* everything has completed: the next commit finds the GPU out of work */
            long s0[32], s1[32];
            usleep(300000);   /* completion handlers run a little after waitUntilCompleted returns */
            fp_stats(s0, 32);
            a = [q1 commandBuffer]; cuse(a, scratch, RD, nil, nil); [a commit]; [a waitUntilCompleted];
            fp_stats(s1, 32);
            long got = s1[S_GPU_IDLE] - s0[S_GPU_IDLE];
            total++; if (got != 1) fails++;
            fprintf(stderr, "%s %-58s idle %ld/1 (got/want)\n\n", got == 1 ? "[ok]  " : "[FAIL]", "commit after the GPU ran dry", got);
        }
        if (@available(macOS 15.0, *)) {   /* coverage: residency sets and useHeap hide accesses */
            long s0[40], s1[40];
            fp_flush(); fp_stats(s0, 40);
            id<MTLBuffer> rb = buf();
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rd error:nil];
            [rd release];
            [rs addAllocation:rb]; [rs commit];
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.size = 65536; hd.storageMode = MTLStorageModePrivate;
            id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
            [hd release];
            id<MTLCommandQueue> qr = q2;   /* fptest has used up fencepost's 32 queue slots by now */
            a = [q1 commandBuffer]; [a useResidencySet:rs]; cuse(a, rb, RD, nil, nil); [a commit];
            b = [q1 commandBuffer];
            { id<MTLComputeCommandEncoder> e = [b computeCommandEncoder]; [e useHeap:heap]; [e endEncoding]; }
            cuse(b, rb, RD, nil, nil); [b commit];
            [qr addResidencySet:rs];
            id<MTLCommandBuffer> c = [qr commandBuffer];
            { id<MTLComputeCommandEncoder> e = [c computeCommandEncoder]; [e endEncoding]; }
            [c commit];
            [a waitUntilCompleted]; [b waitUntilCompleted]; [c waitUntilCompleted];
            [qr removeResidencySet:rs];
            fp_flush(); fp_stats(s1, 40);
            long gi = s1[S_INDIRECT] - s0[S_INDIRECT], ge = s1[S_INDIRECT_EMPTY] - s0[S_INDIRECT_EMPTY];
            long ga = s1[S_INDIRECT_ACC] - s0[S_INDIRECT_ACC];
            int ok = gi == 3 && ge == 2 && ga == 1;
            total++; if (!ok) fails++;
            fprintf(stderr, "%s %-58s indirect %ld/3, none declared %ld/2, accesses %ld/1 (got/want)\n\n",
                    ok ? "[ok]  " : "[FAIL]", "coverage: residency sets (buffer, queue) and useHeap", gi, ge, ga);
        }
        if (attachment_tests()) {
            fprintf(stderr, "fptest: attachment test setup or execution failed\n");
            return 1;
        }
        fprintf(stderr, "fptest: %d/%d passed\n", total - fails, total);
    }
    return fails ? 1 : 0;
}
