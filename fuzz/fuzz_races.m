/* False-positive oracle for fencepost's race detector: every generated Metal program is
 * correctly synchronised BY CONSTRUCTION under fencepost's documented rules (README, tests/fptest.m),
 * so after all command buffers complete and fencepost_flush(), the race, possible, ORDER and
 * partial counters must not have moved. Any rise is a candidate false positive.
 *
 * The sync model is an independent happens-before graph, not a port of fencepost's bitsets:
 *  - two vertices per encoder: V (vertex stage / start of a compute or blit encoder) and
 *    F (fragment stage / end), with V -> F; an edge A -> B means "A's work is over before B's starts";
 *  - a fence wait: (x, stage after which x updated its fence) -> (y, stage y waits before);
 *  - an event signal S (encoded at commit, end of the command buffer): (x, F) -> S for every encoder x
 *    earlier in that queue's execution order; a wait for it: S -> (y, V) for the encoders that follow
 *    the wait in the same command buffer;
 *  - a CPU set K (of a value a command buffer waits for): (x, F) -> K for every encoder x of the command
 *    buffers K waits for (complete, and seen complete by fencepost, before the set) and those before
 *    them on their queue; K-1 -> K; and K -> (y, V) for the encoders after the wait. A path enters K only
 *    from an earlier set, or over edges fencepost passes a completion back along (see reach());
 *  - drain: everything committed, CPU-waited on, and seen completed by fencepost is ordered before
 *    everything committed afterwards (the model is simply reset).
 * An access to an untracked resource is emitted only if plain reachability orders it against every
 * conflicting access already in the program; the planner adds the fence or event wait that does it,
 * and drops the access when no ordering can be added. The model's access set is a superset of what
 * fencepost records (a compute kernel's bound buffer counts as a write; Read|Write counts as a write).
 * Declared barriers (fencepost_barrier) are emitted with full ordering: every later encoder on the
 * queue is ordered, before its vertex stage, after the end of every earlier non-exempt encoder.
 *
 * Valid Metal, cannot hang: an encoder is created, filled and ended in one operation; every encoder
 * has its own fence, per queue; execution order on a queue is creation order (a command buffer is
 * enqueued before the next one on its queue is created), and each command buffer's signal value is
 * reserved at creation, so event values rise. An event wait may ask for the signal of a command buffer
 * not yet committed (input flag 4), and a wait may be released by a CPU set (flag 8), so the wait
 * graph is kept acyclic (dep_cb/dep_cpu): nothing waits for a command buffer or CPU set that waits for
 * it, a waited-for command buffer is never dropped, and drain commits everything, then makes the
 * outstanding CPU sets in order. A CPU wait, and the waits before a CPU set, are made only on command
 * buffers whose every dependency is committed or set. Deviation from fuzz_hooks.m: a "gate" shared event, opened by the CPU
 * unconditionally before any CPU wait, holds a queue's work in flight (as tests/fptest.m does), since
 * otherwise tiny workloads finish before the next commit and hide missing ordering.
 * Not covered: parallel render encoders (fencepost does not follow them), heaps, Metal 4.
 *
 * Env: Z_RACES_MUTATE=1..8 breaks one ordering mechanism on purpose (oracle self-check);
 *      7 sets a CPU slot without waiting for the work it orders, 8 skips waits encoded before their signal;
 *      Z_RACES_RAWWAIT=1 also counts "waitUntilCompleted returned" as an ordering, without waiting
 *      for fencepost's completion handler; Z_RACES_NOGATE=1; Z_RACES_KEEPGOING=1 (count, don't abort);
 *      Z_RACES_DUMP=1 prints every program.
 * Run with MTL_DEBUG_LAYER=1: a validation abort means this generator made invalid Metal. */
#define FENCEPOST_FUZZ
#define FENCEPOST_TEST_HOOKS
#include "../src/fencepost.m"

enum { MAXCB = 10, MAXOPS = 40, MAXN = 48, MAXACC = 8, MAXEVW = 16, MAXBAR = 4, MAXCPU = 6,
       NV = 2 * MAXN + MAXCB + MAXCPU, NW = (NV + 63) / 64,
       R_T0 = 0, R_T1, R_T2, R_T3, R_M, R_B0, R_B1, R_B2, NRES,     /* T0,T1,B0 tracked */
       M_RD = 1, M_WR = 2 };
enum { K_RENDER = 1, K_COMPUTE, K_BLIT };
enum { MUT_FENCE_SAME = 1, MUT_FENCE_CROSS, MUT_EVENT, MUT_UPD_STAGE, MUT_WAIT_STAGE, MUT_DRAIN,
       MUT_CPU_SET, MUT_EARLY_WAIT };

typedef struct { uint8_t res, rw, sf, sl; uint32_t a0, a1; } zacc;
typedef struct {
    int cb, enc, kind, upd, exempt, alive;     /* enc: index in its cb; upd: -1 none, 0 after V, 1 after F */
    int nacc; zacc acc[MAXACC];
    int nwait; struct { int node, before; } wait[MAXN];
} znode;
typedef struct {
    id<MTLCommandBuffer> cb;
    int queue, pos, nenc, committed, enqueued, dropped, rawdone;
    uint64_t sigval;
    int nevw; struct { int cb, cpu, early; } evw[MAXEVW];   /* waits for the signal of command buffer .cb, or (cb < 0)
                                                       * for CPU set .cpu */
    uint64_t fpuid;                             /* fencepost's id for it, taken at commit */
    int nbar, bar[MAXBAR];                      /* barrier after this many encoders */
} zcb;

static id<MTLDevice> z_dev;
static id<MTLCommandQueue> z_q[2];
static id<MTLTexture> z_tex[5];
static id<MTLBuffer> z_buf[3];
static id<MTLFence> z_fence[2][MAXN];
static id<MTLSharedEvent> z_event[2], z_gate;
static uint64_t z_evnext[2] = { 1, 1 }, z_gateval;
static id<MTLComputePipelineState> z_cpso;
static id<MTLRenderPipelineState> z_rpso;
static NSMutableArray *z_all;                  /* every command buffer of this input */

static znode z_node[MAXN]; static int z_nnode;
static zcb z_cb[MAXCB]; static int z_ncb, z_npos[2];
static uint64_t z_adj[NV][NW];
static int z_gated, z_gate_open;
static int z_mutate, z_rawwait, z_nogate, z_keepgoing, z_dump;
static char z_prog[32768]; static size_t z_proglen;
static long z_inputs, z_encoders, z_violations, z_blind;
static long z_n_fence_same, z_n_fence_cross, z_n_event, z_n_transitive, z_n_dropped, z_n_barrier_waits,
            z_n_barriers, z_n_abandoned, z_n_rawdone, z_n_drains, z_n_weak_wait, z_n_mutated, z_n_dropped_enc,
            z_n_early, z_n_cpu_wait, z_n_cpu_sets;
/* CPU sets: slot k of this input sets z_cpuev to .val once every command buffer in .need (and everything
 * before each on its queue) has completed and fencepost has seen it complete. Slots are set in order. */
typedef struct { uint64_t val; uint32_t need; int set; } zcpu;
static zcpu z_cpu[MAXCPU]; static int z_ncpu;
static id<MTLSharedEvent> z_cpuev;
static uint64_t z_cpuval;
static int z_early_on, z_cpu_on;

static const char *k_shaders =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = i; }\n"
    "vertex float4 v(uint id [[vertex_id]]) { return float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0, 1); }\n"
    "fragment float4 f() { return float4(0.25, 0.5, 0.75, 1); }\n";
static const char *k_res[NRES] = { "T0t", "T1t", "T2", "T3", "M", "B0t", "B1", "B2" };

typedef struct { const uint8_t *p; size_t n; } input;
static unsigned take(input *in, unsigned range)
{
    if (!in->n || range <= 1) return 0;
    unsigned v = *in->p++ % range;
    in->n--;
    return v;
}

__attribute__((format(printf, 1, 2))) static void prog(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (z_proglen < sizeof z_prog - 1) {
        int n = vsnprintf(z_prog + z_proglen, sizeof z_prog - z_proglen, fmt, ap);
        if (n > 0) z_proglen = MIN(z_proglen + (size_t)n, sizeof z_prog - 1);
    }
    va_end(ap);
}

static void z_summary(void)
{
    fprintf(stderr, "fuzz_races: %ld inputs, %ld encoders, %ld drains; ordered conflicts emitted: %ld by a same-cb fence, "
            "%ld by a cross-cb fence, %ld by an event, %ld already ordered (transitive/completed), %ld fragment-only waits; "
            "%ld barriers, %ld barrier waits; %ld accesses dropped, %ld encoders abandoned, %ld raw-wait orderings; "
            "%ld waits committed before their signal, %ld CPU-slot waits, %ld CPU sets; "
            "%ld mutated emissions; VIOLATIONS %ld, blind-counter rises %ld\n",
            z_inputs, z_encoders, z_n_drains, z_n_fence_same, z_n_fence_cross, z_n_event, z_n_transitive, z_n_weak_wait,
            z_n_barriers, z_n_barrier_waits, z_n_dropped, z_n_abandoned, z_n_rawdone, z_n_early, z_n_cpu_wait, z_n_cpu_sets, z_n_mutated, z_violations, z_blind);
    long st[ST_COUNT];
    fencepost_stats(st, ST_COUNT);
    fprintf(stderr, "fuzz_races: fencepost lost %ld nodes; %ld encoders were in dropped command buffers\n", st[ST_LOST], z_n_dropped_enc);
}

/* Fixed, correctly synchronised programs outside the generator's rules (Z_RACES_SCENARIO=n), found by
 * reading the detector. Each prints the counter deltas; all should be 0 except scenarios 5, 8, 11, 14, 15 and 17 (real races).
 * 1: a consumer waits for an event before the signal is committed (as fptest's "wait committed before
 *    the signal"), and the producer P, earlier on the signalling queue, completes before the signal's
 *    command buffer S is committed. Y runs after S, S after P.
 * 2: the control: the same, but S is committed while P is still in flight.
 * 3: Y waits for a value the CPU sets (no GPU signal); P completes after Y's commit and before the
 *    CPU sets the value. Y runs after the set, the set after P: ordered, want 0.
 * 4: as 3, with 130 unrelated commits (sweeps cover every slot) between P's completion and the set: want 0.
 * 5: the control: the CPU sets the value while P is held in flight; Y and P can overlap, want a race.
 * 6: a fuzz_races find, reduced (Z_SC_BAR, Z_SC_FRAME, Z_SC_HELD vary it): want 0.
 * 7: as 3, but Y is committed and held behind an uncommitted command buffer on its queue when the CPU
 *    sets the value, so fencepost has not phased it yet: want 0.
 * 8: the CPU has set the value before P, with a GPU signal of the same value after it, is committed; Y
 *    waits for that value, so nothing orders it against P: want +1. (Had the CPU waited for Y to
 *    complete before releasing P, that completion would order them: 0.)
 * 9-14: the read-only audit's candidates, expected counts fixed before running them:
 *  9 (R1): A waits for P's mid-buffer signal and completes; B, committed after, reads P's target while
 *     P's buffer is held after the signal. P ran before the signal, so before A, so before B: want 0.
 * 10 (R1b): as 9, but the CPU learns of the signal through waitUntilSignaledValue: want 0 (outside
 *     the README's rules, but the usual D3D12 fence wait).
 * 11 (R2): Q and W both wait for value 1, which only cb0 signals; Q's own later signal of 2 is
 *     committed first. Q and W are unordered: want +1.
 * 12 (R3): the signal follows the producer by 1,100 empty encoders: want 0.
 * 13 (R5): the satisfying value is one of 65 signals, rotated out of history: want 0 (or possible).
 * 14 (R6): 520 chained readers push an unordered reader, analysed at commit and held after its read,
 *     out of the capped shadow list before a write that conflicts with it: want +1. (Held before its
 *     read, the reader is analysed last and finds the write itself, which hid the bug.)
 * 15 (R4, as the audit wrote it): Q's signal of 2 is held behind the gate; the CPU sets 1, which
 *     releases W at once: want +1.
 * 16: control, the pipelined shape: P, signal 1, more work, signal 2 on one queue; W waits 1: want 0.
 * 17: a tie: gated P's queue signals 1, another queue signals 1 bare; either may release W: want +1.
 * 18: control for an edge group: both possible releasers of value 1 follow P: want 0. */
static void z_wait_inflight(long want)
{
    for (int spins = 0; spins < 100000; spins++) {
        pthread_mutex_lock(&g_lock);
        long inflight = g_inflight;
        pthread_mutex_unlock(&g_lock);
        if (inflight <= want) return;
        usleep(50);
    }
    fprintf(stderr, "fuzz_races: scenario: completions not seen\n"); abort();
}
static void zcomp(id<MTLCommandBuffer> cb, id r, MTLResourceUsage u)
{
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e useResource:r usage:u];
    [e endEncoding];
}
static int z_wait_cb(id<MTLCommandBuffer> cb, int ms)   /* 1 once completed; 0 after ms (never blocks forever) */
{
    for (int i = 0; i < ms * 10; i++) {
        if (cb.status >= MTLCommandBufferStatusCompleted) return 1;
        usleep(100);
    }
    return 0;
}
static void z_scenario(int which)
{
    @autoreleasepool {
        long s0[ST_COUNT], s1[ST_COUNT];
        id<MTLSharedEvent> ev = [z_dev newSharedEvent], gate = [z_dev newSharedEvent];
        id<MTLTexture> t = z_tex[2];
        fencepost_stats(s0, ST_COUNT);
        if (which >= 9) {   /* audit candidates R1-R6 (docs/fencepost-fuzz-findings.md) */
            id<MTLCommandQueue> q2 = [z_dev newCommandQueue];
            id<MTLBuffer> u = z_buf[2];
            if (which == 9 || which == 10) {   /* R1: completion not passed back to work before it */
                id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
                zcomp(p, t, MTLResourceUsageWrite);
                [p encodeSignalEvent:ev value:1];
                [p encodeWaitForEvent:gate value:1];
                zcomp(p, u, MTLResourceUsageRead);
                [p commit];
                if (which == 9) {
                    id<MTLCommandBuffer> a = [z_q[1] commandBuffer];
                    [a encodeWaitForEvent:ev value:1];
                    zcomp(a, u, MTLResourceUsageRead);
                    [a commit];
                    if (!z_wait_cb(a, 3000)) { fprintf(stderr, "fuzz_races: scenario %d: inconclusive (A never ran)\n", which); gate.signaledValue = 1; goto drain_all; }
                    z_wait_inflight(1);   /* fencepost has seen A complete; P is held */
                } else if (![ev waitUntilSignaledValue:1 timeoutMS:3000]) {
                    fprintf(stderr, "fuzz_races: scenario %d: inconclusive (no signal)\n", which); gate.signaledValue = 1; goto drain_all;
                }
                id<MTLCommandBuffer> b = [q2 commandBuffer];
                zcomp(b, t, MTLResourceUsageRead);
                [b commit];
                gate.signaledValue = 1;
            } else if (which == 11) {          /* R2: the wait bound to the first signal in history */
                id<MTLCommandBuffer> c1 = [z_q[1] commandBuffer];
                [c1 encodeWaitForEvent:ev value:1];
                zcomp(c1, t, MTLResourceUsageWrite);
                [c1 encodeSignalEvent:ev value:2];
                [c1 commit];
                id<MTLCommandBuffer> c2 = [q2 commandBuffer];
                [c2 encodeWaitForEvent:ev value:1];
                zcomp(c2, t, MTLResourceUsageRead);
                [c2 commit];
                id<MTLCommandBuffer> c0 = [z_q[0] commandBuffer];
                [c0 encodeSignalEvent:ev value:1];
                [c0 commit];
            } else if (which == 12) {          /* R3: signal more than FP_QRECENT nodes after the producer */
                id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
                [p encodeWaitForEvent:gate value:1];
                zcomp(p, t, MTLResourceUsageWrite);
                for (int i = 0; i < 1100; i++) [[p computeCommandEncoder] endEncoding];
                [p encodeSignalEvent:ev value:1];
                [p commit];
                id<MTLCommandBuffer> w = [z_q[1] commandBuffer];
                [w encodeWaitForEvent:ev value:1];
                zcomp(w, t, MTLResourceUsageRead);
                [w commit];
                gate.signaledValue = 1;
            } else if (which == 13) {          /* R5: the satisfying signal value rotated out of history */
                id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
                [p encodeWaitForEvent:gate value:1];
                zcomp(p, t, MTLResourceUsageWrite);
                for (uint64_t v = 1; v <= 65; v++) [p encodeSignalEvent:ev value:v];
                [p commit];
                id<MTLCommandBuffer> w = [z_q[1] commandBuffer];
                [w encodeWaitForEvent:ev value:1];
                zcomp(w, t, MTLResourceUsageRead);
                [w commit];
                gate.signaledValue = 1;
            } else if (which == 15) {          /* R4 as the audit wrote it: higher GPU signal pending, CPU sets lower */
                id<MTLCommandBuffer> a = [z_q[0] commandBuffer];
                [a encodeWaitForEvent:gate value:1];
                zcomp(a, t, MTLResourceUsageWrite);
                [a encodeSignalEvent:ev value:2];
                [a commit];
                id<MTLCommandBuffer> b = [z_q[1] commandBuffer];
                [b encodeWaitForEvent:ev value:1];
                zcomp(b, t, MTLResourceUsageRead);
                [b commit];
                ev.signaledValue = 1;            /* releases W; nothing orders it against Q */
                gate.signaledValue = 1;
            } else if (which == 16) {          /* control: pipelined signals N and N+1 after P, W waits N */
                id<MTLCommandBuffer> a = [z_q[0] commandBuffer];
                [a encodeWaitForEvent:gate value:1];
                zcomp(a, t, MTLResourceUsageWrite);
                [a encodeSignalEvent:ev value:1];
                zcomp(a, u, MTLResourceUsageRead);
                [a encodeSignalEvent:ev value:2];
                [a commit];
                id<MTLCommandBuffer> w = [z_q[1] commandBuffer];
                [w encodeWaitForEvent:ev value:1];
                zcomp(w, t, MTLResourceUsageRead);
                [w commit];
                gate.signaledValue = 1;
            } else if (which == 17) {          /* tie: value 1 from gated P's queue and, bare, from another */
                id<MTLCommandBuffer> a = [z_q[0] commandBuffer];
                [a encodeWaitForEvent:gate value:1];
                zcomp(a, t, MTLResourceUsageWrite);
                [a encodeSignalEvent:ev value:1];
                [a commit];
                id<MTLCommandBuffer> c = [q2 commandBuffer];
                [c encodeSignalEvent:ev value:1];
                [c commit];
                id<MTLCommandBuffer> w = [z_q[1] commandBuffer];
                [w encodeWaitForEvent:ev value:1];
                zcomp(w, t, MTLResourceUsageRead);
                [w commit];
                gate.signaledValue = 1;
            } else if (which == 18) {          /* control: both possible releasers follow P */
                id<MTLSharedEvent> e2 = [z_dev newSharedEvent];
                id<MTLCommandBuffer> a = [z_q[0] commandBuffer];
                [a encodeWaitForEvent:gate value:1];
                zcomp(a, t, MTLResourceUsageWrite);
                [a encodeSignalEvent:e2 value:1];
                [a encodeSignalEvent:ev value:1];
                [a commit];
                id<MTLCommandBuffer> c = [q2 commandBuffer];
                [c encodeWaitForEvent:e2 value:1];
                [c encodeSignalEvent:ev value:1];
                [c commit];
                id<MTLCommandBuffer> w = [z_q[1] commandBuffer];
                [w encodeWaitForEvent:ev value:1];
                zcomp(w, t, MTLResourceUsageRead);
                [w commit];
                gate.signaledValue = 1;
            } else if (which == 14) {          /* R6: shadow list cap (FP_ENTCAP) evicts an unordered reader */
                /* The read comes before the hold, so it is analysed at commit and stays in the read
                 * list; held at the top, it would be analysed last and find the write itself. */
                id<MTLCommandBuffer> r0 = [z_q[0] commandBuffer];
                zcomp(r0, t, MTLResourceUsageRead);
                [r0 encodeWaitForEvent:gate value:1];
                [r0 commit];
                id<MTLFence> f = [z_dev newFence];
                id<MTLCommandBuffer> x = [z_q[1] commandBuffer];
                for (int i = 0; i < 520; i++) {
                    id<MTLComputeCommandEncoder> e = [x computeCommandEncoder];
                    if (i) [e waitForFence:f];
                    [e useResource:t usage:MTLResourceUsageRead];
                    [e updateFence:f];
                    [e endEncoding];
                }
                id<MTLComputeCommandEncoder> e = [x computeCommandEncoder];
                [e waitForFence:f];
                [e useResource:t usage:MTLResourceUsageWrite];
                [e endEncoding];
                [x commit];
                gate.signaledValue = 1;
            }
        drain_all:
            gate.signaledValue = 1;
            for (int spins = 0; spins < 200000; spins++) {
                pthread_mutex_lock(&g_lock); long inflight = g_inflight; pthread_mutex_unlock(&g_lock);
                if (!inflight) break;
                usleep(50);
            }
            goto done;
        }
        if (which == 8) {   /* the CPU already set the value; a GPU signal of it after P is committed later */
            ev.signaledValue = 1;
            id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
            [p encodeWaitForEvent:gate value:1];
            id<MTLComputeCommandEncoder> c = [p computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageWrite];
            [c endEncoding];
            [p encodeSignalEvent:ev value:1];
            [p commit];
            id<MTLCommandBuffer> y = [z_q[1] commandBuffer];
            [y encodeWaitForEvent:ev value:1];   /* already satisfied: Y can run while P is held */
            c = [y computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageRead];
            [c endEncoding];
            [y commit];
            gate.signaledValue = 1;              /* P runs; nothing orders Y against it */
            [p waitUntilCompleted];
            z_wait_inflight(0);
            goto done;
        }
        if (which == 7) {   /* Y committed but held behind an uncommitted command buffer on its queue at the set */
            id<MTLCommandBuffer> q2 = [z_q[1] commandBuffer];
            [q2 enqueue];
            id<MTLCommandBuffer> y = [z_q[1] commandBuffer];
            [y encodeWaitForEvent:ev value:1];
            id<MTLComputeCommandEncoder> c = [y computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageRead];
            [c endEncoding];
            [y commit];
            id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
            [p encodeWaitForEvent:gate value:1];
            c = [p computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageWrite];
            [c endEncoding];
            [p commit];
            gate.signaledValue = 1;
            [p waitUntilCompleted];
            z_wait_inflight(1);   /* fencepost has seen P complete; Y (committed, held) still counts */
            ev.signaledValue = 1;
            [q2 commit];
            [q2 waitUntilCompleted]; [y waitUntilCompleted];
            z_wait_inflight(0);
            goto done;
        }
        if (which == 6) {   /* fuzz_races find: P (gated) committed after Y, which waits for a CPU set */
            id<MTLCommandBuffer> p = [z_q[0] commandBuffer], p2 = nil;
            [p encodeWaitForEvent:gate value:1];
            [p enqueue];
            if (getenv("Z_SC_HELD")) {   /* a later command buffer on P's queue, committed first */
                p2 = [z_q[0] commandBuffer];
                [p2 enqueue];
            }
            if (getenv("Z_SC_BAR")) fencepost_barrier(p);
            if (getenv("Z_SC_FRAME")) fencepost_frame(p);
            if (p2) { [[p2 blitCommandEncoder] endEncoding]; [p2 commit]; }
            id<MTLComputeCommandEncoder> c = [p computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageWrite];
            [c endEncoding];
            id<MTLCommandBuffer> y = [z_q[1] commandBuffer];
            [y encodeWaitForEvent:ev value:1];
            c = [y computeCommandEncoder];
            [c useResource:t usage:MTLResourceUsageWrite];
            [c endEncoding];
            [y commit];
            [p commit];
            gate.signaledValue = 1;
            [p waitUntilCompleted]; if (p2) [p2 waitUntilCompleted];
            z_wait_inflight(1);
            ev.signaledValue = 1;
            [y waitUntilCompleted];
            z_wait_inflight(0);
            goto done;
        }
        id<MTLCommandBuffer> p = [z_q[0] commandBuffer];
        [p encodeWaitForEvent:gate value:1];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = t;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        [[p renderCommandEncoderWithDescriptor:rp] endEncoding];
        [p commit];
        id<MTLCommandBuffer> y = [z_q[1] commandBuffer];
        [y encodeWaitForEvent:ev value:1];
        id<MTLComputeCommandEncoder> c = [y computeCommandEncoder];
        [c useResource:t usage:MTLResourceUsageRead];
        [c endEncoding];
        [y commit];
        if (which >= 3) {
            if (which != 5) {
                gate.signaledValue = 1;
                [p waitUntilCompleted];
                z_wait_inflight(1);   /* fencepost has seen P complete; Y still waits */
                if (which == 4) {     /* unrelated commits: the sweep cursor passes every slot */
                    for (int k = 0; k < 130; k++) {
                        id<MTLCommandBuffer> o = [z_q[0] commandBuffer];
                        [o commit]; [o waitUntilCompleted];
                    }
                    z_wait_inflight(1);
                }
            }
            ev.signaledValue = 1;     /* the CPU releases Y */
            gate.signaledValue = 1;
            [p waitUntilCompleted]; [y waitUntilCompleted];
            z_wait_inflight(0);
            goto done;
        }
        if (which == 1) {
            gate.signaledValue = 1;
            [p waitUntilCompleted];
            z_wait_inflight(1);   /* fencepost has seen P complete; Y still waits */
        }
        id<MTLCommandBuffer> s = [z_q[0] commandBuffer];
        [s encodeSignalEvent:ev value:1];
        [s commit];
        gate.signaledValue = 1;
        [p waitUntilCompleted]; [s waitUntilCompleted]; [y waitUntilCompleted];
        z_wait_inflight(0);
    done:
        fencepost_flush();
        fencepost_stats(s1, ST_COUNT);
        fprintf(stderr, "fuzz_races: scenario %d: races +%ld (hits +%ld), possible +%ld, order +%ld, partial +%ld\n", which,
                s1[ST_RACE_UNIQ] - s0[ST_RACE_UNIQ], s1[ST_RACE_HITS] - s0[ST_RACE_HITS], s1[ST_POSS_HITS] - s0[ST_POSS_HITS],
                s1[ST_ORDER_HITS] - s0[ST_ORDER_HITS], s1[ST_PARTIAL_HITS] - s0[ST_PARTIAL_HITS]);
        fp_log_flush(NULL);
    }
}

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
    mkdir("/tmp/fpfuzz", 0700);
    setenv("FENCEPOST_LOG", "/tmp/fpfuzz/races-log.txt", 0);
    setenv("FENCEPOST_TRACE", "/tmp/fpfuzz/races", 0);
    setenv("FENCEPOST_RING", "3", 0);
    setenv("FENCEPOST_RING_MB", "8", 0);
    setenv("FENCEPOST_TRIGGER_FILE", "", 0);
    setenv("FENCEPOST_MAX_REPORTS", "200", 0);
    z_mutate = getenv("Z_RACES_MUTATE") ? atoi(getenv("Z_RACES_MUTATE")) : 0;
    z_rawwait = getenv("Z_RACES_RAWWAIT") != NULL;
    z_nogate = getenv("Z_RACES_NOGATE") != NULL;
    z_keepgoing = getenv("Z_RACES_KEEPGOING") != NULL;
    z_dump = getenv("Z_RACES_DUMP") != NULL;
    fp_init();
    @autoreleasepool {
        z_dev = [fp_MTLCreateSystemDefaultDevice() retain];
        if (!z_dev) abort();
        for (int i = 0; i < 2; i++) z_q[i] = [z_dev newCommandQueue];
        for (int i = 0; i < 5; i++) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                         width:64 height:64 mipmapped:i == 4];
            if (i == 4) d.mipmapLevelCount = 2;
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModePrivate;
            d.hazardTrackingMode = i < 2 ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
            z_tex[i] = [z_dev newTextureWithDescriptor:d];
        }
        for (int i = 0; i < 3; i++)
            z_buf[i] = [z_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate |
                        (i ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeTracked)];
        for (int q = 0; q < 2; q++) for (int i = 0; i < MAXN; i++) z_fence[q][i] = [z_dev newFence];
        for (int i = 0; i < 2; i++) z_event[i] = [z_dev newSharedEvent];
        z_gate = [z_dev newSharedEvent];
        z_cpuev = [z_dev newSharedEvent];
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
    if (getenv("Z_RACES_SCENARIO")) { z_scenario(atoi(getenv("Z_RACES_SCENARIO"))); exit(0); }
    atexit(z_summary);
    return 0;
}

/* ---------------------------------------------------------------- the model */

static int vtx(int node, int stage) { return 2 * node + stage; }
static int sigvtx(int cb) { return 2 * MAXN + cb; }
static void edge(int a, int b) { z_adj[a][b / 64] |= 1ull << (b % 64); }
/* A CPU set orders only the encoders fencepost has itself seen complete before it: a path may enter a
 * CPU-set vertex only from the starting encoder or from an earlier CPU set. Ordering that reaches a
 * set through GPU edges first (x -> signal -> z, z complete before the set) is real, but fencepost does
 * not pass a completion back to the work before it (audit R1, scenario 9), so the model does not claim
 * it either. */
/* An edge fencepost passes a completion back over (see pass_back() in src/fencepost.m): out of an
 * encoder's end (F), out of an event signal, or an encoder's own V -> F. A completed encoder proves its
 * source finished. An edge out of a V vertex to another encoder does not: fencepost marks whole encoders
 * done, and that source's fragment work may still run. */
static int passes_back(int a, int b)
{
    if (a >= 2 * MAXN + MAXCB) return 0;          /* CPU sets are ordered by their tick instead */
    if (a >= 2 * MAXN) return 1;                  /* a signal */
    return (a & 1) || b == a + 1;
}

/* Is `to` ordered after `from`? GPU edges freely; a CPU set K only from a vertex that `from` reaches
 * over edges fencepost passes back (so its completion is known when K is made: K's own edges come from
 * encoders seen complete), or from an earlier set. */
static int reach(int from, int to)
{
    uint64_t seen[NW] = {0}, pb[NW] = {0}, cpu[NW] = {0};
    int stack[NV], n = 0;
    for (int v = 2 * MAXN + MAXCB; v < NV; v++) cpu[v / 64] |= 1ull << (v % 64);
    if (from == to) return 1;
    stack[n++] = from; pb[from / 64] |= 1ull << (from % 64);   /* pass-back closure of from */
    while (n) {
        int a = stack[--n];
        for (int w = 0; w < NW; w++) {
            uint64_t m = z_adj[a][w] & ~pb[w] & ~cpu[w];
            while (m) {
                int b = w * 64 + __builtin_ctzll(m);
                m &= m - 1;
                if (!passes_back(a, b)) continue;
                pb[b / 64] |= 1ull << (b % 64);
                stack[n++] = b;
            }
        }
    }
    stack[n++] = from; seen[from / 64] |= 1ull << (from % 64);
    while (n) {
        int a = stack[--n];
        int may_enter_cpu = a >= 2 * MAXN + MAXCB || (pb[a / 64] >> (a % 64) & 1);
        for (int w = 0; w < NW; w++) {
            uint64_t m = z_adj[a][w] & ~seen[w];
            if (!may_enter_cpu) m &= ~cpu[w];
            seen[w] |= m;
            while (m) {
                int b = w * 64 + __builtin_ctzll(m);
                m &= m - 1;
                if (b == to) return 1;
                stack[n++] = b;
            }
        }
    }
    return 0;
}

static int tracked(int res) { return res == R_T0 || res == R_T1 || res == R_B0; }
static int conflict(const zacc *a, const zacc *b)
{
    return a->res == b->res && ((a->rw | b->rw) & M_WR) && a->a0 < b->a1 && b->a0 < a->a1;
}
static int closed(const zcb *c)   /* committed, with everything before it on its queue */
{
    if (!c->committed) return 0;
    for (int i = 0; i < z_ncb; i++)
        if (z_cb[i].queue == c->queue && z_cb[i].pos < c->pos && !z_cb[i].dropped && !z_cb[i].committed) return 0;
    return 1;
}
static int cpuvtx(int k) { return 2 * MAXN + MAXCB + k; }

/* What a command buffer's completion, or a CPU set, waits for: command buffers (bit i = z_cb[i]) and
 * CPU sets (bit k = z_cpu[k]), transitively. Used to keep the wait graph acyclic, so nothing hangs:
 * a command buffer runs after everything before it on its queue and after the signals and CPU sets it
 * waits for; CPU set k happens after set k-1 and after its command buffers complete. */
typedef struct { uint32_t cb, cpu; } zdep;
static void dep_cpu(int k, zdep *d);
static void dep_cb(int c, zdep *d)
{
    if (d->cb & (1u << c)) return;
    d->cb |= 1u << c;
    const zcb *C = &z_cb[c];
    for (int i = 0; i < z_ncb; i++)
        if (z_cb[i].queue == C->queue && z_cb[i].pos < C->pos && !z_cb[i].dropped) dep_cb(i, d);
    for (int i = 0; i < C->nevw; i++) {
        if (C->evw[i].cb >= 0) dep_cb(C->evw[i].cb, d);
        else dep_cpu(C->evw[i].cpu, d);
    }
}
static void dep_cpu(int k, zdep *d)
{
    if (d->cpu & (1u << k)) return;
    d->cpu |= 1u << k;
    if (k) dep_cpu(k - 1, d);
    for (int i = 0; i < z_ncb; i++) if (z_cpu[k].need & (1u << i)) dep_cb(i, d);
}
/* every command buffer a CPU wait on c (or set k) waits for is committed, and every CPU set done */
static int settled(zdep d)
{
    for (int i = 0; i < z_ncb; i++) if ((d.cb & (1u << i)) && !z_cb[i].committed && !z_cb[i].dropped) return 0;
    for (int k = 0; k < z_ncpu; k++) if ((d.cpu & (1u << k)) && !z_cpu[k].set) return 0;
    return 1;
}
static int needed(int c)   /* something waits for c's signal or completion: it must not be dropped */
{
    for (int i = 0; i < z_ncb; i++)
        for (int j = 0; j < z_cb[i].nevw; j++) if (z_cb[i].evw[j].cb == c) return 1;
    for (int k = 0; k < z_ncpu; k++) if (z_cpu[k].need & (1u << c)) return 1;
    return 0;
}

/* x runs before y in their (shared) queue's execution order */
static int before(const znode *x, const znode *y)
{
    const zcb *a = &z_cb[x->cb], *b = &z_cb[y->cb];
    return a->pos < b->pos || (a == b && x->enc < y->enc);
}
static int add_wait(znode *y, int x, int b)   /* a fence wait on node x before stage b; 1 if new */
{
    for (int i = 0; i < y->nwait; i++)
        if (y->wait[i].node == x) {
            if (b < y->wait[i].before) { y->wait[i].before = b; edge(vtx(x, z_node[x].upd), vtx((int)(y - z_node), b)); }
            return 0;
        }
    y->wait[y->nwait].node = x; y->wait[y->nwait].before = b; y->nwait++;
    edge(vtx(x, z_node[x].upd), vtx((int)(y - z_node), b));
    return 1;
}

/* Order the new node y (last in z_node, already holding its accesses) against the program.
 * Returns 0 if y cannot be emitted at all (a declared barrier cannot be honoured). */
/* edges (x, F) -> signal of c for every live encoder x before it on its queue: the signal is encoded at
 * commit, at the end of c, so it follows them whether or not c is committed yet */
static void sig_edges(int c)
{
    for (int i = 0; i < z_nnode; i++)
        if (z_node[i].alive && z_cb[z_node[i].cb].queue == z_cb[c].queue && z_cb[z_node[i].cb].pos <= z_cb[c].pos)
            edge(vtx(i, 1), sigvtx(c));
}
static int cb_index(const zcb *c) { return (int)(c - z_cb); }

/* Order y after command buffer X's encoders through a CPU set that waits for X to complete: y's command
 * buffer waits for an unset CPU slot (reusing one it already waits for). 0 if that could deadlock. */
static int cpu_order(znode *y, int X)
{
    zcb *C = &z_cb[y->cb];
    int yi = (int)(y - z_node), ci = cb_index(C), k = -1, fresh = 0;
    for (int i = 0; i < C->nevw; i++) if (C->evw[i].cb < 0 && !z_cpu[C->evw[i].cpu].set) k = C->evw[i].cpu;
    if (k < 0) {
        if (z_ncpu == MAXCPU || C->nevw == MAXEVW) return 0;
        k = z_ncpu; fresh = 1;
    }
    zdep d = {0};
    dep_cb(X, &d);
    if (d.cpu >> k) return 0;                       /* X waits (maybe indirectly) for set k or a later one */
    if (fresh) {
        if (k) dep_cpu(k - 1, &d);
        if (d.cb & (1u << ci)) return 0;            /* set k would wait for y's own command buffer */
        z_cpu[k] = (zcpu){ ++z_cpuval, 0, 0 };
        z_ncpu++;
        if (k) edge(cpuvtx(k - 1), cpuvtx(k));
        C->evw[C->nevw].cb = -1; C->evw[C->nevw].cpu = k; C->evw[C->nevw].early = 0; C->nevw++;
        z_n_cpu_wait++;
    }
    z_cpu[k].need |= 1u << X;
    for (int i = 0; i < z_nnode; i++)
        if (z_node[i].alive && z_cb[z_node[i].cb].queue == z_cb[X].queue && z_cb[z_node[i].cb].pos <= z_cb[X].pos)
            edge(vtx(i, 1), cpuvtx(k));
    edge(cpuvtx(k), vtx(yi, 0));
    return 1;
}

static int plan(znode *y, int want_frag, int *new_evw, int pref)
{
    int yi = (int)(y - z_node);
    zcb *C = &z_cb[y->cb];
    int evw0 = C->nevw;
    edge(vtx(yi, 0), vtx(yi, 1));
    for (int i = 0; i < C->nevw; i++) edge(C->evw[i].cb >= 0 ? sigvtx(C->evw[i].cb) : cpuvtx(C->evw[i].cpu), vtx(yi, 0));
    for (int i = 0; i < z_ncb; i++)   /* signals of this and later command buffers on this queue */
        if (z_cb[i].queue == C->queue && !z_cb[i].dropped && z_cb[i].pos >= C->pos) edge(vtx(yi, 1), sigvtx(i));
    for (int k = 0; k < z_ncpu; k++)  /* CPU sets that wait for this or a later command buffer on this queue */
        for (int i = 0; i < z_ncb; i++)
            if (!z_cpu[k].set && (z_cpu[k].need & (1u << i)) && z_cb[i].queue == C->queue && z_cb[i].pos >= C->pos)
                edge(vtx(yi, 1), cpuvtx(k));

    /* declared barriers */
    int mark_pos = -1, mark_enc = 0, later_barrier = 0;
    for (int i = 0; i < z_ncb; i++) {
        zcb *c = &z_cb[i];
        if (c->queue != C->queue || c->dropped) continue;
        for (int k = 0; k < c->nbar; k++) {
            if (c->pos > C->pos) { later_barrier = 1; continue; }
            if (c->pos > mark_pos || (c->pos == mark_pos && c->bar[k] > mark_enc)) { mark_pos = c->pos; mark_enc = c->bar[k]; }
        }
    }
    if (later_barrier) y->exempt = 1;   /* encoded "into the past" of a barrier: nothing later can wait for it */
    if (mark_pos >= 0)
        for (int xi = 0; xi < yi; xi++) {
            znode *x = &z_node[xi];
            zcb *xc = &z_cb[x->cb];
            if (!x->alive || xc->queue != C->queue || x->exempt) continue;
            if (!(xc->pos < mark_pos || (xc->pos == mark_pos && x->enc < mark_enc))) continue;
            if (reach(vtx(xi, 1), vtx(yi, 0))) continue;
            if (z_rawwait && xc->rawdone) continue;
            if (x->upd != 1) {
                for (int a = 0; a < NV; a++) { z_adj[a][vtx(yi, 0) / 64] &= ~(3ull << (vtx(yi, 0) % 64)); }
                memset(z_adj[vtx(yi, 0)], 0, sizeof z_adj[0]); memset(z_adj[vtx(yi, 1)], 0, sizeof z_adj[0]);
                C->nevw = evw0;
                return 0;
            }
            add_wait(y, xi, 0);
            z_n_barrier_waits++;
        }

    for (int k = 0; k < y->nacc;) {
        zacc *ya = &y->acc[k];
        int ok = 1;
        for (int xi = 0; ok && xi < yi; xi++) {
            znode *x = &z_node[xi];
            zcb *xc = &z_cb[x->cb];
            if (!x->alive) continue;
            for (int j = 0; ok && j < x->nacc; j++) {
                const zacc *xa = &x->acc[j];
                if (!conflict(xa, ya)) continue;
                if (reach(vtx(xi, xa->sl), vtx(yi, ya->sf))) { z_n_transitive++; continue; }
                if (z_rawwait && xc->rawdone) { z_n_rawdone++; continue; }
                if (xc->queue == C->queue) {
                    if (!before(x, y) || x->upd < xa->sl) { ok = 0; break; }
                    add_wait(y, xi, ya->sf == 1 && want_frag ? 1 : 0);
                    if (ya->sf == 1 && want_frag) z_n_weak_wait++;
                    if (xc == C) z_n_fence_same++; else z_n_fence_cross++;
                } else {
                    if (!(pref == 0 && z_cpu_on && cpu_order(y, x->cb))) {
                        int T = x->cb;   /* pref 2: the signal of the last command buffer on x's queue instead */
                        if (pref == 2 && z_early_on)
                            for (int i = 0; i < z_ncb; i++)
                                if (z_cb[i].queue == xc->queue && !z_cb[i].dropped && z_cb[i].pos > z_cb[T].pos) {
                                    zdep e = {0};
                                    dep_cb(i, &e);
                                    if (!(e.cb & (1u << cb_index(C)))) T = i;
                                }
                        zdep d = {0};
                        dep_cb(T, &d);
                        int early = !closed(&z_cb[T]);
                        /* a wait for a signal not yet committed (it will be: nothing drops a waited-for
                         * command buffer, and drain commits everything); never one that waits for us */
                        if (C->nevw == MAXEVW || (d.cb & (1u << cb_index(C))) || (early && !z_early_on)) {
                            if (!(pref != 0 && z_cpu_on && cpu_order(y, x->cb))) { ok = 0; break; }
                        } else {
                            sig_edges(T);
                            C->evw[C->nevw].cb = T; C->evw[C->nevw].cpu = -1; C->evw[C->nevw].early = early; C->nevw++;
                            edge(sigvtx(T), vtx(yi, 0));
                            if (early) z_n_early++; else z_n_event++;
                        }
                    }
                }
                if (!reach(vtx(xi, xa->sl), vtx(yi, ya->sf))) { fprintf(stderr, "fuzz_races: MODEL BUG: wait did not order\n%s", z_prog); abort(); }
            }
        }
        if (ok) { k++; continue; }
        z_n_dropped++;
        memmove(ya, ya + 1, (size_t)(y->nacc - k - 1) * sizeof *ya);
        y->nacc--;
    }
    *new_evw = evw0;
    return 1;
}

/* ---------------------------------------------------------------- emitting Metal */

static void acc(znode *n, int res, uint32_t a0, uint32_t a1, int rw, int sf, int sl)
{
    if (tracked(res) || n->nacc == MAXACC) return;
    n->acc[n->nacc++] = (zacc){ (uint8_t)res, (uint8_t)rw, (uint8_t)sf, (uint8_t)sl, a0, a1 };
}
static id resobj(int res) { return res < R_B0 ? (id)z_tex[res] : (id)z_buf[res - R_B0]; }
static void whole(int res, uint32_t *a0, uint32_t *a1) { *a0 = 0; *a1 = res == R_M ? 2 : res < R_B0 ? 1 : 4096; }
static int has(const znode *n, const zacc *want)
{
    for (int i = 0; i < n->nacc; i++) if (!memcmp(&n->acc[i], want, sizeof *want)) return 1;
    return 0;
}
static const MTLRenderStages k_stages[] = { MTLRenderStageVertex, MTLRenderStageFragment,
                                            MTLRenderStageVertex | MTLRenderStageFragment };
static const char *k_stage_name[] = { "V", "F", "V|F" };

/* The operations an encoder may carry, decided from the input before planning; an operation whose
 * untracked access the planner dropped is not emitted. */
typedef struct {
    int target, level, load, store, deferred, draw;               /* render */
    int use, use_res, use_usage, use_stages;                      /* useResource */
    int bind, bind_res;                                           /* render: fragment texture / vertex buffer */
    int dispatch, disp_buf, disp_n, concurrent, declare;          /* compute */
    int blit, b_a, b_b, b_level; uint32_t b_off, b_len, b_off2;   /* blit */
    int upd_both, wait_both, label, exempt;
} zop;

static void emit_waits(znode *y, id enc, const zop *o)
{
    zcb *C = &z_cb[y->cb];
    for (int i = 0; i < y->nwait; i++) {
        znode *x = &z_node[y->wait[i].node];
        int b = y->wait[i].before;
        if ((z_mutate == MUT_FENCE_SAME && x->cb == y->cb) || (z_mutate == MUT_FENCE_CROSS && x->cb != y->cb)) {
            z_n_mutated++; prog("    (MUTANT: wait on fence of n%d skipped)\n", y->wait[i].node); continue;
        }
        id<MTLFence> f = z_fence[C->queue][y->wait[i].node];
        if (y->kind == K_RENDER) {
            if (z_mutate == MUT_WAIT_STAGE && b == 0) { b = 1; z_n_mutated++; prog("    (MUTANT: wait moved to F)\n"); }
            MTLRenderStages st = b ? MTLRenderStageFragment : o->wait_both ? k_stages[2] : MTLRenderStageVertex;
            [(id<MTLRenderCommandEncoder>)enc waitForFence:f beforeStages:st];
            prog("    waitForFence n%d before %s\n", y->wait[i].node, b ? "F" : o->wait_both ? "V|F" : "V");
        } else {
            [(id<MTLComputeCommandEncoder>)enc waitForFence:f];   /* same selector on blit encoders */
            prog("    waitForFence n%d\n", y->wait[i].node);
        }
    }
}
static void emit_update(znode *y, id enc, const zop *o)
{
    if (y->upd < 0) return;
    id<MTLFence> f = z_fence[z_cb[y->cb].queue][(int)(y - z_node)];
    if (y->kind == K_RENDER) {
        int after = y->upd;
        if (z_mutate == MUT_UPD_STAGE && after == 1) { after = 0; z_n_mutated++; prog("    (MUTANT: update moved to V)\n"); }
        MTLRenderStages st = !after ? MTLRenderStageVertex : o->upd_both ? k_stages[2] : MTLRenderStageFragment;
        [(id<MTLRenderCommandEncoder>)enc updateFence:f afterStages:st];
        prog("    updateFence after %s\n", !after ? "V" : o->upd_both ? "V|F" : "F");
    } else {
        [(id<MTLComputeCommandEncoder>)enc updateFence:f];
        prog("    updateFence\n");
    }
}

static void op_encoder(input *in, int ci, int kind)
{
    zcb *C = &z_cb[ci];
    if (z_nnode == MAXN) return;
    znode *y = &z_node[z_nnode];
    memset(y, 0, sizeof *y);
    y->cb = ci; y->enc = C->nenc; y->kind = kind; y->alive = 1;
    zop o = {0};
    uint32_t a0, a1;
    o.label = (int)take(in, 2); o.exempt = take(in, 8) == 0;
    o.upd_both = (int)take(in, 2); o.wait_both = (int)take(in, 2);
    int want_frag = take(in, 3) == 0;
    int pref = (int)take(in, 3);   /* 0: order cross-queue conflicts through a CPU set first */
    y->exempt = o.exempt;
    zacc a_att_rd = {0}, a_att_wr = {0}, a_use = {0}, a_bind = {0}, a_disp = {0}, a_decl = {0}, a_src = {0}, a_dst = {0};
    if (kind == K_RENDER) {
        static const int targets[] = { R_T2, R_T3, R_M, R_M, R_T0, R_T2, R_T3, R_T1 };
        unsigned t = take(in, 8);
        o.target = targets[t]; o.level = o.target == R_M ? (int)(t & 1) : 0;
        o.load = (int)take(in, 3); o.store = (int)take(in, 4) != 0; o.deferred = (int)take(in, 3) == 0;
        o.draw = (int)take(in, 2);
        unsigned upd = take(in, 8);
        y->upd = upd == 0 ? -1 : upd == 1 ? 0 : 1;   /* mostly after the fragment stage */
        if (o.load == MTLLoadActionLoad && !tracked(o.target)) {
            a_att_rd = (zacc){ (uint8_t)o.target, M_RD, 1, 1, (uint32_t)o.level, (uint32_t)o.level + 1 };
            acc(y, o.target, (uint32_t)o.level, (uint32_t)o.level + 1, M_RD, 1, 1);
        }
        if (o.store && !tracked(o.target)) {
            a_att_wr = (zacc){ (uint8_t)o.target, M_WR, 1, 1, (uint32_t)o.level, (uint32_t)o.level + 1 };
            acc(y, o.target, (uint32_t)o.level, (uint32_t)o.level + 1, M_WR, 1, 1);
        }
        if ((o.use = (int)take(in, 2))) {
            o.use_res = (int)take(in, NRES); o.use_usage = (int)take(in, 4); o.use_stages = (int)take(in, 3);
            if (o.use_usage == 3) o.use_usage = 0;
            if (o.use_res == o.target) o.use = 0;
            else {
                int sf = o.use_stages == 1, sl = o.use_stages != 0;
                whole(o.use_res, &a0, &a1);
                a_use = (zacc){ (uint8_t)o.use_res, o.use_usage ? M_WR : M_RD, (uint8_t)sf, (uint8_t)sl, a0, a1 };
                acc(y, o.use_res, a0, a1, a_use.rw, sf, sl);
            }
        }
        if ((o.bind = (int)take(in, 3))) {   /* 1: fragment texture, 2: vertex buffer */
            o.bind_res = o.bind == 1 ? (int)take(in, 5) : R_B0 + (int)take(in, 3);
            if (o.bind_res == o.target) o.bind = 0;
            else {
                whole(o.bind_res, &a0, &a1);
                a_bind = (zacc){ (uint8_t)o.bind_res, M_RD, (uint8_t)(o.bind == 1), (uint8_t)(o.bind == 1), a0, a1 };
                acc(y, o.bind_res, a0, a1, M_RD, o.bind == 1, o.bind == 1);
            }
        }
    } else if (kind == K_COMPUTE) {
        y->upd = take(in, 8) ? 1 : -1;
        o.concurrent = (int)take(in, 2);
        if ((o.dispatch = (int)take(in, 2))) {
            o.disp_buf = R_B0 + (int)take(in, 3); o.disp_n = 1 + (int)take(in, 16);
            a_disp = (zacc){ (uint8_t)o.disp_buf, M_WR, 0, 1, 0, 4096 };   /* the kernel writes it; fencepost sees a read */
            acc(y, o.disp_buf, 0, 4096, M_WR, 0, 1);
        }
        if ((o.declare = (int)take(in, 2))) {
            o.use_res = (int)take(in, NRES); o.use_usage = (int)take(in, 3);
            whole(o.use_res, &a0, &a1);
            a_decl = (zacc){ (uint8_t)o.use_res, o.use_usage ? M_WR : M_RD, 0, 1, a0, a1 };
            acc(y, o.use_res, a0, a1, a_decl.rw, 0, 1);
        }
    } else {
        y->upd = take(in, 8) ? 1 : -1;
        o.blit = 1 + (int)take(in, 4);
        if (o.blit == 1) {            /* fill */
            o.b_a = R_B0 + (int)take(in, 3); o.b_off = 256 * take(in, 16); o.b_len = 256 * (1 + take(in, 4));
            if (o.b_off + o.b_len > 4096) o.b_len = 4096 - o.b_off;
            a_dst = (zacc){ (uint8_t)o.b_a, M_WR, 0, 1, o.b_off, o.b_off + o.b_len };
        } else if (o.blit == 2) {     /* whole texture copy among the one-level textures */
            o.b_a = (int)take(in, 4); o.b_b = (o.b_a + 1 + (int)take(in, 3)) % 4;
            a_src = (zacc){ (uint8_t)o.b_a, M_RD, 0, 1, 0, 1 };
            a_dst = (zacc){ (uint8_t)o.b_b, M_WR, 0, 1, 0, 1 };
        } else if (o.blit == 3) {     /* buffer to buffer */
            o.b_a = R_B0 + (int)take(in, 3); o.b_b = R_B0 + (o.b_a - R_B0 + 1 + (int)take(in, 2)) % 3;
            o.b_off = 256 * take(in, 8); o.b_off2 = 256 * take(in, 8); o.b_len = 256 * (1 + take(in, 8));
            a_src = (zacc){ (uint8_t)o.b_a, M_RD, 0, 1, o.b_off, o.b_off + o.b_len };
            a_dst = (zacc){ (uint8_t)o.b_b, M_WR, 0, 1, o.b_off2, o.b_off2 + o.b_len };
        } else {                      /* one level of M to or from a one-level texture */
            o.b_level = (int)take(in, 2); o.b_a = (int)take(in, 4);
            int to_m = (int)take(in, 2);
            zacc m = { R_M, 0, 0, 1, (uint32_t)o.b_level, (uint32_t)o.b_level + 1 }, t = { (uint8_t)o.b_a, 0, 0, 1, 0, 1 };
            a_src = to_m ? t : m; a_dst = to_m ? m : t;
            a_src.rw = M_RD; a_dst.rw = M_WR;
            o.b_b = to_m;
        }
        if (a_src.rw && !tracked(a_src.res)) acc(y, a_src.res, a_src.a0, a_src.a1, M_RD, 0, 1);
        if (!tracked(a_dst.res)) acc(y, a_dst.res, a_dst.a0, a_dst.a1, M_WR, 0, 1);
    }

    int evw0 = 0;
    z_nnode++;
    if (!plan(y, want_frag, &evw0, pref)) { z_nnode--; z_n_abandoned++; return; }
    /* which operations survived: all of an operation's untracked accesses must still be there */
#define KEPT(a) (!(a).rw || tracked((a).res) || has(y, &(a)))
    int self = z_nnode - 1;
    C->nenc++;
    z_encoders++;
    for (int i = evw0; i < C->nevw; i++) {
        if (C->evw[i].cb < 0) {
            zcpu *k = &z_cpu[C->evw[i].cpu];
            [C->cb encodeWaitForEvent:z_cpuev value:k->val];
            prog("  cb%d encodeWaitForEvent cpu value %llu (CPU set %d)\n", ci, (unsigned long long)k->val, C->evw[i].cpu);
            continue;
        }
        zcb *s = &z_cb[C->evw[i].cb];
        if (z_mutate == MUT_EVENT || (z_mutate == MUT_EARLY_WAIT && C->evw[i].early)) {
            z_n_mutated++; prog("  cb%d (MUTANT: wait for event of cb%d skipped)\n", ci, C->evw[i].cb); continue;
        }
        [C->cb encodeWaitForEvent:z_event[s->queue] value:s->sigval];
        prog("  cb%d encodeWaitForEvent ev%d value %llu (signal of cb%d)\n", ci, s->queue, (unsigned long long)s->sigval, C->evw[i].cb);
    }
    NSString *label = o.label ? [NSString stringWithFormat:@"n%d", self] : nil;
    if (kind == K_RENDER) {
        int rd_ok = KEPT(a_att_rd), wr_ok = KEPT(a_att_wr);
        MTLLoadAction la = (MTLLoadAction)o.load;
        if (la == MTLLoadActionLoad && !rd_ok) la = MTLLoadActionClear;
        MTLStoreAction sa = o.store && wr_ok ? MTLStoreActionStore : MTLStoreActionDontCare;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = z_tex[o.target];
        rp.colorAttachments[0].level = (NSUInteger)o.level;
        rp.colorAttachments[0].loadAction = la;
        rp.colorAttachments[0].storeAction = o.deferred ? MTLStoreActionUnknown : sa;
        id<MTLRenderCommandEncoder> e = [C->cb renderCommandEncoderWithDescriptor:rp];
        prog("  n%d = cb%d render %s level %d load %d store %s%s%s\n", self, ci, k_res[o.target], o.level, (int)la,
             sa == MTLStoreActionStore ? "Store" : "DontCare", o.deferred ? " (deferred)" : "", y->exempt ? " EXEMPT" : "");
        if (label) e.label = label;
        if (y->exempt) fencepost_exempt(e);
        emit_waits(y, e, &o);
        if (o.use && KEPT(a_use)) {
            MTLResourceUsage u = o.use_usage == 0 ? MTLResourceUsageRead : o.use_usage == 1 ? MTLResourceUsageWrite
                               : MTLResourceUsageRead | MTLResourceUsageWrite;
            [e useResource:resobj(o.use_res) usage:u stages:k_stages[o.use_stages]];
            prog("    useResource %s usage %d stages %s\n", k_res[o.use_res], (int)u, k_stage_name[o.use_stages]);
        }
        if (o.bind && KEPT(a_bind)) {
            if (o.bind == 1) [e setFragmentTexture:z_tex[o.bind_res] atIndex:0];
            else [e setVertexBuffer:z_buf[o.bind_res - R_B0] offset:0 atIndex:0];
            prog("    bind %s in %s\n", k_res[o.bind_res], o.bind == 1 ? "F" : "V");
        }
        if (o.draw) { [e setRenderPipelineState:z_rpso]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
        if (o.deferred) [e setColorStoreAction:sa atIndex:0];
        emit_update(y, e, &o);
        [e endEncoding];
    } else if (kind == K_COMPUTE) {
        id<MTLComputeCommandEncoder> e = o.concurrent ? [C->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                                      : [C->cb computeCommandEncoder];
        prog("  n%d = cb%d compute%s\n", self, ci, y->exempt ? " EXEMPT" : "");
        if (label) e.label = label;
        if (y->exempt) fencepost_exempt(e);
        emit_waits(y, e, &o);
        if (o.dispatch && KEPT(a_disp)) {
            [e setComputePipelineState:z_cpso];
            [e setBuffer:z_buf[o.disp_buf - R_B0] offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(64 * (NSUInteger)o.disp_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            prog("    setBuffer %s + dispatch (kernel writes)\n", k_res[o.disp_buf]);
        }
        if (o.declare && KEPT(a_decl)) {
            MTLResourceUsage u = o.use_usage == 0 ? MTLResourceUsageRead : o.use_usage == 1 ? MTLResourceUsageWrite
                               : MTLResourceUsageRead | MTLResourceUsageWrite;
            [e useResource:resobj(o.use_res) usage:u];
            prog("    useResource %s usage %d\n", k_res[o.use_res], (int)u);
        }
        emit_update(y, e, &o);
        [e endEncoding];
    } else {
        id<MTLBlitCommandEncoder> e = [C->cb blitCommandEncoder];
        prog("  n%d = cb%d blit%s\n", self, ci, y->exempt ? " EXEMPT" : "");
        if (label) e.label = label;
        if (y->exempt) fencepost_exempt(e);
        emit_waits(y, e, &o);
        if (KEPT(a_src) && KEPT(a_dst)) {
            if (o.blit == 1 && o.b_len) {
                [e fillBuffer:z_buf[o.b_a - R_B0] range:NSMakeRange(o.b_off, o.b_len) value:7];
                prog("    fill %s [%u,%u)\n", k_res[o.b_a], o.b_off, o.b_off + o.b_len);
            } else if (o.blit == 2) {
                [e copyFromTexture:z_tex[o.b_a] toTexture:z_tex[o.b_b]];
                prog("    copy %s -> %s\n", k_res[o.b_a], k_res[o.b_b]);
            } else if (o.blit == 3) {
                [e copyFromBuffer:z_buf[o.b_a - R_B0] sourceOffset:o.b_off toBuffer:z_buf[o.b_b - R_B0]
                destinationOffset:o.b_off2 size:o.b_len];
                prog("    copy %s [%u,%u) -> %s [%u,%u)\n", k_res[o.b_a], o.b_off, o.b_off + o.b_len, k_res[o.b_b],
                     o.b_off2, o.b_off2 + o.b_len);
            } else if (o.blit == 4) {
                NSUInteger side = o.b_level ? 32 : 64;
                id<MTLTexture> s = o.b_b ? z_tex[o.b_a] : z_tex[R_M], d = o.b_b ? z_tex[R_M] : z_tex[o.b_a];
                [e copyFromTexture:s sourceSlice:0 sourceLevel:o.b_b ? 0 : (NSUInteger)o.b_level sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(side, side, 1) toTexture:d destinationSlice:0
                  destinationLevel:o.b_b ? (NSUInteger)o.b_level : 0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                prog("    copy %s -> %s (M level %d)\n", o.b_b ? k_res[o.b_a] : "M", o.b_b ? "M" : k_res[o.b_a], o.b_level);
            }
        }
        emit_update(y, e, &o);
        [e endEncoding];
    }
#undef KEPT
}

static void open_gate(void)
{
    if (z_gated && !z_gate_open) { z_gate.signaledValue = z_gateval; prog("  gate opened\n"); }
    z_gate_open = 1;
}

static void op_commit(int ci)
{
    zcb *C = &z_cb[ci];
    if (C->committed || C->dropped) return;
    [C->cb encodeSignalEvent:z_event[C->queue] value:C->sigval];
    pthread_mutex_lock(&g_lock);
    fp_cb *fc = cb_find_open((void *)C->cb);
    C->fpuid = fc ? fc->uid : 0;
    pthread_mutex_unlock(&g_lock);
    [C->cb commit];
    C->committed = C->enqueued = 1;
    prog("  cb%d signal ev%d value %llu; commit\n", ci, C->queue, (unsigned long long)C->sigval);
    for (int i = 0; i < z_nnode; i++) {
        znode *x = &z_node[i];
        if (x->alive && z_cb[x->cb].queue == C->queue && z_cb[x->cb].pos <= C->pos) edge(vtx(i, 1), sigvtx(ci));
    }
}

/* c completed, and fencepost has run its completion handler: done_tick is set on its encoders */
static void wait_seen(int c)
{
    [z_cb[c].cb waitUntilCompleted];
    for (int spins = 0;; spins++) {
        int done = 1;
        pthread_mutex_lock(&g_lock);
        fp_cb *fc = cb_get(z_cb[c].fpuid);
        if (fc)
            for (int i = 0; done && i < fc->nit; i++) {
                fp_node *n = fc->it[i].type == 0 ? node_get(fc->it[i].uid) : NULL;
                if (n && !n->done_tick) done = 0;
            }
        pthread_mutex_unlock(&g_lock);
        if (done) return;
        if (spins > 100000) { fprintf(stderr, "fuzz_races: fencepost never saw cb%d complete\n%s", c, z_prog); abort(); }
        usleep(50);
    }
}

/* CPU set k: after every command buffer it needs (and everything before each on its queue) is
 * complete and seen complete. Every one of them is committed (settled() or drain). */
static void cpu_set(int k)
{
    zcpu *K = &z_cpu[k];
    if (z_mutate == MUT_CPU_SET) { z_n_mutated++; prog("  (MUTANT: CPU set %d without waiting)\n", k); }
    else
        for (int i = 0; i < z_ncb; i++) {
            if (!(K->need & (1u << i))) continue;
            for (int j = 0; j < z_ncb; j++)
                if (z_cb[j].queue == z_cb[i].queue && z_cb[j].pos <= z_cb[i].pos && !z_cb[j].dropped) wait_seen(j);
        }
    z_cpuev.signaledValue = K->val;
    K->set = 1;
    z_n_cpu_sets++;
    prog("  CPU set %d: value %llu\n", k, (unsigned long long)K->val);
}

/* Commit everything, let it finish, and wait until fencepost has seen every completion: from here
 * on fencepost orders all of it before anything committed later, so the model starts afresh. */
static void drain(int final)
{
    for (int i = 0; i < z_ncb; i++) op_commit(i);
    if (z_mutate == MUT_DRAIN && !final) {
        z_n_mutated++; prog("  (MUTANT: drain skipped)\n");
        for (int k = 0; k < z_ncpu; k++) if (!z_cpu[k].set) { z_cpuev.signaledValue = z_cpu[k].val; z_cpu[k].set = 1; }
    } else {
        open_gate();
        for (int k = 0; k < z_ncpu; k++) if (!z_cpu[k].set) cpu_set(k);
        for (id<MTLCommandBuffer> cb in z_all) [cb waitUntilCompleted];
        for (int spins = 0;; spins++) {
            pthread_mutex_lock(&g_lock);
            long inflight = g_inflight;
            pthread_mutex_unlock(&g_lock);
            if (!inflight) break;
            if (spins > 100000) { fprintf(stderr, "fuzz_races: fencepost never saw %ld completions\n%s", inflight, z_prog); abort(); }
            usleep(50);
        }
        [z_all removeAllObjects];
        prog("  drain\n");
        z_gate_open = 0;
        z_gated = 0;
    }
    z_n_drains++;
    z_nnode = 0; z_ncb = 0; z_npos[0] = z_npos[1] = 0; z_ncpu = 0;
    memset(z_adj, 0, sizeof z_adj);
}

static const int k_watch[] = { ST_RACE_UNIQ, ST_POSS_UNIQ, ST_RACE_HITS, ST_POSS_HITS,
                               ST_ORDER_UNIQ, ST_ORDER_HITS, ST_PARTIAL_UNIQ, ST_PARTIAL_HITS };
static const char *k_watch_name[] = { "races", "possible", "race hits", "possible hits",
                                      "order", "order hits", "partial", "partial hits" };
static const int k_blind[] = { ST_TIMEOUTS, ST_UNCERTAIN, ST_WINDOW, ST_OBJ_DROPS, ST_EVENT_LOOKUP_MISSES,
                               ST_EVENT_UNKNOWN_SIGNALS, ST_NODE_POOL_EXHAUSTED, ST_ABANDONED_ENCODERS };
static const char *k_blind_name[] = { "timeouts", "uncertain", "window", "obj drops", "event lookup misses",
                                      "event unknown signals", "node pool exhausted", "abandoned encoders" };

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    @autoreleasepool {
        input in = { data, size };
        long s0[ST_COUNT], s1[ST_COUNT];
        if (!z_all) z_all = [[NSMutableArray alloc] init];
        fencepost_stats(s0, ST_COUNT);
        z_proglen = 0; z_prog[0] = 0;
        z_inputs++;
        unsigned flags = take(&in, 256);
        int gating = !z_nogate && (flags & 3) != 0;   /* three inputs in four hold the queues in flight */
        z_early_on = (flags & 4) != 0;                 /* waits committed before their signal */
        z_cpu_on = (flags & 8) != 0;                   /* waits released by a CPU set */

        for (int op = 0; op < MAXOPS && in.n; op++) {
            unsigned kind = take(&in, 17);
            int open[MAXCB], nopen = 0;
            for (int i = 0; i < z_ncb; i++) if (!z_cb[i].committed && !z_cb[i].dropped) open[nopen++] = i;
            if (kind == 0 || nopen == 0) {                      /* new command buffer */
                if (z_ncb == MAXCB) continue;
                int q = (int)take(&in, 2);
                for (int i = 0; i < z_ncb; i++)                 /* fix the previous one's place in the queue */
                    if (z_cb[i].queue == q && !z_cb[i].enqueued && !z_cb[i].dropped) {
                        [z_cb[i].cb enqueue]; z_cb[i].enqueued = 1; prog("  cb%d enqueue\n", i);
                    }
                zcb *C = &z_cb[z_ncb];
                memset(C, 0, sizeof *C);
                C->queue = q; C->pos = z_npos[q]++; C->sigval = z_evnext[q]++;
                C->cb = take(&in, 2) ? [z_q[q] commandBuffer] : [z_q[q] commandBufferWithUnretainedReferences];
                [z_all addObject:C->cb];
                prog("cb%d = queue %d, position %d\n", z_ncb, q, C->pos);
                if (take(&in, 2)) C->cb.label = [NSString stringWithFormat:@"cb%d", z_ncb];
                if (gating && !z_gate_open) {
                    if (!z_gated) { z_gated = 1; z_gateval++; }
                    if (C->pos == 0) { [C->cb encodeWaitForEvent:z_gate value:z_gateval]; prog("  cb%d waits for the gate\n", z_ncb); }
                }
                if (take(&in, 3) == 0) { [C->cb enqueue]; C->enqueued = 1; prog("  cb%d enqueue\n", z_ncb); }
                z_ncb++;
                continue;
            }
            int ci = open[take(&in, (unsigned)nopen)];
            zcb *C = &z_cb[ci];
            switch (kind) {
            case 1: case 2: case 3: op_encoder(&in, ci, K_RENDER); break;
            case 4: case 5: case 6: op_encoder(&in, ci, K_COMPUTE); break;
            case 7: case 8: case 9: op_encoder(&in, ci, K_BLIT); break;
            case 10: case 11: op_commit(ci); break;
            case 12: {                                          /* declared barrier at the end of cb */
                if (C->nbar == MAXBAR) break;
                int ok = 1;                                     /* encoders already placed after it must comply */
                for (int yi = 0; ok && yi < z_nnode; yi++) {
                    znode *y = &z_node[yi];
                    if (!y->alive || z_cb[y->cb].queue != C->queue || z_cb[y->cb].pos <= C->pos) continue;
                    for (int xi = 0; ok && xi < z_nnode; xi++) {
                        znode *x = &z_node[xi];
                        if (!x->alive || x->exempt || z_cb[x->cb].queue != C->queue || z_cb[x->cb].pos > C->pos) continue;
                        if (!reach(vtx(xi, 1), vtx(yi, 0)) && !(z_rawwait && z_cb[x->cb].rawdone)) ok = 0;
                    }
                }
                if (!ok) break;
                C->bar[C->nbar++] = C->nenc;
                fencepost_barrier(C->cb);
                z_n_barriers++;
                prog("  cb%d BARRIER after %d encoders\n", ci, C->nenc);
                break;
            }
            case 13: {                                          /* CPU wait on a finished-for-sure command buffer */
                int cand[MAXCB], n = 0;
                for (int i = 0; i < z_ncb; i++) {
                    zdep d = {0};
                    if (!closed(&z_cb[i]) || z_cb[i].rawdone) continue;
                    dep_cb(i, &d);
                    if (settled(d)) cand[n++] = i;   /* nothing it waits for is still uncommitted or unset */
                }
                if (!n) break;
                int w = cand[take(&in, (unsigned)n)];
                open_gate();
                if (take(&in, 4) == 0) { [z_cb[w].cb waitUntilScheduled]; prog("  cb%d waitUntilScheduled\n", w); break; }
                wait_seen(w);   /* waitUntilCompleted, then until fencepost's completion handler ran */
                prog("  cb%d waitUntilCompleted\n", w);
                /* Completed command buffers before it on its queue are complete too. */
                for (int i = 0; i < z_ncb; i++)
                    if (z_cb[i].queue == z_cb[w].queue && z_cb[i].pos <= z_cb[w].pos && z_cb[i].committed) z_cb[i].rawdone = 1;
                break;
            }
            case 14:
                if (take(&in, 2)) { drain(0); break; }
                fencepost_frame(C->cb); prog("  cb%d frame\n", ci);
                break;
            case 15:
                if (!C->enqueued && take(&in, 2) && !needed(ci)) {   /* drop a command buffer that has no place in the queue yet */
                    for (int i = 0; i < z_nnode; i++) if (z_node[i].cb == ci && z_node[i].alive) { z_node[i].alive = 0; z_n_dropped_enc++; }
                    C->dropped = 1; C->nbar = 0;
                    [z_all removeObject:C->cb];
                    C->cb = nil;
                    prog("  cb%d dropped\n", ci);
                } else if (!C->enqueued) { [C->cb enqueue]; C->enqueued = 1; prog("  cb%d enqueue\n", ci); }
                break;
            case 16: {                                          /* the next CPU set, once it can happen */
                int k = 0;
                while (k < z_ncpu && z_cpu[k].set) k++;
                if (k == z_ncpu) break;
                zdep d = {0};
                dep_cpu(k, &d);
                d.cpu &= ~(1u << k);
                if (!settled(d)) break;
                open_gate();
                cpu_set(k);
                break;
            }
            }
        }
        drain(1);
        fencepost_flush();
        fencepost_stats(s1, ST_COUNT);
        if (z_dump) fprintf(stderr, "---- program\n%s", z_prog);
        int bad = 0, blind = 0;
        for (unsigned i = 0; i < sizeof k_watch / sizeof *k_watch; i++) if (s1[k_watch[i]] != s0[k_watch[i]]) bad = 1;
        for (unsigned i = 0; i < sizeof k_blind / sizeof *k_blind; i++) if (s1[k_blind[i]] != s0[k_blind[i]]) blind = 1;
        if (s1[ST_LOST] > z_n_dropped_enc) { blind = 1; fprintf(stderr, "  lost %ld > %ld encoders in dropped command buffers\n", s1[ST_LOST], z_n_dropped_enc); }
        if (bad || blind) {
            fprintf(stderr, "fuzz_races: %s on a program the model holds to be fully ordered:\n",
                    bad ? "CANDIDATE FALSE POSITIVE" : "ORACLE BLIND (fencepost gave up on something)");
            for (unsigned i = 0; i < sizeof k_watch / sizeof *k_watch; i++)
                if (s1[k_watch[i]] != s0[k_watch[i]]) fprintf(stderr, "  %s +%ld\n", k_watch_name[i], s1[k_watch[i]] - s0[k_watch[i]]);
            for (unsigned i = 0; i < sizeof k_blind / sizeof *k_blind; i++)
                if (s1[k_blind[i]] != s0[k_blind[i]]) fprintf(stderr, "  %s +%ld\n", k_blind_name[i], s1[k_blind[i]] - s0[k_blind[i]]);
            fprintf(stderr, "---- program (gate %s)\n%s---- fencepost's report is in $FENCEPOST_LOG (/tmp/fpfuzz/races-log.txt)\n",
                    gating ? "on" : "off", z_prog);
            if (bad) z_violations++; else z_blind++;
            if (!z_keepgoing) { fp_log_flush(NULL); abort(); }
        }
    }
    return 0;
}
