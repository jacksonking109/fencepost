#import <Foundation/Foundation.h>
#include <stdatomic.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int stream_trace(void)
{
    long (*counts)(long *) = dlsym(RTLD_DEFAULT, "fencepost_test_safety_trace_live");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [[device newCommandQueue] autorelease];
    id<MTLSharedEvent> event = [[device newSharedEvent] autorelease];
    id<MTLBuffer> buffer = [[device newBufferWithLength:4096 options:MTLResourceStorageModeShared] autorelease];
    if (!counts || !queue || !event || !buffer) return 2;
    for (unsigned i = 1; i <= 20000; i++) @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cb blitCommandEncoder];
        if (!encoder) return 2;
        [encoder fillBuffer:buffer range:NSMakeRange(0, 4096) value:0];
        [encoder endEncoding];
        [cb encodeSignalEvent:event value:i];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 2;
    }
    long endpoints;
    long buffers = counts(&endpoints);
    printf("20000 completed, %ld live CB records, %ld live endpoints\n", buffers, endpoints);
    return buffers || endpoints;
}

/* The CPU releases a waiter, and the waiter completes before the thread that set the event runs again. Its completion
 * must not be credited to the GPU signal of the same value, whose producer is still held: the later read races. */
static id<MTLCommandBuffer> g_waiter;
static int g_event_sets;
static int event_set_hook(const char *phase)
{
    if (strcmp(phase, "event-set") || !g_waiter) return 0;
    g_event_sets++;
    [g_waiter waitUntilCompleted];
    usleep(50000);   /* let the completed handlers run */
    return 0;
}

static id<MTLCommandBuffer> event_set_encode(id<MTLCommandQueue> queue, id<MTLSharedEvent> wait, id<MTLBuffer> buffer,
                                             id<MTLBuffer> output)   /* a read if there is an output */
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (wait) [cb encodeWaitForEvent:wait value:1];
    id<MTLBlitCommandEncoder> encoder = [cb blitCommandEncoder];
    if (output) [encoder copyFromBuffer:buffer sourceOffset:0 toBuffer:output destinationOffset:0 size:16];
    else [encoder fillBuffer:buffer range:NSMakeRange(0, 16) value:0];
    [encoder endEncoding];
    return cb;
}

static int event_set(void)
{
    void (*set_hook)(int (*)(const char *)) = dlsym(RTLD_DEFAULT, "fencepost_test_capture_hook");
    void (*flush)(void) = dlsym(RTLD_DEFAULT, "fencepost_flush");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> producer = [device newCommandQueue], waiter = [device newCommandQueue], reader = [device newCommandQueue];
    id<MTLSharedEvent> gate = [device newSharedEvent], event = [device newSharedEvent];
    id<MTLBuffer> buffers[5];
    for (int i = 0; i < 5; i++)
        buffers[i] = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!set_hook || !flush || !producer || !waiter || !reader || !gate || !event || !buffers[4]) return 2;
    set_hook(event_set_hook);

    id<MTLCommandBuffer> write = event_set_encode(producer, gate, buffers[0], nil);
    [write encodeSignalEvent:event value:1];
    [write commit];
    flush();
    id<MTLCommandBuffer> wait = event_set_encode(waiter, event, buffers[1], buffers[2]);
    [wait commit];
    flush();   /* the wait is now bound to the producer's signal */
    g_waiter = wait;
    event.signaledValue = 1;
    g_waiter = nil;
    id<MTLCommandBuffer> read = event_set_encode(reader, nil, buffers[0], buffers[3]);
    [read commit];
    flush();
    int held = write.status != MTLCommandBufferStatusCompleted;
    gate.signaledValue = 1;
    [write waitUntilCompleted];
    [read waitUntilCompleted];
    return g_event_sets != 1 || !held || wait.status != MTLCommandBufferStatusCompleted;
}

/* One thread enqueues a command buffer and stalls before Metal's own call; another commits a second one on the same
 * queue, which Metal starts at once, unordered with a held write. When the first is committed, after the write has
 * finished, the second must not be taken for one that had to wait for it: it raced. Its copy has run by then, but an
 * event keeps it from completing: Metal still calls it Committed, so its status does not show that it started. */
static dispatch_semaphore_t g_parked, g_resume;
static atomic_int g_enqueues;
static int enqueue_hook(const char *phase)   /* parks the first enqueue only */
{
    if (strcmp(phase, "before-enqueue") || atomic_fetch_add(&g_enqueues, 1)) return 0;
    dispatch_semaphore_signal(g_parked);
    dispatch_semaphore_wait(g_resume, dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC));
    return 0;
}

static int enqueue_order(void)
{
    void (*set_hook)(int (*)(const char *)) = dlsym(RTLD_DEFAULT, "fencepost_test_capture_hook");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue], producer = [device newCommandQueue];
    id<MTLSharedEvent> gate = [device newSharedEvent], copied = [device newSharedEvent], end = [device newSharedEvent];
    MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> data = [device newBufferWithLength:16 options:options], output = [device newBufferWithLength:16 options:options];
    if (!set_hook || !queue || !producer || !gate || !copied || !end || !data || !output) return 2;
    g_parked = dispatch_semaphore_create(0);
    g_resume = dispatch_semaphore_create(0);
    set_hook(enqueue_hook);

    id<MTLCommandBuffer> first = [queue commandBuffer];
    dispatch_semaphore_t enqueued = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [first enqueue];
        dispatch_semaphore_signal(enqueued);
    });
    if (dispatch_semaphore_wait(g_parked, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC))) return 2;
    id<MTLCommandBuffer> write = event_set_encode(producer, gate, data, nil);
    [write commit];
    id<MTLCommandBuffer> read = event_set_encode(queue, nil, data, output);
    [read encodeSignalEvent:copied value:1];
    [read encodeWaitForEvent:end value:1];
    [read commit];
    for (int i = 0; i < 3000 && copied.signaledValue < 1; i++) usleep(1000);
    int raced = copied.signaledValue == 1 && write.status != MTLCommandBufferStatusCompleted;
    gate.signaledValue = 1;
    [write waitUntilCompleted];
    dispatch_semaphore_signal(g_resume);
    if (dispatch_semaphore_wait(enqueued, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) return 2;
    [first commit];
    end.signaledValue = 1;
    [first waitUntilCompleted];
    [read waitUntilCompleted];
    return !raced || read.status != MTLCommandBufferStatusCompleted;
}

/* As above, but the second one commits behind a third, enqueued while the first is stalled. Metal holds it for the
 * third's commit, which comes after the write has finished: no race, though the first is committed last. */
static int enqueue_chain(void)
{
    void (*set_hook)(int (*)(const char *)) = dlsym(RTLD_DEFAULT, "fencepost_test_capture_hook");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue], producer = [device newCommandQueue];
    id<MTLSharedEvent> gate = [device newSharedEvent];
    MTLResourceOptions options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> data = [device newBufferWithLength:16 options:options], output = [device newBufferWithLength:16 options:options];
    if (!set_hook || !queue || !producer || !gate || !data || !output) return 2;
    g_parked = dispatch_semaphore_create(0);
    g_resume = dispatch_semaphore_create(0);
    set_hook(enqueue_hook);

    id<MTLCommandBuffer> first = [queue commandBuffer], third = [queue commandBuffer];
    dispatch_semaphore_t enqueued = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [first enqueue];
        dispatch_semaphore_signal(enqueued);
    });
    if (dispatch_semaphore_wait(g_parked, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC))) return 2;
    id<MTLCommandBuffer> write = event_set_encode(producer, gate, data, nil);
    [write commit];
    [third enqueue];
    id<MTLCommandBuffer> read = event_set_encode(queue, nil, data, output);
    [read commit];
    gate.signaledValue = 1;
    [write waitUntilCompleted];
    int held = read.status == MTLCommandBufferStatusCommitted;
    [third commit];
    dispatch_semaphore_signal(g_resume);
    if (dispatch_semaphore_wait(enqueued, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) return 2;
    [first commit];
    [first waitUntilCompleted];
    [read waitUntilCompleted];
    return !held || read.status != MTLCommandBufferStatusCompleted;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 2) return 2;
        const char *mode = argv[1];
        if (!strcmp(mode, "stream")) return stream_trace();
        if (!strcmp(mode, "event-set")) return event_set();
        if (!strcmp(mode, "enqueue-order")) return enqueue_order();
        if (!strcmp(mode, "enqueue-chain")) return enqueue_chain();
        if (!strcmp(mode, "log")) {
            void (*probe)(void) = dlsym(RTLD_DEFAULT, "fencepost_test_safety_log");
            if (!probe) return 2;
            probe();
            puts("detector returned with blocked pipe");
            fflush(stdout);
            return 0;
        }
        char symbol[96];
        snprintf(symbol, sizeof symbol, "fencepost_test_safety_%s", mode);
        int (*probe)(void) = dlsym(RTLD_DEFAULT, symbol);
        return probe ? !probe() : 2;
    }
}
