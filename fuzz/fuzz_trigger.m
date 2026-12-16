/* Fuzzes trigger_read_request: the parser for the trigger and capture request files, which another
 * process writes. The pid is pinned to 4242 so the accept path is reachable and crashes reproduce. */
#include <unistd.h>
#include <ctype.h>
#define FENCEPOST_FUZZ
#define getpid() ((pid_t)4242)
#include "../src/fencepost.m"

/* Independent model of the documented behaviour: line one is the reason; an optional line two
 * "pid=<n>" restricts the request to that process. No line two, or one not starting with "pid=",
 * means every process accepts. */
static int model(const uint8_t *d, size_t n)
{
    if (!n) return 0;
    const uint8_t *nl = memchr(d, '\n', n);
    if (!nl) return 1;
    size_t start = (size_t)(nl - d) + 1, tn = MIN(n - start, (size_t)31);
    char t[32];
    memcpy(t, d + start, tn);
    t[tn] = 0;
    if (tn < 4 || memcmp(t, "pid=", 4)) return 1;
    const char *p = t + 4, *digits;
    while (isspace((unsigned char)*p)) p++;
    int neg = 0;
    if (*p == '+' || *p == '-') neg = *p++ == '-';
    digits = p;
    long long v = 0;
    while (*p >= '0' && *p <= '9') { if (v < 1000000) v = v * 10 + (*p - '0'); p++; }
    const char *end = p == digits ? t + 4 : p;
    if (neg) v = -v;
    if (*end == '\r') end++;
    return v == 4242 && (*end == '\n' || (end == t + tn && tn < 31));
}

static int g_fd = -1;

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size > 4096) return 0;
    if (g_fd < 0) {
        char path[] = "/tmp/fpfuzz-trigger-XXXXXX";
        g_fd = mkstemp(path);
        if (g_fd < 0) abort();
        unlink(path);
    }
    if (ftruncate(g_fd, 0) || (size && pwrite(g_fd, data, size, 0) != (ssize_t)size) || lseek(g_fd, 0, SEEK_SET)) abort();

    const size_t capacity = sizeof g_capture_reason;   /* both callers use 33 */
    char *reason = malloc(capacity);
    memset(reason, 0x5a, capacity);
    struct timespec stamp = { 7, 9 }, mtime = { 0, 0 };
    int got = trigger_read_request(g_fd, reason, capacity, stamp, &mtime);
    int want = model(data, size);
    if (got != want) {
        fprintf(stderr, "result %d, model %d\n", got, want);
        abort();
    }
    if (size) {
        size_t length = MIN(MIN(size, (size_t)256), capacity - 1);
        if (memcmp(reason, data, length) || reason[length] || mtime.tv_sec != 7 || mtime.tv_nsec != 9) abort();
    } else if (mtime.tv_sec) abort();
    free(reason);
    return 0;
}
