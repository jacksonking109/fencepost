/* Fuzzes the environment parsing in capture_init and ring_init_triggers. Input lines become the
 * values of the variables below, in order. File paths are pinned to "" so nothing touches disk. */
#define FENCEPOST_FUZZ
#include "../src/fencepost.m"

static const char *const k_names[] = {
    "FENCEPOST_TRIGGER_RACE", "FENCEPOST_TRIGGER_GPUERR", "FENCEPOST_MAX_DUMPS",
    "FENCEPOST_MAX_MANUAL_DUMPS", "FENCEPOST_MAX_AUTO_DUMPS", "FENCEPOST_TRIGGER_SPIKE",
    "FENCEPOST_TRIGGER_COOLDOWN", "FENCEPOST_CAPTURE_FRAMES", "FENCEPOST_CAPTURE_IDLE_SECS",
    "FENCEPOST_CAPTURE_MAX_SECS", "FENCEPOST_CAPTURE_MAX", "FENCEPOST_CAPTURE_MIN_FREE_GB",
    "FENCEPOST_CAPTURE_COOLDOWN", "FENCEPOST_CAPTURE_ON",
};
enum { NAMES = sizeof k_names / sizeof *k_names };

static int finite_nonneg(double v) { return isfinite(v) && v >= 0; }
/* A huge but finite setting can overflow to +inf when scaled to ns; that means "never", as asked. */
static int nonneg(double v) { return !isnan(v) && v >= 0; }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static FILE *sink;
    if (!sink) {
        sink = fopen("/dev/null", "w");
        setenv("MTL_CAPTURE_ENABLED", "1", 1);
        setenv("FENCEPOST_TRIGGER_FILE", "", 1);
        setenv("FENCEPOST_CAPTURE_FILE", "", 1);
        unsetenv("FENCEPOST_SPIKE");
    }
    tl_log_final = sink;                 /* fp_log needs fp_init's queue otherwise */
    if (size > 2048) return 0;

    char *copy = malloc(size + 1);
    memcpy(copy, data, size);
    copy[size] = 0;
    char *line = copy;
    for (int i = 0; i < NAMES; i++) {
        if (!line) { unsetenv(k_names[i]); continue; }
        char *next = strchr(line, '\n');
        if (next) *next++ = 0;
        if (*line == 0x7f) unsetenv(k_names[i]);   /* DEL = leave the variable unset */
        else setenv(k_names[i], line, 1);
        line = next;
    }

    /* Defaults, as at load time. */
    g_ring_race = 1; g_ring_gpuerr = 1;
    g_spike_factor = FP_SPIKE_FACTOR; g_spike_min_ns = FP_SPIKE_MIN_NS; g_cooldown_ns = 5e9;
    g_capture_on = 0;
    free(g_trigger_file); g_trigger_file = NULL;
    free((void *)g_capture_prefix); g_capture_prefix = NULL;
    free((void *)g_capture_file); g_capture_file = NULL;
    if (g_capture_reporter) { dispatch_release(g_capture_reporter); g_capture_reporter = NULL; }

    ring_init_triggers();
    capture_init("/tmp/fpfuzz-capture-unused");

    int bad = 0;
    if (!finite_nonneg(g_spike_factor)) bad |= 1;
    if (!nonneg(g_spike_min_ns)) bad |= 2;
    if (!nonneg(g_cooldown_ns)) bad |= 4;
    if (!finite_nonneg(g_capture_cooldown)) bad |= 8;
    if (g_capture_frames < 1 || g_capture_idle_secs < 1 || g_capture_max_secs < 1) bad |= 16;
    if (g_ring_race < 0 || g_ring_race > 2 || (g_ring_gpuerr != 0 && g_ring_gpuerr != 1)) bad |= 32;
    if (g_capture_on & ~(unsigned)(CAP_RACE | CAP_GPU_ERROR | CAP_SPIKE)) bad |= 64;
    if (g_trigger_file || g_capture_file) bad |= 128;
    if (bad) {
        fprintf(stderr, "bad state %#x: spike %g:%g cooldown %g capture cooldown %g\n", bad,
                g_spike_factor, g_spike_min_ns, g_cooldown_ns, g_capture_cooldown);
        abort();
    }
    free(copy);
    return 0;
}
