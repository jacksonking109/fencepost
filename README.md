# <img src="docs/banner.png" alt="fencepost: a race detector for Metal GPU synchronisation">

A race detector for Metal GPU synchronisation. Inject it into a Metal 3 or Metal 4 program to find encoders
that touch the same memory without ordering between their accesses.

## Quick start

From a source checkout on a Mac with the macOS 26 SDK, run the bundled detector checks or trace your own executable.

```sh
./build.sh
out/fencepost run out/fptest                          # the bundled detector checks
out/fencepost run /path/to/your-metal-program
out/fencepost run --trace /path/to/your-metal-program # also a Perfetto timeline per process
```

`fencepost run` injects the library, writes each process's reports to its own log and prints a digest of every
process's summary when the program exits (see [The fencepost command](#the-fencepost-command)). Injecting the library
yourself with `DYLD_INSERT_LIBRARIES` works too; reports then go to stderr. Open a timeline JSON in Perfetto.
Prebuilt binaries are available under [Download](#download).

```
fencepost: RACE read-after-write on texture 64x64, pixel format 70, 1 levels 0x7ff6cb75e1c0, level 0, slice 0
  first : blit encoder #18 (command buffer #8, encoder 1, queue 1) writes it: blit destination
  second: render encoder #19 (command buffer #8, encoder 2, queue 1) reads it: useResource, vertex stage
  why   : both are in command buffer #8 and no fence orders them; untracked resources need updateFence in the
          first and waitForFence in the second
```

## Why

Metal 3 can order GPU work for resources it tracks. Metal 4 queues require explicit synchronisation. Translation layers (DXMT, MoltenVK, D3D12 runtimes) and
many engines create resources with `MTLHazardTrackingModeUntracked`, or reach them through argument buffers Metal does
not track, because tracking costs CPU time. Then ordering is the program's job, through `updateFence`/`waitForFence`
and `MTLEvent` signals and waits. Forget one and two passes overlap on the GPU: a read sees half-written data, and a
frame flickers. The bug comes and goes with timing, it often disappears under a frame capture (captures serialise the
GPU), and Metal's API validation does not report it. Vulkan has a synchronisation validation layer for this class of
bug. As far as we could find, Metal has nothing like it.

fencepost judges ordering the way ThreadSanitizer does for CPU threads: from the synchronisation the program
*encoded*, not from when the GPU happened to run things. So it reports a race even on a run where the race did not
show.

## What it checks

**Resource races.** On Metal 3, for each untracked texture or buffer, fencepost records which encoder reads or writes it, through:
- render pass attachments (load, store, MSAA resolve, visibility buffer);
- `useResource` (with its usage and stages);
- vertex/fragment/compute bindings;
- index and indirect buffers;
- blits, with exact byte ranges, mip levels and slices.

Texture views are mapped onto the storage they share, so two views of different mip levels do not conflict. Two
conflicting accesses (at least one a write) whose encoders have no ordering path between them are a race.

On Metal 3 and Metal 4, a `DontCare` store discards the attachment. A resolve-only MSAA store writes the resolve
target alone. Metal 3 also uses the final store action set on the encoder when the descriptor defers that choice.

**Declared barriers.** On Metal 3, a runtime that reaches resources only through argument buffers or residency sets (bindless
D3D12, for one) gives fencepost nothing to see. Such a runtime can still say what ordering it *means*:

```c
void (*fp_barrier)(id) = dlsym(RTLD_DEFAULT, "fencepost_barrier");   /* NULL when fencepost is not injected */
if (fp_barrier) fp_barrier(commandBuffer);   /* at a D3D12 ResourceBarrier, a Vulkan pipeline barrier, ... */
```

Every encoder submitted to that queue before the call must then be ordered before every encoder after it. fencepost
checks that ordering against the encoded fences and events, and against stage barriers on Metal 4. This check also works when resource accesses are invisible. A render encoder that waits
only before its fragment stage is reported separately: its vertex stage can still overlap.

An encoder the runtime orders by other means (a present blit that touches only tracked resources, say) can be left out
of these checks as an earlier encoder with `fencepost_exempt(encoder)`, called while it is open. Its resource accesses
are still checked.

**How parallel each frame is.** Too much synchronisation costs as well: encoders chained one after another leave the
GPU nothing to overlap. For each Metal 3 frame, fencepost counts the encoders and finds the longest chain ordered by
fences and events. The running summary prints the medians. Metal 4 has [different chain limits](#limits).

```
fencepost:   frames: 833; median of the last 833: 4 encoders, longest ordered chain 2 (parallelism 2.00); idle GPU (all earlier work done) at 1.3 commits per frame
```

Parallelism 1.00 means every encoder waits for the one before it. "Idle GPU" counts commits made when every
earlier command buffer had already completed: the GPU sat idle, waiting for the CPU (or for vsync). 1.3 per frame
means that, on average, the CPU let the GPU run dry 1.3 times each frame; near 0 means the CPU kept it fed. `FENCEPOST_CHAIN=N`
lists frame N's chain, with runs of the same pass folded (labels compared without `#<number>`):

```
fencepost: CHAIN frame 300: 4 encoders; the longest chain the synchronisation forces to run one after another has 2 (parallelism 2.00)
  1           render  "R#301 MainVS|MainPS 640x480"
  2           blit    "B f6 join"
```

A program that does not present, or wants its own frame boundaries, calls `fencepost_frame(commandBuffer)` (found with
`dlsym` like `fencepost_barrier`); from its first call, presents no longer end frames.

## The fencepost command

`fencepost` sits next to the library (in `out/` or the release folder) and wraps the pieces:

```
fencepost run [options] [--] program [args]   run a program with fencepost injected
fencepost trigger [reason] [--pid N]          save a timeline dump from processes run with --ring
fencepost capture [reason] [--pid N]          start an Xcode capture in processes run with --capture
fencepost compare A.json B.json               compare two timelines
```

`fencepost run` options:

| Option | Meaning |
|---|---|
| `--out DIR` | where logs, timelines and captures go (default `~/Library/Logs/fencepost/<date>-<time>`) |
| `--stderr` | reports on stderr as they happen, instead of `<out>/fp-<pid>.log` and the exit digest |
| `--trace` | stream a timeline per process (`FENCEPOST_TRACE`) |
| `--ring N` | keep the last N frames and dump them on a race, GPU error, spike or request (`FENCEPOST_RING`) |
| `--capture`, `--capture-on LIST` | Xcode captures on request, or also automatically on `race`, `gpu-error`, `spike` |
| `--no-app` | don't open Fencepost Trigger.app (by default `--ring` and `--capture` open it for the hotkeys) |
| `--arch arm64\|x86_64` | run one slice of a universal program |
| `-e VAR=VALUE` | any other [knob](#knobs-environment), repeatable |
| `--dry-run` | print the command it would run |

It sets the variables only for the program it starts, so macOS doesn't strip them on the way. It warns when they
would be stripped anyway: a script (its interpreter starts first) or a system binary. For a game under Wine, point
it at Wine's own `wine` binary, not a launcher script:

```sh
fencepost run --ring 120 -- /path/to/Wine.app/Contents/bin/wine game.exe
```

Every Wine process gets its own log. A Wine process inherits the environment of the Wine process that starts it,
so a game launched by a Steam that was already running without fencepost isn't traced: quit Wine first and start
the launcher itself through `fencepost run`.

## Timeline (FENCEPOST_TRACE)

```
FENCEPOST_TRACE=/tmp/fencepost-%p.json DYLD_INSERT_LIBRARIES=$PWD/out/libfencepost.dylib your-metal-program
```

In [Perfetto](https://ui.perfetto.dev/), choose **Open trace file** and select the JSON for the process that encoded
the work. Chrome's `chrome://tracing` also reads it. The **Frames** track spans present to present (or the
program's explicit frame boundaries) and carries the chain length, parallelism and idle-commit count. The first frame
starts when fencepost sees the first command buffer. Each queue has command buffer and encoder tracks, with extra
lanes for overlapping slices. In a GPU-timed command buffer, an encoder without GPU samples gets a short estimated
slice after the preceding encoder or at the command buffer start. It has `gpu_time: false` and `estimated: true`.
When the command buffer has no GPU span, its encoders use a separate CPU encode time queue track.
The **CPU encode** tracks show the work of creating and ending encoders on each CPU thread.
The **CPU submit** tracks show Metal 3 and Metal 4 commit timestamps and wall-clock time in blocking Metal
calls, encoder creation calls, and intervals from factory return through `endEncoding` return. Encoder intervals
use the creating thread's track, with extra lanes for overlapping open intervals. Shared-event wait slices
include whether the wait timed out. Metal 4 queue `waitForEvent:value:` and
`waitForDrawable:` appear as `queue wait (encoded)` slices. These calls encode GPU dependencies.

Arrows show fence waits, event waits and work that completed before the next commit. Event arrows start on the
signalling command buffer. Each command buffer can receive one completed arrow from the latest observed completion
per queue at commit. Race and declared-barrier markers carry the same detail as the log, including hits that repeat
or exceed its report limit. The `overlapped_on_gpu` argument is `true` if the two sampled GPU spans intersect,
`false` if both were sampled and did not intersect, and `null` if either sampled span is unavailable. `gpu_order`
says which way round they ran on this run: `"overlapped"`, `"reversed"` (the second finished before the first
started: the ordering the program needed was inverted, not just missing) or `"in order"` (the race did not show on
this run), `null` without both spans.
The streaming trace keeps up to 20,000 of these markers. Perfetto can omit arrows whose destination ran earlier than the
source finished, or attach an arrow to a diagnostic marker at the destination's start. The JSON retains both
endpoints. The **fencepost summary** gives the detector counters and trace counts.

On Metal 3, GPU timestamps require stage-boundary sampling and measure whole encoders. Render spans run from
vertex start to fragment end. Empty passes, parallel render encoders and systems without usable counter samples
have no per-encoder GPU timing. For timestamped passes fencepost passes Metal a descriptor copy (or makes a
descriptor for the descriptorless calls). A program that attaches its own counter sample buffers at the same stage
boundaries, such as Madeira with `gpu-pass-profile`, keeps its samples. Fencepost skips sampling those encoders
and also skips sampling if all attachment slots are occupied.

Set `FENCEPOST_TRACE_GPU=0` to disable per-encoder sampling and keep command buffer GPU timing.

The trace is flushed with running summaries and on exit. Perfetto can read the complete records in a file whose
process stopped before writing the closing bracket.

### Compare two traces

```sh
python3 -I tools/fencepost-compare.py A.json B.json --frames 120:240
python3 -I tools/fencepost-compare.py A.json B.json --json
```

`--frames N:M` selects recorded frame numbers inclusively in both traces. Omit it to include all recorded frames.
The table shows the median, nearest-rank p90 and maximum of each metric's samples, plus each trace's total and the ratio
of B's total to A's. Rows with the largest fold change come first in either direction. Missing measurements and
ratios with a zero baseline display as `n/a` (`null` in JSON). JSON also includes the selected frame numbers and the
sample count for each metric. A total requires a value for every selected frame.

| Metric | Trace source |
| --- | --- |
| Frame time | Duration of the `frame` slice on the Frames track, converted from microseconds to milliseconds. |
| GPU time | Union of GPU-timed `command buffer` slices assigned to the frame by their first recorded encoder. Overlap across queues counts once. Untimed submissions and slices without a matching encoder are excluded, so this measures recorded submission time. A Metal 4 batch has one timing span. |
| Command buffers | Distinct `cb` IDs on Metal 3 encoder slices or `logical_cb` IDs within each Metal 4 batch, assigned to the first recorded frame for that buffer. Encoderless command buffers lack a frame join in these traces. |
| Render, compute and blit encoders | Counts of the corresponding encoder slices using `args.frame`. Counts are unavailable when the number of encoder records disagrees with the frame's encoder total. |
| Draws and dispatches | Direct draw calls on render encoders and direct dispatch calls on compute encoders. Each API call counts once, regardless of instance count or grid size. JSON under `encoder_work_by_kind` also includes tile dispatches on render encoders and separate counts for calls with indirect arguments and ICB executes. Metal 4 compute encoders can issue blits, which contribute zero dispatches. |
| Draws per render encoder and dispatches per compute encoder | The matching direct call count divided by the number of encoders of that kind in the frame. Empty encoders count in the divisor. A frame with no matching encoder has no sample. The table total sums the per-frame averages. |
| Encoder creation CPU | Sum of encoder factory call durations in milliseconds per submission frame. Metal 3 covers render, compute and blit factories, including descriptor and dispatch-type variants. Metal 4 covers render (including options), compute and machine learning. Metal 4 blits use the compute encoder. JSON splits the sums by encoder kind under `encoder_cpu_by_kind`. |
| Encoder open CPU | Sum of elapsed milliseconds from factory return through `endEncoding` return, assigned to the same frame and grouped by kind as creation. Overlap, blocking and time between API calls are included. |
| Attachment load/store pairs on the same texture | An attachment load preceded by a render attachment store to the same texture object, on the same queue in the same frame, including resolve targets. Each loading encoder can contribute one pair per texture. The trace records the effective load and store actions for each populated color, depth and stencil slot, including explicit store-action overrides and the endpoints of stitched Metal 4 passes. |
| Fence and event wait entries | Lengths of the encoder's `fence_waits` and `event_waits` arrays. Metal 4 fence waits come from `fence wait` entries in `mtl4_sync`. An active event wait can appear on multiple encoders. Each recorded entry contributes to the count. |
| Encoded queue waits | Count of calls to Metal 4 queue `waitForEvent:value:` and `waitForDrawable:` per frame. Each call is counted once. |
| CPU blocked | Sum of wall-clock time per frame, in milliseconds, in `waitUntilCompleted`, `waitUntilScheduled`, `waitUntilSignaledValue:timeoutMS:` and `nextDrawable`. Each call contributes its full duration to the frame active when it starts. Times on different CPU threads are added even if they overlap. A recorded frame with no calls contributes zero. JSON includes the same per-frame statistics in milliseconds for each observed selector under `cpu_blocked_by_selector`. |
| CPU commit gaps | Difference between consecutive `cpu commit` instants in the same frame, in milliseconds, across all threads and queues. Each gap contributes one sample. A Metal 4 batch contributes one commit instant. Frames with fewer than two commits contribute no gaps. |

The wait hooks install only when `FENCEPOST_TRACE` enables tracing, except `waitUntilSignaledValue:timeoutMS:`, which is
always hooked because race analysis uses its result; it records timing only with tracing. CPU blocked covers the four Metal calls
listed above. It omits Wine/NT waits, application semaphores and other waits outside those calls.

Older traces without the `cpu_timing` flag in process metadata show `n/a` for encoded queue waits and CPU commit
gaps. Traces without the `cpu_waits` flag show `n/a` for CPU blocked. Compare counts older Metal 4 queue waits
under Encoded queue waits even when the trace labeled them `cpu wait`.

The encoder metrics cover completed, recorded encoders. They omit Metal 3 parallel render encoders, failed
factory calls, and work inside ICBs. Creation timing measures the Metal factory call used by the trace, which
can be the descriptor variant when GPU sampling is enabled. Open time measures wall time, including time
spent outside Metal while the encoder is open. Attachment pairs group by object identity, so texture views,
heap aliases, subresources, cross-queue or cross-frame transitions, and physical GPU memory traffic are
outside the metric. Traces predating `encoder_work` and `encoder_cpu` lack the corresponding measurements.

## Metal 4

On macOS 26 and later with a Metal 4 device, fencepost records queues, command buffers, render and compute
encoders (including blit commands), and queue event signals and waits. A commit that batches several command
buffers has one GPU span from commit feedback. Sampled encoders have individual spans within it. The trace
puts overlapping encoders in separate lanes and uses their samples to annotate race markers.

### Resources and pipeline reflection

Race analysis tracks render attachments, copies, fills, mipmap generation, and the argument-table bindings
that each draw or dispatch uses. When Metal supplies a GPU address inside a known buffer without a length,
the access covers the rest of that buffer. Texture views are checked against their underlying storage.
The summary counts unresolved addresses and resource IDs.

Argument-table slots take their read/write access from the bound pipeline's binding reflection, per stage. A
slot that a stage's shader does not declare or use has no access in that stage, so a table bound at
Vertex|Fragment counts a buffer only in the stage that reads it. `const` buffers and read textures are reads,
write-only textures are writes, and read-write bindings are definite writes. Metal reflects every non-`const`
`device` pointer as read-write, even when the shader only reads it. `FENCEPOST_MTL4_RW=possible` reports those
buffer conflicts as possible races. Read-write textures remain definite writes. Fencepost requests reflection
when pipelines are built:
- through the device (`newComputePipelineStateWith…`, `newRenderPipelineStateWith…`, tile and mesh variants,
  synchronous and asynchronous), once the process has made a Metal 4 queue, command buffer, argument table or
  compiler, so programs that use only Metal 3 build their pipelines unchanged. It adds
  `MTLPipelineOptionBindingInfo`, except with `MTLPipelineOptionFailOnBinaryArchiveMiss`;
- through `MTL4Compiler` (compute, render and specialization, with and without dynamic linking, synchronous and
  `MTL4CompilerTask`), from a copy of the app's descriptor with `shaderReflection` including `BindingInfo`.

An app that requests no Metal 4 compiler reflection still sees nil from `pipeline.reflection`.
An app that requests reflection through the device API also gets the bindings, even when it omits the
binding information option. If the added reflection causes a build to fail, fencepost retries
the original request for synchronous and asynchronous calls. Pipelines fencepost did not see built (binary
archives, data sets, device pipelines made before the first Metal 4 object) use their own reflection when Metal kept one, and
are otherwise counted as "access unknown" in the summary. Their slots fall back to reads, or to possible writes
with `FENCEPOST_BIND_MAYWRITE=1`.

### Ordering between encoders

Queue submission order alone does not order resource accesses. The source stage must cover the producer's
access, and the destination stage must cover the consumer's. For example, a Blit → Dispatch barrier leaves an
earlier Dispatch write unordered.

A consumer barrier orders the specified stages of earlier encoders before matching work after the barrier in
its own encoder and in later encoders on the queue. The SDK header describes only the current encoder.
Fencepost applies the broader rule in Apple's online documentation. The race suite checks it across command
buffers and commits. [Apple's consumer barrier reference](https://developer.apple.com/documentation/metal/mtl4commandencoder/barrierafterqueuestages:beforestages:visibilityoptions:)

A producer barrier orders earlier commands in its own encoder before work at the specified stages in later
encoders. Two barriers chain through a shared stage only if both cover an operation in that stage, which can
be a fence update or wait. A barrier between stages inside one encoder (`barrierAfterEncoderStages:`) chains with the
others in the same way, but does not order the loads at the start of a render pass. Fences order covered work on the same queue. Queue event signals and waits order
work across queues, including between Metal 3 and Metal 4. Commit feedback orders completed work before a
later submission. The trace summary counts waits with missing event records in `event_wait_lookup_misses`
and waits whose signal history has become unavailable in `event_wait_unknown_signals`. These waits resolve
without a dependency edge, and races involving the waiting encoder are reported as *possible*. Signal records follow
the event object’s lifetime. If an evicted signal value could satisfy a wait, fencepost counts its source as unknown.
When a Metal 4 queue wait completes, fencepost marks done only the work before the signal that released it: the one
with the lowest satisfying value. If two queues signalled that value, or the CPU set it, nothing is marked.

Render attachments load at the start of the pass and store at its end, both in the Fragment stage. Apple's
documentation leaves the effect of an in-encoder wait on the load unspecified. Fencepost treats a consumer
barrier or fence wait covering Fragment before the first draw as covering both loads and stores. After a draw,
it covers stores only. A Fragment fence update or producer barrier covers stores only if it follows the last
draw. One before or between draws leaves the stores and subsequent draws uncovered. A pass stitched across
command buffers in one commit loads in its first segment and stores in its last. Fragment work in those
segments follows submission order.

In the race suite’s stitched pass, a separate writer conflicts with the resumed segment’s store.

```text
fencepost: RACE write-after-write on Metal 4 texture 0x1, levels [0,1), slices [0,1)
  first : render encoder #3 "MTL4 outside writer" (command buffer #3, encoder 1, queue 0) writes it: attachment, Fragment stage
  second: render encoder #1 "MTL4 resume" (command buffer #1, encoder 1, queue 0) writes it: attachment, Fragment stage
  why   : no Metal 4 ordering covers Fragment -> Fragment
```

### Timing, frames and capture

Fencepost submits `commit:count:` as `commit:count:options:` with fresh options for its own feedback. For
app options it tracks, it transfers the registered handlers to fresh options for that submission. Each handler
registration is consumed once, including when the app reuses its options.

With GPU tracing on, fencepost writes two Relaxed timestamps per sampled render or compute encoder. Render
samples run from Vertex before the first draw to Fragment after the last. Fencepost resolves the timestamps on
commit feedback. See [Timeline](#timeline-fencepost_trace) for the sampling switch.

Sampled spans measure elapsed GPU time. In a fixed-workload probe, the GPU clock varied by up to about 9×
within and between commits, so the same work took different amounts of time. In about 0.1–1% of encoders,
a Relaxed start timestamp landed late, shortening the span and leaving a gap before it. Use spans to compare
ordering, overlap and relative cost. A span of a given length can represent different amounts of work.

Each device has 4,096 timestamp entries, enough for 2,048 encoder pairs across outstanding submissions.
When the heap fills, the encoder type is unsupported (machine learning or suspend/resume render segments),
or the timestamp pair is invalid, the trace estimates the encoder's position. With GPU sampling enabled,
these fallbacks count toward `sampling_skipped`.

`signalDrawable:` marks the end of a frame. Programs can use `fencepost_frame` to supply their own frame
boundaries. See [Catching a bad frame](#catching-a-bad-frame-fencepost_ring) for ring triggers and dumps.
See [Xcode capture](#xcode-capture) for Metal 4 capture settings and frame boundaries.

### Limits

Fencepost records a queue's events in the order its hooks see them. When two threads submit to the same
`MTL4CommandQueue` without the app serializing those calls, Metal can see them in a different order.

Metal 4 analysis covers races between encoders. It skips within-encoder races, argument-buffer and indirect
resource contents, and `MTL4VisibilityOptions` correctness. Residency-set membership alone supplies no
accesses. The summary counts encoders with residency sets and no visible accesses, machine-learning encoders,
and acceleration-structure builds. Frame chains follow queue event ordering. Stage barriers and fence waits
can serialize work without extending the reported chain, so parallelism can read higher than the GPU achieved.
The [coverage line](#reading-the-summary) counts every encoder that ran with a residency set.

## Catching a bad frame (FENCEPOST_RING)

```
FENCEPOST_RING=10 FENCEPOST_TRACE=/tmp/fencepost DYLD_INSERT_LIBRARIES=$PWD/out/libfencepost.dylib your-metal-program
```

Fencepost keeps the last 10 frames of timeline in memory. A trigger on frame 30 keeps frames 21 through 30,
then records two more by default. Once their analysis and GPU timings are available, fencepost logs the path
to `<prefix>-<pid>-f<frame>-<reason>.json`. Open that file in Perfetto and find **TRIGGER** on the **Frames**
track. Each dump includes its own track names and summary. On normal exit a pending dump contains the work
available so far.

A new race or ORDER signature that gets a detailed report triggers `race`. A command buffer error triggers
`gpu-error` and includes the error description. A long CPU frame triggers `spike` when its boundary-to-boundary
duration exceeds both the previous 120 frames' median times the factor and that median plus the minimum increase.
With `MTL_CAPTURE_ENABLED=1`, timeline spikes default to off because capture instrumentation changes frame timing.
Set `FENCEPOST_TRIGGER_SPIKE=4:50` or `FENCEPOST_SPIKE=1` to enable the usual threshold.
A program can also call `void fencepost_trigger(const char *reason)` through `dlsym`. Only processes that have
encoded work accept triggers.

To mark a glitch yourself, run `printf 'flicker\n' > /tmp/fencepost-trigger-$(id -u)`. Fencepost checks for a
newer modification time at commit, at most once every 250 ms. The request file must belong to the effective
user of the traced process. An existing file owned by that user establishes the starting time.
The first line supplies the reason (up to 32 characters, sanitised to `[a-z0-9-]`), or `manual` for an empty
line. An empty file is ignored until it contains a line. Fencepost only reads the file, so several processes
can observe the same update. Set
`FENCEPOST_TRIGGER_FILE` to use a different path.

The memory cap evicts the oldest frames first and can shorten either side of a capture. A command buffer belongs
to its first encoder's frame. Arrows and diagnostic markers belong to their destination frame. The summary counts
arrows and markers dropped because their source is outside the dump, frame evictions, and triggers suppressed
while another dump was pending, during cooldown, or after the dump limit. Detector counters cover the process
up to the dump.

Manual requests (trigger file, hotkey, CLI, `fencepost_trigger`) and automatic ones (race, GPU error, spike) have
separate cooldowns, so an automatic dump never holds off one you asked for. A manual request that arrives while
another dump is still collecting frames is queued and saved as the next dump; a second one is refused. Fencepost
logs a line for every manual request it queues or refuses, with the reason.

### Hotkey helper

Run `./build.sh`, then `open "out/Fencepost Trigger.app"`. A fence icon appears in the menu bar. Choose
**Save timeline now** in its menu or press **Control–Option–Command–F**. Both target the frontmost app's process. If the helper itself is
frontmost or there is no frontmost app, the request goes to all traced processes. The global hotkey takes
that combination away from the game while the app runs. If macOS can't register it, the menu shows
**Global hotkey unavailable**. The hotkeys only work while the app runs: a traced process with a trigger or capture
file logs a line at startup if the app isn't running.

The icon gets a dot while any program runs with fencepost loaded, and the menu lists them by name and
pid. A tick or an exclamation mark shows for a second after a request is saved or fails. Each traced
process keeps a small file in `/tmp/fencepost-live-<uid>/` for this and removes it at exit; the app clears
files left by a crash.

To change the hotkey or the trigger path, run these commands and restart the app. Use `ctrl`, `opt`, `cmd`
and `shift` with a key from `f1`–`f19`, `a`–`z` or `0`–`9`.

```sh
defaults write io.github.jacksonking109.fencepost-trigger hotkey 'ctrl+opt+cmd+f10'
defaults write io.github.jacksonking109.fencepost-trigger triggerFile -string /tmp/my-fencepost-trigger
```

Set `FENCEPOST_TRIGGER_FILE` to the same path in the traced process. The default is `/tmp/fencepost-trigger-<uid>`.
For scripts, use `out/fencepost-trigger flicker` or pass `--file /tmp/my-fencepost-trigger`. The CLI uses
`FENCEPOST_TRIGGER_FILE` when `--file` is omitted and uses `manual` when no reason is given. It targets
all traced processes unless you pass `--pid N`. The request file's first line is the reason. An optional
second line `pid=N` targets only that process. Both helpers work with traced Wine and native programs.

To check the hotkey by hand, run a traced program with `FENCEPOST_RING` enabled and press the combination while
the program is rendering. A function-key hotkey also needs Fn on keyboards whose
top row sends media keys. The **FP** item should
briefly show a checkmark, and fencepost should log a dump whose filename ends in `-hotkey.json`.

## Xcode capture

Launch a Metal 3 or Metal 4 program with `MTL_CAPTURE_ENABLED=1` and `FENCEPOST_CAPTURE` set to a filename prefix in an
existing directory. Capture is opt-in and works independently of `FENCEPOST_TRACE` and `FENCEPOST_RING`.
The capture layer adds overhead even when idle. In our Metal 3 submission probe it added about 67% CPU
overhead. On an M3 Pro running macOS 26.6.2, it raised Metal 4 commit time from 1.3 to 7.7 µs on arm64 and
from 2.0 to 12.1 µs under Rosetta. It added 3.6 and 6.4 µs per draw, respectively.

```sh
MTL_CAPTURE_ENABLED=1 FENCEPOST_CAPTURE=/tmp/fencepost \
    DYLD_INSERT_LIBRARIES=$PWD/out/libfencepost.dylib your-metal-program
out/fencepost-trigger --capture flicker
```

Choose **Capture next frame** in the **FP** menu or press **Control–Option–Command–C** to target the
frontmost app's process, with the same fallback as the timeline hotkey. The CLI sends to all traced
processes unless you pass `--pid N`. You can also call `void fencepost_capture(const char *reason)` through
`dlsym`. To customise the app, set `captureHotkey` and
`captureFile` in the same defaults domain as the timeline helper and restart it. Set the matching
`FENCEPOST_CAPTURE_FILE` in the Metal program. Like the timeline trigger file, it uses its modification
time, a reason on line one, and an optional `pid=N` on line two.

After the first frame ends, fencepost can start recording at the next frame's first Metal 3 command buffer
allocation or Metal 4 `beginCommandBufferWithAllocator:`. A present, `signalDrawable:`, or explicit
`fencepost_frame` marker ends a frame. Both entry points check for ended Metal 4 command buffers across
all queues. Starting Xcode capture while one awaits submission can crash the app. Fencepost defers the
request until a later frame start and logs a refusal after three blocked frame starts. Successful
submission or deallocation clears an ended buffer.

**Limit:** if Metal never frees a command buffer that was ended and then dropped without being submitted, fencepost
cannot tell that it is gone, and refuses every later capture in that process. We have seen this with
`MTL_CAPTURE_ENABLED=1` on an M6 with macOS 27.3.1, also without fencepost, and not on an M3 Pro with macOS 26.6.2.
We don't know whether the hardware or the macOS version makes the difference. An app that submits every command
buffer it ends is not affected.

A Metal 4 end that races a capture start waits up to three seconds. On timeout, fencepost lets the
end proceed, logs the timeout and disables further capture in that process. A narrow crash window remains
if the starting thread stalls for more than three seconds between its final check and the call into Metal.
If fencepost runs out of memory for submission tracking, it disables capture and lets the app submit.

Metal 4 recording ends at a frame boundary once submission feedback has arrived. If another frame starts
while feedback is pending, recording can extend through that frame. Missing feedback switches recording
to a logged frame-boundary stop. The idle timer and maximum recording time still apply.

Fencepost ignores requests while a capture is active and keeps the first request that arrives during
teardown for the next eligible frame. The cooldown and capture limit still apply. Open the logged
`<prefix>-<pid>-f<frame>-<reason>.gputrace` in Xcode with **File → Open**.

A `.gputrace` is for reading by hand: Xcode replays it to show resources, pipeline state and per-draw results,
and nothing outside Xcode can read it, so it can't be scripted. It holds the contents of every resource
the frame touched, so a game frame can take gigabytes (one large buffer can account for much of it,
once per snapshot), and the game stalls while Metal writes it. The "largest:" lines in the log name the
biggest resources. For scripted checks, dump the data yourself (from your runtime, or with
`FENCEPOST_RING` timelines) and keep captures for questions only Xcode answers.

On arm64 and Rosetta, automated checks cover cross-queue deferral, failed and discarded submissions,
mixed Metal 3/4 frame starts, capture timeouts and the encoder labels in recorded frames. In a separate
manual check, a fencepost-triggered mid-run Metal 4 capture of `mtl4frames` opened, replayed and profiled
in Xcode. Metal 4 game capture under Wine and simultaneous native ends on the same buffer remain untested.

## How Metal 3 analysis works

- **Nodes:** every encoder is one. A render encoder has two stages, vertex and fragment.
- **Edges** order nodes:
  - `updateFence:afterStages:` paired with `waitForFence:beforeStages:`. Pairs are resolved in submission order, so a
    wait meets the latest update `enqueue`d before it.
  - An event wait paired with the signal that releases it. A shared event's value is taken to only rise, as D3D12
    fences and Vulkan timeline semaphores require, so that is the signal with the lowest satisfying value. If the
    CPU set a satisfying value before that signal was committed, the CPU set releases the wait instead. If only
    higher values have been signalled and none has run, analysis waits, since a lower one would run first, until
    one of them or the waiting command buffer completes (or 256 commits pass, then it takes the lowest known). If
    several queues signal the same lowest value, the wait is ordered only after what precedes all of them.
  - A command buffer that completed before another was committed. A completion also covers what it waited on to
    the end: the signal that released one of its event waits (when that signal is the only one that could have, and
    no CPU set reached the value first), the work before that signal on its queue, and fences updated after the
    fragment stage, transitively. A `waitUntilSignaledValue:timeoutMS:` that returns `YES` counts the same way for the
    one signal that reaches the value. Metal 3 command buffers only, and only when their status is Completed. On
    Metal 4, that wait marks the work before the signal on its own queue done, even when commit feedback comes later.
    Work on another queue that this queue waited for is not marked by it, only by its own feedback, so an app that goes
    by the last signal of such a chain can get a false race report.
- **Ancestor sets:** for each node and stage, fencepost keeps a bitset of everything ordered before it, over a sliding
  window of 4096 nodes. A query is one bit test.
- **When analysis runs:** at `commit`. A node whose event wait is not yet signalled waits until it is, or until the CPU
  sets the value, or for 256 commits (CPU event sets count as commits here). Work that completed before the
  CPU set is ordered before the work the set releases.
- **Tracked resources** are skipped: Metal orders those itself.

## Metal 3 limits

The summary reports blind spots where it can identify them.
- **Argument buffers and residency sets:** resources reached only through them are invisible. Declared barriers cover
  the ordering, not the data. The summary's coverage line says how many encoders ran this way.
- **`useHeap`:** the resources inside a heap are not seen.
- **Aliasing:** resources placed in a placement heap are also checked as the heap bytes they occupy, on both APIs,
  so two resources placed over the same memory need the ordering one resource would (in D3D12, an aliasing
  barrier). A buffer covers its accessed byte range; a texture covers its whole allocation, since its memory layout
  is unknown. Resources in automatic heaps are not checked for aliasing (`makeAliasable`).
- **Direct compute bindings** count as reads: whether a kernel writes them needs its pipeline's reflection, and
  translation layers declare their writes with `useResource` (`FENCEPOST_BIND_MAYWRITE=1` changes this).
- **Read+write `useResource`:** a kernel may or may not write the resource. Conflicts that rest only on such a "may
  write" are reported as *possible*, not as races.
- **Parallel render encoders** are outside Metal 3 race analysis.
- **Queues:** the first 32 command queues (Metal 3 and Metal 4 together) are tracked for the life of the process.
  Command buffers on any later queue are not checked; fencepost logs when that starts and the summary counts them.
- **Resource history:** each resource keeps up to 512 reads and 512 writes for later checks (`FENCEPOST_HISTORY`).
  A full list first drops finished entries and entries ordered before a newer access that covers them. If it is
  still over three quarters full, the oldest entries go: later accesses are not checked against them, and the
  summary counts them (`history_drops`) and names the resources that lost the most. On Metal 4 that can be a read that
  is still running: in our test, a write that raced with it was reported after 500 later reads of the same buffer, and
  missed after 520. `FENCEPOST_HISTORY=4096` caught it after 600.
- **Event signals** are taken to follow all earlier work on their queue.
- **Event waits** are judged with the signals and CPU sets known when the wait is analysed. A signal committed
  later that would have released it first is not seen. A program that lowers an event's value is outside these
  rules, and so is one that sets it past a signal still to come, from the CPU or where fencepost does not see it
  (another process, or a second event object for the same handle). A wait still held back when the process exits is never analysed; the exit summary counts them.
- **Retired work:** a command buffer that completed before the next commit is treated as ordered. A race whose window
  closed that way on this run is missed.
- **Completion read from an event:** fencepost does not see an app read a shared event's `signaledValue`. An app that
  drops a fence because of that value, while the command buffer that signalled it is still running, can get a false
  race report.
- **Frame chains** follow fences and events only. Ordering Metal adds itself between encoders using tracked resources
  is not counted, so parallelism can read higher than the GPU really gets. "Idle GPU" is a lower bound:
  completion handlers run a little after the GPU finishes.

## Reading the summary

Fencepost prints a summary every `FENCEPOST_SUMMARY_SECS` when the counts change, and at exit. Lines appear only
when they have something to say.

- **`final:` / `so far:`** races and possible races (distinct, then hits), encoders analysed, command buffers,
  declared resource accesses.
- **`coverage:`** encoders that reached resources through a residency set (on the command buffer or its queue) or
  `useHeap`, and how many accesses they declared. Fencepost can't see inside residency sets or heaps, so only the
  declared accesses are checked. When most encoders show up here with few accesses each (a bindless or
  argument-buffer renderer), "0 races" means little about data races; `fencepost_barrier` still checks the
  ordering.
- **`declared barriers:`** `fencepost_barrier` checks: encoders not ordered after a barrier, and render encoders
  ordered for the fragment stage only.
- **`uses of tracked resources skipped`:** Metal orders those itself.
- **`cost:`** time spent analysing at commit, and resources with live history. `TABLE FULL` means the resource
  table overflowed and some accesses were not checked.
- **`frames:`** encoders per frame, the longest ordered chain and parallelism (encoders ÷ chain), medians over
  recent frames. "Idle GPU (all earlier work done) at N commits per frame": how often per frame a commit found
  every earlier command buffer finished, so the GPU was waiting on the CPU. Near 0 is good; 1 per frame is
  normal for vsync-bound programs.
- **`blind spots:`** `useHeap` calls, parallel render encoders (not analysed), event waits that timed out or stayed
  unresolved, checks past the 4096-encoder window and dropped nodes. Each makes a missed race possible.
- **`accesses dropped from full resource histories`:** accesses removed from a full history (see
  [Metal 3 limits](#metal-3-limits)), followed by the resources that lost the most. A program that orders
  every encoder after the previous one can't race on them; a parallel one can. Raise `FENCEPOST_HISTORY` to keep
  more.
- **`Metal 4 ...`** lines: GPU commit errors, unknown bindings, pipelines without reflection, encoders with
  residency sets and no visible accesses, acceleration-structure builds.

## Knobs (environment)

Fencepost drains a bounded queue of 2,048 log lines outside the detector lock. If output backs up and the
queue fills, it counts dropped lines and reports the count when output resumes. If the log stays blocked
at exit or during a fatal hook error, fencepost writes the final summary or diagnostic to a private
`/tmp/fencepost-final-<pid>-*` file. The detector also reclaims slots for encoders released without
`endEncoding` and keeps a description of resources for reports produced after their release.

| Variable | Default | Meaning |
|---|---|---|
| `FENCEPOST_LOG` | stderr | append reports to this file; `%p` in the name becomes the process id |
| `FENCEPOST_MAX_REPORTS` | 200 | detailed reports printed; the rest are counted |
| `FENCEPOST_POSSIBLE` | 1 | 0 hides "possible" reports |
| `FENCEPOST_HISTORY` | 512 | reads and writes kept per resource (8 to 65536); larger keeps more history for resources many unordered encoders touch, at the cost of scan time on those resources |
| `FENCEPOST_SUMMARY_SECS` | 10 | print a running summary at most this often when the counts change; 0 = only at exit |
| `FENCEPOST_CHAIN` | 0 | list the longest ordered chain of this frame (counted from 1) |
| `FENCEPOST_BIND_MAYWRITE` | 0 | 1 counts unknown writes as possible in Metal 3 compute bindings and in Metal 4 argument tables bound with an access-unknown pipeline |
| `FENCEPOST_MTL4_RW` | definite (any value other than `possible`) | `possible` reports conflicts through read-write Metal 4 buffer bindings (non-`const` `device` pointers) as possible races |
| `FENCEPOST_TRACE` | unset | stream to this JSON file (`%p` expands to the process id), or use this literal prefix for ring dumps |
| `FENCEPOST_TRACE_FRAMES` | all | capture frames `a:b`, inclusive and counted from 1 |
| `FENCEPOST_TRACE_MB` | 512 | stop streaming when the file reaches this size in MiB |
| `FENCEPOST_TRACE_GPU` | 1 | 0 disables encoder counter sampling and leaves command buffer GPU timing on |
| `FENCEPOST_RING` | 0 | frames to retain through the trigger frame (inclusive), requires `FENCEPOST_TRACE` |
| `FENCEPOST_RING_AFTER` | 2 | additional frames to record after a trigger |
| `FENCEPOST_RING_MB` | 64 | memory budget in MiB for retained timeline records and metadata |
| `FENCEPOST_TRIGGER_RACE` | new | `new` fires on detailed reports, `all` on every race or ORDER hit, `0` disables |
| `FENCEPOST_TRIGGER_GPUERR` | 1 | trigger on command buffer errors, `0` disables |
| `FENCEPOST_SPIKE` | 1 | `0` disables spike triggers for both timeline dumps and GPU captures |
| `FENCEPOST_TRIGGER_SPIKE` | 4:50 (off with `MTL_CAPTURE_ENABLED=1` unless explicitly enabled) | timeline spike median multiplier and minimum increase in ms (`factor:min_ms`), `0` disables timeline spikes |
| `FENCEPOST_TRIGGER_FILE` | `/tmp/fencepost-trigger-<uid>` | watch this file for a newer modification time, empty disables |
| `FENCEPOST_TRIGGER_COOLDOWN` | 5 | seconds between accepted triggers of one kind (manual or automatic) in one process |
| `FENCEPOST_MAX_AUTO_DUMPS` | 20 | timeline dumps per process from race, GPU-error and spike triggers |
| `FENCEPOST_MAX_MANUAL_DUMPS` | 20 | timeline dumps per process from file, hotkey, CLI and API requests |
| `FENCEPOST_MAX_DUMPS` | 20 | fallback for either timeline dump quota when its own knob is unset |
| `FENCEPOST_CAPTURE` | unset | filename prefix for Metal 3 or Metal 4 Xcode captures, requires `MTL_CAPTURE_ENABLED=1` at launch |
| `FENCEPOST_CAPTURE_FILE` | `/tmp/fencepost-capture-<uid>` | request file, empty disables polling |
| `FENCEPOST_CAPTURE_ON` | empty | comma-separated `race`, `gpu-error`, `spike` auto triggers |
| `FENCEPOST_CAPTURE_FRAMES` | 1 | frame ends to record |
| `FENCEPOST_CAPTURE_IDLE_SECS` | 10 | seconds without command buffer commits before stopping, minimum 1 |
| `FENCEPOST_CAPTURE_MAX_SECS` | 120 | hard cap on recording time in seconds, minimum 1 |
| `FENCEPOST_CAPTURE_MAX` | 3 | captures allowed per process |
| `FENCEPOST_CAPTURE_MIN_FREE_GB` | 10 | minimum free GiB on the output volume |
| `FENCEPOST_CAPTURE_COOLDOWN` | 10 | seconds after a capture before another can start |
| `FENCEPOST_MTL4_TEST_ERROR_COMMIT` | 0 | test-hooks dylib only, simulate a feedback error on this one-based submission |
| `FENCEPOST_MTL4_TEST_REFLECTION_FAIL` | 0 | test-hooks dylib only, force this many added-reflection requests to fail to exercise retries |

Each distinct race is printed once and counted after that.

macOS only injects into programs without the hardened runtime (or with the `com.apple.security.cs.allow-dyld-environment-variables`
entitlement): your own builds, command-line tools and Wine, not most notarised or App Store apps. It also strips `DYLD_*` variables when a system binary (`/bin/sh`,
`/usr/bin/time`, `arch`) starts the program; use `arch -e DYLD_INSERT_LIBRARIES=...` or export the variable inside the
script that starts the program.

## Download

Prebuilt (universal: Apple Silicon and x86_64/Rosetta, macOS 13+) on the
[Releases](https://github.com/jacksonking109/fencepost/releases) page. A browser marks downloads as quarantined and
macOS then refuses to load the library ("library load disallowed by system policy"); clear the mark after extracting:

```
tar -xzf fencepost-0.4.3-macos.tar.gz
xattr -dr com.apple.quarantine fencepost-0.4.3-macos
fencepost-0.4.3-macos/fencepost run your-metal-program
```

The archive also holds the trigger tools: `fencepost-trigger` (command line) and `Fencepost Trigger.app` (menu-bar
hotkeys), and `fencepost-compare.py` for comparing two traces (Python 3, no dependencies). The `xattr` line above
clears them too. Releases before 0.4.1 have no `fencepost` command: set `DYLD_INSERT_LIBRARIES` to the library.

The library is signed ad hoc, not by an Apple developer ID; building it yourself (below) takes seconds.

## Build and test

Build with Apple's command-line tools and the macOS 26 SDK for the Metal 4 APIs. The universal binaries target
macOS 13 and later. Metal 4 tests require a Metal 4 device and macOS 26 or later. The two-slice test commands
below assume Apple silicon with Rosetta installed.

```sh
git clone https://github.com/jacksonking109/fencepost && cd fencepost
./build.sh
./build.sh release 0.4.3  # also build a stripped release archive
```

Run the detector, trace, ring, trigger and capture checks on each slice.
The capture check runs Metal 3 cases and, on macOS 26 or later, repeats the Metal 4 cases three times:

```sh
for slice in arm64 x86_64; do
    arch "-$slice" -e DYLD_INSERT_LIBRARIES="$PWD/out/libfencepost.dylib" out/fptest
    arch "-$slice" -e DYLD_INSERT_LIBRARIES="$PWD/out/libfencepost.dylib" \
        -e FENCEPOST_TRACE="out/fptest-$slice.json" out/fptest
    python3 -I tests/trace_check.py --fptest --cpu-wait waitUntilCompleted --cpu-wait waitUntilScheduled "out/fptest-$slice.json"
    arch "-$slice" -e DYLD_INSERT_LIBRARIES="$PWD/out/libfencepost.dylib" \
        -e FENCEPOST_TRACE="out/tracetest-$slice.json" -e FENCEPOST_MAX_REPORTS=0 out/tracetest
    python3 -I tests/trace_check.py --shape "out/tracetest-$slice.json"
    for check in ring trigger capture; do python3 -I "tests/${check}_check.py" "$slice"; done
    python3 -I tests/safety_check.py "$slice"
done
```

On a Metal 4 device, run `python3 -I tests/compare_check.py arm64` to check `mtl4frames` waits, timings and
encoder counts, and compare different draw counts from `mtl4bench`. The checker also accepts `x86_64` for Rosetta.
Set `FENCEPOST_BENCH_FRAMES=1` with tracing enabled to mark the benchmark's existing iterations as frames.

Run the Metal 4 checks and benchmarks:

```sh
for slice in arm64 x86_64; do
    for check in mtl4 mtl4_race mtl4_timing; do python3 -I "tests/${check}_check.py" "$slice"; done
    python3 -I tests/mtl4_check.py "$slice" --threads
    arch "-$slice" -e DYLD_INSERT_LIBRARIES="$PWD/out/libfencepost.dylib" out/mtl4frames
    arch "-$slice" -e DYLD_INSERT_LIBRARIES="$PWD/out/libfencepost.dylib" out/mtl4bench metal4
done
python3 -I tests/mtl4_overhead.py arm64 x86_64
python3 -I tests/mtl4_overhead.py --trace-timing arm64 x86_64
```

`tests/fptest.m` runs 73 checks in one Metal 3 program, covering race and barrier verdicts, frame chain lengths,
idle commits and the coverage count. Cases include

- a fence updated after the vertex stage while the write happens in the fragment stage;
- a fence re-updated by an unrelated encoder before the wait;
- a wait committed before its signal on another queue;
- a producer that completes after that wait is committed but before the signal is;
- a wait the CPU releases by setting the event, after the producer completed or while it still runs, and while
  the waiting command buffer is still held behind an uncommitted one on its queue;
- a reader committed behind an uncommitted command buffer, with the writer completed or still running when that one is
  committed;
- an event signal more than 1,024 encoders after the producer;
- a reader pushed out of a full resource history by 520 chained readers;
- encoders that reach resources through a command buffer's or a queue's residency set, or `useHeap`;
- buffers and textures placed over the same heap memory, with controls for placements apart and a fence;
- waits released by the lowest satisfying value, whichever signal was committed first, by a CPU set made
  earlier, or by either of two signals of the same value;
- a waiter's completion, or a CPU `waitUntilSignaledValue`, passed back to the work before the signal, with
  controls where the CPU set the value or two queues signalled it, and a CPU set to a higher value, which changes
  nothing unless it came before the signal was committed;
- a fence that must be resolved in enqueue order, not commit order;
- completion the app learns from its own handler or the command buffer's status, after which it needs no fence;
- mip levels written and read through views;
- a fence wait that crosses a frame boundary, which must not lengthen the new frame's chain.

`tests/tracetest.m` encodes a fence pair, a planted race and a cross-queue event in two frames. The checker
verifies their exact arrows and marker, track lanes, and the trace's summary. Use `out/tracetest --app-counters`
to check that the app still gets its own timestamps when tracing is on.

`tests/trigger_check.py` checks trigger file writes, broadcast and PID-targeted CLI ring dumps and app startup in the logged-in
macOS session. Check the global hotkey by hand as described above.

On a Metal 4 device, `mtl4bench metal4-commit` measures CPU time for small submissions with up to eight in
flight, and `mtl4bench pipelines` times compute pipeline builds through `MTL4Compiler` and the device.
`tests/mtl4_overhead.py` runs each with and without fencepost, three times per slice, and prints the medians.
Set `MTL4BENCH_PLACED=1` to place the benchmark's resources in one placement heap, apart from each other, which
adds the aliasing checks without a conflict.
The debug build includes `out/libfencepost-testhooks.dylib` for testing trace records, retired queue signals,
pipeline retries and simulated feedback errors. `mtl4frames --long` exercises frame chains over 512 frames.

## Results so far

**Metal 4 on arm64 and Rosetta (0.4.3).** All 81 race verdicts passed three times per slice.
The detector caught the missing barrier, wrong-stage barrier, premature event signal and missing aliasing barrier.
The frame workload and the 10,000-draw benchmark produced zero race reports.

### Overhead

Median CPU times from three runs per configuration. In the 0.3.0 release measurements, fencepost added
69% per commit on arm64 and 62% under Rosetta; in 0.3.1, 38% and 35%; in 0.4.0, 34% and 29%. The percentages
move with the run-to-run spread of the without-fencepost baseline, which is about 7% under Rosetta. Run
alternately under Rosetta, 0.4.1 and 0.4.0 showed no measurable difference per draw or per commit: in two
such runs the per-commit medians differed by 3% one way and 2% the other, inside the spread. A Time Profiler
run of the commit benchmark puts about 5% of fencepost's own cost in the race checks; the rest is tracking
encoders, commits and argument tables. The draw workload changes a buffer address and a texture binding on every draw. The
commit workload encodes four draws per submission. Pipeline builds use a warm shader cache. The x86_64 slice runs
under Rosetta.

| Slice | CPU measure | Without fencepost | With fencepost | Overhead |
|---|---|---:|---:|---:|
| arm64 | µs/draw | 0.0876 | 0.1046 | +19% |
| arm64 | µs/commit | 5.0417 | 6.7083 | +33% |
| arm64 | ms/pipeline (MTL4Compiler) | 0.0189 | 0.0224 | +19% |
| arm64 | ms/pipeline (device) | 0.0133 | 0.0153 | +15% |
| x86_64 | µs/draw | 0.1380 | 0.1822 | +32% |
| x86_64 | µs/commit | 8.0420 | 10.3330 | +28% |
| x86_64 | ms/pipeline (MTL4Compiler) | 0.0390 | 0.0454 | +16% |
| x86_64 | ms/pipeline (device) | 0.0316 | 0.0357 | +13% |

### Earlier Metal 3 results

- **Our D3D12 runtime, 14 test programs:** 5,300 declared barriers checked, 0 reports, the same check results with and
  without fencepost.
- **The ROTTR flashing-polygon bug reintroduced** (`f6-root-wait = 0`, "encoders after a sync point wait for
  nothing"): `d3d12-parallel` still passes all 32 of its own checks, while fencepost reports the barrier violation (16
  encoders, "waits: nothing"). `d3d12-m2` shows a blit-to-render read-after-write race that the fix removes. The bug
  took a night of frame captures to find in the game; here it shows in a 0.3-second test run.
- **DXMT (D3D11) cube demo:** 1,127 encoders and 2,787 resource accesses checked, 0 reports.
- **The Last of Us Part I through our D3D12 runtime:** 2.1 million encoders and 3.6 million declared barriers in one
  session, 0 reports.
- **A new bug caught in a game:** an experiment let command lists in one D3D12 submission overlap on the GPU. The run
  was faster, black blotches appeared on a wall, and fencepost reported 23 encoders not ordered after their barrier,
  naming the passes (ambient shadows, then their blur). A barrier at the end of one list must still hold for the next
  list, and the change had dropped it. Fixed the same evening; once fixed, most of the speed-up went away.


## Human Input
This was originally made in my testing suite for porting madeira over to macos as I do like their d3d12 implementation.  Ran into a few snags of course and in turn this tool plus some others help me get past those while picking up significant performance gains along the way.  Thought it would help the vibecoders out a little bit.
  
## Licence

MIT, see [LICENSE](LICENSE).

Written with AI assistance (Claude); the commits say so too.
