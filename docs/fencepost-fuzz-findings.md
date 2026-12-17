# fencepost fuzzing: findings

Plan: `~/wine-lab/docs/fencepost-fuzz-plan.md`. Harnesses in `fuzz/`, built by `fuzz/build.sh <target>`
(Homebrew llvm clang, arm64, libFuzzer + ASan + UBSan, `-fno-sanitize-recover=undefined`).
Seeds in `fuzz/seeds/<target>`; copy them into `fuzz/corpus/<target>` (untracked) before a run.

Run: `nice -n 10 fuzz/out/fuzz_<target> fuzz/corpus/<target> -max_total_time=900 -timeout=10
-rss_limit_mb=2048 -artifact_prefix=fuzz/crashes/` (add `-dict=fuzz/trigger.dict` for trigger).

## Oracle checks (do the harnesses catch a real bug?)

Each oracle was tested against a deliberately broken copy of fencepost.m (2026-12-16):

| Mutant | Caught |
|---|---|
| `trace_string` lets UTF-16 surrogates (ED A0..BF) through | at once: output no longer parses as JSON |
| `trigger_read_request` accepts a pid line filling all 31 bytes (`<` → `<=`) | not in 60 s of fuzzing; at once after adding seeds s10–s12 at the boundary |

## Results

### 1. `trigger_read_request` (trigger/capture request file parser): clean
2026-12-16, 15 min: 76.6M inputs, no crash, no sanitizer report, no disagreement with the reference
model. Coverage stopped growing in the first minute (51 edges).

### 2. `trace_string` (JSON label writer): clean
2026-12-16, 15 min: 58.6M inputs, no crash; every output parsed as JSON and valid UTF-8 came back
unchanged. Coverage flat after the first minute.

### 3. Environment parsing (`ring_init_triggers`, `capture_init`): no bugs; one note
Variables fuzzed: TRIGGER_RACE/GPUERR, MAX_DUMPS (all three), TRIGGER_SPIKE, TRIGGER_COOLDOWN,
CAPTURE_FRAMES/IDLE_SECS/MAX_SECS/MAX/MIN_FREE_GB/COOLDOWN/ON. File paths pinned to "".
Not covered: FENCEPOST_TRACE_FRAMES and FENCEPOST_TRACE_MB (inside `trace_init`, which opens files
and registers atexit; read by hand instead, see below).

- **Note, not a bug:** a huge but finite setting overflows to +inf once scaled to ns:
  `FENCEPOST_TRIGGER_SPIKE=2:1e305` gives `g_spike_min_ns = inf`, `FENCEPOST_TRIGGER_COOLDOWN=1e300`
  gives `g_cooldown_ns = inf`. Both are doubles, so there's no undefined behaviour, and inf means
  "never fire" / "cooldown forever", which is what such a value asks for. The oracle allows +inf here
  and still rejects NaN and negatives.
- By hand: `FENCEPOST_TRACE_FRAMES=-5:-1` is accepted (`%llu` wraps negatives to huge values), so no
  frame is ever selected. Harmless, user-set. `FENCEPOST_TRACE_MB` rejects a leading `-`, and a
  wrapped value from `" -5"` fails the SIZE_MAX bound.

2026-12-16, 15 min: 145.4M inputs, no crash, no sanitizer report, no bad state (135 edges).

### 4. Hook layer under random Metal programs (`fuzz_hooks`, ASan + UBSan)
Each input is up to 32 operations over 8 command buffers on two queues: render (plain and parallel,
with draws, load/store actions, useResource), compute (serial/concurrent, dispatches, memory barriers),
blit (fill, texture copy, buffer copy), fences, shared-event signal/wait, labels from fuzz bytes,
commit, waitUntilCompleted/Scheduled, `fencepost_frame`, `fencepost_barrier`, `fencepost_exempt`,
`fencepost_trigger`, `fencepost_flush`, and dropping an uncommitted command buffer. Hooks come from
calling `fp_init()` and `fp_MTLCreateSystemDefaultDevice()` in the same translation unit. Ring mode
is on (`FENCEPOST_RING=3`, 8 MB), so triggers write dumps to /tmp/fpfuzz/.

Rules that keep every program valid and hang-free: encoders open and close inside one operation;
fence wait and update in one encoder differ; **each queue has its own fences**; event i is signalled
only from queue i, with the value encoded at commit time, so it only rises; a wait asks only for a
value already committed. Run under `MTL_DEBUG_LAYER=1`. Speed: ~1,200–1,700 inputs/s (not tens:
the GPU work per input is tiny).

Harness mistake caught on the way: the first version shared fences across queues, which Metal
doesn't support (fences order work within one queue). The validation layer did not object; the
trace checker did. Fixed by per-queue fences.

Crashes, sanitizer reports, hangs: none in 2 + 3 min smoke runs (~416k inputs). 15-min run: 911,838 inputs, none (1,578 edges, flat).
TSan variant (`SAN=thread fuzz/build.sh hooks`), 15 min: 485,627 inputs, no data race reported in
fencepost (1,622 edges).

All 121 ring dumps from these runs and the Metal 4 run pass `trace_check.py --dump` after the fixes below.

**Finding 4a: trace checker rejects a valid vertex-stage fence (checker gap, low).** A render
encoder that does `updateFence:afterStages:MTLRenderStageVertex` lets the next encoder (compute or
blit, here) start while its fragment stage still runs. fencepost draws the flow arrow from the end
of the render slice, so the arrow points backward. `tests/trace_check.py` only allows a backward
fence flow between two render encoders with a fragment-stage wait, so it fails these dumps (3 of 26
in one run). The timeline itself is consistent with what the GPU did. Fix options: allow it in the
checker when the source's `fence_updates` stage is `vertex`, and/or anchor the arrow at an estimate
of the vertex stage's end (fencepost has no per-stage timestamps, so the checker fix is the honest one).
A third legitimate case showed up in the 15-min run: a compute encoder updates the fence and a
render encoder waits on it only before its fragment stage, so the render's vertex stage starts first.
**Fixed in 38f3a5d:** the checker accepts a backward measured fence flow when the target is a render
pass waiting before its fragment stage, or the source is a render pass that updated that fence after
its vertex stage, whatever the other encoder is.

**Finding 4b: an estimated encoder can sit after its fenced successor (trace bug, low, cosmetic).**
When the fence's source encoder has no sampled GPU time (`estimated: true`, dur 0), its estimated
timestamp can land after the sampled encoder that waits on it (seen 17–75 µs late, same queue).
`trace_flow` (src/fencepost.m:1436) clamps the arrow start only when `from->start <= to->start`, so
here the arrow runs backward, and the checker fails (3 of 26 dumps). Effect: a backward arrow in
Perfetto; no crash, no wrong race report. Likely fix: when an estimated source starts after its
target, anchor the arrow at `to->start` (as the existing clamp does), or clamp the estimate itself
to end before any sampled successor it orders. **Fixed in 38f3a5d** (Jackson OK'd): in
`trace_layout_encoders` an estimate starts no later than the next sampled encoder in its command
buffer. Across command buffers an estimate can still land late, so the checker no longer requires
forward arrows when either end is estimated. fptest 43/43 and the README suite pass on both slices.

Reproduce both: run `fuzz_hooks` for 3 min, then
`for x in /tmp/fpfuzz/ring-*.json; do python3 tests/trace_check.py "$x" --dump; done`.

### 5. Race-detector oracle (`fuzz_races`): one false positive, found by reading, not by the fuzzer
Harness `fuzz/fuzz_races.m`. Every program it emits is correctly synchronised by construction, so
after all command buffers finish and `fencepost_flush()` runs, the race, possible, ORDER and partial
counters (unique and hit counters, indices 0–3 and 14–17) must not move. A rise aborts with the
decoded program; fencepost's own report is in `/tmp/fpfuzz/races-log.txt`.

**Sync model.** An independent happens-before graph with plain reachability, not a port of
fencepost's ancestor bitsets:
- two vertices per encoder, V (vertex stage, or the start of a compute/blit encoder) and F (fragment
  stage, or the end), with V → F;
- fence: (x, stage x updates after) → (y, stage y waits before). Every encoder has its own fence, per
  queue, so a fence is never re-updated by a second encoder;
- event: every command buffer signals its queue's event at commit; (x, F) → signal for each encoder
  earlier in that queue's execution order, and signal → (y, V) for the encoders after the wait in the
  waiting command buffer;
- drain: commit everything, CPU-wait, poll until fencepost has seen every completion
  (`g_inflight == 0`); the model then starts afresh. A drain ends every input, so nothing leaks
  between inputs.

An access to an untracked resource is emitted only if reachability orders it against every
conflicting access already in the program. The planner adds the fence wait (same queue) or event wait
(other queue, only for a command buffer committed together with everything before it) that does so,
and drops the access when it can't (the earlier encoder updated its fence after the vertex stage
only, or the other encoder is later in the queue, or not committed). The model's accesses are a
superset of fencepost's: Read|Write counts as a write, and the compute kernel's bound buffer counts
as a write (fencepost records a read). Declared barriers are emitted with full ordering: each later
encoder on the queue waits, before its vertex stage, for every earlier non-exempt encoder.

Covered: render (attachment load/store, deferred store action, mip levels of one texture,
`useResource` with stages, vertex/fragment bindings), compute, blit (fill, buffer and texture copies
with exact ranges), fences with stage variants (update after V / F / V|F, wait before V / F / V|F;
a fragment-only wait only where the model proves it enough), events across queues, barriers,
`fencepost_exempt`, frames, command buffers enqueued and then committed out of order, encoding
interleaved between open command buffers, dropped command buffers.
Not covered: parallel render encoders (fencepost does not follow them), heaps, Metal 4, a fence
shared by several updaters, waits on signals not yet committed (except scenario 1 below).

**Deviation from `fuzz_hooks`:** a gate event, opened by the CPU unconditionally before any CPU
wait, holds the queues in flight in three inputs of four (as `tests/fptest.m` does). Without it tiny
workloads could finish before the next commit and hide missing ordering.

**Mutation check (does the oracle see a missing ordering?).** `Z_RACES_MUTATE=n` breaks one
mechanism at emission while the model still counts it. All six were caught while libFuzzer was still
loading the 12 seeds, with the gate and with `Z_RACES_NOGATE=1`:

| Mutant | First to rise | 10 s, counting on: inputs flagged / run |
|---|---|---|
| 1: fence wait skipped, same command buffer | order | 3,205 / 7,779 |
| 2: fence wait skipped, across command buffers | races | 1,280 / 7,500 |
| 3: event wait skipped | races | 923 / 8,018 |
| 4: render fence updated after Vertex instead of Fragment | races | 2,384 / 7,708 |
| 5: render wait moved from Vertex to Fragment | partial | 1,692 / 7,888 |
| 6: drain skipped (model still treats earlier work as finished) | order | 1,154 / 7,577 |

With `Z_RACES_KEEPGOING=1` every mutant raised races and possible; 1, 2, 3, 4 and 6 also raised
order, and 5 raised partial. So all four counter families can fire under this generator.

**Run, 2026-12-16, 15 min, `MTL_DEBUG_LAYER=1`, source at 38f3a5d:** 491,307 inputs (~545/s), 5.8M encoders, 716k
drains. Conflicting pairs the model held ordered and fencepost had to agree on: 5.26M by a same-cb
fence, 928k by a cross-cb fence, 203k by an event, 3.36M already ordered transitively; up to 1.23M
fragment-only waits (counted at planning; some are later tightened to Vertex); 488k barriers with 2.73M barrier waits. **No counter rose: no false positive
from the generator.** No sanitizer report, no validation abort, no hang. The blind-spot counters
(timeouts, uncertain, window, table drops, event misses, pool exhausted, abandoned encoders) stayed
at 0. "Nodes dropped" rose to 418,624, all accounted for by the 419,269 encoders in command buffers
the harness dropped uncommitted.

**waitUntilCompleted without waiting for fencepost's handler** (`Z_RACES_RAWWAIT=1`, 60 s, 39k inputs): the model also
counts "waitUntilCompleted returned" as an ordering, without waiting for fencepost's completion
handler. 13,034 conflicts relied on it; none was reported. At least one encoder is always encoded between
the wait and the next commit, so this did not measure a commit made at once after the wait; the lag
that fptest's `usleep` guards against may still exist there. It stays a timing dependence: `ordered()` (src/fencepost.m:3174) needs
fencepost's own completed handler to have run before the next commit.

**Finding 5a: false RACE when a producer completes between a consumer's event wait and the signal's
commit (detector bug, medium).** Found by reading `phase_signal`, confirmed with a fixed program
(`Z_RACES_SCENARIO=1 fuzz/out/fuzz_races`; the generator's rules exclude it because the wait is
committed before the signal):
1. queue 0: P clears and stores untracked texture T (held by a gate), commit;
2. queue 1: Y = wait for event E value 1, then a compute read of T, commit;
3. open the gate, `[P waitUntilCompleted]`, wait until fencepost saw P complete;
4. queue 0: S = signal E value 1, commit.

Y runs after S's signal and S is after P on queue 0 (P has even completed), so the read is ordered
after the write. fencepost reports `RACE read-after-write ... the first's command buffer had not
completed when the second's was committed, and no fence or event orders them` (races +1, hits +1).
The control (`Z_RACES_SCENARIO=2`: same program, S committed while P is still in flight) reports 0.
Cause: `phase_signal` (src/fencepost.m:3566) leaves out producers that completed before the
*signal's* commit, on the grounds that completion already orders them. But `ordered()`
(src/fencepost.m:3174) accepts completion only against the *waiter's* commit tick, and Y was
committed before P completed. The edge P → S is gone and nothing replaces it.
Who hits it: any program that commits a waiting command buffer before the signalling one (fptest's
own "wait committed before the signal" pattern) while earlier work on the signalling queue finishes
in between, e.g. a frame that waits on the previous frame's event.
Proposed fix (Fable): give each node an `order_tick` =
max(its commit tick, the commit ticks of the signals it waits for, the `order_tick` of its edge
sources), set in `analyse()`, and test `x->done_tick < y->order_tick` in `ordered()` and
`check_barrier()`. Anything finished before a signal was committed finished before that signal ran,
so before the waiter. Simpler but costlier: drop the `done_tick` skip at line 3566. Regression test:
scenario 1 as an fptest case expecting 0.

**Fixed (Jackson OK'd, 2026-12-16):** the `order_tick` version. `analyse()` sets
`y->order_tick` = max(own commit tick, `order_tick` of each analysed edge source); `ordered()` and
`check_barrier()` test `x->done_tick < y->order_tick`. `scan()` keeps `commit_tick` on purpose: it
drops shadow entries for every later node, and a larger tick there could drop history that a
pending, earlier-committed waiter still needs (note 5b). Regression test: fptest case "across queues,
producer done between the wait and the signal" (on its own queues; fails without the fix on both
slices, races 1/0). fptest 44/44 and the README suite pass on arm64 and x86_64; scenario 1 now gives
races +0; all six oracle mutants are still caught (VIOLATIONS 2–12 on the seeds). A 15-minute
race-oracle run against the fix (490,503 inputs, 5.86M encoders, 1,779 edges) found VIOLATIONS 0
and no crashes. A first attempt hit a libFuzzer timeout in `waitUntilCompleted` at the moment the
laptop lid closed (19:33:29 clamshell sleep); the saved input replays in 12 ms with 0 violations.

**Note 5b (2026-12-17): reproduced, and it hid a second false positive (5c).** `stale()` lets
`sweep()` drop a shadow entry once its encoder completed before the *current* tick, while a waiter
committed earlier may still be pending. Whether a report appears therefore depends on whether the sweep
cursor reached the resource's slot (2,048 of 262,144 slots per commit) before the waiter is analysed.
New fixed scenarios in `fuzz_races` (`Z_RACES_SCENARIO=3..5`) show it: Y waits for a value the CPU sets
later, and P, on another queue, completes between Y's commit and the set (3). Before the fix this
reported a RACE, and the same program preceded by 130 unrelated commits did not (4), because the sweep had
dropped P's entry.

Which way is right? Y runs after the set and the set comes after P, so 4's silence was correct and 3's
report was finding **5c**. A wait the CPU releases had no ordering point: `ready()` dropped it with no
edge, so `order_tick` stayed at Y's own commit tick. The ticks also could not express the order, because
`g_tick` advanced only on commits, so P's `done_tick` and the set fell on the same tick.

**Fixed (5c):**
- `h_ev_set` advances `g_tick` when it raises the CPU value while nodes are pending.
- `ready()` records that tick in the waiter's new `release_tick` when the CPU value releases a wait.
- `analyse()` starts `order_tick` from `max(commit_tick, release_tick)`, so successors inherit it as
  well.
- Side effect: such CPU sets now count toward the 256-commit pending timeout (`FP_PEND_TIMEOUT`,
  README).
- Acceptance pair: scenario 3 is now +0, and scenario 5 (the CPU sets the value while P is held in
  flight, a real overlap) still gives +1.
- Regression tests: fptest "CPU sets the waited value after the producer completed" (fails without
  the fix on both slices, races 1/0) and "... while the producer runs" (wants 1).
- fptest 46/46 and the README suite pass on arm64 and x86_64.
- All six oracle mutants are still caught (VIOLATIONS 12, 6, 2, 11, 7, 4 on the seeds).
- A 15-minute race-oracle run against the fix (543,864 inputs, 5.87M encoders, 1,782 edges) found
  VIOLATIONS 0 and no crashes.

**The missed-race half of 5b, by reading:** a swept entry can only hide a *real* race if the waiter's
GPU work could start before the event that finally triggers its analysis. Each trigger was checked:
- **The signal's commit:** Y cannot run before its signal is committed. Anything swept by then has
  `done_tick` below that commit, which is part of `order_tick`, so it is ordered anyway.
- **A CPU set:** the same holds, now that `release_tick` exists (5c).
- **A pending edge source** (a fence from a node that is itself pending): `order_tick` carries the
  source's tick.
- **The 256-commit timeout and the final forced flush:** Y is still blocked, unless the signal came
  from somewhere fencepost cannot see. Waits like that are already marked uncertain, and their reports
  are only "possible".
- **A declared barrier holding Y behind pending work on its queue:** this is consistent if the
  barrier is honoured. If it is not, the barrier check reports ORDER for Y anyway.

So once 5c is fixed, the sweep only removes reports that would have been false, and `stale()`
stays as it is.

Reproduce: `fuzz/build.sh races`, copy `fuzz/seeds/races/*` to `fuzz/corpus/races/`, then
`MTL_DEBUG_LAYER=1 nice -n 10 fuzz/out/fuzz_races fuzz/corpus/races -max_total_time=900 -timeout=10
-rss_limit_mb=4096 -artifact_prefix=fuzz/crashes/`. Other switches: `Z_RACES_DUMP=1` prints each
program, `Z_RACES_KEEPGOING=1` counts instead of aborting. A summary line with the counts above is
printed at exit.

### 6. Metal 4 path (`fuzz_mtl4`, ASan + UBSan)
Two MTL4 queues; per-command-buffer allocators reset only after both queues drain; compute encoders
(dispatches, intra-pass and queue barriers, buffer copies) and render encoders (draws, barriers);
per-queue fences with encoder-stage waits/updates; queue-level `signalEvent`/`waitForEvent` (values
only rise, waits only for signalled values); commits of 1–3 buffers, some with feedback handlers;
`fencepost_trigger/flush/barrier/frame`. Each input ends by signalling a drain event on both queues;
no drain in 5 s aborts.
2026-12-16, 15 min: 620,903 inputs, no crash, sanitizer report or hang (1,729 edges). Its 41 dumps
pass the trace checker.

## Still to do
- Race-detector oracle: done for Metal 3 (section 5). Left out: shared fences with several updaters,
  waits committed before their signal and waits the CPU releases (5a and 5c live there; covered only by
  the fixed scenarios 1–5), parallel render encoders, Metal 4.
- The Metal 4 path (mtl4test/mtl4races operations) in the generator.
- Optional: `tools/fencepost-compare.py` with atheris.
