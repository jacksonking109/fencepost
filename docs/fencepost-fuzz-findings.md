# fencepost fuzzing: findings

Harnesses in `fuzz/`, built by `fuzz/build.sh <target>`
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
- `h_ev_set` advances `g_tick` when it raises the CPU value (refined 12-17, section 7: the tick is
  taken before the real set and always advanced).
- `ready()` records that set's tick (`cpu_tick`) in the waiter's new `release_tick` when the CPU value
  releases a wait.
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

### 7. Generator: waits before their signal and CPU-released waits; audit sweep (2026-12-17)

**Generator.** `fuzz_races` can now emit both patterns behind 5a and 5c.
- **Input flag 4:** a cross-queue wait may target a command buffer that is not yet committed. Choice 2
  targets the last command buffer on the producer's queue instead of the producer's own, which is the
  5a shape.
- **Input flag 8:** a conflict may be ordered through a CPU set. The waiter waits for a value of a
  separate event. The harness sets that value only after every command buffer it orders has
  completed and fencepost's completion handler has run (`wait_seen`).
- **No hangs:** the wait graph is kept acyclic (`dep_cb`/`dep_cpu`), and a waited-for command buffer
  is never dropped. CPU waits and the waits before a CPU set touch only command buffers whose
  dependencies are all committed or set. Drain commits everything, then makes the outstanding sets in
  order.
- **CPU-wait op:** it now also waits for fencepost's completion handler.
- **New mutants:** 7 sets a CPU slot without waiting, and 8 skips waits encoded before their signal.

**Rediscovery.** The new generator, built against older detector commits, finds both bugs on its own:

| Detector | 5 min of fuzzing | Violations without a CPU set |
|---|---|---|
| be6bf3f (neither fix) | 33,863 violations; 23,468 with the later-signal choice | 0 at first; 12 with the later-signal choice (5a) |
| 0a6d8ca (5a fixed) | 23,352 (5c) | 0 |
| 13dc358 (5a, 5c fixed) | 0 | 0 |

**A slip in today's 5c refinement, found by the generator in its first minute.** The refinement takes
the CPU set's tick before the real set, as commit does, so a completion that lands between the two is
not counted as ordered. It advanced the tick only while nodes were pending. A waiter committed but held
behind an uncommitted command buffer on its queue is not pending yet, so the set did not advance the
tick, and a producer completed just before it shared the set's tick: a false RACE. The tick now always
advances on a set that raises the value. Fixed scenario 7 and an fptest case cover it.

**Audit sweep.** A read-only Opus pass over the detector listed six candidates. Each became a fixed
scenario, with the expected count written down before it ran:

| Scenario | Candidate | Want | Got | Verdict |
|---|---|---|---|---|
| 8 / R4 | CPU already set the value; a GPU signal of it after P is committed earlier; Y binds to the GPU signal | +1 | 0 | missed race |
| 9 / R1 | A waits for P's mid-buffer signal and completes; B is committed afterwards. Completion of A is not passed back to P | 0 | +1 | false RACE (also found by the generator) |
| 10 / R1b | as 9, with the CPU learning of the signal via `waitUntilSignaledValue` (the usual D3D12 fence wait; outside the README's rules) | 0 | +1 | false RACE |
| 11 / R2 | Q and W both released only by value 1; Q's own later signal of 2 is committed first, and W binds to it | +1 | 0 | missed race |
| 12 / R3 | signal 1,100 encoders after the producer (beyond `FP_QRECENT`) | 0 | +1 | false RACE |
| 13 / R5 | satisfying value rotated out of the 64-entry event history; no "uncertain" mark | 0 (or possible) | +1 | false RACE (certain) |
| 14 / R6 | `FP_ENTCAP` eviction hides an unordered reader | +1 | +1 | not reproduced |

The generator also found R1 on its own, as a timing-dependent candidate in its first 15-minute run.
The model had chained n8 → cb1's signal → n16; n16 completed before CPU set 0; set 0 → n24. That
ordering is real, but fencepost only learns that cb1 completed from cb1's own handler. Its documented
rules do not pass a completion back to earlier work. The model now enters a CPU-set vertex only from
the encoder whose completion the set waited for, or from an earlier set (`reach()`), so it makes no
such claim. R1 stays covered by scenario 9.

**Validation of the generator and today's detector changes:**
- Scenarios 1–14 give the counts in the table.
- Mutants 1–8 are all caught in 60 s each (VIOLATIONS 19,479, 10,218, 5,610, 11,196, 6,341, 6,926,
  5,242, 2,570).
- Rediscovery in 2 min: be6bf3f gives 10,940 violations, 13 of them without a CPU set; 0a6d8ca gives
  10,461, none without one.
- The README suite passes on both slices, fptest 47/47. A first run had a 5 s stall: the new fptest
  case reused a queue that the previous case leaves gated. It now uses fresh queues.
- A 15-minute oracle run: 485,276 inputs, 37,153 waits committed before their signal, and 140,776 CPU
  sets; VIOLATIONS 0, and no crash or hang.

Also noted by reading:
- `ST_WINDOW` can never rise, because `scan()` drops out-of-window entries before `ordered()` counts
  them.
- A command buffer's 33rd and later event waits are ignored (`nactive < 32`).

Two open questions about Metal itself decide further cases. Does a blocked event wait also stall later
command buffers on the queue? Does an enqueued-later buffer start only after its predecessor is
committed? Both are listed in the audit and not tested.

Jackson approved fixing R1–R4 (R5 and R6 left open).

**R3 fixed (92fa84f).** Barrier lookback and queue-order checks use an `FP_W`-sized ring (`FP_QRING`)
instead of the last `FP_QRECENT` encoders. Scenario 12 now gives 0, and fptest has the 1,100-encoder case.

**R2 and R4 fixed (one change).** A shared event's value only rises, so the lowest value that
satisfies a wait is the one that releases it. `ready()` now collects candidates instead of binding the
first satisfying signal in history:
- the candidates are each queue's first satisfying signal, plus the CPU value if it already satisfies
  the wait (the CPU's set history keeps the last 8 sets, with the g_tick taken before each);
- a candidate goes if another had finished, or the CPU had set the value, before it was committed;
- once the waiter itself has completed, candidates committed after that go too;
- of the rest, the lowest value wins;
- with a single GPU winner the wait binds as before; with several, or a CPU winner, the node gets
  `release_tick` = the earliest of them, plus an edge group whose ancestors `analyse()` intersects.

A wait whose only candidates carry higher values, none of them run, is deferred: a lower signal could
still come and would run first. Completions now re-run `process_pending` when something is deferred.
Without that, and without the waiter-completed rule, the Metal 4 many-waits test (one signal of 40,
waits for 1–40) never analysed its render encoders: a Metal 4 signal only counts as finished when a
later submission on its queue completes.

Results: scenarios 8, 11, 15 (R4 recipe) and 17 (tie) flip from 0 to +1, and controls 16 and 18 stay
0. fptest had 51 checks; the old detector fails the two new race cases. The README suite passes on both
slices, and a 3-minute oracle run gives VIOLATIONS 0. Trade-off: a wait released only by a higher value
stays unanalysed until that signal or the waiter finishes. If the process exits first, it is never
judged (the old code bound it at once).

Follow-ups (advisor review of 5b4ad9e):
- At the pending timeout, a deferred wait binds to its lowest known candidate, as the old code did, rather
  than going uncertain. A new fptest case pins this (52 checks): with late binding removed it reports
  "possible 1/0".
- The exit summary now counts encoders still waiting for an event signal ("not analysed"). Before, a wait
  held at exit was silent.
- Mutants 1–8 are still all caught (60 s each: VIOLATIONS 14,881, 7,741, 4,185, 8,937, 5,770, 5,123, 3,451,
  1,692). Rediscovery was not rerun, because the generator has not changed since 6749df8.
- Removing the waiter-completed rule (horizon) changes nothing in scenarios 1–18, fptest or a 2-minute
  oracle run. Only the Metal 4 many-waits suite check catches it, so it counts as a liveness fix.
- `cb_mark_done` sets `done_tick` whatever the command buffer's status. An errored waiter therefore
  counts as "completed" for the horizon too. R1 adds a Completed-only gate, and this should use it.

**New finding M1 (Metal 4, not fixed, needs Jackson's decision).** `mtl4_retire_waits` still picks
the releasing signal with `first_event_signal`, the old first-in-history rule. It marks that signal's
producer prefix done. With two signalling queues it can credit the wrong producer, which is the Metal 4
twin of R2: `done_tick` set on work that may not have finished, so later work is treated as ordered
after it and a race is missed. It is the only caller left.

**R1 and R1b fixed.** A completion is passed back to what the completed node waited on to the end
(`pass_back()`): the sources of its `after == 1` edges, transitively, are marked done at its completion
tick. Those sources are: an event signal, the work before that signal on its queue, and a fence updated
after the fragment stage.
- Only Metal 3 nodes whose command buffer's status is Completed start a pass-back (`done_seen`). The
  waiter-completed rule in `ready()` also uses only `done_seen` now, so an errored command buffer no
  longer counts.
- An event edge is `ready()`'s choice of releaser, so it is passed back over only if, as of the
  waiter's completion, that signal is still the lone lowest candidate and no CPU set reached the value
  first (`released_by()`). Without this check, a wait the CPU actually released would mark a producer
  done that never ran. Ties count against it: a CPU set, or a candidate's commit, at the same tick as
  the completion may have been the releaser (`<=`).
- Edge groups and CPU releases are not passed back over. Neither are Metal 4 nodes (M1 is about that
  path), and the walk stops at recycled nodes.
- R1b: `waitUntilSignaledValue:timeoutMS:` returning YES marks done the one signal that reaches the value
  (the lowest at or above it, unique, with no CPU set that high), and passes that back.
- The wait hook is now installed always, not only with tracing; its trace call is guarded.

Scenarios 9 and 10 flip to 0. fptest has 58 checks:
- positive cases for R1 and R1b, which the previous detector fails;
- controls for the CPU-released waiter, a tie between two queues, and a CPU-set value;
- a control where the waiter is bound to the signal first and the CPU set then releases it, at the same
  tick as the completion. The advisor's review found this. The first version of 69151c1 compared with
  `<` and missed the race (races 0/1). It is fixed in the follow-up commit.

Guard mutants (fptest and scenarios 1–18):
- `released_by()` always returning 1 is caught by the bound-then-CPU control.
- Removing the `after != 1` skip is not caught. It only affects fence edges, which are same-queue, where
  command-buffer completion already orders the work, so no test can tell the difference.
- Removing the group skip is not caught, and cannot be: group edges have no bound-wait record, so
  `released_by()` rejects them anyway. The skip is redundant.
- Removing the Completed gate is not caught. Testing it needs a command buffer that ends in error, which
  needs GPU work that faults, and we don't write that.

The new fptest cases first broke two unrelated frame checks. fptest had used up fencepost's 32 tracked
queues (`FP_MAXQ`), and commands on a 33rd queue are silently ignored. The timeout case now reuses held
queues. That silent limit is worth a blind-spot counter later.

The oracle's `reach()` restriction is replaced by the matching rule. A path may enter a CPU set from any
vertex that the start reaches over edges fencepost passes back over (out of an F vertex or a signal, or
the encoder's own V -> F), or from an earlier set. With `pass_back` disabled in the detector, a 2-minute
run finds 1 violation. The generator does reach R1 orderings, but rarely. It never calls
`waitUntilSignaledValue`, so R1b has no generator coverage, only scenario 10 and fptest.

Metal 4 command buffers set `done_seen` from their feedback (no error), so the waiter-completed rule
still applies to them. Pass-back itself stays Metal 3 only. A first full run without this failed the
many-waits check again.

Validation of R1/R1b:
- Scenarios 1–18: 5, 8, 11, 13, 14, 15 and 17 give +1 (the open R5/R6 cases plus the controls that want
  it); all others give 0.
- fptest 57/57 on both slices, traced and untraced, and 58/58 after the follow-up. The README suite passes.
- Mutants 1–8 are all caught (60 s each: 16,762, 8,562, 4,738, 9,077, 6,092, 5,267, 4,066, 1,705).
- A 15-minute oracle run: 396,096 inputs, 113,015 CPU sets, 30,073 waits committed before their signal;
  VIOLATIONS 0, no blind-counter rises, no crash.

**R5, M1 and R6 fixed (2026-12-19, Jackson approved all three).**

- **R5 (6dafe07).** A wait whose releasing signal's record is lost (rotated out of the 64-entry history,
  or its node recycled) settled with no edge and no mark, so a conflict with the producer was a certain
  RACE. The waiting node is now uncertain, so its reports are possible. It still never binds to a newer
  signal. Scenario 13 gives races 0, possible +1. The two test hooks for lost records now also check the mark.
  `released_by()` and `cpu_saw_value()` already credit nothing when a record is lost.
- **M1 (9c86225).** `mtl4_retire_waits` now picks the releaser as `ready()` does: the unique lowest-valued
  candidate. It credits nothing on a tie, a lost record or a CPU value. `first_event_signal` had no other
  caller and is gone. A GPU repro (`mtl4races`, a held producer on queue A signalling 2, a bare signal
  of 1 on queue B, a waiter on C, a later writer on D) did not reach the bug. The held producer's queue wait
  defers its analysis until the gate opens, so the producer is checked last and finds the writer itself.
  The case is therefore a test hook, `mtl4frames --retire-source`, which the old code fails. A Metal 4
  producer held only by long GPU work would hit it, but that needs timing-dependent GPU work. The
  pool-exhaustion fixture counts the new hook's three skipped nodes (14, was 11).
- **R6 (b66586a).** The earlier "not reproduced" verdict was wrong. Scenario 14's reader waited on the gate
  before its read, so it was analysed last and found the write itself, and the eviction path was never
  tested. Read first and held after, the reader stays in the list, and the old code gives 0 (want +1).
  With 100 chained readers instead of 520 it gives +1, so the cap is the cause. `hist_trim()` now first drops
  finished entries and entries ordered before a newer access of another encoder that covers them. It tries
  the next entry and the newest one, which catches chains. If the list is still over 3/4 full, the oldest
  part goes and is counted (`history_drops`, a summary line and a trace field). Many truly unordered
  accesses to one resource can still overflow it, but now visibly. fptest has the case (59 checks); with
  the subsumption step disabled it fails, races 0/1.
  - Argument for the drop: if e is ordered before a newer f that covers it, anything ordered after f is
    ordered after e (ancestor sets and `order_tick` both propagate along edges). Anything not ordered after
    f conflicts with f and is reported against f. Only which pair is named changes.
  - The generator never reaches 512 accesses on one resource. `CAP=8 fuzz/build.sh races` builds
    `fuzz_races_cap8`, which trims constantly. The oracle checks it for false positives and the mutants
    for missed races.

Validation:
- Scenarios 1–18: 5, 8, 11, 14, 15 and 17 give +1; 13 gives possible +1; all others give 0.
- The README suite passes on both slices (fptest 59/59, 61 Metal 4 verdicts, safety, capture, compare).
- Mutants 1–8 are all caught (60 s each: VIOLATIONS 16,313, 9,056, 4,779, 9,649, 6,458, 4,414, 4,709,
  2,330). With the 8-entry cap, mutants 1, 4 and 8 are caught too (30 s: 8,573, 5,061, 1,274). That shows
  trimming does not blind the detector to these races. It is not a per-race recall comparison.
- Oracle: 15 minutes at the normal cap (501,760 inputs, 124,952 CPU sets, 46,174 waits committed before
  their signal) and 10 minutes at cap 8 (326,946 inputs). VIOLATIONS 0 in both, no blind-counter rises,
  no crash.

## Still to do
- Race-detector oracle: done for Metal 3 (sections 5 and 7). Left out: shared fences with several
  updaters, parallel render encoders, Metal 4 (including the Metal 4 twins of 5a and 5c, queue-level
  waits, unexamined).
- Audit findings (section 7): R1–R6 and M1 fixed.
- A GPU repro for M1 (a Metal 4 producer held by work, not by a queue wait).
- Generator: a `waitUntilSignaledValue` operation (R1b coverage); more R1 shapes (completion seen, then commit).
- A blind-spot counter for queues past `FP_MAXQ` (currently silent).
- The Metal 4 path (mtl4test/mtl4races operations) in the generator.
- Optional: `tools/fencepost-compare.py` with atheris.
