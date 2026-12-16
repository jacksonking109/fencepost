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

## Still to do (plan days 2–3)
- Harness 4: the hook layer under random valid Metal sequences, ASan then TSan, with a watchdog,
  the Metal validation layer, and only valid sequences. Never while a game or Wine runs.
- Optional: `tools/fencepost-compare.py` with atheris.
