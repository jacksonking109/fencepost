#!/usr/bin/env python3
"""Compare two real Metal 4 traces produced by the existing mtl4frames test."""

import argparse
import json
from math import isclose
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ENCODED_WAIT = "queue wait (encoded)"
SHARED_WAIT = "waitUntilSignaledValue:timeoutMS:"


def record_trace(path, arch, *options):
    env = {key: value for key, value in os.environ.items()
           if key != "MTL_CAPTURE_ENABLED" and not key.startswith("FENCEPOST_")}
    command = [
        "arch", f"-{arch}",
        "-e", f"DYLD_INSERT_LIBRARIES={ROOT / 'out/libfencepost.dylib'}",
        "-e", f"FENCEPOST_TRACE={path}",
        "-e", "FENCEPOST_MAX_REPORTS=0",
        ROOT / "out/mtl4frames", *options,
    ]
    run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    assert path.is_file(), run.stdout + run.stderr


def compare(a, b, *options):
    tool = ROOT / "tools/fencepost-compare.py"
    return subprocess.check_output([sys.executable, "-I", tool, a, b, *options], text=True)


def check_cpu_events(events, waits_per_frame, drawable=False):
    process, = (event for event in events if event["name"] == "process_name")
    assert process["args"]["cpu_timing"] is process["args"]["cpu_waits"] is True
    tracks = {event["tid"] for event in events if event["name"] == "thread_name"
              and event["args"]["name"].startswith("CPU submit ")}
    frames = {event["args"]["frame"] for event in events if event.get("cat") == "frame" and event["ph"] == "X"}
    commits = {frame: [] for frame in frames}
    encoded = {frame: [] for frame in frames}
    blocked = {SHARED_WAIT: {}, "nextDrawable": {}}
    for event in events:
        kind = event.get("cat")
        if kind not in ("cpu commit", ENCODED_WAIT, "cpu wait"):
            continue
        args = event["args"]
        assert event["tid"] in tracks, event
        assert event["ts"] >= 0, event
        if kind == "cpu commit":
            assert args["metal"] == 4, event
            assert event["ph"] == "i" and event["s"] == "t" and "dur" not in event, event
            commits[args["frame"]].append(event["ts"])
        elif kind == ENCODED_WAIT:
            assert args["metal"] == 4, event
            assert event["ph"] == "X" and event["name"] == "waitForEvent:value:" and event["dur"] >= 0, event
            encoded[args["frame"]].append(event["ts"])
        else:
            selector = event["name"]
            assert selector in blocked and event["ph"] == "X" and 0 <= event["dur"] < 3_000_000, event
            if selector == SHARED_WAIT:
                assert args["timed_out"] is False, event
            assert args["frame"] not in blocked[selector], event
            blocked[selector][args["frame"]] = event["dur"] / 1000
    for frame, stamps in commits.items():
        first, last = stamps
        assert first < last and len(encoded[frame]) == waits_per_frame, (stamps, encoded[frame])
        assert all(first <= start <= last for start in encoded[frame]), (stamps, encoded[frame])
    # The fixture marks its frame before waiting on the shared event. Its final wait
    # starts in the following frame, for which the trace has no frame slice.
    assert set(blocked[SHARED_WAIT]) == {frame + 1 for frame in frames}, blocked
    assert sum(blocked[SHARED_WAIT].values()) > 0, blocked
    assert set(blocked["nextDrawable"]) == (frames if drawable else set()), blocked
    return (commits[1][1] - commits[1][0]) / 1000, blocked


def check_report(report, a_frames, b_frames):
    assert report["frames"] == {"a": a_frames, "b": b_frames}, report["frames"]
    metrics = {row["metric"]: row for row in report["metrics"]}
    waits = metrics["event_waits"]
    assert waits["ratio"] == (80 * len(b_frames)) / (2 * len(a_frames)), waits
    for side, wait_count in (("a", 1), ("b", 40)):
        frame_count = len(report["frames"][side])
        for metric, per_frame in (("command_buffers", 3), ("render", 2), ("compute", 1),
                                  ("blit", 0), ("fence_waits", 0), ("event_waits", 2 * wait_count),
                                  ("encoded_queue_waits", wait_count)):
            stats = metrics[metric][side]
            assert stats == dict(samples=frame_count, median=per_frame, p90=per_frame,
                                 max=per_frame, total=per_frame * frame_count), (metric, side, stats)
        for metric in ("frame_time", "gpu_time"):
            stats = metrics[metric][side]
            assert stats["samples"] == frame_count and stats["median"] > 0, (metric, side, stats)
        stats = metrics["cpu_commit_gap"][side]
        assert stats["samples"] == frame_count and stats["total"] > 0, (side, stats)
    assert report["metrics"].index(waits) < report["metrics"].index(metrics["command_buffers"])
    assert metrics["blit"]["ratio"] is None
    assert "draws" not in metrics and "dispatches" not in metrics


def check_durations(stats, values):
    values = sorted(values)
    assert stats["samples"] == len(values), stats
    expected = dict(median=median(values), p90=values[(9 * len(values) - 1) // 10],
                    max=values[-1], total=sum(values))
    assert all(isclose(stats[key], value) for key, value in expected.items()), (stats, expected)


def check_blocked(report, a_waits, b_waits):
    totals = next(row for row in report["metrics"] if row["metric"] == "cpu_blocked")
    breakdown = report["cpu_blocked_by_selector"]
    observed = set()
    for side, waits in (("a", a_waits), ("b", b_waits)):
        frames = report["frames"][side]
        check_durations(totals[side], [sum(times.get(frame, 0) for times in waits.values()) for frame in frames])
        for selector, times in waits.items():
            if set(frames).intersection(times):
                observed.add(selector)
            if selector in breakdown:
                check_durations(breakdown[selector][side], [times.get(frame, 0) for frame in frames])
    assert set(breakdown) == observed, (breakdown, observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("arm64", "x86_64"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        a = Path(scratch) / "default.json"
        b = Path(scratch) / "many-waits.json"
        drawable = Path(scratch) / "drawable.json"
        record_trace(a, args.arch)
        record_trace(b, args.arch, "--many-waits")
        record_trace(drawable, args.arch, "--drawable")
        a_events = json.loads(a.read_text())
        a_gap, a_waits = check_cpu_events(a_events, 1)
        b_gap, b_waits = check_cpu_events(json.loads(b.read_text()), 40)
        _, drawable_waits = check_cpu_events(json.loads(drawable.read_text()), 1, drawable=True)
        full = json.loads(compare(a, b, "--json"))
        check_report(full, list(range(1, 7)), [1])
        check_blocked(full, a_waits, b_waits)
        check_blocked(json.loads(compare(a, drawable, "--json")), a_waits, drawable_waits)
        one_frame = json.loads(compare(a, b, "--frames", "1:1", "--json"))
        check_report(one_frame, [1], [1])
        check_blocked(one_frame, a_waits, b_waits)
        gap_row = next(row for row in one_frame["metrics"] if row["metric"] == "cpu_commit_gap")
        check_durations(gap_row["a"], [a_gap])
        check_durations(gap_row["b"], [b_gap])
        empty = json.loads(compare(a, b, "--frames", "2:5", "--json"))
        assert empty["frames"] == {"a": [2, 3, 4, 5], "b": []}, empty["frames"]
        assert all(row["ratio"] is None and row["b"]["samples"] == 0 for row in empty["metrics"])
        legacy = Path(scratch) / "legacy.json"
        prior_cpu_timing = [event for event in a_events if event.get("cat") != "cpu wait"]
        for event in prior_cpu_timing:
            if event["name"] == "process_name":
                del event["args"]["cpu_waits"]
            elif event.get("cat") == ENCODED_WAIT:
                event["cat"] = "cpu wait"
        legacy.write_text(json.dumps(prior_cpu_timing))
        old_report = json.loads(compare(legacy, b, "--frames", "1:1", "--json"))
        old_rows = {row["metric"]: row for row in old_report["metrics"]}
        assert old_rows["encoded_queue_waits"]["a"]["total"] == 1, old_rows
        check_durations(old_rows["cpu_commit_gap"]["a"], [a_gap])
        assert old_rows["cpu_blocked"]["a"]["total"] is None, old_rows
        older = [event for event in prior_cpu_timing if event.get("cat") not in ("cpu commit", "cpu wait")]
        for event in older:
            if event["name"] == "process_name":
                del event["args"]["cpu_timing"]
        legacy.write_text(json.dumps(older))
        old_report = json.loads(compare(legacy, b, "--frames", "1:1", "--json"))
        for row in old_report["metrics"]:
            if row["metric"] in ("encoded_queue_waits", "cpu_commit_gap", "cpu_blocked"):
                assert row["a"]["samples"] == 0 and row["a"]["total"] is row["ratio"] is None, row
        table = compare(a, b, "--frames", "1:1")
        assert all(label in table for label in ("Frames: A=1, B=1", "Event wait entries", "Encoded queue waits",
                                                 "CPU blocked (ms)", "CPU commit gaps (ms)", "n/a"))
        print(table, end="")
        print("\nAll recorded frames")
        print(compare(a, b), end="")
    print(f"{args.arch}: comparison checks passed")


if __name__ == "__main__":
    main()
