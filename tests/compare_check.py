#!/usr/bin/env python3
"""Compare two real Metal 4 traces produced by the existing mtl4frames test."""

import argparse
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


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


def check_cpu_events(events, waits_per_frame):
    process, = (event for event in events if event["name"] == "process_name")
    assert process["args"]["cpu_timing"] is True
    tracks = {event["tid"] for event in events if event["name"] == "thread_name"
              and event["args"]["name"].startswith("CPU submit ")}
    frames = {event["args"]["frame"] for event in events if event.get("cat") == "frame" and event["ph"] == "X"}
    commits = {frame: [] for frame in frames}
    waits = {frame: [] for frame in frames}
    for event in events:
        kind = event.get("cat")
        if kind not in ("cpu commit", "cpu wait"):
            continue
        args = event["args"]
        assert event["tid"] in tracks and args["metal"] == 4, event
        assert event["ts"] >= 0, event
        if kind == "cpu commit":
            assert event["ph"] == "i" and event["s"] == "t" and "dur" not in event, event
            commits[args["frame"]].append(event["ts"])
        else:
            assert event["ph"] == "X" and event["name"] == "waitForEvent:value:" and event["dur"] >= 0, event
            waits[args["frame"]].append((event["ts"], event["dur"]))
    for frame, stamps in commits.items():
        first, last = stamps
        assert first < last and len(waits[frame]) == waits_per_frame, (stamps, waits[frame])
        assert all(first <= start <= last for start, _ in waits[frame]), (stamps, waits[frame])
    return sum(duration for _, duration in waits[1]) / 1000, (commits[1][1] - commits[1][0]) / 1000


def check_report(report, a_frames, b_frames):
    assert report["frames"] == {"a": a_frames, "b": b_frames}, report["frames"]
    metrics = {row["metric"]: row for row in report["metrics"]}
    waits = metrics["event_waits"]
    assert waits["ratio"] == (80 * len(b_frames)) / (2 * len(a_frames)), waits
    for side, wait_count in (("a", 2), ("b", 80)):
        frame_count = len(report["frames"][side])
        for metric, per_frame in (("command_buffers", 3), ("render", 2), ("compute", 1),
                                  ("blit", 0), ("fence_waits", 0), ("event_waits", wait_count)):
            stats = metrics[metric][side]
            assert stats == dict(samples=frame_count, median=per_frame, p90=per_frame,
                                 max=per_frame, total=per_frame * frame_count), (metric, side, stats)
        for metric in ("frame_time", "gpu_time"):
            stats = metrics[metric][side]
            assert stats["samples"] == frame_count and stats["median"] > 0, (metric, side, stats)
        for metric in ("wait_time", "cpu_commit_gap"):
            stats = metrics[metric][side]
            assert stats["samples"] == frame_count and stats["total"] > 0, (metric, side, stats)
    assert metrics["wait_time"]["b"]["median"] > metrics["wait_time"]["a"]["median"], metrics["wait_time"]
    assert report["metrics"].index(waits) < report["metrics"].index(metrics["command_buffers"])
    assert metrics["blit"]["ratio"] is None
    assert "draws" not in metrics and "dispatches" not in metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("arm64", "x86_64"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        a = Path(scratch) / "default.json"
        b = Path(scratch) / "many-waits.json"
        record_trace(a, args.arch)
        record_trace(b, args.arch, "--many-waits")
        a_events = json.loads(a.read_text())
        a_cpu = check_cpu_events(a_events, 1)
        b_cpu = check_cpu_events(json.loads(b.read_text()), 40)
        check_report(json.loads(compare(a, b, "--json")), list(range(1, 7)), [1])
        one_frame = json.loads(compare(a, b, "--frames", "1:1", "--json"))
        check_report(one_frame, [1], [1])
        cpu_rows = {row["metric"]: row for row in one_frame["metrics"]}
        for key, values in zip(("wait_time", "cpu_commit_gap"), zip(a_cpu, b_cpu)):
            for side, value in zip(("a", "b"), values):
                stats = cpu_rows[key][side]
                assert stats["samples"] == 1 and all(isclose(stats[field], value)
                                                     for field in ("median", "p90", "max", "total")), stats
        empty = json.loads(compare(a, b, "--frames", "2:5", "--json"))
        assert empty["frames"] == {"a": [2, 3, 4, 5], "b": []}, empty["frames"]
        assert all(row["ratio"] is None and row["b"]["samples"] == 0 for row in empty["metrics"])
        legacy = Path(scratch) / "legacy.json"
        for event in a_events:
            if event["name"] == "process_name":
                del event["args"]["cpu_timing"]
        legacy.write_text(json.dumps([event for event in a_events if event.get("cat") not in ("cpu commit", "cpu wait")]))
        old_report = json.loads(compare(legacy, b, "--frames", "1:1", "--json"))
        for row in old_report["metrics"]:
            if row["metric"] in ("wait_time", "cpu_commit_gap"):
                assert row["a"]["samples"] == 0 and row["a"]["total"] is row["ratio"] is None, row
        table = compare(a, b, "--frames", "1:1")
        assert all(label in table for label in ("Frames: A=1, B=1", "Event wait entries", "Wait time (ms)",
                                                 "CPU commit gaps (ms)", "n/a"))
        print(table, end="")
    print(f"{args.arch}: comparison checks passed")


if __name__ == "__main__":
    main()
