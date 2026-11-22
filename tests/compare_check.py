#!/usr/bin/env python3
"""Compare two real Metal 4 traces produced by the existing mtl4frames test."""

import argparse
import json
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
            assert metrics[metric][side]["total"] is None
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
        check_report(json.loads(compare(a, b, "--json")), list(range(1, 7)), [1])
        check_report(json.loads(compare(a, b, "--frames", "1:1", "--json")), [1], [1])
        empty = json.loads(compare(a, b, "--frames", "2:5", "--json"))
        assert empty["frames"] == {"a": [2, 3, 4, 5], "b": []}, empty["frames"]
        assert all(row["ratio"] is None and row["b"]["samples"] == 0 for row in empty["metrics"])
        table = compare(a, b, "--frames", "1:1")
        assert "Frames: A=1, B=1" in table and "Event wait entries" in table and "n/a" in table
        print(table, end="")
    print(f"{args.arch}: comparison checks passed")


if __name__ == "__main__":
    main()
