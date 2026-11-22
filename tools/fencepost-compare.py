#!/usr/bin/env python3
"""Compare per-frame metrics from two Fencepost timeline traces."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil, inf
from pathlib import Path
from statistics import median


ENCODERS = ("render", "compute", "blit", "machine learning")
WORK_FIELDS = ("draws", "dispatches", "indirect_calls", "icb_executes")
CPU_ENCODER_METRICS = {
    "cpu encoder creation": "encoder_creation_cpu",
    "cpu encoder open": "encoder_open_cpu",
}
METRICS = (
    ("frame_time", "Frame time", "ms"),
    ("gpu_time", "GPU time", "ms"),
    ("command_buffers", "Command buffers", "count"),
    ("render", "Render encoders", "count"),
    ("compute", "Compute encoders", "count"),
    ("blit", "Blit encoders", "count"),
    ("draws", "Draws", "count"),
    ("dispatches", "Dispatches", "count"),
    ("draws_per_render_encoder", "Draws per render encoder", "calls/encoder"),
    ("dispatches_per_compute_encoder", "Dispatches per compute encoder", "calls/encoder"),
    ("encoder_creation_cpu", "Encoder creation CPU", "ms"),
    ("encoder_open_cpu", "Encoder open CPU", "ms"),
    ("attachment_load_store_pairs", "Attachment load/store pairs on the same texture", "count"),
    ("fence_waits", "Fence wait entries", "count"),
    ("event_waits", "Event wait entries", "count"),
    ("encoded_queue_waits", "Encoded queue waits", "count"),
    ("cpu_blocked", "CPU blocked", "ms"),
    ("cpu_commit_gap", "CPU commit gaps", "ms"),
)


def frame_range(value):
    try:
        first, last = map(int, value.split(":"))
        if 1 <= first <= last:
            return first, last
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a 1-based inclusive N:M range")


def load_trace(path):
    body = path.read_text(encoding="utf-8").rstrip()
    # A streaming trace can stop between records before the writer closes it.
    events = json.loads(body if body.endswith("]") else body + "\n]")
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        raise ValueError("expected a Fencepost JSON array of events")
    return events


def sum_known(values):
    values = list(values)
    if all(value is not None for value in values):
        return sum(values)
    return None


def count(value):
    return value if type(value) is int and value >= 0 else None


def entry_count(value):
    return len(value) if isinstance(value, list) else None


def fence_count(encoder):
    if "mtl4_sync" in encoder:
        return sum(sync["kind"] == "fence wait" for sync in encoder["mtl4_sync"])
    return entry_count(encoder.get("fence_waits"))


def span_time(spans):
    """Return the union of recorded GPU spans in milliseconds."""
    if not spans:
        return None
    total = 0
    end = spans[0][0]
    for start, stop in spans:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total / 1000


def attachment_pairs(render_encoders):
    if any("attachments" not in data or "queue_seq" not in data for data in render_encoders):
        return None
    stored = defaultdict(set)
    pairs = 0
    for data in sorted(render_encoders, key=lambda data: (data["queue"], data["queue_seq"])):
        prior = stored[data["queue"]]
        attachments = data["attachments"]
        # MTLLoadActionLoad is 1. Store (1), StoreAndMultisampleResolve (3)
        # and CustomSampleDepthStore (5) store the primary texture.
        loads = {a["texture"] for a in attachments if a["load_action"] == 1}
        stores = {a["texture"] for a in attachments if a["store_action"] in (1, 3, 5)}
        stores.update(a["resolve_texture"] for a in attachments
                      if a["store_action"] in (2, 3) and "resolve_texture" in a)
        pairs += len(loads & prior)
        prior.difference_update(a["texture"] for a in attachments)
        prior.update(stores)
    return pairs


def read_frames(events, window):
    frames = {}
    encoders = defaultdict(list)
    first_buffer_frame = {}
    first_commit_frame = {}
    commits = []
    cpu_commits = defaultdict(list)
    cpu_waits = defaultdict(Counter)
    encoded_queue_waits = Counter()
    encoder_cpu = defaultdict(dict)
    cpu_timing = False
    cpu_wait_timing = False
    encoder_work = False
    encoder_timing = False
    for event in events:
        phase = event.get("ph")
        kind = event.get("cat")
        data = event.get("args", {})
        if phase == "M" and event.get("name") == "process_name":
            cpu_timing |= data.get("cpu_timing") is True
            cpu_wait_timing |= data.get("cpu_waits") is True
            encoder_work |= data.get("encoder_work") is True
            encoder_timing |= data.get("encoder_cpu") is True
        elif phase == "i" and kind == "cpu commit":
            cpu_commits[data["frame"]].append(event["ts"])
        elif phase != "X":
            continue
        elif kind == "queue wait (encoded)" or (
            kind == "cpu wait" and event.get("name") in ("waitForEvent:value:", "waitForDrawable:")
        ):
            # Older traces mislabeled these Metal 4 queue methods as CPU waits.
            encoded_queue_waits[data["frame"]] += 1
        elif kind == "cpu wait":
            cpu_waits[data["frame"]][event["name"]] += event["dur"]
        elif kind in CPU_ENCODER_METRICS:
            encoder_cpu[CPU_ENCODER_METRICS[kind]][data["uid"]] = event["dur"]
        elif kind == "frame" and "frame" in data:
            frames[data["frame"]] = event
        elif kind in ENCODERS and "frame" in data:
            frame = data["frame"]
            encoders[frame].append((kind, data))
            if "cb" in data:
                commit = data["cb"]
                # The logical ID is separate from the batch's timing ID on Metal 4.
                buffer = (commit, data.get("logical_cb", commit))
                for index, key in ((first_buffer_frame, buffer), (first_commit_frame, commit)):
                    index[key] = min(index.get(key, frame), frame)
        elif kind == "command buffer" and "uid" in data:
            commits.append(event)

    buffer_counts = Counter(first_buffer_frame.values())
    gpu_spans = defaultdict(list)
    for event in commits:
        frame = first_commit_frame.get(event["args"]["uid"])
        if frame is not None:
            gpu_spans[frame].append((event["ts"], event["ts"] + event["dur"]))

    values = {}
    for frame in sorted(frames):
        if window and not window[0] <= frame <= window[1]:
            continue
        event = frames[frame]
        row = {
            "frame_time": event["dur"] / 1000,
            "gpu_time": span_time(sorted(gpu_spans[frame])),
        }
        if cpu_timing:
            timestamps = sorted(cpu_commits[frame])
            row["encoded_queue_waits"] = encoded_queue_waits[frame]
            row["cpu_commit_gap"] = [(b - a) / 1000 for a, b in zip(timestamps, timestamps[1:])]
        if cpu_wait_timing:
            durations = cpu_waits[frame]
            row["cpu_blocked"] = sum(durations.values()) / 1000
            row["cpu_blocked_by_selector"] = {selector: duration / 1000 for selector, duration in durations.items()}
        values[frame] = row
        records = encoders[frame]
        if event["args"].get("encoders", len(records)) != len(records):
            # A truncated capture can retain a frame without all its encoder records.
            continue
        kinds = Counter(kind for kind, _ in records)
        row.update({kind: kinds[kind] for kind in ENCODERS[:3]})
        if all("cb" in data for _, data in records):
            row["command_buffers"] = buffer_counts[frame]
        row["fence_waits"] = sum_known(fence_count(data) for _, data in records)
        row["event_waits"] = sum_known(entry_count(data.get("event_waits")) for _, data in records)
        by_kind = defaultdict(list)
        for kind, data in records:
            by_kind[kind].append(data)
        for kind, field in (("render", "draws"), ("compute", "dispatches")):
            matching = by_kind[kind]
            if matching or encoder_work:
                total = sum_known(count(data.get(field)) for data in matching)
                row[field] = total
                if matching and total is not None:
                    row[f"{field}_per_{kind}_encoder"] = total / len(matching)
        if encoder_work:
            row["attachment_load_store_pairs"] = attachment_pairs(by_kind["render"])
            for field in WORK_FIELDS:
                row[f"{field}_by_kind"] = {
                    kind: sum_known(count(data.get(field)) for data in by_kind[kind])
                    for kind in ENCODERS[:2]
                }
        if encoder_timing:
            for field in CPU_ENCODER_METRICS.values():
                durations = encoder_cpu[field]
                totals = {}
                for kind in ENCODERS:
                    duration = sum_known(durations.get(data.get("uid")) for data in by_kind[kind])
                    totals[kind] = duration / 1000 if duration is not None else None
                row[field] = sum_known(totals.values())
                row[f"{field}_by_kind"] = totals
    return values


def summarize(rows, metric, selector=None):
    recorded = [row[metric] for row in rows.values() if row.get(metric) is not None]
    if selector is not None:
        recorded = [value for breakdown in recorded if (value := breakdown.get(selector, 0)) is not None]
    values = sorted(gap for gaps in recorded for gap in gaps) if metric == "cpu_commit_gap" else sorted(recorded)
    result = dict(samples=len(values), median=None, p90=None, max=None, total=None)
    if values:
        result.update(median=median(values), p90=values[ceil(0.9 * len(values)) - 1], max=values[-1])
        if len(recorded) == len(rows):
            result["total"] = sum(values)
    return result


def difference(metric):
    a, b = (metric[side]["total"] for side in ("a", "b"))
    if a is None or b is None:
        return -1
    if a == b:
        return 1
    return max(a, b) / min(a, b) if a and b else inf


def compare_metric(a, b, key, selector=None):
    first, second = summarize(a, key, selector), summarize(b, key, selector)
    ratio = None
    if first["total"] and second["total"] is not None:
        ratio = second["total"] / first["total"]
    return dict(a=first, b=second, ratio=ratio)


def compare_by_kind(a, b, kinds, fields):
    return {kind: {field: compare_metric(a, b, f"{field}_by_kind", kind) for field in fields}
            for kind in kinds}


def compare(a, b):
    metrics = []
    for key, name, unit in METRICS:
        result = compare_metric(a, b, key)
        if key in ("draws", "dispatches") and not (result["a"]["samples"] or result["b"]["samples"]):
            continue
        metrics.append(dict(metric=key, name=name, unit=unit, **result))
    selector_key = "cpu_blocked_by_selector"
    selectors = set()
    for rows in (a, b):
        for row in rows.values():
            selectors.update(row.get(selector_key, {}))
    return dict(frames={"a": list(a), "b": list(b)}, metrics=sorted(metrics, key=difference, reverse=True),
                cpu_blocked_by_selector={selector: compare_metric(a, b, selector_key, selector)
                                         for selector in sorted(selectors)},
                encoder_work_by_kind=compare_by_kind(a, b, ENCODERS[:2], WORK_FIELDS),
                encoder_cpu_by_kind=compare_by_kind(a, b, ENCODERS, CPU_ENCODER_METRICS.values()))


def print_table(result):
    def number(value):
        return "n/a" if value is None else f"{value:.5g}"

    frames = result["frames"]
    print(f"Frames: A={len(frames['a'])}, B={len(frames['b'])}")
    labels = [metric["name"] + (" (ms)" if metric["unit"] == "ms" else "") for metric in result["metrics"]]
    width = max(map(len, labels))
    print(f"{'Metric':<{width}} {'A med/p90/max':>23} {'B med/p90/max':>23} {'A total':>9} {'B total':>9} {'B/A':>8}")
    for metric, label in zip(result["metrics"], labels):
        a, b = metric["a"], metric["b"]
        bands = ["/".join(number(side[key]) for key in ("median", "p90", "max"))
                 if side["samples"] else "n/a" for side in (a, b)]
        print(f"{label:<{width}} {bands[0]:>23} {bands[1]:>23} "
              f"{number(a['total']):>9} {number(b['total']):>9} {number(metric['ratio']):>8}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path, metavar="A")
    parser.add_argument("b", type=Path, metavar="B")
    parser.add_argument("--frames", metavar="N:M", type=frame_range, help="select an inclusive frame window")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args()
    traces = []
    for path in (args.a, args.b):
        try:
            traces.append(read_frames(load_trace(path), args.frames))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            parser.error(f"{path}: {error}")
    result = compare(*traces)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_table(result)


if __name__ == "__main__":
    main()
