"""Inspect one rank's Chrome GPU trace. All timestamps and durations are in microseconds."""
import argparse
import gzip
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    name: str
    category: str
    stream: object
    args: dict


def read_groups(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("traceEvents") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("expected traceEvents or an array of Chrome events")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"invalid event at index {index}")
        if row.get("ph") != "X" or row.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        start, duration = row.get("ts"), row.get("dur")
        args = row.get("args", {})
        if (not isinstance(args, dict) or not isinstance(row.get("name"), str)
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in (start, duration))
                or duration < 0 or not math.isfinite(start + duration)):
            raise ValueError(f"invalid GPU event at index {index}")
        # Some exporters omit device IDs. Keep distinct GPU tracks separate.
        device = str(args["device"]) if args.get("device") is not None else f"pid:{row.get('pid', '?')}"
        graph = str(args["graph id"]) if args.get("graph id") is not None else "?"
        groups[device, graph].append(Event(start, start + duration, row["name"], row["cat"],
                                           args.get("stream", row.get("tid")), args))
    if not groups:
        raise ValueError("no complete GPU events (kernel, gpu_memcpy, gpu_memset)")
    return {k: sorted(events, key=lambda e: e.start) for k, events in groups.items()}


def intervals(events, start, end):
    """Events sorted by start. Clip both ends before computing sum and union."""
    busy = active = 0
    cursor = start
    count = 0
    for event in events:
        left, right = max(event.start, start), min(event.end, end)
        if right <= left:
            continue
        count += 1
        busy += right - left
        active += max(0, right - max(cursor, left))
        cursor = max(cursor, right)
    return dict(intersections=count, busy_us=busy, active_us=active)


def stats(events):
    start, end = events[0].start, max(e.end for e in events)
    return dict(events=len(events), start_us=start, span_us=end - start, **intervals(events, start, end))


def split(events, opt):
    steps = defaultdict(list)
    right = events[0].start
    index = 0
    for event in events:
        if opt.step_key:
            key = event.args.get(opt.step_key)
            if type(key) not in (str, int):
                raise ValueError(f"missing or invalid args[{opt.step_key!r}] in {event.name!r}")
        else:
            if opt.gap_us is not None and event.start - right > opt.gap_us:
                index += 1
            right = max(right, event.end)
            key = index
        steps[key].append(event)
    if opt.skip >= len(steps):
        raise ValueError("no samples left after --skip")
    return list(steps.items())[opt.skip:]


def windows(events, opt, key):
    """Explicit opt-in to the alternating Attention / FFN topology."""
    def matches(fragment):
        return [e for e in events if e.category == "kernel" and fragment in e.name]

    markers = matches(opt.marker)
    expected = 2 * opt.layers - 1
    if len(markers) != expected:
        raise ValueError(f"sample {key}: found {len(markers)} marker kernels, expected {expected}. "
                         "Check graph, replay boundaries, layer count and changed kernel names.")
    if any(a.start == b.start for a, b in zip(markers, markers[1:])):
        raise ValueError(f"sample {key}: ambiguous marker order")
    begin = events[0].start
    if opt.pre_marker:
        pre = matches(opt.pre_marker)
        if len(pre) != 1 or pre[0].start >= markers[0].start:
            raise ValueError(f"sample {key}: expected one pre-marker before the first marker")
        yield "prologue", begin, pre[0].start
        yield "pre", pre[0].start, pre[0].end
        begin = pre[0].end
    for i, marker in enumerate(markers):
        if i == 0 and not opt.pre_marker:
            label = "prologue+attention.0"
        elif i % 2 == 0:
            label = f"attention.{i // 2}"
        else:
            label = f"ffn.{i // 2}"
        yield label, begin, marker.start
        yield f"marker.{i}", marker.start, marker.end
        begin = marker.end
    yield f"ffn.{opt.layers - 1}+tail", begin, max(e.end for e in events)


def annotate(event, roles, origin):
    row = dict(name=event.name, category=event.category, stream=event.stream,
               start_us=event.start - origin, end_us=event.end - origin)
    if roles:
        hits = {role for role, fragment in roles if fragment in event.name}
        if len(hits) > 1:
            raise ValueError(f"ambiguous roles for {event.name!r}: {sorted(hits)}")
        row["role"] = next(iter(hits), None)
    return row


def analyze(events, opt):
    samples = []
    spans = defaultdict(list)
    for key, step in split(events, opt):
        sample = dict(sample=key, **stats(step))
        origin = step[0].start
        if opt.marker:
            sample["windows"] = {}
            for label, start, end in windows(step, opt, key):
                row = dict(start_us=start - origin, end_us=end - origin, delta_us=end - start)
                if end >= start:
                    row.update(intervals(step, start, end))
                sample["windows"][label] = row
                spans[label].append(end - start)
        if opt.timeline:
            sample["timeline"] = [annotate(e, opt.role, origin) for e in step]
        samples.append(sample)
    return dict(samples=samples, median_span_us=statistics.median(s["span_us"] for s in samples),
                median_delta_us={k: statistics.median(v) for k, v in spans.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="one rank's JSON or .json.gz file")
    parser.add_argument("--device", help="device from inventory")
    parser.add_argument("--graph-id", help="graph id from inventory, ? for missing")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--step-key", help="args field containing a unique replay ID")
    group.add_argument("--gap-us", type=float, help="heuristic idle gap separating samples")
    parser.add_argument("--skip", type=int, default=0, help="skip this many initial samples")
    parser.add_argument("--marker", help="kernel substring at each alternating Attention / FFN boundary")
    parser.add_argument("--layers", type=int, help="expected decoder layer count for --marker")
    parser.add_argument("--pre-marker", help="unique kernel immediately before the first attention")
    parser.add_argument("--timeline", action="store_true", help="include events relative to sample start")
    parser.add_argument("--role", action="append", default=[], help="label timeline events by NAME=SUBSTRING")
    opt = parser.parse_args()
    if opt.skip < 0 or (opt.gap_us is not None and (not math.isfinite(opt.gap_us) or opt.gap_us <= 0)):
        parser.error("require --skip >= 0 and --gap-us > 0")
    if bool(opt.marker) != (opt.layers is not None) or (opt.layers is not None and opt.layers < 1):
        parser.error("use --marker with a positive --layers")
    if opt.pre_marker and not opt.marker:
        parser.error("--pre-marker requires --marker")
    opt.role = [r.split("=", 1) for r in opt.role]
    if any(len(r) != 2 or not all(r) for r in opt.role):
        parser.error("expected --role NAME=SUBSTRING")
    opt.timeline = bool(opt.timeline or opt.role)
    try:
        groups = read_groups(opt.trace)
        inventory = [dict(device=d, graph_id=g, **stats(rows)) for (d, g), rows in groups.items()]
        result = {"inventory": inventory}
        if any((opt.device is not None, opt.graph_id is not None, opt.step_key,
                opt.gap_us, opt.skip, opt.marker, opt.timeline)):
            selected = [(d, g, v) for (d, g), v in groups.items()
                        if opt.device in (None, d) and opt.graph_id in (None, g)]
            if len(selected) != 1:
                parser.error("select one device and graph from the unfiltered inventory")
            device, graph, events = selected[0]
            result.update(device=device, graph_id=graph, step_key=opt.step_key, gap_us=opt.gap_us,
                          skip=opt.skip, **analyze(events, opt))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
