"""Paired evaluation of the P4 renderer against frozen P3 observations."""
import argparse
from collections import Counter, deque
import csv
import json
import math
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

import da2_p3
from da2_contour_eval import csv_file, rgb_edge
from da2_history import H, W, clips, project, sbs
from da2_history_eval import Score, compare
from da2_p3_artifacts import flags
from da2_p3_eval import automated, hidden
from da2_projection_probe import profile

NAMES = ("518", "history", "ahead", "p3", "spatial", "stable", "p4")
P3_NAMES = ("518", "history", "ahead", "p3")
REF_METRICS = ("stretch_px", "static_delta", "trail_pct", "visible_mae")
SCRIPT = Path(__file__).resolve()
SPIKE_RADIUS = 32


def check_stats(stats):
    if not isinstance(stats, dict):
        raise ValueError("Expected flat numeric renderer statistics")
    clean = {}
    for key, value in stats.items():
        if (not isinstance(key, str) or isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, float, np.integer, np.floating))):
            raise ValueError("Expected flat numeric renderer statistics")
        value = int(value) if isinstance(value, (int, np.integer)) else float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite renderer statistic")
        clean[key] = value
    return clean


def check_image(image):
    if image.shape != (H, 2 * W, 3) or image.dtype != np.uint8:
        raise ValueError("Unexpected renderer image")


def trace_sha(trace):
    """Stable digest of the cached trace arrays, independent of npz encoding."""
    parts = []
    for key in ("age", "row", "col"):
        array = np.ascontiguousarray(trace[key])
        parts.append(f"{key}:{array.dtype.str}:{array.shape}:".encode())
        parts.append(array.tobytes())
    return sbs.sha(b"".join(parts))


def support_mask(base, spatial, stable, p4, trace):
    mask = np.zeros((H, 2 * W), "u1")
    changed = ((spatial != base).any(-1) | (stable != base).any(-1) |
               (p4 != base).any(-1))
    mask[changed] = 1
    mask[trace["row"], trace["col"]] = 2
    return mask


def _p3_frames(root, work, key):
    folder = work / "out" / key
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["script"] != sbs.sha(Path(da2_p3.__file__).resolve().read_bytes()):
        raise ValueError("Stale recovery")
    rows = manifest["frames"]
    stream = da2_p3.stream(root, work / "maps" / key, key)
    for i, r, now, code, e, planes, views, past, future in stream:
        path = folder / f"{i:03}.npz"
        row = rows[i]
        if sbs.sha(path.read_bytes()) != row["sha"] or r["index"] != row["index"]:
            raise ValueError("Corrupt recovery")
        with np.load(path) as data:
            image = data["pixels"]
            trace = {k: data[k] for k in data.files if k != "pixels"}
        da2_p3.validate(views[-1], image, trace, e, past, future)
        if sbs.sha(image) != row["rgb"]:
            raise ValueError("RGB digest mismatch")
        yield i, r, now, code, e, views, past, future, image, row


def _walk(root, work, out, key, renderer):
    cache = out / "cache" / key
    for i, r, now, code, e, views, past, future, p3, row in _p3_frames(root, work, key):
        spatial, stable, p4, trace, stats = renderer.render(
            now, code, e, views[0], past, future, r["cut"])
        for image in (spatial, stable, p4):
            check_image(image)
        stats = check_stats(stats)
        da2_p3.validate(stable, p4, trace, e, past, future)
        mask = support_mask(views[0], spatial, stable, p4, trace)
        np.savez(cache / f"{i:03}.npz", spatial=spatial, stable=stable, p4=p4,
                 row=trace["row"], col=trace["col"], age=trace["age"])
        batch = (views[0], views[1], views[2], p3, spatial, stable, p4)
        yield i, r, now, code, e, batch, mask, trace, stats, row, trace_sha(trace)


def frames(root, work, out, key):
    refs, traces = {}, {}
    with (out / "reports" / key / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate reported frame")
            refs[pair] = row["rgb"]
            traces[pair] = row["p4_trace_sha"]
    cache = out / "cache" / key
    for i, r, now, code, e, views, past, future, p3, row in _p3_frames(root, work, key):
        with np.load(cache / f"{i:03}.npz") as data:
            spatial, stable, p4 = data["spatial"], data["stable"], data["p4"]
            trace = {k: data[k] for k in ("row", "col", "age")}
        batch = (views[0], views[1], views[2], p3, spatial, stable, p4)
        digest = trace_sha(trace)
        for name, image in zip(NAMES, batch, strict=True):
            pair = (r["index"], name)
            if sbs.sha(image) != refs.get(pair):
                raise ValueError("Cached RGB digest mismatch")
            if digest != traces.get(pair):
                raise ValueError("Cached trace digest mismatch")
        yield i, r, batch, trace


def _verify_reference(root, work, key, results, our_rgb, count):
    folder = work / "reports" / key
    summary = json.loads((folder / "summary.json").read_text())
    frozen = {}
    with (folder / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["variant"] in P3_NAMES:
                pair = (int(row["index"]), row["variant"])
                if pair in frozen:
                    raise ValueError("Duplicate frozen frame")
                frozen[pair] = row["rgb"]
    if len(frozen) != count * len(P3_NAMES):
        raise ValueError("Incomplete frozen frames")
    for pair, digest in frozen.items():
        if our_rgb.get(pair) != digest:
            raise ValueError(f"Changed reference RGB {key} {pair}")
    for name in P3_NAMES:
        for metric in REF_METRICS:
            if results[name].get(metric) != summary["results"][name].get(metric):
                raise ValueError(f"Changed reference {key} {name} {metric}")


def evaluate(root, work, out, key):
    from da2_p4 import Renderer

    spec = clips()[key]
    reports, cache = out / "reports" / key, out / "cache" / key
    if reports.exists() or cache.exists():
        raise FileExistsError("Output already exists")
    renderer = Renderer()
    cache.mkdir(parents=True, exist_ok=False)
    scores, counts = Score(NAMES), Counter()
    stats_sum = {}
    spike_totals = {name: [0, 0, 0, 0] for name in NAMES}
    records, probes, our_rgb = [], [], {}
    past, queue = deque(maxlen=6), deque()
    prev, latest = None, {}
    source = _walk(root, work, out, key, renderer)
    for i in range(spec["count"]):
        while len(queue) < 6 and i + len(queue) < spec["count"]:
            queue.append(next(source))
        _, row, now, code, e, views, mask, trace, stats, info, digest = queue.popleft()
        if row["cut"]:
            past.clear()
            prev, latest = None, {}
        earlier = (past[4], past[5]) if len(past) == 6 else ()
        later = ((queue[3][2], queue[4][2]) if len(queue) == 5 and
                 not any(item[1]["cut"] for item in queue) else ())
        metrics = compare(now, code, views, e, mask, past, prev, names=NAMES)
        automated(now, code, views, e,
                  None if prev is None else (past[0], prev[1], prev[0]), metrics)
        # earlier/later_worse_pct use candidate index 3 (P3) as comparator.
        hidden(metrics, now, code, views, trace, e, earlier, "earlier")
        hidden(metrics, now, code, views, trace, e, later, "later")
        for track in spec["tracks"]:
            edge = rgb_edge(now.rgb, track, i)
            if edge is None:
                continue
            paired = profile(now.rgb, views, code, edge)
            if paired is None:
                continue
            for name, (width, disp) in zip(NAMES, paired, strict=True):
                pair = (name, track["name"])
                last, offset = latest.get(pair, (-2, None))
                probes.append(dict(index=row["index"], track=track["name"], variant=name,
                                   width=width, disparity=disp,
                                   jump=abs(disp - offset) if i == last + 1 else None))
                latest[pair] = i, disp
        bands = []
        for eye in (0, 1):
            q = np.rint(project(code, e["x"], e["y"], eye)).astype(int)
            bands.append((e["y"] * 2 * W + eye * W + q)[:, None] +
                         np.arange(-SPIKE_RADIUS, SPIKE_RADIUS + 1))
        sy, sx = np.divmod(np.unique(np.vstack(bands)), 2 * W)
        spikes = {}
        for name, view in zip(NAMES, views, strict=True):
            horizontal, vertical = flags(view, sy, sx)
            values = (len(sx), int(horizontal.sum()), int(vertical.sum()),
                      int((horizontal | vertical).sum()))
            spikes[name] = dict(spike_n=values[0], spike_horizontal=values[1],
                                spike_vertical=values[2], spike_either=values[3])
            totals = spike_totals[name]
            for j, value in enumerate(values):
                totals[j] += value
        p4, stable, original = views[6], views[5], views[0]
        rows, cols, age = trace["row"], trace["col"], trace["age"]
        changed = cv.absdiff(p4, original).max(axis=-1)
        detail = {f"p3_{k}": v for k, v in info.items()
                  if k not in ("index", "rgb", "sha")}
        detail.update(
            p4_support=int(np.count_nonzero(mask > 0)),
            p4_donors=len(rows),
            p4_older=int(np.count_nonzero(age < 0)),
            p4_later=int(np.count_nonzero(age > 0)),
            p4_temporal_changes=int(np.count_nonzero(
                np.any(p4[rows, cols] != stable[rows, cols], axis=-1))),
            p4_changed_left=int(np.count_nonzero(changed[:, :W])),
            p4_changed_right=int(np.count_nonzero(changed[:, W:])))
        counts.update(detail)
        detail["p4_trace_sha"] = digest
        detail.update({f"render_{k}": v for k, v in stats.items()})
        for name, value in stats.items():
            stats_sum[name] = stats_sum.get(name, 0) + value
        hashes = {name: sbs.sha(view) for name, view in zip(NAMES, views, strict=True)}
        for name, row_metrics in metrics.rows().items():
            our_rgb[(row["index"], name)] = hashes[name]
            records.append(dict(index=row["index"], variant=name, rgb=hashes[name],
                                input=row["input"], depth=row["depth"],
                                source=row["source"], **detail, **row_metrics,
                                **{"n_" + k: v for k, v in metrics.count.items()},
                                **spikes[name]))
        scores.join(metrics)
        past.appendleft(now)
        prev = views, code, mask
    results = scores.rows()
    for name, result in results.items():
        selected = [p for p in probes if p["variant"] == name]
        jumps = [p["jump"] for p in selected if p["jump"] is not None]
        n, horizontal, vertical, either = spike_totals[name]
        result.update(manual_n=len(selected), manual_pairs=len(jumps),
                      manual_width=(float(np.median([p["width"] for p in selected]))
                                    if selected else None),
                      manual_jump=float(np.mean(jumps)) if jumps else None,
                      spikes=1000.0 * either / n if n else None)
    _verify_reference(root, work, key, results, our_rgb, spec["count"])
    methods = {SCRIPT.name: sbs.sha(SCRIPT.read_bytes())}
    for name in ("da2_p3.py", "da2_p3_eval.py", "da2_p3_artifacts.py",
                 "da2_p3_capture.py", "da2_history.py", "da2_history_eval.py"):
        path = Path(da2_p3.__file__).resolve().with_name(name)
        if path.exists():
            methods[name] = sbs.sha(path.read_bytes())
    module = sys.modules.get(Renderer.__module__)
    if module is not None and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve()
        methods[path.name] = sbs.sha(path.read_bytes())
    meta = json.loads((work / "maps" / key / "capture.json").read_text())
    report = dict(context=meta["context"], projection=meta["revision"],
                  baseline=meta["baseline"], scripts=methods, start=spec["start"],
                  frames=spec["count"], counts=counts, stats=stats_sum,
                  samples=scores.count, results=results)
    reports.mkdir(parents=True, exist_ok=False)
    (reports / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    csv_file(reports / "frames.csv", records)
    if probes:
        csv_file(reports / "profiles.csv", probes)
    print(key, "verified", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "work", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or clips():
        evaluate(args.root, args.work, args.out, key)
