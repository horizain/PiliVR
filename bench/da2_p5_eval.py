"""Paired evaluation of the P5 renderer on frozen P4 observations."""
import argparse
from collections import Counter, deque
import csv
import json
import math
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file, rgb_edge
from da2_history import H, W, Source, clips, load, project, read, sbs, verify
from da2_history_eval import Score, compare
from da2_p3_artifacts import flags
from da2_p3_eval import automated
from da2_p4_eval import trace_sha
from da2_projection_probe import profile

NAMES = ("518", "history", "p4", "clean", "p5")
REF_NAMES = ("518", "history", "p4")
REF_METRICS = ("stretch_px", "trail_pct", "visible_mae", "static_delta")
SCRIPT = Path(__file__).resolve()
SPIKE_RADIUS = 32


def _sha(array):
    return sbs.sha(np.ascontiguousarray(array))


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


def check_mask(mask, p4, clean, p5):
    if not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W) or mask.dtype != np.uint8:
        raise ValueError("Unexpected renderer mask")
    if np.any(mask > 1):
        raise ValueError("Unexpected renderer mask values")
    changed = np.any(clean != p4, axis=2) | np.any(p5 != p4, axis=2)
    if np.any(changed & (mask == 0)):
        raise ValueError("Renderer changed pixels outside its mask")
    if np.any((mask != 0) & ~changed):
        raise ValueError("Renderer mask marks unchanged pixels")


def p4_report(work, key):
    folder = work / "reports" / key
    summary = json.loads((folder / "summary.json").read_text())
    report = {}
    with (folder / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in report:
                raise ValueError("Duplicate P4 reported frame")
            report[pair] = row
    for name in REF_NAMES:
        if name not in summary.get("results", {}):
            raise ValueError("Missing P4 reference result")
    return summary, report


def _stream(root, work, key, summary, report):
    spec = clips()[key]
    base = root / "base" / key / "518"
    m, manifest = verify(base, root / "check" / key, spec)
    if (summary.get("context") != m["context"] or
            summary.get("baseline") != manifest["baseline"] or
            summary.get("start") != spec["start"] or
            summary.get("frames") != spec["count"]):
        raise ValueError("Unpaired P4 report")
    cache = work / "cache" / key
    inputs = sbs.frames(m["video"], m["start"], len(m["frames"]))
    for i, (rgb, fps) in enumerate(inputs):
        r = m["frames"][i]
        if fps != m["fps"] or sbs.sha(rgb) != r["source"]:
            raise ValueError("Unpaired source")
        orig, code, pre = load(base / f"{i:03}.npz", r)
        now = Source.make(rgb, pre)
        e, t = read(root / "check" / key, i, manifest)
        with np.load(cache / f"{i:03}.npz") as data:
            p4 = data["p4"]
            trace = {k: data[k] for k in ("row", "col", "age")}
        check_image(p4)
        idx = r["index"]
        rows = {}
        for name in REF_NAMES:
            row = report.get((idx, name))
            if row is None:
                raise ValueError("Missing P4 reported frame")
            if (row["source"], row["input"], row["depth"]) != (r["source"], r["input"], r["depth"]):
                raise ValueError("Unpaired P4 frame")
            rows[name] = row
        hashes = {"518": _sha(orig), "history": _sha(t["history"]), "p4": _sha(p4)}
        for name, digest in hashes.items():
            if digest != rows[name]["rgb"]:
                raise ValueError(f"Changed P4 reference digest {name}")
        digest = trace_sha(trace)
        if digest != rows["p4"]["p4_trace_sha"]:
            raise ValueError("Changed P4 trace digest")
        yield i, r, now, orig, code, e, t, p4, trace, digest, hashes


def evaluate(root, work, out, key):
    from da2_p5 import Renderer

    spec = clips()[key]
    reports, cache = out / "reports" / key, out / "cache" / key
    if reports.exists() or cache.exists():
        raise FileExistsError("Output already exists")
    summary, report = p4_report(work, key)
    renderer = Renderer()
    cache.mkdir(parents=True, exist_ok=False)
    scores, counts = Score(NAMES), Counter()
    stats_sum = {}
    spike_totals = {name: [0, 0, 0, 0] for name in NAMES}
    records, probes, our_rgb = [], [], {}
    past, latest = deque(maxlen=6), {}
    prev, seen = None, 0
    for i, r, now, orig, code, e, t, p4, trace, digest, ref_hashes in _stream(
            root, work, key, summary, report):
        if r["cut"]:
            past.clear()
            prev, latest = None, {}
        clean, p5, mask, stats = renderer.render(
            now, code, e, p4,
            {"row": trace["row"], "col": trace["col"], "age": trace["age"]},
            list(past)[:4], bool(r["cut"]))
        check_image(clean)
        check_image(p5)
        check_mask(mask, p4, clean, p5)
        stats = check_stats(stats)
        views = (orig, t["history"], p4, clean, p5)
        np.savez(cache / f"{i:03}.npz", clean=clean, p5=p5, mask=mask)
        metrics = compare(now, code, views, e, mask, past, prev, names=NAMES)
        automated(now, code, views, e,
                  None if prev is None else (past[0], prev[1], prev[0]), metrics)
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
                probes.append(dict(index=r["index"], track=track["name"], variant=name,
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
        changed = cv.absdiff(p4, orig).max(axis=-1)
        changed_clean = np.any(clean != p4, axis=2)
        changed_p5 = np.any(p5 != p4, axis=2)
        rows, age = trace["row"], trace["age"]
        detail = dict(
            p4_donors=len(rows),
            p4_older=int(np.count_nonzero(age < 0)),
            p4_later=int(np.count_nonzero(age > 0)),
            p4_changed=int(np.count_nonzero(changed)),
            p4_changed_left=int(np.count_nonzero(changed[:, :W])),
            p4_changed_right=int(np.count_nonzero(changed[:, W:])),
            p5_support=int(np.count_nonzero(mask)),
            p5_changed_clean=int(np.count_nonzero(changed_clean)),
            p5_changed_p5=int(np.count_nonzero(changed_p5)),
            p5_changed_both=int(np.count_nonzero(changed_clean & changed_p5)),
            p5_changed_clean_left=int(np.count_nonzero(changed_clean[:, :W])),
            p5_changed_clean_right=int(np.count_nonzero(changed_clean[:, W:])),
            p5_changed_p5_left=int(np.count_nonzero(changed_p5[:, :W])),
            p5_changed_p5_right=int(np.count_nonzero(changed_p5[:, W:])))
        counts.update(detail)
        detail["p4_trace_sha"] = digest
        detail["p5_mask_sha"] = _sha(mask)
        detail.update({f"render_{k}": v for k, v in stats.items()})
        for name, value in stats.items():
            stats_sum[name] = stats_sum.get(name, 0) + value
        hashes = {**ref_hashes, "clean": _sha(clean), "p5": _sha(p5)}
        for name, row_metrics in metrics.rows().items():
            our_rgb[(r["index"], name)] = hashes[name]
            records.append(dict(index=r["index"], variant=name, rgb=hashes[name],
                                input=r["input"], depth=r["depth"], source=r["source"],
                                **detail, **row_metrics,
                                **{"n_" + k: v for k, v in metrics.count.items()},
                                **spikes[name]))
        scores.join(metrics)
        past.appendleft(now)
        prev = views, code, mask
        seen += 1
    if seen != spec["count"]:
        raise ValueError("Incomplete frames")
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
    _verify_reference(key, summary, results, our_rgb, spec["count"])
    methods = {SCRIPT.name: sbs.sha(SCRIPT.read_bytes())}
    for name in ("da2_p5.py", "da2_history.py", "da2_history_eval.py",
                 "da2_contour_eval.py", "da2_p3_eval.py", "da2_p3_artifacts.py",
                 "da2_p4_eval.py", "da2_projection_probe.py"):
        path = SCRIPT.with_name(name)
        if path.exists():
            methods[name] = sbs.sha(path.read_bytes())
    module = sys.modules.get(Renderer.__module__)
    if module is not None and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve()
        methods[path.name] = sbs.sha(path.read_bytes())
    info = dict(context=summary["context"], projection=summary["projection"],
                baseline=summary["baseline"], scripts=methods, start=spec["start"],
                frames=spec["count"], counts=counts, stats=stats_sum,
                samples=scores.count, results=results)
    reports.mkdir(parents=True, exist_ok=False)
    (reports / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n")
    csv_file(reports / "frames.csv", records)
    if probes:
        csv_file(reports / "profiles.csv", probes)
    print(key, "verified", len(records), flush=True)


def _verify_reference(key, summary, results, our_rgb, count):
    if len(our_rgb) != count * len(NAMES):
        raise ValueError("Incomplete reference hashes")
    for name in REF_NAMES:
        for metric in REF_METRICS:
            if results[name].get(metric) != summary["results"][name].get(metric):
                raise ValueError(f"Changed reference {key} {name} {metric}")


def frames(root, work, out, key):
    spec = clips()[key]
    refs = {}
    with (out / "reports" / key / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate reported frame")
            refs[pair] = row
    summary, report = p4_report(work, key)
    cache = out / "cache" / key
    seen = 0
    for i, r, now, orig, code, e, t, p4, trace, digest, ref_hashes in _stream(
            root, work, key, summary, report):
        with np.load(cache / f"{i:03}.npz") as data:
            clean, p5, mask = data["clean"], data["p5"], data["mask"]
        check_image(clean)
        check_image(p5)
        check_mask(mask, p4, clean, p5)
        views = (orig, t["history"], p4, clean, p5)
        hashes = {**ref_hashes, "clean": _sha(clean), "p5": _sha(p5)}
        for name in NAMES:
            row = refs.get((r["index"], name))
            if row is None or row["rgb"] != hashes[name]:
                raise ValueError("Cached RGB digest mismatch")
        row = refs.get((r["index"], "p5"))
        if "p5_mask_sha" in row and row["p5_mask_sha"] != _sha(mask):
            raise ValueError("Cached mask digest mismatch")
        seen += 1
        yield i, r, views, mask
    if seen != spec["count"] or len(refs) != spec["count"] * len(NAMES):
        raise ValueError("Incomplete report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "work", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or clips():
        evaluate(args.root, args.work, args.out, key)
