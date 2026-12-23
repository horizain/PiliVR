"""Evaluate P4 continuous-geometry mesh against cached P4/P5/P6 baselines."""
import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

import da2_p6_eval as p6e
from da2_contour_eval import csv_file, load
from da2_history import H, W, Source, edges, sbs
from da2_history_eval import Score, compare
from da2_p3_eval import automated
from da2_p4mesh import Renderer

NAMES = ("518", "p4", "clean", "p6", "mesh")
P6_NAMES = ("518", "p4", "clean", "p6")
REQUIRED = p6e.REQUIRED
SCRIPT = Path(__file__).resolve()


def _sha(array):
    return p6e._sha(array)


def _file_sha(path):
    return sbs.sha(Path(path).read_bytes())


def _number(text):
    if isinstance(text, bool) or text is None:
        raise ValueError("Invalid P6 statistic")
    if isinstance(text, (int, np.integer)):
        return int(text)
    if isinstance(text, (float, np.floating)):
        value = float(text)
    else:
        token = str(text).strip()
        try:
            return int(token)
        except ValueError:
            value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite P6 statistic")
    return value


def _p6_detail(row):
    out = {}
    if row is None:
        return out
    for key, value in row.items():
        if key.startswith(("p4_", "p5_", "p6_")):
            if isinstance(value, str) and not value.strip():
                continue
            out[key] = _number(value)
    return out


def _p6_report(p6_run, key, m, count):
    folder = p6_run / "reports" / key
    summary = json.loads((folder / "summary.json").read_text())
    if (summary.get("start") != int(m["start"])
            or summary.get("frames") != int(count)
            or summary.get("fps") != m["fps"]
            or summary.get("context") != m["context"]):
        raise ValueError("Unpaired P6 report")
    if ("video" in summary and
            Path(summary["video"]).name != Path(m["video"]).name):
        raise ValueError("Unpaired P6 report video")
    refs = {}
    with (folder / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate P6 reported frame")
            refs[pair] = row
    if len(refs) != count * len(P6_NAMES):
        raise ValueError("Incomplete P6 report")
    for i in range(count):
        frame = m["frames"][i]
        index = frame["index"]
        for name in P6_NAMES:
            ref = refs.get((index, name))
            if ref is None:
                raise ValueError("Incomplete P6 report")
            if (ref.get("source") != frame["source"]
                    or ref.get("input") != frame["input"]
                    or ref.get("depth") != frame["depth"]):
                raise ValueError("Unpaired P6 report frame")
    return summary, refs


def _p6_cache(p6_cache, i, refs, index, frame, orig):
    with np.load(p6_cache / f"{i:03}.npz") as data:
        if not all(k in data.files for k in ("p4", "clean", "p6", "mask")):
            raise ValueError("Corrupt P6 cache")
        p4, clean, p6, mask = (
            data["p4"], data["clean"], data["p6"], data["mask"])
    for image in (p4, clean, p6):
        p6e.check_image(image)
    if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
            or mask.dtype != np.uint8 or np.any(mask > 1)
            or not np.array_equal(
                mask, np.any(p6 != clean, axis=2).astype('u1'))):
        raise ValueError("Cached P6 mask mismatch")
    views = (orig, p4, clean, p6)
    digests = [_sha(view) for view in views]
    mask_sha, mask_px = _sha(mask), int(mask.sum())
    for name, digest in zip(P6_NAMES, digests, strict=True):
        ref = refs.get((index, name))
        if (ref is None or ref.get("source") != frame["source"]
                or ref.get("input") != frame["input"]
                or ref.get("depth") != frame["depth"]
                or ref.get("rgb") != digest or ref.get("mask") != mask_sha
                or ("mask_px" in ref
                    and int(ref["mask_px"]) != mask_px)):
            raise ValueError("Cached P6 replay mismatch")
    return p4, clean, p6, digests


def frames(base, p6_run, out, key):
    base, p6_run, out = Path(base), Path(p6_run), Path(out)
    m = p6e._manifest(base, key)
    count = len(m["frames"])
    _, p6_refs = _p6_report(p6_run, key, m, count)
    refs = {}
    with (out / "reports" / key / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate reported frame")
            refs[pair] = row
    if len(refs) != count * len(NAMES):
        raise ValueError("Incomplete report")
    p6_cache = p6_run / "cache" / key
    cache = out / "cache" / key
    seen = 0
    for i in range(count):
        frame = m["frames"][i]
        orig, _, _ = load(base / key / "518" / f"{i:03}.npz", frame)
        p4, clean, p6, digests4 = _p6_cache(
            p6_cache, i, p6_refs, frame["index"], frame, orig)
        with np.load(cache / f"{i:03}.npz") as data:
            if set(data.files) != {"mesh", "mask"}:
                raise ValueError("Unexpected mesh cache contents")
            mesh, mask = data["mesh"], data["mask"]
        p6e.check_image(mesh)
        if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
                or mask.dtype != np.uint8 or np.any(mask > 1)
                or not np.array_equal(
                    mask, np.any(mesh != orig, axis=2).astype('u1'))):
            raise ValueError("Cached mesh mask mismatch")
        views = (orig, p4, clean, p6, mesh)
        digests = digests4 + [_sha(mesh)]
        mask_sha, mask_px = _sha(mask), int(mask.sum())
        for name, digest in zip(NAMES, digests, strict=True):
            ref = refs.get((frame["index"], name))
            if (ref is None or ref.get("source") != frame["source"]
                    or ref.get("input") != frame["input"]
                    or ref.get("depth") != frame["depth"]
                    or ref.get("rgb") != digest or ref.get("mask") != mask_sha
                    or ("mask_px" in ref
                        and int(ref["mask_px"]) != mask_px)):
                raise ValueError("Cached replay mismatch")
        seen += 1
        yield i, frame, views, mask
    if seen != count or len(refs) != seen * len(NAMES):
        raise ValueError("Incomplete report")


def _methods():
    methods = {SCRIPT.name: _file_sha(SCRIPT)}
    for name in ("da2_p4mesh.py", "da2_p4mesh_roi.py", "da2_p6_eval.py",
                 "da2_p6.py", "da2_history.py", "da2_history_eval.py",
                 "da2_p3_eval.py", "da2_p3_artifacts.py", "da2_p4.py",
                 "da2_p5.py", "da2_p5_source.py", "da2_contour_eval.py",
                 "da2_contour.py", "da2_layers.py", "da2_sbs.py"):
        path = SCRIPT.with_name(name)
        if path.exists():
            methods[name] = _file_sha(path)
    module = sys.modules.get(Renderer.__module__)
    if module is not None and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve()
        methods[path.name] = _file_sha(path)
    return methods


def evaluate(base, p6_run, out, key):
    cv.setNumThreads(1)
    base, p6_run, out = Path(base), Path(p6_run), Path(out)
    m = p6e._manifest(base, key)
    count = len(m["frames"])
    _, p6_refs = _p6_report(p6_run, key, m, count)
    cache = out / "cache" / key
    reports = out / "reports" / key
    if cache.exists() or reports.exists():
        raise FileExistsError("Output already exists")
    if ((p6_run / "crops.json").is_file()
            and not (out / "crops.json").exists()):
        out.mkdir(parents=True, exist_ok=True)
        (out / "crops.json").write_bytes((p6_run / "crops.json").read_bytes())
    cache.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    p6_cache = p6_run / "cache" / key
    scores = Score(NAMES)
    stats_sum = {}
    records = []
    history = deque(maxlen=6)
    prev = None
    old_names = p6e.NAMES
    p6e.NAMES = NAMES
    try:
        inputs = sbs.frames(m["video"], m["start"], count)
        seen = 0
        for i, (rgb, rate) in enumerate(inputs):
            if i >= count:
                raise ValueError("Extra source frames")
            frame, orig, code, pre = p6e._read_frame(
                base / key / "518", m, i, rgb, rate)
            cut = bool(frame["cut"])
            now = Source.make(rgb, pre)
            p4, clean, p6, digests4 = _p6_cache(
                p6_cache, i, p6_refs, frame["index"], frame, orig)
            e = edges(now, code)
            if cut:
                history.clear()
                prev = None
            mesh, mask, stats = renderer.render(
                now, code, e, orig, list(history)[:4], cut)
            p6e.check_image(mesh)
            if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
                    or mask.dtype != np.uint8 or np.any(mask > 1)
                    or not np.array_equal(
                        mask, np.any(mesh != orig, axis=2).astype('u1'))):
                raise ValueError("Unexpected mesh mask")
            stats = p6e.check_stats(stats)
            for stat in ("changed", "edges"):
                if stat not in stats:
                    raise ValueError(f"Missing mesh statistic {stat}")
                if not isinstance(stats[stat], int) or stats[stat] < 0:
                    raise ValueError(f"Invalid mesh statistic {stat}")
            if stats["changed"] != int(mask.sum()):
                raise ValueError("Mesh changed count does not match mask")
            if stats["edges"] != len(e["x"]):
                raise ValueError("Mesh edge count does not match input")
            if (cut or len(e["x"]) == 0) and (
                    not np.array_equal(mesh, orig) or np.any(mask)):
                raise ValueError("Mesh must leave original unchanged on cut or no edges")
            views = (orig, p4, clean, p6, mesh)
            e_compare = dict(e)
            e_compare["age"] = np.zeros(len(e["x"]), 'u1')
            metrics = compare(
                now, code, views, e_compare, mask, history, prev,
                names=NAMES)
            automated(now, code, views, e,
                      None if prev is None else
                      (history[0], prev[1], prev[0]), metrics)
            p6e._add_width_mae(metrics, now, code, views, e)
            p6e._add_texture(metrics, now, code, views, e)
            stripe_detail = p6e._add_stripes(metrics, views, code, e)
            row_metrics = metrics.rows()
            detail = _p6_detail(p6_refs.get((frame["index"], "p6")))
            for k, v in detail.items():
                stats_sum[k] = stats_sum.get(k, 0) + v
            for k, v in stats.items():
                field = f"mesh_{k}"
                detail[field] = v
                stats_sum[field] = stats_sum.get(field, 0) + v
            counts_detail = {f"n_{k}": int(v)
                             for k, v in metrics.count.items()}
            for metric in REQUIRED:
                counts_detail.setdefault(f"n_{metric}", 0)
            mask_sha, mask_px = _sha(mask), int(mask.sum())
            digests = digests4 + [_sha(mesh)]
            for j, name in enumerate(NAMES):
                row = dict(
                    index=frame["index"], variant=name,
                    source=frame["source"], input=frame["input"],
                    depth=frame["depth"], rgb=digests[j], mask=mask_sha,
                    mask_px=mask_px, cut=cut, **row_metrics[name],
                    **counts_detail, **stripe_detail[name], **detail)
                for metric in REQUIRED:
                    row.setdefault(metric, None)
                records.append(row)
            np.savez(cache / f"{i:03}.npz", mesh=mesh, mask=mask)
            scores.join(metrics)
            history.appendleft(now)
            prev = views, code, mask
            seen += 1
        if seen != count:
            raise ValueError("Incomplete source stream")
    finally:
        p6e.NAMES = old_names
    for metric in REQUIRED:
        scores.count.setdefault(metric, 0)
    results = scores.rows()
    for name in NAMES:
        for metric in REQUIRED:
            results[name].setdefault(metric, None)
    info = dict(
        start=int(m["start"]), frames=int(count), fps=m["fps"],
        context=m["context"], results=results,
        samples={k: int(v) for k, v in scores.count.items()},
        stats=stats_sum, scripts=_methods(),
        video=Path(m["video"]).name)
    reports.mkdir(parents=True, exist_ok=False)
    (reports / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n")
    csv_file(reports / "frames.csv", records)
    print(key, "verified", len(records), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("p6_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    for key in args.keys:
        evaluate(args.base, args.p6_run, args.out, key)


if __name__ == "__main__":
    main()
