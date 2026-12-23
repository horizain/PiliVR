"""Evaluate the independent P7 pilot against cached E4 518 and P4 mesh outputs."""
import argparse
from collections import deque
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

import da2_p6_eval as p6e
import da2_p6_roi as p6roi
from da2_contour_eval import csv_file
from da2_history import H, W, Source, edges, sbs
from da2_history_eval import Score, compare
from da2_history_review import CH, CW, SIZE, crop, movie
from da2_p3_eval import automated
from da2_p4mesh_review import film_5fps
from da2_p5_review import board, patch, write_png

NAMES = ("518", "mesh", "p7")
REQUIRED = p6e.REQUIRED
SCRIPT = Path(__file__).resolve()
TITLES = ("E4 518", "Mesh", "P7")
DETAIL_TITLES = ("E4 518", "Mesh", "P7", "|P7-518| *4")


def _sha(array):
    return p6e._sha(array)


def _file_sha(path):
    return sbs.sha(Path(path).read_bytes())


def _methods(renderer):
    methods = {SCRIPT.name: _file_sha(SCRIPT)}
    for name in ("da2_p7.py", "da2_p6_eval.py", "da2_p6_roi.py",
                 "da2_p4mesh_review.py", "da2_p5_review.py",
                 "da2_history.py", "da2_history_eval.py",
                 "da2_history_review.py", "da2_p3_eval.py",
                 "da2_p3_artifacts.py", "da2_contour_eval.py",
                 "da2_contour.py", "da2_layers.py", "da2_sbs.py"):
        path = SCRIPT.with_name(name)
        if path.exists():
            methods[name] = _file_sha(path)
    module = sys.modules.get(type(renderer).__module__)
    if module is not None and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve()
        methods[path.name] = _file_sha(path)
    return methods


def _mesh_report(mesh_run, key, m, count):
    folder = mesh_run / "reports" / key
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if (summary.get("start") != int(m["start"])
                or summary.get("frames") != int(count)
                or summary.get("fps") != m["fps"]
                or summary.get("context") != m["context"]):
            raise ValueError("Unpaired mesh report")
        if ("video" in summary and
                Path(summary["video"]).name != Path(m["video"]).name):
            raise ValueError("Unpaired mesh report video")
    refs = {}
    with (folder / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            try:
                pair = (int(row["index"]), row["variant"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Invalid mesh report row") from exc
            if pair in refs:
                raise ValueError("Duplicate mesh reported frame")
            refs[pair] = row
    for frame in m["frames"]:
        for name in ("518", "mesh"):
            ref = refs.get((frame["index"], name))
            if (ref is None or ref.get("source") != frame["source"]
                    or ref.get("input") != frame["input"]
                    or ref.get("depth") != frame["depth"]):
                raise ValueError("Unpaired mesh report frame")
    return refs


def _mesh_frame(mesh_run, key, i, refs, frame, orig):
    with np.load(mesh_run / "cache" / key / f"{i:03}.npz") as data:
        if "mesh" not in data.files:
            raise ValueError("Corrupt mesh cache")
        mesh = data["mesh"]
    p6e.check_image(mesh)
    orig_sha, mesh_sha = _sha(orig), _sha(mesh)
    for name, digest in (("518", orig_sha), ("mesh", mesh_sha)):
        ref = refs.get((frame["index"], name))
        if (ref is None or ref.get("source") != frame["source"]
                or ref.get("input") != frame["input"]
                or ref.get("depth") != frame["depth"]
                or ref.get("rgb") != digest):
            raise ValueError("Cached mesh replay mismatch")
    return mesh, orig_sha, mesh_sha


def _crop_spec(crops, key):
    if not isinstance(crops, dict) or key not in crops:
        raise ValueError(f"Missing crop specification for {key}")
    item = crops[key]
    x, y, eye = int(item["x"]), int(item["y"]), int(item["eye"])
    if eye not in (0, 1):
        raise ValueError(f"Invalid crop eye for {key}")
    if not (CW // 2 <= x <= W - CW // 2
            and CH // 2 <= y <= H - CH // 2):
        raise ValueError(f"{key}: crop center out of bounds")
    detail = item.get("detail")
    if detail is None:
        raise ValueError(f"{key}: missing detail preset")
    detail = [int(v) for v in detail]
    if len(detail) != 4 or detail[1] not in (0, 1):
        raise ValueError(f"{key}: invalid detail preset")
    _, de, dx, dy = detail
    if not (p6roi.DW // 2 <= dx <= W - p6roi.DW // 2
            and p6roi.DH // 2 <= dy <= H - p6roi.DH // 2):
        raise ValueError(f"{key}: detail center out of bounds")
    return x, y, eye, detail


def _roi_measure(views, area, frames):
    raw = {k: p6roi.detect(views[k]) for k in NAMES}
    reference = p6roi.near(raw["518"])
    extra = {k: raw[k] & ~reference for k in NAMES}
    step_counts = p6roi.steps(views, "518")
    rate = p6roi.rates(area, frames)
    out = {}
    for k in NAMES:
        diff = np.abs(views[k].astype("i2") - views["518"].astype("i2"))
        changed = diff.max(-1) > 0
        n_changed = int(changed.sum())
        counts = dict(raw=int(raw[k].sum()),
                      supported=int((raw[k] & reference).sum()),
                      extra=int(extra[k].sum()),
                      steps=step_counts[k])
        d = {}
        for name, value in counts.items():
            d[name] = value
            d[name + "_rate"] = rate(value)
        d["changed"] = n_changed
        d["changed_rate"] = rate(n_changed)
        d["delta"] = round(
            float(diff[changed].mean()) if n_changed else 0.0, 6)
        out[k] = d
    return out


def _roi_add(total, variants):
    for k, d in variants.items():
        t = total.setdefault(k, {})
        for name in ("raw", "supported", "extra", "steps", "changed"):
            t[name] = t.get(name, 0) + d[name]
        t["delta_sum"] = t.get("delta_sum", 0.0) + d["delta"] * d["changed"]


def _roi_finalize(total, area, frames):
    rate = p6roi.rates(area, frames)
    variants = {}
    for k in NAMES:
        t = total.get(k, {})
        d = {name: int(t.get(name, 0)) for name in
             ("raw", "supported", "extra", "steps", "changed")}
        for name in ("raw", "supported", "extra", "steps", "changed"):
            d[name + "_rate"] = rate(d[name])
        d["delta"] = (round(t.get("delta_sum", 0.0) / d["changed"], 6)
                      if d["changed"] else 0.0)
        variants[k] = d
    return dict(area=area, frames=frames, variants=variants)


def evaluate(base, mesh_run, out, key):
    cv.setNumThreads(1)
    from da2_p7 import Renderer

    base, mesh_run, out = Path(base), Path(mesh_run), Path(out)
    m = p6e._manifest(base, key)
    count = len(m["frames"])
    refs = _mesh_report(mesh_run, key, m, count)
    crops = json.loads((mesh_run / "crops.json").read_text())
    x, y, eye, detail = _crop_spec(crops, key)
    review = out / "review"
    review.mkdir(parents=True, exist_ok=True)
    renderer = Renderer()
    scores = Score(NAMES)
    stats_sum, roi_total, records = {}, {}, []
    history, prev = deque(maxlen=6), None
    detail_tiles = None
    seen = 0
    old_names, old_roi_names = p6e.NAMES, p6roi.NAMES
    p6e.NAMES = NAMES
    p6roi.NAMES = NAMES
    try:
        with ExitStack() as stack:
            compare_movie = stack.enter_context(
                movie(review / f"{key}-p7-compare.mp4", SIZE, 5, count))
            full_movie = stack.enter_context(
                movie(review / f"{key}-p7-sbs.mp4", (2 * W, H),
                      m["fps"], count))
            for i, (rgb, rate) in enumerate(
                    sbs.frames(m["video"], m["start"], count)):
                if i >= count:
                    raise ValueError("Extra source frames")
                frame, orig, code, pre = p6e._read_frame(
                    base / key / "518", m, i, rgb, rate)
                cut = bool(frame["cut"])
                now = Source.make(rgb, pre)
                mesh, orig_sha, mesh_sha = _mesh_frame(
                    mesh_run, key, i, refs, frame, orig)
                e = edges(now, code)
                if cut:
                    history.clear()
                    prev = None
                p7, mask, raw_stats = renderer.render(
                    now, code, e, orig, [], cut)
                if _sha(orig) != orig_sha:
                    raise ValueError("P7 renderer mutated 518 input")
                p6e.check_image(p7)
                if (not isinstance(mask, np.ndarray)
                        or mask.shape != (H, 2 * W)
                        or mask.dtype != np.uint8 or np.any(mask > 1)
                        or not np.array_equal(
                            mask, np.any(p7 != orig, axis=2).astype("u1"))):
                    raise ValueError("Unexpected P7 mask")
                stats = p6e.check_stats(raw_stats)
                for stat in ("edges", "changed"):
                    if stat not in stats:
                        raise ValueError(f"Missing P7 statistic {stat}")
                    if (not isinstance(stats[stat], int)
                            or isinstance(stats[stat], bool)
                            or stats[stat] < 0):
                        raise ValueError(f"Invalid P7 statistic {stat}")
                if stats["changed"] != int(mask.sum()):
                    raise ValueError("P7 changed count does not match mask")
                if stats["edges"] != len(e["x"]):
                    raise ValueError("P7 edge count does not match input")
                if (cut or len(e["x"]) == 0) and (
                        not np.array_equal(p7, orig) or np.any(mask)):
                    raise ValueError(
                        "P7 must leave 518 unchanged on cut or no edges")
                views = (orig, mesh, p7)
                e_compare = dict(e)
                e_compare["age"] = np.zeros(len(e["x"]), "u1")
                metrics = compare(
                    now, code, views, e_compare, mask, history, prev,
                    names=NAMES)
                automated(
                    now, code, views, e,
                    None if prev is None else
                    (history[0], prev[1], prev[0]), metrics)
                p6e._add_width_mae(metrics, now, code, views, e)
                p6e._add_texture(metrics, now, code, views, e)
                stripe_detail = p6e._add_stripes(metrics, views, code, e)
                idx = {name: v for name, v in zip(NAMES, views)}
                for side in (0, 1):
                    combined = {
                        name: p6roi.eye_crop(idx[name], x, y, side)
                        for name in NAMES}
                    _roi_add(roi_total,
                             _roi_measure(combined, CW * CH, 1))
                if frame["index"] == detail[0]:
                    _, de, dx, dy = detail
                    tiles = [patch(v, de, dx, dy).copy() for v in views]
                    diff = np.minimum(
                        cv.absdiff(tiles[2], tiles[0]).astype("u2") * 4,
                        255).astype("u1")
                    tiles.append(diff)
                    detail_tiles = (frame["index"], de, dx, dy, tiles)
                row_metrics = metrics.rows()
                detail_fields = {}
                for k, v in stats.items():
                    field = f"p7_{k}"
                    detail_fields[field] = v
                    stats_sum[field] = stats_sum.get(field, 0) + v
                counts_detail = {f"n_{k}": int(v)
                                 for k, v in metrics.count.items()}
                for metric in REQUIRED:
                    counts_detail.setdefault(f"n_{metric}", 0)
                mask_sha, mask_px = _sha(mask), int(mask.sum())
                p7_sha = _sha(p7)
                digests = (orig_sha, mesh_sha, p7_sha)
                for j, name in enumerate(NAMES):
                    row = dict(
                        index=frame["index"], variant=name,
                        source=frame["source"], input=frame["input"],
                        depth=frame["depth"], rgb=digests[j],
                        mask=mask_sha, mask_px=mask_px, cut=cut,
                        **row_metrics[name], **counts_detail,
                        **stripe_detail[name], **detail_fields)
                    for metric in REQUIRED:
                        row.setdefault(metric, None)
                    records.append(row)
                compare_movie(film_5fps(
                    [crop(view, x, y) for view in views],
                    TITLES, key, frame["index"], eye))
                full_movie(p7)
                scores.join(metrics)
                history.appendleft(now)
                prev = views, code, mask
                seen += 1
        if seen != count:
            raise ValueError("Incomplete source stream")
        if detail_tiles is None:
            raise ValueError(f"{key}: detail frame {detail[0]} not seen")
    finally:
        p6e.NAMES = old_names
        p6roi.NAMES = old_roi_names

    for metric in REQUIRED:
        scores.count.setdefault(metric, 0)
    results = scores.rows()
    for name in NAMES:
        for metric in REQUIRED:
            results[name].setdefault(metric, None)
    roi = _roi_finalize(roi_total, 2 * CW * CH, count)
    dframe, de, dx, dy, tiles = detail_tiles
    headline = (f"{key.upper()}   frame {dframe:03}    /    "
                f"{'left' if de == 0 else 'right'} eye   x {dx}  y {dy}")
    write_png(review / f"{key}-p7.png",
              board(DETAIL_TITLES, headline, tiles))
    info = dict(
        start=int(m["start"]), frames=int(count), fps=m["fps"],
        context=m["context"], results=results,
        samples={k: int(v) for k, v in scores.count.items()},
        stats=stats_sum, scripts=_methods(renderer),
        video=Path(m["video"]).name, roi=roi)
    reports = out / "reports" / key
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n")
    csv_file(reports / "frames.csv", records)
    print(key, "verified", len(records), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("mesh_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    for key in args.keys:
        evaluate(args.base, args.mesh_run, args.out, key)


if __name__ == "__main__":
    main()
