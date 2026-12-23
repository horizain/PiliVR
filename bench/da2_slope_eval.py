"""Paired offline evaluation of the stock E4 limiter vs the centered limiter, both bounded."""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_p6_eval as p6e
from da2_contour_eval import csv_file, load, parallax
from da2_history import H, W, Source, edges, project, sbs
from da2_history_eval import Score, compare
from da2_p3_eval import automated

NAMES = ("518", "slope")
REQUIRED = ("stretch_px", "texture_mae", "width_mae", "rgb_jump",
            "edge_disparity", "static_delta", "trail_pct",
            "false_color_pct", "stripe_rate", "stripe_run",
            "new_seam_pct", "visible_mae", "rgb_width")
PAIRED = ("index", "source", "input", "depth", "before", "shift", "conv", "cut")
META_INT = ("visible_pairs", "fold_pairs", "inner_fold_pairs", "extreme_pairs",
            "strain_over_10pct", "nonlocal_rgb")
META_FLOAT = ("span_px", "min_dx", "max_dx", "peak_strain")
# Interior source grid, safely inside the maximum 96 px per-eye search.
GRID_X = np.arange(112, 1817, 8, dtype="f")
GRID_Y = np.arange(8, 1073, 8, dtype="f")
_GX, _GY = np.meshgrid(GRID_X, GRID_Y)
POINTS = np.stack([_GX.ravel(), _GY.ravel()], axis=1)
SCRIPT = Path(__file__).resolve()


def _sha_file(path):
    return sbs.sha(Path(path).read_bytes())


def _number(value, name, integer=False):
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}")
    if integer:
        if not isinstance(value, (int, np.integer)) or int(value) < 0:
            raise ValueError(f"Invalid {name}")
        return int(value)
    if (not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value))):
        raise ValueError(f"Invalid {name}")
    return float(value)


def _replay(root, key):
    folder = Path(root) / key / "518"
    path = folder / "replay.json"
    data = json.loads(path.read_text())
    frames, start = data.get("frames"), data.get("start")
    if (not isinstance(start, int) or isinstance(start, bool) or start < 0
            or not isinstance(frames, list) or not frames):
        raise ValueError(f"Invalid replay manifest at {path}")
    if (data.get("width") != 518 or data.get("context") != sbs.E4_HASHES[518]):
        raise ValueError(f"Expected E4 518 manifest at {path}")
    fps = data.get("fps")
    if (not isinstance(fps, (int, float)) or isinstance(fps, bool)
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid replay fps at {path}")
    if not isinstance(data.get("video"), str) or not data["video"]:
        raise ValueError(f"Invalid replay video at {path}")
    for i, row in enumerate(frames):
        if not isinstance(row, dict) or row.get("index") != start + i:
            raise ValueError(f"Unordered replay frame in {path}:{i}")
        for name in ("source", "input", "depth", "before", "rgb", "code"):
            if name not in row:
                raise ValueError(f"Missing {name} hash in {path}:{i}")
        for name in META_INT:
            _number(row.get(name), f"{name} at {path}:{i}", integer=True)
        for name in META_FLOAT:
            _number(row.get(name), f"{name} at {path}:{i}")
        _number(row.get("shift"), f"shift at {path}:{i}")
        _number(row.get("conv"), f"conv at {path}:{i}")
        if not isinstance(row.get("cut"), bool):
            raise ValueError(f"Invalid cut flag in {path}:{i}")
    return folder, data, _sha_file(path)


def _check_pair(base, cand, key):
    bfolder, bmeta, bsha = _replay(base, key)
    cfolder, cmeta, csha = _replay(cand, key)
    bkeys, ckeys = set(bmeta) - {"frames"}, set(cmeta) - {"frames"}
    if bkeys - ckeys:
        raise ValueError(f"{key}: candidate metadata is missing {sorted(bkeys - ckeys)}")
    extra = ckeys - bkeys
    if extra - {"slope"}:
        raise ValueError(f"{key}: unexpected candidate metadata {sorted(extra)}")
    for name in bkeys:
        if name == "variant" and bmeta[name] != cmeta[name]:
            if not (bmeta[name] == "518" and cmeta[name] == "slope"):
                raise ValueError(f"{key}: mismatched variant metadata")
        elif bmeta[name] != cmeta[name]:
            raise ValueError(f"{key}: mismatched metadata field {name}")
    if len(bmeta["frames"]) != len(cmeta["frames"]):
        raise ValueError(f"{key}: frame count mismatch")
    for i, (rb, rc) in enumerate(zip(bmeta["frames"], cmeta["frames"], strict=True)):
        for name in PAIRED:
            if rb[name] != rc[name]:
                raise ValueError(f"{key}:{i} paired input mismatch on {name}")
    info = dict(
        frames=len(bmeta["frames"]), start=int(bmeta["start"]), fps=bmeta["fps"],
        video=Path(bmeta["video"]).name, context=bmeta["context"],
        replay_sha={NAMES[0]: bsha, NAMES[1]: csha},
        variant={NAMES[0]: bmeta.get("variant"), NAMES[1]: cmeta.get("variant")},
        extra_metadata={k: cmeta[k] for k in sorted(extra)})
    return bfolder, cfolder, bmeta, cmeta, info


def _probe_mask(code, e):
    mask = np.zeros((H, 2 * W), "u1")
    rows = np.arange(-p6e.RADIUS, p6e.RADIUS + 1)
    for eye in (0, 1):
        q = np.rint(project(code, e["x"], e["y"], eye)).astype(int)
        cols = np.clip(q[:, None] + rows + eye * W,
                       eye * W, (eye + 1) * W - 1)
        yy = np.broadcast_to(e["y"][:, None], cols.shape)
        keep = (yy > 0) & (yy < H - 1)
        mask[yy[keep], cols[keep]] = 1
    return mask


def _read_capture(folder, row, i):
    pixels, code, pre = load(folder / f"{i:03}.npz", row)
    p6e.check_image(pixels)
    if (not isinstance(code, np.ndarray) or code.shape != (H, 2 * W)
            or code.dtype != np.uint16):
        raise ValueError(f"Unexpected code map in {folder} frame {i}")
    if (not isinstance(pre, np.ndarray) or pre.shape != (294, 518)
            or not np.isfinite(pre).all()):
        raise ValueError(f"Unexpected pre-limit surface in {folder} frame {i}")
    return pixels, code, pre


def _stereo(code, row):
    disparity = parallax(code, POINTS)
    if not np.isfinite(disparity).all():
        raise ValueError("Non-finite full-frame parallax")
    p5, p95 = np.percentile(disparity, [5, 95])
    visible = _number(row["visible_pairs"], "visible_pairs", integer=True)
    folds = _number(row["fold_pairs"], "fold_pairs", integer=True)
    inner = _number(row["inner_fold_pairs"], "inner_fold_pairs", integer=True)
    extreme = _number(row["extreme_pairs"], "extreme_pairs", integer=True)
    strain = _number(row["strain_over_10pct"], "strain_over_10pct", integer=True)
    values = dict(
        parallax_n=int(disparity.size),
        parallax_p05_px=float(p5), parallax_p95_px=float(p95),
        parallax_p95_p05_px=float(p95 - p5),
        parallax_abs_mean_px=float(np.abs(disparity).mean()),
        parallax_mean_px=float(disparity.mean()),
        parallax_min_px=float(disparity.min()),
        parallax_max_px=float(disparity.max()),
        span_px=_number(row["span_px"], "span_px"),
        min_dx=_number(row["min_dx"], "min_dx"),
        max_dx=_number(row["max_dx"], "max_dx"),
        peak_strain=_number(row["peak_strain"], "peak_strain"),
        visible_pairs=visible, fold_pairs=folds,
        inner_fold_pairs=inner, extreme_pairs=extreme,
        strain_over_10pct=strain,
        nonlocal_rgb=_number(row["nonlocal_rgb"], "nonlocal_rgb", integer=True),
        visible_frac=visible / float(H * 2 * (W - 1)),
        fold_frac=(folds / visible) if visible else None,
        inner_fold_frac=(inner / visible) if visible else None,
        extreme_frac=(extreme / visible) if visible else None,
        strain_frac=strain / float(H * 2 * W))
    return values


def _summarize_stereo(rows):
    if not rows:
        return dict(frames=0)
    out = dict(frames=len(rows))
    continuous = ("parallax_p95_p05_px", "parallax_abs_mean_px",
                  "parallax_p05_px", "parallax_p95_px", "span_px",
                  "min_dx", "max_dx", "peak_strain", "visible_frac",
                  "fold_frac", "inner_fold_frac", "extreme_frac", "strain_frac")
    for name in continuous:
        vals = [r[name] for r in rows if r.get(name) is not None]
        if vals:
            out[name + "_mean"] = float(np.mean(vals))
            out[name + "_median"] = float(np.median(vals))
        else:
            out[name + "_mean"] = None
            out[name + "_median"] = None
    out["min_dx_min"] = float(min(r["min_dx"] for r in rows))
    out["max_dx_max"] = float(max(r["max_dx"] for r in rows))
    out["peak_strain_max"] = float(max(r["peak_strain"] for r in rows))
    for name in META_INT:
        out[name] = int(sum(r[name] for r in rows))
    n = len(rows)
    out["visible_pairs_pct"] = 100.0 * out["visible_pairs"] / (H * 2 * (W - 1) * n)
    vis = out["visible_pairs"]
    out["fold_pct_of_visible"] = (100.0 * out["fold_pairs"] / vis) if vis else None
    out["inner_fold_pct_of_visible"] = (
        100.0 * out["inner_fold_pairs"] / vis) if vis else None
    out["extreme_pct_of_visible"] = (
        100.0 * out["extreme_pairs"] / vis) if vis else None
    out["strain_over_10pct_pct_of_pixels"] = (
        100.0 * out["strain_over_10pct"] / (H * 2 * W * n))
    return out


def _finish_results(score, stereo_rows):
    results = score.rows()
    samples = {k: int(v) for k, v in score.count.items()}
    for metric in REQUIRED:
        samples.setdefault(metric, 0)
        for name in NAMES:
            results[name].setdefault(metric, None)
    for name in NAMES:
        for metric in list(samples):
            results[name].setdefault(metric, None)
    caveats = []
    empty = [m for m in REQUIRED if samples.get(m, 0) == 0]
    if empty:
        caveats.append("zero-sample metrics: " + ", ".join(empty))
    caveats.append(
        "samples are shared equally by both arms; temporal metrics skip "
        "initial/cut frames; stripe/new-seam proxies use fixed paired probe "
        "bands and seam counts are taken at those probe bands")
    return dict(
        results=results, samples=samples, sample_counts_equal=True,
        stereo={name: _summarize_stereo(stereo_rows[name]) for name in NAMES},
        caveats=caveats)


def evaluate(base, cand, key):
    base, cand = Path(base), Path(cand)
    bfolder, cfolder, bmeta, cmeta, info = _check_pair(base, cand, key)
    count = len(bmeta["frames"])
    score = Score(NAMES)
    stereo_rows = {name: [] for name in NAMES}
    records = []
    history, prev = deque(maxlen=6), None
    old_names = p6e.NAMES
    p6e.NAMES = NAMES
    try:
        source = sbs.frames(Path(bmeta["video"]), bmeta["start"], count)
        for i in range(count):
            try:
                rgb, rate = next(source)
            except StopIteration as exc:
                raise ValueError(f"{key}: incomplete source stream") from exc
            rb, rc = bmeta["frames"][i], cmeta["frames"][i]
            if (rate != bmeta["fps"] or sbs.sha(rgb) != rb["source"]
                    or rc["source"] != rb["source"]):
                raise ValueError(f"{key}:{i} source frame mismatch")
            bpix, bcode, bpre = _read_capture(bfolder, rb, i)
            cpix, ccode, cpre = _read_capture(cfolder, rc, i)
            if not np.array_equal(bpre, cpre):
                raise ValueError(f"{key}:{i} paired pre-limit surface differs")
            now = Source.make(rgb, bpre)
            cut = bool(rb["cut"])
            if cut:
                history.clear()
                prev = None
            e = edges(now, bcode)
            views = (bpix, cpix)
            mask = _probe_mask(bcode, e)
            e_compare = dict(e)
            e_compare["age"] = np.zeros(len(e["x"]), "u1")
            metrics = compare(now, bcode, views, e_compare, mask,
                              history, prev, names=NAMES)
            automated(now, bcode, views, e,
                      None if prev is None else
                      (history[0], prev[1], prev[0]), metrics)
            p6e._add_width_mae(metrics, now, bcode, views, e)
            p6e._add_texture(metrics, now, bcode, views, e)
            stripe_detail = p6e._add_stripes(metrics, views, bcode, e)
            row_metrics = metrics.rows()
            stereo = {NAMES[0]: _stereo(bcode, rb),
                      NAMES[1]: _stereo(ccode, rc)}
            for name in NAMES:
                stereo_rows[name].append(stereo[name])
                records.append(dict(
                    key=key, frame=rb["index"], variant=name, cut=cut,
                    shift=rb["shift"], conv=rb["conv"],
                    **row_metrics[name],
                    **{f"n_{k}": int(v) for k, v in metrics.count.items()},
                    **stripe_detail[name], **stereo[name]))
            score.join(metrics)
            history.appendleft(now)
            prev = views, bcode, mask
    finally:
        p6e.NAMES = old_names
    report = _finish_results(score, stereo_rows)
    report.update(
        frames=count, start=int(bmeta["start"]), fps=bmeta["fps"],
        video=info["video"], replay_sha=info["replay_sha"],
        variant=info["variant"], extra_metadata=info["extra_metadata"],
        verified=dict(frames=count, paired_inputs=count,
                      captures=2 * count, source_hashes=count,
                      paired_fields=list(PAIRED)))
    return report, records, score, stereo_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("cand", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(2)
    per_key, records = {}, []
    pooled_score, pooled_stereo = Score(NAMES), {name: [] for name in NAMES}
    for key in args.keys:
        report, rows, score, stereo = evaluate(
            args.base, args.cand, key)
        per_key[key] = report
        records.extend(rows)
        pooled_score.join(score)
        for name in NAMES:
            pooled_stereo[name].extend(stereo[name])
    pooled = _finish_results(pooled_score, pooled_stereo)
    pooled.update(frames=sum(v["frames"] for v in per_key.values()),
                  keys=list(args.keys))
    summary = dict(
        script=_sha_file(SCRIPT), arms=list(NAMES), keys=list(args.keys),
        grid=dict(step=8, x=[float(GRID_X[0]), float(GRID_X[-1])],
                  y=[float(GRID_Y[0]), float(GRID_Y[-1])],
                  points=int(len(POINTS))),
        per_key=per_key, pooled=pooled)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    csv_file(args.out / "frames.csv", records)
    print("verified", len(args.keys), "keys", pooled["frames"], "frames",
          flush=True)


if __name__ == "__main__":
    main()
