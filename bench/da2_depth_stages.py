"""Compare raw 518 depth, player pre-limiter surface and final SBS warp.

Frame-to-frame residuals are diagnostic changes against the previous frame,
not ground-truth temporal error. Only relative paths are written.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_layers
from da2_contour import manifest, sbs
from da2_contour_eval import (TRACKS, U, correspondences, crossings, csv_file,
                              load, parallax, rgb_edge, rgb_width, silhouette)

WIDTH = 518
STAGES = ("raw", "pre", "sbs")
TRACK_FIELDS = ("source_rgb", "left_rgb", "right_rgb")


def mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def weighted_mean(items):
    if not items:
        return None
    weight = sum(w for w, _ in items)
    return float(sum(w * v for w, v in items) / weight) if weight > 0 else None


def validate(infer, replay, spec):
    if (infer["width"] != WIDTH or replay["width"] != WIDTH
            or infer["start"] != replay["start"] or infer["fps"] != replay["fps"]
            or infer.get("model") != replay.get("model")
            or infer["video"] != replay["video"]):
        raise ValueError("Mismatched inference context, video or timeline")
    if len(infer["frames"]) != spec["count"]:
        raise ValueError("Mismatched inference context, video or timeline")
    if len(replay["frames"]) != spec["count"]:
        raise ValueError("Mismatched inference context, video or timeline")
    if (infer["context"] != sbs.E4_HASHES[WIDTH]
            or replay["context"] != infer["context"]):
        raise ValueError("Wrong E4 518 context")
    for i, (a, b) in enumerate(zip(infer["frames"], replay["frames"])):
        if (a["index"] != b["index"] or any(a[k] != b[k] for k in ("source", "input", "depth"))):
            raise ValueError(f"Mismatched source/input/depth on frame {i}")
        if not isinstance(b["cut"], bool):
            raise ValueError(f"Invalid cut flag on frame {i}")


def load_frame(infer, replay, base_dir, i):
    row = replay["frames"][i]
    h, w = sbs.TIERS[WIDTH], WIDTH
    small = np.fromfile(infer / f"{i:05}.raw", "u1")
    if small.size != h * w * 3 or sbs.sha(small) != row["input"]:
        raise ValueError(f"Mismatched E4 input frame {i}")
    data = (infer / f"qnn/Result_{i}/depth_map.raw").read_bytes()
    if len(data) != 4 * h * w or sbs.sha(data) != row["depth"]:
        raise ValueError(f"Mismatched E4 depth frame {i}")
    raw = np.frombuffer(data, "<f4")
    if not np.isfinite(raw).all():
        raise ValueError(f"Nonfinite E4 depth on frame {i}")
    capture = load(base_dir / f"{i:03}.npz", row)
    pixels, code, before = capture
    if (pixels.shape != (1080, 3840, 3) or pixels.dtype != np.uint8
            or code.shape != (1080, 3840) or code.dtype != np.uint16
            or before.shape != (h, w) or before.dtype != np.float32
            or not np.isfinite(before).all()):
        raise ValueError(f"Invalid capture dimensions or state on frame {i}")
    return raw.reshape(h, w), capture


def raw_profile(raw, edge):
    x, y, sign = edge
    h, w = raw.shape
    xx = ((x + sign * U + .5) * w / 1920 - .5).astype("f")
    yy = ((np.arange(y - 3, y + 4) + .5) * h / 1080 - .5).astype("f")
    mx, my = np.meshgrid(xx, yy)
    return cv.remap(raw, mx, my, cv.INTER_LINEAR).mean(0)


def raw_measure(raw, edge):
    lo, hi = np.percentile(raw, [5, 95])
    step = .05 * (hi - lo)
    if not np.isfinite(step) or step <= 0:
        return {}
    found = crossings(raw_profile(raw, edge), U, step)
    if found is None:
        return {}
    width, mid, amp = found
    return dict(raw_width=width, raw_offset=edge[2] * mid, raw_amp=amp)


def mark_row(frame, track, i, raw, capture, rgb):
    name = track["name"]
    preset = track["x"][i] if i < len(track["x"]) else None
    row = dict(frame=frame, track=name, preset_x=preset, x=None, y=track["y"],
               near=track["near"], edge_valid=False, common_valid=False)
    for key in TRACK_FIELDS:
        row[key] = None
    for stage in STAGES:
        for prop in ("width", "offset", "amp"):
            row[stage + "_" + prop] = None
    edge = rgb_edge(rgb, track, i)
    if edge is None:
        return row
    row.update(edge_valid=True, x=edge[0], source_rgb=rgb_width(rgb, *edge))
    row.update(raw_measure(raw, edge))
    result = silhouette(capture, edge)
    for key in ("pre_width", "pre_offset", "pre_amp", "sbs_width", "sbs_offset",
                "sbs_amp", "left_rgb", "right_rgb"):
        if key in result:
            row[key] = result[key]
    for key in list(row):
        if isinstance(row[key], float) and not np.isfinite(row[key]):
            row[key] = None
    row["common_valid"] = all(
        row[stage + "_" + prop] is not None
        for stage in STAGES for prop in ("width", "offset", "amp"))
    return row


def summarize_tracks(rows, spec, cuts):
    result = {}
    for track in spec["tracks"]:
        name = track["name"]
        items = sorted((r for r in rows if r["track"] == name), key=lambda r: r["frame"])
        valid = [r for r in items if r["common_valid"]]
        out = dict(marks=len(items), edge_valid=sum(bool(r["edge_valid"]) for r in items),
                   common_valid=len(valid), pairs=0)
        for stage in STAGES:
            out[stage + "_width_mean"] = mean(r[stage + "_width"] for r in valid)
            out[stage + "_abs_offset_mean"] = mean(abs(r[stage + "_offset"]) for r in valid)
        for key in TRACK_FIELDS:
            out[key + "_mean"] = mean(r[key] for r in valid)
        changes = {stage: [] for stage in STAGES}
        prev = None
        for row in valid:
            if (prev is not None and row["frame"] == prev["frame"] + 1
                    and not cuts.get(row["frame"], False)):
                for stage in STAGES:
                    changes[stage].append(abs(row[stage + "_offset"] - prev[stage + "_offset"]))
            prev = row
        out["pairs"] = len(changes["raw"])
        for stage in STAGES:
            out[stage + "_offset_change_mean"] = mean(changes[stage])
        result[name] = out
    return result


def sample_image(image, points):
    h, w = image.shape[:2]
    mx = ((points[:, 0].astype("f") + .5) * w / 1920 - .5).reshape(1, -1)
    my = ((points[:, 1].astype("f") + .5) * h / 1080 - .5).reshape(1, -1)
    return cv.remap(image, mx, my, cv.INTER_LINEAR).ravel()


def stage_values(raw, before, code, points):
    return dict(raw=sample_image(raw, points), pre=sample_image(before, points),
                sbs=parallax(code, points))


def robust_affine(prev, cur):
    """Trimmed LS map current->prev: prev ~= a*cur+b; translation fallback."""
    x = np.asarray(prev, "f8")
    y = np.asarray(cur, "f8")
    if x.size < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return 1., 0.

    def fallback(idx):
        return 1., float(np.median(x[idx] - y[idx]))

    def fit(idx):
        xi, yi = x[idx], y[idx]
        xm, ym = xi.mean(), yi.mean()
        var = ((yi - ym) ** 2).mean()
        if not np.isfinite(var) or var <= 1e-30:
            return None
        a = ((xi - xm) * (yi - ym)).mean() / var
        b = xm - a * ym
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
            return None
        return float(a), float(b)

    idx = np.arange(len(x))
    pair = fit(idx)
    if pair is None:
        return fallback(idx)
    for _ in range(2):
        a, b = pair
        residual = np.abs(x - (a * y + b))
        keep = residual <= np.percentile(residual, 90)
        if keep.sum() < 2:
            break
        updated = fit(keep)
        if updated is None:
            return fallback(idx)
        pair = updated
    return pair


def residual_values(prev, cur, affine, span):
    a, b = affine
    prev = np.asarray(prev, "f8")
    cur = np.asarray(cur, "f8")
    unaligned = np.abs(cur - prev) / span
    aligned = np.abs(prev - (a * cur + b)) / span
    return dict(unaligned_mean=float(unaligned.mean()),
                unaligned_p95=float(np.percentile(unaligned, 95)),
                aligned_mean=float(aligned.mean()),
                aligned_p95=float(np.percentile(aligned, 95)))


def residual_stats(prev, cur):
    prev = np.asarray(prev, "f8")
    cur = np.asarray(cur, "f8")
    if len(prev) < 2 or not (np.isfinite(prev).all() and np.isfinite(cur).all()):
        return None
    span = np.percentile(prev, 95) - np.percentile(prev, 5)
    if not np.isfinite(span) or span <= 0:
        return None
    return residual_values(prev, cur, robust_affine(prev, cur), span)


def stationary_mask(prev_pts, now_pts):
    prev_pts = np.asarray(prev_pts, "f8")
    now_pts = np.asarray(now_pts, "f8")
    return np.linalg.norm(now_pts - prev_pts, axis=1) < 1.


def pair_row(prev_index, index, prev_data, now_data, prev_pts, now_pts):
    row = dict(prev_frame=prev_index, frame=index, correspondences=len(prev_pts),
               support=0, stationary=0, status="")
    for stage in STAGES:
        row[stage + "_range"] = None
        for kind in ("unaligned_mean", "unaligned_p95", "aligned_mean", "aligned_p95"):
            row[stage + "_" + kind] = None
            row["stationary_" + stage + "_" + kind] = None
    if len(prev_pts) < 2:
        row["status"] = "low_support"
        return row
    prev_vals = stage_values(*prev_data, prev_pts)
    now_vals = stage_values(*now_data, now_pts)
    good = np.ones(len(prev_pts), bool)
    for stage in STAGES:
        good &= np.isfinite(prev_vals[stage]) & np.isfinite(now_vals[stage])
    row["support"] = int(good.sum())
    if row["support"] < 24:
        row["status"] = "low_support"
        return row
    spans = {}
    for stage in STAGES:
        values = prev_vals[stage][good]
        span = np.percentile(values, 95) - np.percentile(values, 5)
        spans[stage] = float(span)
        row[stage + "_range"] = float(span)
    if any(not np.isfinite(span) or span <= 0 for span in spans.values()):
        row["status"] = "flat"
        return row
    stat = stationary_mask(prev_pts, now_pts) & good
    row["stationary"] = int(stat.sum())
    for stage in STAGES:
        prev_stage = prev_vals[stage][good]
        now_stage = now_vals[stage][good]
        affine = robust_affine(prev_stage, now_stage)
        metrics = residual_values(prev_stage, now_stage, affine, spans[stage])
        row.update({stage + "_" + k: v for k, v in metrics.items()})
        if row["stationary"] >= 24:
            sub = residual_values(prev_vals[stage][stat], now_vals[stage][stat],
                                  affine, spans[stage])
            row.update({"stationary_" + stage + "_" + k: v for k, v in sub.items()})
    row["status"] = "ok"
    return row


def summarize_pairs(rows):
    used = [r for r in rows if r["status"] == "ok"]
    counts = dict(pairs=len(rows), used=len(used),
                  low_support=sum(r["status"] == "low_support" for r in rows),
                  flat=sum(r["status"] == "flat" for r in rows),
                  correspondences=sum(r["correspondences"] for r in rows),
                  support=sum(r["support"] for r in used),
                  stationary=sum(r["stationary"] for r in used))
    out = dict(counts=counts)
    for prefix, weight_key, sample in (("", "support", used),
                                       ("stationary_", "stationary", used)):
        for kind in ("unaligned_mean", "aligned_mean"):
            out[prefix + kind] = {}
            for stage in STAGES:
                key = prefix + stage + "_" + kind
                items = [(r[weight_key], r[key]) for r in sample
                         if r.get(key) is not None and r[weight_key] > 0]
                out[prefix + kind][stage] = weighted_mean(items)
    return out


def allowed_pair(frames, i):
    return i > 0 and not frames[i]["cut"]


def run(infer, base, out, keys):
    cv.setNumThreads(1)
    specs = json.loads(TRACKS.read_text())
    for key in keys:
        meta = manifest(infer / key, WIDTH)
        default = dict(start=meta["start"], count=len(meta["frames"]), tracks=[])
        spec = specs.get(key, default) if key in ("walk", "bike", "road") else default
        if any(len(t["x"]) != spec["count"] for t in spec["tracks"]):
            raise ValueError(f"Track length mismatch in {key}")
        base_dir = base / key / "518"
        replay = da2_layers.metadata(base_dir, spec)
        validate(meta, replay, spec)
        cuts = {r["index"]: bool(r["cut"]) for r in replay["frames"]}
        track_rows, pair_rows = [], []
        previous = None
        source = sbs.frames(Path(replay["video"]), replay["start"], len(replay["frames"]))
        seen = 0
        for i, (rgb, rate) in enumerate(source):
            if i >= len(replay["frames"]):
                raise ValueError(f"Unexpected source frame {i}")
            row = replay["frames"][i]
            if rate != replay["fps"] or sbs.sha(rgb) != row["source"]:
                raise ValueError(f"Mismatched source frame {i}")
            raw, capture = load_frame(infer / key, replay, base_dir, i)
            pixels, code, before = capture
            for track in spec["tracks"]:
                track_rows.append(mark_row(row["index"], track, i, raw, capture, rgb))
            gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
            if allowed_pair(replay["frames"], i):
                points = correspondences(previous[0], gray)
                pair_rows.append(pair_row(previous[1], row["index"],
                                          (previous[2], previous[3], previous[4]),
                                          (raw, before, code), points[0], points[1]))
            previous = (gray, row["index"], raw, before, code)
            seen += 1
        if seen != spec["count"]:
            raise ValueError(f"Mismatched source frame count {seen} != {spec['count']}")
        dest = out / key
        dest.mkdir(parents=True, exist_ok=True)
        track_summary = summarize_tracks(track_rows, spec, cuts) if spec["tracks"] else {}
        if spec["tracks"]:
            csv_file(dest / "tracks.csv", track_rows)
        csv_file(dest / "pairs.csv", pair_rows)
        info = {k: replay[k] for k in ("fps", "start", "stereo", "probe", "renderer")}
        if "ablation" in replay:
            info["ablation"] = replay["ablation"]
        info.update(context=replay["context"], model=replay["model"],
                    source_file=Path(replay["video"]).name,
                    graphs={str(WIDTH): {"context": replay["context"], "model": replay["model"]}},
                    script_sha256=sbs.sha(Path(__file__).read_bytes()),
                    tracks_sha256=sbs.sha(TRACKS.read_bytes()),
                    clip=key, frames=len(replay["frames"]),
                    frame_hashes=[{k: r[k] for k in
                                   ("source", "input", "depth", "before", "code", "rgb")}
                                  for r in replay["frames"]],
                    cut_pairs=sum(not allowed_pair(replay["frames"], i)
                                  for i in range(1, len(replay["frames"]))),
                    track_summary=track_summary, pair_summary=summarize_pairs(pair_rows),
                    note="Diagnostic frame-to-frame residuals, not ground-truth temporal error.")
        (dest / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(key, len(track_rows), "marks", len(pair_rows), "pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    run(args.infer, args.base, args.out, args.keys)


if __name__ == "__main__":
    main()
