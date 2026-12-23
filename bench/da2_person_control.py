"""Offline person-marker and stationary-flow counterfactuals on cached 518 frames."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import cv2

import da2_background_motion as motion
import da2_contour_eval as ev
import da2_history
import da2_sbs as sbs
import da2_slope_review as sr

ARMS = ("A", "B", "C", "D")
U = np.arange(6, 33, dtype="f")
SCALE = 192.0 / 65535.0
CONTROL_FIELDS = ("key", "frame", "track", "marker_shift", "arm",
                  "spatial_samples", "motion_samples", "peak_abs_change_px")
SUMMARY_FIELDS = ("key", "arm", "total_marks", "touched_marks", "touched_samples",
                  "new_marks_vs_auto", "lost_marks_vs_auto")


def truth(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def number(value, what):
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {what}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"Invalid {what}: {value!r}")
    return out


def integer(value, what):
    out = number(value, what)
    if int(out) != out:
        raise ValueError(f"Invalid {what}: {value!r}")
    return int(out)


def load_tracks(path, frames):
    if not path.is_file():
        raise ValueError(f"Missing track file: {path}")
    known = {row["index"] for row in frames}
    out, seen = {}, set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Empty track CSV: {path}")
        for row in reader:
            if not truth(row.get("common_valid")):
                continue
            frame = integer(row.get("frame"), f"track frame in {path}")
            if frame not in known:
                raise ValueError(f"Track frame {frame} absent from manifest: {path}")
            track = (row.get("track") or "").strip()
            if not track:
                raise ValueError(f"Missing track name in {path}")
            near = (row.get("near") or "").strip().lower()
            if near not in ("left", "right"):
                raise ValueError(f"Invalid near side in {path}")
            x = number(row.get("x"), f"track x in {path}")
            y = integer(row.get("y"), f"track y in {path}")
            if not (0 <= y < da2_history.H):
                raise ValueError(f"Track y outside frame in {path}")
            item = (frame, track)
            if item in seen:
                raise ValueError(f"Duplicate track mark {item} in {path}")
            seen.add(item)
            out.setdefault(frame, []).append(
                dict(track=track, x=x, y=y, near=near,
                     s=-1 if near == "left" else 1))
    if not out:
        raise ValueError(f"No common_valid track marks in {path}")
    for marks in out.values():
        marks.sort(key=lambda mark: mark["track"])
    return out


def marked_edges(e, marks, depth):
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e.items()}
    x0 = np.asarray(e.get("x", ()), "f").ravel()
    y = np.asarray(e.get("y", ()), "i8").ravel()
    s = np.asarray(e.get("s", ()), "i8").ravel()
    near = np.asarray(e.get("near", ()), "f").ravel().copy()
    far = np.asarray(e.get("far", ()), "f").ravel().copy()
    shifts = {mark["track"]: None for mark in marks}
    centers = []
    if len(x0) and marks:
        dx = np.zeros(len(x0), "f")
        touched = np.zeros(len(x0), bool)
        for mark in marks:
            row = np.flatnonzero((s == mark["s"]) & (y == mark["y"]))
            if not len(row):
                continue
            ci = int(row[np.argmin(np.abs(x0[row] - mark["x"]))])
            if abs(float(x0[ci]) - mark["x"]) > 24.0:
                continue
            center = float(x0[ci])
            sel = ((s == mark["s"]) & (np.abs(y - mark["y"]) <= 4) &
                   (np.abs(x0 - center) <= 24.0))
            if np.any(touched[sel]):
                raise ValueError(f"Overlapping marks at {mark['track']}")
            shift = float(mark["x"] - center)
            dx[sel] += shift
            touched[sel] = True
            shifts[mark["track"]] = shift
            centers.append((ci, mark))
        if touched.any():
            x = x0 + dx
            for ci, mark in centers:
                assert np.isclose(float(x[ci]), mark["x"], atol=1e-3)
            idx = np.flatnonzero(touched)
            xi, yi, si = x[idx], y[idx], s[idx]
            cn = np.rint(xi + 20.0 * si).astype("i8")
            cf = np.rint(xi - 24.0 * si).astype("i8")
            if (np.any(cn < 0) or np.any(cn >= da2_history.W) or
                    np.any(cf < 0) or np.any(cf >= da2_history.W)):
                raise ValueError("Marked edge depth sample outside frame")
            dz = np.asarray(depth, "f")
            near[idx] = dz[yi, cn]
            far[idx] = dz[yi, cf]
            out["x"], out["near"], out["far"] = x, near, far
        else:
            out["x"] = x0
    else:
        out["x"] = x0
    return out, shifts


def probe_q(original, mark):
    s = mark["s"]
    u = float(mark["x"]) - s * U
    y = np.full(U.shape, mark["y"], dtype="i8")
    eye = int(s < 0)
    q = np.rint(da2_history.project(original, u, y, eye)).astype(int)
    q += eye * da2_history.W
    local = q - eye * da2_history.W
    if np.any(local < 0) or np.any(local >= da2_history.W):
        raise ValueError(f"Track probe outside eye for {mark['track']}")
    return q


def measure(original, spatial, temporal, y, q):
    o = original[y, q]
    sp = spatial[y, q]
    tm = temporal[y, q]
    sp_n = int(np.count_nonzero(sp != o))
    tm_n = int(np.count_nonzero(tm != o))
    if not len(q):
        return sp_n, tm_n, 0.0
    od = o.astype("f8")
    peak = float(np.abs(tm.astype("f8") - od).max()) * SCALE
    return sp_n, tm_n, peak


def stationary_flow(now_gray, now_depth, prev_gray, prev_depth, x, y, s, far, near):
    n = len(x)
    return (np.ones(n, bool), np.zeros(n, "f"),
            np.zeros(n, "f"), np.ones(n, "f"))


def process_key(base, motion_root, track_root, key):
    a = sr.manifest(base, key)
    b = sr.manifest(motion_root / "spatial", key)
    c = sr.manifest(motion_root / "temporal", key)
    n = sr.validate_pair(a, b, key)
    if sr.validate_pair(a, c, key) != n or len(a["frames"]) != n:
        raise ValueError(f"Unpaired motion manifests for {key}")
    if len({Path(m["video"]).resolve() for m in (a, b, c)}) != 1:
        raise ValueError(f"Different source videos for {key}")
    tracks = load_tracks(track_root / key / "tracks.csv", a["frames"])
    base_dir = base / key / "518"
    spatial_dir = motion_root / "spatial" / key / "518"
    temporal_dir = motion_root / "temporal" / key / "518"
    anchors = {arm: motion.Anchor() for arm in ARMS}
    original_flow = motion._edge_flow
    rows = []
    touched = {arm: set() for arm in ARMS}
    total = {arm: 0 for arm in ARMS}
    touched_samples = {arm: 0 for arm in ARMS}
    seen = 0
    for i, (rgb, rate) in enumerate(sbs.frames(Path(a["video"]), a["start"], n)):
        if i >= n:
            raise ValueError(f"Extra source frame {i} for {key}")
        ra, rb, rc = a["frames"][i], b["frames"][i], c["frames"][i]
        if rate != a["fps"] or sbs.sha(rgb) != ra["source"]:
            raise ValueError(f"Source frame mismatch for {key}:{i}")
        if not (isinstance(ra.get("before"), str)
                and ra["before"] == rb.get("before") == rc.get("before")):
            raise ValueError(f"Unpaired pre-limit hash for {key}:{i}")
        bp, bc, bb = ev.load(base_dir / f"{i:03}.npz", ra)
        sp, sc, sb = ev.load(spatial_dir / f"{i:03}.npz", rb)
        tp, tc, tb = ev.load(temporal_dir / f"{i:03}.npz", rc)
        sr.arrays((bp, bc, bb), key, i)
        sr.arrays((sp, sc, sb), key, i)
        sr.arrays((tp, tc, tb), key, i)
        if not (np.array_equal(bb, sb) and np.array_equal(bb, tb)):
            raise ValueError(f"Different pre-limit surface for {key}:{i}")
        now = da2_history.Source.make(rgb, bb)
        e = da2_history.edges(now, bc)
        marks = tracks.get(ra["index"], [])
        e_marked, shifts = marked_edges(e, marks, now.depth)
        index, cut = ra["index"], bool(ra["cut"])
        a_sp, a_tm, _ = anchors["A"].process(now, bc, e, index, cut=cut)
        if not (np.array_equal(a_sp, sc) and np.array_equal(a_tm, tc)):
            raise ValueError(f"Auto output differs from saved spatial/motion code: {key}:{index}")
        b_sp, b_tm, _ = anchors["B"].process(now, bc, e_marked, index, cut=cut)
        try:
            motion._edge_flow = stationary_flow
            c_sp, c_tm, _ = anchors["C"].process(now, bc, e, index, cut=cut)
            d_sp, d_tm, _ = anchors["D"].process(now, bc, e_marked, index, cut=cut)
        finally:
            motion._edge_flow = original_flow
        outputs = {"A": (a_sp, a_tm), "B": (b_sp, b_tm),
                   "C": (c_sp, c_tm), "D": (d_sp, d_tm)}
        for mark in marks:
            q = probe_q(bc, mark)
            mark_id = (index, mark["track"])
            for arm in ARMS:
                spatial_code, temporal_code = outputs[arm]
                sp_n, tm_n, peak = measure(
                    bc, spatial_code, temporal_code, mark["y"], q)
                shift = shifts.get(mark["track"]) if arm in ("B", "D") else None
                rows.append(dict(
                    key=key, frame=index, track=mark["track"],
                    marker_shift="" if shift is None else float(shift),
                    arm=arm, spatial_samples=sp_n, motion_samples=tm_n,
                    peak_abs_change_px=float(peak)))
                total[arm] += 1
                touched_samples[arm] += tm_n
                if tm_n:
                    touched[arm].add(mark_id)
        seen += 1
    if seen != n:
        raise ValueError(f"Expected {n} source frames for {key}, got {seen}")
    auto = touched["A"]
    summary = [dict(
        key=key, arm=arm, total_marks=total[arm],
        touched_marks=len(touched[arm]),
        touched_samples=touched_samples[arm],
        new_marks_vs_auto=len(touched[arm] - auto),
        lost_marks_vs_auto=len(auto - touched[arm])) for arm in ARMS]
    return rows, summary


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("trackroot", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    keys = [sr.key_name(key) for key in args.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate key names")
    rows, summary = [], []
    for key in keys:
        key_rows, key_summary = process_key(
            args.base, args.motion, args.trackroot, key)
        rows.extend(key_rows)
        summary.extend(key_summary)
    args.dest.mkdir(parents=True, exist_ok=True)
    write_csv(args.dest / "controls.csv", CONTROL_FIELDS, rows)
    write_csv(args.dest / "summary.csv", SUMMARY_FIELDS, summary)
    (args.dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for item in summary:
        print(item, flush=True)


if __name__ == "__main__":
    main()
