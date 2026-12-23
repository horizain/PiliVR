"""Offline person-track review: RGB pairs, 518 pre-limit depth and probe scores."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_contour_eval as ev
import da2_sbs as sbs
from da2_slope_review import arrays, key_name, label, manifest, write_png

W, H = 1920, 1080
CW, CH, SCALE = 168, 84, 2
PW, PH = CW * SCALE, CH * SCALE
M, GAP = 24, 14
HEADER, LABEL_H, ROW_GAP, FOOTER = 104, 24, 10, 58
STRIP_W, STRIP_LABEL = 290, 70
CELL, CELL_H, BAR_GAP = 8, 14, 4
X_PRIOR = M
X_CUR = X_PRIOR + PW + GAP
X_DEPTH = X_CUR + PW + GAP
X_STRIP = X_DEPTH + PW + GAP
WIDTH = X_STRIP + STRIP_W + M
ROW_H = LABEL_H + PH + ROW_GAP
HEIGHT = HEADER + 4 * ROW_H + FOOTER
TRACKS = {
    "walk": ("upper", "forearm", "wrist"),
    "bike": ("shoulder", "upper", "forearm", "hip"),
}
BG = (13, 21, 34)
TEXT = (236, 242, 248)
DIM = (167, 188, 208)
TEAL = (96, 220, 196)
EDGE = (90, 220, 255)
PREV = (255, 205, 80)
YLINE = (190, 200, 212)
SPAN = (255, 130, 70)
OTHER = (95, 110, 130)
EMPTY = (34, 46, 62)
S_COLORS = {"spatial": (64, 196, 150), "other": OTHER}
H_COLORS = {"visible": (64, 196, 150), "occluded": (240, 120, 70),
            "boundary": (240, 205, 80), "unknown": OTHER}
M_COLORS = {"edited": (170, 125, 235), "nonpositive": (235, 95, 110),
            "other": OTHER}


def read_probes(path):
    out = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        need = ("key", "track", "frame", "x", "prev_x", "y", "s",
                "distance", "s_stop", "h_status", "m_stop")
        if reader.fieldnames is None or any(n not in reader.fieldnames for n in need):
            raise ValueError(f"Missing probe columns: {path}")
        for row in reader:
            prev_x_text = row["prev_x"].strip()
            if not prev_x_text:
                continue
            key, track = row["key"].strip(), row["track"].strip()
            if not key or not track:
                raise ValueError("Empty probe key or track")
            frame, distance = int(row["frame"]), int(row["distance"])
            s = int(row["s"])
            if not 6 <= distance <= 32 or s not in (-1, 1):
                raise ValueError(f"Invalid distance or sign: {row}")
            x, prev_x, y = float(row["x"]), float(prev_x_text), float(row["y"])
            if not all(np.isfinite(v) for v in (x, prev_x, y)):
                raise ValueError(f"Nonfinite probe position: {row}")
            if not (0 <= x < W and 0 <= prev_x < W and 0 <= y < H):
                raise ValueError(f"Probe position out of frame: {row}")
            rec = out.setdefault((key, track, frame), dict(
                x=x, prev_x=prev_x, y=y, s=s, cells={}))
            if (rec["x"], rec["prev_x"], rec["y"], rec["s"]) != (x, prev_x, y, s):
                raise ValueError(f"Inconsistent probe geometry: {row}")
            if distance in rec["cells"]:
                raise ValueError(f"Duplicate probe distance: {row}")
            rec["cells"][distance] = (
                row["s_stop"].strip().lower(),
                row["h_status"].strip().lower(),
                row["m_stop"].strip().lower())
    return out


def pick_pairs(meta, frames):
    n = len(meta["frames"])
    valid = [i for i in range(1, n)
             if not meta["frames"][i].get("cut")
             and meta["frames"][i]["index"] in frames]
    if not valid:
        raise ValueError("No probe frames available")
    chosen = []
    for k in range(1, 5):
        target = int(np.clip(n * k // 5, 1, n - 1))
        pool = [i for i in valid if i not in chosen] or valid
        chosen.append(min(pool, key=lambda i: (abs(i - target), i)))
    return chosen


def source_frames(meta, key, wanted):
    rows = meta["frames"]
    got = {}
    seen = 0
    for i, (rgb, rate) in enumerate(sbs.frames(Path(meta["video"]), meta["start"], len(rows))):
        if (abs(rate - meta["fps"]) > 1e-6 or rgb.shape != (H, W, 3)
                or rgb.dtype != np.uint8 or sbs.sha(rgb) != rows[i]["source"]):
            raise ValueError(f"Source mismatch on {key} frame {i}")
        if i in wanted:
            got[i] = rgb
        seen += 1
    if seen != len(rows) or any(i not in got for i in wanted):
        raise ValueError(f"Incomplete source for {key}")
    return got


def crop_box(cx, cy):
    x0 = int(np.clip(round(cx - CW / 2), 0, W - CW))
    y0 = int(np.clip(round(cy - CH / 2), 0, H - CH))
    return x0, y0


def depth_crop(before, x0, y0):
    h, w = before.shape
    xs = ((np.arange(x0, x0 + CW, dtype="f") + .5) * w / W - .5).astype("f")
    ys = ((np.arange(y0, y0 + CH, dtype="f") + .5) * h / H - .5).astype("f")
    return cv.remap(before.astype("f"), *np.meshgrid(xs, ys), cv.INTER_LINEAR)


def depth_image(pre, lo, hi):
    gray = (np.clip((pre - lo) / (hi - lo), 0, 1) * 255 + .5).astype("u1")
    gray = cv.resize(gray, (PW, PH), interpolation=cv.INTER_NEAREST)
    return cv.cvtColor(gray, cv.COLOR_GRAY2RGB)


def vline(im, x, color, dotted=False):
    x = int(np.clip(round(x), 0, PW - 1))
    if dotted:
        for y in range(0, PH, 8):
            cv.line(im, (x, y), (x, min(y + 4, PH - 1)), color, 1, cv.LINE_AA)
    else:
        cv.line(im, (x, 0), (x, PH - 1), color, 1, cv.LINE_AA)


def hline(im, y, x0, x1, color, thickness=1):
    y = int(np.clip(round(y), 0, PH - 1))
    a, b = sorted((int(np.clip(round(x0), 0, PW - 1)),
                   int(np.clip(round(x1), 0, PW - 1))))
    cv.line(im, (a, y), (b, y), color, thickness, cv.LINE_AA)


def tick(im, x, y, color):
    x = int(np.clip(round(x), 0, PW - 1))
    y = int(np.clip(round(y), 0, PH - 1))
    cv.line(im, (x, max(0, y - 5)), (x, min(PH - 1, y + 5)), color, 1, cv.LINE_AA)


def marks(im, x0, y0, x, prev_x, y, s, current):
    py = (y - y0) * SCALE
    hline(im, py, 0, PW - 1, YLINE)
    if current:
        a, b = (x - s * 6 - x0) * SCALE, (x - s * 32 - x0) * SCALE
        hline(im, py, a, b, SPAN, 2)
        tick(im, a, py, SPAN)
        tick(im, b, py, SPAN)
        vline(im, (prev_x - x0) * SCALE, PREV, dotted=True)
        vline(im, (x - x0) * SCALE, EDGE)
    else:
        vline(im, (prev_x - x0) * SCALE, EDGE)


def draw_strip(im, rec, x, y):
    cells = rec["cells"]
    bars = (
        ("s_stop", 0, lambda v: S_COLORS["spatial"] if v == "spatial" else OTHER),
        ("h_status", 1, lambda v: H_COLORS.get(v, OTHER)),
        ("m_stop", 2, lambda v: M_COLORS.get(v, OTHER)),
    )
    for b, (name, index, color) in enumerate(bars):
        by = y + b * (CELL_H + BAR_GAP)
        label(im, name, x, by + CELL_H - 2, .34, DIM)
        for j, distance in enumerate(range(6, 33)):
            status = cells.get(distance)
            fill = EMPTY if status is None else color(status[index])
            cx = x + STRIP_LABEL + j * CELL
            cv.rectangle(im, (cx, by), (cx + CELL - 2, by + CELL_H - 1), fill, -1)
    ty = y + 3 * CELL_H + 2 * BAR_GAP + 11
    label(im, "6", x + STRIP_LABEL, ty, .28, DIM)
    label(im, "32", x + STRIP_LABEL + 27 * CELL - 14, ty, .28, DIM)


def legend(im, x, y, items):
    for color, text in items:
        cv.rectangle(im, (x, y - 9), (x + 9, y), color, -1)
        x += 13
        label(im, text, x, y, .36, DIM)
        x += cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .36, 1)[0][0] + 14


def render(key, track, pairs, lo, hi):
    im = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    label(im, f"{key.upper()} / {track.upper()} / PERSON EDGE REVIEW", M, 27, .62, TEXT)
    label(im, "4 uniform pairs at 1/5..4/5 (cuts/first excluded) / fixed 168x84 crop at 2x / marks: edge x, dotted prev edge, line y, bg span 6..32",
          M, 50, .38, DIM)
    label(im, f"depth: current 518 pre-limit gray, near=bright, shared local range {lo:.3f}..{hi:.3f}",
          M, 70, .38, DIM)
    label(im, "PRIOR RGB", X_PRIOR, HEADER - 9, .46, TEXT)
    label(im, "CURRENT RGB", X_CUR, HEADER - 9, .46, TEXT)
    label(im, "518 PRE-LIMIT GRAY", X_DEPTH, HEADER - 9, .46, TEAL)
    label(im, "SCORE STRIP  d=6..32", X_STRIP, HEADER - 9, .46, TEAL)
    for r, p in enumerate(pairs):
        top = HEADER + r * ROW_H
        py = top + LABEL_H
        rec = p["rec"]
        label(im, f"PAIR {r + 1}  frames {p['prev_abs']:03d}->{p['cur_abs']:03d}  x {rec['prev_x']:.1f}->{rec['x']:.1f}  y {rec['y']:g}  s {rec['s']:+d}  crop x {p['x0']}-{p['x0'] + CW} y {p['y0']}-{p['y0'] + CH}",
              M, top + 17, .42, TEXT)
        prior = cv.resize(p["rgb_prev"][p["y0"]:p["y0"] + CH, p["x0"]:p["x0"] + CW],
                          (PW, PH), interpolation=cv.INTER_NEAREST)
        cur = cv.resize(p["rgb_cur"][p["y0"]:p["y0"] + CH, p["x0"]:p["x0"] + CW],
                        (PW, PH), interpolation=cv.INTER_NEAREST)
        marks(prior, p["x0"], p["y0"], rec["x"], rec["prev_x"], rec["y"], rec["s"], False)
        marks(cur, p["x0"], p["y0"], rec["x"], rec["prev_x"], rec["y"], rec["s"], True)
        im[py:py + PH, X_PRIOR:X_PRIOR + PW] = prior
        im[py:py + PH, X_CUR:X_CUR + PW] = cur
        im[py:py + PH, X_DEPTH:X_DEPTH + PW] = depth_image(p["pre"], lo, hi)
        draw_strip(im, rec, X_STRIP, py + (PH - (3 * CELL_H + 2 * BAR_GAP)) // 2)
    cv.line(im, (M, HEIGHT - FOOTER + 3), (WIDTH - M, HEIGHT - FOOTER + 3), (40, 56, 76), 1, cv.LINE_AA)
    legend(im, M, HEIGHT - 34, [
        (S_COLORS["spatial"], "s_stop spatial"), (OTHER, "s_stop other"),
        (H_COLORS["visible"], "h_status visible"),
        (H_COLORS["occluded"], "h_status occluded"),
        (H_COLORS["boundary"], "h_status boundary"),
        (OTHER, "h_status unknown/other"),
    ])
    legend(im, M, HEIGHT - 12, [
        (M_COLORS["edited"], "m_stop edited"),
        (M_COLORS["nonpositive"], "m_stop nonpositive"),
        (M_COLORS["other"], "m_stop other"),
        (EDGE, "edge x"), (PREV, "prev edge dotted"),
        (YLINE, "line y"), (SPAN, "bg 6..32"), (EMPTY, "no probe"),
    ])
    return im


def review_track(base, key, track, meta, probes, dest):
    frame_map = {frame: rec for (k, t, frame), rec in probes.items()
                 if k == key and t == track}
    if not frame_map:
        raise ValueError(f"No probes for {key}/{track}")
    chosen = pick_pairs(meta, set(frame_map))
    wanted = {i for current in chosen for i in (current - 1, current)}
    rgb = source_frames(meta, key, wanted)
    pairs = []
    for i in chosen:
        rec = frame_map[meta["frames"][i]["index"]]
        x0, y0 = crop_box((rec["x"] + rec["prev_x"]) / 2, rec["y"])
        data = ev.load(base / key / "518" / f"{i:03}.npz", meta["frames"][i])
        arrays(data, key, i)
        pairs.append(dict(
            cur_abs=meta["frames"][i]["index"],
            prev_abs=meta["frames"][i - 1]["index"],
            rec=rec, x0=x0, y0=y0,
            rgb_prev=rgb[i - 1], rgb_cur=rgb[i],
            pre=depth_crop(data[2], x0, y0)))
    all_pre = np.concatenate([p["pre"].ravel() for p in pairs])
    lo, hi = (float(v) for v in np.percentile(all_pre, [1, 99]))
    if hi - lo < 1e-5:
        mid = float(all_pre.mean())
        lo, hi = mid - 5e-4, mid + 5e-4
    path = dest / f"{key}-{track}.png"
    write_png(path, render(key, track, pairs, lo, hi))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(2)
    probes = read_probes(args.probes)
    keys = [key_name(k) for k in args.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate key names")
    args.dest.mkdir(parents=True, exist_ok=True)
    for key in keys:
        meta = manifest(args.base, key)
        tracks = TRACKS.get(key)
        if tracks is None:
            tracks = tuple(sorted({t for (k, t, _) in probes if k == key}))
        if not tracks:
            raise ValueError(f"No tracks for {key}")
        for track in tracks:
            path = review_track(args.base, key, key_name(track), meta, probes, args.dest)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
