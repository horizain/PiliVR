"""Peak-crop visual diagnostics for E4 518 background motion corrections."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_background_review as rv, da2_contour_eval as ev
from da2_slope_review import key_name, label, write_png

W, H, SW, SH = rv.W, rv.H, rv.SW, rv.SH
STEP, SCALE = 8, 192.0 / 65535.0
TITLES = ("E4 518 original", "position temporal", "motion temporal", "motion - base px (+/-1)")

def load_code(path, row):
    with np.load(path) as data:
        code = np.ascontiguousarray(data["code"])
    if code.shape != (H, 2 * W) or code.dtype != np.uint16:
        raise ValueError(f"Invalid code array: {path}")
    if ev.sbs.sha(code) != row.get("code"):
        raise ValueError(f"Code hash mismatch: {path}")
    return code

def select_peak(base_dir, motion_dir, base_meta, motion_meta):
    ys, xs = np.arange(0, H - SH + 1, STEP), np.arange(0, W - SW + 1, STEP)
    best = None
    for i, (rb, rm) in enumerate(zip(base_meta["frames"], motion_meta["frames"], strict=True)):
        base = load_code(base_dir / f"{i:03}.npz", rb)
        motion = load_code(motion_dir / f"{i:03}.npz", rm)
        diff = np.abs(motion.astype(np.int32) - base.astype(np.int32))
        combined = (diff[:, :W] + diff[:, W:]).astype(np.float32)
        integral = cv.integral(combined, sdepth=cv.CV_64F)
        sums = (integral[np.ix_(ys + SH, xs + SW)] - integral[np.ix_(ys, xs + SW)]
                - integral[np.ix_(ys + SH, xs)] + integral[np.ix_(ys, xs)])
        idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
        score = float(sums[idx]) * SCALE
        if best is None or score > best["score"]:
            y0, x0 = int(ys[idx[0]]), int(xs[idx[1]])
            peak = max(float(diff[y0:y0 + SH, x0:x0 + SW].max()),
                       float(diff[y0:y0 + SH, W + x0:W + x0 + SW].max())) * SCALE
            best = dict(frame=i, x0=x0, y0=y0, score=score, peak=peak)
    return best

def compose(key, frame, rect, best, rows):
    x0, y0, x1, y1 = rect
    image = np.full((rv.HEIGHT, rv.WIDTH, 3), rv.BG, "u1")
    label(image, f"{key.upper()}  /  source frame {frame:03d}  /  maximum total motion correction / diagnostic selection", rv.M, 30, .78, rv.TEXT)
    label(image, f"crop x {x0}-{x1}, y {y0}-{y1}  /  score {best['score']:.2f} px  /  peak {best['peak']:.2f} px  /  2x nearest  /  same crop both eyes", rv.M, 54, .50, rv.DIM)
    for j, title in enumerate(TITLES):
        label(image, title, rv.COL_X + j * (rv.CW + rv.GAP), 80, .58, rv.TEAL if j else rv.TEXT)
    for eye, side in enumerate(rv.SIDES):
        top = rv.HEADER + eye * (rv.CH + rv.ROW_GAP)
        label(image, side, rv.M, top + rv.CH // 2 + 5, .45, rv.TEAL)
        for j in range(4):
            x = rv.COL_X + j * (rv.CW + rv.GAP)
            image[top:top + rv.CH, x:x + rv.CW] = rows[eye][j]
    label(image, "heat = motion - base inverse sample horizontal shift  /  actual +/-1 px (4x scale)  /  0 black  /  warm positive  /  cool negative", rv.M, rv.HEIGHT - 14, .42, rv.DIM)
    bar = np.repeat(rv.heat(np.linspace(-4., 4., 160, dtype="f")[None, :]), 8, axis=0)
    bx, by = rv.WIDTH - rv.M - 160, rv.HEIGHT - 38
    image[by:by + 8, bx:bx + 160] = bar
    for dx, text in ((0, "-1 px"), (78, "0"), (128, "+1 px")):
        label(image, text, bx + dx, rv.HEIGHT - 14, .42, rv.DIM)
    return image

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "position", "motion", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    keys = [key_name(key) for key in args.keys]
    if len(set(keys)) != len(keys): raise ValueError("Duplicate key names")
    args.dest.mkdir(parents=True, exist_ok=True)
    roots = (args.base, args.position / "temporal", args.motion / "temporal")
    records = []
    for key in keys:
        base_dir, position_dir, motion_dir = [root / key / "518" for root in roots]
        base_meta, position_meta, motion_meta = [rv.manifest(root, key) for root in roots]
        n = rv.validate_pair(base_meta, position_meta, key)
        if rv.validate_pair(base_meta, motion_meta, key) != n or len(base_meta["frames"]) != n:
            raise ValueError(f"Unpaired manifests for {key}")
        best = select_peak(base_dir, motion_dir, base_meta, motion_meta)
        if best is None or best["score"] <= 0.0:
            print(key, "no motion correction; skipped", flush=True)
            continue
        i, x0, y0 = best["frame"], best["x0"], best["y0"]
        rect = (x0, y0, x0 + SW, y0 + SH)
        original, base_code, _ = ev.load(base_dir / f"{i:03}.npz", base_meta["frames"][i])
        position, _, _ = ev.load(position_dir / f"{i:03}.npz", position_meta["frames"][i])
        motion, motion_code, _ = ev.load(motion_dir / f"{i:03}.npz", motion_meta["frames"][i])
        rows = rv.tiles(original, position, motion, base_code, motion_code, rect)
        for eye in (0, 1):
            off = eye * W
            delta = rv.delta_px(base_code[y0:y0 + SH, off + x0:off + x0 + SW],
                                motion_code[y0:y0 + SH, off + x0:off + x0 + SW])
            rows[eye][3] = cv.resize(rv.heat(4. * delta), (rv.CW, rv.CH), interpolation=cv.INTER_NEAREST)
        frame = int(base_meta["frames"][i]["index"])
        write_png(args.dest / f"{key}-peak.png", compose(key, frame, rect, best, rows))
        records.append((key, frame, x0, y0, round(best["score"], 6), round(best["peak"], 6)))
        print(key, frame, f"{best['score']:.3f} px", flush=True)
    with (args.dest / "peaks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("key", "frame", "x0", "y0", "score_px", "peak_px"))
        writer.writerows(records)

if __name__ == "__main__":
    main()
