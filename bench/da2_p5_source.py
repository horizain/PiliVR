"""Supplemental source-width reference diagnosis for P5 renderer variants."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from da2_contour_eval import csv_file, sbs
from da2_history import clips
from da2_p3_eval import color_edges
from da2_p5_eval import NAMES, frames
BINS = ("narrow", "intermediate", "broad", "all")
P4, P5 = 2, 4

def blank():
    return dict(count=0, source=0., width={k: 0. for k in NAMES}, error={k: 0. for k in NAMES},
                narrower={k: 0 for k in NAMES}, diff=0)

def summarize(b):
    n = b["count"]
    arms = ({k: dict(wider_width=b["width"][k] / n, mae=b["error"][k] / n,
                     narrower_pct=100. * b["narrower"][k] / n) for k in NAMES} if n else
            {k: dict(wider_width=None, mae=None, narrower_pct=None) for k in NAMES})
    return dict(count=n, source_width=b["source"] / n if n else None, arms=arms,
                p5_p4_diff_pct=100. * b["diff"] / n if n else None)

def record(index, w, arms):
    masks = dict(narrow=w < 4, intermediate=(w >= 4) & (w < 10), broad=w >= 10,
                 all=np.ones(len(w), bool))
    row = dict(frame=index, n=len(w), n_narrow=int(masks["narrow"].sum()),
               n_intermediate=int(masks["intermediate"].sum()),
               n_broad=int(masks["broad"].sum()),
               **{f"{name}_{s}": None for name in NAMES for s in ("width", "mae", "narrower_pct")},
               source_width=None, p5_p4_diff_pct=None)
    if len(w):
        row["source_width"] = float(w.mean())
        for j, name in enumerate(NAMES):
            row[f"{name}_width"] = float(arms[j].mean())
            row[f"{name}_mae"] = float(np.abs(arms[j] - w).mean())
            row[f"{name}_narrower_pct"] = float(100. * (arms[j] < w - 2.).mean())
        row["p5_p4_diff_pct"] = float(100. * (np.abs(arms[P5] - arms[P4]) > .05).mean())
    return masks, row

def evaluate(root, work, out, key):
    if tuple(NAMES) != ("518", "history", "p4", "clean", "p5"):
        raise ValueError("Unexpected P5 variant order")
    meta = json.loads((root / "base" / key / "518" / "replay.json").read_text())
    source = sbs.frames(Path(meta["video"]), meta["start"], len(meta["frames"]))
    totals, records = {name: blank() for name in BINS}, []
    for i, r, views, _mask in frames(root, work, out, key):
        if i >= len(meta["frames"]):
            raise ValueError("Unexpected extra frame")
        row = meta["frames"][i]
        rgb, rate = next(source, (None, None))
        if (rate != meta["fps"] or sbs.sha(rgb) != r["source"]
                or row["source"] != r["source"] or row["index"] != r["index"]):
            raise ValueError("Source frame mismatch")
        if len(views) != len(NAMES) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Malformed P5 frame")
        with np.load(root / "check" / key / f"{i:03}.npz") as data:
            ey = data["edge_y"]
            if ey.ndim != 1 or any(data[k].shape != ey.shape for k in ("edge_x", "edge_s")):
                raise ValueError("Malformed edge samples")
            sel = ey % 6 == 0
            x, y, s = data["edge_x"][sel], ey[sel], data["edge_s"][sel]
        zero = np.broadcast_to(np.uint16(32768), (rgb.shape[0], 2 * rgb.shape[1]))
        with np.load(root / "base" / key / "518" / f"{i:03}.npz") as data:
            code = data["code"]
        if code.shape != zero.shape or sbs.sha(code) != row["code"]:
            raise ValueError("Code frame mismatch")
        now = SimpleNamespace(rgb=rgb)
        tiled = np.concatenate((rgb, rgb), axis=1)
        source_good, source_width, _ = color_edges(now, zero, (tiled,), x, y, s)
        arm_good, arm_width, _ = color_edges(now, code, views, x, y, s)
        paired = source_good & arm_good
        w, arms = source_width[0][paired], arm_width[:, paired]
        masks, item = record(r["index"], w, arms)
        records.append(item)
        for bin_name, mask in masks.items():
            b, n = totals[bin_name], int(mask.sum())
            b["count"] += n
            if not n:
                continue
            wb, ab = w[mask], arms[:, mask]
            b["source"] += float(wb.sum())
            for j, name in enumerate(NAMES):
                b["width"][name] += float(ab[j].sum())
                b["error"][name] += float(np.abs(ab[j] - wb).sum())
                b["narrower"][name] += int((ab[j] < wb - 2.).sum())
            b["diff"] += int((np.abs(ab[P5] - ab[P4]) > .05).sum())
    if len(records) != len(meta["frames"]):
        raise ValueError("Incomplete source frames")
    dest = out / "reports" / key
    dest.mkdir(parents=True, exist_ok=True)
    csv_file(dest / "source.csv", records)
    report = dict(clip=key, frames=len(records), script=sbs.sha(Path(__file__).read_bytes()),
                  bins={name: summarize(totals[name]) for name in BINS})
    (dest / "source.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(key, "source", len(records), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "work", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for clip in args.clips or clips():
        evaluate(args.root, args.work, args.out, clip)
