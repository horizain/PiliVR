"""Known-background motion-blur control for P5 on a moving synthetic slab."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import H, W, Source, clips, edges, sbs
from da2_history_control import DISP, HALF
from da2_p4 import Renderer as P4Renderer
from da2_p5 import Renderer as P5Renderer

EXPOSURES = (0, 8, 16)
VARIANTS = ("518", "p4", "clean", "p5")
FRAMES = 10
BAND = 40
STEP = -16
NEAR_SHIFT = DISP * .5
FG = np.array([202, 52, 41], "f")
YS = np.arange(16, H - 16)
SCRIPT = Path(__file__)
METRICS = ("mae", "mixed_mae", "halo_mae", "fg_mae", "time_mae")


def alpha_at(x, left, right, exposure):
    x = np.asarray(x, "f")
    if exposure <= 0:
        return ((x >= left) & (x < right)).astype("f")
    e = float(exposure)
    return (np.clip((x - (left - e * .5)) / e, 0., 1.) -
            np.clip((x - (right - e * .5)) / e, 0., 1.)).astype("f")


def make_frame(bg, center, exposure):
    if not HALF + 128 < center < W - HALF - 128:
        raise ValueError("Keep both test edges inside the stereo image")
    left, right = center - HALF, center + HALF
    x = np.arange(W, dtype="f") + .5
    alpha = alpha_at(x, left, right, exposure)
    src = np.rint((1. - alpha)[None, :, None] * bg.astype("f") +
                  alpha[None, :, None] * FG).clip(0, 255).astype("u1")
    d = np.full((H, W), .58, "f")
    d[:, left:right] = .80
    now = Source.make(src, cv.resize(d, (518, 294), interpolation=cv.INTER_AREA))
    p = np.arange(W)
    signed = np.minimum(p - left + .5, right - p - .5)
    shift = DISP * np.clip((signed + 24) / 48, 0, 1)
    sample = np.hstack([np.interp(p, p + side * shift, p) for side in (1, -1)])
    dx = sample - np.tile(p, 2)
    code = np.tile(np.rint((dx / 192 + .5) * 65535).astype("u2"), (H, 1))
    xx, yy = np.meshgrid(sample.astype("f"), np.arange(H, dtype="f"))
    base = cv.remap(src, xx, yy, cv.INTER_LINEAR)
    return dict(bg=bg, center=center, left=left, right=right,
                now=now, base=base, code=code)


def flat_stats(stats):
    required = ("candidates", "accepted", "changed_clean", "changed_p5")
    if not isinstance(stats, dict) or any(k not in stats for k in required):
        raise ValueError("P5 stats must provide candidates, accepted, changed_clean, changed_p5")
    out = {}
    for key, value in stats.items():
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError("P5 stats must be flat numeric")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError("P5 stats must be finite")
        out[str(key)] = int(value) if isinstance(value, (int, np.integer)) else float(value)
    return out


def evaluate(root, out, key):
    spec = clips()[key]
    replay = (root / "base" / key / "518" / "replay.json").read_bytes()
    meta = json.loads(replay)
    if len(meta["frames"]) < spec["count"]:
        raise ValueError("Short control replay")
    if spec["count"] < FRAMES:
        raise ValueError("Need at least ten control frames")
    offset = (spec["count"] - FRAMES) // 2
    start = spec["start"] + offset
    inputs = sbs.frames(meta["video"], start, FRAMES)
    raws, rows = [], []
    for i in range(FRAMES):
        bg, fps = next(inputs)
        row = meta["frames"][offset + i]
        if fps != meta["fps"] or sbs.sha(bg) != row["source"]:
            raise ValueError("Control source mismatch")
        raws.append(bg)
        rows.append(row)

    records = []
    totals = {e: {n: {m: [0.0, 0] for m in METRICS} for n in VARIANTS}
              for e in EXPOSURES}
    counts = {e: dict(mask_px=0, mask_rows=0,
                      changed_px={n: 0 for n in VARIANTS},
                      changed_rows={n: 0 for n in VARIANTS},
                      stats=Counter()) for e in EXPOSURES}

    for exposure in EXPOSURES:
        p4r, p5r = P4Renderer(), P5Renderer()
        past, queue, prev = deque(maxlen=4), deque(), None
        for i in range(FRAMES):
            while len(queue) < 4 and i + len(queue) < FRAMES:
                j = i + len(queue)
                center = 960 + STEP * (j - FRAMES // 2)
                queue.append(make_frame(raws[j], center, exposure))
            cur = queue.popleft()
            now, code, base, bg = cur["now"], cur["code"], cur["base"], cur["bg"]
            center, left, right = cur["center"], cur["left"], cur["right"]
            e = edges(now, code)
            future = [item["now"] for item in queue]
            cut = i == 0
            _, _, p4, trace, _ = p4r.render(now, code, e, base, list(past), future, cut)
            if p4.shape != base.shape or p4.dtype != np.uint8:
                raise ValueError("P4 output must match 518 RGB")
            donors = {k: trace[k] for k in ("row", "col", "age")}
            before = (sbs.sha(p4), sbs.sha(now.rgb), sbs.sha(now.depth), sbs.sha(code))
            clean, p5, mask, p5stats = p5r.render(
                now, code, e, p4, donors, list(past), cut)
            after = (sbs.sha(p4), sbs.sha(now.rgb), sbs.sha(now.depth), sbs.sha(code))
            if before != after:
                raise ValueError("P5 mutated an input")
            if (clean.shape != p4.shape or p5.shape != p4.shape or
                    clean.dtype != np.uint8 or p5.dtype != np.uint8):
                raise ValueError("P5 candidates must match P4 RGB shape and dtype")
            if mask.shape != p4.shape[:2] or mask.dtype != np.uint8 or np.any(mask > 1):
                raise ValueError("P5 mask must be uint8 SBS 0/1")
            changed_clean = np.any(clean != p4, axis=2)
            changed_p5 = np.any(p5 != p4, axis=2)
            if not np.array_equal(mask != 0, changed_clean | changed_p5):
                raise ValueError("P5 mask does not match changed candidates")
            stats = flat_stats(p5stats)
            views = {"518": base, "p4": p4, "clean": clean, "p5": p5}
            scores = {n: {m: [0.0, 0] for m in METRICS} for n in VARIANTS}
            roi = {}
            for edge_name, edge_pos in (("leading", left), ("trailing", right)):
                for eye in (0, 1):
                    shift = NEAR_SHIFT if eye == 0 else -NEAR_SHIFT
                    mid = int(round(edge_pos + shift))
                    cols = mid - BAND // 2 + np.arange(BAND)
                    if cols[0] < 0 or cols[-1] >= W:
                        raise ValueError("Edge band outside stereo frame")
                    x = cols.astype("f") + .5
                    a = alpha_at(x - shift, left, right, exposure)
                    band_bg = bg[YS[:, None], cols[None, :]].astype("f")
                    truth = ((1. - a[None, :, None]) * band_bg +
                             a[None, :, None] * FG)
                    mixed = (a > .05) & (a < .95)
                    halo = a <= .05
                    opaque = a >= .95
                    if prev is not None:
                        entry = prev["roi"][(edge_name, eye)]
                        idx = cols - entry["start"]
                        if idx[0] < 0 or idx[-1] >= entry["data"]["518"].shape[1]:
                            raise ValueError("Temporal band outside prior ROI")
                        ap = alpha_at(x - shift, prev["left"], prev["right"], exposure)
                        prev_bg = prev["raw"][YS[:, None], cols[None, :]].astype("f")
                        truth_prev = ((1. - ap[None, :, None]) * prev_bg +
                                      ap[None, :, None] * FG)
                    roi_cols = mid - BAND + np.arange(2 * BAND)
                    if roi_cols[0] < 0 or roi_cols[-1] >= W:
                        raise ValueError("Edge ROI outside stereo frame")
                    roi[(edge_name, eye)] = dict(
                        start=int(roi_cols[0]),
                        data={n: img[YS[:, None], (roi_cols[None, :] + eye * W)]
                              for n, img in views.items()})
                    for name, img in views.items():
                        shown = img[YS[:, None], (cols[None, :] + eye * W)].astype("f")
                        err = np.abs(shown - truth).mean(-1)
                        scores[name]["mae"][0] += float(err.sum(dtype=np.float64))
                        scores[name]["mae"][1] += err.size
                        for metric, m in (("mixed_mae", mixed), ("halo_mae", halo),
                                          ("fg_mae", opaque)):
                            count = int(m.sum()) * len(YS)
                            if count:
                                scores[name][metric][0] += float(
                                    err[:, m].sum(dtype=np.float64))
                            scores[name][metric][1] += count
                        if prev is not None:
                            old = entry["data"][name][:, idx].astype("f")
                            terr = np.abs((shown - old) - (truth - truth_prev)).mean(-1)
                            scores[name]["time_mae"][0] += float(
                                terr.sum(dtype=np.float64))
                            scores[name]["time_mae"][1] += terr.size

            changed_518 = np.any(base != p4, axis=2)
            changed = {
                "518": (int(changed_518.sum()), int(changed_518.any(axis=1).sum())),
                "p4": (0, 0),
                "clean": (int(changed_clean.sum()), int(changed_clean.any(axis=1).sum())),
                "p5": (int(changed_p5.sum()), int(changed_p5.any(axis=1).sum())),
            }
            mask_px = int((mask != 0).sum())
            mask_rows = int(np.any(mask != 0, axis=1).sum())
            frame_index = rows[i].get("index", start + i)
            for name in VARIANTS:
                row = dict(index=frame_index, source=rows[i]["source"],
                           exposure=exposure, variant=name, center=center)
                for metric in METRICS:
                    total, count = scores[name][metric]
                    row[metric] = None if count == 0 else total / count
                    row["n_" + metric] = count
                row["changed_px"], row["changed_rows"] = changed[name]
                row["mask_px"], row["mask_rows"] = mask_px, mask_rows
                for k, v in stats.items():
                    row["p5_" + k] = v
                records.append(row)
                for metric in METRICS:
                    totals[exposure][name][metric][0] += scores[name][metric][0]
                    totals[exposure][name][metric][1] += scores[name][metric][1]
            c = counts[exposure]
            c["mask_px"] += mask_px
            c["mask_rows"] += mask_rows
            for name in VARIANTS:
                c["changed_px"][name] += changed[name][0]
                c["changed_rows"][name] += changed[name][1]
            c["stats"].update(stats)
            past.appendleft(now)
            prev = dict(raw=bg, left=left, right=right, roi=roi)

    summary = {}
    for exposure in EXPOSURES:
        summary[str(exposure)] = {}
        for name in VARIANTS:
            values = {}
            for metric in METRICS:
                total, count = totals[exposure][name][metric]
                values[metric] = None if count == 0 else total / count
                values["n_" + metric] = count
            summary[str(exposure)][name] = values
    counts_out = {}
    for exposure in EXPOSURES:
        c = counts[exposure]
        counts_out[str(exposure)] = dict(
            mask_px=c["mask_px"], mask_rows=c["mask_rows"],
            changed_px={name: c["changed_px"][name] for name in VARIANTS},
            changed_rows={name: c["changed_rows"][name] for name in VARIANTS},
            stats={k: c["stats"][k] for k in sorted(c["stats"])})
    modules = {}
    for name in ("da2_p4", "da2_p5"):
        path = SCRIPT.with_name(name + ".py")
        if path.exists():
            modules[name] = sbs.sha(path.read_bytes())
    provenance = dict(
        script=sbs.sha(SCRIPT.read_bytes()), modules=modules,
        replay=sbs.sha(replay), source=Path(meta["video"]).name,
        fps=meta["fps"], start=start, offset=offset, frames=FRAMES,
        sources=[row["source"] for row in rows])
    data = dict(
        clip=key, frames=FRAMES, start=start, offset=offset,
        exposures=list(EXPOSURES),
        geometry=dict(center_start=960 + STEP * (0 - FRAMES // 2), step=STEP,
                      half=HALF, near_shift=NEAR_SHIFT, band=BAND,
                      rows=[int(YS[0]), int(YS[-1])]),
        summary=summary, counts=counts_out, provenance=provenance)
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "control.csv", records)
    (out / "control.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(key, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or ("walk", "bike", "road"):
        evaluate(args.root, args.out / "reports" / key, key)
