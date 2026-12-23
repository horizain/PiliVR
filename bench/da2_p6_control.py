"""Known-background motion-blur control for P6 on a moving synthetic slab."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import W, edges, sbs
from da2_p4 import Renderer as P4Renderer
from da2_p5 import Renderer as P5Renderer
from da2_p5_control import (BAND, EXPOSURES, FG, FRAMES, HALF, NEAR_SHIFT,
                            STEP, YS, alpha_at, make_frame)
from da2_p6 import Renderer as P6Renderer

VARIANTS = ("518", "p4", "clean", "p6")
METRICS = ("mae", "mixed_mae", "halo_mae", "fg_mae", "time_mae",
           "wrong_pct", "tex_mae")
TAPS = np.arange(-3, 4)
SCRIPT = Path(__file__)


def flat_stats(stats):
    required = ("changed", "protected_donors")
    if not isinstance(stats, dict) or any(k not in stats for k in required):
        raise ValueError("P6 stats must provide changed and protected_donors")
    out = {}
    for key, value in stats.items():
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError("P6 stats must be flat numeric")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError("P6 stats must be finite")
        out[str(key)] = int(value) if isinstance(value, (int, np.integer)) else float(value)
    return out


def snapshot(now, code, e, base, p4, clean, donors, past):
    arrays = [base, p4, clean, now.rgb, now.gray, now.depth, code]
    arrays += [v for k, v in sorted(e.items()) if isinstance(v, np.ndarray)]
    arrays += [donors[k] for k in sorted(donors) if isinstance(donors[k], np.ndarray)]
    arrays += [a for s in past for a in (s.rgb, s.depth)]
    return tuple(sbs.sha(np.ascontiguousarray(a)) for a in arrays)


def check_donors(donors, p4, clean, result):
    dr = np.asarray(donors.get("row", ()), 'i8')
    dc = np.asarray(donors.get("col", ()), 'i8')
    if not len(dr):
        return 0
    keys = np.unique(dr * (2 * W) + dc)
    pf, cf, rf = p4.reshape(-1, 3), clean.reshape(-1, 3), result.reshape(-1, 3)
    if np.any(cf[keys] != pf[keys]):
        raise ValueError("P5 changed P4 donor sites")
    if np.any(rf[keys] != cf[keys]):
        raise ValueError("P6 changed P4 donor pixels")
    return len(keys)


def evaluate(root, out, key):
    replay = (root / key / "518" / "replay.json").read_bytes()
    meta = json.loads(replay)
    if len(meta["frames"]) < FRAMES:
        raise ValueError("Short control replay")
    offset = (len(meta["frames"]) - FRAMES) // 2
    start = meta["start"] + offset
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
        p4r, p5r, p6r = P4Renderer(), P5Renderer(), P6Renderer()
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
            future = []
            for j, item in enumerate(queue, i + 1):
                if rows[j].get("cut", False):
                    break
                future.append(item["now"])
            cut = i == 0 or bool(rows[i].get("cut", False))
            if cut:
                past.clear()
                prev = None
            _, _, p4, trace, _ = p4r.render(now, code, e, base, list(past), future, cut)
            if p4.shape != base.shape or p4.dtype != np.uint8:
                raise ValueError("P4 output must match 518 RGB")
            donors = {k: trace[k] for k in ("row", "col", "age")}
            clean, _, _, _ = p5r.render(now, code, e, p4, donors, list(past), cut)
            if clean.shape != p4.shape or clean.dtype != np.uint8:
                raise ValueError("P5 clean must match P4 RGB shape and dtype")
            before = snapshot(now, code, e, base, p4, clean, donors, list(past))
            result, mask, raw_stats = p6r.render(
                now, code, e, base, p4, clean, donors, list(past), cut)
            after = snapshot(now, code, e, base, p4, clean, donors, list(past))
            if before != after:
                raise ValueError("P6 mutated an input")
            if result.shape != clean.shape or result.dtype != np.uint8:
                raise ValueError("P6 output must match clean RGB shape and dtype")
            if mask.shape != clean.shape[:2] or mask.dtype != np.uint8:
                raise ValueError("P6 mask must be uint8 SBS")
            changed_p6 = np.any(result != clean, axis=2)
            if not np.array_equal(mask, changed_p6.astype(np.uint8)):
                raise ValueError("P6 mask must mark exactly pixels changed from clean")
            if (cut or not len(e["x"])) and (
                    not np.array_equal(result, clean) or mask.any()):
                raise ValueError("P6 must return clean unchanged on cut or no edges")
            check_donors(donors, p4, clean, result)
            stats = flat_stats(raw_stats)

            views = {"518": base, "p4": p4, "clean": clean, "p6": result}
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
                    pure = a == 0
                    pure_n = int(pure.sum()) * len(YS)
                    patch = bg[YS[:, None, None], cols[None, :, None] + TAPS]
                    tex = (np.ptp(patch, axis=2).max(-1) >= 14) & pure[None, :]
                    tex_n = int(tex.sum())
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
                        bad = (err > 16.) & pure[None, :]
                        scores[name]["wrong_pct"][0] += float(100. * bad.sum())
                        scores[name]["wrong_pct"][1] += pure_n
                        if tex_n:
                            scores[name]["tex_mae"][0] += float(
                                err[tex].sum(dtype=np.float64))
                        scores[name]["tex_mae"][1] += tex_n
                        if prev is not None:
                            old = entry["data"][name][:, idx].astype("f")
                            terr = np.abs((shown - old) - (truth - truth_prev)).mean(-1)
                            scores[name]["time_mae"][0] += float(
                                terr.sum(dtype=np.float64))
                            scores[name]["time_mae"][1] += terr.size

            changed_518 = np.any(base != p4, axis=2)
            changed_clean = np.any(clean != p4, axis=2)
            changed = {
                "518": (int(changed_518.sum()), int(changed_518.any(axis=1).sum())),
                "p4": (0, 0),
                "clean": (int(changed_clean.sum()), int(changed_clean.any(axis=1).sum())),
                "p6": (int(changed_p6.sum()), int(changed_p6.any(axis=1).sum())),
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
                    row["p6_" + k] = v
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
    for name in ("da2_p4", "da2_p5", "da2_p6", "da2_p5_control"):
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
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for key in args.keys:
        evaluate(args.root, args.out / "reports" / key, key)
