"""Known-background 5-way control for P4 continuous geometry on a moving slab.

Reuses the four P4/P5/P6 variants from a completed P6 control run after
validating geometry, replay/source hashes and order, and CSV/JSON agreement.
The new P4mesh renderer is run causally on the same synthetic frames.
"""
import argparse
from collections import Counter, deque
import csv
import io
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import W, edges, sbs
from da2_p4mesh import Renderer
from da2_p5_control import (BAND, EXPOSURES, FG, FRAMES, HALF, NEAR_SHIFT,
                            STEP, YS, alpha_at, make_frame)

PRIOR_VARIANTS = ("518", "p4", "clean", "p6")
VARIANTS = PRIOR_VARIANTS + ("mesh",)
METRICS = ("mae", "mixed_mae", "halo_mae", "fg_mae", "time_mae",
           "wrong_pct", "tex_mae")
TAPS = np.arange(-3, 4)
SCRIPT = Path(__file__)
PRIOR_MODULES = ("da2_p4", "da2_p5", "da2_p6", "da2_p5_control")
MODULES = ("da2_p4mesh", "da2_history", "da2_p4", "da2_p5", "da2_p6",
           "da2_p5_control", "da2_p6_control", "da2_contour_eval", "da2_sbs")


def geometry():
    return dict(center_start=960 + STEP * (0 - FRAMES // 2), step=STEP,
                half=HALF, near_shift=NEAR_SHIFT, band=BAND,
                rows=[int(YS[0]), int(YS[-1])])


def flat_stats(stats):
    required = ("changed", "edges")
    if not isinstance(stats, dict) or any(k not in stats for k in required):
        raise ValueError("P4mesh stats must provide changed and edges")
    out = {}
    for key, value in stats.items():
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError("P4mesh stats must be flat numeric")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError("P4mesh stats must be finite")
        out[str(key)] = int(value) if isinstance(value, (int, np.integer)) else float(value)
    return out


def snapshot(now, code, e, orig, past):
    arrays = [orig, now.rgb, now.gray, now.depth, code]
    arrays += [v for k, v in sorted(e.items()) if isinstance(v, np.ndarray)]
    arrays += [a for s in past for a in (s.rgb, s.gray, s.depth)]
    return tuple(sbs.sha(np.ascontiguousarray(a)) for a in arrays)


def _int(value, what):
    if isinstance(value, bool):
        raise ValueError(f"Invalid {what}")
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {what}") from None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"Invalid {what}")
    return out


def _finite(value, what):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {what}") from None
    if not math.isfinite(out):
        raise ValueError(f"Non-finite {what}")
    return out


def validate_prior(p6root, key, meta, replay, rows, start, offset):
    path = p6root / "reports" / key
    jb = (path / "control.json").read_bytes()
    cb = (path / "control.csv").read_bytes()
    prior = json.loads(jb)
    geom = geometry()
    if prior.get("clip") != key or prior.get("frames") != FRAMES:
        raise ValueError("Prior control metadata mismatch")
    if prior.get("start") != start or prior.get("offset") != offset:
        raise ValueError("Prior control source span mismatch")
    if prior.get("exposures") != list(EXPOSURES):
        raise ValueError("Prior control exposures mismatch")
    if prior.get("geometry") != geom:
        raise ValueError("Prior control geometry mismatch")
    prov = prior.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("Prior control provenance is missing")
    sources = [row["source"] for row in rows]
    if (prov.get("replay") != sbs.sha(replay) or
            prov.get("source") != Path(meta["video"]).name or
            prov.get("fps") != meta["fps"] or
            prov.get("start") != start or prov.get("offset") != offset or
            prov.get("frames") != FRAMES or prov.get("sources") != sources):
        raise ValueError("Prior control source hashes or order mismatch")
    script = SCRIPT.with_name("da2_p6_control.py")
    if script.exists() and prov.get("script") != sbs.sha(script.read_bytes()):
        raise ValueError("Prior control script mismatch")
    modules = prov.get("modules", {})
    for name in PRIOR_MODULES:
        mod = SCRIPT.with_name(name + ".py")
        if not mod.exists() or modules.get(name) != sbs.sha(mod.read_bytes()):
            raise ValueError(f"Prior control module mismatch: {name}")

    summary = prior.get("summary")
    counts = prior.get("counts")
    if not isinstance(summary, dict) or not isinstance(counts, dict):
        raise ValueError("Prior control summary or counts missing")
    for exposure in EXPOSURES:
        es = str(exposure)
        if es not in summary or es not in counts:
            raise ValueError("Prior control exposure missing")
        if set(PRIOR_VARIANTS) - set(summary[es]):
            raise ValueError("Prior control variant missing")
        for variant in PRIOR_VARIANTS:
            vals = summary[es][variant]
            for metric in METRICS:
                n = _int(vals.get("n_" + metric), f"prior n_{metric}")
                val = vals.get(metric)
                if n < 0:
                    raise ValueError("Prior control negative metric count")
                if n == 0:
                    if val is not None:
                        raise ValueError("Prior control empty metric must be null")
                else:
                    _finite(val, f"prior {metric}")
            cvals = counts[es]
            for variant in PRIOR_VARIANTS:
                if variant not in cvals.get("changed_px", {}) or variant not in cvals.get("changed_rows", {}):
                    raise ValueError("Prior control changed counts missing variant")

    text = cb.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    prior_rows = list(reader)
    if len(prior_rows) != len(EXPOSURES) * FRAMES * len(PRIOR_VARIANTS):
        raise ValueError("Prior control CSV row count mismatch")
    totals = {e: {n: {m: [0.0, 0] for m in METRICS} for n in PRIOR_VARIANTS}
              for e in EXPOSURES}
    changed = {e: {n: [0, 0] for n in PRIOR_VARIANTS} for e in EXPOSURES}
    masks = {e: [0, 0] for e in EXPOSURES}
    pos = 0
    for exposure in EXPOSURES:
        for i in range(FRAMES):
            index = rows[i].get("index", start + i)
            center = 960 + STEP * (i - FRAMES // 2)
            for variant in PRIOR_VARIANTS:
                row = prior_rows[pos]
                pos += 1
                if (_int(row.get("exposure"), "csv exposure") != exposure or
                        row.get("variant") != variant or
                        row.get("source") != rows[i]["source"] or
                        _int(row.get("index"), "csv index") != _int(index, "index") or
                        _finite(row.get("center"), "csv center") != center):
                    raise ValueError("Prior control CSV order or source mismatch")
                for metric in METRICS:
                    n = _int(row.get("n_" + metric), f"csv n_{metric}")
                    raw = row.get(metric, "")
                    if n < 0:
                        raise ValueError("Prior control CSV negative count")
                    if n == 0:
                        if raw not in ("", None):
                            raise ValueError("Prior control CSV empty metric mismatch")
                        val = None
                    else:
                        val = _finite(raw, f"csv {metric}")
                        totals[exposure][variant][metric][0] += val * n
                    totals[exposure][variant][metric][1] += n
                cpx = _int(row.get("changed_px"), "changed_px")
                crw = _int(row.get("changed_rows"), "changed_rows")
                mpx = _int(row.get("mask_px"), "mask_px")
                mrw = _int(row.get("mask_rows"), "mask_rows")
                if min(cpx, crw, mpx, mrw) < 0:
                    raise ValueError("Prior control CSV negative count")
                changed[exposure][variant][0] += cpx
                changed[exposure][variant][1] += crw
                if variant == "p6":
                    masks[exposure][0] += mpx
                    masks[exposure][1] += mrw

    for exposure in EXPOSURES:
        es = str(exposure)
        cvals = counts[es]
        if (cvals.get("mask_px") != masks[exposure][0] or
                cvals.get("mask_rows") != masks[exposure][1]):
            raise ValueError("Prior control mask counts disagree with CSV")
        for variant in PRIOR_VARIANTS:
            if (cvals["changed_px"][variant] != changed[exposure][variant][0] or
                    cvals["changed_rows"][variant] != changed[exposure][variant][1]):
                raise ValueError("Prior control changed counts disagree with CSV")
            for metric in METRICS:
                total, count = totals[exposure][variant][metric]
                vals = summary[es][variant]
                if vals.get("n_" + metric) != count:
                    raise ValueError("Prior control metric count disagrees with CSV")
                if count == 0:
                    if vals.get(metric) is not None:
                        raise ValueError("Prior control null metric disagrees with CSV")
                else:
                    expected = total / count
                    got = _finite(vals.get(metric), f"prior {metric}")
                    if abs(expected - got) > 1e-6 * max(1.0, abs(got)):
                        raise ValueError("Prior control summary disagrees with CSV")
    return prior, prior_rows, jb, cb


def evaluate(root, p6root, out, key):
    replay = (root / key / "518" / "replay.json").read_bytes()
    meta = json.loads(replay)
    if len(meta["frames"]) < FRAMES:
        raise ValueError("Short control replay")
    offset = (len(meta["frames"]) - FRAMES) // 2
    start = meta["start"] + offset
    raws, rows = [], []
    try:
        inputs = sbs.frames(meta["video"], start, FRAMES)
        for i in range(FRAMES):
            bg, fps = next(inputs)
            row = meta["frames"][offset + i]
            if fps != meta["fps"] or sbs.sha(bg) != row["source"]:
                raise ValueError("Control source mismatch")
            if "index" in row and _int(row["index"], "replay index") != start + i:
                raise ValueError("Control source order mismatch")
            raws.append(bg)
            rows.append(row)
    except StopIteration:
        raise ValueError("Short control video sequence") from None
    prior, prior_rows, jb, cb = validate_prior(
        p6root, key, meta, replay, rows, start, offset)
    geom = geometry()
    records = []
    mesh_summary = {}
    mesh_counts = {}
    checks = dict(
        geometry=True, replay_hash=True, source_hashes_order=True,
        prior_csv_json=True, prior_modules=True,
        mesh_frames=len(EXPOSURES) * FRAMES,
        input_integrity=True, mask_exact=True, stats_contract=True,
        finite_stats=True, cut_noop=True, empty_noop=True)
    cut_frames = empty_frames = 0

    for exposure in EXPOSURES:
        renderer = Renderer()
        past, queue, prev = deque(maxlen=4), deque(), None
        totals = {m: [0.0, 0] for m in METRICS}
        cpx = crw = mpx_total = mrw_total = 0
        st = Counter()
        for i in range(FRAMES):
            while len(queue) < 4 and i + len(queue) < FRAMES:
                j = i + len(queue)
                center = 960 + STEP * (j - FRAMES // 2)
                queue.append(make_frame(raws[j], center, exposure))
            cur = queue.popleft()
            now, code, base, bg = cur["now"], cur["code"], cur["base"], cur["bg"]
            center, left, right = cur["center"], cur["left"], cur["right"]
            e = edges(now, code)
            cut = i == 0 or bool(rows[i].get("cut", False))
            if cut:
                past.clear()
                prev = None
            before = snapshot(now, code, e, base, list(past))
            result, mask, raw_stats = renderer.render(
                now, code, e, base, list(past), cut)
            after = snapshot(now, code, e, base, list(past))
            if before != after:
                raise ValueError("P4mesh mutated an input")
            if result.shape != base.shape or result.dtype != np.uint8:
                raise ValueError("P4mesh result must match 518 RGB shape and dtype")
            if mask.shape != base.shape[:2] or mask.dtype != np.uint8:
                raise ValueError("P4mesh mask must be uint8 SBS")
            if np.any(mask > 1):
                raise ValueError("P4mesh mask must be 0/1")
            changed = np.any(result != base, axis=2)
            if not np.array_equal(mask, changed.astype('u1')):
                raise ValueError("P4mesh mask must mark exactly changed pixels")
            n = len(e["x"])
            if cut or n == 0:
                if cut:
                    cut_frames += 1
                if n == 0:
                    empty_frames += 1
                if not np.array_equal(result, base) or mask.any():
                    if cut:
                        checks["cut_noop"] = False
                    else:
                        checks["empty_noop"] = False
                    raise ValueError("P4mesh must return orig unchanged on cut or no edges")
            stats = flat_stats(raw_stats)
            if stats["changed"] != int(mask.sum()) or stats["edges"] != n:
                raise ValueError("P4mesh stats contract mismatch")
            st.update(stats)

            scores = {m: [0.0, 0] for m in METRICS}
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
                        if idx[0] < 0 or idx[-1] >= entry["data"].shape[1]:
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
                        data=result[YS[:, None], (roi_cols[None, :] + eye * W)])
                    shown = result[YS[:, None],
                                   (cols[None, :] + eye * W)].astype("f")
                    err = np.abs(shown - truth).mean(-1)
                    scores["mae"][0] += float(err.sum(dtype=np.float64))
                    scores["mae"][1] += err.size
                    for metric, m in (("mixed_mae", mixed), ("halo_mae", halo),
                                      ("fg_mae", opaque)):
                        count = int(m.sum()) * len(YS)
                        if count:
                            scores[metric][0] += float(
                                err[:, m].sum(dtype=np.float64))
                        scores[metric][1] += count
                    bad = (err > 16.) & pure[None, :]
                    scores["wrong_pct"][0] += float(100. * bad.sum())
                    scores["wrong_pct"][1] += pure_n
                    if tex_n:
                        scores["tex_mae"][0] += float(
                            err[tex].sum(dtype=np.float64))
                    scores["tex_mae"][1] += tex_n
                    if prev is not None:
                        old = entry["data"][:, idx].astype("f")
                        terr = np.abs((shown - old) -
                                      (truth - truth_prev)).mean(-1)
                        scores["time_mae"][0] += float(
                            terr.sum(dtype=np.float64))
                        scores["time_mae"][1] += terr.size

            frame_index = rows[i].get("index", start + i)
            row = dict(index=frame_index, source=rows[i]["source"],
                       exposure=exposure, variant="mesh", center=center)
            for metric in METRICS:
                total, count = scores[metric]
                row[metric] = None if count == 0 else total / count
                row["n_" + metric] = count
                totals[metric][0] += total
                totals[metric][1] += count
            row["changed_px"] = int(mask.sum())
            row["changed_rows"] = int(changed.any(axis=1).sum())
            row["mask_px"] = int((mask != 0).sum())
            row["mask_rows"] = int((mask != 0).any(axis=1).sum())
            for k, v in stats.items():
                row["mesh_" + k] = v
            records.append(row)
            cpx += row["changed_px"]
            crw += row["changed_rows"]
            mpx_total += row["mask_px"]
            mrw_total += row["mask_rows"]
            past.appendleft(now)
            prev = dict(raw=bg, left=left, right=right, roi=roi)

        values = {}
        for metric in METRICS:
            total, count = totals[metric]
            values[metric] = None if count == 0 else total / count
            values["n_" + metric] = count
            if count and not math.isfinite(values[metric]):
                raise ValueError("Non-finite mesh summary metric")
        mesh_summary[str(exposure)] = values
        mesh_counts[str(exposure)] = dict(
            mask_px=mpx_total, mask_rows=mrw_total,
            changed_px=cpx, changed_rows=crw,
            stats={k: st[k] for k in sorted(st)})

    summary, counts = {}, {}
    for exposure in EXPOSURES:
        es = str(exposure)
        summary[es] = {}
        for variant in PRIOR_VARIANTS:
            summary[es][variant] = dict(prior["summary"][es][variant])
        summary[es]["mesh"] = mesh_summary[es]
        c = dict(prior["counts"][es])
        c["changed_px"] = {**c.get("changed_px", {}),
                           "mesh": mesh_counts[es]["changed_px"]}
        c["changed_rows"] = {**c.get("changed_rows", {}),
                             "mesh": mesh_counts[es]["changed_rows"]}
        c["mesh"] = mesh_counts[es]
        counts[es] = c

    modules = {}
    for name in MODULES:
        path = SCRIPT.with_name(name + ".py")
        if path.exists():
            modules[name] = sbs.sha(path.read_bytes())
    provenance = dict(
        script=sbs.sha(SCRIPT.read_bytes()), modules=modules,
        prior_control_json=sbs.sha(jb), prior_control_csv=sbs.sha(cb),
        prior_script=prior["provenance"].get("script"),
        prior_modules=prior["provenance"].get("modules"),
        replay=sbs.sha(replay), source=Path(meta["video"]).name,
        fps=meta["fps"], start=start, offset=offset, frames=FRAMES,
        sources=[row["source"] for row in rows])
    checks.update(cut_frames=cut_frames, empty_frames=empty_frames,
                  prior_variants=list(PRIOR_VARIANTS))
    data = dict(
        clip=key, frames=FRAMES, start=start, offset=offset,
        exposures=list(EXPOSURES), variants=list(VARIANTS),
        geometry=geom, summary=summary, counts=counts,
        provenance=provenance, checks=checks)
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "control.csv", list(prior_rows) + records)
    (out / "control.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(key, len(prior_rows) + len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("p6run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    for key in args.keys:
        evaluate(args.base, args.p6run, args.out / "reports" / key, key)
