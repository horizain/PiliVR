"""Independent subpixel slant diagnostic for the P4 mesh stage."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import H, W, Source, edges, sbs
from da2_p4 import Renderer as P4Renderer
from da2_p5 import Renderer as P5Renderer
from da2_p6 import Renderer as P6Renderer

SHAPES = ("pos", "neg", "wave")
EXPOSURES = (("sharp_area", 0.0), ("box10", 10.0))
METHODS = ("518", "p4", "clean", "p6", "mesh")
FRAMES = 6
MOTION = 3.4
CENTER = 960.0
WIDTH = 300.0
DISP = 14.0
RAMP = 48.0
NEAR = DISP * 0.5
SLOPE = 0.37
WAVE_AMP = 24.0
WAVE_PERIOD = 320.0
BG_R, FG_R = 30.0, 230.0
FG = np.array([FG_R, 46.0, 40.0], "f")
ROWS = np.arange(16, H - 16)
NR = len(ROWS)
SEARCH = 30
BAND = 20
LEVELS = (0.2, 0.5, 0.8)
SIDES = ("left", "right")
SHIFTS = (NEAR, -NEAR)
NY = 16
SCRIPT = Path(__file__)


def make_background():
    y, x = np.mgrid[0:H, 0:W].astype("f")
    x += .5
    y += .5
    g = (42.0 + 18.0 * np.sin(2 * np.pi * x / 11.3 + 2 * np.pi * y / 19.7) +
         12.0 * np.cos(2 * np.pi * x / 5.7 - 2 * np.pi * y / 31.1) +
         7.0 * np.sin(2 * np.pi * (x + y) / 3.9))
    b = (118.0 + 40.0 * np.sin(2 * np.pi * x / 17.9 + .6) +
         22.0 * np.cos(2 * np.pi * y / 13.3 + 1.2) +
         13.0 * np.sin(2 * np.pi * (x - y) / 6.1))
    bg = np.empty((H, W, 3), "u1")
    bg[..., 0] = int(BG_R)
    bg[..., 1] = np.rint(np.clip(g, 12.0, 120.0)).astype("u1")
    bg[..., 2] = np.rint(np.clip(b, 45.0, 220.0)).astype("u1")
    return bg


def slant(shape, y):
    y = np.asarray(y, "f8")
    if shape == "pos":
        return SLOPE * (y - H * .5)
    if shape == "neg":
        return -SLOPE * (y - H * .5)
    if shape == "wave":
        return WAVE_AMP * np.sin(2 * np.pi * (y - 80.0) / WAVE_PERIOD)
    raise ValueError("Unknown slant shape")


def bounds(shape, j, y):
    center = CENTER + MOTION * (j - (FRAMES - 1) * .5) + slant(shape, y)
    return center - WIDTH * .5, center + WIDTH * .5


def _H(u, exposure):
    if exposure <= 0:
        return np.maximum(u, 0.0)
    e = float(exposure)
    return np.where(u <= -e * .5, 0.0,
                    np.where(u < e * .5, (u + e * .5) ** 2 / (2.0 * e), u))


def coverage(shape, j, shift, exposure):
    y = (np.arange(H, dtype="f8")[:, None] +
         (np.arange(NY, dtype="f8")[None, :] + .5) / NY)
    left, right = bounds(shape, j, y)
    left = left + float(shift)
    right = right + float(shift)
    yc = np.arange(H, dtype="f8") + .5
    lc, rc = bounds(shape, j, yc)
    lc = lc + float(shift)
    rc = rc + float(shift)
    pad = int(np.ceil(exposure * .5 + 3.0))
    off = np.arange(2 * pad + 1, dtype="i4")
    rows = np.arange(H)[:, None]
    alpha = np.zeros((H, W), "f")
    for edge, center, kind in ((left, lc, "L"), (right, rc, "R")):
        c0 = np.floor(center).astype("i4") - pad
        cols = c0[:, None] + off[None, :]
        if cols.min() < 0 or cols.max() >= W:
            raise ValueError("Contour band escaped the eye image")
        x0 = cols.astype("f8")
        x1 = x0 + 1.0
        acc = np.zeros((H, len(off)), "f8")
        for g in range(NY):
            eg = edge[:, g][:, None]
            acc += _H(x1 - eg, exposure) - _H(x0 - eg, exposure)
        acc *= 1.0 / NY
        if kind == "L":
            alpha[rows, cols] = np.clip(acc, 0.0, 1.0)
            c0_left = c0
        else:
            alpha[rows, cols] = np.clip(1.0 - acc, 0.0, 1.0)
            c0_right = c0
    cols = np.arange(W)[None, :]
    inner = ((cols >= (c0_left + 2 * pad + 1)[:, None]) &
             (cols <= (c0_right - 1)[:, None]))
    alpha[inner] = 1.0
    return alpha


def inverse_and_base(shape, j, rgb):
    rows = np.arange(H)
    p = np.arange(W, dtype="f8")
    yc = rows.astype("f8") + .5
    lc, rc = bounds(shape, j, yc)
    signed = np.minimum((p[None, :] + .5) - lc[:, None],
                        rc[:, None] - (p[None, :] + .5))
    shift = DISP * np.clip((signed + RAMP * .5) / RAMP, 0.0, 1.0)
    sample = np.empty((H, 2 * W), "f8")
    for y in range(H):
        sy = shift[y]
        sample[y, :W] = np.interp(p, p + sy, p)
        sample[y, W:] = np.interp(p, p - sy, p)
    dx = sample - np.tile(p, 2)[None, :]
    code = np.rint((dx / 192.0 + .5) * 65535.0).astype("u2")
    yy = np.repeat(rows.astype("f")[:, None], 2 * W, axis=1)
    base = cv.remap(rgb, sample.astype("f"), yy, cv.INTER_LINEAR)
    return code, base


def build_sequence(shape, exposure, bg):
    frames = []
    yc = np.arange(H, dtype="f8") + .5
    xc = np.arange(W, dtype="f8") + .5
    for j in range(FRAMES):
        alpha = coverage(shape, j, 0.0, exposure)
        rgb = np.rint(np.clip((1.0 - alpha[..., None]) * bg +
                              alpha[..., None] * FG, 0.0, 255.0)).astype("u1")
        lc, rc = bounds(shape, j, yc)
        inside = ((xc[None, :] >= lc[:, None]) &
                  (xc[None, :] < rc[:, None]))
        depth = np.where(inside, .80, .58).astype("f")
        pre = cv.resize(depth, (518, 294), interpolation=cv.INTER_AREA)
        now = Source.make(rgb, pre)
        code, base = inverse_and_base(shape, j, rgb)
        e = edges(now, code)
        frames.append(dict(now=now, code=code, base=base, e=e))
    return frames


def window_cols(center, half):
    c0 = np.floor(np.asarray(center, "f8")).astype("i4") - half
    cols = c0[:, None] + np.arange(2 * half + 1, dtype="i4")[None, :]
    if cols.min() < 0 or cols.max() >= W:
        raise ValueError("Crossing window escaped the eye image")
    return cols


def find_cross(profile, cols, level, side, anchor):
    x = cols.astype("f8") + .5
    a0 = profile[:, :-1].astype("f8")
    a1 = profile[:, 1:].astype("f8")
    if side == "left":
        ok = (a0 <= level) & (a1 >= level) & (a1 > a0)
    else:
        ok = (a0 >= level) & (a1 <= level) & (a0 > a1)
    den = np.where(ok, a1 - a0, 1.0)
    xc = x[:, :-1] + (level - a0) / den
    anchor = np.asarray(anchor, "f8")
    fallback = x[:, x.shape[1] // 2]
    anchor = np.where(np.isfinite(anchor), anchor, fallback)
    dist = np.abs(xc - anchor[:, None])
    dist[~ok] = np.inf
    idx = np.argmin(dist, axis=1)
    rows = np.arange(len(a0))
    best = dist[rows, idx]
    chosen = xc[rows, idx]
    out = np.full(len(a0), np.nan, "f8")
    good = np.isfinite(best)
    out[good] = chosen[good]
    return out


def view_alpha(view, eye, rows, cols):
    red = view[rows[:, None], eye * W + cols, 0].astype("f8")
    return np.clip((red - BG_R) / (FG_R - BG_R), 0.0, 1.0)


def zero_metrics():
    return {
        "center_abs": 0.0, "center_bias": 0.0, "center_n": 0,
        "jaggy": 0.0, "jaggy_n": 0,
        "width02_abs": 0.0, "width02_n": 0,
        "width08_abs": 0.0, "width08_n": 0,
        "disp_abs": 0.0, "disp_n": 0,
        "rgb_abs": 0.0, "rgb_n": 0, "rgb_pixels": 0,
        "attempted_center": 0, "valid_center": 0, "failed_center": 0,
        "truth_failed_center": 0,
        "attempted_width02": 0, "valid_width02": 0, "failed_width02": 0,
        "truth_failed_width02": 0,
        "attempted_width08": 0, "valid_width08": 0, "failed_width08": 0,
        "truth_failed_width08": 0,
        "attempted_disparity": 0, "valid_disparity": 0,
        "failed_disparity": 0, "truth_failed_disparity": 0,
        "attempted_crossings": 0, "valid_crossings": 0,
        "failed_crossings": 0, "truth_failed_crossings": 0,
    }


def measure_frame(views, tas, shape, j, bg):
    out = {m: zero_metrics() for m in METHODS}
    for m in METHODS:
        out[m]["attempted_center"] = 4 * NR
        out[m]["attempted_width02"] = 2 * NR
        out[m]["attempted_width08"] = 2 * NR
        out[m]["attempted_disparity"] = 2 * NR
        out[m]["attempted_crossings"] = 12 * NR

    rows = ROWS
    yc = rows.astype("f8") + .5
    lc, rc = bounds(shape, j, yc)
    edge_map = {"left": lc, "right": rc}
    tc = {side: {} for side in SIDES}
    for side in SIDES:
        for ei in range(2):
            expected = edge_map[side] + SHIFTS[ei]
            cols = window_cols(expected, SEARCH)
            profile = tas[ei][rows[:, None], cols]
            tc[side][ei] = {
                level: find_cross(profile, cols, level, side, expected)
                for level in LEVELS}

    vc = {m: {side: {} for side in SIDES} for m in METHODS}
    for m in METHODS:
        view = views[m]
        for side in SIDES:
            for ei in range(2):
                t = tc[side][ei]
                expected = edge_map[side] + SHIFTS[ei]
                center = np.where(np.isfinite(t[0.5]), t[0.5], expected)
                cols = window_cols(center, SEARCH)
                profile = view_alpha(view, ei, rows, cols)
                vc[m][side][ei] = {
                    level: find_cross(profile, cols, level, side, t[level])
                    for level in LEVELS}

    for m in METHODS:
        res = out[m]
        for side in SIDES:
            for ei in range(2):
                for level in LEVELS:
                    t = tc[side][ei][level]
                    v = vc[m][side][ei][level]
                    tv = np.isfinite(t)
                    vv = np.isfinite(v)
                    res["valid_crossings"] += int((tv & vv).sum())
                    res["failed_crossings"] += int((tv & ~vv).sum())
                    res["truth_failed_crossings"] += int((~tv).sum())

    for side in SIDES:
        for ei in range(2):
            t50 = tc[side][ei][0.5]
            tvalid = np.isfinite(t50)
            common = tvalid.copy()
            values = {}
            for m in METHODS:
                v = vc[m][side][ei][0.5]
                valid = np.isfinite(v)
                res = out[m]
                res["valid_center"] += int((tvalid & valid).sum())
                res["failed_center"] += int((tvalid & ~valid).sum())
                res["truth_failed_center"] += int((~tvalid).sum())
                common &= valid
                values[m] = v
            for m in METHODS:
                res = out[m]
                err = np.full(NR, np.nan, "f8")
                err[common] = values[m][common] - t50[common]
                e = err[common]
                res["center_abs"] += float(np.abs(e).sum(dtype=np.float64))
                res["center_bias"] += float(e.sum(dtype=np.float64))
                res["center_n"] += int(common.sum())
                trip = common[:-2] & common[1:-1] & common[2:]
                jvals = np.abs(err[2:] - 2.0 * err[1:-1] + err[:-2])[trip]
                res["jaggy"] += float(jvals.sum(dtype=np.float64))
                res["jaggy_n"] += int(trip.sum())

    for ei in range(2):
        for level, key in ((0.2, "width02"), (0.8, "width08")):
            tl = tc["left"][ei][level]
            tr = tc["right"][ei][level]
            tw_valid = np.isfinite(tl) & np.isfinite(tr)
            tw = tr - tl
            common = tw_valid.copy()
            widths = {}
            for m in METHODS:
                vl = vc[m]["left"][ei][level]
                vr = vc[m]["right"][ei][level]
                valid = np.isfinite(vl) & np.isfinite(vr)
                res = out[m]
                res["valid_" + key] += int((tw_valid & valid).sum())
                res["failed_" + key] += int((tw_valid & ~valid).sum())
                res["truth_failed_" + key] += int((~tw_valid).sum())
                common &= valid
                widths[m] = (vl, vr)
            for m in METHODS:
                vl, vr = widths[m]
                err = np.abs((vr - vl) - tw)[common]
                res = out[m]
                res[key + "_abs"] += float(err.sum(dtype=np.float64))
                res[key + "_n"] += int(common.sum())

    for side in SIDES:
        t0 = tc[side][0][0.5]
        t1 = tc[side][1][0.5]
        tvalid = np.isfinite(t0) & np.isfinite(t1)
        td = t0 - t1
        common = tvalid.copy()
        disps = {}
        for m in METHODS:
            v0 = vc[m][side][0][0.5]
            v1 = vc[m][side][1][0.5]
            valid = np.isfinite(v0) & np.isfinite(v1)
            res = out[m]
            res["valid_disparity"] += int((tvalid & valid).sum())
            res["failed_disparity"] += int((tvalid & ~valid).sum())
            res["truth_failed_disparity"] += int((~tvalid).sum())
            common &= valid
            disps[m] = (v0, v1)
        for m in METHODS:
            v0, v1 = disps[m]
            err = np.abs((v0 - v1) - td)[common]
            res = out[m]
            res["disp_abs"] += float(err.sum(dtype=np.float64))
            res["disp_n"] += int(common.sum())

    band = np.arange(-BAND, BAND + 1, dtype="i4")
    fg64 = FG.astype("f8")
    for side in SIDES:
        for ei in range(2):
            t50 = tc[side][ei][0.5]
            valid = np.isfinite(t50)
            mid = np.where(valid, np.rint(t50), 0.0).astype("i4")
            cols = mid[:, None] + band[None, :]
            inb = (cols[:, 0] >= 0) & (cols[:, -1] < W)
            valid &= inb
            safe = np.clip(cols, 0, W - 1)
            ta_band = tas[ei][rows[:, None], safe].astype("f8")[..., None]
            bg_band = bg[rows[:, None], safe, :].astype("f8")
            truth_rgb = (1.0 - ta_band) * bg_band + ta_band * fg64
            for m in METHODS:
                vband = views[m][rows[:, None], ei * W + safe, :].astype("f8")
                diff = np.abs(vband - truth_rgb)[valid]
                res = out[m]
                res["rgb_abs"] += float(diff.sum(dtype=np.float64))
                res["rgb_n"] += int(diff.size)
                res["rgb_pixels"] += int(valid.sum()) * len(band)
    return out


def flat_stats(stats):
    if not isinstance(stats, dict):
        raise ValueError("Mesh stats must be a flat numeric dict")
    out = {}
    for key, value in stats.items():
        if not isinstance(key, str):
            raise ValueError("Mesh stats keys must be strings")
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError("Mesh stats values must be numeric")
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError("Mesh stats values must be finite")
        out[key] = int(value) if isinstance(value, (int, np.integer)) else float(value)
    if "changed" not in out or "edges" not in out:
        raise ValueError("Mesh stats must include changed and edges")
    return out


def check_mesh(e, orig, cut, result, mask, raw_stats):
    if (not isinstance(result, np.ndarray) or result.shape != orig.shape or
            result.dtype != orig.dtype):
        raise ValueError("Mesh result must match orig shape and dtype")
    if (not isinstance(mask, np.ndarray) or mask.shape != orig.shape[:2] or
            mask.dtype != np.uint8):
        raise ValueError("Mesh mask must be uint8 Hx2W")
    if np.any(mask > 1):
        raise ValueError("Mesh mask must contain only 0 and 1")
    changed = np.any(result != orig, axis=2)
    if not np.array_equal(mask, changed.astype("u1")):
        raise ValueError("Mesh mask must equal any(result != orig, axis=2)")
    if (cut or len(e["x"]) == 0) and not np.array_equal(result, orig):
        raise ValueError("Mesh must leave orig byte-exact on cut or empty edges")
    stats = flat_stats(raw_stats)
    if stats["changed"] != int(mask.sum()):
        raise ValueError("Mesh stats changed must equal mask pixel count")
    if stats["edges"] != len(e["x"]):
        raise ValueError("Mesh stats edges must equal len(e['x'])")
    return stats


def snapshot(now, code, e, orig, past):
    arrays = [now.rgb, now.gray, now.depth, code, orig]
    arrays += [v for k, v in sorted(e.items()) if isinstance(v, np.ndarray)]
    arrays += [a for s in past for a in (s.rgb, s.gray, s.depth)]
    return tuple(sbs.sha(np.ascontiguousarray(a)) for a in arrays)


def mean(total, count):
    return None if count == 0 else float(total / count)


def count_fields():
    return (
        "center_n", "jaggy_n", "width02_n", "width08_n", "disp_n",
        "rgb_n", "rgb_pixels",
        "attempted_center", "valid_center", "failed_center",
        "truth_failed_center",
        "attempted_width02", "valid_width02", "failed_width02",
        "truth_failed_width02",
        "attempted_width08", "valid_width08", "failed_width08",
        "truth_failed_width08",
        "attempted_disparity", "valid_disparity", "failed_disparity",
        "truth_failed_disparity",
        "attempted_crossings", "valid_crossings", "failed_crossings",
        "truth_failed_crossings")


def frame_record(shape, ename, exposure, frame, method, st, view, base,
                 e, source_sha, orig_sha, truth_sha):
    rec = dict(
        shape=shape, exposure=exposure, blur=ename, frame=int(frame),
        method=method,
        center_mae=mean(st["center_abs"], st["center_n"]),
        center_bias=mean(st["center_bias"], st["center_n"]),
        width_abs_02=mean(st["width02_abs"], st["width02_n"]),
        width_abs_08=mean(st["width08_abs"], st["width08_n"]),
        jaggy=mean(st["jaggy"], st["jaggy_n"]),
        disparity_mae=mean(st["disp_abs"], st["disp_n"]),
        rgb_mae=mean(st["rgb_abs"], st["rgb_n"]))
    for key in count_fields():
        rec[key] = int(st[key])
    rec["changed_px"] = int(np.any(view != base, axis=2).sum())
    rec["edges"] = int(len(e["x"]))
    rec["source_sha"] = source_sha
    rec["orig_sha"] = orig_sha
    rec["truth_sha"] = truth_sha
    rec["rgb_sha"] = sbs.sha(np.ascontiguousarray(view))
    return rec


def module_hashes():
    out = {}
    for name in ("da2_p4mesh_slant.py", "da2_p4mesh.py", "da2_p4.py",
                 "da2_p5.py", "da2_p6.py", "da2_history.py",
                 "da2_history_control.py"):
        path = SCRIPT.with_name(name)
        if path.exists():
            out[name] = sbs.sha(path.read_bytes())
    return out


def evaluate(out):
    cv.setNumThreads(1)
    from da2_p4mesh import Renderer as MeshRenderer

    bg = make_background()
    records = []
    accum = {}
    mesh_stats_total = Counter()
    for shape in SHAPES:
        for ename, exposure in EXPOSURES:
            frames = build_sequence(shape, exposure, bg)
            p4r = P4Renderer()
            p5r = P5Renderer()
            p6r = P6Renderer()
            mesh_r = MeshRenderer()
            past = deque(maxlen=4)
            for i, fr in enumerate(frames):
                now = fr["now"]
                code = fr["code"]
                base = fr["base"]
                e = fr["e"]
                cut = i == 0
                future = [frames[k]["now"] for k in range(i + 1, min(i + 4, FRAMES))]
                _, _, p4, trace, _ = p4r.render(
                    now, code, e, base, list(past), future, cut)
                if p4.shape != base.shape or p4.dtype != np.uint8:
                    raise ValueError("P4 output must match 518 RGB")
                donors = {k: trace[k] for k in ("row", "col", "age")}
                clean, _, _, _ = p5r.render(
                    now, code, e, p4, donors, list(past), cut)
                if clean.shape != base.shape or clean.dtype != np.uint8:
                    raise ValueError("P5 clean output must match P4 RGB")
                p6, _, _ = p6r.render(
                    now, code, e, base, p4, clean, donors, list(past), cut)
                if p6.shape != base.shape or p6.dtype != np.uint8:
                    raise ValueError("P6 output must match clean RGB")
                mesh_past = list(past)
                before = snapshot(now, code, e, base, mesh_past)
                mesh, mask, raw_stats = mesh_r.render(
                    now, code, e, base, mesh_past, cut)
                after = snapshot(now, code, e, base, mesh_past)
                if before != after:
                    raise ValueError("Mesh mutated an input")
                mesh_stats = check_mesh(e, base, cut, mesh, mask, raw_stats)

                if i >= 1:
                    tas = [coverage(shape, i, NEAR, exposure),
                           coverage(shape, i, -NEAR, exposure)]
                    views = {"518": base, "p4": p4, "clean": clean,
                             "p6": p6, "mesh": mesh}
                    fm = measure_frame(views, tas, shape, i, bg)
                    source_sha = sbs.sha(now.rgb)
                    orig_sha = sbs.sha(base)
                    truth_sha = sbs.sha(np.ascontiguousarray(np.stack(tas)))
                    mesh_stats_total.update(mesh_stats)
                    for method in METHODS:
                        st = fm[method]
                        rec = frame_record(
                            shape, ename, exposure, i, method, st,
                            views[method], base, e, source_sha, orig_sha,
                            truth_sha)
                        records.append(rec)
                        key = (shape, ename, method)
                        if key not in accum:
                            acc = dict(shape=shape, blur=ename,
                                       exposure=exposure, method=method,
                                       frames=0, **zero_metrics())
                            accum[key] = acc
                        acc = accum[key]
                        acc["frames"] += 1
                        for k, v in st.items():
                            if isinstance(v, float):
                                acc[k] = acc.get(k, 0.0) + float(v)
                            else:
                                acc[k] = acc.get(k, 0) + int(v)
                past.appendleft(now)

    results = []
    for shape in SHAPES:
        for ename, exposure in EXPOSURES:
            for method in METHODS:
                a = accum[(shape, ename, method)]
                r = dict(
                    shape=shape, exposure=exposure, blur=ename,
                    method=method, frames=int(a["frames"]),
                    center_mae=mean(a["center_abs"], a["center_n"]),
                    center_bias=mean(a["center_bias"], a["center_n"]),
                    width_abs_02=mean(a["width02_abs"], a["width02_n"]),
                    width_abs_08=mean(a["width08_abs"], a["width08_n"]),
                    jaggy=mean(a["jaggy"], a["jaggy_n"]),
                    disparity_mae=mean(a["disp_abs"], a["disp_n"]),
                    rgb_mae=mean(a["rgb_abs"], a["rgb_n"]))
                for key in count_fields():
                    r[key] = int(a[key])
                results.append(r)

    config = dict(
        shapes=list(SHAPES), exposures=[dict(blur=b, exposure=e) for b, e in EXPOSURES],
        methods=list(METHODS), frames=FRAMES, motion_px=MOTION,
        center=CENTER, width=WIDTH, disparity_px=DISP, ramp_px=RAMP,
        near_shift=NEAR, far_shift=0.0, slope=SLOPE,
        wave_amplitude=WAVE_AMP, wave_period=WAVE_PERIOD, wave_phase=80.0,
        bg_r=BG_R, fg_r=FG_R, fg_rgb=[float(v) for v in FG],
        rows=[int(ROWS[0]), int(ROWS[-1])], search_px=SEARCH, band_px=BAND,
        levels=list(LEVELS), quadrature_y=NY)
    shape_defs = {
        "pos": "center = 960 + motion + 0.37*(y - 540), width 300",
        "neg": "center = 960 + motion - 0.37*(y - 540), width 300",
        "wave": "center = 960 + motion + 24*sin(2*pi*(y - 80)/320), width 300",
    }
    metrics = dict(
        center_mae="mean abs interpolated alpha=0.5 crossing error vs truth",
        center_bias="mean signed alpha=0.5 crossing error vs truth",
        width_abs_02="mean abs width error at alpha=0.2 vs truth",
        width_abs_08="mean abs width error at alpha=0.8 vs truth",
        jaggy="mean abs second vertical difference of center error, not contour",
        disparity_mae="mean abs left-eye minus right-eye center disparity error vs truth",
        rgb_mae="mean abs RGB error vs float ground truth in truth-centered +/-20px bands",
        common_support=("truth valid and every method's interpolated crossing valid "
                        "at the same side, eye, row and level; RGB bands are the same "
                        "truth-centered pixels for every method"),
        red_alpha="alpha = (R - 30) / 200; foreground R=230, background R=30",
    )
    provenance = dict(
        script=sbs.sha(SCRIPT.read_bytes()),
        modules=module_hashes(),
        config_sha=sbs.sha(json.dumps(config, sort_keys=True).encode()),
        background_sha=sbs.sha(np.ascontiguousarray(bg)),
        evaluated_frames=list(range(1, FRAMES)),
        warmup_frame=0)
    summary = dict(
        experiment="da2_p4mesh_slant",
        config=config,
        shape_definitions=shape_defs,
        metric_definitions=metrics,
        rows=dict(start=int(ROWS[0]), end=int(ROWS[-1]), count=int(NR)),
        results=results,
        mesh_stats={k: (int(v) if isinstance(v, int) else float(v))
                    for k, v in sorted(mesh_stats_total.items())},
        provenance=provenance)

    dest = out / "reports" / "slant"
    dest.mkdir(parents=True, exist_ok=True)
    csv_file(dest / "frames.csv", records)
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("slant", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    evaluate(args.out)
