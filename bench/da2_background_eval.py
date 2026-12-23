"""Three-way E4 518 background-anchor evaluation with direct drag measurement.

Proxy and limitations: background-drag probes are fixed original reveal-eye
coordinates 6..32 px behind detected edges, mapped through the original code
and tracked by independent sparse forward-backward LK on source gray from the
current frame to the previous frame. Points are accepted only when FB error is
small, both pre-limit surfaces are background depth and agree, the source
patch is textured, RGB patch photometry agrees, the frame is not a cut, and
points/projections stay on screen. Candidate maps never influence selection.
Residual is the observed horizontal reveal-eye displacement (project with each
arm's own code per frame on matched source coordinates) minus source motion
plus remote background projection change (original code, 45..65 px behind the
edge, same eye, same source flow). Stable/moving uses a 0.5 px source-flow
threshold; high-relative-motion uses a separate foreground LK probe with
foreground-background relative motion >= 2 px. The second eye is measured as a
separate control. This is a finite-sample proxy: LK, occlusion, depth/photometric
gates, perspective/depth changes and projection search limits all limit it.
"""
import argparse
import json
import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_contour_eval as ev
import da2_p6_eval as p6e
import da2_slope_eval as se
from da2_history import H, W, Source, edges, project, sbs
from da2_history_eval import Score, compare
from da2_p3_eval import automated

NAMES = ("518", "spatial", "temporal")
PAIRED = ("index", "source", "input", "depth", "shift", "conv", "before", "cut")
DRAG = ("bg_stable_abs_residual_px", "bg_moving_abs_residual_px",
        "bg_high_rel_abs_residual_px", "bg_control_stable_abs_residual_px",
        "bg_control_moving_abs_residual_px", "bg_control_high_rel_abs_residual_px")
REQUIRED = tuple(dict.fromkeys((*se.REQUIRED, *DRAG)))
DRAG_FRAME = ("drag_stable_px", "drag_moving_px", "drag_high_rel_px",
              "drag_control_stable_px", "drag_control_moving_px",
              "drag_control_high_rel_px")
D_OFF = np.arange(6, 33, 2, dtype="f")
D_REMOTE = np.array([45., 50., 55., 60., 65.], "f")
STABLE_PX = 0.5
HIGH_REL_PX = 2.0
SRC_MARGIN = 16
OUT_MARGIN = 48
LOCAL_MARGIN = 32
SCRIPT = Path(__file__).resolve()


def _candidate_replay(root, key):
    folder = Path(root) / key / "518"
    path = folder / "replay.json"
    data = json.loads(path.read_text())
    frames, start = data.get("frames"), data.get("start")
    if (not isinstance(start, int) or isinstance(start, bool) or start < 0
            or not isinstance(frames, list) or not frames):
        raise ValueError(f"Invalid replay manifest at {path}")
    if data.get("width") != 518 or data.get("context") != sbs.E4_HASHES[518]:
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
        for name in ("visible_pairs", "fold_pairs", "inner_fold_pairs",
                     "extreme_pairs", "nonlocal_rgb"):
            se._number(row.get(name), f"{name} at {path}:{i}", integer=True)
        for name in ("span_px", "min_dx", "max_dx"):
            se._number(row.get(name), f"{name} at {path}:{i}")
        se._number(row.get("shift"), f"shift at {path}:{i}")
        se._number(row.get("conv"), f"conv at {path}:{i}")
        if not isinstance(row.get("cut"), bool):
            raise ValueError(f"Invalid cut flag in {path}:{i}")
    return folder, data, sbs.sha(path.read_bytes())


def _check_pair(base, out, key):
    bfolder, bmeta, bsha = se._replay(base, key)
    if bmeta.get("variant") != "518":
        raise ValueError(f"{key}: expected original 518 variant")
    bkeys = set(bmeta) - {"frames"}
    folders, shas, bgs, cmetas = {}, {}, {}, {}
    for arm in ("spatial", "temporal"):
        cfolder, cmeta, csha = _candidate_replay(out / arm, key)
        if cmeta.get("variant") != "518":
            raise ValueError(f"{key}/{arm}: expected variant 518")
        ckeys = set(cmeta) - {"frames"}
        if bkeys - ckeys:
            raise ValueError(f"{key}/{arm}: missing metadata {sorted(bkeys - ckeys)}")
        if ckeys - bkeys != {"background"}:
            raise ValueError(f"{key}/{arm}: unexpected metadata {sorted(ckeys - bkeys)}")
        for name in bkeys:
            if bmeta[name] != cmeta[name]:
                raise ValueError(f"{key}/{arm}: mismatched metadata field {name}")
        bg = cmeta.get("background")
        if not isinstance(bg, dict) or bg.get("variant") != arm:
            raise ValueError(f"{key}/{arm}: invalid background metadata")
        prov = bg.get("provenance")
        if prov is None:
            prov = {k: v for k, v in bg.items() if k != "variant"}
        if not prov:
            raise ValueError(f"{key}/{arm}: missing background provenance")
        if len(cmeta["frames"]) != len(bmeta["frames"]):
            raise ValueError(f"{key}/{arm}: frame count mismatch")
        for i, (rb, rc) in enumerate(zip(bmeta["frames"], cmeta["frames"], strict=True)):
            for name in PAIRED:
                if rb[name] != rc[name]:
                    raise ValueError(f"{key}/{arm}:{i} paired mismatch on {name}")
        folders[arm], shas[arm], bgs[arm] = cfolder, csha, bg
        cmetas[arm] = cmeta
    info = dict(
        frames=len(bmeta["frames"]), start=int(bmeta["start"]), fps=bmeta["fps"],
        video=Path(bmeta["video"]).name, context=bmeta["context"],
        replay_sha={NAMES[0]: bsha, **shas}, variant={name: "518" for name in NAMES},
        background=bgs, extra_metadata={arm: {"background": bgs[arm]} for arm in bgs})
    return bfolder, folders, cmetas, bmeta, info


def _dx_bounds(code):
    eye = code.reshape(H, 2, W).astype(np.int32)
    d = np.diff(eye, axis=2)
    scale = W / 655350.0
    return 1.0 + float(d.min()) * scale, 1.0 + float(d.max()) * scale


def _check_code(base, cand, key, arm, i, base_dx=None, cand_dx=None,
                changed=None):
    base_dx = _dx_bounds(base) if base_dx is None else base_dx
    cand_dx = _dx_bounds(cand) if cand_dx is None else cand_dx
    for label, (lo, hi) in (("base", base_dx), ("candidate", cand_dx)):
        if lo < 0.5 - 1e-9 or hi > 2.0 + 1e-9:
            raise ValueError(f"{key}/{arm}:{i} {label} monotonic bounds violated")
    if changed is None:
        changed = cand != base
    changed = changed.reshape(H, 2, W)
    if changed[:, :, :81].any() or changed[:, :, W - 80:].any():
        raise ValueError(f"{key}/{arm}:{i} changes within 80px horizontal border")


def _stereo(code, base, dx_bounds=None, changed_px=None):
    disp = ev.parallax(code, se.POINTS)
    if not np.isfinite(disp).all():
        raise ValueError("Non-finite full-frame parallax")
    p05, p95 = np.percentile(disp, [5, 95])
    lo, hi = _dx_bounds(code) if dx_bounds is None else dx_bounds
    if changed_px is None:
        changed_px = int(np.count_nonzero(code != base))
    return dict(
        parallax_n=int(disp.size), parallax_p05_px=float(p05),
        parallax_p95_px=float(p95), parallax_p95_p05_px=float(p95 - p05),
        parallax_abs_mean_px=float(np.abs(disp).mean()),
        parallax_mean_px=float(disp.mean()), parallax_min_px=float(disp.min()),
        parallax_max_px=float(disp.max()), min_dx=float(lo),
        max_dx=float(hi), code_changed_px=int(changed_px),
        code_changed_frac=float(changed_px) / float(code.size))


def _summarize_stereo(rows):
    if not rows:
        return dict(frames=0)
    out = dict(frames=len(rows))
    for name in ("parallax_p95_p05_px", "parallax_abs_mean_px", "parallax_p05_px",
                 "parallax_p95_px", "parallax_mean_px", "parallax_min_px",
                 "parallax_max_px", "min_dx", "max_dx", "code_changed_frac"):
        vals = [r[name] for r in rows]
        out[name + "_mean"] = float(np.mean(vals))
        out[name + "_median"] = float(np.median(vals))
    out["min_dx_min"] = float(min(r["min_dx"] for r in rows))
    out["max_dx_max"] = float(max(r["max_dx"] for r in rows))
    out["parallax_n"] = int(sum(r["parallax_n"] for r in rows))
    out["code_changed_px"] = int(sum(r["code_changed_px"] for r in rows))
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
    caveats.extend([
        "samples are shared equally by all arms; temporal metrics skip initial/cut frames",
        "stripe/new-seam proxies use fixed paired probe bands on original edges",
        "background drag is a finite-sample LK/depth/photometric proxy; stable<0.5px, "
        "high-relative-motion>=2px; remote uses original code 45..65px away same eye",
        "second eye is a control measured on the same selected points when on screen"])
    return dict(
        results=results, samples=samples, sample_counts_equal=True,
        stereo={name: _summarize_stereo(stereo_rows[name]) for name in NAMES},
        caveats=caveats)


def _bilinear(image, x, y):
    x = np.asarray(x, "f")
    y = np.asarray(y, "f")
    h, w = image.shape[:2]
    x0 = np.clip(np.floor(x).astype(np.int32), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int32), 0, h - 2)
    fx = x - x0
    fy = y - y0
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a = image[y0, x0].astype("f")
    b = image[y0, x0 + 1].astype("f")
    c = image[y0 + 1, x0].astype("f")
    d = image[y0 + 1, x0 + 1].astype("f")
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)


def _code_offset(code, q, y, eye):
    q, y, eye = np.broadcast_arrays(np.asarray(q, "f"), np.asarray(y, "i4"),
                                    np.asarray(eye, "i4"))
    q0 = np.clip(np.floor(q).astype("i4"), 0, W - 2)
    f = q - q0
    idx = eye * W + q0
    a = code[y, idx].astype("f")
    b = code[y, idx + 1].astype("f")
    return ((1 - f) * a + f * b) / 65535.0 * 192.0 - 96.0


def _project_row(code, x, y, eye):
    x, y, eye = np.broadcast_arrays(np.asarray(x, "f"), np.asarray(y, "f"),
                                    np.asarray(eye, "i4"))
    y0 = np.floor(y).astype("i4")
    fy = y - y0
    y0 = np.clip(y0, 0, H - 2)
    p0 = project(code, x, y0, eye)
    if np.all(fy == 0):
        return p0
    p1 = project(code, x, y0 + 1, eye)
    return (1 - fy) * p0 + fy * p1


def _lk_flow(now, prev, px, py):
    if not len(px):
        return np.empty((0, 2), "f"), np.empty(0, bool)
    p = np.stack([px, py], axis=1).astype("f").reshape(-1, 1, 2)
    opt = dict(winSize=(21, 21), maxLevel=3)
    q, sf, ef = cv.calcOpticalFlowPyrLK(now.gray, prev.gray, p, None, **opt)
    back, sb, eb = cv.calcOpticalFlowPyrLK(prev.gray, now.gray, q, None, **opt)
    q0, b0 = q[:, 0], back[:, 0]
    ok = (sf[:, 0] * sb[:, 0] > 0) & (ef[:, 0] < 15.0) & (eb[:, 0] < 15.0)
    ok &= np.linalg.norm(b0 - p[:, 0], axis=1) < 0.75
    ok &= np.isfinite(q0).all(axis=1)
    return q0, ok


def _patch_diff(now, prev, px, py, qx, qy):
    acc = np.zeros(len(px), "f")
    mx = np.zeros(len(px), "f")
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            a = _bilinear(now.rgb, px + dx, py + dy)
            b = _bilinear(prev.rgb, qx + dx, qy + dy)
            d = np.abs(a - b).mean(axis=1)
            acc += d
            np.maximum(mx, d, out=mx)
    return acc / 25.0, mx


def _texture_range(rgb):
    k = np.ones((5, 5), "u1")
    out = None
    for c in range(3):
        ch = rgb[..., c]
        r = (cv.dilate(ch, k) - cv.erode(ch, k)).astype("f")
        out = r if out is None else np.maximum(out, r)
    return out


def _empty_drag():
    counts = dict(drag_n_stable=0, drag_n_moving=0, drag_n_high_rel=0,
                  drag_n_control_stable=0, drag_n_control_moving=0,
                  drag_n_control_high_rel=0, drag_n_total=0)
    frame = {}
    for name in NAMES:
        row = {k: None for k in DRAG_FRAME}
        row.update(counts)
        frame[name] = row
    return dict(samples=[], frame=frame)


def _drag_measure(now, prev, e, codes, prev_codes):
    ne = len(e["x"])
    if ne == 0:
        return _empty_drag()
    s_e = e["s"].astype("f")
    y_e = e["y"].astype("i4")
    eye_e = e["eye"].astype("i4")
    front_e = e["front"].astype("f")
    far_e = e["far"].astype("f")
    near_e = e["near"].astype("f")

    nd = len(D_OFF)
    P = dict(
        s=np.repeat(s_e, nd), eye=np.repeat(eye_e, nd), y=np.repeat(y_e, nd),
        front=np.repeat(front_e, nd), far=np.repeat(far_e, nd),
        near=np.repeat(near_e, nd), edge_id=np.repeat(np.arange(ne), nd),
        dd=np.tile(D_OFF, ne))
    P["q"] = P["front"] - P["s"] * P["dd"]

    def apply(mask):
        if not mask.any():
            return False
        for k in list(P):
            P[k] = P[k][mask]
        return True

    if not apply((P["q"] > OUT_MARGIN) & (P["q"] < W - 1 - OUT_MARGIN)
                 & (P["y"] > SRC_MARGIN) & (P["y"] < H - 1 - SRC_MARGIN)):
        return _empty_drag()
    P["x_cur"] = P["q"] + _code_offset(codes[0], P["q"], P["y"], P["eye"])
    if not apply((P["x_cur"] > SRC_MARGIN) & (P["x_cur"] < W - 1 - SRC_MARGIN)):
        return _empty_drag()
    P["z_cur"] = _bilinear(now.depth, P["x_cur"], P["y"].astype("f"))
    P["limit"] = P["far"] + 0.30 * (P["near"] - P["far"])
    if not apply((P["z_cur"] < P["limit"]) & (P["z_cur"] > P["far"] - 0.085)):
        return _empty_drag()
    rng = _texture_range(now.rgb)
    if not apply(_bilinear(rng, P["x_cur"], P["y"].astype("f")) >= 14.0):
        return _empty_drag()

    p_prev, lk_ok = _lk_flow(now, prev, P["x_cur"], P["y"].astype("f"))
    P["px_prev"], P["py_prev"] = p_prev[:, 0], p_prev[:, 1]
    if not apply(lk_ok & (P["px_prev"] > SRC_MARGIN) & (P["px_prev"] < W - 1 - SRC_MARGIN)
                 & (P["py_prev"] > SRC_MARGIN) & (P["py_prev"] < H - 1 - SRC_MARGIN)):
        return _empty_drag()
    P["z_prev"] = _bilinear(prev.depth, P["px_prev"], P["py_prev"])
    if not apply((P["z_prev"] < P["limit"]) & (P["z_prev"] > P["far"] - 0.085)
                 & (np.abs(P["z_prev"] - P["z_cur"]) < 0.06)):
        return _empty_drag()
    md, mxd = _patch_diff(now, prev, P["x_cur"], P["y"].astype("f"),
                          P["px_prev"], P["py_prev"])
    if not apply((md < 8.0) & (mxd < 24.0)):
        return _empty_drag()

    dx_src = P["x_cur"] - P["px_prev"]
    dy_src = P["y"].astype("f") - P["py_prev"]
    bg_speed = np.hypot(dx_src, dy_src)
    stable = bg_speed < STABLE_PX
    moving = ~stable

    fg_x = e["x"].astype("f") + s_e * 12.0
    fg_y = y_e.astype("f")
    fx = np.clip(fg_x, 0, W - 1)
    fy = np.clip(fg_y, 0, H - 1)
    fg_ok = ((fg_x > SRC_MARGIN) & (fg_x < W - 1 - SRC_MARGIN)
             & (fg_y > SRC_MARGIN) & (fg_y < H - 1 - SRC_MARGIN))
    z_fg = _bilinear(now.depth, fx, fy)
    fg_ok &= ((z_fg > near_e - 0.30 * (near_e - far_e))
              & (z_fg < near_e + 0.085)
              & (_bilinear(rng, fx, fy) >= 10.0))
    fg_prev, fg_lk = _lk_flow(now, prev, fx, fy)
    fg_ok &= fg_lk & (fg_prev[:, 0] > SRC_MARGIN) & (fg_prev[:, 0] < W - 1 - SRC_MARGIN)
    fg_ok &= (fg_prev[:, 1] > SRC_MARGIN) & (fg_prev[:, 1] < H - 1 - SRC_MARGIN)
    fg_prev = np.nan_to_num(fg_prev, copy=False)
    fgp_x = np.clip(fg_prev[:, 0], 0, W - 1)
    fgp_y = np.clip(fg_prev[:, 1], 0, H - 1)
    z_fg_prev = _bilinear(prev.depth, fgp_x, fgp_y)
    fg_ok &= ((z_fg_prev > near_e - 0.30 * (near_e - far_e))
              & (z_fg_prev < near_e + 0.085)
              & (np.abs(z_fg_prev - z_fg) < 0.06))
    fg_md, fg_mx = _patch_diff(now, prev, fx, fy, fgp_x, fgp_y)
    fg_ok &= (fg_md < 8.0) & (fg_mx < 24.0)
    fg_flow = np.stack([fg_prev[:, 0] - fx, fg_prev[:, 1] - fy], axis=1)
    bg_flow = np.stack([P["px_prev"] - P["x_cur"], P["py_prev"] - P["y"].astype("f")], axis=1)
    rel_speed = np.linalg.norm(fg_flow[P["edge_id"]] - bg_flow, axis=1)
    high_rel = fg_ok[P["edge_id"]] & (rel_speed >= HIGH_REL_PX)
    P["stable"], P["moving"], P["high_rel"] = stable, moving, high_rel

    # Remote background projection change: original code, 45..65px away, same eye, same flow.
    def remote(front_edge, eye_edge, eye_pt):
        q_rem = front_edge[:, None] - s_e[:, None] * D_REMOTE[None, :]
        x_rem = q_rem + _code_offset(codes[0], q_rem, y_e[:, None], eye_edge[:, None])
        edge_ok = ((q_rem > 8) & (q_rem < W - 9)
                   & (x_rem > SRC_MARGIN) & (x_rem < W - 1 - SRC_MARGIN))
        q_pt = q_rem[P["edge_id"]]
        x_pt = x_rem[P["edge_id"]]
        ok = edge_ok[P["edge_id"]]
        y_cur = np.broadcast_to(P["y"].astype("f")[:, None], q_pt.shape)
        x_prev = x_pt - dx_src[:, None]
        y_prev = y_cur - dy_src[:, None]
        ok &= ((x_prev > SRC_MARGIN) & (x_prev < W - 1 - SRC_MARGIN)
               & (y_prev > SRC_MARGIN) & (y_prev < H - 1 - SRC_MARGIN))
        zc = _bilinear(now.depth, x_pt, y_cur)
        zp = _bilinear(prev.depth, x_prev, y_prev)
        far_pt = P["far"][:, None]
        lim_pt = P["limit"][:, None]
        ok &= ((zc < lim_pt) & (zc > far_pt - 0.085)
               & (zp < lim_pt) & (zp > far_pt - 0.085)
               & (np.abs(zp - zc) < 0.06))
        eye_arr = np.broadcast_to(eye_pt[:, None], q_pt.shape)
        qp = _project_row(prev_codes[0], x_prev.ravel(), y_prev.ravel(),
                          eye_arr.ravel()).reshape(q_pt.shape)
        ok &= np.isfinite(qp) & (qp > 2) & (qp < W - 3)
        cnt = ok.sum(1)
        disp = np.where(ok, q_pt - qp, 0.0).sum(1) / np.maximum(cnt, 1)
        return disp, cnt > 0

    front_ctrl = project(codes[0], e["x"].astype("f"), y_e, 1 - eye_e)
    exp_rev, ok_rev = remote(front_e, eye_e, P["eye"])
    exp_ctrl, ok_ctrl = remote(front_ctrl, 1 - eye_e, 1 - P["eye"])
    P["exp_rev"], P["exp_ctrl"], P["ok_ctrl"] = exp_rev, exp_ctrl, ok_ctrl
    q_cur0 = _project_row(codes[0], P["x_cur"], P["y"].astype("f"), P["eye"])
    q_prev0 = _project_row(prev_codes[0], P["px_prev"], P["py_prev"], P["eye"])
    local_ok = (ok_rev & (q_cur0 > LOCAL_MARGIN) & (q_cur0 < W - 1 - LOCAL_MARGIN)
                & (q_prev0 > LOCAL_MARGIN) & (q_prev0 < W - 1 - LOCAL_MARGIN))
    if not apply(local_ok):
        return _empty_drag()

    y_cur = P["y"].astype("f")
    eye = P["eye"]
    ctrl_eye = 1 - eye
    qc_cur0 = _project_row(codes[0], P["x_cur"], y_cur, ctrl_eye)
    qc_prev0 = _project_row(prev_codes[0], P["px_prev"], P["py_prev"], ctrl_eye)
    ctrl_ok = (P["ok_ctrl"] & (qc_cur0 > LOCAL_MARGIN) & (qc_cur0 < W - 1 - LOCAL_MARGIN)
               & (qc_prev0 > LOCAL_MARGIN) & (qc_prev0 < W - 1 - LOCAL_MARGIN))

    n = len(P["q"])
    res_rev = np.empty((len(NAMES), n), "f")
    res_ctrl = np.empty((len(NAMES), n), "f")
    for ai in range(len(NAMES)):
        qc = _project_row(codes[ai], P["x_cur"], y_cur, eye)
        qp = _project_row(prev_codes[ai], P["px_prev"], P["py_prev"], eye)
        res_rev[ai] = (qc - qp) - P["exp_rev"]
        cc = _project_row(codes[ai], P["x_cur"], y_cur, ctrl_eye)
        cp = _project_row(prev_codes[ai], P["px_prev"], P["py_prev"], ctrl_eye)
        res_ctrl[ai] = (cc - cp) - P["exp_ctrl"]
    if not (np.isfinite(res_rev).all() and np.isfinite(res_ctrl).all()):
        raise ValueError("Non-finite background drag residual")

    stable = P["stable"]
    moving = P["moving"]
    high_rel = P["high_rel"]
    masks = [(DRAG[0], res_rev, stable), (DRAG[1], res_rev, moving),
             (DRAG[2], res_rev, high_rel),
             (DRAG[3], res_ctrl, stable & ctrl_ok),
             (DRAG[4], res_ctrl, moving & ctrl_ok),
             (DRAG[5], res_ctrl, high_rel & ctrl_ok)]
    samples = [(name, arr, mask) for name, arr, mask in masks if mask.any()]

    counts = dict(
        drag_n_stable=int(stable.sum()), drag_n_moving=int(moving.sum()),
        drag_n_high_rel=int(high_rel.sum()),
        drag_n_control_stable=int((stable & ctrl_ok).sum()),
        drag_n_control_moving=int((moving & ctrl_ok).sum()),
        drag_n_control_high_rel=int((high_rel & ctrl_ok).sum()),
        drag_n_total=int(n))

    def mean_abs(arr, mask):
        return float(np.abs(arr[mask]).mean()) if mask.any() else None

    frame = {}
    for ai, name in enumerate(NAMES):
        row = dict(
            drag_stable_px=mean_abs(res_rev[ai], stable),
            drag_moving_px=mean_abs(res_rev[ai], moving),
            drag_high_rel_px=mean_abs(res_rev[ai], high_rel),
            drag_control_stable_px=mean_abs(res_ctrl[ai], stable & ctrl_ok),
            drag_control_moving_px=mean_abs(res_ctrl[ai], moving & ctrl_ok),
            drag_control_high_rel_px=mean_abs(res_ctrl[ai], high_rel & ctrl_ok))
        row.update(counts)
        frame[name] = row
    return dict(samples=samples, frame=frame)


def evaluate(base, out, key):
    base, out = Path(base), Path(out)
    bfolder, folders, cmetas, bmeta, info = _check_pair(base, out, key)
    count = len(bmeta["frames"])
    score, drag_score = Score(NAMES), Score(NAMES)
    stereo_rows = {name: [] for name in NAMES}
    records = []
    changes = {name: dict(frames=0, code_changed_px=0, rgb_changed_px=0,
                          max_code_delta=0) for name in NAMES}
    history, prev = deque(maxlen=6), None
    prev_frame = None
    old_names = p6e.NAMES
    p6e.NAMES = NAMES
    try:
        source = sbs.frames(Path(bmeta["video"]), bmeta["start"], count)
        for i in range(count):
            try:
                rgb, rate = next(source)
            except StopIteration as exc:
                raise ValueError(f"{key}: incomplete source stream") from exc
            rb = bmeta["frames"][i]
            if rate != bmeta["fps"] or sbs.sha(rgb) != rb["source"]:
                raise ValueError(f"{key}:{i} source frame mismatch")
            bpix, bcode, bpre = se._read_capture(bfolder, rb, i)
            base_dx = _dx_bounds(bcode)
            dxs = {NAMES[0]: base_dx}
            rgb_counts = {NAMES[0]: 0}
            code_counts = {NAMES[0]: 0}
            max_deltas = {NAMES[0]: 0}
            captures = {}
            for arm in ("spatial", "temporal"):
                rc = cmetas[arm]["frames"][i]
                cpix, ccode, cpre = se._read_capture(folders[arm], rc, i)
                if not np.array_equal(cpre, bpre):
                    raise ValueError(f"{key}/{arm}:{i} paired pre-limit surface differs")
                changed = ccode != bcode
                cand_dx = _dx_bounds(ccode)
                _check_code(bcode, ccode, key, arm, i, base_dx, cand_dx, changed)
                rgb_diff = np.any(cpix != bpix, axis=2)
                if np.any(rgb_diff & ~changed):
                    raise ValueError(f"{key}/{arm}:{i} RGB changed outside changed code")
                dxs[arm] = cand_dx
                rgb_counts[arm] = int(np.count_nonzero(rgb_diff))
                code_counts[arm] = int(np.count_nonzero(changed))
                if code_counts[arm]:
                    max_deltas[arm] = int(np.abs(
                        ccode[changed].astype("i4") - bcode[changed].astype("i4")).max())
                else:
                    max_deltas[arm] = 0
                captures[arm] = (cpix, ccode)
            spix, scode = captures["spatial"]
            tpix, tcode = captures["temporal"]
            views = (bpix, spix, tpix)
            codes = (bcode, scode, tcode)
            cut = bool(rb["cut"])
            if cut:
                history.clear()
                prev = None
            now = Source.make(rgb, bpre)
            e = edges(now, bcode)
            mask = se._probe_mask(bcode, e)
            e_compare = dict(e)
            e_compare["age"] = np.zeros(len(e["x"]), "u1")
            metrics = compare(now, bcode, views, e_compare, mask, history, prev,
                              names=NAMES)
            automated(now, bcode, views, e,
                      None if prev is None else (history[0], prev[1], prev[0]), metrics)
            p6e._add_width_mae(metrics, now, bcode, views, e)
            p6e._add_texture(metrics, now, bcode, views, e)
            stripe_detail = p6e._add_stripes(metrics, views, bcode, e)
            row_metrics = metrics.rows()

            stereo = {name: _stereo(codes[j], bcode, dxs[name], code_counts[name])
                      for j, name in enumerate(NAMES)}
            frame_drag = _empty_drag()["frame"]
            if prev_frame is not None and not cut and rb["index"] == prev_frame["index"] + 1:
                drag = _drag_measure(now, prev_frame["now"], e, codes, prev_frame["codes"])
                for metric, arr, m in drag["samples"]:
                    drag_score.add(metric, np.abs(arr), m)
                frame_drag = drag["frame"] if drag["samples"] else _empty_drag()["frame"]
            rgb_changed = {name: rgb_counts[name] for name in NAMES}
            code_changed = {name: code_counts[name] for name in NAMES}
            max_delta = {name: max_deltas[name] for name in NAMES}
            for j, name in enumerate(NAMES):
                changes[name]["frames"] += 1
                changes[name]["code_changed_px"] += code_changed[name]
                changes[name]["rgb_changed_px"] += rgb_changed[name]
                changes[name]["max_code_delta"] = max(
                    changes[name]["max_code_delta"], max_delta[name])
                rec = dict(
                    key=key, frame=rb["index"], variant=name, cut=cut,
                    shift=rb["shift"], conv=rb["conv"],
                    **row_metrics[name],
                    **{f"n_{k}": int(v) for k, v in metrics.count.items()},
                    **stripe_detail[name], **stereo[name],
                    rgb_changed_px=rgb_changed[name],
                    rgb_changed_frac=rgb_changed[name] / float(H * 2 * W),
                    max_code_delta=max_delta[name],
                    **frame_drag[name])
                records.append(rec)
                stereo_rows[name].append(stereo[name])
            score.join(metrics)
            history.appendleft(now)
            prev = views, bcode, mask
            prev_frame = dict(now=now, codes=codes, index=rb["index"])
    finally:
        p6e.NAMES = old_names
    score.join(drag_score)
    report = _finish_results(score, stereo_rows)
    report.update(
        frames=count, start=int(bmeta["start"]), fps=bmeta["fps"],
        video=info["video"], replay_sha=info["replay_sha"],
        variant=info["variant"], background=info["background"],
        extra_metadata=info["extra_metadata"], changes=changes,
        verified=dict(frames=count, paired_inputs=count, captures=3 * count,
                      source_hashes=count, paired_fields=list(PAIRED)))
    return report, records, score, stereo_rows


def _positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _evaluate_key(base, out, key):
    cv.setNumThreads(1)
    return evaluate(base, out, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--jobs", type=_positive_int, default=1)
    args = parser.parse_args()
    cv.setNumThreads(2)
    per_key, records = {}, []
    pooled_score = Score(NAMES)
    pooled_stereo = {name: [] for name in NAMES}
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    try:
        if pool is None:
            pending = ((key, evaluate(args.base, args.out, key))
                       for key in args.keys)
        else:
            futures = [pool.submit(_evaluate_key, args.base, args.out, key)
                       for key in args.keys]
            pending = ((key, future.result())
                       for key, future in zip(args.keys, futures, strict=True))
        for key, (report, rows, score, stereo) in pending:
            per_key[key] = report
            records.extend(rows)
            pooled_score.join(score)
            for name in NAMES:
                pooled_stereo[name].extend(stereo[name])
            print(key, report["frames"], "frames", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    pooled = _finish_results(pooled_score, pooled_stereo)
    pooled.update(frames=sum(v["frames"] for v in per_key.values()),
                  keys=list(args.keys))
    summary = dict(
        script=se._sha_file(SCRIPT), arms=list(NAMES), keys=list(args.keys),
        grid=dict(step=8, x=[float(se.GRID_X[0]), float(se.GRID_X[-1])],
                  y=[float(se.GRID_Y[0]), float(se.GRID_Y[-1])],
                  points=int(len(se.POINTS))),
        proxies=dict(
            bg_offsets_px=[6, 32], remote_offsets_px=[45, 65],
            stable_source_speed_px=STABLE_PX, high_relative_speed_px=HIGH_REL_PX,
            local_margin_px=LOCAL_MARGIN, output_margin_px=OUT_MARGIN,
            source_margin_px=SRC_MARGIN),
        per_key=per_key, pooled=pooled)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    ev.csv_file(args.report / "frames.csv", records)
    print("verified", len(args.keys), "keys", pooled["frames"], "frames",
          flush=True)


if __name__ == "__main__":
    main()
