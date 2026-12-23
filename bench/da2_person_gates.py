"""Trace manual person-edge probes through spatial, history and motion gates."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_background import FRAC, TWO_W, smin
from da2_background_motion import (_decode, _edge_flow, _project_interp,
                                   _remote_change, sample2)
from da2_contour_eval import csv_file, load
from da2_history import H, W, Source, edges, project, sbs
from da2_slope_review import manifest, validate_pair

STAGES = ("no_spatial", "reset", "association", "flow", "bounds",
          "depth_band", "depth_delta", "photo", "remote", "nonpositive",
          "small_or_smoothing", "edited")
SUPPORT_FIELDS = ("key", "track", "frame", "eye", "samples",
                  "position_samples", "motion_samples", "position_max_px",
                  "motion_max_px")
MARK_FIELDS = ("key", "frame", "track", "eye", "s", "y", "x", "prev_x",
               "samples", "position_samples", "motion_samples",
               "position_max_px", "motion_max_px", "furthest") + tuple(
                   "n_" + s for s in STAGES)
BASE_FIELDS = ("key", "frame", "track", "x", "y", "s", "eye", "q",
               "distance", "prev_x", "u")


def _num(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _px(value):
    return (float(value) / 65535.0 - 0.5) * 192.0


def _truth(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def _match(e, au, ay, aeye, asign):
    x = np.asarray(e["x"], "f").ravel()
    y = np.asarray(e["y"], "i8").ravel()
    s = np.asarray(e["s"], "f").ravel()
    n = len(x)
    m = len(au)
    if not n:
        return (np.zeros(m, "i8"), np.zeros(m, bool),
                np.full(m, np.inf, "f"), np.zeros(m, "f"), np.zeros(m, "f"))
    eye = (s < 0).astype("i8")
    erow = (eye * H + y).astype("f8")
    ekey = erow * 4096.0 + x.astype("f8")
    order = np.argsort(ekey, kind="stable")
    ekey_s, erow_s, ex_s = ekey[order], erow[order], x[order]
    arow = (np.asarray(aeye, "i8") * H + np.asarray(ay, "i8")).astype("f8")
    target = np.asarray(au, "f") + np.asarray(asign, "f") * 16.0
    qkey = arow * 4096.0 + target.astype("f8")
    pos = np.searchsorted(ekey_s, qkey)

    def pick(idx):
        inb = (idx >= 0) & (idx < n)
        ic = np.clip(idx, 0, n - 1)
        same = inb & (erow_s[ic] == arow)
        d = np.where(same, np.abs(ex_s[ic] - target), np.inf)
        return ic, same, d

    ic0, ok0, d0 = pick(pos - 1)
    ic1, ok1, d1 = pick(pos)
    use1 = d1 < d0
    sel = np.where(use1, ic1, ic0)
    matched = np.where(use1, ok1, ok0)
    me = order[sel]
    mx = x[me]
    ms = s[me]
    dist = np.asarray(asign, "f") * (mx - np.asarray(au, "f"))
    return me, matched, dist.astype("f"), ms, mx


def _dense_sm(now, prev, code, spatial, oldcode, oldmotion, e, flow):
    remote_map = np.zeros((H, TWO_W), bool)
    if prev is None or oldcode is None or oldmotion is None or flow is None:
        return None, remote_map
    x = np.asarray(e["x"], "f").ravel()
    y_e = np.asarray(e["y"], "i8").ravel()
    s_e = np.asarray(e["s"], "f").ravel()
    far_e = np.asarray(e["far"], "f").ravel()
    near_e = np.asarray(e["near"], "f").ravel()
    ay, ac = np.nonzero(spatial != code)
    if not len(ay):
        return None, remote_map
    aq = ac % W
    aeye = (ac // W).astype("i8")
    asign = np.where(aeye == 0, 1.0, -1.0).astype("f")
    au = aq.astype("f") + _decode(code[ay, ac])
    dsp = ((spatial[ay, ac].astype("f") - code[ay, ac].astype("f")) /
           65535.0 * 192.0)
    acap = np.minimum(np.abs(dsp), 4.0)
    keep0 = acap > 1e-4
    if not keep0.any():
        return None, remote_map
    ay, ac, aq, aeye, asign, au, acap = (
        a[keep0] for a in (ay, ac, aq, aeye, asign, au, acap))
    me, matched, dist, ms, mx = _match(e, au, ay, aeye, asign)
    if not len(x):
        return None, remote_map
    me_s = np.where(matched, me, 0)
    fok, fdx, fdy, fw = flow
    cond = (matched & (ms == asign) & fok[me_s] & (fw[me_s] > 0.05) &
            (dist >= 2.0) & (dist <= 52.0))
    if not cond.any():
        return None, remote_map
    ay, ac, aq, aeye, asign, au, acap, me = (
        a[cond] for a in (ay, ac, aq, aeye, asign, au, acap, me))
    mfar, mnear = far_e[me], near_e[me]
    dx, dy = fdx[me], fdy[me]
    up = au + dx
    yp = ay.astype("f") + dy
    mspan = np.maximum(mnear - mfar, 1e-3)
    mzlim = mfar + FRAC * mspan
    on = ((au >= 1.0) & (au <= W - 2.0) &
          (up >= 1.0) & (up <= W - 2.0) &
          (ay >= 1) & (ay <= H - 2) &
          (yp >= 1.0) & (yp <= H - 2.0) &
          (aq >= 1) & (aq <= W - 2))
    gray = np.ascontiguousarray(now.gray)
    depth = np.asarray(now.depth, "f")
    pgray = np.ascontiguousarray(prev.gray)
    pdepth = np.asarray(prev.depth, "f")
    zcur = sample2(depth, au, ay.astype("f"))
    zprev = sample2(pdepth, up, yp)
    gcur = sample2(gray, au, ay.astype("f"))
    gprev = sample2(pgray, up, yp)
    ok = (on & np.isfinite(zcur) & np.isfinite(zprev) &
          np.isfinite(gcur) & np.isfinite(gprev) &
          (zcur < mzlim) & (zprev < mzlim) &
          (zcur > mfar - 0.15) & (zprev > mfar - 0.15) &
          (np.abs(zcur - zprev) <= 0.06) &
          (np.abs(gcur - gprev) <= 12.0))
    if not ok.any():
        return None, remote_map
    ay, ac, aq, aeye, asign, au, acap, me, up, yp = (
        a[ok] for a in (ay, ac, aq, aeye, asign, au, acap, me, up, yp))
    ue, inv = np.unique(me, return_inverse=True)
    rc_u, rc_ok_u = _remote_change(
        code, oldcode, depth, pdepth, gray, pgray,
        x[ue], y_e[ue], s_e[ue], far_e[ue], near_e[ue], fdx[ue], fdy[ue])
    rc = rc_u[inv]
    rc_ok = rc_ok_u[inv]
    if not rc_ok.any():
        return None, remote_map
    remote_map[ay[rc_ok], ac[rc_ok]] = True
    ay, ac, aq, aeye, asign, au, acap, me, up, yp, rc = (
        a[rc_ok] for a in (ay, ac, aq, aeye, asign, au, acap, me, up, yp, rc))
    qprev = _project_interp(oldmotion, up, yp, aeye)
    d = asign * (aq - au)
    dprev = asign * (qprev - up)
    residual = d - dprev - rc
    base = aeye * W
    cm = base + np.clip(aq - 1, 0, W - 1).astype("i8")
    cp = base + np.clip(aq + 1, 0, W - 1).astype("i8")
    du_dq = 1.0 + 0.5 * (_decode(code[ay, cp]) - _decode(code[ay, cm]))
    valid = (np.isfinite(qprev) & np.isfinite(residual) &
             np.isfinite(dprev) & np.isfinite(rc) &
             np.isfinite(du_dq) & (du_dq > 0.05) &
             (aq >= 1) & (aq <= W - 2))
    mag = np.where(valid, np.maximum(residual, 0.0) * 0.65 * du_dq,
                   0.0).astype("f")
    mag = np.where(np.isfinite(mag), mag, 0.0)
    mag = smin(mag, acap, 0.08)
    mag = smin(mag, 1.0, 0.05)
    mag = np.where(valid & (mag > 0.0), mag, 0.0)
    if not (mag > 0.0).any():
        return None, remote_map
    dense = np.zeros((H, TWO_W), "f")
    dense[ay, ac] = asign * mag
    sm = np.empty_like(dense)
    for ei in (0, 1):
        sl = slice(ei * W, (ei + 1) * W)
        sm[:, sl] = cv.GaussianBlur(np.ascontiguousarray(dense[:, sl]),
                                    (5, 5), 0)
    return sm, remote_map


def trace_motion(probes, now, prev, code, spatial, motion,
                 oldcode, oldmotion, e):
    n = len(probes)
    if not n:
        return
    x = np.asarray(e["x"], "f").ravel()
    y_e = np.asarray(e["y"], "i8").ravel()
    s_e = np.asarray(e["s"], "f").ravel()
    far_e = np.asarray(e["far"], "f").ravel()
    near_e = np.asarray(e["near"], "f").ravel()
    gray = np.ascontiguousarray(now.gray)
    depth = np.asarray(now.depth, "f")
    reset = prev is None or oldcode is None or oldmotion is None
    if not reset:
        pgray = np.ascontiguousarray(prev.gray)
        pdepth = np.asarray(prev.depth, "f")
        if len(x):
            flow = _edge_flow(gray, depth, pgray, pdepth,
                              x, y_e, s_e, far_e, near_e)
        else:
            z = np.zeros(0, "f")
            flow = (np.zeros(0, bool), z, z, z)
    else:
        pgray = pdepth = flow = None
    sm, remote_map = _dense_sm(now, prev, code, spatial,
                               oldcode, oldmotion, e, flow)
    edited_map = motion != code
    if np.any(edited_map & (spatial == code)):
        raise AssertionError("Motion edited outside spatial edits")
    if np.any(edited_map & ~remote_map):
        raise AssertionError("Motion edit did not pass mandatory gates through remote")

    py = np.array([int(p["y"]) for p in probes], "i8")
    ps = np.array([int(p["s"]) for p in probes], "f")
    pe = np.array([int(p["eye"]) for p in probes], "i8")
    pq = np.array([int(p["q"]) for p in probes], "i8")
    pd = np.array([int(p["distance"]) for p in probes], "i8")
    pcol = pe * W + pq
    inb = (py >= 0) & (py < H) & (pq >= 0) & (pq < W)
    ys = np.clip(py, 0, H - 1)
    cs = np.clip(pcol, 0, TWO_W - 1)
    bval, sval, tval = code[ys, cs], spatial[ys, cs], motion[ys, cs]
    sp_edit = inb & (sval != bval)
    m_edit = inb & (tval != bval)
    au = (pq.astype("f") + _decode(bval)).astype("f")
    au = np.where(inb, au, 0.0).astype("f")
    dsp = ((sval.astype("f") - bval.astype("f")) / 65535.0 * 192.0)
    acap = np.minimum(np.abs(dsp), 4.0)

    if len(x):
        me, matched, dist, ms, mx = _match(e, au, py, pe, ps)
    else:
        me = np.zeros(n, "i8")
        matched = np.zeros(n, bool)
        dist = np.full(n, np.inf, "f")
        ms = np.zeros(n, "f")
    matched &= inb
    assoc = matched & (ms == ps) & (dist >= 2.0) & (dist <= 52.0)
    me_s = np.where(matched, me, 0).astype("i8")
    if flow is not None and len(x):
        fok_all, fdx_all, fdy_all, fw_all = flow
        fok_m, fdx_m, fdy_m, fw_m = (a[me_s] for a in
                                     (fok_all, fdx_all, fdy_all, fw_all))
        flow_meas = matched
    else:
        fok_m = np.zeros(n, bool)
        fw_m = np.zeros(n, "f")
        fdx_m = np.full(n, np.nan, "f")
        fdy_m = np.full(n, np.nan, "f")
        flow_meas = np.zeros(n, bool)
    flow_ok = matched & fok_m & (fw_m > 0.05)
    active = sp_edit & assoc & flow_ok
    if reset:
        active[:] = False

    on = np.zeros(n, bool)
    band = np.zeros(n, bool)
    delta = np.zeros(n, bool)
    photo = np.zeros(n, bool)
    rc_ok = np.zeros(n, bool)
    valid = np.zeros(n, bool)
    nonpos = np.zeros(n, bool)
    small = np.zeros(n, bool)
    zcur = np.full(n, np.nan, "f")
    zprev = np.full(n, np.nan, "f")
    gcur = np.full(n, np.nan, "f")
    gprev = np.full(n, np.nan, "f")
    mfar = np.full(n, np.nan, "f")
    mnear = np.full(n, np.nan, "f")
    up = np.full(n, np.nan, "f")
    yp = np.full(n, np.nan, "f")
    rc = np.full(n, np.nan, "f")
    qprev = np.full(n, np.nan, "f")
    dprev = np.full(n, np.nan, "f")
    residual = np.full(n, np.nan, "f")
    du_dq = np.full(n, np.nan, "f")
    mag = np.zeros(n, "f")
    mag_s = np.full(n, np.nan, "f")

    idx = np.flatnonzero(active)
    if len(idx):
        mi = me_s[idx]
        mfar[idx], mnear[idx] = far_e[mi], near_e[mi]
        dx, dy = fdx_m[idx], fdy_m[idx]
        up_i = au[idx] + dx
        yp_i = py[idx].astype("f") + dy
        up[idx], yp[idx] = up_i, yp_i
        mspan = np.maximum(mnear[idx] - mfar[idx], 1e-3)
        mzlim = mfar[idx] + FRAC * mspan
        au_i, aq_i, ay_i = au[idx], pq[idx], py[idx]
        on_i = ((au_i >= 1.0) & (au_i <= W - 2.0) &
                (up_i >= 1.0) & (up_i <= W - 2.0) &
                (ay_i >= 1) & (ay_i <= H - 2) &
                (yp_i >= 1.0) & (yp_i <= H - 2.0) &
                (aq_i >= 1) & (aq_i <= W - 2))
        zc = sample2(depth, au_i, ay_i.astype("f"))
        zp = sample2(pdepth, up_i, yp_i)
        gc = sample2(gray, au_i, ay_i.astype("f"))
        gp = sample2(pgray, up_i, yp_i)
        on[idx] = on_i
        zcur[idx], zprev[idx] = zc, zp
        gcur[idx], gprev[idx] = gc, gp
        band[idx] = (np.isfinite(zc) & np.isfinite(zp) &
                     (zc < mzlim) & (zp < mzlim) &
                     (zc > mfar[idx] - 0.15) & (zp > mfar[idx] - 0.15))
        delta[idx] = (np.isfinite(zc) & np.isfinite(zp) &
                      (np.abs(zc - zp) <= 0.06))
        photo[idx] = (np.isfinite(gc) & np.isfinite(gp) &
                      (np.abs(gc - gp) <= 12.0))

    postphoto = active & on & band & delta & photo
    idx = np.flatnonzero(postphoto)
    if len(idx):
        mi = me_s[idx]
        ue, inv = np.unique(mi, return_inverse=True)
        rc_u, rc_ok_u = _remote_change(
            code, oldcode, depth, pdepth, gray, pgray,
            x[ue], y_e[ue], s_e[ue], far_e[ue], near_e[ue],
            fdx_all[ue], fdy_all[ue])
        rc[idx] = rc_u[inv]
        rc_ok[idx] = rc_ok_u[inv]

    postremote = postphoto & rc_ok
    idx = np.flatnonzero(postremote)
    if len(idx):
        qp = _project_interp(oldmotion, up[idx], yp[idx], pe[idx])
        a_i = ps[idx]
        aq_i, au_i = pq[idx], au[idx]
        d_i = a_i * (aq_i - au_i)
        dp_i = a_i * (qp - up[idx])
        res_i = d_i - dp_i - rc[idx]
        base = pe[idx] * W
        cm = base + np.clip(aq_i - 1, 0, W - 1).astype("i8")
        cp = base + np.clip(aq_i + 1, 0, W - 1).astype("i8")
        du_i = 1.0 + 0.5 * (_decode(code[py[idx], cp]) -
                            _decode(code[py[idx], cm]))
        val_i = (np.isfinite(qp) & np.isfinite(res_i) &
                 np.isfinite(dp_i) & np.isfinite(rc[idx]) &
                 np.isfinite(du_i) & (du_i > 0.05) &
                 (aq_i >= 1) & (aq_i <= W - 2))
        mg = np.where(val_i, np.maximum(res_i, 0.0) * 0.65 * du_i,
                      0.0).astype("f")
        mg = np.where(np.isfinite(mg), mg, 0.0)
        mg = smin(mg, acap[idx], 0.08)
        mg = smin(mg, 1.0, 0.05)
        mg = np.where(val_i & (mg > 0.0), mg, 0.0)
        qprev[idx], dprev[idx], residual[idx] = qp, dp_i, res_i
        du_dq[idx], valid[idx], mag[idx] = du_i, val_i, mg
        if sm is not None:
            ms_i = np.clip(sm[py[idx], pcol[idx]] * a_i, 0.0,
                           np.minimum(acap[idx], 1.0))
        else:
            ms_i = np.zeros(len(idx), "f")
        mag_s[idx] = ms_i.astype("f")
        nonpos[idx] = (~np.isfinite(res_i)) | (res_i <= 0.0)
        small[idx] = ~(val_i & (mag_s[idx] > 0.02))

    mandatory = active & on & band & delta & photo & rc_ok
    if reset:
        mandatory[:] = False
    if np.any(m_edit & ~sp_edit):
        raise AssertionError("Edited probe outside spatial edits")
    if np.any(m_edit & ~mandatory):
        raise AssertionError("Edited probe did not pass mandatory gates through remote")

    for i, p in enumerate(probes):
        if m_edit[i]:
            stop = "edited"
        elif not sp_edit[i]:
            stop = "no_spatial"
        elif reset:
            stop = "reset"
        elif not assoc[i]:
            stop = "association"
        elif not flow_ok[i]:
            stop = "flow"
        elif not on[i]:
            stop = "bounds"
        elif not band[i]:
            stop = "depth_band"
        elif not delta[i]:
            stop = "depth_delta"
        elif not photo[i]:
            stop = "photo"
        elif not rc_ok[i]:
            stop = "remote"
        elif nonpos[i]:
            stop = "nonpositive"
        else:
            stop = "small_or_smoothing"
        p.update({
            "m_stop": stop,
            "m_spatial": bool(sp_edit[i]),
            "m_no_spatial": bool(not sp_edit[i]),
            "m_reset": bool(reset),
            "m_edited": bool(m_edit[i]),
            "m_association": bool(assoc[i]),
            "m_flow": bool(flow_ok[i]),
            "m_fok": bool(fok_m[i]) if flow_meas[i] else False,
            "m_fw": _num(fw_m[i]) if flow_meas[i] else None,
            "m_flow_dx": _num(fdx_m[i]) if flow_meas[i] else None,
            "m_flow_dy": _num(fdy_m[i]) if flow_meas[i] else None,
            "m_bounds": bool(on[i]),
            "m_depth_band": bool(band[i]),
            "m_depth_delta": bool(delta[i]),
            "m_photo": bool(photo[i]),
            "m_remote": bool(rc_ok[i]),
            "m_nonpositive": bool(nonpos[i]),
            "m_small_or_smoothing": bool(small[i]),
            "m_residual": _num(residual[i]),
            "m_rc": _num(rc[i]),
            "m_qprev": _num(qprev[i]),
            "m_dprev": _num(dprev[i]),
            "m_du_dq": _num(du_dq[i]),
            "m_mag": _num(mag[i]),
            "m_mag_s": _num(mag_s[i]),
            "m_dist": _num(dist[i]) if matched[i] else None,
            "m_au": _num(au[i]),
            "m_zcur": _num(zcur[i]),
            "m_zprev": _num(zprev[i]),
            "m_gcur": _num(gcur[i]),
            "m_gprev": _num(gprev[i]),
            "m_far": _num(mfar[i]),
            "m_near": _num(mnear[i]),
        })


def _opt_float(value):
    if value is None or str(value).strip() == "":
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _opt_int(value):
    if value is None or str(value).strip() == "":
        return None
    value = float(value)
    return int(value) if np.isfinite(value) else None


def _read_tracks(path, key):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = ("frame", "track", "x", "y", "near", "common_valid")
        if any(name not in fields for name in required):
            raise ValueError(f"Missing track columns in {path}")
        rows, seen = [], set()
        for row in reader:
            frame, track = int(row["frame"]), row["track"]
            if (frame, track) in seen:
                raise ValueError(f"Duplicate track row {key}:{frame}:{track}")
            seen.add((frame, track))
            rows.append(dict(frame=frame, track=track,
                             x=_opt_float(row.get("x")),
                             y=_opt_int(row.get("y")),
                             near=(row.get("near") or "").strip().lower(),
                             common_valid=_truth(row.get("common_valid"))))
    by_track = {}
    for row in rows:
        by_track.setdefault(row["track"], []).append(row)
    prev_x = {}
    for items in by_track.values():
        items.sort(key=lambda row: row["frame"])
        previous = None
        for row in items:
            ok = (previous is not None and previous["common_valid"]
                  and previous["near"] == row["near"]
                  and previous["y"] == row["y"]
                  and row["frame"] - previous["frame"] == 1
                  and previous["x"] is not None)
            prev_x[(row["track"], row["frame"])] = (
                previous["x"] if ok else None)
            previous = row
    out = []
    for row in rows:
        if not row["common_valid"] or row["near"] not in ("left", "right"):
            continue
        if row["x"] is None or row["y"] is None:
            continue
        s = 1 if row["near"] == "right" else -1
        out.append(dict(key=key, frame=row["frame"], track=row["track"],
                        x=row["x"], y=row["y"], s=s, eye=0 if s == 1 else 1,
                        prev_x=prev_x.get((row["track"], row["frame"]))))
    return out


def _read_support(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if any(name not in fields for name in SUPPORT_FIELDS):
            raise ValueError(f"Missing support columns in {path}")
        out = {}
        for row in reader:
            key, track = row["key"], row["track"]
            try:
                frame = int(row["frame"])
                eye = int(row["eye"])
                samples = int(row["samples"])
                motion_samples = int(row["motion_samples"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid support row in {path}") from exc
            if (eye not in (0, 1) or samples != 27
                    or not 0 <= motion_samples <= 27):
                raise ValueError(f"Invalid support value in {path}")
            item = (key, track, frame)
            if item in out:
                raise ValueError(f"Duplicate support row {item}")
            out[item] = dict(eye=eye, motion_samples=motion_samples)
    return out


def _furthest(counts):
    for stage in reversed(STAGES):
        if counts.get(stage, 0):
            return stage
    return None


def run(base, motion, trackroot, expected, dest, keys):
    cv.setNumThreads(1)
    keys = list(keys)
    if not keys:
        raise ValueError("No keys")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate keys")
    base, motion = Path(base), Path(motion)
    trackroot, expected, dest = Path(trackroot), Path(expected), Path(dest)
    from da2_person_history import trace_history
    from da2_person_spatial import trace_spatial
    support = _read_support(expected)
    all_probes, marks = [], []
    by_mark, by_key, by_point = {}, {}, {}
    pooled = {stage: 0 for stage in STAGES}
    for key in keys:
        by_key[key] = {stage: 0 for stage in STAGES}
        bmeta = manifest(base, key)
        smeta = manifest(motion / "spatial", key)
        tmeta = manifest(motion / "temporal", key)
        validate_pair(bmeta, smeta, key)
        validate_pair(bmeta, tmeta, key)
        tracks = _read_tracks(trackroot / key / "tracks.csv", key)
        track_items = {(key, track["track"], track["frame"])
                       for track in tracks}
        support_items = {item for item in support if item[0] == key}
        if not track_items or track_items != support_items:
            raise ValueError(f"Track/support set mismatch for {key}")
        idx_of = {row["index"]: i for i, row in enumerate(bmeta["frames"])}
        for track in tracks:
            item = (key, track["track"], track["frame"])
            if track["frame"] not in idx_of:
                raise ValueError(f"Missing replay frame for {item}")
            if support[item]["eye"] != track["eye"]:
                raise ValueError(f"Support eye mismatch {item}")
        frame_tracks = {}
        for track in tracks:
            frame_tracks.setdefault(track["frame"], []).append(track)
        count = len(bmeta["frames"])
        source = sbs.frames(Path(bmeta["video"]), bmeta["start"], count)
        prev = oldcode = oldmotion = None
        for i in range(count):
            try:
                rgb, rate = next(source)
            except StopIteration as exc:
                raise ValueError(f"{key}: incomplete source stream") from exc
            rb, rs, rt = bmeta["frames"][i], smeta["frames"][i], tmeta["frames"][i]
            if (rate != bmeta["fps"] or sbs.sha(rgb) != rb["source"]
                    or rs["source"] != rb["source"]
                    or rt["source"] != rb["source"]):
                raise ValueError(f"{key}:{i} source frame mismatch")
            bpix, bcode, bbefore = load(base / key / "518" / f"{i:03}.npz", rb)
            spix, scode, sbefore = load(motion / "spatial" / key / "518" /
                                        f"{i:03}.npz", rs)
            tpix, tcode, tbefore = load(motion / "temporal" / key / "518" /
                                        f"{i:03}.npz", rt)
            if (rb.get("before") != rs.get("before")
                    or rb.get("before") != rt.get("before")
                    or not np.array_equal(bbefore, sbefore)
                    or not np.array_equal(bbefore, tbefore)):
                raise ValueError(f"{key}:{i} paired pre-limit surface mismatch")
            for name, arr in (("base", bcode), ("spatial", scode),
                              ("temporal", tcode)):
                if (not isinstance(arr, np.ndarray) or arr.shape != (H, TWO_W)
                        or arr.dtype != np.uint16):
                    raise ValueError(f"{key}:{i} invalid {name} code")
            now = Source.make(rgb, bbefore)
            cut = bool(rb["cut"])
            reset = cut or prev is None
            if reset:
                p = oc = om = None
            else:
                p, oc, om = prev, oldcode, oldmotion
            e = edges(now, bcode)
            frame_probes, ranges = [], []
            for track in frame_tracks.get(rb["index"], []):
                start = len(frame_probes)
                ds = np.arange(6, 33, dtype=np.int32)
                u = (track["x"] - track["s"] *
                     ds.astype(np.float32)).astype(np.float32)
                y_arr = np.full(ds.shape, track["y"], dtype=np.int32)
                eye_arr = np.full(ds.shape, track["eye"], dtype=np.int32)
                qs = np.rint(project(bcode, u, y_arr, eye_arr)).astype(int)
                for j, distance in enumerate(ds):
                    frame_probes.append({
                        "key": key, "frame": track["frame"],
                        "track": track["track"], "x": float(track["x"]),
                        "y": int(track["y"]), "s": int(track["s"]),
                        "eye": int(track["eye"]), "q": int(qs[j]),
                        "distance": int(distance),
                        "prev_x": None if reset else track["prev_x"],
                        "u": float(u[j]),
                    })
                ranges.append((track, start, len(frame_probes)))
            trace_motion(frame_probes, now, p, bcode, scode, tcode,
                         oc, om, e)
            trace_history(frame_probes, now, p)
            trace_spatial(frame_probes, now, bcode, scode, e)
            for track, start, end in ranges:
                mark_probes = frame_probes[start:end]
                spatial_samples = motion_samples = 0
                position_max = motion_max = 0.0
                for probe in mark_probes:
                    y, q, eye = int(probe["y"]), int(probe["q"]), int(probe["eye"])
                    col = eye * W + q
                    if not (0 <= y < H and 0 <= q < W):
                        continue
                    bv, sv, tv = bcode[y, col], scode[y, col], tcode[y, col]
                    if sv != bv:
                        spatial_samples += 1
                        position_max = max(position_max,
                                           abs(_px(sv) - _px(bv)))
                    if tv != bv:
                        motion_samples += 1
                        motion_max = max(motion_max, abs(_px(tv) - _px(bv)))
                item = (key, track["track"], track["frame"])
                if support[item]["motion_samples"] != motion_samples:
                    raise ValueError(f"Support motion_samples mismatch {item}")
                counts = {stage: 0 for stage in STAGES}
                for probe in mark_probes:
                    stage = probe.get("m_stop")
                    if stage not in counts:
                        raise ValueError(f"Invalid motion stop {stage!r}")
                    counts[stage] += 1
                mark = {
                    "key": key, "frame": track["frame"],
                    "track": track["track"], "eye": track["eye"],
                    "s": track["s"], "y": track["y"], "x": track["x"],
                    "prev_x": None if reset else track["prev_x"],
                    "samples": len(mark_probes),
                    "position_samples": spatial_samples,
                    "motion_samples": motion_samples,
                    "position_max_px": position_max,
                    "motion_max_px": motion_max,
                    "furthest": _furthest(counts),
                }
                mark.update({"n_" + stage: counts[stage] for stage in STAGES})
                marks.append(mark)
                by_mark[f"{key}/{track['frame']}/{track['track']}"] = counts.copy()
                for stage in STAGES:
                    by_key[key][stage] += counts[stage]
                    pooled[stage] += counts[stage]
                for probe in mark_probes:
                    point = str(probe["distance"])
                    if point not in by_point:
                        by_point[point] = {stage: 0 for stage in STAGES}
                    by_point[point][probe["m_stop"]] += 1
            all_probes.extend(frame_probes)
            prev = now
            oldcode, oldmotion = bcode.copy(), tcode.copy()
        print(key, len(tracks), "marks", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    if all_probes:
        csv_file(dest / "probes.csv", all_probes)
    else:
        with (dest / "probes.csv").open("w", newline="") as stream:
            csv.DictWriter(stream, fieldnames=BASE_FIELDS,
                           lineterminator="\n").writeheader()
    if marks:
        csv_file(dest / "marks.csv", marks)
    else:
        with (dest / "marks.csv").open("w", newline="") as stream:
            csv.DictWriter(stream, fieldnames=MARK_FIELDS,
                           lineterminator="\n").writeheader()
    summary = {
        "keys": keys, "stages": list(STAGES),
        "by_mark": by_mark, "by_point": by_point, "by_key": by_key,
        "pooled": pooled,
        "marks": len(marks), "probes": len(all_probes),
        "support_verified": True,
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("trackroot", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    run(args.base, args.motion, args.trackroot, args.expected, args.dest,
        args.keys)


if __name__ == "__main__":
    main()
