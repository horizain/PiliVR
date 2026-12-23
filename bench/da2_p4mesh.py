"""P4 mesh: connected, sloped 2D contour strips with textured gap transport.

The sparse 518 silhouette candidates are localized in the current RGB profile,
linked per reveal eye into short continuous chains, fitted with robust local
linear contours, projected into both eyes from one shared source contour, and
rasterized as continuous strips whose pixel coverage is area-integrated over
vertical subsamples.  Revealed background gaps are filled only from certified
far-side samples of the same linked contour transported along its tangent.
Unlinked or invalid regions stay at the 518 input; uncertain areas fade softly
back to it instead of switching or cloning a single row.
"""
import math

import numpy as np

from da2_history import H, W, project, ramp

BG_SAMPLE = 36.0
T_BG = 28.0
T_FG = 12.0
TAPER = 4.0
FADE_ROWS = 3.0
NY = 4
CHUNK = 10

LOC_HALF = 6
LOC_SIGMA = 3.5
LOC_GAIN = 36.0

LINK_DX = 8.0
LINK_AMBIG = 1.5
DEPTH_TOL = 0.06
MAX_STEP_SLOPE = 8.0
SLOPE_DIFF = 3.0
MIN_TRACK = 3

MIN_GAP_SLOPE = 0.15
MAX_TRANSPORT = 24.0
GAP_MARGIN = 3.0
GAP_CERT = 1.0
GAP_EDGE = 2.0

ALPHA_EPS = 1e-4
CONFLICT_DEPTH = 1e-4
MAX_DENSE_LAYERS = 8


def _clip01(v):
    return np.clip(v, 0.0, 1.0)


def _sample_rgb(rgb, x, y):
    """Bilinear RGB lookup at pixel-centre coordinates, clamped to the frame."""
    x, y = np.broadcast_arrays(np.asarray(x, "f"), np.asarray(y, "f"))
    if not x.size:
        return np.empty(x.shape + (3,), "f")
    x = np.clip(x, 0.0, W - 1.001)
    y = np.clip(y, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = rgb[y0, x0].astype("f")
    b = rgb[y0, x0 + 1].astype("f")
    c = rgb[y0 + 1, x0].astype("f")
    d = rgb[y0 + 1, x0 + 1].astype("f")
    return ((1 - fy) * ((1 - fx) * a + fx * b) +
            fy * ((1 - fx) * c + fx * d))


def _sample_masked(rgb, x, y, mask):
    out = np.zeros(mask.shape + (3,), "f")
    if mask.any():
        idx = np.flatnonzero(mask)
        out.reshape(-1, 3)[idx] = _sample_rgb(
            rgb, x.reshape(-1)[idx], y.reshape(-1)[idx])
    return out


def _localize(now, x, y):
    """Subpixel RGB edge localization around integer-noisy source x.

    Returns source foreground-anchor x (boundary + 0.5, P4 convention) and a
    confidence in [0, 1].  The prior is centred on the code contour x - 0.5.
    """
    n = len(x)
    if not n:
        return np.empty(0, "f"), np.empty(0, "f")
    c0 = np.floor(x).astype("i4")
    offs = np.arange(-LOC_HALF, LOC_HALF + 1, dtype="i4")
    cols = np.clip(c0[:, None] + offs[None, :], 0, W - 1)
    rows = np.clip(np.asarray(y, "i4"), 0, H - 1)[:, None]
    vals = now.rgb[rows, cols].astype("f")
    diff = vals[:, 1:] - vals[:, :-1]
    g = np.sqrt(np.sum(diff * diff, axis=2) / 3.0)
    pos = (c0[:, None] - LOC_HALF + 0.5 +
           np.arange(2 * LOC_HALF, dtype="f")[None, :])
    dist = pos - (x[:, None] - 0.5)
    prior = np.exp(-0.5 * (dist / LOC_SIGMA) ** 2)
    wg = g * prior
    gpeak = wg.max(axis=1)
    conf = _clip01(gpeak / LOC_GAIN)
    w2 = g * g * prior
    den = w2.sum(axis=1)
    delta = np.where(den > 1e-4, (dist * w2).sum(axis=1) / np.maximum(den, 1e-4), 0.0)
    delta = np.clip(delta, -LOC_HALF + 1, LOC_HALF - 1)
    return (x + conf * delta).astype("f"), conf.astype("f")


def _local_linear(vals, y, delta, radius=2, iters=2):
    """Robust local linear fit along a track, vectorized over its nodes."""
    vals = np.asarray(vals, "f8")
    y = np.asarray(y, "f8")
    n = len(vals)
    if n == 0:
        z = np.empty(0, "f")
        return z, z.copy(), z.copy()
    if n == 1:
        return vals.astype("f"), np.zeros(1, "f"), np.zeros(1, "f")
    offs = np.arange(-radius, radius + 1)
    idx = np.arange(n)[:, None] + offs[None, :]
    valid = (idx >= 0) & (idx < n)
    idx = np.clip(idx, 0, n - 1)
    dt = y[idx] - y[:, None]
    kern = np.exp(-0.5 * (dt / 1.25) ** 2) * valid
    v = vals[idx]
    rw = np.ones_like(v)
    a = vals.copy()
    b = np.zeros(n)
    res = np.zeros_like(v)
    for _ in range(iters):
        w = kern * rw
        sw = w.sum(axis=1)
        sy = (w * dt).sum(axis=1)
        syy = (w * dt * dt).sum(axis=1)
        sv = (w * v).sum(axis=1)
        svy = (w * dt * v).sum(axis=1)
        det = sw * syy - sy * sy
        good = det > 1e-7
        d = np.where(good, det, 1.0)
        a = np.where(good, (sv * syy - sy * svy) / d,
                     sv / np.maximum(sw, 1e-9))
        b = np.where(good, (sw * svy - sy * sv) / d, 0.0)
        res = v - (a[:, None] + b[:, None] * dt)
        ar = np.abs(res)
        rw = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-9))
    rms = np.sqrt((kern * rw * res * res).sum(axis=1) /
                  np.maximum(kern.sum(axis=1), 1e-9))
    return a.astype("f"), b.astype("f"), rms.astype("f")


def _eval_nodes(vals, end_lo, end_hi, ys):
    """Piecewise-linear evaluation of a contour between consecutive nodes."""
    vals = np.asarray(vals, "f")
    n = len(vals)
    sh = np.shape(ys)
    t = np.asarray(ys, "f") - 0.0  # caller supplies t = y - y0
    if n == 1:
        return (vals[0] + t * end_lo).astype("f"), np.full(sh, end_lo, "f")
    out = np.empty(sh, "f")
    slope = np.empty(sh, "f")
    below = t < 0
    above = t >= n - 1
    mid = ~(below | above)
    if below.any():
        out[below] = vals[0] + t[below] * end_lo
        slope[below] = end_lo
    if above.any():
        out[above] = vals[-1] + (t[above] - (n - 1)) * end_hi
        slope[above] = end_hi
    if mid.any():
        tm = t[mid]
        i = np.floor(tm).astype("i4")
        i = np.clip(i, 0, n - 2)
        f = tm - i
        out[mid] = vals[i] + f * (vals[i + 1] - vals[i])
        slope[mid] = vals[i + 1] - vals[i]
    return out, slope


def _eval_values(vals, end_lo, end_hi, ys):
    return _eval_nodes(vals, end_lo, end_hi, ys)[0]


class Renderer:
    def __init__(self):
        pass

    # ---- geometry construction -------------------------------------------
    def _link(self, x, y, s, eye, near, far):
        """Reciprocal nearest links between adjacent rows, per eye/side.

        Returns link arrays and the accepted node chains.  Depth, direction,
        x gate, ambiguity margin, crossing check and slope kink check keep
        different objects and disconnected jumps apart.
        """
        n = len(x)
        next_l = np.full(n, -1, "i4")
        prev_l = np.full(n, -1, "i4")
        groups = {}
        for i in range(n):
            groups.setdefault((int(eye[i]), int(s[i])), []).append(i)
        for key, ids in groups.items():
            ids = np.asarray(ids, "i4")
            rows = {}
            for i in ids:
                rows.setdefault(int(y[i]), []).append(int(i))
            yr = sorted(rows)
            for yy in yr:
                if yy + 1 not in rows:
                    continue
                I = np.asarray(rows[yy], "i4")
                J = np.asarray(rows[yy + 1], "i4")
                if not len(I) or not len(J):
                    continue
                xi = x[I][:, None]
                xj = x[J][None, :]
                dx = xi - xj
                dep = ((np.abs(near[I][:, None] - near[J][None, :]) <= DEPTH_TOL) &
                       (np.abs(far[I][:, None] - far[J][None, :]) <= DEPTH_TOL))
                gate = dep & (np.abs(dx) <= LINK_DX)
                score = np.where(gate, np.abs(dx), np.inf)
                # best and second best for each I -> J
                bi = np.argmin(score, axis=1)
                bdi = score[np.arange(len(I)), bi]
                tmp = score.copy()
                tmp[np.arange(len(I)), bi] = np.inf
                sdi = tmp.min(axis=1)
                # best and second best for each J <- I
                bj = np.argmin(score, axis=0)
                bdj = score[bj, np.arange(len(J))]
                tmp2 = score.copy()
                tmp2[bj, np.arange(len(J))] = np.inf
                sdj = tmp2.min(axis=0)
                links = []
                for ai in range(len(I)):
                    jj = int(bi[ai])
                    if not np.isfinite(bdi[ai]):
                        continue
                    if int(bj[jj]) != ai:
                        continue
                    if np.isfinite(sdi[ai]) and sdi[ai] - bdi[ai] < LINK_AMBIG:
                        continue
                    if np.isfinite(sdj[jj]) and sdj[jj] - bdj[jj] < LINK_AMBIG:
                        continue
                    links.append((int(I[ai]), int(J[jj])))
                # reject crossing pairs by sorted source-x order
                while links:
                    links.sort(key=lambda p: (x[p[0]], x[p[1]]))
                    bad = set()
                    for k in range(len(links) - 1):
                        if x[links[k][1]] >= x[links[k + 1][1]]:
                            bad.add(k)
                            bad.add(k + 1)
                    if not bad:
                        break
                    links = [p for k, p in enumerate(links) if k not in bad]
                for i, j in links:
                    next_l[i] = j
                    prev_l[j] = i
        # chains, split at slope kinks
        chains = []
        starts = [i for i in range(n) if next_l[i] >= 0 and prev_l[i] < 0]
        for st in starts:
            path = [st]
            while next_l[path[-1]] >= 0:
                path.append(int(next_l[path[-1]]))
            cur = [path[0]]
            for k in range(1, len(path)):
                ok = True
                if len(cur) >= 2:
                    slope_new = x[path[k]] - x[path[k - 1]]
                    slope_old = x[path[k - 1]] - x[path[k - 2]]
                    if (abs(slope_new - slope_old) > SLOPE_DIFF or
                            abs(slope_new) > MAX_STEP_SLOPE):
                        ok = False
                if not ok:
                    chains.append(cur)
                    cur = [path[k]]
                else:
                    cur.append(path[k])
            if cur:
                chains.append(cur)
        return chains

    def _tracks(self, now, code, e, x_ref, rgb_conf):
        n = len(x_ref)
        y = np.asarray(e["y"], "i8")
        s = np.asarray(e["s"], "i8")
        eye = np.asarray(e["eye"], "i8")
        near = np.asarray(e.get("near", np.zeros(n)), "f")
        far = np.asarray(e.get("far", np.zeros(n)), "f")
        valid = (np.isfinite(x_ref) & np.isfinite(near) & np.isfinite(far) &
                 (y >= 0) & (y < H) & (x_ref > 1) & (x_ref < W - 2))
        chains = self._link(x_ref, y, s, eye, near, far)
        tracks = []
        used = 0
        short = 0
        for path in chains:
            path = [i for i in path if valid[i]]
            # a path with invalid entries is broken into runs
            runs = []
            run = []
            last_y = None
            for i in path:
                if last_y is not None and int(y[i]) != last_y + 1:
                    if run:
                        runs.append(run)
                    run = []
                run.append(i)
                last_y = int(y[i])
            if run:
                runs.append(run)
            for ids in runs:
                if len(ids) < MIN_TRACK:
                    short += 1
                    continue
                ids = np.asarray(ids, "i4")
                yy = y[ids].astype("f")
                xi = x_ref[ids].astype("f")
                xfit, sxfit, rmsx = _local_linear(xi, yy, 1.5)
                xr = np.repeat(xi, 2)
                yi = np.repeat(y[ids].astype("i8"), 2)
                er = np.tile(np.array([0, 1], "i8"), len(ids))
                front = project(code, xr, yi, er).reshape(len(ids), 2)
                ss = s[ids]
                sample = xi - ss * BG_SAMPLE
                backp = project(code, np.repeat(sample, 2), yi, er).reshape(len(ids), 2)
                qf_raw = front - 0.5
                qb_raw = backp + ss[:, None] * BG_SAMPLE - 0.5
                qf = np.empty_like(qf_raw)
                qb = np.empty_like(qb_raw)
                sqf = np.empty_like(qf_raw)
                sqb = np.empty_like(qb_raw)
                rmsq = np.zeros(len(ids))
                for ee in (0, 1):
                    a, b, r = _local_linear(qf_raw[:, ee], yy, 1.6)
                    qf[:, ee], sqf[:, ee] = a, b
                    rmsq += r * r
                    a, b, r = _local_linear(qb_raw[:, ee], yy, 1.6)
                    qb[:, ee], sqb[:, ee] = a, b
                    rmsq += r * r
                rmsq = np.sqrt(rmsq / 4.0)
                fit_conf = (np.exp(-0.5 * (rmsx / 2.0) ** 2) *
                            np.exp(-0.5 * (rmsq / 2.5) ** 2))
                conf = np.clip((0.45 + 0.55 * rgb_conf[ids]) * fit_conf, 0.02, 1.0)
                tracks.append(dict(
                    ids=ids, y0=int(yy[0]), n=len(ids), s=int(ss[0]),
                    eye=int(eye[ids[0]]), xfit=xfit, sx=sxfit,
                    qf=qf, qb=qb, sqf=sqf, sqb=sqb, conf=conf,
                    near=float(np.median(near[ids])),
                    far=float(np.median(far[ids])),
                    track_id=len(tracks), strips=len(ids) - 1))
                used += len(ids)
        return tracks, used, short

    # ---- rasterization ----------------------------------------------------
    def _emit(self, rec, keys, depth, alpha, premult, track_id):
        mask = alpha > ALPHA_EPS
        rr, cc = np.where(mask)
        if not len(rr):
            return 0
        rec["keys"].append(keys[rr, cc])
        rec["depth"].append(np.full(len(rr), depth, "f"))
        rec["alpha"].append(alpha[rr, cc].astype("f"))
        rec["rgb"].append(premult[rr, cc].astype("f"))
        rec["track"].append(np.full(len(rr), track_id, "i4"))
        return len(rr)

    def _render_track(self, tr, now, e, rec, stats):
        n = tr["n"]
        y0 = tr["y0"]
        s = tr["s"]
        Xfit, sx = tr["xfit"], tr["sx"]
        conf_nodes = tr["conf"]
        near, far = tr["near"], tr["far"]
        tid = tr["track_id"]
        yoff = (np.arange(NY, dtype="f") + 0.5) / NY - 0.5
        for ee in (0, 1):
            QFn = tr["qf"][:, ee]
            QBn = tr["qb"][:, ee]
            sqf = tr["sqf"][:, ee]
            sqb = tr["sqb"][:, ee]
            for st in range(0, n, CHUNK):
                en = min(n, st + CHUNK)
                rows = y0 + np.arange(st, en)
                R = len(rows)
                ys = rows[:, None].astype("f") + yoff[None, :]
                t = ys - y0
                X_s, m_s = _eval_nodes(Xfit, sx[0], sx[-1], t)
                QF_s = _eval_values(QFn, sqf[0], sqf[-1], t)
                QB_s = _eval_values(QBn, sqb[0], sqb[-1], t)
                conf_s = _eval_values(conf_nodes, 0.0, 0.0, t)
                conf_s = np.clip(conf_s, 0.0, 1.0)
                dist_y = np.minimum(rows - y0, y0 + n - 1 - rows).astype("f")
                env_y = ramp((dist_y + 0.5) / FADE_ROWS).astype("f")
                if not np.any(env_y > 0):
                    continue
                xb_s = X_s - 0.5
                qedges = np.stack([QF_s, QB_s,
                                   QB_s - s * T_BG, QF_s + s * T_FG])
                lo = float(qedges.min())
                hi = float(qedges.max())
                q_start = max(1, int(math.floor(lo - 0.5)) - 1)
                q_end = min(W - 2, int(math.ceil(hi + 0.5)) + 1)
                if q_end < q_start:
                    continue
                qs = np.arange(q_start, q_end + 1, dtype="f")
                M = len(qs)
                shape = (R, NY, M)
                q3 = qs[None, None, :]
                r = s * (q3 - QB_s[:, :, None])
                gw = s * (QF_s - QB_s)
                rf = r - gw[:, :, None]
                cf = np.clip(np.minimum(rf + 0.5, T_FG) -
                             np.maximum(rf - 0.5, 0.0), 0.0, 1.0)
                cf *= ramp((T_FG - rf + 0.5) / TAPER)
                cb = np.clip(np.minimum(r + 0.5, 0.0) -
                             np.maximum(r - 0.5, -T_BG), 0.0, 1.0)
                cb *= ramp((r + T_BG + 0.5) / TAPER)
                open_g = gw > 0.0
                cg = np.clip(np.minimum(r + 0.5, np.maximum(gw, 0.0)[:, :, None]) -
                             np.maximum(r - 0.5, 0.0), 0.0, 1.0) * open_g[:, :, None]
                if cg.any():
                    edge_d = np.minimum(r, gw[:, :, None] - r)
                    cg *= ramp((edge_d + 0.5) / GAP_EDGE)
                scale = env_y[:, None, None] * conf_s[:, :, None]
                Wfg = cf * scale
                Wbg = cb * scale

                # foreground and visible background samples
                ufg = np.broadcast_to(q3 - QF_s[:, :, None] + xb_s[:, :, None], shape)
                ubg = np.broadcast_to(q3 - QB_s[:, :, None] + xb_s[:, :, None], shape)
                vb = np.broadcast_to(ys[:, :, None], shape)
                fg_col = _sample_masked(now.rgb, ufg, vb, Wfg > 1e-6)
                premult_fg = np.mean(Wfg[:, :, :, None] * fg_col, axis=1)
                alpha_fg = np.mean(Wfg, axis=1)
                bg_col = _sample_masked(now.rgb, ubg, vb, Wbg > 1e-6)
                premult_bg = np.mean(Wbg[:, :, :, None] * bg_col, axis=1)
                alpha_bg = np.mean(Wbg, axis=1)

                # revealed background: certified far-side tangent transport
                alpha_gap = np.zeros((R, M), "f")
                premult_gap = np.zeros((R, M, 3), "f")
                if cg.any():
                    abs_m = np.abs(m_s)
                    safe_m = abs_m >= MIN_GAP_SLOPE
                    slope_fade = ramp((abs_m - MIN_GAP_SLOPE) /
                                      (2.0 * MIN_GAP_SLOPE))
                    denom = s * m_s[:, :, None]
                    safe = safe_m[:, :, None] & (np.abs(denom) > 1e-6)
                    dy = np.zeros_like(r)
                    np.divide(r + GAP_MARGIN, denom, out=dy, where=safe)
                    dy = np.where(safe, dy, np.inf)
                    yprime = ys[:, :, None] + dy
                    y0f, y1f = float(y0), float(y0 + n - 1)
                    finite = np.isfinite(yprime)
                    yp_safe = np.where(finite, yprime, y0f)
                    Xyp = _eval_values(Xfit, sx[0], sx[-1], yp_safe - y0f)
                    xb_yp = Xyp - 0.5
                    u_h = xb_s[:, :, None] + s * r
                    margin = -s * (u_h - xb_yp)
                    in_track = finite & (yprime >= y0f) & (yprime <= y1f)
                    in_bounds = (finite & (u_h >= 0.0) & (u_h <= W - 1.001) &
                                 (yprime >= 0.0) & (yprime <= H - 1.001))
                    mfade = ramp((margin - 0.5 * GAP_CERT) /
                                 (GAP_MARGIN - GAP_CERT + 1e-6))
                    edge_cert = ramp((np.minimum(yprime - y0f, y1f - yprime) + 0.5) / 2.0)
                    trans_fade = ramp((MAX_TRANSPORT - np.abs(dy)) / 4.0)
                    conf_tr = (slope_fade[:, :, None] * mfade * edge_cert *
                               trans_fade)
                    ok_tr = safe & in_track & in_bounds & (margin >= 0.5)
                    conf_tr = np.where(ok_tr, conf_tr, 0.0)
                    Wg = cg * scale * conf_tr
                    if Wg.any():
                        gap_col = _sample_masked(now.rgb, u_h, yprime, Wg > 1e-6)
                        premult_gap = np.mean(Wg[:, :, :, None] * gap_col, axis=1)
                        alpha_gap = np.mean(Wg, axis=1)
                    # diagnostic fallback counters (per subsample footprint)
                    sup = (cg > 1e-4) & open_g[:, :, None]
                    if sup.any():
                        nsup = int(sup.sum())
                        stats["gap_samples"] += nsup
                        no_sl = sup & ~safe
                        stats["fallback_gap_slope"] += int(no_sl.sum())
                        rem = sup & ~no_sl
                        out_tr = rem & ~in_track
                        stats["fallback_gap_outside"] += int(out_tr.sum())
                        rem = rem & in_track
                        oob = rem & ~in_bounds
                        stats["fallback_gap_bounds"] += int(oob.sum())
                        rem = rem & in_bounds
                        marg = rem & (margin < 0.5)
                        stats["fallback_gap_margin"] += int(marg.sum())
                        rem = rem & ~marg
                        low = rem & (conf_tr < 0.995)
                        stats["fallback_gap_transport"] += int(low.sum())
                        narrow = rem & (edge_d < GAP_EDGE)
                        stats["fallback_gap_narrow"] += int(narrow.sum())

                # far layer combines visible background and gap fill
                a_sum = alpha_bg + alpha_gap
                alpha_far = np.clip(a_sum, 0.0, 1.0)
                premult_far = premult_bg + premult_gap
                over = a_sum > 1.0
                if over.any():
                    inv = 1.0 / np.maximum(a_sum[over], 1e-6)
                    premult_far[over] *= inv[:, None]

                col = ee * W + q_start + np.arange(M, dtype="i8")
                keys = rows[:, None].astype("i8") * (2 * W) + col[None, :]
                nfg = self._emit(rec, keys, near, alpha_fg, premult_fg, tid)
                nfar = self._emit(rec, keys, far, alpha_far, premult_far, tid)
                stats["fg_records"] += nfg
                stats["far_records"] += nfar
                stats["gap_records"] += int((alpha_gap > ALPHA_EPS).sum())

    # ---- record composition ----------------------------------------------
    def _compose(self, rec, orig, stats):
        out = orig.copy()
        if not rec["keys"]:
            return out, stats
        keys = np.concatenate(rec["keys"])
        depth = np.concatenate(rec["depth"])
        alpha = np.concatenate(rec["alpha"])
        premult = np.concatenate(rec["rgb"])
        tid = np.concatenate(rec["track"])
        order = np.lexsort((-depth, keys))
        keys = keys[order]
        depth = depth[order]
        alpha = alpha[order]
        premult = premult[order]
        tid = tid[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        ends = np.r_[starts[1:], len(keys)]
        counts = ends - starts
        stats["pixels_written"] = int(len(starts))
        flat = out.reshape(-1, 3)
        orig_flat = orig.reshape(-1, 3)
        single = counts == 1
        idx = starts[single]
        if len(idx):
            base = orig_flat[keys[idx]].astype("f")
            val = (1.0 - alpha[idx, None]) * base + premult[idx]
            flat[keys[idx]] = np.rint(val).clip(0, 255).astype("u1")
        multi = np.flatnonzero(~single)
        if not len(multi):
            return out, stats
        cn = counts[multi]
        small = cn <= MAX_DENSE_LAYERS
        big = np.flatnonzero(~small)
        if small.any():
            ms = multi[small]
            sts = starts[ms]
            cns = counts[ms]
            K = len(ms)
            Lmax = int(cns.max())
            A = np.zeros((K, Lmax), "f")
            P = np.zeros((K, Lmax, 3), "f")
            D = np.zeros((K, Lmax), "f")
            Tr = np.full((K, Lmax), -1, "i4")
            total = int(cns.sum())
            gid = np.repeat(np.arange(K), cns)
            offs = np.arange(total) - np.repeat(np.cumsum(cns) - cns, cns)
            src = np.repeat(sts, cns) + offs
            A[gid, offs] = alpha[src]
            P[gid, offs] = premult[src]
            D[gid, offs] = depth[src]
            Tr[gid, offs] = tid[src]
            conf_row = np.zeros(K, bool)
            for l in range(1, Lmax):
                has = cns > l
                tie = (has & (np.abs(D[:, l] - D[:, l - 1]) <= CONFLICT_DEPTH) &
                       (Tr[:, l] != Tr[:, l - 1]))
                conf_row |= tie
            if conf_row.any():
                A[conf_row] *= 0.5
                P[conf_row] *= 0.5
                stats["conflicts"] += int(conf_row.sum())
            trans = np.cumprod(1.0 - A, axis=1)
            pre = np.concatenate([np.ones((K, 1), "f"), trans[:, :-1]], axis=1)
            p_tot = np.sum(pre[:, :, None] * P, axis=1)
            t_tot = trans[:, -1]
            gkeys = keys[sts]
            base = orig_flat[gkeys].astype("f")
            val = p_tot + t_tot[:, None] * base
            flat[gkeys] = np.rint(val).clip(0, 255).astype("u1")
        for mi in big:
            g = multi[mi]
            sl = slice(starts[g], ends[g])
            key = keys[starts[g]]
            a = alpha[sl]
            p = premult[sl]
            d = depth[sl]
            t = tid[sl]
            tie = bool(np.any((np.abs(np.diff(d)) <= CONFLICT_DEPTH) &
                              (t[1:] != t[:-1])))
            if tie:
                a = a * 0.5
                p = p * 0.5
                stats["conflicts"] += 1
            trans = np.cumprod(1.0 - a)
            pre = np.r_[np.float32(1.0), trans[:-1]]
            base = orig_flat[key].astype("f")
            val = np.sum(pre[:, None] * p, axis=0) + trans[-1] * base
            flat[key] = np.rint(val).clip(0, 255).astype("u1")
        return out, stats

    # ---- public API -------------------------------------------------------
    def render(self, now, code, e, orig, past, cut):
        orig_arr = np.asarray(orig)
        if orig_arr.shape != (H, 2 * W, 3) or orig_arr.dtype != np.uint8:
            raise ValueError("Expected original 1080x3840 RGB SBS")
        n = len(e.get("x", ()))
        stats = {
            "edges": int(n), "changed": 0, "linked_edges": 0,
            "unlinked_edges": int(n), "tracks": 0, "strips": 0,
            "short_tracks": 0, "pixels_written": 0, "pixels_edited": 0,
            "fg_records": 0, "far_records": 0, "gap_records": 0,
            "gap_samples": 0, "fallback_gap_slope": 0,
            "fallback_gap_outside": 0, "fallback_gap_bounds": 0,
            "fallback_gap_margin": 0, "fallback_gap_transport": 0,
            "fallback_gap_narrow": 0, "fallback_unlinked": 0,
            "invalid_edges": 0, "conflicts": 0, "cut": int(bool(cut)),
        }
        if cut or n == 0:
            out = orig_arr.copy()
            mask = np.zeros((H, 2 * W), "u1")
            stats["fallback_unlinked"] = int(n)
            stats["changed"] = 0
            return out, mask, stats

        x = np.asarray(e["x"], "f")
        y = np.asarray(e["y"], "i8")
        s = np.asarray(e["s"], "i4")
        eye = np.asarray(e["eye"], "i4")
        if len(y) != n or len(s) != n or len(eye) != n:
            raise ValueError("Inconsistent edge arrays")
        near = np.asarray(e.get("near", np.zeros(n)), "f")
        far = np.asarray(e.get("far", np.zeros(n)), "f")
        if len(near) != n or len(far) != n:
            raise ValueError("Inconsistent depth arrays")
        valid = (np.isfinite(x) & np.isfinite(near) & np.isfinite(far) &
                 ((s == 1) | (s == -1)) & ((eye == 0) | (eye == 1)) &
                 (y >= 0) & (y < H) & (x > 1) & (x < W - 2))
        stats["invalid_edges"] = int(n - int(valid.sum()))
        if valid.any():
            if valid.all():
                ev = e
            else:
                ev = dict(e)
                for k, v in e.items():
                    try:
                        arr = np.asarray(v)
                        if arr.ndim >= 1 and len(arr) == n:
                            ev[k] = arr[valid]
                    except Exception:
                        ev[k] = v
        else:
            ev = None
        if ev is None:
            out = orig_arr.copy()
            mask = np.zeros((H, 2 * W), "u1")
            stats["changed"] = 0
            stats["unlinked_edges"] = int(n)
            stats["fallback_unlinked"] = int(n)
            return out, mask, stats
        x_ref, rgb_conf = _localize(now, x[valid], y[valid])
        tracks, used, short = self._tracks(now, code, ev, x_ref, rgb_conf)
        stats["tracks"] = int(len(tracks))
        stats["linked_edges"] = int(used)
        stats["strips"] = int(sum(t["strips"] for t in tracks))
        stats["short_tracks"] = int(short)
        stats["unlinked_edges"] = int(n - used)
        stats["fallback_unlinked"] = int(n - used)
        stats["conf_mean"] = float(np.mean([np.mean(t["conf"]) for t in tracks])) if tracks else 0.0
        if not tracks:
            out = orig_arr.copy()
            mask = np.zeros((H, 2 * W), "u1")
            return out, mask, stats

        rec = dict(keys=[], depth=[], alpha=[], rgb=[], track=[])
        for tr in tracks:
            self._render_track(tr, now, e, rec, stats)
        out, stats = self._compose(rec, orig_arr, stats)
        mask = np.any(out != orig_arr, axis=2).astype("u1")
        stats["changed"] = int(mask.sum())
        stats["pixels_edited"] = int(mask.sum())
        # convert any numpy scalars to plain numbers
        for k, v in list(stats.items()):
            if isinstance(v, (bool, np.bool_)):
                stats[k] = int(v)
            elif isinstance(v, (int, np.integer)):
                stats[k] = int(v)
            elif isinstance(v, (float, np.floating)):
                stats[k] = float(v)
        return out, mask, stats
