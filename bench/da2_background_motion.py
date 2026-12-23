"""Motion-only causal temporal control for visible-background anchoring."""
import cv2 as cv
import numpy as np

from da2_background import (Anchor as BaseAnchor, H, W, TWO_W, FRAC,
                            build_map, clip_rows, digest, project, ramp,
                            sample2, smin)


def _decode(v):
    return (v.astype('f') / 65535.0 - 0.5) * 192.0


def _project_interp(code, x, y, eye):
    x = np.asarray(x, 'f')
    y = np.asarray(y, 'f')
    eye = np.asarray(eye, 'i8')
    yc = np.clip(y, 0.0, H - 1.001)
    y0 = np.floor(yc).astype('i8')
    y1 = np.minimum(y0 + 1, H - 1)
    fy = (yc - y0).astype('f')
    p0 = project(code, x, y0, eye)
    p1 = project(code, x, y1, eye)
    return p0 + fy * (p1 - p0)


def _edge_flow(now_gray, now_depth, prev_gray, prev_depth, x, y, s, far, near):
    n = len(x)
    if not n:
        z = np.zeros(0, 'f')
        return np.zeros(0, bool), z, z, z
    offs = np.array([32.0, 46.0, 55.0], 'f')
    px = x[:, None] - s[:, None] * offs[None, :]
    py = np.broadcast_to(y[:, None].astype('f'), px.shape)
    pbound = (px >= 1) & (px <= W - 2) & (py >= 1) & (py <= H - 2)
    pxc = np.clip(px, 1, W - 2)
    pyc = np.clip(py, 1, H - 2)
    p = np.stack([pxc, pyc], -1).astype('f').reshape(-1, 1, 2)
    qf, stf, errf = cv.calcOpticalFlowPyrLK(
        now_gray, prev_gray, p, None, winSize=(21, 21), maxLevel=3)
    qfin = np.where(np.isfinite(qf), qf, p).astype('f')
    qb, stb, _ = cv.calcOpticalFlowPyrLK(
        prev_gray, now_gray, qfin, None, winSize=(21, 21), maxLevel=3)
    p0 = p.reshape(-1, 2)
    q2 = np.where(np.isfinite(qf), qf, 0.0).reshape(-1, 2)
    b2 = qb.reshape(-1, 2)
    flow = q2 - p0
    back = b2 - p0
    epi = np.repeat(np.arange(n), 3)
    farp = far[epi]
    spanp = np.maximum(near[epi] - farp, 1e-3)
    zlimp = farp + FRAC * spanp
    good = ((stf[:, 0] > 0) & (stb[:, 0] > 0) & (errf[:, 0] < 20) &
            np.isfinite(qf[:, 0]).all(1) & np.isfinite(qb[:, 0]).all(1) &
            np.isfinite(flow).all(1) & np.isfinite(back).all(1) &
            (np.linalg.norm(back, axis=1) < 0.8) &
            (np.abs(flow[:, 0]) < 48) & (np.abs(flow[:, 1]) < 24) &
            pbound.ravel() & (q2[:, 0] >= 1) & (q2[:, 0] <= W - 2) &
            (q2[:, 1] >= 1) & (q2[:, 1] <= H - 2))
    gp = sample2(now_gray, p0[:, 0], p0[:, 1])
    gn = sample2(prev_gray, q2[:, 0], q2[:, 1])
    zp = sample2(now_depth, p0[:, 0], p0[:, 1])
    zn = sample2(prev_depth, q2[:, 0], q2[:, 1])
    good &= ((np.abs(gp - gn) <= 12.0) & (zp < zlimp) & (zn < zlimp) &
             (zp > farp - 0.15) & (zn > farp - 0.15) &
             (np.abs(zp - zn) <= 0.06))
    g = good.reshape(n, 3)
    fl = flow.reshape(n, 3, 2)
    cnt = g.sum(1)
    sx = np.where(g, fl[..., 0], 0.0).sum(1)
    sy = np.where(g, fl[..., 1], 0.0).sum(1)
    mnx = np.where(g, fl[..., 0], np.inf).min(1)
    mxx = np.where(g, fl[..., 0], -np.inf).max(1)
    mny = np.where(g, fl[..., 1], np.inf).min(1)
    mxy = np.where(g, fl[..., 1], -np.inf).max(1)
    ax = np.where(cnt == 3, mnx, 0.0)
    bx = np.where(cnt == 3, mxx, 0.0)
    ay = np.where(cnt == 3, mny, 0.0)
    by = np.where(cnt == 3, mxy, 0.0)
    medx = np.where(cnt == 3, sx - ax - bx, np.where(cnt == 2, sx * 0.5, sx))
    medy = np.where(cnt == 3, sy - ay - by, np.where(cnt == 2, sy * 0.5, sy))
    spread = np.maximum(mxx - mnx, mxy - mny)
    flow_ok = ((cnt >= 2) & (spread <= 1.5) &
               np.isfinite(medx) & np.isfinite(medy))
    flow_w = np.where(flow_ok, ramp((2.0 - spread) / 1.5), 0.0).astype('f')
    gp0 = sample2(now_gray, p0[:, 0], p0[:, 1]).reshape(n, 3)
    gn0 = sample2(prev_gray, p0[:, 0], p0[:, 1]).reshape(n, 3)
    zp0 = sample2(now_depth, p0[:, 0], p0[:, 1]).reshape(n, 3)
    zn0 = sample2(prev_depth, p0[:, 0], p0[:, 1]).reshape(n, 3)
    fp0 = farp.reshape(n, 3)
    zlp0 = zlimp.reshape(n, 3)
    pb3 = pbound.reshape(n, 3)
    direct = (pb3 & (np.abs(gp0 - gn0) <= 3.5) &
              (np.abs(zp0 - zn0) <= 0.03) &
              (zp0 < zlp0) & (zn0 < zlp0) &
              (zp0 > fp0 - 0.15) & (zn0 > fp0 - 0.15)).all(1)
    idok = (~flow_ok) & direct
    medx = np.where(idok, 0.0, medx)
    medy = np.where(idok, 0.0, medy)
    flow_ok |= idok
    flow_w = np.where(idok, 0.5, flow_w).astype('f')
    return flow_ok, medx.astype('f'), medy.astype('f'), flow_w


def _remote_change(code, prev_code, depth, prev_depth, gray, prev_gray,
                   x, y, s, far, near, dx, dy):
    m = len(x)
    if not m:
        return np.zeros(0, 'f'), np.zeros(0, bool)
    offs = np.array([42.0, 54.0], 'f')
    r = x[:, None].astype('f') - s[:, None].astype('f') * offs[None, :]
    rp = r + dx[:, None].astype('f')
    ry = np.broadcast_to(y[:, None].astype('f'), r.shape)
    ryp = ry + dy[:, None].astype('f')
    eye = (s < 0).astype('i8')
    ee = np.broadcast_to(eye[:, None], r.shape)
    y2 = np.broadcast_to(y[:, None].astype('i8'), r.shape)
    far2 = far[:, None].astype('f')
    near2 = near[:, None].astype('f')
    span = np.maximum(near2 - far2, 1e-3)
    zlim = far2 + FRAC * span
    on = ((r >= 1.0) & (r <= W - 2.0) & (rp >= 1.0) & (rp <= W - 2.0) &
          (ry >= 1.0) & (ry <= H - 2.0) & (ryp >= 1.0) & (ryp <= H - 2.0))
    qc = project(code, r, y2, ee)
    qp = _project_interp(prev_code, rp, ryp, ee)
    rc = s[:, None].astype('f') * ((qc - r) - (qp - rp))
    zc = sample2(depth, r, ry)
    zp = sample2(prev_depth, rp, ryp)
    gc = sample2(gray, r, ry)
    gp = sample2(prev_gray, rp, ryp)
    ok = (on & np.isfinite(rc) & np.isfinite(qc) & np.isfinite(qp) &
          np.isfinite(zc) & np.isfinite(zp) & np.isfinite(gc) & np.isfinite(gp) &
          (zc < zlim) & (zp < zlim) & (zc > far2 - 0.15) & (zp > far2 - 0.15) &
          (np.abs(zc - zp) <= 0.06) & (np.abs(gc - gp) <= 12.0))
    cnt = ok.sum(1)
    val = np.where(ok, rc, 0.0).sum(1) / np.maximum(cnt, 1)
    return val.astype('f'), cnt > 0


class Anchor(BaseAnchor):
    def __init__(self):
        super().__init__()
        self.mprev = None

    def process(self, now, code, e, index, cut=False):
        spatial_code, _, base_stats = super().process(now, code, e, index, cut)
        x = np.asarray(e['x'], 'f').ravel()
        y = np.asarray(e['y'], 'i8').ravel()
        s = np.asarray(e['s'], 'f').ravel()
        far = np.asarray(e['far'], 'f').ravel()
        near = np.asarray(e['near'], 'f').ravel()
        n = len(x)
        eye_e = (s < 0).astype('i8')
        gray = np.ascontiguousarray(now.gray)
        depth = np.asarray(now.depth, 'f')
        ev = (x, y.astype('f'), s, far, near) if n else ()
        dig = digest(now.rgb, depth, code, ev)
        prev = self.mprev
        if (n > 0 and not cut and prev is not None and prev['hash'] == dig and
                (index == prev['index'] + 1 or index == prev['index'])):
            prev['index'] = index
            return spatial_code, prev['temporal'].copy(), dict(prev['stats'])
        stats = dict(base_stats)
        temporal_code = code.copy()
        history = 0
        temporal_pixels = 0
        usable = (prev is not None and not cut and n > 0 and
                  index == prev['index'] + 1)
        if usable:
            ay, ac = np.nonzero(spatial_code != code)
            if len(ay):
                aq = ac % W
                aeye = (ac // W).astype('i8')
                asign = np.where(aeye == 0, 1.0, -1.0).astype('f')
                au = aq.astype('f') + _decode(code[ay, ac])
                dsp = ((spatial_code[ay, ac].astype('f') - code[ay, ac].astype('f')) /
                       65535.0 * 192.0)
                acap = np.minimum(np.abs(dsp), 4.0)
                keep0 = acap > 1e-4
                if keep0.any():
                    ay, ac, aq, aeye, asign, au, acap = (
                        a[keep0] for a in (ay, ac, aq, aeye, asign, au, acap))
                    fok, fdx, fdy, fw = _edge_flow(
                        gray, depth, prev['gray'], prev['depth'],
                        x, y, s, far, near)
                    erow = (eye_e * H + y).astype('f8')
                    ekey = erow * 4096.0 + x.astype('f8')
                    order = np.argsort(ekey, kind='stable')
                    ekey_s = ekey[order]
                    erow_s = erow[order]
                    ex_s = x[order]
                    arow = (aeye * H + ay).astype('f8')
                    target = au + asign * 16.0
                    qkey = arow * 4096.0 + target.astype('f8')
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
                    mfar = far[me]
                    mnear = near[me]
                    dist_fg = asign * (mx - au)
                    cond = (matched & (ms == asign) & fok[me] & (fw[me] > 0.05) &
                            (dist_fg >= 2.0) & (dist_fg <= 52.0))
                    if cond.any():
                        ay, ac, aq, aeye, asign, au, acap = (
                            a[cond] for a in (ay, ac, aq, aeye, asign, au, acap))
                        me = me[cond]
                        mfar = mfar[cond]
                        mnear = mnear[cond]
                        dx = fdx[me]
                        dy = fdy[me]
                        up = au + dx
                        yp = ay.astype('f') + dy
                        mspan = np.maximum(mnear - mfar, 1e-3)
                        mzlim = mfar + FRAC * mspan
                        on = ((au >= 1.0) & (au <= W - 2.0) &
                              (up >= 1.0) & (up <= W - 2.0) &
                              (ay >= 1) & (ay <= H - 2) &
                              (yp >= 1.0) & (yp <= H - 2.0) &
                              (aq >= 1) & (aq <= W - 2))
                        zcur = sample2(depth, au, ay.astype('f'))
                        zprev = sample2(prev['depth'], up, yp)
                        gcur = sample2(gray, au, ay.astype('f'))
                        gprev = sample2(prev['gray'], up, yp)
                        ok = (on & np.isfinite(zcur) & np.isfinite(zprev) &
                              np.isfinite(gcur) & np.isfinite(gprev) &
                              (zcur < mzlim) & (zprev < mzlim) &
                              (zcur > mfar - 0.15) & (zprev > mfar - 0.15) &
                              (np.abs(zcur - zprev) <= 0.06) &
                              (np.abs(gcur - gprev) <= 12.0))
                        if ok.any():
                            ay, ac, aq, aeye, asign, au, acap, up, yp, me = (
                                a[ok] for a in (ay, ac, aq, aeye, asign, au, acap,
                                                up, yp, me))
                            ue, inv = np.unique(me, return_inverse=True)
                            rc_u, rc_ok_u = _remote_change(
                                code, prev['orig'], depth, prev['depth'],
                                gray, prev['gray'], x[ue], y[ue], s[ue],
                                far[ue], near[ue], fdx[ue], fdy[ue])
                            rc = rc_u[inv]
                            rc_ok = rc_ok_u[inv]
                            if rc_ok.any():
                                ay, ac, aq, aeye, asign, au, acap, up, yp, rc = (
                                    a[rc_ok] for a in (ay, ac, aq, aeye, asign, au,
                                                       acap, up, yp, rc))
                                qprev = _project_interp(
                                    prev['temporal'], up, yp, aeye)
                                d = asign * (aq - au)
                                dprev = asign * (qprev - up)
                                residual = d - dprev - rc
                                base = aeye * W
                                cm = base + np.clip(aq - 1, 0, W - 1).astype('i8')
                                cp = base + np.clip(aq + 1, 0, W - 1).astype('i8')
                                du_dq = 1.0 + 0.5 * (
                                    _decode(code[ay, cp]) - _decode(code[ay, cm]))
                                valid = (np.isfinite(qprev) & np.isfinite(residual) &
                                         np.isfinite(dprev) & np.isfinite(rc) &
                                         np.isfinite(du_dq) & (du_dq > 0.05) &
                                         (aq >= 1) & (aq <= W - 2))
                                mag = np.where(
                                    valid,
                                    np.maximum(residual, 0.0) * 0.65 * du_dq,
                                    0.0).astype('f')
                                mag = np.where(np.isfinite(mag), mag, 0.0)
                                mag = smin(mag, acap, 0.08)
                                mag = smin(mag, 1.0, 0.05)
                                mag = np.where(valid & (mag > 0.0), mag, 0.0)
                                if (mag > 0.0).any():
                                    dense = np.zeros((H, TWO_W), 'f')
                                    dense[ay, ac] = asign * mag
                                    sm = np.empty_like(dense)
                                    for ei in (0, 1):
                                        sl = slice(ei * W, (ei + 1) * W)
                                        sm[:, sl] = cv.GaussianBlur(
                                            np.ascontiguousarray(dense[:, sl]),
                                            (5, 5), 0)
                                    mag_s = np.clip(
                                        sm[ay, ac] * asign, 0.0,
                                        np.minimum(acap, 1.0))
                                    valid_s = valid & (mag_s > 0.02)
                                    if valid_s.any():
                                        ayv = ay[valid_s]
                                        acv = ac[valid_s]
                                        delta = (asign[valid_s] *
                                                 mag_s[valid_s]).astype('f')
                                        order2 = np.argsort(
                                            ayv * TWO_W + acv, kind='stable')
                                        ayv = ayv[order2]
                                        acv = acv[order2]
                                        delta = delta[order2]
                                        clipped = clip_rows(code, ayv, acv, delta)
                                        temporal_code, keep_t = build_map(
                                            code, ayv, acv, clipped)
                                        temporal_pixels = int(keep_t.sum())
                                        history = temporal_pixels
        stats.update(history=int(history), temporal_pixels=int(temporal_pixels))
        self.mprev = dict(index=index, hash=dig, orig=code.copy(),
                          temporal=temporal_code.copy(), gray=gray.copy(),
                          depth=depth.copy(), stats=dict(stats))
        return spatial_code, temporal_code, stats
