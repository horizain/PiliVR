"""Continuity of projected background corrections across causal frames."""
import cv2 as cv
import numpy as np

from da2_background import (Anchor as BaseAnchor, H, W, TWO_W, FRAC,
                            build_map, clip_rows, digest, sample2)
from da2_background_motion import (_decode, _edge_flow, _project_interp,
                                   _remote_change)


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
                # s points towards the person/occlusion in each eye.
                asign = np.where(aeye == 0, 1.0, -1.0).astype('f')
                au = aq.astype('f') + _decode(code[ay, ac])
                dsp = ((spatial_code[ay, ac].astype('f') - code[ay, ac].astype('f')) /
                       65535.0 * 192.0)
                keep0 = np.abs(dsp) > 1e-4
                if keep0.any():
                    ay, ac, aq, aeye, asign, au, dsp = (
                        a[keep0] for a in (ay, ac, aq, aeye, asign, au, dsp))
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
                        ay, ac, aq, aeye, asign, au, dsp = (
                            a[cond] for a in (ay, ac, aq, aeye, asign, au, dsp))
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
                            ay, ac, aq, aeye, asign, au, dsp, up, yp, me = (
                                a[ok] for a in (ay, ac, aq, aeye, asign, au, dsp,
                                                up, yp, me))
                            ue, inv = np.unique(me, return_inverse=True)
                            rc_u, rc_ok_u = _remote_change(
                                code, prev['orig'], depth, prev['depth'],
                                gray, prev['gray'], x[ue], y[ue], s[ue],
                                far[ue], near[ue], fdx[ue], fdy[ue])
                            rc = rc_u[inv]
                            rc_ok = rc_ok_u[inv]
                            if rc_ok.any():
                                ay, ac, aq, aeye, asign, au, dsp, up, yp, rc = (
                                    a[rc_ok] for a in (ay, ac, aq, aeye, asign, au,
                                                       dsp, up, yp, rc))
                                # Separate original and temporal history samples.
                                qprev_o = _project_interp(
                                    prev['orig'], up, yp, aeye)
                                qprev_t = _project_interp(
                                    prev['temporal'], up, yp, aeye)
                                # R>0: background moved further towards person;
                                # R<=0: background is already recovering.
                                R = (asign * ((aq.astype('f') - au) -
                                              (qprev_o - up)) - rc)
                                # Positive projected correction carried at source.
                                Cprev = np.maximum(
                                    0.0, asign * (qprev_o - qprev_t))
                                base = aeye * W
                                cm = base + np.clip(aq - 1, 0, W - 1).astype('i8')
                                cp = base + np.clip(aq + 1, 0, W - 1).astype('i8')
                                du_dq = 1.0 + 0.5 * (
                                    _decode(code[ay, cp]) - _decode(code[ay, cm]))
                                safe_du = np.where(du_dq > 0.05, du_dq, 1.0)
                                cap_proj = np.minimum(np.abs(dsp), 1.0) / safe_du
                                valid = (np.isfinite(qprev_o) & np.isfinite(qprev_t) &
                                         np.isfinite(R) & np.isfinite(Cprev) &
                                         np.isfinite(rc) & np.isfinite(dsp) &
                                         np.isfinite(du_dq) & (du_dq > 0.05) &
                                         (aq >= 1) & (aq <= W - 2))
                                upper = np.minimum(cap_proj, Cprev + 0.75)
                                upper = np.where(R <= 0.0,
                                                 np.minimum(upper, Cprev), upper)
                                lower = np.minimum(
                                    np.maximum(0.0, Cprev - 0.75), upper)
                                C = np.clip(
                                    np.clip(Cprev + 0.85 * R, 0.0, cap_proj),
                                    lower, upper)
                                C = np.where(valid & np.isfinite(C), C, 0.0)
                                mag = C * safe_du
                                if (mag > 0.0).any():
                                    dense = np.zeros((H, TWO_W), 'f')
                                    dense[ay, ac] = asign * mag
                                    sm = np.empty_like(dense)
                                    for ei in (0, 1):
                                        sl = slice(ei * W, (ei + 1) * W)
                                        sm[:, sl] = cv.GaussianBlur(
                                            np.ascontiguousarray(dense[:, sl]),
                                            (5, 5), 0)
                                    C_s = sm[ay, ac] * asign / safe_du
                                    C_s = np.clip(C_s, lower, upper)
                                    C_s = np.where(
                                        valid & np.isfinite(C_s), C_s, 0.0)
                                    mag_s = np.clip(
                                        C_s * safe_du, 0.0,
                                        np.minimum(np.abs(dsp), 1.0))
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
