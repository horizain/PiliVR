"""Causal visible-background sample anchoring near E4 518 occlusions."""
import hashlib

import cv2 as cv
import numpy as np

from da2_history import H, W, project, ramp

TWO_W = 2 * W
LO, HI = 0.55, 1.79
BAND = 40.0
MARGIN = 3.0
FRAC = 0.30
FAR_D = np.array([36.0, 44.0, 60.0], 'f')
PATH_T = np.linspace(0.0, 1.0, 5, dtype='f')
KSUM = float(sum(np.exp(-0.5 * (dy / 1.2) ** 2 - 0.5 * (dx / 1.0) ** 2)
                 for dy in range(-2, 3) for dx in range(-2, 3)))


def smin(x, cap, k):
    return np.maximum(0.5 * (x + cap - np.sqrt((x - cap) ** 2 + k * k)), 0.0)


def sample_row(field, y, x):
    x = np.clip(x, 0.0, W - 1.001)
    i = np.floor(x).astype('i8')
    f = (x - i).astype('f')
    return field[y, i] * (1.0 - f) + field[y, i + 1] * f


def sample2(field, x, y):
    x = np.clip(x, 0.0, W - 1.001)
    y = np.clip(y, 0.0, H - 1.001)
    ix = np.floor(x).astype('i8')
    iy = np.floor(y).astype('i8')
    fx = (x - ix).astype('f')
    fy = (y - iy).astype('f')
    a = field[iy, ix].astype('f')
    b = field[iy, ix + 1].astype('f')
    c = field[iy + 1, ix].astype('f')
    d = field[iy + 1, ix + 1].astype('f')
    return ((a * (1.0 - fx) + b * fx) * (1.0 - fy) +
            (c * (1.0 - fx) + d * fx) * fy)


def depth_path(depth, y, u, du, far, span):
    us = u[:, None] + PATH_T[None, :] * du[:, None]
    yy = np.broadcast_to(y[:, None], us.shape)
    z = sample_row(depth, yy, us)
    zmax, zmin = z.max(1), z.min(1)
    zlim = far + FRAC * span
    ok = np.isfinite(z).all(1) & (zmax < zlim) & (zmin > far - 0.15)
    wd = np.where(ok, ramp((zlim - zmax) / (0.10 * span + 0.01)), 0.0)
    return ok, wd.astype('f')


def digest(rgb, depth, code, ev=()):
    h = hashlib.blake2b(digest_size=16)
    for a in (rgb, depth, code) + tuple(ev):
        h.update(np.ascontiguousarray(a).view(np.uint8).ravel())
    return h.digest()


def clip_rows(code, y, col, delta):
    if not len(y):
        return delta.copy()
    brk = np.r_[True, (y[1:] != y[:-1]) | (col[1:] != col[:-1] + 1)]
    starts = np.flatnonzero(brk)
    lengths = np.diff(np.r_[starts, len(y)])
    nseg, maxL = len(starts), int(lengths.max())
    pidx = np.arange(maxL + 2)
    poscol = col[starts][:, None] + pidx[None, :] - 1
    posy = np.broadcast_to(y[starts][:, None], poscol.shape)
    D0 = (code[posy, np.clip(poscol, 0, TWO_W - 1)].astype('f') / 65535.0 - 0.5) * 192.0
    U0 = poscol.astype('f') + D0
    pair_valid = pidx[None, :-1] <= lengths[:, None]
    D0 = np.where(pair_valid, U0[:, 1:] - U0[:, :-1], 1.0)
    a = D0 - (LO + 0.005)
    b = (HI - 0.005) - D0
    sidx = starts[:, None] + np.arange(maxL)[None, :]
    svalid = np.arange(maxL)[None, :] < lengths[:, None]
    vals = np.where(svalid, delta[np.clip(sidx, 0, len(delta) - 1)], 0.0)
    v = np.zeros((nseg, maxL + 2), 'f')
    v[:, 1:1 + maxL] = vals
    pos_any, neg_any = (vals > 0).any(1), (vals < 0).any(1)
    mixed = pos_any & neg_any
    Lp, Rp = v.copy(), v.copy()
    for p in range(1, maxL + 2):
        Lp[:, p] = np.minimum(Lp[:, p], Lp[:, p - 1] + b[:, p - 1])
    for p in range(maxL, -1, -1):
        Rp[:, p] = np.minimum(Rp[:, p], Rp[:, p + 1] + a[:, p])
    envp = np.minimum(Lp, Rp)
    n = -v
    Ln, Rn = n.copy(), n.copy()
    for p in range(1, maxL + 2):
        Ln[:, p] = np.minimum(Ln[:, p], Ln[:, p - 1] + a[:, p - 1])
    for p in range(maxL, -1, -1):
        Rn[:, p] = np.minimum(Rn[:, p], Rn[:, p + 1] + b[:, p])
    envn = np.minimum(Ln, Rn)
    chk = pidx[None, :] <= lengths[:, None] + 1
    chosen = np.where(pos_any[:, None], envp, envn)
    bad = mixed | ((chosen < -1e-5) & chk).any(1)
    env = np.where(pos_any[:, None], envp, np.where(neg_any[:, None], -envn, 0.0))
    env[bad] = 0.0
    out = np.zeros_like(delta)
    cv_ = env[:, 1:1 + maxL]
    idx = sidx[svalid]
    out[idx] = cv_[svalid]
    return out


def build_map(code, y, col, delta):
    out = code.copy()
    if not len(y):
        return out, np.zeros(0, bool)
    old = code[y, col]
    D0 = (old.astype('f') / 65535.0 - 0.5) * 192.0
    new = np.rint(((D0 + delta) / 192.0 + 0.5) * 65535.0).clip(0, 65535).astype('u2')
    keep = new != old
    out[y[keep], col[keep]] = new[keep]
    if keep.any():
        cy, cc = y[keep], col[keep]
        py = np.concatenate([cy, cy])
        px = np.concatenate([cc - 1, cc])
        ok = (px >= 0) & (px < TWO_W - 1)
        py, px = py[ok], px[ok]
        pk = np.unique(py * (TWO_W - 1) + px)
        py, px = pk // (TWO_W - 1), pk % (TWO_W - 1)
        ul = px + (out[py, px].astype('f') / 65535.0 - 0.5) * 192.0
        ur = (px + 1) + (out[py, px + 1].astype('f') / 65535.0 - 0.5) * 192.0
        bad = ((ur - ul) < LO - 1e-4) | ((ur - ul) > HI + 1e-4)
        if bad.any():
            badrows = np.unique(py[bad])
            drop = keep & np.isin(y, badrows)
            out[y[drop], col[drop]] = code[y[drop], col[drop]]
            keep[drop] = False
    return out, keep


class Anchor:
    def __init__(self):
        self.prev = None

    def process(self, now, code, e, index, cut=False):
        if code.shape != (H, TWO_W) or code.dtype != np.uint16:
            raise ValueError("Expected original 1080x3840 uint16 SBS inverse lookup")
        keys_e = ('x', 'y', 's', 'far', 'near')
        if not isinstance(e, dict) or any(k not in e for k in keys_e):
            raise ValueError("Malformed edge fields")
        x = np.asarray(e['x'], 'f').ravel()
        y = np.asarray(e['y'], 'i8').ravel()
        s = np.asarray(e['s'], 'f').ravel()
        far = np.asarray(e['far'], 'f').ravel()
        near = np.asarray(e['near'], 'f').ravel()
        n = len(x)
        if any(len(a) != n for a in (y, s, far, near)):
            raise ValueError("Malformed edge fields")
        if n and (not np.isfinite(x).all() or not np.isfinite(far).all() or
                  not np.isfinite(near).all() or not np.isin(s, (-1, 1)).all() or
                  y.min() < 0 or y.max() >= H):
            raise ValueError("Malformed edge fields")
        eye = (s < 0).astype('i8')
        gray = np.ascontiguousarray(now.gray)
        depth = np.asarray(now.depth, 'f')
        ev = (x, y.astype('f'), s, far, near) if n else ()
        dig = digest(now.rgb, depth, code, ev)
        prev = self.prev
        if n > 0 and (not cut) and prev is not None and prev['hash'] == dig and (
                index == prev['index'] + 1 or index == prev['index']):
            prev['index'] = index
            return prev['spatial'].copy(), prev['temporal'].copy(), dict(prev['stats'])
        if cut or prev is None or index != prev['index'] + 1:
            prev = None
        spatial_code = code.copy()
        stats = dict(edges=int(n), proposed=0, history=0,
                     spatial_pixels=0, temporal_pixels=0)
        final = None
        if n:
            xs = x[:, None] - s[:, None] * FAR_D[None, :]
            ys = np.broadcast_to(y[:, None], xs.shape)
            es = np.broadcast_to(eye[:, None], xs.shape)
            xb = (xs >= 2) & (xs <= W - 3)
            bvals = s[:, None] * (project(code, xs, ys, es) - xs)
            zfar = sample_row(depth, ys, xs)
            span_e = np.maximum(near - far, 1e-3)
            zlim_e = far + FRAC * span_e
            zr = np.ptp(zfar, axis=1)
            zd = np.abs(zfar - far[:, None]).max(1)
            bs = np.ptp(bvals, axis=1)
            b = np.median(bvals, axis=1)
            conf = (ramp((0.07 - zr) / 0.04) * ramp((1.2 - bs) / 0.8) *
                    ramp((0.12 - zd) / 0.06))
            edge_ok = (xb.all(1) & np.isfinite(bvals).all(1) & np.isfinite(zfar).all(1) &
                       (zfar < zlim_e[:, None]).all(1) &
                       (zfar > (far - 0.15)[:, None]).all(1) &
                       np.isfinite(b) & (np.abs(b) < 96))
            conf = np.where(edge_ok, conf, 0.0).astype('f')
            bsafe = np.where(np.isfinite(b), b, 0.0)
            qbg = x + s * bsafe
            qa, qb = qbg - s, qbg - s * BAND
            qlo = np.floor(np.minimum(qa, qb)).astype('i8')
            qhi = np.ceil(np.maximum(qa, qb)).astype('i8')
            M = int((qhi - qlo + 1).max())
            kk = np.arange(M)
            qgrid = qlo[:, None] + kk[None, :]
            rgrid = s[:, None] * (qbg[:, None] - qgrid.astype('f'))
            mask = ((kk[None, :] <= (qhi - qlo)[:, None]) &
                    (rgrid >= 1.0 - 1e-4) & (rgrid <= BAND + 1e-4) &
                    (qgrid > 80) & (qgrid < 1840) &
                    (conf[:, None] > 0.05) & edge_ok[:, None])
            sel = mask.ravel()
            if sel.any():
                ei = np.repeat(np.arange(n), M)[sel]
                q0 = qgrid.ravel()[sel]
                r0 = rgrid.ravel()[sel]
                y0, s0, eye0 = y[ei], s[ei], eye[ei]
                x0, far0, near0 = x[ei], far[ei], near[ei]
                conf0, b0 = conf[ei], bsafe[ei]
                col0 = eye0 * W + q0
                u0 = q0 + (code[y0, col0].astype('f') / 65535.0 - 0.5) * 192.0
                target = q0 - s0 * b0
                excess0 = s0 * (target - u0)
                dist0 = s0 * (x0 - u0)
                span0 = np.maximum(near0 - far0, 1e-3)
                allow0 = dist0 - MARGIN
                pot = (np.isfinite(u0) & (excess0 > 0.02) & (dist0 >= MARGIN) &
                       (u0 >= 2) & (u0 <= W - 3) & (allow0 > 0.01) & (r0 > 1.0))
                if pot.any():
                    ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0, b0, col0, u0, excess0, dist0, span0, allow0 = (
                        a[pot] for a in (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0, b0,
                                         col0, u0, excess0, dist0, span0, allow0))
                    win = conf0 * ramp((r0 - 1.0) / 3.0)
                    m0 = smin(smin(excess0, 4.0, 0.10) * win, allow0, 0.03)
                    du0 = s0 * m0
                    okp, wd = depth_path(depth, y0, u0, du0, far0, span0)
                    valid0 = (okp & (m0 > 0.03) & (u0 + du0 > 2) & (u0 + du0 < W - 3) &
                              (allow0 > 0.02))
                    dinit = np.where(valid0, m0 * wd, 0.0).astype('f')
                    wcoh = np.where(valid0, win * wd, 0.0).astype('f')
                    keys = y0 * TWO_W + col0
                    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
                    uniq = cnt[inv] == 1
                    ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0, col0, u0, excess0, dist0, span0, allow0, keys, dinit, wcoh = (
                        a[uniq] for a in (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0,
                                          col0, u0, excess0, dist0, span0, allow0, keys, dinit, wcoh))
                    proposed = int((wcoh > 0).sum())
                    stats['proposed'] = proposed
                    order = np.argsort(keys, kind='stable')
                    ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0, col0, u0, excess0, dist0, span0, allow0, keys, dinit, wcoh = (
                        a[order] for a in (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0,
                                           col0, u0, excess0, dist0, span0, allow0, keys, dinit, wcoh))
                    m = len(keys)
                    num = np.zeros(m, 'f')
                    den = np.zeros(m, 'f')
                    deny = np.zeros(m, 'f')
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            nk = keys + dy * TWO_W + dx
                            pos = np.searchsorted(keys, nk)
                            pc = np.minimum(pos, m - 1)
                            hit = ((pos < m) & (keys[pc] == nk) &
                                   (y0 + dy >= 0) & (y0 + dy < H) &
                                   (eye0[pc] == eye0) & (s0[pc] == s0) &
                                   (np.abs(x0[pc] - x0) <= 24.0) &
                                   (q0[pc] + dx >= 0) & (q0[pc] + dx < W))
                            wsp = np.exp(-0.5 * (dy / 1.2) ** 2 - 0.5 * (dx / 1.0) ** 2)
                            c = np.where(hit, wsp * wcoh[pc], 0.0)
                            num += c * dinit[pc]
                            den += c
                            if dy:
                                deny += c
                    raw = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
                    nconf = np.clip(den / KSUM, 0.0, 1.0)
                    mag = np.where(deny > 1e-6,
                                   raw * ramp((nconf - 0.36) / 0.58), 0.0)
                    mag = np.maximum(mag, 0.0)
                    mag = smin(mag, np.minimum(4.0, excess0), 0.08)
                    mag = smin(mag, allow0, 0.03) * conf0 * ramp((r0 - 1.0) / 3.0)
                    mag = smin(mag, allow0, 0.02)
                    okp, wd = depth_path(depth, y0, u0, s0 * mag, far0, span0)
                    mag = np.where(okp, mag * wd, 0.0)
                    u1 = u0 + s0 * mag
                    valid = ((den > 1e-6) & (mag > 0.03) & (u1 > 2) & (u1 < W - 3) &
                             (dist0 - mag >= MARGIN - 1e-4))
                    if valid.any():
                        fields = (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0,
                                  col0, u0, excess0, dist0, span0, allow0, keys, mag)
                        (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0,
                         col0, u0, excess0, dist0, span0, allow0, keys, mag) = (
                            a[valid] for a in fields)
                        delta = s0 * mag
                        clipped = clip_rows(code, y0, col0, delta)
                        spatial_code, keep = build_map(code, y0, col0, clipped)
                        spatial_pixels = int(keep.sum())
                        stats['spatial_pixels'] = spatial_pixels
                        if keep.any():
                            (ei, q0, r0, y0, s0, eye0, x0, far0, near0, conf0,
                             col0, u0, excess0, dist0, span0, dsp) = (
                                a[keep] for a in (ei, q0, r0, y0, s0, eye0, x0, far0,
                                                  near0, conf0, col0, u0, excess0,
                                                  dist0, span0, clipped))
                            final = dict(ei=ei, q=q0, r=r0, y=y0, s=s0, eye=eye0, x=x0,
                                         far=far0, near=near0, conf=conf0, col=col0, u=u0,
                                         excess=excess0, dist0=dist0, span=span0, delta=dsp)
        temporal_code = spatial_code.copy()
        history = 0
        temporal_pixels = stats['spatial_pixels']
        if final is not None and prev is not None and prev['nsup'] > 0:
            ey, ec, eq, ess, ex = (final[k] for k in ('y', 'col', 'q', 's', 'x'))
            efar, enear, econ = final['far'], final['near'], final['conf']
            eu, eex, ed0, espan, er, eei, edsp = (
                final['u'], final['excess'], final['dist0'], final['span'], final['r'],
                final['ei'], final['delta'])
            ue, inv = np.unique(eei, return_inverse=True)
            nu = len(ue)
            px = x[ue][:, None] - s[ue][:, None] * FAR_D[None, :]
            py = np.broadcast_to(y[ue][:, None].astype('f'), px.shape)
            pbound = (px >= 1) & (px <= W - 2) & (py >= 1) & (py <= H - 2)
            pxc = np.clip(px, 1, W - 2)
            pyc = np.clip(py, 1, H - 2)
            p = np.stack([pxc, pyc], -1).astype('f').reshape(-1, 1, 2)
            qf, stf, errf = cv.calcOpticalFlowPyrLK(
                prev['gray'], gray, p, None, winSize=(21, 21), maxLevel=3)
            qb, stb, _ = cv.calcOpticalFlowPyrLK(
                gray, prev['gray'], qf, None, winSize=(21, 21), maxLevel=3)
            p0 = p.reshape(-1, 2)
            q2 = np.where(np.isfinite(qf), qf, 0.0).reshape(-1, 2)
            b2 = qb.reshape(-1, 2)
            flow = q2 - p0
            back = b2 - p0
            epi = np.repeat(np.arange(nu), 3)
            farp = far[ue][epi]
            spanp = np.maximum(near[ue][epi] - farp, 1e-3)
            zlimp = farp + FRAC * spanp
            good = (stf[:, 0] > 0) & (stb[:, 0] > 0) & (errf[:, 0] < 20) & \
                np.isfinite(qf[:, 0]).all(1) & np.isfinite(flow).all(1) & np.isfinite(back).all(1) & \
                (np.linalg.norm(back, axis=1) < 0.8) & (np.abs(flow[:, 0]) < 48) & \
                (np.abs(flow[:, 1]) < 24) & pbound.ravel() & \
                (q2[:, 0] >= 1) & (q2[:, 0] <= W - 2) & (q2[:, 1] >= 1) & (q2[:, 1] <= H - 2)
            gp = sample2(prev['gray'], p0[:, 0], p0[:, 1])
            gn = sample2(gray, q2[:, 0], q2[:, 1])
            zp = sample2(prev['depth'], p0[:, 0], p0[:, 1])
            zn = sample2(depth, q2[:, 0], q2[:, 1])
            good &= (np.abs(gp - gn) <= 12.0) & (zp < zlimp) & (zn < zlimp) & \
                (zp > farp - 0.15) & (zn > farp - 0.15) & (np.abs(zp - zn) <= 0.06)
            g = good.reshape(nu, 3)
            fl = flow.reshape(nu, 3, 2)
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
            flow_ok = (cnt >= 2) & (spread <= 1.5) & np.isfinite(medx) & np.isfinite(medy)
            flow_w = np.where(flow_ok, ramp((2.0 - spread) / 1.5), 0.0).astype('f')
            gp0 = sample2(prev['gray'], p0[:, 0], p0[:, 1]).reshape(nu, 3)
            gn0 = sample2(gray, p0[:, 0], p0[:, 1]).reshape(nu, 3)
            zp0 = sample2(prev['depth'], p0[:, 0], p0[:, 1]).reshape(nu, 3)
            zn0 = sample2(depth, p0[:, 0], p0[:, 1]).reshape(nu, 3)
            fp0 = farp.reshape(nu, 3)
            zlp0 = zlimp.reshape(nu, 3)
            pb3 = pbound.reshape(nu, 3)
            direct = (pb3 & (np.abs(gp0 - gn0) <= 3.5) & (np.abs(zp0 - zn0) <= 0.03) &
                      (zp0 < zlp0) & (zn0 < zlp0) &
                      (zp0 > fp0 - 0.15) & (zn0 > fp0 - 0.15)).all(1)
            idok = (~flow_ok) & direct
            medx = np.where(idok, 0.0, medx)
            medy = np.where(idok, 0.0, medy)
            flow_ok |= idok
            flow_w = np.where(idok, 0.5, flow_w).astype('f')
            fok = flow_ok[inv]
            fdx = medx[inv]
            fdy = medy[inv]
            fw = flow_w[inv]
            yp = ey - fdy
            qp = eq - fdx
            cond = (fok & (yp >= 0) & (yp < H - 1) & (qp >= 0) & (qp < W - 1) &
                    (eu >= 2) & (eu <= W - 3))
            ypc = np.clip(yp, 0, H - 1.001)
            y0 = np.floor(ypc).astype('i8')
            y1 = np.minimum(y0 + 1, H - 1)
            fy = (ypc - y0).astype('f')
            qpc = np.clip(qp, 0, W - 1.001)
            c0 = np.floor(qpc).astype('i8')
            c1 = np.minimum(c0 + 1, W - 1)
            fx = (qpc - c0).astype('f')
            bc = final['eye'] * W
            col00, col01 = bc + c0, bc + c1
            ps = prev['support']
            supok = (ps[y0, col00] & ps[y0, col01] & ps[y1, col00] & ps[y1, col01])
            cond &= supok
            pc = prev['temporal']
            d00 = (pc[y0, col00].astype('f') / 65535.0 - 0.5) * 192.0
            d01 = (pc[y0, col01].astype('f') / 65535.0 - 0.5) * 192.0
            d10 = (pc[y1, col00].astype('f') / 65535.0 - 0.5) * 192.0
            d11 = (pc[y1, col01].astype('f') / 65535.0 - 0.5) * 192.0
            dp = (1.0 - fy) * ((1.0 - fx) * d00 + fx * d01) + fy * ((1.0 - fx) * d10 + fx * d11)
            uprev = qp + dp
            uhist = uprev + fdx
            dhist = uhist - eu
            disth = ess * (ex - uhist)
            gprev = sample2(prev['gray'], uprev, yp)
            gnow = sample2(gray, uhist, ey)
            zprev = sample2(prev['depth'], uprev, yp)
            znow = sample2(depth, uhist, ey)
            zlim = efar + FRAC * espan
            pdiff = np.abs(gprev - gnow)
            zdiff = np.abs(zprev - znow)
            photo = (pdiff <= 12.0) & (zprev < zlim) & (znow < zlim) & \
                (zprev > efar - 0.15) & (znow > efar - 0.15) & (zdiff <= 0.06)
            diff = np.abs(uhist - (eu + edsp))
            agree = ramp((3.0 - diff) / 2.0)
            a = (0.5 * econ * fw * agree * ramp((12.0 - pdiff) / 8.0) *
                 ramp((0.06 - zdiff) / 0.04))
            a = np.minimum(a, 0.5)
            use_h = (cond & photo & (ess * dhist > 0.02) & (disth >= MARGIN) &
                     (uhist >= 2) & (uhist <= W - 3) & (uprev >= 1) & (uprev <= W - 2) &
                     (diff < 3.0) & (a > 0.02))
            mag0 = np.maximum(ess * edsp, 0.0)
            cap = np.minimum(np.minimum(4.0, np.maximum(ed0 - MARGIN, 0.0)),
                             np.maximum(eex, 0.0))
            magt = np.clip((1.0 - a) * mag0 + a * (ess * dhist), 0.0, cap)
            okh, _ = depth_path(depth, ey, eu, ess * magt, efar, espan)
            magt = np.where(okh, magt, 0.0)
            ut = eu + ess * magt
            goodh = use_h & okh & (magt > 0.03) & (ut > 2) & (ut < W - 3) & \
                (ed0 - magt >= MARGIN - 1e-4)
            hist_used = goodh
            dt = np.where(goodh, ess * magt, edsp).astype('f')
            if hist_used.any():
                clippedt = clip_rows(code, ey, ec, dt)
                temporal_code, keep_t = build_map(code, ey, ec, clippedt)
                temporal_pixels = int(keep_t.sum())
                history = int((hist_used & keep_t).sum())
        stats.update(history=int(history), temporal_pixels=int(temporal_pixels))
        support = temporal_code != code
        self.prev = dict(index=index, hash=dig, gray=gray.copy(), depth=depth.copy(),
                         spatial=spatial_code.copy(), temporal=temporal_code.copy(),
                         support=support, nsup=int(stats['temporal_pixels']),
                         stats=dict(stats))
        return spatial_code, temporal_code, stats
