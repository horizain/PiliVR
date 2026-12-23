"""P5: physical soft-alpha separation of motion-blurred 518 silhouettes.

Replays the frozen P4 stable geometry to locate its sparse boundary bands,
estimates foreground/background colours from the original horizontal ramp,
separates the source mixture by colour-line projection and composites the
unmixed layers on the target eye's own background.  ``clean`` keeps the
estimated soft alpha; ``p5`` applies a bounded monotone S-curve to confident
mixed transitions.  Empty, cut and unsupported frames return P4 unchanged.
"""
import numpy as np

import da2_p4
from da2_history import H, W, ramp, rgb_samples

SAFE_T, TAPER = da2_p4.SAFE_T, da2_p4.TAPER
EDGE_R = 12.0
OFF_F = np.arange(10, 19)
OFF_B = np.arange(-18, -9)
OFF_T = np.arange(-9, 10)
ROWS = np.array([-1, 0, 1], 'i8')
K_CURVE = 1.3
AMIN = 0.35


def _norm(a):
    return np.sqrt((a * a).sum(-1))


def _alpha(c, f, b, inv, contrast):
    l = f - b
    a = np.clip(((c - b) * l).sum(-1) * inv, 0.0, 1.0)
    d = c - (a[:, None] * f + (1.0 - a[:, None]) * b)
    r = ramp(1.0 - _norm(d) / np.maximum(8.0, 0.32 * contrast))
    return a, d, r


def _steep(a, conf):
    gate = ramp(np.minimum(a, 1.0 - a) / 0.08) * ramp((conf - 0.4) / 0.3)
    return np.clip(a + K_CURVE * a * (1.0 - a) * (a - 0.5) * gate, 0.0, 1.0)


def _edge_model(now, x, y, s):
    n = len(x)
    rows = np.clip(y[:, None] + ROWS[None, :], 0, H - 1)
    xi_f = np.clip(np.rint(x[:, None, None] + s[:, None, None] * OFF_F), 0, W - 1).astype('i8')
    xi_b = np.clip(np.rint(x[:, None, None] + s[:, None, None] * OFF_B), 0, W - 1).astype('i8')
    f3 = np.median(now.rgb[rows[:, :, None], xi_f], axis=2).astype('f')
    b3 = np.median(now.rgb[rows[:, :, None], xi_b], axis=2).astype('f')
    l3 = f3 - b3
    c2 = (l3 * l3).sum(-1)
    contrast = np.sqrt(c2)
    inv = 1.0 / np.maximum(c2, 1e-6)
    xi_t = np.clip(np.rint(x[:, None, None] + s[:, None, None] * OFF_T), 0, W - 1).astype('i8')
    c3 = now.rgb[rows[:, :, None], xi_t].astype('f')
    a3 = np.clip(((c3 - b3[:, :, None, :]) * l3[:, :, None, :]).sum(-1) *
                 inv[:, :, None], 0.0, 1.0)
    res = _norm(c3 - (a3[..., None] * f3[:, :, None, :] +
                      (1.0 - a3[..., None]) * b3[:, :, None, :]))
    ratio = np.median(res, axis=-1) / np.maximum(contrast, 1.0)
    basic = contrast > 16.0
    basic &= (a3[:, :, 0] < 0.55) & (a3[:, :, -1] > 0.45)
    mono = (np.diff(a3, axis=-1) >= -0.10).mean(-1)
    mixed = ((a3 > 0.08) & (a3 < 0.92)).sum(-1)
    pos, neg = a3 > 0.15, a3 < 0.85
    first = pos.argmax(-1)
    last = (len(OFF_T) - 1) - neg[..., ::-1].argmax(-1)
    basic &= (mono >= 0.7) & (mixed >= 2) & (last - first >= 2)
    cc = contrast[:, 1]
    near_ok = []
    for r in (0, 2):
        sim = ((_norm(f3[:, r] - f3[:, 1]) < 0.5 * cc + 12.0) &
               (_norm(b3[:, r] - b3[:, 1]) < 0.5 * cc + 12.0) &
               (np.abs(a3[:, r, 9] - a3[:, 1, 9]) < 0.25))
        near_ok.append(basic[:, r] & sim)
    rows_ok = basic[:, 1] & (near_ok[0] | near_ok[1])
    rel = (ramp((cc - 16.0) / 22.0) *
           ramp((0.34 - ratio[:, 1]) / 0.20) *
           ramp((mono[:, 1] - 0.65) / 0.25) *
           ramp((mixed[:, 1] - 1.0) / 2.0) *
           ramp((last[:, 1] - first[:, 1] - 1.0) / 2.0) *
           ramp((0.6 - a3[:, 1, 0]) / 0.3) *
           ramp((a3[:, 1, -1] - 0.4) / 0.3) * rows_ok)
    order = np.lexsort((x, y))
    hit = (np.diff(y[order]) == 0) & (np.diff(x[order]) < 32.0)
    amb = np.zeros(n, bool)
    amb[order[:-1][hit]] = True
    amb[order[1:][hit]] = True
    rel[amb] = 0.0
    return rel, f3[:, 1], b3[:, 1], inv[:, 1], cc


class Renderer:
    def __init__(self):
        self._p4 = da2_p4.Renderer()

    @staticmethod
    def _stats(candidates=0, accepted=0, clean=0, p5=0, **extra):
        s = dict(candidates=int(candidates), accepted=int(accepted),
                 changed_clean=int(clean), changed_p5=int(p5))
        s.update({k: int(v) if isinstance(v, (int, np.integer)) else float(v)
                  for k, v in extra.items()})
        return s

    def render(self, now, code, e, p4, donors, past, cut):
        if p4.shape != (H, 2 * W, 3) or p4.dtype != np.uint8:
            raise ValueError("Expected P4 1080x3840 RGB SBS")
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        n = len(x)
        if cut:
            self._p4.prev = None
            past = []
        near, bg = self._p4._shifts(now, code, e, x, y, s)
        coh = self._p4._coherence(now, past, e, x, y, s, eye, near, bg, cut)
        if cut or not n:
            return p4.copy(), p4.copy(), np.zeros((H, 2 * W), 'u1'), self._stats(edges=n)
        sn, sb, sc = coh[3], coh[4], coh[5]
        rel, fg, bgc, inv, contrast = _edge_model(now, x, y, s)

        q_bg = x[:, None] + s[:, None] * sb - 0.5
        q_fg = x[:, None] + s[:, None] * sn - 0.5
        qlo = np.minimum(q_fg, q_bg) - EDGE_R
        qhi = np.maximum(q_fg, q_bg) + EDGE_R
        qmin = np.clip(np.floor(qlo).astype('i4'), 2, W - 3)
        qmax = np.clip(np.ceil(qhi).astype('i4'), 2, W - 3)
        width = np.maximum(qmax - qmin + 1, 0)
        m = int(width.max())
        if m <= 0:
            return p4.copy(), p4.copy(), np.zeros((H, 2 * W), 'u1'), self._stats(edges=n)
        kk = np.arange(m, dtype='i4')
        q = qmin[..., None] + kk
        valid = kk[None, None, :] < width[..., None]
        qf = q.astype('f')
        env = (ramp((qf - qlo[..., None] + 0.5) / TAPER) *
               ramp((qhi[..., None] - qf + 0.5) / TAPER))
        sel = valid & (env * sc[:, None, None] > 1e-3)
        if not sel.any():
            return p4.copy(), p4.copy(), np.zeros((H, 2 * W), 'u1'), self._stats(edges=n)

        le, ley, _ = np.where(sel)
        yp = y[le]
        qp = q[sel]
        col = ley * W + qp
        qv = qp.astype('f')
        xp, sp = x[le], s[le]
        nv, bv = sn[le, ley], sb[le, ley]
        envv, confv = env[sel], sc[le]
        keys = yp * (2 * W) + col
        _, invu, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        conflicts = int((cnt[invu] > 1).sum())
        ok = cnt[invu] == 1
        if not ok.any():
            return p4.copy(), p4.copy(), np.zeros((H, 2 * W), 'u1'), self._stats(edges=n, conflicts=conflicts)
        idx = np.flatnonzero(ok)
        le, yp, col, qv = le[idx], yp[idx], col[idx], qv[idx]
        xp, sp, nv, bv = xp[idx], sp[idx], nv[idx], bv[idx]
        envv, confv = envv[idx], confv[idx]
        keys = keys[idx]

        yclip = np.clip(yp.astype('f'), 0, H - 2)
        clipx = lambda u: np.clip(u, 0.0, W - 1.001)
        c_f = rgb_samples(now.rgb, clipx(qv - sp * nv), yclip).astype('f')
        c_b = rgb_samples(now.rgb, clipx(qv - sp * bv), yclip).astype('f')
        fp, bp, ip, cp = fg[le], bgc[le], inv[le], contrast[le]
        a_f, d_f, r_f = _alpha(c_f, fp, bp, ip, cp)
        F_u = np.clip(fp + np.clip(d_f / np.maximum(a_f, AMIN)[:, None], -96, 96), 0, 255)
        a_b, d_b, r_b = _alpha(c_b, fp, bp, ip, cp)
        B_u = np.clip(bp + np.clip(d_b / np.maximum(1 - a_b, AMIN)[:, None], -96, 96), 0, 255)
        t_b = ramp(a_b / 0.08)
        B_exp = (1 - t_b[:, None]) * c_b + t_b[:, None] * B_u

        c_g = rgb_samples(now.rgb, clipx(x - s * SAFE_T),
                          np.clip(y.astype('f'), 0, H - 2)).astype('f')
        a_g, d_g, r_g = _alpha(c_g, fg, bgc, inv, contrast)
        B_safe = np.clip(bgc + np.clip(d_g / np.maximum(1 - a_g, AMIN)[:, None], -96, 96), 0, 255)
        w_safe = (1 - ramp((a_g - 0.15) / 0.35)) * r_g
        B_gap = w_safe[:, None] * B_safe + (1 - w_safe[:, None]) * bgc
        Bg = B_gap[le]

        w_b = 1.0 - ramp((a_b - 0.15) / 0.35)
        B_target = w_b[:, None] * B_exp + (1 - w_b[:, None]) * Bg
        r_bg = w_b * r_b + (1 - w_b) * r_g[le]
        relp = a_f * r_f + (1 - a_f) * r_bg

        rele = rel[le]
        skip = np.zeros(len(keys), bool)
        if donors:
            dr = np.asarray(donors.get('row', ()), 'i8')
            dc = np.asarray(donors.get('col', ()), 'i8')
            if len(dr):
                skip = np.isin(keys, np.unique(dr * (2 * W) + dc))

        w = np.clip(envv * confv * rele * relp, 0.0, 1.0)
        w = np.where(skip, 0.0, w)
        col_c = a_f[:, None] * F_u + (1.0 - a_f[:, None]) * B_target
        a_5 = _steep(a_f, rele * r_f)
        col_5 = a_5[:, None] * F_u + (1.0 - a_5[:, None]) * B_target
        w_c = w_5 = w
        base_u = p4[yp, col]
        base = base_u.astype('f')
        vc = np.rint(base + w_c[:, None] * (col_c - base)).clip(0, 255).astype('u1')
        v5 = np.rint(base + w_5[:, None] * (col_5 - base)).clip(0, 255).astype('u1')
        diff_c = np.any(vc != base_u, axis=1)
        diff_5 = np.any(v5 != base_u, axis=1)
        clean, p5 = p4.copy(), p4.copy()
        take_c, take_5 = np.flatnonzero(diff_c), np.flatnonzero(diff_5)
        clean[yp[take_c], col[take_c]] = vc[take_c]
        p5[yp[take_5], col[take_5]] = v5[take_5]
        mask = np.zeros((H, 2 * W), 'u1')
        both = np.flatnonzero(diff_c | diff_5)
        mask[yp[both], col[both]] = 1
        stats = self._stats(
            candidates=len(keys),
            accepted=int(((w_c > 1e-4) | (w_5 > 1e-4)).sum()),
            clean=int(diff_c.sum()), p5=int(diff_5.sum()),
            edges=n, reliable_edges=int((rel > 0.2).sum()),
            conflicts=conflicts, donor_skipped=int(skip.sum()))
        return clean, p5, mask, stats
