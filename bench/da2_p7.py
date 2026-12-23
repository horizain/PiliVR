"""P7: sparse far-plane resampling beside trusted reveal steps at E4 518."""
import numpy as np

from da2_history import H, W, ramp, rgb_samples

EXCL = 5.0
BAND = 28.0
FEATHER = 4.0
MARGIN = 4.0
FOOT = 3.0
MAX_ADJ = 5.0
COMP_MAX = 0.90
SUP_TOL = 1.25
D_MIN, D_MAX = 0.12, 1.80
DEPTH_FRAC = 0.35
SHOULDER = np.arange(30.0, 51.0, 2.0, dtype='f')
OFF = np.arange(EXCL, BAND + 0.5, 1.0, dtype='f')
Z_FOOT = np.array([-FOOT, 0.0, FOOT], 'f')


def _sample_row(field, y, x):
    x = np.clip(x, 0.0, W - 1.001)
    i = np.floor(x).astype('i8')
    f = (x - i).astype('f')
    return field[y, i] * (1.0 - f) + field[y, i + 1] * f


def _zmax(field, y, u):
    z = _sample_row(field, y, u + Z_FOOT[0])
    for o in Z_FOOT[1:]:
        z = np.maximum(z, _sample_row(field, y, u + o))
    return z


def _code_u(code, y, eye, q):
    c = code[y, eye * W + q].astype('f')
    return q.astype('f') + (c / 65535.0 - 0.5) * 192.0


def _stats(edges):
    return dict(edges=int(edges), candidates=0, compressed=0, far_ok=0,
                supported=0, conflicts=0, isolated=0, folds=0,
                accepted=0, changed=0)


class Renderer:
    def render(self, now, code, e, orig, past, cut):
        if orig.shape != (H, 2 * W, 3) or orig.dtype != np.uint8:
            raise ValueError("Expected original 1080x3840 RGB SBS")
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        n = len(x)
        stats = _stats(n)
        if cut or not n:
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        front = np.asarray(e['front'], 'f')
        back = np.asarray(e['back'], 'f')
        near = np.asarray(e['near'], 'f')
        far = np.asarray(e['far'], 'f')
        if not (y.shape == x.shape == s.shape == eye.shape == front.shape ==
                back.shape == near.shape == far.shape):
            raise ValueError("Malformed edge fields")
        far_dir = -s
        q_far = x + s * back
        span = np.maximum(near - far, 1e-3)

        # Fit the local far-plane warp on a flat background shoulder.
        q_sh = np.rint(q_far[:, None] + far_dir[:, None] * SHOULDER[None, :]).astype('i8')
        sh_ok = (q_sh >= 2) & (q_sh <= W - 3)
        qs = np.clip(q_sh, 1, W - 2)
        ysh = np.broadcast_to(y[:, None], qs.shape)
        esh = np.broadcast_to(eye[:, None], qs.shape)
        ush = _code_u(code, ysh, esh, qs)
        qfs = q_sh.astype('f')
        q_bar, u_bar = qfs.mean(1), ush.mean(1)
        dq, du_sh = qfs - q_bar[:, None], ush - u_bar[:, None]
        slope = (dq * du_sh).sum(1) / np.maximum((dq * dq).sum(1), 1e-6)
        resid = np.abs(du_sh - slope[:, None] * dq).max(1)
        zsh = _sample_row(now.depth, ysh, ush)
        row_ok = (sh_ok.all(1) & (slope > 0.55) & (slope < 1.45) & (resid <= 1.0) &
                  (ush.min(1) >= FOOT + 1) & (ush.max(1) <= W - FOOT - 3) &
                  (((x[:, None] - ush) * s[:, None]) >= MARGIN).all(1) &
                  ((zsh.max(1) - zsh.min(1)) <= 0.04) &
                  (np.abs(zsh - far[:, None]).max(1) <= 0.06) &
                  (zsh < (far + 0.5 * span)[:, None]).all(1))

        shape = (n, len(OFF))
        q_c = np.rint(q_far[:, None] + far_dir[:, None] * OFF[None, :]).astype('i8')
        dist = (q_c.astype('f') - q_far[:, None]) * far_dir[:, None]
        yb = np.broadcast_to(y[:, None], shape)
        eb = np.broadcast_to(eye[:, None], shape)
        qs = np.clip(q_c, 2, W - 3)
        u = _code_u(code, yb, eb, qs)
        ul = _code_u(code, yb, eb, qs - 1)
        ur = _code_u(code, yb, eb, qs + 1)
        du = 0.5 * (ur - ul)
        uf = u_bar[:, None] + slope[:, None] * (q_c.astype('f') - q_bar[:, None])
        base = (row_ok[:, None] & (q_c >= 4) & (q_c <= W - 5) &
                (dist >= EXCL) & (dist <= BAND + 0.5) &
                (np.abs(q_c - front[:, None]) >= EXCL))
        stats['candidates'] = int(base.sum())
        comp = base & (du > 0.25) & (du < COMP_MAX)
        stats['compressed'] = int(comp.sum())

        raw = uf - u
        m0 = (x[:, None] - u) * s[:, None]
        m1 = (x[:, None] - uf) * s[:, None]
        zlim = (far + DEPTH_FRAC * span)[:, None]
        zu = _zmax(now.depth, yb, u)
        zf = _zmax(now.depth, yb, uf)
        vis = (comp & (raw * s[:, None] > 0.3) & (m0 >= MARGIN) & (m1 >= MARGIN) &
               (zu < zlim) & (zf < zlim) &
               (u > FOOT + 1) & (uf > FOOT + 1) &
               (u < W - FOOT - 2) & (uf < W - FOOT - 2))
        stats['far_ok'] = int(vis.sum())
        w = (ramp((dist - EXCL) / FEATHER) * ramp((BAND - dist) / FEATHER) *
             ramp((0.95 - du) / 0.20) *
             ramp((m0 - MARGIN) / 4.0) * ramp((m1 - MARGIN) / 4.0) *
             ramp((zlim - np.maximum(zu, zf)) / (0.15 * span[:, None] + 0.005)))
        delta = np.clip(w, 0.0, 1.0) * np.clip(raw, -MAX_ADJ, MAX_ADJ)
        un = u + delta
        zn = _zmax(now.depth, yb, un)
        mn = (x[:, None] - un) * s[:, None]
        valid = (vis & (w > 0.05) & (np.abs(delta) >= 0.2) &
                 (zn < zlim) & (mn >= MARGIN) &
                 (un > FOOT + 1) & (un < W - FOOT - 2))
        if not valid.any():
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats

        Y = yb[valid].astype('i8')
        Q = q_c[valid].astype('i8')
        E = eb[valid].astype('i8')
        S = np.broadcast_to(s[:, None], shape)[valid].astype('f')
        U = u[valid].astype('f')
        D = delta[valid].astype('f')
        Wt = np.clip(w[valid], 0.0, 1.0).astype('f')
        XE = np.broadcast_to(x[:, None], shape)[valid].astype('f')
        ZL = np.broadcast_to(zlim, shape)[valid].astype('f')
        UN = U + D
        keys = Y * (2 * W) + E * W + Q
        order = np.argsort(keys, kind='stable')
        keys = keys[order]
        Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
            a[order] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]
        _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        dup = cnt > 1
        stats['conflicts'] = int(cnt[dup].sum())
        single = ~dup[inv]
        if not single.any():
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats
        keys = keys[single]
        Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
            a[single] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]

        # Require agreeing support in neighbouring rows.
        m = len(keys)
        sup = np.zeros(m, 'i1')
        for dy in (-2, -1, 1, 2):
            hit = np.zeros(m, bool)
            for dx in (-1, 0, 1):
                okq = (Q + dx >= 0) & (Q + dx < W)
                nk = keys + dy * (2 * W) + dx
                p = np.searchsorted(keys, nk)
                pc = np.clip(p, 0, m - 1)
                found = okq & (p < m) & (keys[pc] == nk)
                hit |= (found & (S[pc] == S) & (np.abs(D[pc] - D) <= SUP_TOL))
            sup += hit
        stats['supported'] = int((sup > 0).sum())
        stats['isolated'] = int((sup == 0).sum())
        fac = np.where(sup >= 2, 1.0, 0.5).astype('f')
        take = sup > 0
        keys = keys[take]
        Y, Q, E, S, U, D, Wt, XE, ZL = [
            a[take] for a in (Y, Q, E, S, U, D, Wt, XE, ZL)]
        D = D * fac[take]
        Wt = Wt * fac[take]
        UN = U + D
        keep = (np.abs(D) >= 0.15) & (Wt > 0.025)
        if not keep.any():
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats
        keys = keys[keep]
        Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
            a[keep] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]
        zn = _zmax(now.depth, Y, UN)
        keep = ((zn < ZL) & (((XE - UN) * S) >= MARGIN) &
                (UN > FOOT + 1) & (UN < W - FOOT - 2))
        if not keep.any():
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats
        keys = keys[keep]
        Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
            a[keep] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]

        # Project adjustments onto bounded slopes along same-sign horizontal runs.
        m = len(keys)
        pr = np.searchsorted(keys, keys + 1)
        ir = np.clip(pr, 0, m - 1)
        hr = (pr < m) & (keys[ir] == keys + 1)
        pl = np.searchsorted(keys, keys - 1)
        il = np.clip(pl, 0, m - 1)
        hl = (pl < m) & (keys[il] == keys - 1)
        ur_o = _code_u(code, Y, E, Q + 1)
        ul_o = _code_u(code, Y, E, Q - 1)
        for _ in range(24):
            UN = U + D
            sgn = np.sign(D)
            sr = hr & (sgn != 0) & (sgn == sgn[ir])
            sl = hl & (sgn != 0) & (sgn == sgn[il])
            uR = np.where(sr, UN[ir], ur_o)
            uL = np.where(sl, UN[il], ul_o)
            pos, neg = D > 0, D < 0
            err = 4.0 * np.spacing(np.maximum(
                np.abs(U), np.maximum(np.abs(uR), np.abs(uL))).astype('f4'))
            lo, hi = D_MIN + err, D_MAX - err
            capR = np.where(pos, uR - lo - U, U - uR + hi)
            capL = np.where(pos, uL + hi - U, U - uL - lo)
            cap = np.maximum(np.minimum(capR, capL), 0.0)
            mag = np.minimum(np.where(pos, D, np.where(neg, -D, 0.0)), cap)
            Dn = np.where(pos, mag, np.where(neg, -mag, 0.0)).astype('f')
            if np.array_equal(Dn, D):
                break
            D = Dn
        UN = U + D
        zn = _zmax(now.depth, Y, UN)
        zu = _zmax(now.depth, Y, U)
        keep = ((D != 0) & (zn < ZL) & (zu < ZL) &
                (((XE - UN) * S) >= MARGIN) &
                (((XE - U) * S) >= MARGIN) &
                (UN > FOOT + 1) & (UN < W - FOOT - 2) &
                (U > FOOT + 1) & (U < W - FOOT - 2))
        keys = keys[keep]
        Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
            a[keep] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]

        # Reject coordinate folds or steep seams introduced at edit boundaries.
        # Each nonfinal pass strictly shrinks the candidate set, so convergence is finite.
        while len(keys):
            m = len(keys)
            ul_o = _code_u(code, Y, E, Q - 1)
            ur_o = _code_u(code, Y, E, Q + 1)
            p = np.searchsorted(keys, keys + 1)
            pc = np.clip(p, 0, m - 1)
            hr = (p < m) & (keys[pc] == keys + 1)
            uR = np.where(hr, UN[pc], ur_o)
            p = np.searchsorted(keys, keys - 1)
            pc = np.clip(p, 0, m - 1)
            hl = (p < m) & (keys[pc] == keys - 1)
            uL = np.where(hl, UN[pc], ul_o)
            dR, dL = uR - UN, UN - uL
            bad = (dR < D_MIN) | (dR > D_MAX) | (dL < D_MIN) | (dL > D_MAX)
            if not bad.any():
                break
            stats['folds'] += int(bad.sum())
            keep = ~bad
            keys = keys[keep]
            Y, Q, E, S, U, UN, D, Wt, XE, ZL = [
                a[keep] for a in (Y, Q, E, S, U, UN, D, Wt, XE, ZL)]

        stats['accepted'] = int(len(keys))
        if not len(keys):
            return orig.copy(), np.zeros((H, 2 * W), 'u1'), stats
        COL = E * W + Q
        new = np.rint(rgb_samples(now.rgb, UN, Y.astype('f'))).clip(0, 255).astype('u1')
        result = orig.copy()
        old = orig[Y, COL]
        ch = np.any(new != old, axis=1)
        rows, cols, new = Y[ch], COL[ch], new[ch]
        result[rows, cols] = new
        mask = np.zeros((H, 2 * W), 'u1')
        mask[rows, cols] = 1
        stats['changed'] = int(ch.sum())
        return result, mask, stats
