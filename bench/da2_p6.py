"""P6: sparse multirow-validated correction of P5 Clean separation."""
import numpy as np

import da2_p4
import da2_p5
from da2_history import H, W, ramp

EDGE_R = da2_p5.EDGE_R
TAPER = da2_p5.TAPER
ROW_OFF = np.arange(-2, 3)
DY = (-2, -1, 1, 2)
DX_Q = 32
STREAK_SEP, STREAK_AGREE, STREAK_RUN = 32.0, 18.0, 3
GUIDE_Y = np.arange(-5, 6)
GUIDE_EST = np.array([-6, -5, -4, 4, 5, 6])
STEP_SEV, STEP_SUP, STEP_TAPER = 22.0, 12.0, 3.0


def _norm(a):
    return np.sqrt((a * a).sum(-1))


def _stats(**kw):
    out = {}
    for k, v in kw.items():
        if isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            f = float(v)
            out[k] = f if np.isfinite(f) else 0.0
    return out


def _donor_keys(donors):
    if not donors:
        return np.empty(0, 'i8')
    if 'row' not in donors or 'col' not in donors:
        raise ValueError("malformed donor indices")
    r = np.asarray(donors['row']).ravel()
    c = np.asarray(donors['col']).ravel()
    if r.size != c.size:
        raise ValueError("malformed donor indices")
    if not r.size:
        return np.empty(0, 'i8')
    if not (np.issubdtype(r.dtype, np.integer) and
            np.issubdtype(c.dtype, np.integer)):
        raise ValueError("malformed donor indices")
    r, c = r.astype('i8'), c.astype('i8')
    if ((r < 0) | (r >= H) | (c < 0) | (c >= 2 * W)).any():
        raise ValueError("malformed donor indices")
    return np.unique(r * (2 * W) + c)


def _in_sorted(keys, sorted_keys):
    if not len(sorted_keys) or not len(keys):
        return np.zeros(len(keys), bool)
    p = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return sorted_keys[p] == keys


def _guided(result, orig, all_keys, dkeys, skip):
    if not len(all_keys):
        return 0
    r = all_keys // (2 * W)
    c = all_keys % (2 * W)
    sel = (~_in_sorted(all_keys, dkeys) & ~_in_sorted(all_keys, skip) &
           np.any(result[r, c] != orig[r, c], axis=1))
    idx = np.flatnonzero(sel)
    if not len(idx):
        return 0
    r, c = r[idx], c[idx]
    win = np.clip(r[:, None] + GUIDE_Y[None, :], 0, H - 1)
    ccw = np.broadcast_to(c[:, None], win.shape)
    ow = orig[win, ccw].astype('f')
    uw = result[win, ccw].astype('f')
    # Unsupported vertical variation beyond a vertically smooth original.
    a = (ramp((_norm(uw.max(1) - uw.min(1)) -
               _norm(ow.max(1) - ow.min(1)) - 8.0) / 14.0) *
         ramp((16.0 - _norm(ow.max(1) - ow.min(1))) / 10.0))
    er = r[:, None] + GUIDE_EST[None, :]
    oky = (er >= 0) & (er < H)
    er = np.clip(er, 0, H - 1)
    cce = np.broadcast_to(c[:, None], er.shape)
    oc, uc = orig[r, c].astype('f'), result[r, c].astype('f')
    oe = orig[er, cce].astype('f')
    compat = oky & (_norm(oe - oc[:, None, :]) <= 12.0)
    cnt = compat.sum(1)
    good = ((compat[:, :3].sum(1) >= 1) & (compat[:, 3:].sum(1) >= 1) &
            (cnt >= 3) & (a > 0))
    if not good.any():
        return 0
    res = result[er, cce].astype('f') - oe
    sv = np.sort(np.where(compat[..., None], res, np.inf), axis=1)
    m = np.clip(cnt, 1, len(GUIDE_EST))
    i0, i1 = (m - 1) // 2, m // 2
    med = 0.5 * (np.take_along_axis(sv, i0[:, None, None], 1)[:, 0] +
                 np.take_along_axis(sv, i1[:, None, None], 1)[:, 0])
    med = np.where((cnt > 0)[:, None], med, 0.0)
    d = _norm((uc - oc) - med)
    w = a * good * ramp((d - 5.0) / 12.0)
    new = np.rint(np.clip(uc + w[:, None] * (med - (uc - oc)), 0, 255)
                  ).astype('u1')
    ch = w > 0
    ch[ch] = np.any(new[ch] != result[r[ch], c[ch]], axis=1)
    if not ch.any():
        return 0
    result[r[ch], c[ch]] = new[ch]
    return int(ch.sum())


def _step_guard(result, orig, p4, all_keys, dkeys):
    if not len(all_keys):
        return 0
    r = all_keys // (2 * W)
    c = all_keys % (2 * W)
    sel = (~_in_sorted(all_keys, dkeys) &
           np.any(result[r, c] != p4[r, c], axis=1))
    idx = np.flatnonzero(sel)
    if not len(idx):
        return 0
    r, c = r[idx], c[idx]

    def severe(y, cc, dy):
        yn = y + dy
        ok = (yn >= 0) & (yn < H)
        yc = np.clip(yn, 0, H - 1)
        out = ok & np.any(result[y, cc] != p4[y, cc], axis=1)
        if not out.any():
            return out
        vo = _norm(result[y, cc].astype('f') -
                   result[yc, cc].astype('f'))
        vp = _norm(p4[y, cc].astype('f') - p4[yc, cc].astype('f'))
        vx = _norm(orig[y, cc].astype('f') -
                   orig[yc, cc].astype('f'))
        return out & (vo > STEP_SEV) & (np.maximum(vp, vx) <= STEP_SUP)

    br, bc, bres = [], [], []
    for dy in (-1, 1):
        cen = np.flatnonzero(severe(r, c, dy))
        if not len(cen):
            continue
        y, cc = r[cen], c[cen]
        x = cc % W
        eye = cc // W
        side = []
        for d in (-1, 1):
            nx = x + d
            ok = (nx >= 0) & (nx < W)
            ncc = eye * W + np.clip(nx, 0, W - 1)
            side.append(severe(y, ncc, dy) & ok)
        run = cen[side[0] & side[1]]
        if len(run):
            top = r[run] if dy > 0 else r[run] - 1
            br.append(top)
            bc.append(c[run])
            bres.append(result[r[run], c[run]].astype('f') -
                        p4[r[run], c[run]].astype('f'))
    if not br:
        return 0
    br, bc = np.concatenate(br), np.concatenate(bc)
    bres = np.concatenate(bres)
    cores = np.unique(np.c_[br, bc, bres], axis=0)
    br, bc = cores[:, 0].astype('i8'), cores[:, 1].astype('i8')
    bres = cores[:, 2:]
    base = result[r, c].astype('f') - p4[r, c].astype('f')

    order = np.argsort(r, kind='stable')
    sr = r[order]
    w = np.zeros(len(r), 'f')
    span = int(STEP_TAPER)
    for ci in range(len(br)):
        top, cc, rc = br[ci], bc[ci], bres[ci]
        lo = np.searchsorted(sr, top - span)
        hi = np.searchsorted(sr, top + 1 + span)
        if lo >= hi:
            continue
        jj = order[lo:hi]
        same = (c[jj] // W) == (cc // W)
        dr = np.minimum(np.abs(r[jj] - top), np.abs(r[jj] - (top + 1)))
        dc = np.abs(c[jj] - cc)
        wt = (ramp((STEP_TAPER - dr) / (STEP_TAPER - 1.0)) *
              ramp((STEP_TAPER - dc) / (STEP_TAPER - 1.0)))
        wt = np.where(same & ((base[jj] * rc).sum(1) > 0.0), wt, 0.0)
        w[jj] = np.maximum(w[jj], wt)
    jj = np.flatnonzero(w > 0)
    if not len(jj):
        return 0
    rr, kk = r[jj], c[jj]
    cur = result[rr, kk].astype('f')
    pv = p4[rr, kk].astype('f')
    new = np.rint(np.clip(
        pv + (1.0 - w[jj, None]) * (cur - pv), 0, 255)).astype('u1')
    ch = np.any(new != result[rr, kk], axis=1)
    if not ch.any():
        return 0
    result[rr[ch], kk[ch]] = new[ch]
    return int(ch.sum())


class Renderer:
    def __init__(self):
        self._p4 = da2_p4.Renderer()

    def render(self, now, code, e, orig, p4, clean, donors, past, cut):
        if (p4.shape != (H, 2 * W, 3) or clean.shape != (H, 2 * W, 3) or
                p4.dtype != np.uint8 or clean.dtype != np.uint8):
            raise ValueError("Expected 1080x3840 RGB SBS uint8 layers")
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        n = len(x)
        dkeys = _donor_keys(donors)
        protected = int(len(dkeys))
        zero = np.zeros((H, 2 * W), 'u1')
        if cut:
            self._p4.prev = None
            past = []
        near, bg = self._p4._shifts(now, code, e, x, y, s)
        coh = self._p4._coherence(now, past, e, x, y, s, eye, near, bg, cut)
        if cut or n == 0:
            return clean.copy(), zero, _stats(changed=0, protected_donors=protected,
                                             edges=n)

        # Multi-row matching: validate edge alpha against rows y-2..y+2.
        sn, sb, sc = coh[3], coh[4], coh[5]
        rel, fg, bgc, inv, contrast = da2_p5._edge_model(now, x, y, s)
        rows = np.clip(y[:, None] + ROW_OFF[None, :], 0, H - 1)
        xi = np.clip(np.rint(x[:, None] + s[:, None] * np.arange(-9, 10)[None, :]),
                     0, W - 1).astype('i8')
        prof = now.rgb[rows[:, :, None], xi[:, None, :]].astype('f')
        a_prof = np.clip(((prof - bgc[:, None, None, :]) *
                          (fg - bgc)[:, None, None, :]).sum(-1) *
                         inv[:, None, None], 0, 1)
        mixed = ((a_prof > 0.08) & (a_prof < 0.92)).sum(-1)
        med_prof = np.median(a_prof, axis=1)
        agree = (np.abs(a_prof - med_prof[:, None, :]).mean(-1) < 0.22).mean(-1)
        mono = np.median((np.diff(a_prof, axis=-1) >= -0.10).mean(-1), axis=1)
        soft = ramp((np.median(mixed, axis=1) - 1.2) / 2.8)
        support = ramp((agree - 0.4) / 0.4)
        mono_ok = ramp((mono - 0.55) / 0.35)
        base = ramp((rel - 0.08) / 0.42) * mono_ok * ramp((contrast - 12.0) / 24.0)

        order = np.lexsort((x, y))
        conf_e = np.zeros(n, bool)
        if n > 1:
            adj = (np.diff(y[order]) == 0) & (np.abs(np.diff(x[order])) < 32.0)
            conf_e[order[:-1][adj]] = True
            conf_e[order[1:][adj]] = True

        diff = np.any(clean != p4, axis=2)
        q_bg = x[:, None] + s[:, None] * sb - 0.5
        q_fg = x[:, None] + s[:, None] * sn - 0.5
        qlo = np.minimum(q_fg, q_bg) - EDGE_R
        qhi = np.maximum(q_fg, q_bg) + EDGE_R
        qmin = np.clip(np.floor(qlo).astype('i4'), 2, W - 3)
        qmax = np.clip(np.ceil(qhi).astype('i4'), 2, W - 3)
        width = np.maximum(qmax - qmin + 1, 0)
        m = int(width.max())
        all_keys = np.empty(0, 'i8')
        cj = np.empty(0, 'i8')
        conflicts = 0
        if m > 0:
            kk = np.arange(m, dtype='i4')
            valid = kk[None, None, :] < width[..., None]
            le, ley, lk = np.where(valid)
            qsel = qmin[le, ley] + lk
            yy = y[le]
            col = ley * W + qsel
            key_all = yy * (2 * W) + col
            all_keys = np.unique(key_all)
            keep = diff[yy, col]
            le, ley, yy, col, qsel, key_all = (
                le[keep], ley[keep], yy[keep], col[keep], qsel[keep],
                key_all[keep])
            if len(key_all):
                _, first, cnt = np.unique(key_all, return_index=True,
                                          return_counts=True)
                conflicts = int((cnt > 1).sum())
                ci = first[cnt == 1]
                cj, cei = le[ci], ley[ci]
                cy, ccol, cq = yy[ci], col[ci], qsel[ci]

        result = clean.copy()
        repaired = 0
        nc = len(cj)
        valid = np.zeros(0, 'f')

        def correction(ei, yy, cc, q, pe):
            O = orig[yy, cc].astype('f')
            B = p4[yy, cc].astype('f')
            C = clean[yy, cc].astype('f')
            F, G = fg[ei], bgc[ei]
            a_o = np.clip(((O - G) * (F - G)).sum(-1) * inv[ei], 0, 1)
            d_o = O - (a_o[:, None] * F + (1.0 - a_o[:, None]) * G)
            res_score = ramp(1.0 - _norm(d_o) /
                             np.maximum(8.0, 0.32 * contrast[ei]))
            val = (base[ei] * (0.1 + 0.9 * support[ei]) *
                   (0.2 + 0.8 * soft[ei]) * (0.15 + 0.85 * res_score) *
                   (0.25 + 0.75 * ramp(sc[ei] / 0.20)))
            val = np.clip(val, 0, 1)
            hard = (ramp((0.35 - soft[ei]) / 0.35) *
                    ramp((0.45 - base[ei]) / 0.45))
            tgt = B + hard[:, None] * (O - B)
            out = C + (1.0 - val)[:, None] * (tgt - C)
            sq = s[ei]
            qbg = x[ei] + sq * sb[ei, pe] - 0.5
            d_bg = (q - qbg) * sq
            near_small = ramp((0.30 - a_o) / 0.25)
            bg_edge = ramp(-d_bg / 3.0)
            gap = (near_small * ramp((0.20 - a_o) / 0.20) *
                   ramp(1.0 - d_bg / 12.0))
            region = np.maximum(bg_edge, gap)
            detail = (ramp((_norm(B - G) - 2.0) / 6.0) *
                      ramp(1.0 - _norm(O - B) / 12.0))
            clean_bg = near_small * (0.35 + 0.65 * res_score)
            # Clean separation: supported soft ramps can unmix foreground leakage
            # from P4 on the background side of the foreground projection.
            qfg = x[ei] + sq * sn[ei, pe] - 0.5
            d_fg = (q - qfg) * sq
            reach = EDGE_R + np.abs(sq * sn[ei, pe])
            band = (ramp((reach + d_fg) / TAPER) *
                    ramp((1.0 - d_fg) / 2.0))
            a_b = np.clip(((B - G) * (F - G)).sum(-1) * inv[ei], 0, 1)
            a_c = np.clip(((C - G) * (F - G)).sum(-1) * inv[ei], 0, 1)
            sc_i = np.maximum(8.0, 0.32 * contrast[ei])
            mix_b = ramp(1.0 - _norm(B - (a_b[:, None] * F +
                                           (1.0 - a_b[:, None]) * G)) / sc_i)
            mix_c = ramp(1.0 - _norm(C - (a_c[:, None] * F +
                                           (1.0 - a_c[:, None]) * G)) / sc_i)
            unmix = (base[ei] * support[ei] * soft[ei] *
                     ramp(sc[ei] / 0.20) * band * mix_b * mix_c *
                     ramp((a_b - a_c) / 0.05))
            # Protection: keep clean background detail on the background side.
            prot = np.clip((pe == eye[ei]) * region *
                           np.maximum(clean_bg * (1.0 - unmix), detail), 0, 1)
            out = out + prot[:, None] * (B - out)
            return out, B, val

        if nc:
            out, B, valid = correction(cj, cy, ccol, cq.astype('f'), cei)
            D = out - B

            xb4 = np.rint(x * 4.0).astype('i8')
            stride = 4 * W + 128
            ekeys = (((eye * 2 + (s > 0)) * H + y) * stride + xb4)
            eo = np.argsort(ekeys, kind='stable')
            ekeys, eidx = ekeys[eo], eo
            votes = np.zeros((nc, len(DY), 3), 'f')
            vmask = np.zeros((nc, len(DY)), bool)
            for t, dy in enumerate(DY):
                ny = cy + dy
                oky = (ny >= 0) & (ny < H)
                base_k = (((eye[cj] * 2 + (s[cj] > 0)) * H + ny) * stride +
                          xb4[cj])
                lo = np.searchsorted(ekeys, base_k - DX_Q)
                hi = np.searchsorted(ekeys, base_k + DX_Q, side='right')
                ok = oky & ((hi - lo) == 1) & ~conf_e[cj]
                jj = np.flatnonzero(ok)
                if not len(jj):
                    continue
                k = eidx[lo[jj]]
                base_r = (((eye[k] * 2 + (s[k] > 0)) * H + cy[jj]) * stride +
                          xb4[k])
                lo2 = np.searchsorted(ekeys, base_r - DX_Q)
                hi2 = np.searchsorted(ekeys, base_r + DX_Q, side='right')
                rec = (hi2 - lo2) == 1
                jj, k, lo2 = jj[rec], k[rec], lo2[rec]
                good = eidx[lo2] == cj[jj] if len(jj) else np.zeros(0, bool)
                jj, k = jj[good], k[good]
                if not len(jj):
                    continue
                pe = cei[jj]
                sq = s[cj[jj]]
                qfg = x[cj[jj]] + sq * sn[cj[jj], pe] - 0.5
                dfg = (cq[jj].astype('f') - qfg) * sq
                coln_f = x[k] + s[k] * sn[k, pe] - 0.5 + dfg * s[k]
                coln = np.rint(coln_f).astype('i8')
                good = (coln >= 0) & (coln < W)
                jj, k, pe, coln = jj[good], k[good], pe[good], coln[good]
                if not len(jj):
                    continue
                yn = y[k]
                cc_n = pe * W + coln
                good = ~_in_sorted(yn * (2 * W) + cc_n, dkeys)
                jj, k, yn, pe, cc_n, coln = (
                    jj[good], k[good], yn[good], pe[good], cc_n[good],
                    coln[good])
                if not len(jj):
                    continue
                out_n, B_n, _ = correction(k, yn, cc_n, coln.astype('f'),
                                           pe)
                votes[jj, t] = out_n - B_n
                vmask[jj, t] = True

            nv = vmask.sum(1)
            vs = np.sort(np.where(vmask[..., None], votes, np.inf), axis=1)
            cons = np.zeros((nc, 3), 'f')
            for k in (2, 3, 4):
                sk = nv == k
                cons[sk] = (vs[sk, k // 2] if k % 2 else
                            0.5 * (vs[sk, k // 2 - 1] + vs[sk, k // 2]))
            cnorm = _norm(cons)
            agree_n = (vmask & (_norm(votes - cons[:, None, :]) <=
                                (6.0 + 0.12 * cnorm)[:, None])).sum(1)
            repair = ((nv >= 2) & (agree_n >= 2) & (agree_n * 2 > nv) &
                      (_norm(D) > 0.0) & ~conf_e[cj] &
                      (_norm(D - cons) > (6.0 + 0.30 * cnorm)))
            if repair.any():
                out[repair] = B[repair] + cons[repair]
                repaired = int(repair.sum())
            uout = np.rint(np.clip(out, 0, 255)).astype('u1')
            # Protection: donor sites are never overwritten.
            write = ~_in_sorted(cy * (2 * W) + ccol, dkeys)
            result[cy[write], ccol[write]] = uout[write]

        streak_fixed = 0
        streak_keys = np.empty(0, 'i8')
        if len(all_keys):
            r = all_keys // (2 * W)
            c = all_keys % (2 * W)
            eye_k = c // W
            xk = c % W
            donor = _in_sorted(all_keys, dkeys)

            def _col(dy):
                rr = r + dy
                ok = (rr >= 0) & (rr < H)
                return result[np.clip(rr, 0, H - 1), c].astype('f'), ok

            a0 = result[r, c].astype('f')
            u1, oku1 = _col(-1)
            u2, oku2 = _col(-2)
            d1, okd1 = _col(1)
            d2, okd2 = _col(2)
            one = (oku1 & okd1 & (_norm(a0 - u1) > STREAK_SEP) &
                   (_norm(a0 - d1) > STREAK_SEP) &
                   (_norm(u1 - d1) <= STREAK_AGREE))
            pair_up = (oku1 & okd2 &
                       (_norm(u1 - d2) <= STREAK_AGREE) &
                       (_norm(a0 - u1) > STREAK_SEP) &
                       (_norm(a0 - d2) > STREAK_SEP) &
                       (_norm(d1 - u1) > STREAK_SEP) &
                       (_norm(d1 - d2) > STREAK_SEP))
            pair_dn = (oku2 & okd1 &
                       (_norm(u2 - d1) <= STREAK_AGREE) &
                       (_norm(a0 - u2) > STREAK_SEP) &
                       (_norm(a0 - d1) > STREAK_SEP) &
                       (_norm(u1 - u2) > STREAK_SEP) &
                       (_norm(u1 - d1) > STREAK_SEP))
            # Streak safeguard: donor pixels are protected from repair.
            det = (one | pair_up | pair_dn) & ~donor
            di = np.flatnonzero(det)
            if len(di):
                rd, cd, hd = r[di], c[di], eye_k[di]
                lo = hd * W
                hi = lo + W - 1
                ru = np.clip(rd - 1, 0, H - 1)
                rdn = np.clip(rd + 1, 0, H - 1)
                sad = np.zeros(len(di), bool)
                # Streak safeguard: keep genuine stripes present in orig.
                for dx in range(-3, 4):
                    ci = np.clip(cd + dx, lo, hi)
                    ov = orig[rd, ci].astype('f')
                    vc = np.maximum(
                        _norm(ov - orig[ru, ci].astype('f')),
                        _norm(ov - orig[rdn, ci].astype('f')))
                    sad |= ((_norm(ov - a0[di]) <= 24.0) & (vc > 24.0))
                det[di[sad]] = False
            ki = np.flatnonzero(det)
            keep = np.empty(0, 'i8')
            if len(ki):
                brk = np.ones(len(ki), bool)
                brk[1:] = ((r[ki[1:]] != r[ki[:-1]]) |
                           (eye_k[ki[1:]] != eye_k[ki[:-1]]) |
                           (xk[ki[1:]] != xk[ki[:-1]] + 1))
                seg = np.cumsum(brk) - 1
                lens = np.bincount(seg)
                # Streak safeguard: require a contiguous run of STREAK_RUN.
                keep = ki[lens[seg] >= STREAK_RUN]
            if len(keep):
                v1 = 0.5 * (u1[keep] + d1[keep])
                v2 = 0.5 * (u1[keep] + d2[keep])
                v3 = 0.5 * (u2[keep] + d1[keep])
                m1 = one[keep]
                m2 = pair_up[keep] & ~m1
                repl = np.where(m1[:, None], v1,
                                np.where(m2[:, None], v2, v3))
                result[r[keep], c[keep]] = np.clip(
                    np.rint(repl), 0, 255).astype('u1')
                streak_fixed = len(keep)
                streak_keys = r[keep] * (2 * W) + c[keep]

        guided = _guided(result, orig, all_keys, dkeys, streak_keys)
        steps = _step_guard(result, orig, p4, all_keys, dkeys)

        mask = np.any(result != clean, axis=2).astype('u1')
        return result, mask, _stats(
            changed=int(mask.sum()), protected_donors=protected, edges=n,
            candidates=nc, conflicts=conflicts, repaired=repaired,
            streaks=streak_fixed, guided=guided, steps=steps,
            mean_valid=float(valid.mean()) if nc else 0.0)
