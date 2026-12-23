"""P4: sparse split-layer forward projection with temporal geometry smoothing.

Each accepted 518 silhouette is rendered as two continuous source intervals
(background and foreground) projected into *both* eyes.  The foreground interval
is anchored on ``project(code, x, y, eye)``; the background interval uses a far
sample projected by the same inverse map.  For a unit pixel footprint the
coverage of a projected segment is the overlap width with the pixel interval,
i.e. analytic integration of a piecewise linear (slope +/-1) projected segment
via inverse coordinates.  Layers are composited near-over-far, gap footprints (including the uncovered
fraction of partially covered pixels) are filled from a safe background sample,
and everything outside the sparse strips stays bit-exact.  Full gap pixels
supported in the reveal eye are passed to the recovery planes only after
conflict, taper and confidence checks; partial layer coverage is never admitted
as an empty hole.  Temporal smoothing acts only on geometry/confidence before
the current-frame RGB is rendered again; ``p4`` then uses ``da2_p3.recover``.
"""
import math

import cv2 as cv
import numpy as np

from da2_history import H, W, project, ramp, rgb_samples
from da2_p3 import recover, validate
from da2_p3_capture import OFFSETS

T_BG = 28.0
T_FG = 12.0
BG_SAMPLE = 36.0
SAFE_T = 4.0
TAPER = 4.0
VERT_X = 24.0
VERT_SIGMA = 12.0
TRACK_X = 8.0
TEMP_BLEND = 0.5
TEMP_MAX = 0.5
TEMP_STEP = 4.0
HOLE_CONF = 0.99
HOLE_EPS = 1e-6
FLOW_WIN = (21, 21)
FLOW_LEVEL = 3
FLOW_ERR = 20.0
FLOW_BACK = 1.25
FLOW_X = 60.0
FLOW_Y = 36.0
MATCH_NEAR = 10.0
MATCH_FAR = 14.0


def _clip_source(u):
    return np.clip(u, 0.0, W - 1.001)


class Renderer:
    def __init__(self):
        self.prev = None

    def _shifts(self, now, code, e, x, y, s):
        n = len(x)
        if not n:
            return np.empty((0, 2), 'f'), np.empty((0, 2), 'f')
        xe = np.repeat(x, 2)
        ye = np.repeat(y, 2)
        ee = np.tile(np.array([0, 1], 'i4'), n)
        front = project(code, xe, ye, ee).reshape(n, 2)
        near = s[:, None] * (front - x[:, None])
        sample = x - s * BG_SAMPLE
        back = project(code, np.repeat(sample, 2), ye, ee).reshape(n, 2)
        bg = s[:, None] * (back - sample[:, None])
        return near.astype('f'), bg.astype('f')

    def _coherence(self, now, past, e, x, y, s, eye, near, bg, cut):
        n = len(x)
        if not n:
            self.prev = None
            z2, z1 = np.empty((0, 2), 'f'), np.empty(0, 'f')
            return z2, z2, z1, z2, z2, z1, 0, 0.0, 0
        buckets = {}
        for j in range(n):
            buckets.setdefault((int(eye[j]), int(s[j]), int(y[j])), []).append(j)
        near_v, bg_v = near.copy(), bg.copy()
        vconf = np.zeros(n, 'f')
        for j in range(n):
            xj, yj = float(x[j]), int(y[j])
            hit, sw = set(), 0.0
            sn = np.zeros(2)
            sb = np.zeros(2)
            for dy in (-2, -1, 0, 1, 2):
                for k in buckets.get((int(eye[j]), int(s[j]), yj + dy), ()):
                    dx = float(x[k]) - xj
                    if abs(dx) > VERT_X:
                        continue
                    wy = (1.0, 0.65, 0.25)[abs(dy)]
                    w = wy * math.exp(-0.5 * (dx / VERT_SIGMA) ** 2)
                    if w <= 1e-4:
                        continue
                    hit.add(yj + dy)
                    sw += w
                    sn += w * near[k]
                    sb += w * bg[k]
            if len(hit) >= 2 and sw > 0:
                vconf[j] = float(ramp((len(hit) - 1) / 4.0))
                wv = 0.5 * vconf[j]
                near_v[j] = (1 - wv) * near[j] + wv * (sn / sw)
                bg_v[j] = (1 - wv) * bg[j] + wv * (sb / sw)
        stable_near, stable_bg = near_v.copy(), bg_v.copy()
        stable_conf = vconf.copy()
        temporal_edges, temporal_shift = 0, 0.0

        if not cut and self.prev is not None and len(past):
            pb = self.prev
            dx = np.zeros(n, 'f')
            dy = np.zeros(n, 'f')
            ok = np.zeros(n, bool)
            idx = np.flatnonzero((vconf > 0) & (x > 1) & (x < W - 2) &
                                 (y > 1) & (y < H - 2))
            if len(idx):
                p = np.stack([x[idx], y[idx].astype('f')], axis=-1)
                p = p.astype('f').reshape(-1, 1, 2)
                q, fwd, ferr = cv.calcOpticalFlowPyrLK(
                    now.gray, past[0].gray, p, None,
                    winSize=FLOW_WIN, maxLevel=FLOW_LEVEL)
                r, bwd, _ = cv.calcOpticalFlowPyrLK(
                    past[0].gray, now.gray, q, None,
                    winSize=FLOW_WIN, maxLevel=FLOW_LEVEL)
                flow = (q - p).reshape(-1, 2)
                back = (r - p).reshape(-1, 2)
                good = ((fwd.reshape(-1) > 0) & (bwd.reshape(-1) > 0) &
                        (ferr.reshape(-1) < FLOW_ERR) &
                        np.isfinite(flow).all(1) & np.isfinite(back).all(1) &
                        (np.linalg.norm(back, axis=1) <= FLOW_BACK) &
                        (np.abs(flow[:, 0]) < FLOW_X) &
                        (np.abs(flow[:, 1]) < FLOW_Y))
                dx[idx[good]] = flow[good, 0]
                dy[idx[good]] = flow[good, 1]
                ok[idx[good]] = True
            pbuckets = {}
            for k in range(len(pb['x'])):
                pbuckets.setdefault((int(pb['eye'][k]), int(pb['s'][k]), int(pb['y'][k])), []).append(k)
            # e['confidence'] is P2 background-donor availability, zero for moving
            # foreground even when the contour matches; it must not gate geometry.
            for j in np.flatnonzero(ok):
                tx, ty = float(x[j]) + dx[j], float(y[j]) + dy[j]
                ey = int(eye[j])
                best, bestd = -1, 1e9
                for py in range(int(math.floor(ty)) - 1, int(math.floor(ty)) + 2):
                    for k in pbuckets.get((ey, int(s[j]), py), ()):
                        ddx = float(pb['x'][k]) - tx
                        if abs(ddx) > TRACK_X:
                            continue
                        dist = ddx * ddx + (float(pb['y'][k]) - ty) ** 2
                        if dist >= bestd:
                            continue
                        if abs(float(pb['near'][k][ey]) - float(near_v[j][ey])) > MATCH_NEAR:
                            continue
                        if abs(float(pb['bg'][k][ey]) - float(bg_v[j][ey])) > MATCH_FAR:
                            continue
                        best, bestd = k, dist
                if best < 0:
                    continue
                a = min(TEMP_MAX, TEMP_BLEND * vconf[j] * pb['conf'][best])
                if a <= 1e-3:
                    continue
                dn = a * (pb['near'][best] - stable_near[j])
                db = a * (pb['bg'][best] - stable_bg[j])
                dn = np.clip(dn, -TEMP_STEP, TEMP_STEP)
                db = np.clip(db, -TEMP_STEP, TEMP_STEP)
                stable_near[j] += dn
                stable_bg[j] += db
                stable_conf[j] = (1 - a) * stable_conf[j] + a * pb['conf'][best]
                temporal_edges += 1
                temporal_shift += float(np.abs(dn).sum() + np.abs(db).sum())
        if n:
            self.prev = dict(x=x.astype('f'), y=y, s=s.astype('f'), eye=eye,
                             near=stable_near.astype('f'), bg=stable_bg.astype('f'),
                             conf=stable_conf.astype('f'))
        return (near_v.astype('f'), bg_v.astype('f'), vconf,
                stable_near.astype('f'), stable_bg.astype('f'), stable_conf,
                temporal_edges, temporal_shift, int((vconf > 0).sum()))

    def _render(self, now, orig, e, near, bg, conf, record_holes=False):
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        n = len(x)
        stats = dict(written=0, changed=0, gap=0, conflicts=0)
        hole_keys = np.empty(0, 'i8')
        if not n:
            return orig.copy(), stats, hole_keys

        q_bg = x[:, None] + s[:, None] * bg - .5
        q_fg = x[:, None] + s[:, None] * near - .5
        bg0 = x[:, None] + s[:, None] * (bg - T_BG) - .5
        fg1 = x[:, None] + s[:, None] * (near + T_FG) - .5
        bg_lo, bg_hi = np.minimum(bg0, q_bg), np.maximum(bg0, q_bg)
        fg_lo, fg_hi = np.minimum(q_fg, fg1), np.maximum(q_fg, fg1)
        # Total support runs from bg0 to fg1 in the foreground direction, so
        # opacity tapers at the finite foreground end instead of the union.
        qlo = np.minimum(bg0, fg1)
        qhi = np.maximum(bg0, fg1)
        qmin = np.clip(np.floor(qlo).astype('i4'), 2, W - 3)
        qmax = np.clip(np.ceil(qhi).astype('i4'), 2, W - 3)
        span = s[:, None] * (fg1 - bg0)
        width = np.where(span > 0, np.maximum(qmax - qmin + 1, 0), 0)
        M = int(width.max())
        if M <= 0:
            return orig.copy(), stats, hole_keys
        kk = np.arange(M, dtype='i4')
        q = qmin[..., None] + kk
        valid = kk[None, None, :] < width[..., None]
        qf = q.astype('f')
        cf = np.clip(np.minimum(qf + .5, fg_hi[..., None]) -
                     np.maximum(qf - .5, fg_lo[..., None]), 0, 1)
        cb = np.clip(np.minimum(qf + .5, bg_hi[..., None]) -
                     np.maximum(qf - .5, bg_lo[..., None]), 0, 1)
        cf *= valid
        cb *= valid

        gap_open = near > bg
        gap_lo = np.minimum(q_bg, q_fg)
        gap_hi = np.maximum(q_bg, q_fg)
        cg = np.clip(np.minimum(qf + .5, gap_hi[..., None]) -
                     np.maximum(qf - .5, gap_lo[..., None]), 0, 1)
        cg *= valid & gap_open[..., None]
        env = ramp((qf - qlo[..., None] + .5) / TAPER) * ramp((qhi[..., None] - qf + .5) / TAPER)
        cover = cf + cb + cg
        sel = valid & (cover > 1e-4)

        parts_r, parts_c, parts_col, parts_a, parts_h = [], [], [], [], []
        if sel.any():
            le, ley, lk = np.where(sel)
            lq = q[sel].astype('f')
            ly = y[le]
            ls = s[le]
            lnear = near[le, ley]
            lbg = bg[le, ley]
            lcf, lcb, lcg = cf[sel], cb[sel], cg[sel]
            cfg = rgb_samples(now.rgb, _clip_source(lq - ls * lnear), np.clip(ly, 0, H - 2).astype('f'))
            cbg = rgb_samples(now.rgb, _clip_source(lq - ls * lbg), np.clip(ly, 0, H - 2).astype('f'))
            safe = rgb_samples(now.rgb, _clip_source(x - s * SAFE_T),
                               np.clip(y, 0, H - 2).astype('f'))[le]
            lopen = gap_open[le, ley]
            oa_base = lcf + (1 - lcf) * lcb
            oa_gap = np.minimum(lcf + lcb + lcg, 1.0)
            oa = np.where(lopen, oa_gap, oa_base)
            num_base = lcf[:, None] * cfg + ((1 - lcf) * lcb)[:, None] * cbg
            num_gap = lcf[:, None] * cfg + lcb[:, None] * cbg + lcg[:, None] * safe
            col = np.where(lopen[:, None], num_gap, num_base) / np.maximum(oa, 1e-6)[:, None]
            alpha = env[sel] * conf[le] * oa
            full = (lopen & (lcf <= HOLE_EPS) & (lcb <= HOLE_EPS) &
                    (lcg >= 1 - HOLE_EPS) & (env[sel] >= 1 - HOLE_EPS) &
                    (conf[le] >= HOLE_CONF) & (ley == eye[le]))
            parts_r.append(ly)
            parts_c.append(ley * W + q[sel])
            parts_col.append(col)
            parts_a.append(alpha)
            parts_h.append(full)
        if not parts_r:
            return orig.copy(), stats, hole_keys

        row = np.concatenate(parts_r).astype('i8')
        col = np.concatenate(parts_c).astype('i8')
        color = np.concatenate(parts_col).astype('f')
        alpha = np.concatenate(parts_a).astype('f')
        full = np.concatenate(parts_h)
        pre = (alpha > 1e-3) & (row >= 0) & (row < H) & (col >= 2) & (col < 2 * W - 2)
        row, col, color, alpha, full = row[pre], col[pre], color[pre], alpha[pre], full[pre]
        if not len(row):
            return orig.copy(), stats, hole_keys
        keys = row * (2 * W) + col
        _, inv, count = np.unique(keys, return_inverse=True, return_counts=True)
        ok = count[inv] == 1
        stats['conflicts'] = int((count[inv] > 1).sum())
        row, col, color, alpha = row[ok], col[ok], color[ok], alpha[ok]
        hole_final = full[ok]
        stats['gap'] = int(hole_final.sum())
        if record_holes:
            hole_keys = keys[ok][hole_final]
        out = orig.copy()
        if len(row):
            base = orig[row, col].astype('f')
            val = np.rint((1 - alpha[:, None]) * base + alpha[:, None] * color).clip(0, 255).astype('u1')
            out[row, col] = val
            stats['written'] = int(len(row))
            stats['changed'] = int(np.any(val != orig[row, col], axis=1).sum())
        return out, stats, hole_keys

    def _planes(self, e, near, bg, conf, hole_keys=None):
        n = len(e['x'])
        z = np.empty((0, len(OFFSETS)), 'f')
        if not n:
            return dict(far=np.empty(0, 'f'), near=np.empty(0, 'f'),
                        weight=z.copy(), depth=z.copy(), empty=0)
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        ar = np.arange(n)
        nr = near[ar, eye][:, None]
        br = bg[ar, eye][:, None]
        offs = OFFSETS[None, :]

        qi = np.rint(x[:, None] + s[:, None] * offs).astype('i8')
        keys = (y[:, None] * (2 * W) + eye[:, None] * W + qi)
        bounds = ((qi >= 64) & (qi < W - 64) & (y[:, None] >= 0) & (y[:, None] < H))
        admitted = np.zeros(keys.shape, '?')
        if hole_keys is not None and len(hole_keys) and bounds.any():
            holes = np.unique(hole_keys)
            cand = keys[bounds]
            pos = np.minimum(np.searchsorted(holes, cand), len(holes) - 1)
            hit = holes[pos] == cand
            admitted[bounds] = hit
        weight = np.where(admitted, 0.0, 1.0).astype('f')

        offsf = offs.astype('f')
        cf = np.clip(np.minimum(offsf + .5, nr + T_FG) -
                     np.maximum(offsf - .5, nr), 0, 1)
        depth = np.where(cf > 0, e['near'].astype('f')[:, None],
                         e['far'].astype('f')[:, None])
        disabled = (conf <= 0)[:, None]
        weight = np.where(disabled, 1.0, weight)
        depth = np.where(disabled, e['near'].astype('f')[:, None], depth)
        empty = int(np.unique(keys[admitted]).size) if admitted.any() else 0
        return dict(far=bg[ar, eye].astype('f'), near=near[ar, eye].astype('f'),
                    weight=weight, depth=depth.astype('f'), empty=empty)

    def render(self, now, code, e, orig, past, future, cut):
        if orig.shape != (H, 2 * W, 3) or orig.dtype != np.uint8:
            raise ValueError("Expected original 1080x3840 RGB SBS")
        if cut:
            self.prev = None
            past = []
        x = np.asarray(e['x'], 'f')
        y = np.asarray(e['y'], 'i8')
        s = np.asarray(e['s'], 'f')
        eye = np.asarray(e['eye'], 'i8')
        n = len(x)
        near, bg = self._shifts(now, code, e, x, y, s)
        near_v, bg_v, vconf, s_near, s_bg, s_conf, te, ts, vert = self._coherence(
            now, past, e, x, y, s, eye, near, bg, cut)
        spatial, sst, _ = self._render(now, orig, e, near_v, bg_v, vconf)
        stable, tst, hole_keys = self._render(now, orig, e, s_near, s_bg, s_conf, record_holes=True)
        planes = self._planes(e, s_near, s_bg, s_conf, hole_keys)
        p4, trace, counts = recover(stable, now, e, planes, past, future)
        mask = validate(stable, p4, trace, e, past, future)
        temporal_pixels = int(np.any(spatial != stable, axis=2).sum())
        stats = {
            'edges': int(n),
            'supported': int(sst['written']),
            'spatial_supported': int(sst['written']),
            'spatial_changed': int(sst['changed']),
            'stable_supported': int(tst['written']),
            'stable_changed': int(tst['changed']),
            'spatial_gap': int(sst['gap']),
            'stable_gap': int(tst['gap']),
            'spatial_conflicts': int(sst['conflicts']),
            'stable_conflicts': int(tst['conflicts']),
            'vertical_edges': int(vert),
            'isolated_edges': int(n - vert),
            'temporal_edges': int(te),
            'temporal_shift': float(ts),
            'temporal_pixels': int(temporal_pixels),
            'empty': int(planes['empty']),
            'validated': int(mask.sum()),
            'p4_changed': int(counts['changed']),
            'p4_recovered': int(counts['recovered']),
            'p4_holes': int(counts['holes']),
            'p4_eligible': int(counts['eligible']),
            'p4_conflict': int(counts['conflict']),
            'p4_empty_used': int(counts['empty_used']),
            'p4_older': int(counts['older']),
            'p4_later': int(counts['later']),
            'p4_agreed': int(counts['agreed']),
        }
        return spatial, stable, p4, trace, stats
