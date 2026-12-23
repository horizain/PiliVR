"""Compare current and prior frames to track how far a person marker moved.

Optical flow is estimated from the current frame back to the prior one; this is
only a local approximation for a locally vertical marker.
"""
import cv2 as cv
import numpy as np

_FAR = (38.0, 48.0, 60.0, 72.0)


def _patch(image, x, y, r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return cv.remap(image, (x + xx).astype('f'), (y + yy).astype('f'),
                    cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def _sample(gray, x, y):
    x = np.asarray(x, 'f').reshape(-1, 1)
    y = np.asarray(y, 'f').reshape(-1, 1)
    return cv.remap(gray, x, y, cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE).reshape(-1).astype('f')


def _mae(a, b, x0, y0, x1, y1):
    p = _patch(a, x0, y0, 1).astype('f')
    q = _patch(b, x1, y1, 1).astype('f')
    return float(np.abs(p - q).mean())


def _far_points(group, w, h):
    pts = []
    for p in group:
        x, y, s = float(p['x']), float(p['y']), float(p['s'])
        for d in _FAR:
            px = x - s * d
            if 1.0 <= px <= w - 2 and 1.0 <= y <= h - 2:
                pts.append((px, y))
    if not pts:
        return np.empty((0, 2), 'f')
    return np.unique(np.round(np.asarray(pts, 'f'), 3), axis=0).astype('f')


def _consensus(flow):
    if len(flow) < 2:
        return None
    best = None
    for i in range(len(flow)):
        sub = flow[np.linalg.norm(flow - flow[i], axis=1) <= 1.5]
        if len(sub) < 2:
            continue
        for _ in range(len(sub)):
            med = np.median(sub, axis=0)
            keep = np.linalg.norm(sub - med, axis=1) <= 1.5
            if keep.all():
                break
            sub = sub[keep]
            if len(sub) < 2:
                break
        if len(sub) < 2:
            continue
        spread = np.max(np.linalg.norm(sub[:, None] - sub[None, :], axis=2))
        if spread > 1.5 + 1e-6:
            continue
        if best is None or len(sub) > len(best):
            best = sub
    if best is None:
        return None
    return float(best[:, 0].mean()), float(best[:, 1].mean())


def _lk(now_gray, prev_gray, pts, w, h):
    p = np.asarray(pts, 'f').reshape(-1, 1, 2)
    opts = dict(winSize=(15, 15), maxLevel=3, minEigThreshold=1e-6)
    q, sf, ef = cv.calcOpticalFlowPyrLK(now_gray, prev_gray, p, None, **opts)
    q0 = q.reshape(-1, 2)
    p0 = p.reshape(-1, 2)
    qs = np.where(np.isfinite(q0), q0, p0)
    r, sb, _ = cv.calcOpticalFlowPyrLK(prev_gray, now_gray,
                                       qs.reshape(-1, 1, 2), None, **opts)
    r0 = r.reshape(-1, 2)
    ef = ef.reshape(-1)
    ok = ((sf.reshape(-1) > 0) & (sb.reshape(-1) > 0) &
          np.isfinite(q0).all(1) & np.isfinite(r0).all(1) &
          (np.linalg.norm(r0 - p0, axis=1) <= 0.8) &
          np.isfinite(ef) & (ef < 20.0) &
          (q0[:, 0] >= 0) & (q0[:, 0] <= w - 1) &
          (q0[:, 1] >= 0) & (q0[:, 1] <= h - 1))
    qf = np.where(np.isfinite(q0), q0, p0)
    diff = np.abs(_sample(now_gray, p0[:, 0], p0[:, 1]) -
                  _sample(prev_gray, qf[:, 0], qf[:, 1]))
    ok &= diff <= 12.0
    for j in np.flatnonzero(ok):
        if _patch(now_gray, p0[j, 0], p0[j, 1], 2).astype('f').std() < 1.0:
            ok[j] = False
    return q0 - p0, ok


def _identity(now, prev, pts):
    if len(pts) < 2:
        return False
    tex = []
    for x, y in pts:
        a = _patch(now.rgb, x, y, 2).astype('f')
        b = _patch(prev.rgb, x, y, 2).astype('f')
        if float(np.abs(a - b).mean()) > 3.5:
            return False
        tex.append(float(a.std(axis=(0, 1)).mean()))
    return float(np.mean(tex)) >= 4.0


def _inside(x, y, w, h):
    return (np.isfinite(x) and np.isfinite(y) and
            1.0 <= x <= w - 2 and 1.0 <= y <= h - 2)


def trace_history(probes, now, prev):
    if not probes:
        return
    h, w = now.gray.shape
    groups = {}
    for p in probes:
        groups.setdefault(p['track'], []).append(p)
    far = {k: _far_points(v, w, h) for k, v in groups.items()}
    motions = {k: None for k in groups}
    if prev is not None:
        chunks = [(k, far[k]) for k in groups if len(far[k])]
        if chunks:
            allpts = np.concatenate([pts for _, pts in chunks], axis=0)
            flow, ok = _lk(np.ascontiguousarray(now.gray),
                           np.ascontiguousarray(prev.gray), allpts, w, h)
            off = 0
            for k, pts in chunks:
                n = len(pts)
                f, v = flow[off:off + n], ok[off:off + n]
                off += n
                m = None
                if v.sum() >= 2:
                    c = _consensus(f[v])
                    if c is not None:
                        m = (c[0], c[1], 'flow')
                if m is None and _identity(now, prev, pts):
                    m = (0.0, 0.0, 'identity')
                motions[k] = m
    for p in probes:
        s, u, y = float(p['s']), float(p['u']), float(p['y'])
        prev_x = p.get('prev_x')
        if prev_x is not None:
            prev_x = float(prev_x)
            if not np.isfinite(prev_x):
                prev_x = None
        dx = dy = None
        method = 'none'
        m = motions.get(p['track'])
        if m is not None:
            dx, dy, method = m
        p['h_dx'] = None if dx is None else float(dx)
        p['h_dy'] = None if dy is None else float(dy)
        p['h_method'] = method
        p['h_static_distance'] = (None if prev_x is None else
                                  float(s * (prev_x - u)))
        p['h_static_mae'] = (None if prev is None else
                             _mae(now.rgb, prev.rgb, u, y, u, y))
        pd = (None if prev_x is None or dx is None else
              float(s * (prev_x - (u + dx))))
        p['h_prev_distance'] = pd
        p['h_photo_mae'] = None
        if prev is None or prev_x is None:
            p['h_status'] = 'reset'
            continue
        if dx is None or abs(dy) > 5.0:
            p['h_status'] = 'unknown_flow'
            continue
        if not (_inside(u, y, w, h) and _inside(u + dx, y + dy, w, h)):
            p['h_status'] = 'outside'
            continue
        mae = _mae(now.rgb, prev.rgb, u, y, u + dx, y + dy)
        p['h_photo_mae'] = mae
        if pd < -3.0:
            p['h_status'] = 'occluded'
        elif abs(pd) <= 3.0:
            p['h_status'] = 'boundary'
        elif mae <= 12.0:
            p['h_status'] = 'visible'
        else:
            p['h_status'] = 'photo_fail'
