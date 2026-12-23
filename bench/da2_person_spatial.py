"""Offline spatial-stage cause trace for manual edge probes."""
import numpy as np

from da2_background import BAND, FAR_D, FRAC, MARGIN, sample_row
from da2_history import W, project, ramp


def trace_spatial(probes, now, code, spatial, e):
    if not probes:
        return probes
    ex = np.asarray(e["x"], "f").ravel()
    ey = np.asarray(e["y"], "i8").ravel()
    es = np.asarray(e["s"], "f").ravel()
    eeye = np.asarray(e.get("eye", (es < 0).astype("i8")), "i8").ravel()
    efar = np.asarray(e["far"], "f").ravel()
    enear = np.asarray(e["near"], "f").ravel()
    n = len(ex)
    if n:
        xs = ex[:, None] - es[:, None] * FAR_D[None, :]
        ys = np.broadcast_to(ey[:, None], xs.shape)
        eyes = np.broadcast_to(eeye[:, None], xs.shape)
        xb = (xs >= 2) & (xs <= W - 3)
        bvals = es[:, None] * (project(code, xs, ys, eyes) - xs)
        zfar = sample_row(now.depth, ys, xs)
        span = np.maximum(enear - efar, 1e-3)
        zlim = efar + FRAC * span
        zr = np.ptp(zfar, axis=1)
        zd = np.abs(zfar - efar[:, None]).max(1)
        bs = np.ptp(bvals, axis=1)
        b = np.median(bvals, axis=1)
        conf = (ramp((0.07 - zr) / 0.04) * ramp((1.2 - bs) / 0.8) *
                ramp((0.12 - zd) / 0.06))
        edge_ok = (xb.all(1) & np.isfinite(bvals).all(1) &
                   np.isfinite(zfar).all(1) &
                   (zfar < zlim[:, None]).all(1) &
                   (zfar > (efar - 0.15)[:, None]).all(1) &
                   np.isfinite(b) & (np.abs(b) < 96))
        conf = np.where(edge_ok, conf, 0.0).astype("f")
        bsafe = np.where(np.isfinite(b), b, 0.0)
        qbg = ex + es * bsafe
        depth_ok = (np.isfinite(zfar).all(1) &
                    (zfar < zlim[:, None]).all(1) &
                    (zfar > (efar - 0.15)[:, None]).all(1) &
                    (zr < 0.07) & (zd < 0.12))
        proj_ok = edge_ok & (bs < 1.2) & (conf > 0.05)
    for p in probes:
        x, y, s, eye, q = (float(p["x"]), int(p["y"]), int(p["s"]),
                           int(p["eye"]), int(p["q"]))
        out = dict(s_edge_dx=None, s_edge_abs=None, s_nearby=0, s_edge_n=0,
                   s_step=None, s_rgb=None, s_band_dx=None, s_band_abs=None,
                   s_band_diff=0, s_band_n=0, s_far_depth=0, s_far_proj=0,
                   s_far_zr=None, s_far_zd=None, s_far_bs=None, s_far_conf=None,
                   s_pot=0, s_excess=None, s_dist=None, s_allow=None,
                   s_changed=0, s_stop="no_edge")
        col = eye * W + q
        changed = bool(0 <= q < W and spatial[y, col] != code[y, col])
        out["s_changed"] = int(changed)
        if 0 <= y < now.depth.shape[0]:
            out["s_step"] = float(
                sample_row(now.depth, y, x + s * 12.0) -
                sample_row(now.depth, y, x - s * 12.0))
            c = int(np.clip(round(x), 4, W - 5))
            out["s_rgb"] = float(np.linalg.norm(
                now.rgb[y, c + 4].astype("f") - now.rgb[y, c - 4].astype("f")))
        nearest = None
        if n:
            same = (ey == y) & (es == s)
            out["s_edge_n"] = int(same.sum())
            if same.any():
                si = np.flatnonzero(same)
                dxs = ex[si] - x
                j = int(np.argmin(np.abs(dxs)))
                nearest = int(si[j])
                dx = float(dxs[j])
                out["s_edge_dx"] = dx
                out["s_edge_abs"] = abs(dx)
                out["s_nearby"] = int(abs(dx) <= 12.0)
            band = np.zeros(n, bool)
            if n and 0 <= q < W and q > 80 and q < 1840:
                same_eye = (ey == y) & (eeye == eye) & (es == s)
                r = es * (qbg - q)
                band = (same_eye & np.isfinite(qbg) &
                        (r >= 1.0 - 1e-4) & (r <= BAND + 1e-4))
            out["s_band_n"] = int(band.sum())
            if out["s_edge_n"] == 0:
                out["s_stop"] = "no_edge"
            elif not band.any():
                out["s_stop"] = "outside_band"
            else:
                bi = np.flatnonzero(band)
                out["s_band_abs"] = float(np.min(np.abs(ex[bi] - x)))
                rows = []
                for i in bi:
                    di = bool(depth_ok[i])
                    pi = bool(proj_ok[i])
                    r0 = float(es[i] * (qbg[i] - q))
                    u0 = float(q + (code[y, col].astype("f") / 65535.0 - 0.5) * 192.0)
                    target = q - s * float(bsafe[i])
                    excess = s * (target - u0)
                    dist = s * (float(ex[i]) - u0)
                    allow = dist - MARGIN
                    pot = (di and pi and np.isfinite(u0) and excess > 0.02 and
                           dist >= MARGIN and 2 <= u0 <= W - 3 and
                           allow > 0.01 and r0 > 1.0)
                    stage = 0 if not di else 1 if not pi else 2 if not pot else 3
                    rows.append((stage, abs(float(ex[i]) - x), int(i), pot,
                                 di, pi, r0, u0, excess, dist, allow))
                best = max(rows, key=lambda a: (a[0], -a[1], -a[2]))
                stage, _, i, pot, di, pi, r0, u0, excess, dist, allow = best
                if nearest is None or i != nearest:
                    out["s_band_dx"] = float(ex[i] - x)
                    out["s_band_diff"] = 1
                out["s_far_depth"] = int(di)
                out["s_far_proj"] = int(pi)
                out["s_far_zr"] = float(zr[i]) if np.isfinite(zr[i]) else None
                out["s_far_zd"] = float(zd[i]) if np.isfinite(zd[i]) else None
                out["s_far_bs"] = float(bs[i]) if np.isfinite(bs[i]) else None
                out["s_far_conf"] = float(conf[i]) if np.isfinite(conf[i]) else None
                out["s_pot"] = int(pot)
                out["s_excess"] = float(excess) if np.isfinite(excess) else None
                out["s_dist"] = float(dist) if np.isfinite(dist) else None
                out["s_allow"] = float(allow) if np.isfinite(allow) else None
                out["s_stop"] = ("far_depth", "far_projection",
                                 "no_excess_or_margin", "path_or_coherence")[stage]
                if changed:
                    if not any(a[3] for a in rows):
                        raise AssertionError(
                            f"Spatial change without pot candidate at {p.get('key')} "
                            f"frame {p.get('frame')} track {p.get('track')}")
                    out["s_stop"] = "spatial"
        if changed and out["s_stop"] != "spatial":
            raise AssertionError(
                f"Spatial change without in-band pot candidate at {p.get('key')} "
                f"frame {p.get('frame')} track {p.get('track')}")
        p.update(out)
    return probes
