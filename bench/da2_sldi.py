"""Source-Space Local Two-Layer LDI (sLDI) + Long-Window Causal Background Pool.

Offline host prototype on the cached E4 518x294 QNN depth and source video.
Pipeline (all layers unified in source space; RGB is never temporally smoothed):
  1. Frontend: normalized cliff-preserving ``d_pre``, Lipschitz ``d_base``
     (kLipDx=0.42, kLipDy=0.52, eyeShift(2,10000)=0.021, foreground-aware
     convBase 0.55*p45 + 0.45*p80), 120x67 block flow on 960x536 luma.
  2. Source-space narrow-band decomposition on d_pre (518x294), flow/fb_err
     validated geometry-only tracking of (d_fg, d_bg, band_conf), and source-space
     3-layer/conflict gating to symmetric paired fallback on d_base.
  3. Real-pixel-only 960x540 background pool (before decontamination) with
     identity->affine->homography background registration and a dynamic-background
     guard; three-tier fill L1a (VOD lookahead, cut-truncated) / L1b (pool) / L2
     (same-frame directional extrapolation).
  4. 2D depth-normal foreground decontamination with dual color-line gates and
     clamped max(alpha, 0.25) inversion.
  5. Unified continuous-interval binocular projection with Porter-Duff composite
     and byte-exact single-layer stereo2d outside the dilated active band.
"""
import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d

DW, DH = 518, 294
LW, LH = 960, 536
BW, BH = 120, 67
SW, SH = 960, 540
FW_W, FW_H = LW // 2, LH // 2

K_LIP_DX = 0.42
K_LIP_DY = 0.52
K_LIP_DX_SHIFT = 42.0
K_LIP_DY_SHIFT = 52.0
EXPONENT = 1.30

TIER_NONE = 0
TIER_L1A = 1
TIER_L1B = 2
TIER_L2 = 3

CLIFF_CUT_D = 0.08
POOL_AGE_INF = 100000
BAND_RADIUS = 7


def _proj_disp_px(d_surf, w_out, shift, conv_base, eye):
    """Forward pixel displacement of a source texel into eye (inverse of stereo2d)."""
    s_shader = -shift if eye == 0 else shift
    return (-s_shader * w_out) * comfortable_disp(d_surf - 0.5 - conv_base, shift)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype('f4')


def eye_shift(strength=2, baseline=10000):
    ranges = (0.0, 0.014, 0.021, 0.027)
    s = float(ranges[int(np.clip(strength, 0, 3))])
    b = float(np.clip(baseline, 8000, 12500))
    return s * (b * 0.0001)


def compute_safe_conv(conv_base, shift, screen_w=5.2, view_dist=3.1):
    if not np.isfinite(conv_base) or shift <= 1e-5:
        return 0.0
    ipd_cap = 0.026 / max(screen_w, 0.5)
    ang_cap = (0.01571 * max(view_dist, 0.5) * 0.5) / max(screen_w, 0.5)
    max_per_eye = min(ipd_cap, ang_cap)
    return float(np.clip(min(conv_base, max_per_eye / shift), 0.0, 0.26))


def step_convergence(current, target, has_history, scene_cut,
                     alpha=0.08, deadband=0.002, max_step=0.0045):
    target = float(np.clip(target, 0.04, 0.26))
    if not np.isfinite(current) or not has_history or scene_cut:
        return target
    diff = target - current
    if abs(diff) <= deadband:
        return current
    return float(np.clip(current + np.clip(alpha * diff, -max_step, max_step), 0.04, 0.26))


def disp_remap(depth):
    return (0.5 + 0.5 * np.power(np.clip(depth, 0.0, 1.0), EXPONENT)).astype('f4')


def comfortable_disp(raw_offset, abs_off):
    raw = np.asarray(raw_offset, 'f4')
    out = raw.copy()
    m = (raw < -0.12) | (raw > 0.22)
    if not np.any(m):
        return out
    abs_a = np.asarray(abs_off, 'f4')
    t = np.clip((abs_a - 0.025) / 0.030, 0.0, 1.0)
    nh = 0.20 - 0.06 * (t * t * (3.0 - 2.0 * t))
    rv = raw[m]
    nh_v = float(nh) if np.ndim(nh) == 0 else nh[m]
    near_excess = np.maximum(rv - 0.22, 0.0)
    near_val = 0.22 + nh_v * near_excess / (nh_v + near_excess)
    far_excess = np.maximum(-rv - 0.12, 0.0)
    far_val = -0.12 - 0.12 * far_excess / (0.12 + far_excess)
    out[m] = np.where(rv < -0.12, far_val, near_val)
    return out.astype('f4')


def _lip_forward(d, delta, axis, op='max'):
    idx = np.arange(d.shape[axis], dtype='f4')
    shape = [1] * d.ndim
    shape[axis] = len(idx)
    ramp = idx.reshape(shape) * delta
    if op == 'max':
        return (-ramp + np.maximum.accumulate(d + ramp, axis=axis)).astype('f4')
    return (ramp + np.minimum.accumulate(d - ramp, axis=axis)).astype('f4')


def _lip_pass(d, delta, axis, op):
    f = _lip_forward(d, delta, axis, op)
    b = _lip_forward(d[::-1] if axis == 0 else d[:, ::-1], delta, axis, op)
    if axis == 0:
        b = b[::-1]
    else:
        b = b[:, ::-1]
    return np.maximum(f, b) if op == 'max' else np.minimum(f, b)


def lipschitz_surface(d_pre, shift=0.021, aspect=16.0 / 9.0):
    """Disparity.h slope-bounded upper/lower envelope on remap(d_pre)."""
    h, w = d_pre.shape
    half_limit = min(0.5, 0.045 / max(shift, 1e-6))
    d = np.clip(disp_remap(d_pre), 0.5 - half_limit, 0.5 + half_limit).astype('f4')
    dx = min(K_LIP_DX, K_LIP_DX_SHIFT * shift) / (shift * w)
    dy = min(K_LIP_DY, K_LIP_DY_SHIFT * shift) / (shift * h * aspect)
    upper = _lip_pass(d, dx, 1, 'max')
    lower = _lip_pass(d, dx, 1, 'min')
    upper = _lip_pass(upper, dy, 0, 'max')
    lower = _lip_pass(lower, dy, 0, 'min')
    gap = np.maximum(0.0, upper - lower)
    t = np.minimum(gap, 0.42)
    combined = lower + (gap - t) + t * t * (0.5 / 0.42)
    x = np.arange(w, dtype='f4')
    room = dx * np.minimum(x, w - 1 - x)
    return np.clip(combined, 0.5 - room[None, :], 0.5 + room[None, :]).astype('f4')


def _remap(img, mx, my, interp=cv.INTER_LINEAR, border=cv.BORDER_REPLICATE, border_value=0.0):
    shape = np.broadcast_shapes(np.shape(mx), np.shape(my))
    mx_b = np.broadcast_to(np.asarray(mx, 'f4'), shape)
    my_b = np.broadcast_to(np.asarray(my, 'f4'), shape)
    n_elem = int(np.prod(shape)) if shape else 1
    pad = 0
    work_shape = shape
    if n_elem >= 32000:
        pad = (-n_elem) % 4096
        work_shape = ((n_elem + pad) // 4096, 4096)
        mx_w = np.pad(mx_b.reshape(-1), (0, pad)).reshape(work_shape)
        my_w = np.pad(my_b.reshape(-1), (0, pad)).reshape(work_shape)
    else:
        mx_w = mx_b.reshape(work_shape)
        my_w = my_b.reshape(work_shape)
    out = cv.remap(img, np.ascontiguousarray(mx_w, 'f4'), np.ascontiguousarray(my_w, 'f4'),
                   interp, borderMode=border, borderValue=border_value)
    flat_out = out.reshape((-1, out.shape[2])) if out.ndim == 3 else out.reshape(-1)
    if pad:
        flat_out = flat_out[:n_elem]
    if img.ndim == 3:
        return flat_out.reshape(shape + img.shape[2:])
    return flat_out.reshape(shape)


def _resize(img, w, h, interp=cv.INTER_LINEAR):
    return cv.resize(img, (w, h), interpolation=interp)


def _dilate(mask, radius):
    if radius <= 0:
        return np.asarray(mask, bool)
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv.dilate(np.asarray(mask, 'u1'), k) > 0


def _erode(mask, radius):
    if radius <= 0:
        return np.asarray(mask, bool)
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv.erode(np.asarray(mask, 'u1'), k) > 0


@dataclass
class MotionPair:
    fwd: np.ndarray
    rev: np.ndarray
    fb_err: np.ndarray
    has_motion: bool = True


def _block_reduce_flow(flow480):
    f = flow480.reshape(BH, 4, BW, 4, 2).mean(axis=(1, 3), dtype=np.float32)
    return (f * 2.0).astype('f4')


def fb_error(fwd, rev):
    gy, gx = np.meshgrid(np.arange(BH, dtype='f4') * 8.0 + 3.5,
                        np.arange(BW, dtype='f4') * 8.0 + 3.5, indexing='ij')
    dx = _remap(rev, gx + fwd[..., 0], gy + fwd[..., 1],
                border=cv.BORDER_CONSTANT)
    return np.hypot(fwd[..., 0] + dx[..., 0], fwd[..., 1] + dx[..., 1]).astype('f4')


def block_flow_pair(prev_luma536, cur_luma536):
    """QCOM-like 8x8 block bidirectional ME on 960x536 luma -> (67,120) grid."""
    a = cv.resize(prev_luma536, (FW_W, FW_H), interpolation=cv.INTER_AREA)
    b = cv.resize(cur_luma536, (FW_W, FW_H), interpolation=cv.INTER_AREA)
    f480 = cv.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.2, 0)
    r480 = cv.calcOpticalFlowFarneback(b, a, None, 0.5, 3, 13, 3, 5, 1.2, 0)
    fwd = _block_reduce_flow(f480)
    rev = _block_reduce_flow(r480)
    return MotionPair(fwd=fwd, rev=rev, fb_err=fb_error(fwd, rev))


def _to_gray(rgb):
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)


def _luma536(rgb):
    return cv.resize(_to_gray(rgb), (LW, LH), interpolation=cv.INTER_AREA)


def _stateless_d_pre(raw_depth, ov518):
    d = np.asarray(raw_depth, 'f4')
    valid = ~ov518
    vals = d[valid] if valid.any() else d.ravel()
    lo, hi = np.percentile(vals, [3.0, 97.0])
    if d.min() >= -0.01 and d.max() <= 1.01:
        out = np.clip(d, 0.0, 1.0).astype('f4')
    elif hi - lo > 1e-5:
        out = np.clip((d - lo) / (hi - lo), 0.0, 1.0).astype('f4')
    else:
        out = np.full(d.shape, 0.5, 'f4')
    if ov518.any() and (~ov518).any():
        ind = distance_transform_edt(ov518, return_indices=True, return_distances=False)
        out = out[ind[0], ind[1]].astype('f4')
    return out


class Frontend:
    """Percentile-normalized pre-Lipschitz depth with slew-limited convergence."""

    def __init__(self, shift):
        self.shift = shift
        self.lo_state = None
        self.hi_state = None
        self.conv_state = 0.14
        self.has_history = False
        self.prev_d_pre = None

    def reset(self):
        self.lo_state = self.hi_state = None
        self.has_history = False
        self.prev_d_pre = None
        self.conv_state = 0.14

    def process(self, raw_depth, overlay_518, scene_cut):
        raw = np.asarray(raw_depth, 'f4')
        if raw.shape != (DH, DW):
            raw = _resize(raw, DW, DH, cv.INTER_LINEAR).astype('f4')
        valid = ~overlay_518
        if raw.min() >= -0.01 and raw.max() <= 1.01:
            d_norm = np.clip(np.nan_to_num(raw, nan=0.5), 0.0, 1.0).astype('f4')
            lo_t, hi_t = 0.0, 1.0
        else:
            vals = raw[valid] if valid.any() else raw.ravel()
            lo_t, hi_t = np.percentile(vals, [3.0, 97.0])
            lo_t, hi_t = float(lo_t), float(hi_t)
            if hi_t - lo_t < 1e-5:
                d_norm = np.full((DH, DW), 0.5, 'f4')
            else:
                start = lo_t if (scene_cut or self.lo_state is None) else (0.90 * self.lo_state + 0.10 * lo_t)
                end = hi_t if (scene_cut or self.hi_state is None) else (0.90 * self.hi_state + 0.10 * hi_t)
                inv = 1.0 / (end - start) if end - start > 1e-5 else 1.0
                d_norm = np.clip((raw - start) * inv, 0.0, 1.0).astype('f4')
            self.lo_state = lo_t if (scene_cut or self.lo_state is None) else (0.90 * self.lo_state + 0.10 * lo_t)
            self.hi_state = hi_t if (scene_cut or self.hi_state is None) else (0.90 * self.hi_state + 0.10 * hi_t)
        if overlay_518.any():
            ind = distance_transform_edt(overlay_518, return_indices=True, return_distances=False)
            d_norm = d_norm[ind[0], ind[1]].astype('f4')
        if not scene_cut and self.has_history and self.prev_d_pre is not None:
            close = np.abs(d_norm - self.prev_d_pre) < 0.06
            d_pre = np.where(close, 0.85 * d_norm + 0.15 * self.prev_d_pre, d_norm).astype('f4')
        else:
            d_pre = d_norm
        had_history = self.has_history
        self.prev_d_pre = d_pre.copy()
        self.has_history = True
        vals = d_pre[valid] if valid.any() else d_pre.ravel()
        p45, p80 = np.percentile(vals, [45.0, 80.0])
        norm_anchor = float(0.55 * p45 + 0.45 * p80)
        conv_target = float(np.clip((float(disp_remap(norm_anchor)) - 0.5) * 0.92, 0.13, 0.25))
        self.conv_state = step_convergence(self.conv_state, conv_target, had_history and not scene_cut,
                                           scene_cut)
        conv_base = compute_safe_conv(self.conv_state, self.shift)
        d_base = lipschitz_surface(d_pre, self.shift)
        return d_pre, d_base, conv_base, norm_anchor


def _bilinear_texel(img, u_norm, v_norm):
    """GL texture()/texelFetch bilinear mapping matching video.h sampleDepthJbu."""
    h, w = img.shape[:2]
    tc_x = np.clip(u_norm, 0.0, 1.0) * w - 0.5
    tc_y = np.clip(v_norm, 0.0, 1.0) * h - 0.5
    x0 = np.clip(np.floor(tc_x).astype('i4'), 0, w - 1)
    y0 = np.clip(np.floor(tc_y).astype('i4'), 0, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = np.clip(tc_x - x0, 0.0, 1.0).astype('f4')
    fy = np.clip(tc_y - y0, 0.0, 1.0).astype('f4')
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    c00 = img[y0, x0].astype('f4')
    c10 = img[y0, x1].astype('f4')
    c01 = img[y1, x0].astype('f4')
    c11 = img[y1, x1].astype('f4')
    return ((c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy).astype('f4')


_STEREO_GRID_CACHE = {}


def _stereo_grid(h, w):
    key = (h, w)
    if key not in _STEREO_GRID_CACHE:
        if len(_STEREO_GRID_CACHE) > 4:
            _STEREO_GRID_CACHE.clear()
        uv_x = (np.arange(w, dtype='f4') + 0.5) / np.float32(w)
        uv_y = (np.arange(h, dtype='f4') + 0.5) / np.float32(h)
        p_x = np.ascontiguousarray(np.broadcast_to(uv_x[None, :], (h, w)))
        p_y = np.ascontiguousarray(np.broadcast_to(uv_y[:, None], (h, w)))
        gx = np.floor(np.arange(w, dtype='f4') + 0.5)[None, :]
        gy = np.floor(np.arange(h - 1, -1, -1, dtype='f4') + 0.5)[:, None]
        dot = gx * np.float32(0.06711056) + gy * np.float32(0.00583715)
        fr = np.float32(52.9829189) * (dot - np.floor(dot))
        ign = ((fr - np.floor(fr)) - 0.5) / 255.0
        _STEREO_GRID_CACHE[key] = (p_x, p_y, uv_x, ign.astype('f4'))
    return _STEREO_GRID_CACHE[key]


def stereo2d(rgb, d_base, conv_base, shift=0.021, eye=0):
    """Single-layer stereo2d baseline (video.h comfortableDisp inverse warp)."""
    h, w = rgb.shape[:2]
    p_x, p_y, uv_x, ign = _stereo_grid(h, w)
    s = np.float32(-shift if eye == 0 else shift)
    final_x = p_x.copy()
    db_h, db_w = d_base.shape[:2]
    cy = np.clip(p_y, 0.0, 1.0) * np.float32(db_h) - np.float32(0.5)
    for _ in range(5):
        cx = np.clip(final_x, 0.0, 1.0) * np.float32(db_w) - np.float32(0.5)
        d = cv.remap(d_base, cx, cy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        disp = comfortable_disp(d - np.float32(0.5) - np.float32(conv_base), shift)
        final_x = p_x + s * disp
    clamped_x = np.clip(final_x, 0.0, 1.0)
    fg = cv.remap(rgb, clamped_x * np.float32(w) - np.float32(0.5), p_y * np.float32(h) - np.float32(0.5),
                  cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    outside = np.abs(final_x - clamped_x)
    fw_margin = np.float32(shift) * np.maximum(disp, 0.0)
    border = uv_x[None, :] if eye == 0 else (1.0 - uv_x[None, :])
    fw_excess = np.maximum(0.0, fw_margin - border)
    edge_mask = 1.0 - smoothstep(0.0, 0.008, np.maximum(outside, fw_excess))
    out = fg * (edge_mask / 255.0)[..., None]
    adj = (ign * edge_mask)[..., None]
    out += np.where((edge_mask > 0.01)[..., None], adj, np.float32(0.0))
    np.clip(out, 0.0, 1.0, out=out)
    out *= np.float32(255.0)
    out += np.float32(0.5)
    return np.floor(out).astype('u1'), final_x - p_x, disp


def source_visible_bg_mask(d_pre, ov518):
    """Clean visible background pixels on source 518x294 (no cliff/band/overlay)."""
    d_sm = cv.GaussianBlur(d_pre, (5, 5), 1.0)
    gx = cv.Sobel(d_sm, cv.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv.Sobel(d_sm, cv.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy)
    far_local = cv.erode(d_pre, cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)))
    local_span = cv.dilate(d_pre, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))) - \
        cv.erode(d_pre, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
    cliff = (grad > 0.016) & (local_span > 0.08)
    valid = ~ov518
    p65 = float(np.percentile(d_pre[valid], 65)) if valid.any() else 1.0
    clean = (d_pre <= far_local + 0.04) & (d_pre <= p65 + 0.10) & ~_dilate(cliff, 5) & ~ov518
    return clean


def decompose_band(d_pre, ov518, flow_pair=None, prev_geom=None, scene_cut=False):
    """Stage 2: narrow band on d_pre, geometry-only fb-validated tracking, 3-layer gate."""
    valid = ~ov518
    d_sm = cv.GaussianBlur(d_pre, (5, 5), 1.2)
    gx = cv.Sobel(d_sm, cv.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv.Sobel(d_sm, cv.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy).astype('f4')
    k11 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    span = cv.dilate(d_pre, k11) - cv.erode(d_pre, k11)
    ov_seed_excl = _dilate(ov518, 9)
    cliff_seed = (grad > 0.024) & (span > 0.15) & ~ov_seed_excl

    nx = gx / (grad + 1e-6)
    ny = gy / (grad + 1e-6)
    ys, xs = np.nonzero(cliff_seed)
    d_fg_raw = d_pre.copy()
    d_bg_raw = d_pre.copy()
    conf_raw = np.zeros((DH, DW), 'f4')
    nx_full = nx.copy()
    ny_full = ny.copy()

    if len(xs) >= 8:
        sx = xs.astype('f4')
        sy = ys.astype('f4')
        snx = nx[ys, xs]
        sny = ny[ys, xs]
        near_vals, far_vals = [], []
        near_w, far_w = [], []
        for t in (4.0, 6.0, 8.0):
            mx = np.clip(sx + t * snx, 0.0, DW - 1.001)
            my = np.clip(sy + t * sny, 0.0, DH - 1.001)
            mv = _remap(d_pre, mx, my)
            mo = _remap(ov518.astype('f4'), mx, my) > 0.01
            ok = (~mo).astype('f4')
            near_vals.append(mv)
            near_w.append(ok)
            mx2 = np.clip(sx - t * snx, 0.0, DW - 1.001)
            my2 = np.clip(sy - t * sny, 0.0, DH - 1.001)
            fv = _remap(d_pre, mx2, my2)
            fo = _remap(ov518.astype('f4'), mx2, my2) > 0.01
            fok = (~fo).astype('f4')
            far_vals.append(fv)
            far_w.append(fok)
        nv = np.stack(near_vals, 0)
        nw = np.stack(near_w, 0)
        fv = np.stack(far_vals, 0)
        fw = np.stack(far_w, 0)
        nw_sum = np.maximum(nw.sum(0), 1.0)
        fw_sum = np.maximum(fw.sum(0), 1.0)
        near_med = (nv * nw).sum(0) / nw_sum
        far_med = (fv * fw).sum(0) / fw_sum
        near_spread = ((nv - near_med[None]) ** 2 * nw).sum(0) / nw_sum
        far_spread = ((fv - far_med[None]) ** 2 * fw).sum(0) / fw_sum
        near_std = np.sqrt(near_spread)
        far_std = np.sqrt(far_spread)
        near_ok = nw.sum(0) >= 2
        far_ok = fw.sum(0) >= 2
        contrast = near_med - far_med
        c_conf = smoothstep(0.10, 0.24, contrast)
        g_conf = smoothstep(0.016, 0.035, grad[ys, xs])
        f_conf = (1.0 - smoothstep(0.03, 0.10, near_std)) * (1.0 - smoothstep(0.03, 0.10, far_std))
        seed_conf = c_conf * (0.45 + 0.55 * g_conf) * (0.25 + 0.75 * f_conf)
        seed_conf *= (near_ok & far_ok).astype('f4')
        seed_conf = np.where(seed_conf < 0.12, 0.0, seed_conf).astype('f4')

        good = seed_conf > 0
        if good.any():
            gx_s, gy_s = xs[good], ys[good]
            gconf = seed_conf[good]
            seed_bin = np.zeros((DH, DW), bool)
            seed_bin[gy_s, gx_s] = True
            _, inds = distance_transform_edt(~seed_bin, return_indices=True)
            band_zone = _dilate(seed_bin, BAND_RADIUS) & ~_dilate(ov518, 2)

            seed_dfg = np.zeros((DH, DW), 'f4')
            seed_dbg = np.zeros((DH, DW), 'f4')
            seed_cnf = np.zeros((DH, DW), 'f4')
            seed_dfg[gy_s, gx_s] = near_med[good]
            seed_dbg[gy_s, gx_s] = far_med[good]
            seed_cnf[gy_s, gx_s] = gconf
            d_fg_raw[band_zone] = seed_dfg[inds[0], inds[1]][band_zone]
            d_bg_raw[band_zone] = seed_dbg[inds[0], inds[1]][band_zone]
            conf_raw[band_zone] = seed_cnf[inds[0], inds[1]][band_zone]

            # 2D depth normals propagated from seeds over full band for smooth direction.
            nx_map = np.zeros((DH, DW), 'f4')
            ny_map = np.zeros((DH, DW), 'f4')
            nx_map[gy_s, gx_s] = snx[good]
            ny_map[gy_s, gx_s] = sny[good]
            nx_full[band_zone] = nx_map[inds[0], inds[1]][band_zone]
            ny_full[band_zone] = ny_map[inds[0], inds[1]][band_zone]

            dist_to_seed = distance_transform_edt(~seed_bin)
            taper = smoothstep(0.0, 1.0, 1.0 - np.minimum(dist_to_seed, BAND_RADIUS) / float(BAND_RADIUS))
            conf_raw = (conf_raw * taper).astype('f4')
            conf_raw = np.where(band_zone, conf_raw, 0.0).astype('f4')
            conf_raw = np.where((d_fg_raw - d_bg_raw) > 0.06, conf_raw, 0.0).astype('f4')

            # 3-layer / incompatible-layer crossing gate in source space.
            mid_low = d_bg_raw + 0.045
            mid_high = d_fg_raw - 0.045
            mid_band = (d_pre > mid_low) & (d_pre < mid_high) & valid
            mid_frac = cv.boxFilter(mid_band.astype('f4'), -1, (15, 15), normalize=True,
                                   borderType=cv.BORDER_REPLICATE)
            mid_plateau = mid_band & (grad < 0.012) & ~ov518
            mid_plat_near = cv.boxFilter(mid_plateau.astype('f4'), -1, (13, 13), normalize=True,
                                        borderType=cv.BORDER_REPLICATE)
            conflict = band_zone & ((mid_frac > 0.34) | (mid_plat_near > 0.10))
            conflict = _dilate(conflict, 2) & band_zone
        else:
            band_zone = np.zeros((DH, DW), bool)
            conflict = np.zeros((DH, DW), bool)
    else:
        band_zone = np.zeros((DH, DW), bool)
        conflict = np.zeros((DH, DW), bool)

    ov_band_zero = _dilate(ov518, 2)
    cand_band = (conf_raw > 0) & ~ov_band_zero
    conf = np.where(cand_band, conf_raw, 0.0).astype('f4')
    d_fg, d_bg = d_fg_raw.copy(), d_bg_raw.copy()

    if (flow_pair is not None and flow_pair.has_motion and prev_geom is not None and not scene_cut):
        rev518 = _resize(flow_pair.rev, DW, DH, cv.INTER_LINEAR) * np.array([DW / LW, DH / LH], 'f4')
        fb518 = _resize(flow_pair.fb_err, DW, DH, cv.INTER_LINEAR)
        gx_g, gy_g = np.meshgrid(np.arange(DW, dtype='f4'), np.arange(DH, dtype='f4'), indexing='xy')
        mx = gx_g + rev518[..., 0]
        my = gy_g + rev518[..., 1]
        pd_fg = _remap(prev_geom['d_fg'], mx, my)
        pd_bg = _remap(prev_geom['d_bg'], mx, my)
        pconf = _remap(prev_geom['band_conf'], mx, my)
        ok = ((fb518 < 2.5) & (pconf > 0.05) & (np.abs(pd_fg - d_fg) < 0.08) &
              (np.abs(pd_bg - d_bg) < 0.10) & cand_band & ~conflict & ~ov_band_zero &
              (mx >= 0) & (mx < DW - 1) & (my >= 0) & (my < DH - 1))
        d_fg = np.where(ok, 0.55 * d_fg + 0.45 * pd_fg, d_fg).astype('f4')
        d_bg = np.where(ok, 0.55 * d_bg + 0.45 * pd_bg, d_bg).astype('f4')
        conf = np.where(ok, 0.70 * conf + 0.30 * pconf, conf).astype('f4')

    conf[conflict | ov_band_zero] = 0.0
    conf[~cand_band] = 0.0
    conf[conf < 0.06] = 0.0
    conf = np.clip(conf, 0.0, 1.0).astype('f4')
    return dict(d_fg=d_fg, d_bg=d_bg, band_conf=conf, cand_band=cand_band,
                conflict_mask=conflict, band_zone=band_zone, nx=nx_full, ny=ny_full,
                grad=grad, cliff_seed=cliff_seed)


def estimate_registration(flow_pair, clean_bg_518, ov518):
    """Background-only motion registration on 120x67 blocks: identity->affine->homography.

    Returns H mapping current 960x540 pixel centers to previous 960x540 coordinates,
    model name, reprojection errors, and (67,120) block background registration mask.
    """
    cb = _resize(clean_bg_518.astype('f4'), LW, LH, cv.INTER_LINEAR)
    cb_blk = cb.reshape(BH, 8, BW, 8).mean(axis=(1, 3))
    ov = _resize(ov518.astype('f4'), LW, LH, cv.INTER_LINEAR)
    ov_blk = ov.reshape(BH, 8, BW, 8).max(axis=(1, 3))
    bg_blocks = (cb_blk > 0.95) & (ov_blk < 1e-6) & (flow_pair.fb_err < 2.0) & flow_pair.has_motion
    bg_blocks = _erode(bg_blocks, 1)

    py_l, px_l = np.meshgrid(np.arange(BH, dtype='f4') * 8.0 + 3.5,
                            np.arange(BW, dtype='f4') * 8.0 + 3.5, indexing='ij')
    px540 = (px_l + 0.5) * (SW / LW) - 0.5
    py540 = (py_l + 0.5) * (SH / LH) - 0.5
    vx540 = flow_pair.rev[..., 0] * (SW / LW)
    vy540 = flow_pair.rev[..., 1] * (SH / LH)
    sel = bg_blocks
    nbg = int(sel.sum())
    H_id = np.eye(3, dtype='f8')

    def proj(M, pts):
        ph = np.concatenate([pts, np.ones((len(pts), 1), dtype='f8')], axis=1)
        r = (M @ ph.T).T
        w = np.where(np.abs(r[:, 2:3]) > 1e-8, r[:, 2:3], 1.0)
        return r[:, :2] / w

    if nbg >= 4:
        p = np.stack([px540[sel], py540[sel]], axis=1).astype('f8')
        q = p + np.stack([vx540[sel], vy540[sel]], axis=1).astype('f8')
        res_id = np.linalg.norm(p - q, axis=1)
        err_id = float(np.median(res_id))
        M_aff = None
        inl_aff_cnt = 0
        H_hom = None
        inl_hom_cnt = 0
        if nbg >= 12:
            cv.setRNGSeed(0)
            m2, inl = cv.estimateAffine2D(p, q, method=cv.RANSAC, ransacReprojThreshold=2.5,
                                          maxIters=500, confidence=0.99, refineIters=5)
            if m2 is not None and np.isfinite(m2).all():
                sv = np.linalg.svd(m2[:, :2], compute_uv=False)
                if sv.min() > 0.7 and sv.max() < 1.4:
                    M_aff = np.eye(3, dtype='f8')
                    M_aff[:2, :] = m2
                    inl_aff_cnt = int(inl.sum()) if inl is not None else 0
        if nbg >= 24:
            cv.setRNGSeed(0)
            hh, inl = cv.findHomography(p, q, cv.RANSAC, 2.5, maxIters=500, confidence=0.995)
            if hh is not None and np.isfinite(hh).all() and abs(hh[2, 2]) > 1e-8:
                hh = hh / hh[2, 2]
                if abs(hh[2, 0]) < 0.002 and abs(hh[2, 1]) < 0.002:
                    H_hom = hh
                    inl_hom_cnt = int(inl.sum()) if inl is not None else 0
        err_aff = float(np.median(np.linalg.norm(proj(M_aff, p) - q, axis=1))) if M_aff is not None else float('inf')
        err_hom = float(np.median(np.linalg.norm(proj(H_hom, p) - q, axis=1))) if H_hom is not None else float('inf')
        model = 'identity'
        H = H_id
        base_err = err_id
        if M_aff is not None and inl_aff_cnt >= max(12, int(0.4 * nbg)) and err_aff < 0.88 * err_id:
            model = 'affine'
            H = M_aff
            base_err = err_aff
        if H_hom is not None and inl_hom_cnt >= max(16, int(0.5 * nbg)) and err_hom < 0.88 * base_err:
            model = 'homography'
            H = H_hom
        errors = dict(identity=float(err_id), affine=float(err_aff), homography=float(err_hom))
        # Per-block residual for foreground motion segmentation.
        all_pts = np.stack([px540.ravel(), py540.ravel()], axis=1).astype('f8')
        all_q = all_pts + np.stack([vx540.ravel(), vy540.ravel()], axis=1).astype('f8')
        resid = np.linalg.norm(proj(H, all_pts) - all_q, axis=1).reshape(BH, BW).astype('f4')
    else:
        model = 'identity'
        H = H_id
        errors = dict(identity=0.0, affine=0.0, homography=0.0)
        resid = np.zeros((BH, BW), 'f4')
    return H, model, errors, bg_blocks, resid


def _tile_sum(arr, tile):
    h, w = arr.shape[:2]
    th = (h + tile - 1) // tile * tile
    tw = (w + tile - 1) // tile * tile
    if th == h and tw == w:
        return arr.reshape(h // tile, tile, w // tile, tile).sum(axis=(1, 3))
    p = np.pad(arr, ((0, th - h), (0, tw - w)) + ((0, 0),) * (arr.ndim - 2), mode='constant')
    return p.reshape(th // tile, tile, tw // tile, tile).sum(axis=(1, 3))


def dynamic_background_guard(cur_rgb, prev_bg_rgb, prev_photo_var, visible_bg_960,
                             prev_pool_valid, tile_size=20, diff_thresh=22.0,
                             frac_thresh=0.45, std_thresh=16.0):
    """Detect tiles whose visible background photometry changes or has high variance."""
    elig = visible_bg_960 & prev_pool_valid
    chg = np.mean(np.abs(cur_rgb.astype('f4') - prev_bg_rgb.astype('f4')), axis=2)
    chg_e = np.where(elig, chg, 0.0).astype('f4')
    var_e = np.where(elig, prev_photo_var.astype('f4'), 0.0).astype('f4')
    cnt = _tile_sum(elig.astype('f4'), tile_size)
    chg_sum = _tile_sum(chg_e, tile_size)
    frac_chg = _tile_sum((elig & (chg > diff_thresh)).astype('f4'), tile_size) / np.maximum(cnt, 1.0)
    mean_chg = chg_sum / np.maximum(cnt, 1.0)
    mean_var = _tile_sum(var_e, tile_size) / np.maximum(cnt, 1.0)
    tile_std = np.sqrt(np.maximum(mean_var, 0.0))
    min_cnt = max(6.0, tile_size * tile_size / 32.0)
    dyn_tiles = (cnt >= min_cnt) & ((frac_chg > frac_thresh) | (mean_chg > diff_thresh * 0.85) |
                                    (tile_std > std_thresh))
    th, tw = dyn_tiles.shape
    dyn_960 = np.repeat(np.repeat(dyn_tiles, tile_size, axis=0), tile_size, axis=1)[:cur_rgb.shape[0], :cur_rgb.shape[1]]
    return dyn_960, dyn_tiles


class BackgroundPool:
    """Real-pixel-only 960x540 background pool, aligned to current frame."""

    def __init__(self, max_pool_age=24, tile_size=20):
        self.max_pool_age = max_pool_age
        self.tile_size = tile_size
        self.reset()

    def reset(self):
        self.bg_rgb = np.zeros((SH, SW, 3), 'u1')
        self.bg_depth = np.zeros((SH, SW), 'f4')
        self.bg_age = np.full((SH, SW), POOL_AGE_INF, 'i4')
        self.bg_photo_var = np.zeros((SH, SW), 'f4')
        self.bg_obs_cnt = np.zeros((SH, SW), 'i4')
        self.has_frame = False

    def update(self, cur_rgb_u8, cur_depth_960, H_cur_to_prev, write_ok_base,
               visible_bg_960, ov_pool_960):
        if self.has_frame:
            M = H_cur_to_prev.astype('f8')
            flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            xx = np.arange(SW, dtype='f4')[None, :]
            yy = np.arange(SH, dtype='f4')[:, None]
            hom_d = M[2, 0] * xx + M[2, 1] * yy + M[2, 2]
            hom_d = np.where(np.abs(hom_d) > 1e-8, hom_d, 1.0)
            px_prev = (M[0, 0] * xx + M[0, 1] * yy + M[0, 2]) / hom_d
            py_prev = (M[1, 0] * xx + M[1, 1] * yy + M[1, 2]) / hom_d
            inb = (px_prev >= 0) & (px_prev <= SW - 1) & (py_prev >= 0) & (py_prev <= SH - 1)

            pack_a = np.empty((SH, SW, 4), 'u1')
            pack_a[..., :3] = self.bg_rgb
            pack_a[..., 3] = np.where(self.bg_obs_cnt > 0, 255, 0).astype('u1')
            pack_a_w = cv.warpPerspective(pack_a, M, (SW, SH),
                                          flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
                                          borderMode=cv.BORDER_CONSTANT)
            prev_rgb = pack_a_w[..., :3]
            prev_obs = inb & (pack_a_w[..., 3] > 250)

            pack_b = np.empty((SH, SW, 4), 'f4')
            pack_b[..., 0] = self.bg_depth
            pack_b[..., 1] = self.bg_photo_var
            pack_b[..., 2] = self.bg_age
            pack_b[..., 3] = self.bg_obs_cnt
            pack_b_w = cv.warpPerspective(pack_b, M, (SW, SH), flags=flags, borderMode=cv.BORDER_CONSTANT)
            prev_depth = pack_b_w[..., 0]
            prev_var = pack_b_w[..., 1]
            prev_age = pack_b_w[..., 2]
            prev_cnt_f = pack_b_w[..., 3]
            prev_obs &= prev_cnt_f > 0.05
            prev_cnt = np.where(prev_obs, np.maximum(prev_cnt_f, 0.0), 0.0).astype('i4')
            prev_age_i = np.where(prev_obs, np.minimum(np.rint(prev_age) + 1.0, POOL_AGE_INF), POOL_AGE_INF).astype('i4')
        else:
            inb = np.ones((SH, SW), bool)
            prev_rgb = np.zeros((SH, SW, 3), 'u1')
            prev_depth = np.zeros((SH, SW), 'f4')
            prev_var = np.zeros((SH, SW), 'f4')
            prev_obs = np.zeros((SH, SW), bool)
            prev_cnt = np.zeros((SH, SW), 'i4')
            prev_age_i = np.full((SH, SW), POOL_AGE_INF, 'i4')

        dyn_mask, dyn_tiles = dynamic_background_guard(
            cur_rgb_u8, prev_rgb, prev_var, visible_bg_960, prev_obs, self.tile_size)

        pool_write_mask = write_ok_base & ~ov_pool_960 & ~dyn_mask
        rgb = prev_rgb.copy()
        depth = prev_depth.astype('f4').copy()
        var = prev_var.astype('f4').copy()
        cnt = prev_cnt.copy()
        age = prev_age_i.copy()

        if pool_write_mask.any():
            diff2 = np.mean((cur_rgb_u8.astype('f4') - prev_rgb.astype('f4')) ** 2, axis=2)
            new_var = np.where(prev_obs, 0.70 * var + 0.30 * diff2, 0.0).astype('f4')
            var[pool_write_mask] = new_var[pool_write_mask]
            rgb[pool_write_mask] = cur_rgb_u8[pool_write_mask]
            depth[pool_write_mask] = cur_depth_960[pool_write_mask]
            age[pool_write_mask] = 0
            cnt[pool_write_mask] = np.where(prev_obs[pool_write_mask],
                                            prev_cnt[pool_write_mask] + 1, 1).astype('i4')
        # Pool cells without valid real history are marked unobserved.
        never = ~prev_obs & ~pool_write_mask
        cnt[never] = 0
        age[never] = POOL_AGE_INF

        borrow_mask = ((cnt > 0) & (age <= self.max_pool_age) & ~dyn_mask & ~ov_pool_960 &
                       (np.sqrt(np.maximum(var, 0.0)) < 22.0))

        self.bg_rgb = rgb
        self.bg_depth = depth
        self.bg_age = age
        self.bg_photo_var = var
        self.bg_obs_cnt = cnt
        self.has_frame = True
        return dict(dynamic_mask=dyn_mask, dynamic_tiles=dyn_tiles,
                    pool_write_mask=pool_write_mask, pool_borrow_mask=borrow_mask,
                    prev_pool_rgb=prev_rgb, prev_pool_valid=prev_obs)


def _directional_l2(rgb_src_f, visible_bg_960, nx, ny, x_idx, y_idx):
    """Same-frame background-side directional extrapolation along -normal (zero NN)."""
    out = np.zeros((len(x_idx), 3), 'f4')
    filled = np.zeros(len(x_idx), bool)
    bg_f = visible_bg_960.astype('f4')
    for t in (6.0, 10.0, 15.0, 21.0, 29.0, 40.0):
        rem = ~filled
        if not rem.any():
            break
        xx = np.clip(x_idx[rem] - t * nx[y_idx[rem], x_idx[rem]], 0.0, SW - 1.001)
        yy = np.clip(y_idx[rem] - t * ny[y_idx[rem], x_idx[rem]], 0.0, SH - 1.001)
        ok = _remap(bg_f, xx, yy, border=cv.BORDER_CONSTANT) > 0.95
        col = _remap(rgb_src_f, xx, yy)[ok]
        target = np.flatnonzero(rem)[ok]
        out[target] = col
        filled[target] = True
    if not filled.all():
        bg_any = visible_bg_960 if visible_bg_960.any() else np.ones((SH, SW), bool)
        ind = distance_transform_edt(~bg_any, return_indices=True, return_distances=False)
        rem_idx = np.flatnonzero(~filled)
        yy = y_idx[rem_idx]
        xx = x_idx[rem_idx]
        ny_i = np.clip(ind[0, yy, xx], 0, SH - 1)
        nx_i = np.clip(ind[1, yy, xx], 0, SW - 1)
        out[rem_idx] = rgb_src_f[ny_i, nx_i]
    return out


def _future_flow_maps(cur_luma536, fut_luma536):
    """Flow from current frame to future frame for L1a sampling at current coords."""
    pair = block_flow_pair(cur_luma536, fut_luma536)
    dx = _resize(pair.fwd[..., 0], SW, SH, cv.INTER_LINEAR)
    dy = _resize(pair.fwd[..., 1], SW, SH, cv.INTER_LINEAR) * (SH / LH)
    mx = np.broadcast_to(np.arange(SW, dtype='f4')[None, :] + dx, (SH, SW)).astype('f4')
    my = np.broadcast_to(np.arange(SH, dtype='f4')[:, None] + dy, (SH, SW)).astype('f4')
    fb = _resize(pair.fb_err, SW, SH, cv.INTER_LINEAR)
    ones = np.ones((SH, SW), 'f4')
    inb = _remap(ones, mx, my, border=cv.BORDER_CONSTANT) > 0.999
    return mx, my, (fb < 2.5) & inb


def compose_future_maps(adj_flows, t, max_k):
    """Compose cached adjacent block flows t->t+1->... for k=1..max_k (cut-bounded by caller)."""
    gy_b, gx_b = np.meshgrid(np.arange(BH, dtype='f4') * 8.0 + 3.5,
                            np.arange(BW, dtype='f4') * 8.0 + 3.5, indexing='ij')
    px = gx_b.copy()
    py = gy_b.copy()
    cx540_b = (gx_b + 0.5) * (SW / LW) - 0.5
    cy540_b = (gy_b + 0.5) * (SH / LH) - 0.5
    out = []
    prev_ok_960 = np.ones((SH, SW), bool)
    for k in range(1, max_k + 1):
        step_f = adj_flows[t + k - 1].fwd
        step_fb = adj_flows[t + k - 1].fb_err
        gx_s = np.clip((px - 3.5) / 8.0, 0.0, BW - 1.001)
        gy_s = np.clip((py - 3.5) / 8.0, 0.0, BH - 1.001)
        step_ok = (_remap(step_fb, gx_s, gy_s, border=cv.BORDER_CONSTANT, border_value=999.0) < 2.5) & \
                  (px >= 3.5) & (px <= LW - 4.5) & (py >= 3.5) & (py <= LH - 4.5)
        vx = _remap(step_f[..., 0], gx_s, gy_s, border=cv.BORDER_REPLICATE)
        vy = _remap(step_f[..., 1], gx_s, gy_s, border=cv.BORDER_REPLICATE)
        px = px + vx
        py = py + vy
        fx540 = (px + 0.5) * (SW / LW) - 0.5
        fy540 = (py + 0.5) * (SH / LH) - 0.5
        dx540 = _resize(fx540 - cx540_b, SW, SH, cv.INTER_LINEAR)
        dy540 = _resize(fy540 - cy540_b, SW, SH, cv.INTER_LINEAR)
        mx = np.broadcast_to(np.arange(SW, dtype='f4')[None, :] + dx540, (SH, SW)).astype('f4')
        my = np.broadcast_to(np.arange(SH, dtype='f4')[:, None] + dy540, (SH, SW)).astype('f4')
        ok = (_resize(step_ok.astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.99) & prev_ok_960
        prev_ok_960 = ok
        ones = np.ones((SH, SW), 'f4')
        inb = _remap(ones, mx, my, border=cv.BORDER_CONSTANT) > 0.999
        out.append((mx, my, ok & inb))
    return out


def decontaminate_fg(rgb_src_f, d_pre_960, band_conf_960, d_fg_960, d_bg_960,
                     nx_prop_960, ny_prop_960, bg_filled, bg_fill_conf, ov960):
    """Stage 4: 2D depth-normal sparse FG color decontamination (active band only)."""
    active = band_conf_960 > 0
    d_sm = cv.GaussianBlur(d_pre_960, (5, 5), 1.0)
    gx = cv.Sobel(d_sm, cv.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv.Sobel(d_sm, cv.CV_32F, 0, 1, ksize=3) / 8.0
    gn = np.hypot(gx, gy).astype('f4')
    bnorm = np.hypot(nx_prop_960, ny_prop_960) + 1e-6
    bx, by = nx_prop_960 / bnorm, ny_prop_960 / bnorm
    sgn = np.where(gx * bx + gy * by < 0.0, -1.0, 1.0).astype('f4')
    ox, oy = sgn * gx / (gn + 1e-6), sgn * gy / (gn + 1e-6)
    w_own = smoothstep(0.001, 0.006, gn)
    nx = w_own * ox + (1.0 - w_own) * bx
    ny = w_own * oy + (1.0 - w_own) * by
    nn = np.hypot(nx, ny) + 1e-6
    nx, ny = (nx / nn).astype('f4'), (ny / nn).astype('f4')
    normal = np.stack([nx, ny], axis=-1).astype('f4')

    alpha_full = np.zeros((SH, SW), 'f4')
    premul_full = np.zeros((SH, SW, 3), 'f4')
    fg_full = rgb_src_f.copy()
    f_ref_full = np.zeros((SH, SW, 3), 'f4')
    b_ref_full = np.zeros((SH, SW, 3), 'f4')
    sep_full = np.zeros((SH, SW), 'f4')
    line_full = np.zeros((SH, SW), 'f4')
    q_full = np.zeros((SH, SW), 'f4')

    ys_a, xs_a = np.nonzero(active)
    if len(xs_a):
        nx_a, ny_a = nx[ys_a, xs_a], ny[ys_a, xs_a]
        sx = xs_a.astype('f4')
        sy = ys_a.astype('f4')
        f_acc = np.zeros((len(xs_a), 3), 'f4')
        b_acc = np.zeros((len(xs_a), 3), 'f4')
        f_w = np.zeros(len(xs_a), 'f4')
        b_w = np.zeros(len(xs_a), 'f4')
        ov_f = ov960.astype('f4')
        for t in (10.0, 15.0, 20.0):
            mx_f = np.clip(sx + t * nx_a, 0.0, SW - 1.001)
            my_f = np.clip(sy + t * ny_a, 0.0, SH - 1.001)
            wf = 1.0 - _remap(ov_f, mx_f, my_f, border=cv.BORDER_CONSTANT, border_value=1.0)
            mx_b = np.clip(sx - t * nx_a, 0.0, SW - 1.001)
            my_b = np.clip(sy - t * ny_a, 0.0, SH - 1.001)
            wb = 1.0 - _remap(ov_f, mx_b, my_b, border=cv.BORDER_CONSTANT, border_value=1.0)
            f_acc += _remap(rgb_src_f, mx_f, my_f) * wf[:, None]
            b_acc += _remap(rgb_src_f, mx_b, my_b) * wb[:, None]
            f_w += wf
            b_w += wb
        f_ref = f_acc / np.maximum(f_w, 1e-4)[:, None]
        b_anchor = b_acc / np.maximum(b_w, 1e-4)[:, None]
        wb_mix = (0.6 * bg_fill_conf[ys_a, xs_a])[:, None]
        b_ref = (1.0 - wb_mix) * b_anchor + wb_mix * bg_filled[ys_a, xs_a]

        v = f_ref - b_ref
        v2 = np.sum(v * v, axis=1) + 1.0
        diff = rgb_src_f[ys_a, xs_a] - b_ref
        dot = np.sum(diff * v, axis=1)
        alpha_proj = dot / v2
        perp2 = np.maximum(np.sum(diff * diff, axis=1) - dot * dot / v2, 0.0)
        rel_res = np.sqrt(perp2 / v2)
        sep_conf = smoothstep(10.0, 28.0, np.sqrt(v2))
        line_conf = 1.0 - smoothstep(0.08, 0.25, rel_res)

        alpha_col = np.clip(alpha_proj, 0.0, 1.0)
        dfg_a, dbg_a = d_fg_960[ys_a, xs_a], d_bg_960[ys_a, xs_a]
        alpha_geo = np.clip((d_pre_960[ys_a, xs_a] - dbg_a) / np.maximum(dfg_a - dbg_a, 1e-3), 0.0, 1.0)
        core_mask = smoothstep(0.75, 0.95, alpha_geo)
        w_col = sep_conf * line_conf * (1.0 - core_mask)
        alpha = np.clip(w_col * alpha_col + (1.0 - w_col) * alpha_geo, 0.0, 1.0)
        pure_fg = d_pre_960[ys_a, xs_a] >= dfg_a - 0.018
        pure_bg = d_pre_960[ys_a, xs_a] <= dbg_a + 0.018
        alpha = np.where(pure_fg, 1.0, np.where(pure_bg, 0.0, alpha)).astype('f4')

        f_unmix = (rgb_src_f[ys_a, xs_a] - (1.0 - alpha)[:, None] * b_ref) / np.maximum(alpha, 0.25)[:, None]
        inv_gate = smoothstep(0.15, 0.65, alpha) * sep_conf * line_conf
        fg_est = np.clip(inv_gate[:, None] * f_unmix + (1.0 - inv_gate)[:, None] * f_ref, 0.0, 255.0)
        fg_clean = np.clip(sep_conf[:, None] * fg_est + (1.0 - sep_conf)[:, None] * rgb_src_f[ys_a, xs_a],
                           0.0, 255.0).astype('f4')
        alpha_full[ys_a, xs_a] = alpha
        premul_full[ys_a, xs_a] = fg_clean * alpha[:, None]
        fg_full[ys_a, xs_a] = fg_clean
        f_ref_full[ys_a, xs_a] = f_ref
        b_ref_full[ys_a, xs_a] = b_ref
        sep_full[ys_a, xs_a] = sep_conf
        line_full[ys_a, xs_a] = line_conf
        q_full[ys_a, xs_a] = w_col

    tile = 20
    stat_mask = (active & ~ov960).astype('f4')
    cnt = _tile_sum(stat_mask, tile)
    q_mean = _tile_sum(q_full, tile) / np.maximum(cnt, 1.0)
    low_tiles = (cnt >= 12.0) & (q_mean < 0.12)
    low_conf_960 = np.repeat(np.repeat(low_tiles, tile, axis=0), tile, axis=1)[:SH, :SW]

    return dict(fg_clean_premul=premul_full, alpha=alpha_full, fg_clean=fg_full,
                f_ref=f_ref_full, b_ref=b_ref_full, sep_conf=sep_full,
                line_conf=line_full, normal=normal, low_conf_960=low_conf_960)


def _bg_texel_at_points(d_bg_e, disp_bg_e, xs_px, ys_px, w_out, h_out):
    """Integer source texel indices of BG_filled for given eye pixel positions."""
    jx = xs_px.astype('f4')
    jy = ys_px.astype('f4')
    xe = jx.copy()
    for _ in range(4):
        d_at = _remap(disp_bg_e, np.clip(xe, -2.0, w_out + 2.0), jy)
        xe = jx - d_at
    u_idx = np.clip(np.rint((xe + 0.5) * (SW / w_out) - 0.5).astype('i4'), 0, SW - 1)
    v_idx = np.clip(np.rint((jy + 0.5) * (SH / h_out) - 0.5).astype('i4'), 0, SH - 1)
    return u_idx, v_idx


def _project_eye(eye, rgb, d_base, d_bg_960, d_fg_960, fg_clean_premul, alpha_src,
                 band_conf_960, bg_filled, conv_base, shift, active_960):
    h_out, w_out = rgb.shape[:2]
    base_u8, _, _ = stereo2d(rgb, d_base, conv_base, shift, eye)

    active_gate = _resize(active_960.astype('u1'), w_out, h_out, cv.INTER_NEAREST) > 0
    w_src_e = _resize(band_conf_960, w_out, h_out, cv.INTER_LINEAR) * active_gate
    active_e = (w_src_e > 0) & active_gate
    d_fg_e = _resize(d_fg_960, w_out, h_out, cv.INTER_LINEAR)
    d_bg_e = _resize(d_bg_960, w_out, h_out, cv.INTER_LINEAR)

    n = h_out * w_out
    premul_e = _resize(fg_clean_premul, w_out, h_out, cv.INTER_LINEAR)
    alpha_e = _resize(alpha_src, w_out, h_out, cv.INTER_LINEAR)

    # 1) Project foreground layer ONLY for active pixels carrying foreground (alpha > 0.02)
    fg_flat = np.flatnonzero((active_e & (alpha_e > 0.02)).ravel())
    cov_w = np.zeros(n, 'f4')
    w_fg_num = np.zeros(n, 'f4')
    cov_a = np.zeros(n, 'f4')
    sum_pre = np.zeros((n, 3), 'f4')

    if len(fg_flat):
        ys_a = (fg_flat // w_out).astype('i4')
        xs_a = (fg_flat % w_out).astype('i4')
        u_f = xs_a.astype('f4')
        d_fg_u = d_fg_e[ys_a, xs_a]
        disp_u = _proj_disp_px(disp_remap(d_fg_u), w_out, shift, conv_base, eye)
        lo = u_f + disp_u
        j0 = np.floor(lo).astype('i4')
        frac = np.clip(lo - j0, 0.0, 1.0).astype('f4')
        w0 = 1.0 - frac
        w1 = frac
        m0 = (j0 >= 0) & (j0 < w_out)
        m1 = (j0 + 1 >= 0) & (j0 + 1 < w_out)
        i0 = np.where(m0, ys_a * w_out + np.clip(j0, 0, w_out - 1), n).astype('i4')
        i1 = np.where(m1, ys_a * w_out + np.clip(j0 + 1, 0, w_out - 1), n).astype('i4')
        z_front = np.full(n + 1, -1.0, 'f4')
        np.maximum.at(z_front, i0, d_fg_u)
        np.maximum.at(z_front, i1, d_fg_u)
        nw0 = np.where(m0, w0 * np.exp(-np.maximum(z_front[i0] - d_fg_u, 0.0) / 0.04), 0.0).astype('f4')
        nw1 = np.where(m1, w1 * np.exp(-np.maximum(z_front[i1] - d_fg_u, 0.0) / 0.04), 0.0).astype('f4')
        a_u = alpha_e[ys_a, xs_a]
        b_u = w_src_e[ys_a, xs_a]
        cov_w = (np.bincount(i0, weights=nw0, minlength=n + 1) +
                 np.bincount(i1, weights=nw1, minlength=n + 1))[:n].astype('f4')
        w_fg_num = (np.bincount(i0, weights=nw0 * b_u, minlength=n + 1) +
                    np.bincount(i1, weights=nw1 * b_u, minlength=n + 1))[:n].astype('f4')
        cov_a = (np.bincount(i0, weights=nw0 * a_u, minlength=n + 1) +
                 np.bincount(i1, weights=nw1 * a_u, minlength=n + 1))[:n].astype('f4')
        p_u = premul_e[ys_a, xs_a]
        for c in range(3):
            sum_pre[:, c] = (np.bincount(i0, weights=nw0 * p_u[:, c], minlength=n + 1) +
                             np.bincount(i1, weights=nw1 * p_u[:, c], minlength=n + 1))[:n]

    # 2) Project background band envelope at d_bg so disoccluded pixels also receive unified BG_filled
    bg_flat = np.flatnonzero(active_e.ravel())
    cov_bg = np.zeros(n, 'f4')
    w_bg_num = np.zeros(n, 'f4')
    if len(bg_flat):
        ys_b = (bg_flat // w_out).astype('i4')
        xs_b = (bg_flat % w_out).astype('i4')
        u_b = xs_b.astype('f4')
        d_bg_u = d_bg_e[ys_b, xs_b]
        disp_bg_u = _proj_disp_px(disp_remap(d_bg_u), w_out, shift, conv_base, eye)
        lo_b = u_b + disp_bg_u
        jb0 = np.floor(lo_b).astype('i4')
        fb = np.clip(lo_b - jb0, 0.0, 1.0).astype('f4')
        mb0 = (jb0 >= 0) & (jb0 < w_out)
        mb1 = (jb0 + 1 >= 0) & (jb0 + 1 < w_out)
        ib0 = np.where(mb0, ys_b * w_out + np.clip(jb0, 0, w_out - 1), n).astype('i4')
        ib1 = np.where(mb1, ys_b * w_out + np.clip(jb0 + 1, 0, w_out - 1), n).astype('i4')
        wb0 = np.where(mb0, 1.0 - fb, 0.0).astype('f4')
        wb1 = np.where(mb1, fb, 0.0).astype('f4')
        bb_u = w_src_e[ys_b, xs_b]
        cov_bg = (np.bincount(ib0, weights=wb0, minlength=n + 1) +
                  np.bincount(ib1, weights=wb1, minlength=n + 1))[:n].astype('f4')
        w_bg_num = (np.bincount(ib0, weights=wb0 * bb_u, minlength=n + 1) +
                    np.bincount(ib1, weights=wb1 * bb_u, minlength=n + 1))[:n].astype('f4')

    cov_w = cov_w.reshape(h_out, w_out)
    w_fg_num = w_fg_num.reshape(h_out, w_out)
    cov_a = cov_a.reshape(h_out, w_out)
    sum_pre = sum_pre.reshape(h_out, w_out, 3)
    cov_bg = cov_bg.reshape(h_out, w_out)
    w_bg_num = w_bg_num.reshape(h_out, w_out)

    fill_cov = np.clip(cov_w, 0.0, 1.0)
    fill_cov[cov_w < 0.05] = 0.0
    bg_cov = np.clip(cov_bg, 0.0, 1.0)
    bg_cov[cov_bg < 0.05] = 0.0

    w_fg = np.where(cov_w > 1e-4, np.clip((w_fg_num / np.maximum(cov_w, 1e-6)) * fill_cov, 0.0, 1.0), 0.0)
    w_bg = np.where(cov_bg > 1e-4, np.clip((w_bg_num / np.maximum(cov_bg, 1e-6)) * bg_cov, 0.0, 1.0), 0.0)
    w_ldi = np.maximum(w_fg, w_bg)
    active_proj = (cov_w > 1e-4) | (cov_bg > 1e-4)
    dil_r = max(1, int(round(2.0 * w_out / SW)))
    dilated_band = _dilate(active_proj, dil_r)
    w_ldi[~dilated_band] = 0.0
    mod_mask = dilated_band & (w_ldi > 1e-4)

    out_u8 = base_u8.copy()
    u_idx = np.zeros((h_out, w_out), 'i4')
    v_idx = np.zeros((h_out, w_out), 'i4')
    bg_shared = np.zeros((h_out, w_out, 3), 'f4')
    alpha_eff_full = np.zeros((h_out, w_out), 'f4')
    fg_pre_full = np.zeros((h_out, w_out, 3), 'f4')
    if mod_mask.any():
        ys_m, xs_m = np.nonzero(mod_mask)
        cw_m = cov_w[ys_m, xs_m]
        fc_m = fill_cov[ys_m, xs_m]
        alpha_avg_m = np.where(cw_m > 1e-4, np.clip(cov_a[ys_m, xs_m] / np.maximum(cw_m, 1e-6), 0.0, 1.0), 0.0)
        alpha_m = (alpha_avg_m * fc_m).astype('f4')
        fg_pre_m = np.where(
            (cov_a[ys_m, xs_m] > 1e-5)[:, None],
            np.clip(sum_pre[ys_m, xs_m] / np.maximum(cov_a[ys_m, xs_m], 1e-6)[:, None], 0.0, 255.0) * alpha_m[:, None],
            0.0,
        ).astype('f4')
        disp_bg_e = _proj_disp_px(disp_remap(d_bg_e), w_out, shift, conv_base, eye)
        u_m, v_m = _bg_texel_at_points(d_bg_e, disp_bg_e, xs_m, ys_m, w_out, h_out)
        bg_m = bg_filled[v_m, u_m]
        layer_m = fg_pre_m + (1.0 - alpha_m)[:, None] * bg_m
        w_m = w_ldi[ys_m, xs_m]
        blended = np.clip(layer_m * w_m[:, None] + (1.0 - w_m)[:, None] * base_u8[ys_m, xs_m].astype('f4'),
                          0.0, 255.0)
        out_u8[ys_m, xs_m] = np.floor(blended + 0.5).astype('u1')
        u_idx[ys_m, xs_m] = u_m
        v_idx[ys_m, xs_m] = v_m
        bg_shared[ys_m, xs_m] = bg_m
        alpha_eff_full[ys_m, xs_m] = alpha_m
        fg_pre_full[ys_m, xs_m] = fg_pre_m
    return dict(out=out_u8, base=base_u8, dilated_band=dilated_band, w_ldi=w_ldi.astype('f4'),
                alpha_eff=alpha_eff_full, active_proj=active_proj, bg_shared=bg_shared,
                bg_u=u_idx, bg_v=v_idx, fg_pre=fg_pre_full)


def _bg_drag_metric(src_gray, out_gray, ring_eye, d_bg_960, eye, shift, conv_base, max_pts=360):
    h_out, w_out = out_gray.shape
    ys = np.arange(0, h_out, max(4, h_out // 90))
    xs = np.arange(0, w_out, max(4, w_out // 150))
    gy, gx = np.meshgrid(ys, xs, indexing='ij')
    sel = ring_eye[gy, gx]
    if int(sel.sum()) < 8:
        return 0.0
    px = gx[sel].astype('f4')
    py = gy[sel].astype('f4')
    if len(px) > max_pts:
        stride = int(math.ceil(len(px) / max_pts))
        px, py = px[::stride], py[::stride]
    pts = np.stack([px, py], axis=1).astype('f4').reshape(-1, 1, 2)
    d_bg_e = _resize(d_bg_960, w_out, h_out, cv.INTER_LINEAR)
    s_eye = -shift if eye == 0 else shift
    bg_dx_map = _proj_disp_px(disp_remap(d_bg_e), w_out, shift, conv_base, eye)
    bg_dx = _remap(bg_dx_map, px, py)
    target = np.stack([px + bg_dx, py], axis=1).astype('f4')
    init = target.reshape(-1, 1, 2).copy()
    q, status, _ = cv.calcOpticalFlowPyrLK(
        src_gray, out_gray, pts, init, winSize=(13, 13), maxLevel=2,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.05),
        flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    ok = status.ravel() > 0
    if not ok.any():
        return 0.0
    drift = np.linalg.norm(q.reshape(-1, 2)[ok] - target[ok], axis=1)
    return float(np.mean(drift))


def _ncc_positions(gray, y_rows, xc, thw, search):
    """Vectorized 1D NCC template match along rows around xc; returns (pos, score)."""
    h, w = gray.shape
    L = 2 * thw + 1
    offs = np.arange(-thw, thw + 1, dtype='i4')
    shifts = np.arange(-search, search + 1, dtype='i4')
    tcols = np.clip(xc[:, None] + offs[None, :], 0, w - 1)
    tmpl = gray[y_rows[:, None], tcols].astype('f4')
    tmpl = tmpl - tmpl.mean(axis=1, keepdims=True)
    tnorm = np.sqrt(np.sum(tmpl * tmpl, axis=1, keepdims=True)) + 1e-3
    tnorm_v = (tmpl / tnorm)

    cols = np.clip(xc[:, None, None] + shifts[None, :, None] + offs[None, None, :], 0, w - 1)
    win = gray[y_rows[:, None, None], cols].astype('f4')
    win = win - win.mean(axis=2, keepdims=True)
    wnorm = np.sqrt(np.sum(win * win, axis=2)) + 1e-3
    ncc = np.sum(win * tnorm_v[:, None, :], axis=2) / wnorm
    best = np.argmax(ncc, axis=1)
    n_idx = np.arange(len(xc))
    score = ncc[n_idx, best]
    sub = np.zeros(len(xc), 'f4')
    valid = (best > 0) & (best < ncc.shape[1] - 1)
    b1 = np.clip(best - 1, 0, ncc.shape[1] - 1)
    b2 = np.clip(best + 1, 0, ncc.shape[1] - 1)
    y0, y1, y2 = ncc[n_idx, b1], ncc[n_idx, best], ncc[n_idx, b2]
    denom = np.maximum(y0 - 2 * y1 + y2, 1e-6)
    sub = np.where(valid, np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5), 0.0)
    pos = xc.astype('f4') + shifts[best].astype('f4') + sub
    return pos, score


def _contour_jump_pair(src_gray, gray_l, gray_r, base_l, base_r, band518, w_out, h_out, prev_store):
    ys, xs = np.nonzero(band518)
    if len(ys) < 4:
        return 0.0, 0.0, ([], [])
    take = np.linspace(0, len(ys) - 1, min(64, len(ys))).astype('i4')
    ys_s, xs_s = ys[take], xs[take]
    y_rows = np.clip(np.round((ys_s + 0.5) * h_out / DH - 0.5).astype('i4'), 1, h_out - 2)
    thw = max(3, int(round(4.0 * w_out / 960.0)))
    search = max(10, int(round(28.0 * w_out / 960.0)))
    xc = np.clip(np.round((xs_s + 0.5) * w_out / DW - 0.5).astype('i4'), thw + search + 2,
                 w_out - thw - search - 3)
    ok_x = (np.abs(xc - np.round((xs_s + 0.5) * w_out / DW - 0.5)) < 2)
    if int(ok_x.sum()) < 4:
        return 0.0, 0.0, ([], [])

    def measure(gl, gr):
        xl, sl = _ncc_positions(gl, y_rows[ok_x], xc[ok_x], thw, search)
        xr, sr = _ncc_positions(gr, y_rows[ok_x], xc[ok_x], thw, search)
        keep = (sl > 0.35) & (sr > 0.35)
        return [(int(y), float(a - b), float(a)) for y, a, b, k in
                zip(y_rows[ok_x], xl, xr, keep) if k]

    cur_sldi = measure(gray_l, gray_r)
    cur_base = measure(base_l, base_r)

    def jump(cur, prev):
        vals = []
        prev_y = np.array([p[0] for p in prev], dtype='i4') if prev else np.empty(0, 'i4')
        for y, d, xl in cur:
            if not len(prev_y):
                continue
            cand = np.flatnonzero(np.abs(prev_y - y) <= 1)
            if not len(cand):
                continue
            best_dx, best_pd = 1e9, None
            for k in cand:
                py, pd, pxl = prev[k]
                dx = abs(pxl - xl)
                if dx < best_dx:
                    best_dx, best_pd = dx, pd
            if best_pd is not None and best_dx <= max(10.0, w_out / 120.0):
                vals.append(abs(d - best_pd))
        return float(np.mean(vals)) if vals else 0.0

    prev_sldi, prev_base = prev_store if prev_store is not None else ([], [])
    return jump(cur_base, prev_base), jump(cur_sldi, prev_sldi), (cur_sldi, cur_base)


def _mean_metric_dicts(dicts):
    keys = list(dicts[0].keys()) if dicts else []
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if isinstance(d[k], (int, float))]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def _resolve_mask(overlay_masks, i):
    if overlay_masks is None:
        return None
    if isinstance(overlay_masks, np.ndarray):
        return overlay_masks
    return overlay_masks[i]


class SLDI:
    """Stateful causal two-layer LDI renderer with optional bounded VOD lookahead."""

    def __init__(self, lookahead_k=0, scale=1.0, strength=2, baseline=10000,
                 max_pool_age=24, tile_size=20):
        self.lookahead_k = int(max(0, lookahead_k))
        self.scale = float(scale)
        self.strength = int(strength)
        self.baseline = int(baseline)
        self.shift = eye_shift(strength, baseline)
        self.frontend = Frontend(self.shift)
        self.pool = BackgroundPool(max_pool_age=max_pool_age, tile_size=tile_size)
        self._reset_temporal()

    def _reset_temporal(self):
        self.prev_band = None
        self.prev_gray536 = None
        self.prev_thumb = None
        self.prev_src_static = None
        self.prev_rgb_eye = None
        self.prev_out_l = self.prev_out_r = None
        self.prev_base_l = self.prev_base_r = None
        self.prev_contours = None

    def reset(self):
        self.frontend.reset()
        self.pool.reset()
        self._reset_temporal()

    @staticmethod
    def _is_luma_cut(gray536, prev_thumb):
        thumb = cv.resize(gray536, (64, 36), interpolation=cv.INTER_AREA).astype('f4')
        if prev_thumb is None:
            return False, thumb
        mad = float(np.mean(np.abs(thumb - prev_thumb)))
        h1 = np.histogram(thumb, bins=32, range=(0, 256))[0].astype('f4')
        h2 = np.histogram(prev_thumb, bins=32, range=(0, 256))[0].astype('f4')
        h1 /= max(h1.sum(), 1.0)
        h2 /= max(h2.sum(), 1.0)
        inter = float(np.minimum(h1, h2).sum())
        return (mad > 32.0 or inter < 0.45), thumb

    def step(self, rgb, depth, overlay_mask=None, scene_cut=None, future=None):
        """Render one frame causally; ``future`` is optional list of (rgb, depth, mask)."""
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype('u1')
        gray536 = _luma536(rgb)
        thumb = cv.resize(gray536, (64, 36), interpolation=cv.INTER_AREA).astype('f4')
        if scene_cut is None:
            scene_cut, _ = self._is_luma_cut(gray536, self.prev_thumb)
        scene_cut = bool(scene_cut)
        dummy = MotionPair(np.zeros((BH, BW, 2), 'f4'), np.zeros((BH, BW, 2), 'f4'),
                           np.zeros((BH, BW), 'f4'), False)
        if self.prev_gray536 is not None and not scene_cut:
            motion_pair = block_flow_pair(self.prev_gray536, gray536)
        else:
            motion_pair = dummy

        fut_list = []
        fut_maps = []
        if self.lookahead_k > 0 and future and not scene_cut:
            cur_thumb = thumb
            prev_t = cur_thumb
            for item in future[:self.lookahead_k]:
                frgb, fdepth, fmask = item[0], item[1], item[2] if len(item) > 2 else None
                fgray = _luma536(frgb)
                is_cut, fthumb = self._is_luma_cut(fgray, prev_t)
                if is_cut:
                    break
                fut_list.append((frgb, fdepth, fmask, fgray))
                prev_t = fthumb
            if fut_list:
                fut_maps = [_future_flow_maps(gray536, it[3]) for it in fut_list]
        return self._step_core(rgb, depth, overlay_mask, scene_cut, gray536, motion_pair,
                               fut_list, fut_maps, thumb)

    def run_sequence(self, frames, depths, overlay_masks=None, scene_cuts=None,
                     keep_images=False):
        n = len(frames)
        if n == 0:
            return dict(audits=[], mean={}, results=[] if keep_images else None, seconds=0.0,
                        lookahead_k=self.lookahead_k)
        lumas = [_luma536(f) for f in frames]
        if scene_cuts is None:
            cuts = [False] * n
            prev_t = None
            for t in range(n):
                thumb = cv.resize(lumas[t], (64, 36), interpolation=cv.INTER_AREA).astype('f4')
                is_cut, prev_t = self._is_luma_cut(lumas[t], prev_t)
                cuts[t] = bool(is_cut) if t > 0 else False
        else:
            cuts = [bool(c) for c in scene_cuts]
            if cuts:
                cuts[0] = False

        dummy = MotionPair(np.zeros((BH, BW, 2), 'f4'), np.zeros((BH, BW, 2), 'f4'),
                           np.zeros((BH, BW), 'f4'), False)
        adj_flows = []
        for t in range(n - 1):
            if cuts[t + 1]:
                adj_flows.append(dummy)
            else:
                adj_flows.append(block_flow_pair(lumas[t], lumas[t + 1]))

        audits, results = [], []
        t_start = time.time()
        for t in range(n):
            cut = cuts[t]
            motion_pair = adj_flows[t - 1] if (t > 0 and not cut) else dummy
            fut_list, fut_maps = [], []
            if self.lookahead_k > 0:
                max_j = min(n - 1, t + self.lookahead_k)
                prev_t = cv.resize(lumas[t], (64, 36), interpolation=cv.INTER_AREA).astype('f4')
                for j in range(t + 1, max_j + 1):
                    if cuts[j]:
                        break
                    fgray = lumas[j]
                    is_cut, fthumb = self._is_luma_cut(fgray, prev_t)
                    if is_cut:
                        break
                    fut_list.append((frames[j], depths[j], _resolve_mask(overlay_masks, j), fgray))
                    prev_t = fthumb
                if fut_list:
                    fut_maps = compose_future_maps(adj_flows, t, len(fut_list))
            thumb = cv.resize(lumas[t], (64, 36), interpolation=cv.INTER_AREA).astype('f4')
            res = self._step_core(frames[t], depths[t], _resolve_mask(overlay_masks, t),
                                  cut, lumas[t], motion_pair, fut_list, fut_maps, thumb)
            audits.append(res['audit'])
            if keep_images:
                results.append(res)
        elapsed = time.time() - t_start
        return dict(audits=audits, mean=_mean_metric_dicts(audits),
                    results=results if keep_images else None,
                    seconds=float(elapsed), lookahead_k=self.lookahead_k)

    def _step_core(self, rgb, depth, overlay_mask, scene_cut, gray536, motion_pair,
                   fut_list, fut_maps, thumb):
        h_out, w_out = rgb.shape[:2]
        ov518 = (np.asarray(overlay_mask) >= 128) if overlay_mask is not None else np.zeros((DH, DW), bool)
        if ov518.shape != (DH, DW):
            ov518 = _resize(np.asarray(overlay_mask, 'u1'), DW, DH, cv.INTER_NEAREST) >= 128
        if scene_cut:
            self.pool.reset()
            self.prev_band = None

        d_pre, d_base, conv_base, norm_anchor = self.frontend.process(depth, ov518, scene_cut)

        # ---- Stage 2: source-space narrow band + geometry-only tracking ----
        band = decompose_band(d_pre, ov518, flow_pair=motion_pair,
                              prev_geom=self.prev_band, scene_cut=scene_cut)
        self.prev_band = {k: band[k].copy() for k in ('d_fg', 'd_bg', 'band_conf')}

        # ---- Stage 3: long-window real background pool + three-tier fill ----
        rgb_src = _resize(rgb, SW, SH, cv.INTER_AREA)
        rgb_src_f = rgb_src.astype('f4')
        d_pre_960 = _resize(d_pre, SW, SH, cv.INTER_LINEAR)
        d_bg_960 = _resize(band['d_bg'], SW, SH, cv.INTER_LINEAR)
        d_fg_960 = _resize(band['d_fg'], SW, SH, cv.INTER_LINEAR)
        ov960 = _resize(ov518.astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.05
        ov_pool_960 = _resize(_dilate(ov518, 3).astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.02

        vis_bg_518 = source_visible_bg_mask(d_pre, ov518)
        band_zone_excl_518 = _dilate(band['band_zone'], 2)
        clean_for_reg_518 = vis_bg_518 & ~band_zone_excl_518 & ~_dilate(ov518, 2)
        H_reg, reg_model, reg_errors, reg_bg_blocks, blk_resid = estimate_registration(
            motion_pair, clean_for_reg_518, ov518)
        res_flow_960 = _resize(blk_resid, SW, SH, cv.INTER_LINEAR)
        visible_bg_960 = (_resize(vis_bg_518.astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.65) & ~ov960
        grad_960 = _resize(band['grad'], SW, SH, cv.INTER_LINEAR)
        write_ok_base = (visible_bg_960 &
                         (_resize((~band_zone_excl_518).astype('f4'), SW, SH) > 0.95) &
                         (res_flow_960 < 3.0) & (grad_960 < 0.025))

        pool_info = self.pool.update(rgb_src, d_pre_960, H_reg, write_ok_base,
                                     visible_bg_960, ov_pool_960)
        dyn_mask = pool_info['dynamic_mask']

        active518 = band['band_conf'] > 0
        gate960 = _resize(active518.astype('u1'), SW, SH, cv.INTER_NEAREST) > 0
        band_conf_960_pre = _resize(band['band_conf'], SW, SH, cv.INTER_LINEAR) * gate960
        bg_hidden = (band_conf_960_pre > 0) & ~visible_bg_960

        bg_filled = rgb_src_f.copy()
        bg_tier = np.full((SH, SW), TIER_NONE, 'u1')
        bg_src_offset = np.zeros((SH, SW), 'i2')
        bg_fill_conf = np.full((SH, SW), 1.0, 'f4')

        pending = bg_hidden.copy()
        if self.lookahead_k > 0 and fut_list and fut_maps:
            cur_thumb = thumb
            for k, item in enumerate(fut_list[:self.lookahead_k], start=1):
                if not pending.any():
                    break
                frgb, fdepth, fmask = item[0], item[1], item[2]
                fgray = item[3]
                fthumb = cv.resize(fgray, (64, 36), interpolation=cv.INTER_AREA).astype('f4')
                h1 = np.histogram(cur_thumb, bins=32, range=(0, 256))[0].astype('f4')
                h2 = np.histogram(fthumb, bins=32, range=(0, 256))[0].astype('f4')
                mad = float(np.mean(np.abs(cur_thumb - fthumb)))
                inter = float(np.minimum(h1 / max(h1.sum(), 1), h2 / max(h2.sum(), 1)).sum())
                if mad > 32.0 or inter < 0.45:
                    break  # strictly stop lookahead at scene cuts
                mx, my, ok_path = fut_maps[k - 1]
                f_ov518 = (np.asarray(fmask) >= 128) if fmask is not None else np.zeros((DH, DW), bool)
                f_ov960 = _resize(f_ov518.astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.01
                d_pre_f = _stateless_d_pre(fdepth, f_ov518)
                vis_bg_f518 = source_visible_bg_mask(d_pre_f, f_ov518) & ~_dilate(f_ov518, 2)
                vis_bg_f960 = _resize(vis_bg_f518.astype('f4'), SW, SH, cv.INTER_LINEAR) > 0.90
                d_pre_f960 = _resize(d_pre_f, SW, SH, cv.INTER_LINEAR)
                rgb_f960 = _resize(frgb if frgb.dtype == np.uint8 else frgb.astype('u1'),
                                   SW, SH, cv.INTER_AREA)

                cand_rgb = _remap(rgb_f960, mx, my, interp=cv.INTER_NEAREST, border=cv.BORDER_CONSTANT)
                cand_bg_ok = _remap(vis_bg_f960.astype('f4'), mx, my,
                                   interp=cv.INTER_NEAREST, border=cv.BORDER_CONSTANT) > 0.5
                cand_ov = _remap(f_ov960.astype('f4'), mx, my, interp=cv.INTER_NEAREST,
                                 border=cv.BORDER_CONSTANT, border_value=1.0) < 0.5
                cand_d = _remap(d_pre_f960, mx, my, interp=cv.INTER_NEAREST, border=cv.BORDER_CONSTANT)
                l1a_ok = (pending & ok_path & cand_bg_ok & cand_ov & ~dyn_mask &
                          (np.abs(cand_d - d_bg_960) < 0.16))
                if l1a_ok.any():
                    bg_filled[l1a_ok] = cand_rgb[l1a_ok]
                    bg_tier[l1a_ok] = TIER_L1A
                    bg_src_offset[l1a_ok] = int(k)
                    bg_fill_conf[l1a_ok] = 0.92
                    pending[l1a_ok] = False

        l1b_ok = (pending & pool_info['pool_borrow_mask'] &
                  (np.abs(self.pool.bg_depth - d_bg_960) < 0.17))
        if l1b_ok.any():
            ages = self.pool.bg_age[l1b_ok].astype('f4')
            bg_filled[l1b_ok] = self.pool.bg_rgb[l1b_ok].astype('f4')
            bg_tier[l1b_ok] = TIER_L1B
            bg_src_offset[l1b_ok] = -np.maximum(self.pool.bg_age[l1b_ok], 1).astype('i2')
            bg_fill_conf[l1b_ok] = 0.85 * np.exp(-ages / 25.0)
            pending[l1b_ok] = False

        if pending.any():
            ys_p, xs_p = np.nonzero(pending)
            l2_cols = _directional_l2(rgb_src_f, visible_bg_960 & ~ov960,
                                      nx=_resize(band['nx'], SW, SH),
                                      ny=_resize(band['ny'], SW, SH), x_idx=xs_p, y_idx=ys_p)
            bg_filled[ys_p, xs_p] = l2_cols
            bg_tier[ys_p, xs_p] = TIER_L2
            bg_src_offset[ys_p, xs_p] = 0
            bg_fill_conf[ys_p, xs_p] = 0.45

        # ---- Stage 4: 2D-normal FG color decontamination ----
        nx_band960 = _resize(band['nx'], SW, SH, cv.INTER_LINEAR)
        ny_band960 = _resize(band['ny'], SW, SH, cv.INTER_LINEAR)
        dec = decontaminate_fg(rgb_src_f, d_pre_960, band_conf_960_pre, d_fg_960, d_bg_960,
                               nx_band960, ny_band960, bg_filled, bg_fill_conf, ov960)

        low518 = _resize(dec['low_conf_960'].astype('f4'), DW, DH, cv.INTER_LINEAR) > 0.25
        final_conf_518 = band['band_conf'].copy()
        final_conf_518[low518 | band['conflict_mask'] | _dilate(ov518, 2)] = 0.0
        final_conf_518 = np.clip(final_conf_518, 0.0, 1.0).astype('f4')
        final_active_518 = final_conf_518 > 0
        gate960_f = _resize(final_active_518.astype('u1'), SW, SH, cv.INTER_NEAREST) > 0
        band_conf_960_f = _resize(final_conf_518, SW, SH, cv.INTER_LINEAR) * gate960_f
        active_960_f = band_conf_960_f > 0

        bg_tier[~active_960_f] = TIER_NONE
        bg_src_offset[~active_960_f] = 0

        # ---- Stage 5: unified continuous-interval binocular projection ----
        out_l = _project_eye(0, rgb, d_base, d_bg_960, d_fg_960, dec['fg_clean_premul'],
                             dec['alpha'], band_conf_960_f, bg_filled, conv_base, self.shift,
                             active_960_f)
        out_r = _project_eye(1, rgb, d_base, d_bg_960, d_fg_960, dec['fg_clean_premul'],
                             dec['alpha'], band_conf_960_f, bg_filled, conv_base, self.shift,
                             active_960_f)

        oob_l = ~out_l['dilated_band']
        oob_r = ~out_r['dilated_band']
        exact_l = int(np.count_nonzero(np.all(out_l['out'][oob_l] == out_l['base'][oob_l], axis=1)))
        exact_r = int(np.count_nonzero(np.all(out_r['out'][oob_r] == out_r['base'][oob_r], axis=1)))
        tot_oob = int(oob_l.sum() + oob_r.sum())
        exact_rate = float((exact_l + exact_r) / tot_oob) if tot_oob else 1.0

        bg_hidden_final = active_960_f & ~visible_bg_960
        n_hidden = int(bg_hidden_final.sum())
        l1a_n = int(np.count_nonzero(bg_hidden_final & (bg_tier == TIER_L1A)))
        l1b_n = int(np.count_nonzero(bg_hidden_final & (bg_tier == TIER_L1B)))
        l2_n = int(np.count_nonzero(bg_hidden_final & (bg_tier == TIER_L2)))

        cand_n = int(np.count_nonzero(band['cand_band']))
        fb_n = int(np.count_nonzero(band['cand_band'] & (final_conf_518 == 0)))

        # Quality proxies on rendered RGB (pre-encoding).
        src_gray_eye = _to_gray(rgb)
        ring518 = _dilate(active518, 12) & ~_dilate(active518, 3) & vis_bg_518
        ring_eye = _resize(ring518.astype('u1'), w_out, h_out, cv.INTER_NEAREST) > 0
        gl_l, gl_r = _to_gray(out_l['out']), _to_gray(out_r['out'])
        bl_l, bl_r = _to_gray(out_l['base']), _to_gray(out_r['base'])
        drag_base = 0.5 * (_bg_drag_metric(src_gray_eye, bl_l, ring_eye, d_bg_960, 0, self.shift, conv_base) +
                           _bg_drag_metric(src_gray_eye, bl_r, ring_eye, d_bg_960, 1, self.shift, conv_base))
        drag_sldi = 0.5 * (_bg_drag_metric(src_gray_eye, gl_l, ring_eye, d_bg_960, 0, self.shift, conv_base) +
                           _bg_drag_metric(src_gray_eye, gl_r, ring_eye, d_bg_960, 1, self.shift, conv_base))

        halo518 = _dilate(active518, 5)
        halo_eye = _resize(halo518.astype('u1'), w_out, h_out, cv.INTER_NEAREST) > 0
        if self.prev_rgb_eye is not None and self.prev_src_static is not None and not scene_cut:
            src_diff = np.max(np.abs(rgb.astype('i2') - self.prev_rgb_eye.astype('i2')), axis=2)
            src_static = src_diff < 6
            stat_mask = halo_eye & src_static & self.prev_src_static
        else:
            src_static = np.ones((h_out, w_out), bool)
            stat_mask = np.zeros((h_out, w_out), bool)
        if int(stat_mask.sum()) >= 50:
            osc_sldi = 0.25 * (float(np.mean(np.abs(out_l['out'][stat_mask].astype('f4') -
                                                      self.prev_out_l[stat_mask].astype('f4')))) +
                               float(np.mean(np.abs(out_r['out'][stat_mask].astype('f4') -
                                                      self.prev_out_r[stat_mask].astype('f4')))))
            osc_base = 0.25 * (float(np.mean(np.abs(out_l['base'][stat_mask].astype('f4') -
                                                       self.prev_base_l[stat_mask].astype('f4')))) +
                               float(np.mean(np.abs(out_r['base'][stat_mask].astype('f4') -
                                                       self.prev_base_r[stat_mask].astype('f4')))))
        else:
            osc_sldi = osc_base = 0.0

        cjump_base, cjump_sldi, contour_store = _contour_jump_pair(
            src_gray_eye, gl_l, gl_r, bl_l, bl_r, final_active_518, w_out, h_out, self.prev_contours)

        self.prev_rgb_eye = rgb.copy()
        self.prev_src_static = src_static
        self.prev_out_l, self.prev_out_r = out_l['out'].copy(), out_r['out'].copy()
        self.prev_base_l, self.prev_base_r = out_l['base'].copy(), out_r['base'].copy()
        self.prev_contours = contour_store
        self.prev_gray536 = gray536
        self.prev_thumb = thumb

        audit = dict(
            out_of_band_exact_rate=float(exact_rate),
            out_of_band_exact_pct=float(exact_rate * 100.0),
            active_band_pct=float(50.0 * (out_l['dilated_band'].mean() + out_r['dilated_band'].mean())),
            fill_l1a_pct=float(100.0 * l1a_n / n_hidden) if n_hidden else 0.0,
            fill_l1b_pct=float(100.0 * l1b_n / n_hidden) if n_hidden else 0.0,
            fill_l2_pct=float(100.0 * l2_n / n_hidden) if n_hidden else 0.0,
            paired_fallback_pct=float(100.0 * fb_n / cand_n) if cand_n else 0.0,
            bg_drag_base_px=float(drag_base),
            bg_drag_sldi_px=float(drag_sldi),
            static_halo_osc_base=float(osc_base),
            static_halo_osc_sldi=float(osc_sldi),
            contour_jump_base=float(cjump_base),
            contour_jump_sldi=float(cjump_sldi),
            cut=int(1 if scene_cut else 0),
            dynamic_bg_pct=float(100.0 * dyn_mask.mean()),
            active_hidden_px=int(n_hidden),
            l1a_px=int(l1a_n),
            l1b_px=int(l1b_n),
            l2_px=int(l2_n),
        )

        return dict(
            left=out_l['out'], right=out_r['out'],
            base_left=out_l['base'], base_right=out_r['base'],
            d_pre=d_pre, d_base=d_base, conv_base=float(conv_base), norm_anchor=float(norm_anchor),
            d_fg=band['d_fg'], d_bg=band['d_bg'], band_conf=final_conf_518,
            band_conf_raw518=band['band_conf'], conflict_mask=band['conflict_mask'],
            cand_band=band['cand_band'], cliff_seed=band['cliff_seed'],
            fg_clean_premul=dec['fg_clean_premul'], alpha=dec['alpha'],
            fg_clean=dec['fg_clean'], normal=dec['normal'], sep_conf=dec['sep_conf'],
            line_conf=dec['line_conf'],
            bg_filled=bg_filled, bg_tier=bg_tier, bg_src_offset=bg_src_offset,
            bg_fill_conf=bg_fill_conf, visible_bg_960=visible_bg_960,
            dynamic_mask=dyn_mask, dynamic_tiles=pool_info['dynamic_tiles'],
            pool_write_mask=pool_info['pool_write_mask'], pool_borrow_mask=pool_info['pool_borrow_mask'],
            reg_bg_blocks=reg_bg_blocks, reg_model=reg_model, reg_errors=reg_errors,
            dilated_band_left=out_l['dilated_band'], dilated_band_right=out_r['dilated_band'],
            w_ldi_left=out_l['w_ldi'], w_ldi_right=out_r['w_ldi'],
            alpha_eff_left=out_l['alpha_eff'], alpha_eff_right=out_r['alpha_eff'],
            bg_shared_left=out_l['bg_shared'], bg_shared_right=out_r['bg_shared'],
            bg_u_left=out_l['bg_u'], bg_v_left=out_l['bg_v'],
            bg_u_right=out_r['bg_u'], bg_v_right=out_r['bg_v'],
            pool=self.pool, audit=audit,
        )


def load_clip(infer_root, name, scale=1.0):
    infer_dir = Path(infer_root) / name
    meta = json.loads((infer_dir / 'frames.json').read_text())
    cap = cv.VideoCapture(meta['video'])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video {meta['video']}")
    count = len(meta['frames'])
    start = int(meta.get('start', meta['frames'][0]['index']))
    cap.set(cv.CAP_PROP_POS_FRAMES, start)
    frames = []
    depths = []
    vw = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)) or 1920
    vh = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)) or 1080
    target_w = int(round(vw * scale))
    target_h = int(round(vh * scale))
    for i, row in enumerate(meta['frames']):
        if i == 0:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(row['index']))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(row['index']))
            ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read video frame {row['index']} for clip {name}")
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        if rgb.shape[1] != target_w or rgb.shape[0] != target_h:
            interp = cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR
            rgb = cv.resize(rgb, (target_w, target_h), interpolation=interp)
        frames.append(rgb)
        raw = np.fromfile(infer_dir / 'qnn' / f'Result_{i}' / 'depth_map.raw', dtype='<f4')
        if raw.size != DW * DH:
            raise RuntimeError(f"Bad depth_map.raw size on {name} frame {i}: {raw.size}")
        depths.append(raw.reshape(DH, DW).astype('f4'))
    cap.release()
    return meta, frames, depths


def summarize_run(run):
    m = dict(run['mean'])
    m['seconds'] = run['seconds']
    m['lookahead_k'] = run['lookahead_k']
    return m


def main():
    ap = argparse.ArgumentParser(description='Source-Space Local Two-Layer LDI offline prototype')
    ap.add_argument('--infer-root', default='/root/pili-stage/sbs/e4-depth-diag/infer')
    ap.add_argument('--clips', nargs='+', default=['walk', 'bike', 'meeting'])
    ap.add_argument('--lookahead', type=int, default=0)
    ap.add_argument('--compare-lookahead', type=int, default=None)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--strength', type=int, default=2)
    ap.add_argument('--baseline', type=int, default=10000)
    args = ap.parse_args()

    summary = dict(scale=args.scale, strength=args.strength, baseline=args.baseline,
                   shift=eye_shift(args.strength, args.baseline), clips={})
    keys_show = ('active_band_pct', 'paired_fallback_pct', 'fill_l1a_pct', 'fill_l1b_pct',
                 'fill_l2_pct', 'bg_drag_base_px', 'bg_drag_sldi_px', 'static_halo_osc_base',
                 'static_halo_osc_sldi', 'contour_jump_base', 'contour_jump_sldi')

    for name in args.clips:
        meta, frames, depths = load_clip(args.infer_root, name, scale=args.scale)
        clip_entry = dict(video=meta['video'], start=int(meta['start']), frames=len(frames))
        runs = {}
        for k in ([args.lookahead] if args.compare_lookahead is None or args.compare_lookahead == args.lookahead
                  else [args.lookahead, args.compare_lookahead]):
            cv.setNumThreads(max(2, min(8, cv.getNumThreads() or 4)))
            sldi = SLDI(lookahead_k=k, scale=args.scale, strength=args.strength, baseline=args.baseline)
            run = sldi.run_sequence(frames, depths)
            s = summarize_run(run)
            oob_min = min(a['out_of_band_exact_rate'] for a in run['audits'])
            s['out_of_band_exact_min'] = oob_min
            runs[str(k)] = s
            print(f"[{name} K={k} scale={args.scale}] {s['seconds']:.2f}s "
                  f"OOB_exact={oob_min:.6f} active={s['active_band_pct']:.2f}% "
                  f"fallback={s['paired_fallback_pct']:.1f}% "
                  f"L1a/L1b/L2={s['fill_l1a_pct']:.1f}/{s['fill_l1b_pct']:.1f}/{s['fill_l2_pct']:.1f}% "
                  f"drag {s['bg_drag_base_px']:.3f}->{s['bg_drag_sldi_px']:.3f} "
                  f"halo {s['static_halo_osc_base']:.3f}->{s['static_halo_osc_sldi']:.3f} "
                  f"jump {s['contour_jump_base']:.3f}->{s['contour_jump_sldi']:.3f}", flush=True)
        base_key = str(args.lookahead)
        k3_key = str(args.compare_lookahead) if args.compare_lookahead is not None else base_key
        if k3_key in runs and base_key in runs and k3_key != base_key:
            r0, r3 = runs[base_key], runs[k3_key]
            clip_entry['comparison'] = dict(
                l1a_gain_pct=r3['fill_l1a_pct'] - r0['fill_l1a_pct'],
                l2_drop_pct=r0['fill_l2_pct'] - r3['fill_l2_pct'],
                halo_sldi_k0=r0['static_halo_osc_sldi'], halo_sldi_k3=r3['static_halo_osc_sldi'],
                drag_sldi_k0=r0['bg_drag_sldi_px'], drag_sldi_k3=r3['bg_drag_sldi_px'])
            print(f"  [{name} lookahead {args.lookahead}->{args.compare_lookahead}] "
                  f"L1a {r0['fill_l1a_pct']:.2f}%->{r3['fill_l1a_pct']:.2f}%, "
                  f"L2 {r0['fill_l2_pct']:.2f}%->{r3['fill_l2_pct']:.2f}%", flush=True)
        clip_entry['runs'] = runs
        summary['clips'][name] = clip_entry

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    main()
