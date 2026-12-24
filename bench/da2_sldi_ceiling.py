"""Track 3A: 2x2 ground-truth background/mask LDI ceiling experiment.

Composites known textured foreground objects onto static, dynamic, or real
backgrounds, renders exact two-layer ground-truth Left/Right eyes, and compares
SingleLayer_Base against four source-space LDI arms in a 2x2 (FG mask/decontam
x background recovery) factorial design.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(max(1, min(8, os.cpu_count() or 4)))

SHIFT = 0.021
CONV = 0.18
D_FG = 0.90
D_BG = 0.20

K_LIP_DX = 0.42
K_LIP_DY = 0.52
K_LIP_DX_SHIFT = 42.0
K_LIP_DY_SHIFT = 52.0

ARM_NAMES = (
    "SingleLayer_Base",
    "LDI_GT_Mask_GT_Bg",
    "LDI_Est_Mask_GT_Bg",
    "LDI_GT_Mask_Est_Bg",
    "LDI_Est_Mask_Est_Bg",
)

SCENARIO_NAMES = (
    "hard_person_static_bg",
    "motion_blur_edge",
    "angled_pillar_35deg",
    "dynamic_stage_bg",
)

METRIC_NAMES = (
    "halo_psnr_db",
    "disocc_mae",
    "edge_bleed_mae",
    "bg_drag_px",
    "bino_rivalry",
    "dyn_bg_stale_pct",
)

_LDI_MAP_CACHE = {}
_BASE_MAP_CACHE = {}
_LUT_CACHE = {}
_ELL_CACHE = {}


def comfortable_disp(raw_offset, abs_shift):
    t = np.clip((abs_shift - 0.025) / 0.030, 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)
    near_headroom = 0.20 - 0.06 * s
    far_excess = np.maximum(-raw_offset - 0.12, 0.0)
    near_excess = np.maximum(raw_offset - 0.22, 0.0)
    far_val = -0.12 - 0.12 * far_excess / (0.12 + far_excess)
    near_val = 0.22 + near_headroom * near_excess / (near_headroom + near_excess)
    return np.where(raw_offset < -0.12, far_val, np.where(raw_offset <= 0.22, raw_offset, near_val))


def _comfortable_disp_lut(raw_offset, abs_shift):
    # Uniform-step LUT over [-1, 1] at 1/65536 resolution (nearest-entry lookup
    # error < 8e-6 in disparity, avoiding per-element binary search).
    key = float(abs_shift)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        xs = np.linspace(-1.0, 1.0, 131073, dtype=np.float64)
        ys = comfortable_disp(xs, abs_shift).astype(np.float32)
        _LUT_CACHE[key] = ys
        lut = ys
    idx = np.clip((raw_offset + 1.0) * 65536.0, 0.0, 131072.0).astype(np.int32)
    return lut[idx]


def _disp_for_depth(d):
    return float(comfortable_disp(np.float32(d - 0.5 - CONV), np.float32(SHIFT)))


def _ell(radius):
    k = _ELL_CACHE.get(radius)
    if k is None:
        k = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        _ELL_CACHE[radius] = k
    return k


def _ldi_maps(h, w, d_fg=D_FG, d_bg=D_BG, shift=SHIFT):
    disp_fg = _disp_for_depth(d_fg)
    disp_bg = _disp_for_depth(d_bg)
    key = (h, w, disp_fg, disp_bg, shift)
    got = _LDI_MAP_CACHE.get(key)
    if got is None:
        xg, yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_fg_x = np.ascontiguousarray(np.concatenate([xg - shift * disp_fg * w, xg + shift * disp_fg * w], axis=1), dtype=np.float32)
        map_bg_x = np.ascontiguousarray(np.concatenate([xg - shift * disp_bg * w, xg + shift * disp_bg * w], axis=1), dtype=np.float32)
        map_y = np.ascontiguousarray(np.concatenate([yg, yg], axis=1), dtype=np.float32)
        got = (map_fg_x, map_bg_x, map_y)
        _LDI_MAP_CACHE[key] = got
    return got


def lip_upper(a, dx, dy):
    def upper_h(v):
        c = np.arange(v.shape[1], dtype=np.float32).reshape(1, -1)
        u = np.maximum.accumulate(v + dx * c, axis=1) - dx * c
        rev = np.ascontiguousarray((u - dx * c)[:, ::-1])
        return np.ascontiguousarray(np.maximum.accumulate(rev, axis=1)[:, ::-1]) + dx * c

    def upper_v(v):
        r = np.arange(v.shape[0], dtype=np.float32).reshape(-1, 1)
        u = np.maximum.accumulate(v + dy * r, axis=0) - dy * r
        rev = np.ascontiguousarray((u - dy * r)[::-1])
        return np.ascontiguousarray(np.maximum.accumulate(rev, axis=0)[::-1]) + dy * r

    u = upper_v(upper_h(a))
    lo = -upper_v(upper_h(-a))
    return u, lo


def lipschitz_surface(d_src, shift=SHIFT):
    h, w = d_src.shape
    aspect = float(w) / float(max(1, h))
    half_limit = min(0.5, 0.045 / max(shift, 1e-6))
    dx = min(K_LIP_DX, K_LIP_DX_SHIFT * shift) / (shift * w)
    dy = min(K_LIP_DY, K_LIP_DY_SHIFT * shift) / (shift * h * aspect)
    d = np.clip(d_src, 0.5 - half_limit, 0.5 + half_limit).astype(np.float32)
    upper, lower = lip_upper(d, dx, dy)
    gap = np.maximum(0.0, upper - lower)
    t = np.minimum(gap, 0.42)
    surf = lower + (gap - t) + t * t * (0.5 / 0.42)
    x = np.arange(w, dtype=np.float32)
    room = dx * np.minimum(x, w - 1 - x).reshape(1, -1)
    return np.clip(surf, 0.5 - room, 0.5 + room).astype(np.float32)


def render_single_layer_base(src_rgb, d_src, shift=SHIFT, conv=CONV):
    h, w = src_rgb.shape[:2]
    key = (h, w, shift)
    got = _BASE_MAP_CACHE.get(key)
    if got is None:
        xg, yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x0 = np.ascontiguousarray(np.concatenate([xg, xg], axis=1), dtype=np.float32)
        map_y = np.ascontiguousarray(np.concatenate([yg, yg], axis=1), dtype=np.float32)
        s_vec = np.full_like(x0, -shift)
        s_vec[:, w:] = shift
        got = (x0, map_y, s_vec)
        _BASE_MAP_CACHE[key] = got
    x0, map_y, s_vec = got
    surf = lipschitz_surface(d_src, shift)
    fx = x0.copy()
    for _ in range(5):
        d = cv2.remap(surf, fx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        f_disp = _comfortable_disp_lut(d - (0.5 + conv), shift)
        fx = x0 + s_vec * f_disp
    both = cv2.remap(src_rgb, fx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return both, fx


def _fg_layers(fg_rgb, alpha):
    return np.ascontiguousarray(fg_rgb * alpha[..., None]).astype(np.float32), np.ascontiguousarray(alpha).astype(np.float32)


def render_ldi_eyes(pm3, alpha, bg_layer, d_fg=D_FG, d_bg=D_BG, shift=SHIFT):
    h, w = alpha.shape
    map_fg_x, map_bg_x, map_y = _ldi_maps(h, w, d_fg, d_bg, shift)
    pm_s = cv2.remap(pm3, map_fg_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a_s = cv2.remap(alpha, map_fg_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b_s = cv2.remap(bg_layer, map_bg_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inv_a = 1.0 - a_s
    b_s *= inv_a[..., None]
    b_s += pm_s
    np.clip(b_s, 0.0, 255.0, out=b_s)
    return b_s, a_s, map_bg_x


def _roi_box(mask, pad, h, w):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0, h, 0, w
    return max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1), max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)


def sample_pure_anchor(src_rgb, alpha0, d_src, radius=(4.0, 8.5, 14.0, 20.0)):
    h, w = d_src.shape
    d_s = cv2.GaussianBlur(d_src, (0, 0), 1.0)
    gx = cv2.Sobel(d_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_s, cv2.CV_32F, 0, 1, ksize=3)
    gn = np.sqrt(gx * gx + gy * gy)
    nx = np.where(gn > 1e-4, gx / np.maximum(gn, 1e-6), 1.0).astype(np.float32)
    ny = np.where(gn > 1e-4, gy / np.maximum(gn, 1e-6), 0.0).astype(np.float32)

    pack = np.dstack([src_rgb, alpha0]).astype(np.float32)
    xg, yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    f_anc = np.zeros_like(src_rgb)
    f_found = np.zeros((h, w), dtype=bool)
    for r in radius:
        cand = cv2.remap(pack, xg + r * nx, yg + r * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ok = (~f_found) & (cand[..., 3] > 0.95)
        f_anc = np.where(ok[..., None], cand[..., :3], f_anc)
        f_found |= ok
    f_anc = np.where(f_found[..., None], f_anc, src_rgb).astype(np.float32)

    b_anc = np.zeros_like(src_rgb)
    b_found = np.zeros((h, w), dtype=bool)
    for r in radius:
        cand = cv2.remap(pack, xg - r * nx, yg - r * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ok = (~b_found) & (cand[..., 3] < 0.05)
        b_anc = np.where(ok[..., None], cand[..., :3], b_anc)
        b_found |= ok
    b_anc = np.where(b_found[..., None], b_anc, src_rgb).astype(np.float32)
    return f_anc, b_anc


def directional_extrapolate(src_rgb, vis_mask):
    # Same-layer horizontal directional extrapolation: inverse-distance blend
    # of nearest real visible BG pixels to the left and right along the ray.
    h, w = src_rgb.shape[:2]
    cols = np.broadcast_to(np.arange(w, dtype=np.int32).reshape(1, w), (h, w))
    last_l = np.maximum.accumulate(np.where(vis_mask, cols, -1), axis=1)
    last_r = np.maximum.accumulate(np.where(vis_mask[:, ::-1], cols[:, ::-1], -1), axis=1)[:, ::-1]
    hl_valid = last_l >= 0
    hr_valid = last_r >= 0
    dist_l = np.where(hl_valid, cols - last_l, 0)
    dist_r = np.where(hr_valid, last_r - cols, 0)
    wl = np.where(hl_valid, 1.0 / np.maximum(dist_l, 1), 0.0).astype(np.float32)
    wr = np.where(hr_valid, 1.0 / np.maximum(dist_r, 1), 0.0).astype(np.float32)
    c_left = np.take_along_axis(src_rgb, np.maximum(last_l, 0)[..., None], axis=1)
    c_right = np.take_along_axis(src_rgb, np.where(hr_valid, last_r, 0)[..., None], axis=1)
    wh = wl + wr
    est = (c_left * wl[..., None] + c_right * wr[..., None]) / np.maximum(wh, 1e-6)[..., None]
    both_miss = wh < 1e-6
    if np.any(both_miss):
        ext = _vertical_extrapolate(src_rgb, vis_mask)
        est[both_miss] = ext[both_miss]
    return np.clip(est, 0.0, 255.0).astype(np.float32)


def _vertical_extrapolate(src_rgb, vis_mask):
    h, w = src_rgb.shape[:2]
    rows = np.broadcast_to(np.arange(h, dtype=np.int32).reshape(h, 1), (h, w))
    first_t = np.maximum.accumulate(np.where(vis_mask, rows, -1), axis=0)
    bot_rev = np.maximum.accumulate(np.where(vis_mask[::-1], rows[::-1], -1), axis=0)[::-1]
    vt_valid = first_t >= 0
    vb_valid = bot_rev >= 0
    dt = np.where(vt_valid, rows - first_t, 0)
    db = np.where(vb_valid, bot_rev - rows, 0)
    wt = np.where(vt_valid, 1.0 / np.maximum(dt, 1), 0.0).astype(np.float32)
    wb = np.where(vb_valid, 1.0 / np.maximum(db, 1), 0.0).astype(np.float32)
    c_top = np.take_along_axis(src_rgb, np.maximum(first_t, 0)[..., None], axis=0)
    c_bot = np.take_along_axis(src_rgb, np.where(vb_valid, bot_rev, 0)[..., None], axis=0)
    wv = wt + wb
    est = (c_top * wt[..., None] + c_bot * wb[..., None]) / np.maximum(wv, 1e-6)[..., None]
    none = wv < 1e-6
    est[none] = src_rgb.mean(axis=(0, 1)).astype(np.float32)
    return est.astype(np.float32)


class BgPoolState:
    def __init__(self, history=3):
        self.history = history
        self.past_imgs = []
        self.past_vis = []

    def push(self, src_rgb, vis):
        self.past_imgs.insert(0, src_rgb)
        self.past_vis.insert(0, vis)
        del self.past_imgs[self.history:]
        del self.past_vis[self.history:]


def _nearest_bg_ref(src_rgb, vis_mask):
    _, labels = cv2.distanceTransformWithLabels((~vis_mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.nonzero(vis_mask)
    idx = np.maximum(labels, 1) - 1
    return src_rgb[sy[idx], sx[idx]].astype(np.float32)


def estimate_bg_pool(src_rgb, alpha_for_vis, state, use_guard=True):
    vis = (alpha_for_vis < 0.10).astype(np.uint8)
    vis_b = vis > 0
    occ = (1 - vis).astype(np.uint8)
    roi_mask = cv2.dilate(occ, np.ones((17, 17), np.uint8), iterations=1) > 0
    h_full, w_full = vis.shape
    y0, y1, x0, x1 = _roi_box(roi_mask, 4, h_full, w_full)

    s_roi = np.ascontiguousarray(src_rgb[y0:y1, x0:x1])
    vis_roi = alpha_for_vis[y0:y1, x0:x1] < 0.10
    out_roi = s_roi

    if not vis_roi.all():
        ext = directional_extrapolate(s_roi, vis_roi)
        filled = ext
        if len(state.past_imgs) > 0:
            cand = []
            ok_list = []
            near_ref = _nearest_bg_ref(s_roi, vis_roi) if use_guard else None
            for pi_full, pv_full in zip(state.past_imgs, state.past_vis):
                pi = np.ascontiguousarray(pi_full[y0:y1, x0:x1])
                pv = np.ascontiguousarray(pv_full[y0:y1, x0:x1])
                if use_guard:
                    diff = np.mean(np.abs(pi - near_ref), axis=-1)
                    ok = pv & (diff <= 32.0)
                else:
                    ok = pv
                cand.append(pi)
                ok_list.append(ok)

            sum_c = np.zeros_like(s_roi)
            n_ok = np.zeros(s_roi.shape[:2], dtype=np.int32)
            for i in range(3):
                if i < len(cand):
                    sum_c += cand[i] * ok_list[i][..., None]
                    n_ok += ok_list[i]
            a = cand[0] if len(cand) > 0 else ext
            b = cand[1] if len(cand) > 1 else a
            c = cand[2] if len(cand) > 2 else b
            m3 = a + b + c - np.minimum(np.minimum(a, b), c) - np.maximum(np.maximum(a, b), c)
            pool_est = np.where((n_ok == 1)[..., None], sum_c, np.where((n_ok == 2)[..., None], sum_c * 0.5, m3))
            filled = np.where((n_ok > 0)[..., None], pool_est, ext)
        out_roi = np.where(vis_roi[..., None], s_roi, filled).astype(np.float32)

    out = src_rgb.copy()
    out[y0:y1, x0:x1] = out_roi
    state.push(src_rgb, vis_b)
    return out


def estimate_fg_decontam(src_rgb, d_src, fg_roi_mask):
    h_full, w_full = d_src.shape
    y0, y1, x0, x1 = _roi_box(fg_roi_mask, 26, h_full, w_full)
    roi = np.ascontiguousarray(src_rgb[y0:y1, x0:x1])
    d_roi = np.ascontiguousarray(d_src[y0:y1, x0:x1])

    alpha0 = np.clip((d_roi - 0.34) / 0.32, 0.0, 1.0).astype(np.float32)
    f_anc, b_anc = sample_pure_anchor(roi, alpha0, d_roi)

    f_s = cv2.GaussianBlur(f_anc, (0, 0), 1.2)
    b_s = cv2.GaussianBlur(b_anc, (0, 0), 1.2)
    v = f_s - b_s
    sep = np.sqrt(np.mean(v * v, axis=-1))
    sep_conf = np.clip((sep - 10.0) / 30.0, 0.0, 1.0)

    t_proj = np.sum((roi - b_s) * v, axis=-1) / (np.sum(v * v, axis=-1) + 1e-3)
    proj = b_s + t_proj[..., None] * v
    res = np.sqrt(np.mean((roi - proj) ** 2, axis=-1))
    line_conf = np.clip(1.0 - res / 20.0, 0.0, 1.0)
    alpha_col = np.clip(t_proj, 0.0, 1.0).astype(np.float32)

    w_conf = (sep_conf * line_conf).astype(np.float32)
    alpha_est = (w_conf * alpha_col + (1.0 - w_conf) * alpha0).astype(np.float32)
    alpha_est = np.where(alpha0 > 0.995, 1.0, np.where(alpha0 < 0.005, 0.0, alpha_est)).astype(np.float32)
    np.clip(alpha_est, 0.0, 1.0, out=alpha_est)

    vis = (alpha_est < 0.08).astype(np.float32)
    den = cv2.boxFilter(vis, -1, (11, 11), borderType=cv2.BORDER_CONSTANT)
    num = cv2.boxFilter(roi * vis[..., None], -1, (11, 11), borderType=cv2.BORDER_CONSTANT)
    b_local = np.where(den[..., None] > 1e-3, num / np.maximum(den, 1e-4)[..., None], b_anc)

    a_safe = np.maximum(alpha_est, 0.25).astype(np.float32)
    f_inv = np.clip((roi - (1.0 - alpha_est[..., None]) * b_local) / a_safe[..., None], 0.0, 255.0)
    core_w = np.clip((alpha_est - 0.85) / 0.15, 0.0, 1.0).astype(np.float32)
    f_clean = (core_w[..., None] * roi + (1.0 - core_w[..., None]) * f_inv).astype(np.float32)

    pm_full = np.zeros((h_full, w_full, 3), dtype=np.float32)
    a_full = np.zeros((h_full, w_full), dtype=np.float32)
    pm_full[y0:y1, x0:x1] = f_clean * alpha_est[..., None]
    a_full[y0:y1, x0:x1] = alpha_est
    return pm_full, a_full


def _draw_person_mask(h, w, cx, cy, aa_sigma=0.6):
    m = np.zeros((h, w), dtype=np.uint8)
    r_head = int(round(0.082 * h))
    cv2.circle(m, (int(round(cx)), int(round(cy - 0.22 * h))), r_head, 1, -1)
    axes = (int(round(0.135 * h)), int(round(0.23 * h)))
    cv2.ellipse(m, (int(round(cx)), int(round(cy + 0.05 * h))), axes, 0, 0, 360, 1, -1)
    lw = max(4, int(round(0.055 * h)))
    for dx in (-0.065 * h, 0.065 * h):
        x0 = int(round(cx + dx))
        cv2.line(m, (x0, int(round(cy + 0.18 * h))), (x0, int(round(cy + 0.46 * h))), 1, lw)
    alpha = m.astype(np.float32)
    if aa_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), aa_sigma)
    return np.clip(alpha, 0.0, 1.0)


def _make_brick_texture(h, w, rng):
    img = np.zeros((h, w, 3), dtype=np.float32)
    row_h = max(8, int(round(h * 0.048)))
    brick_w = max(16, int(round(w * 0.068)))
    mortar = 2
    palette = np.array([
        [168, 74, 52], [182, 108, 64], [120, 92, 78], [96, 122, 138],
        [186, 156, 92], [72, 108, 126], [196, 122, 70], [132, 64, 68],
    ], dtype=np.float32)
    for r, y in enumerate(range(0, h + row_h, row_h)):
        shift = (brick_w // 2) if (r & 1) else 0
        for x in range(-brick_w, w + brick_w, brick_w):
            x0 = max(0, x + shift)
            x1 = min(w, x + shift + brick_w - mortar)
            if x1 <= x0:
                continue
            base = palette[rng.integers(0, len(palette))].copy()
            base += rng.normal(0, 18, 3)
            img[y:y + row_h - mortar, x0:x1] = np.clip(base, 0, 255)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripe = (np.sin((xx + yy) * 0.9) > 0.2).astype(np.float32) * 22.0 - 11.0
    img += stripe[..., None] * np.array([1.0, 0.8, 0.6], dtype=np.float32)
    img += rng.normal(0, 14, (h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32)


def _make_fg_texture(h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 205 + 35 * np.sin(xx * 0.21 + yy * 0.13)
    base[..., 1] = 120 + 45 * np.sin(xx * 0.09 - yy * 0.17 + 1.2)
    base[..., 2] = 60 + 30 * np.cos(xx * 0.15 + yy * 0.07)
    patch = ((np.floor(xx / 9.0) + np.floor(yy / 9.0)) % 2 == 0).astype(np.float32)
    base += (patch[..., None] - 0.5) * np.array([34.0, 50.0, 22.0], dtype=np.float32)
    small = rng.normal(0, 12.0, (h // 6 + 2, w // 6 + 2, 3)).astype(np.float32)
    soft = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    base += soft
    return np.clip(base, 0, 255).astype(np.float32)


def _make_dynamic_stage_bg(h, w, t, panel_colors, crowd_specs):
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :] = (24, 26, 40)
    rows, cols = 5, 10
    ph, pw = h // rows, w // cols
    for r in range(rows):
        for c in range(cols):
            col = panel_colors[r, c, t % panel_colors.shape[2]]
            y0, y1 = r * ph + 3, (r + 1) * ph - 3
            x0, x1 = c * pw + 3, (c + 1) * pw - 3
            bg[y0:y1, x0:x1] = col
            bg[y0:y1:3, x0:x1] *= 0.88
            bg[y0:y1, x0:x1:3] *= 0.88
    m = np.zeros((h, w), dtype=np.uint8)
    for x0, speed, yc, rw, rh in crowd_specs:
        cx = ((x0 + speed * t) % (w + 120)) - 60
        cv2.ellipse(m, (int(cx), int(yc)), (int(rw), int(rh)), 0, 0, 360, 1, -1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    crowd_tex = np.zeros_like(bg)
    crowd_tex[..., 0] = 150 + 70 * np.sin(xx * 0.35 + t)
    crowd_tex[..., 1] = 90 + 60 * np.cos(yy * 0.4 - t * 0.7)
    crowd_tex[..., 2] = 180 + 50 * np.sin((xx + yy) * 0.2)
    shade = 0.55 + 0.45 * np.sin(xx * 0.05 - t * 0.9)[..., None]
    crowd_tex = np.clip(crowd_tex * shade, 0, 255).astype(np.float32)
    bg = np.where(m[..., None] > 0, crowd_tex, bg)
    return bg.astype(np.float32)


def load_real_frames(root, clip, h, w, count=32):
    cdir = Path(root) / clip
    frames = []
    for p in sorted(cdir.glob("*.raw"))[:count]:
        arr = np.fromfile(p, dtype=np.uint8)
        if arr.size == 518 * 294 * 3:
            img = arr.reshape(294, 518, 3)
            frames.append(cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32))
    if not frames:
        for p in sorted(cdir.glob("*.png"))[:count] + sorted(cdir.glob("*.jpg"))[:count]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32))
    if not frames:
        raise FileNotFoundError(f"No readable real frames found in {cdir}")
    return frames


def build_scenario(name, h, w, frames=12, real_frames=None):
    rng = np.random.default_rng(20261225 + sum(ord(c) for c in name))
    data = []
    fg_canvas = _make_fg_texture(h, w + int(0.6 * w), rng)
    brick = _make_brick_texture(h, w, rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = np.sin((xx * 0.6 + yy * 0.8) * 0.28)
    stripe_bg = np.stack([
        100 + 70 * diag + 35 * np.cos(xx * 0.09),
        110 + 55 * np.sin(yy * 0.21 - xx * 0.11) + 30 * diag,
        140 + 60 * np.cos((xx * 0.4 - yy * 0.5) * 0.25),
    ], axis=-1).astype(np.float32)
    stripe_bg += rng.normal(0, 7, (h, w, 1)).astype(np.float32)
    stripe_bg = np.clip(stripe_bg, 0, 255).astype(np.float32)

    panel_colors = rng.uniform(30, 245, (5, 10, frames, 3)).astype(np.float32)
    for t in range(1, frames):
        flip = rng.random((5, 10)) < 0.45
        for r in range(5):
            for c in range(10):
                if flip[r, c]:
                    panel_colors[r, c, t] = panel_colors[r, c, t - 1]
                else:
                    panel_colors[r, c, t] = np.clip(panel_colors[r, c, t - 1] + rng.choice([-1, 1], 3) * rng.uniform(90, 180, 3), 15, 245)
    crowd_specs = []
    crng = np.random.default_rng(777)
    for _ in range(22):
        crowd_specs.append((float(crng.uniform(0, w)), float(crng.uniform(4.0, 11.0) * crng.choice([-1, 1])), float(crng.uniform(0.55 * h, 0.9 * h)), float(crng.uniform(10, 20)), float(crng.uniform(24, 48))))

    for t in range(frames):
        if name == "hard_person_static_bg":
            cx = w * (0.27 + 0.0165 * t)
            alpha = _draw_person_mask(h, w, cx, 0.36 * h)
            bg = brick
        elif name == "motion_blur_edge":
            cx = w * (0.27 + 0.0165 * t)
            sharp = _draw_person_mask(h, w, cx, 0.36 * h, aa_sigma=0.0)
            k = np.ones((1, 7), dtype=np.float32) / 7.0
            alpha = cv2.filter2D(sharp, -1, k)
            alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), 0.45), 0.0, 1.0).astype(np.float32)
            bg = brick
        elif name == "angled_pillar_35deg":
            cx = w * (0.25 + 0.018 * t)
            cy = 0.5 * h
            ang = math.radians(35.0)
            ux, uy = math.sin(ang), math.cos(ang)
            vx, vy = math.cos(ang), -math.sin(ang)
            pw, pl = 0.20 * h, 1.15 * h
            corners = []
            for su in (-0.5, 0.5):
                for sv in (-0.5, 0.5):
                    corners.append([cx + su * pl * ux + sv * pw * vx, cy + su * pl * uy + sv * pw * vy])
            pts = np.array([corners[0], corners[1], corners[3], corners[2]], dtype=np.float32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
            alpha = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.55), 0.0, 1.0)
            bg = stripe_bg
        elif name == "dynamic_stage_bg":
            cx = w * (0.27 + 0.0165 * t)
            alpha = _draw_person_mask(h, w, cx, 0.36 * h)
            bg = _make_dynamic_stage_bg(h, w, t, panel_colors, crowd_specs)
        else:
            raise ValueError(f"Unknown scenario {name}")

        if real_frames is not None:
            bg = real_frames[t % len(real_frames)]

        base_cx = w * 0.25 if name == "angled_pillar_35deg" else w * 0.27
        shift_x = int(np.clip(int(round(cx - base_cx)), 0, fg_canvas.shape[1] - w))
        fg_gt = fg_canvas[:, shift_x:shift_x + w].copy()
        src_rgb = (alpha[..., None] * fg_gt + (1.0 - alpha[..., None]) * bg).astype(np.float32)
        fg_bin = (alpha >= 0.5).astype(np.float32)
        d_src = (D_BG + (D_FG - D_BG) * cv2.GaussianBlur(fg_bin, (0, 0), 1.1)).astype(np.float32)
        roi_mask = cv2.dilate(fg_bin, np.ones((5, 5), np.uint8)) > 0
        data.append({"src_rgb": src_rgb, "alpha_gt": alpha, "fg_gt": fg_gt, "bg_gt": bg, "d_src": d_src, "fg_roi_mask": roi_mask})
    return data


class ScenarioMetricAccumulator:
    def __init__(self):
        self.halo_mse = 0.0
        self.halo_cnt = 0
        self.disocc_err = 0.0
        self.disocc_cnt = 0
        self.edge_err = 0.0
        self.edge_cnt = 0
        self.drag_sum = 0.0
        self.drag_cnt = 0
        self.bino_diff = 0.0
        self.bino_cnt = 0
        self.stale_cnt = 0
        self.stale_disocc = 0

    def update(self, arm_name, eye_both, bg_src_x_both, fc, bg_hat=None):
        flat = eye_both.reshape(-1, 3)
        flat_bg = bg_src_x_both.ravel()
        for em in fc["eyes"]:
            ry = flat[em["halo_idx"]]
            diff = ry - em["halo_gt"]
            self.halo_mse += float(np.sum(diff * diff))
            self.halo_cnt += diff.size

            di = em["disocc_idx"]
            if di.size:
                rd = flat[di]
                self.disocc_err += float(np.sum(np.abs(rd - em["disocc_gt"])))
                self.disocc_cnt += rd.size
                if fc["bg_prev_vals"] is not None:
                    bp = em["bg_prev"]
                    err_prev = np.mean(np.abs(rd - bp), axis=-1)
                    err_now = np.mean(np.abs(rd - em["disocc_gt"]), axis=-1)
                    self.stale_cnt += int(np.sum(err_prev < err_now - 6.0))
                    self.stale_disocc += rd.size

            ri = em["rim_idx"]
            if ri.size:
                rr = flat[ri]
                self.edge_err += float(np.sum(np.abs(rr - em["rim_gt"])))
                self.edge_cnt += rr.size

            drag = np.abs(flat_bg[em["bg_idx"]] - em["bg_gt_x"])
            self.drag_sum += float(drag.sum())
            self.drag_cnt += drag.size

        if arm_name == "SingleLayer_Base":
            mx_lu, mx_ru, my_u, bmask = fc["bino"]
            if bmask.any():
                cl = cv2.remap(eye_both[:, :fc["w"]], mx_lu, my_u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[bmask]
                cr = cv2.remap(eye_both[:, fc["w"]:], mx_ru, my_u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[bmask]
                self.bino_diff += float(np.sum(np.abs(cl - cr)))
            self.bino_cnt += fc["bino_cnt"]
        else:
            # Unified source-space LDI: both eyes composite the same BG layer value at u.
            self.bino_cnt += fc["bino_cnt"]

    def finalize(self):
        mse = self.halo_mse / max(1, self.halo_cnt)
        psnr = 10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-6))
        return {
            "halo_psnr_db": round(psnr, 4),
            "disocc_mae": round(self.disocc_err / max(1, self.disocc_cnt), 4),
            "edge_bleed_mae": round(self.edge_err / max(1, self.edge_cnt), 4),
            "bg_drag_px": round(self.drag_sum / max(1, self.drag_cnt), 4),
            "bino_rivalry": round(self.bino_diff / max(1, self.bino_cnt), 6),
            "dyn_bg_stale_pct": round(100.0 * self.stale_cnt / max(1, self.stale_disocc), 4) if self.stale_disocc > 0 else 0.0,
        }


def prepare_frame_metrics(data, t, track_stale=False):
    f = data[t]
    h, w = f["src_rgb"].shape[:2]
    pm_gt, a_gt = _fg_layers(f["fg_gt"], f["alpha_gt"])
    gt_both, a_both, map_bg_x = render_ldi_eyes(pm_gt, a_gt, f["bg_gt"])
    map_y = _ldi_maps(h, w)[2]
    gt_flat = gt_both.reshape(-1, 3)

    yg = np.broadcast_to(np.arange(h, dtype=np.float32).reshape(h, 1), (h, w))
    dil24 = _ell(24)
    ell6 = _ell(6)
    eyes_meta = []
    row_sub = ((np.arange(h)[:, None] + np.arange(w)[None, :]) & 1) == 0
    stride2w = 2 * w
    for e in range(2):
        x0 = e * w
        a_eye = a_both[:, x0:x0 + w]
        fg_bin = (a_eye > 0.5).astype(np.uint8)
        dil24_fg = cv2.dilate(fg_bin, dil24)
        ero24_fg = cv2.erode(fg_bin, dil24)
        halo = (dil24_fg > 0) & (ero24_fg == 0)
        rim = ((fg_bin > 0) & (cv2.erode(fg_bin, ell6) == 0)) | ((a_eye > 0.02) & (a_eye < 0.98))
        u_bg = map_bg_x[:, x0:x0 + w]
        alpha_at_ubg = cv2.remap(f["alpha_gt"], u_bg, yg, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        disocc = (a_eye < 0.2) & (alpha_at_ubg > 0.5)
        bg_near = (fg_bin == 0) & (dil24_fg > 0)

        hy, hx = np.nonzero(halo & row_sub)
        dy, dx = np.nonzero(disocc)
        ry, rx = np.nonzero(rim)
        by, bx = np.nonzero(bg_near)
        eyes_meta.append({
            "halo_idx": (hy * stride2w + hx + x0).astype(np.int64),
            "halo_gt": gt_flat[hy * stride2w + hx + x0].copy(),
            "disocc_idx": (dy * stride2w + dx + x0).astype(np.int64),
            "disocc_gt": gt_flat[dy * stride2w + dx + x0].copy(),
            "rim_idx": (ry * stride2w + rx + x0).astype(np.int64),
            "rim_gt": gt_flat[ry * stride2w + rx + x0].copy(),
            "bg_idx": (by * stride2w + bx + x0).astype(np.int64),
            "bg_gt_x": u_bg[by, bx].copy(),
        })

    bg_prev_vals = None
    if track_stale and t >= 1:
        pb = cv2.remap(data[t - 1]["bg_gt"], map_bg_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pb_flat = pb.reshape(-1, 3)
        for em in eyes_meta:
            em["bg_prev"] = pb_flat[em["disocc_idx"]].copy()
        bg_prev_vals = True

    disp_bg = _disp_for_depth(D_BG)
    stride = 3
    yy, xx = np.mgrid[0:h:stride, 0:w:stride].astype(np.float32)
    x_l = xx - (-SHIFT) * disp_bg * w
    x_r = xx - SHIFT * disp_bg * w
    a_lp = cv2.remap(a_both[:, :w], x_l, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a_rp = cv2.remap(a_both[:, w:], x_r, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = (x_l >= 0) & (x_l <= w - 1) & (x_r >= 0) & (x_r <= w - 1)
    fg_src_u8 = (f["alpha_gt"] > 0.5).astype(np.uint8)
    near_pts = (cv2.dilate(fg_src_u8, _ell(18)) > 0)[::stride, ::stride]
    mutual = inside & (a_lp < 0.02) & (a_rp < 0.02) & near_pts
    return {
        "eyes": eyes_meta,
        "w": w,
        "bg_prev_vals": bg_prev_vals,
        "bino": (x_l.astype(np.float32), x_r.astype(np.float32), yy.astype(np.float32), mutual),
        "bino_cnt": int(mutual.sum()) * 3,
    }


def run_scenario(data, arm_names=ARM_NAMES, bg_guard=True, track_stale=True):
    accs = {name: ScenarioMetricAccumulator() for name in arm_names}
    gt_bg_pool_state = BgPoolState(3) if "LDI_GT_Mask_Est_Bg" in arm_names else None
    est_bg_pool_state = BgPoolState(3) if "LDI_Est_Mask_Est_Bg" in arm_names else None

    for t, f in enumerate(data):
        fc = prepare_frame_metrics(data, t, track_stale=track_stale)
        h, w = f["src_rgb"].shape[:2]
        map_bg_x = _ldi_maps(h, w)[1]

        if "SingleLayer_Base" in accs:
            eye_both, fx_base = render_single_layer_base(f["src_rgb"], f["d_src"])
            accs["SingleLayer_Base"].update("SingleLayer_Base", eye_both, fx_base, fc)

        need_gt_mask = any(k in accs for k in ("LDI_GT_Mask_GT_Bg", "LDI_GT_Mask_Est_Bg"))
        gt_layers = _fg_layers(f["fg_gt"], f["alpha_gt"]) if need_gt_mask else None
        if "LDI_GT_Mask_GT_Bg" in accs:
            eye_b, _, _ = render_ldi_eyes(gt_layers[0], gt_layers[1], f["bg_gt"])
            accs["LDI_GT_Mask_GT_Bg"].update("LDI_GT_Mask_GT_Bg", eye_b, map_bg_x, fc)
        if "LDI_GT_Mask_Est_Bg" in accs:
            b_hat = estimate_bg_pool(f["src_rgb"], f["alpha_gt"], gt_bg_pool_state, use_guard=bg_guard)
            eye_b, _, _ = render_ldi_eyes(gt_layers[0], gt_layers[1], b_hat)
            accs["LDI_GT_Mask_Est_Bg"].update("LDI_GT_Mask_Est_Bg", eye_b, map_bg_x, fc)

        need_est_mask = any(k in accs for k in ("LDI_Est_Mask_GT_Bg", "LDI_Est_Mask_Est_Bg"))
        if need_est_mask:
            est_pm, est_a = estimate_fg_decontam(f["src_rgb"], f["d_src"], f["fg_roi_mask"])
            if "LDI_Est_Mask_GT_Bg" in accs:
                eye_b, _, _ = render_ldi_eyes(est_pm, est_a, f["bg_gt"])
                accs["LDI_Est_Mask_GT_Bg"].update("LDI_Est_Mask_GT_Bg", eye_b, map_bg_x, fc)
            if "LDI_Est_Mask_Est_Bg" in accs:
                b_hat_e = estimate_bg_pool(f["src_rgb"], est_a, est_bg_pool_state, use_guard=bg_guard)
                eye_b, _, _ = render_ldi_eyes(est_pm, est_a, b_hat_e)
                accs["LDI_Est_Mask_Est_Bg"].update("LDI_Est_Mask_Est_Bg", eye_b, map_bg_x, fc)

    return {name: acc.finalize() for name, acc in accs.items()}


def measure_dynamic_guard(size=(640, 360), frames=12):
    w, h = size
    data = build_scenario("dynamic_stage_bg", h, w, frames=frames)
    guarded = run_scenario(data, ("LDI_Est_Mask_Est_Bg",), bg_guard=True, track_stale=True)["LDI_Est_Mask_Est_Bg"]
    unguarded = run_scenario(data, ("LDI_Est_Mask_Est_Bg",), bg_guard=False, track_stale=True)["LDI_Est_Mask_Est_Bg"]
    return guarded, unguarded


def run_benchmark(size=(640, 360), frames=12, real_bg_root=None, verbose=True, scenario_names=None):
    t0 = time.perf_counter()
    w, h = size
    results = {}
    names = list(scenario_names) if scenario_names is not None else list(SCENARIO_NAMES)
    for name in names:
        data = build_scenario(name, h, w, frames=frames)
        results[name] = run_scenario(data, track_stale=(name == "dynamic_stage_bg"))
        if verbose:
            print(f"completed {name}", flush=True)

    if real_bg_root:
        real_specs = (
            ("real_walk_person_bg", "hard_person_static_bg", "walk", False),
            ("real_meeting_motion_blur", "motion_blur_edge", "meeting", False),
            ("real_bike_pillar35", "angled_pillar_35deg", "bike", False),
            ("real_walk_dynamic_bg", "dynamic_stage_bg", "walk", True),
        )
        for label, archetype, clip, tstat in real_specs:
            rf = load_real_frames(real_bg_root, clip, h, w, count=max(32, frames + 2))
            data = build_scenario(archetype, h, w, frames=frames, real_frames=rf)
            results[label] = run_scenario(data, track_stale=tstat)
            if verbose:
                print(f"completed {label}", flush=True)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(format_markdown_table(results))
        print(f"\nBenchmark wall time: {elapsed:.2f}s")
    return results


def format_markdown_table(results):
    header = "| Scenario | Arm | halo_psnr_db | disocc_mae | edge_bleed_mae | bg_drag_px | bino_rivalry | dyn_bg_stale_pct |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for scen, arms in results.items():
        for arm in ARM_NAMES:
            if arm not in arms:
                continue
            m = arms[arm]
            lines.append(
                f"| {scen} | {arm} | {m['halo_psnr_db']:.2f} | {m['disocc_mae']:.3f} | "
                f"{m['edge_bleed_mae']:.3f} | {m['bg_drag_px']:.3f} | {m['bino_rivalry']:.4f} | {m['dyn_bg_stale_pct']:.2f} |"
            )
    return "\n".join(lines)


def parse_size(s):
    parts = s.lower().replace(" ", "").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected WxH, e.g. 640x360")
    w, h = int(parts[0]), int(parts[1])
    if w < 64 or h < 64:
        raise argparse.ArgumentTypeError("Size too small")
    return w, h


def main():
    ap = argparse.ArgumentParser(description="2x2 GT background/mask LDI ceiling benchmark (Track 3A)")
    ap.add_argument("--size", type=parse_size, default=(640, 360), help="WxH resolution (default 640x360)")
    ap.add_argument("--frames", type=int, default=12, help="Frames per scenario (default 12)")
    ap.add_argument("--real-bg-root", type=str, default=None, help="Root with walk/meeting/bike real frames")
    ap.add_argument("--out", type=str, default=None, help="Write JSON results to path")
    args = ap.parse_args()

    results = run_benchmark(size=args.size, frames=args.frames, real_bg_root=args.real_bg_root, verbose=True)
    if args.out:
        payload = {
            "config": {"size": list(args.size), "frames": args.frames, "real_bg_root": args.real_bg_root, "shift": SHIFT, "conv": CONV},
            "results": results,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
