"""PiliVR R5 Unified Training, Ablation & Hardware-Faithful QAT Engine.
Supports:
  - Stage 2 controlled ablations (A1: frozen ViT + r4_coupled, A2: unfreeze-4 + r4_coupled, A3: unfreeze-4 + r5_convgru)
  - Stage 3 full end-to-end joint training (no cross-stage weight stitching, zero R3 circular anchor!)
  - Stage 4 hardware-faithful QAT (Per-Channel Conv W8 + Per-Tensor Linear W8 + 24x U8 Attention K/V + A16)
  - Comprehensive Dev & Final Held-Out (NYU-654 + TUM-19) FP32 & QAT-simulated evaluation
  - Probe export (probe.npz) for bit-exact PyTorch <-> ONNX parity check
"""
import os, sys, json, time, math, random, copy, argparse, glob
from pathlib import Path
from collections import defaultdict

os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false', USE_TF='0')

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from transformers import AutoModelForDepthEstimation

from r5_model import R5TemporalHead, DA2BackboneQAT, decay_r1

cv.setNumThreads(1)
H, W = 294, 518

# Balanced video domain sampling weights (prevents Sports/Vlog/HowTo from drowning Anime/Dance/Stage/HUD)
DOMAIN_WEIGHTS = {
    'Animation': 0.14,
    'MusicVideo': 0.12,
    'LiveMusic': 0.11,
    'Gaming': 0.13,
    'TelevisionClip': 0.09,
    'HDR': 0.08,
    'Vlog': 0.09,
    'Sports': 0.08,
    'CoverSong': 0.06,
    'HowTo': 0.04,
    'Lecture': 0.03,
    'NewsClip': 0.03,
}

# ---------------------------------------------------------------------------
# Augmentations: HUD/Danmaku/Subtitles, Stage Strobe/Dark Noise, Anime Cel/On-2s
# ---------------------------------------------------------------------------
def make_hud_overlay(h, w, rng, frame_idx=0, mode='random'):
    """Generate realistic RGBA HUD/subtitle/danmaku/minimap overlay in [0,1] (4, H, W)."""
    z = np.zeros((h, w, 4), np.uint8)
    kind = mode if mode != 'random' else rng.choice(['game_hud', 'subtitle_danmaku', 'live_badge', 'mixed'])

    if kind in ('game_hud', 'mixed'):
        # Top-left or top-right health/mana bars
        x0 = rng.randint(8, 30) if rng.random() < 0.5 else rng.randint(w - 190, w - 165)
        y0 = rng.randint(8, 28)
        bw = rng.randint(120, 165)
        cv.rectangle(z, (x0, y0), (x0 + bw, y0 + 26), (18, 24, 38, rng.randint(190, 235)), -1)
        fill1 = int(bw * rng.uniform(0.35, 0.92))
        col1 = (rng.randint(40, 240), rng.randint(120, 235), rng.randint(60, 180), 250)
        cv.rectangle(z, (x0 + 5, y0 + 5), (x0 + max(10, fill1), y0 + 13), col1, -1)
        cv.rectangle(z, (x0 + 5, y0 + 16), (x0 + max(10, int(fill1 * 0.7)), y0 + 21), (245, 190, 80, 245), -1)
        # Minimap circle
        cx = w - rng.randint(36, 52) if x0 < w // 2 else rng.randint(36, 52)
        cy = rng.randint(36, 56) if rng.random() < 0.6 else h - rng.randint(38, 52)
        rad = rng.randint(24, 34)
        cv.circle(z, (cx, cy), rad, (42, 54, 68, 205), -1)
        cv.circle(z, (cx, cy), rad, (220, 225, 232, 240), 2)
        cv.drawMarker(z, (cx + rng.randint(-6, 6), cy + rng.randint(-6, 6)), (120, 240, 140, 255), cv.MARKER_CROSS, 14, 2)

    if kind in ('subtitle_danmaku', 'mixed'):
        # Bottom subtitle with dark outline
        txt = rng.choice(['SUBTITLE  01:24', 'NEXT STAGE >>', 'PLAYER 1 READY', 'LIVE  1080P 60'])
        tx = rng.randint(90, 185)
        ty = rng.randint(h - 32, h - 14)
        cv.putText(z, txt, (tx, ty), cv.FONT_HERSHEY_DUPLEX, 0.68, (20, 20, 20, 250), 4, cv.LINE_AA)
        cv.putText(z, txt, (tx, ty), cv.FONT_HERSHEY_DUPLEX, 0.68, (250, 250, 250, 255), 2, cv.LINE_AA)
        # Moving danmaku comment across top region (shifts horizontally per frame!)
        dx = (w - 40 - frame_idx * rng.randint(12, 22)) % (w + 140) - 70
        dy = rng.randint(24, 92)
        cv.putText(z, 'WWW 666666 NICE!', (int(dx), dy), cv.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15, 230), 3, cv.LINE_AA)
        cv.putText(z, 'WWW 666666 NICE!', (int(dx), dy), cv.FONT_HERSHEY_SIMPLEX, 0.62, (255, 245, 210, 250), 1, cv.LINE_AA)

    if kind == 'live_badge':
        cv.rectangle(z, (14, 14), (105, 38), (220, 35, 45, 235), -1)
        cv.putText(z, 'LIVE', (28, 32), cv.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255, 255), 2, cv.LINE_AA)
        cv.rectangle(z, (w - 135, 14), (w - 14, 38), (20, 20, 28, 195), -1)
        cv.putText(z, '12.4K', (w - 122, 32), cv.FONT_HERSHEY_DUPLEX, 0.55, (235, 240, 245, 255), 1, cv.LINE_AA)

    return z


def make_fixed_test_hud(h, w, variant=0):
    """Deterministic unseen HUD pattern (never used in random train pool) for dev evaluation."""
    z = np.zeros((h, w, 4), np.uint8)
    if variant == 0:
        cv.rectangle(z, (340, 12), (506, 36), (18, 25, 40, 225), -1)
        cv.rectangle(z, (346, 18), (470, 25), (245, 115, 78, 250), -1)
        cv.circle(z, (42, 44), 28, (64, 80, 88, 205), -1)
        cv.circle(z, (42, 44), 25, (240, 230, 188, 255), 2)
        cv.putText(z, 'Depth  02:18', (150, 272), cv.FONT_HERSHEY_DUPLEX, 0.85, (28, 28, 28, 255), 4, cv.LINE_AA)
        cv.putText(z, 'Depth  02:18', (150, 272), cv.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255, 255), 2, cv.LINE_AA)
    return torch.from_numpy(z).permute(2, 0, 1).float() / 255.0


def apply_video_augs(rgb_f, d, v, w, flow, vis, domain, rng):
    """Apply domain-aware augmentations to RGB ONLY while preserving clean teacher targets.
    rgb_f: (T, 3, H, W) float [0,1] on GPU. Returns (rgb_aug, hud_mask, ms_tensor).
    """
    T = rgb_f.shape[0]
    dev = rgb_f.device
    im = rgb_f.clone()
    hud_mask = torch.zeros((T, H, W), device=dev, dtype=torch.float32)

    # 1. Realistic variable framerate / cadence schedule (including 60fps 17ms & near-80ms & occasional scene-cut reset!)
    r_fps = rng.random()
    if r_fps < 0.35:
        ms = [0.0] + [rng.uniform(30.0, 36.0) for _ in range(T - 1)]  # 30fps
    elif r_fps < 0.60:
        ms = [0.0] + [rng.uniform(15.5, 18.5) for _ in range(T - 1)]  # 60fps (fixes ms=17 quantization spike!)
    elif r_fps < 0.78:
        ms = [0.0] + [rng.choice([33.3, 50.0, 41.7]) for _ in range(T - 1)]  # 24fps / 3:2 pulldown
    else:
        ms = [0.0] + [rng.choice([16.7, 33.3, 50.0, 66.7, 78.0, 110.0]) for _ in range(T - 1)]  # drop/reset mix

    # 2. Synthetic HUD / Danmaku / Subtitle overlay (higher prob on Gaming/Animation/LiveMusic)
    p_hud = 0.48 if domain in ('Gaming', 'LiveMusic', 'Animation') else 0.22
    if rng.random() < p_hud:
        mode = rng.choice(['game_hud', 'subtitle_danmaku', 'live_badge', 'mixed'])
        seed_base = rng.randint(0, 100000)
        zs = []
        for t in range(T):
            trng = random.Random(seed_base)  # same static HUD layout across clip, moving danmaku via frame_idx=t
            zs.append(make_hud_overlay(H, W, trng, frame_idx=t, mode=mode))
        zt = torch.from_numpy(np.stack(zs)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        alpha = zt[:, 3:4]
        im = im * (1.0 - alpha) + zt[:, :3] * alpha
        hud_mask = alpha[:, 0]

    # 3. Stage strobe / exposure flicker / dark-noise invariance (attacks LiveMusic +11.96% regression!)
    p_strobe = 0.42 if domain in ('LiveMusic', 'MusicVideo', 'HDR', 'TelevisionClip') else 0.16
    if rng.random() < p_strobe:
        # Per-frame brightness & colored spotlight jitter
        gains = torch.tensor([math.exp(rng.uniform(-0.38, 0.32)) for _ in range(T)], device=dev).view(T, 1, 1, 1)
        tint = torch.tensor([rng.uniform(0.86, 1.16) for _ in range(3)], device=dev).view(1, 3, 1, 1)
        im = (im * gains * tint).clamp(0.0, 1.0)
        if rng.random() < 0.55:
            # Low-light dark shot + Gaussian sensor noise
            dark_gain = rng.uniform(0.45, 0.80)
            noise_std = rng.uniform(0.008, 0.032)
            im = (im * dark_gain + torch.randn_like(im) * noise_std).clamp(0.0, 1.0)

    # 4. Anime cel-posterization (preserves sharp color flats & outlines)
    p_toon = 0.28 if domain == 'Animation' else 0.08
    if rng.random() < p_toon:
        levels = rng.choice([6.0, 8.0, 10.0, 12.0])
        im = (im * levels).round() / levels

    return im, hud_mask, torch.tensor(ms, device=dev, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Differentiable Losses (SSI + Edge + Multi-Range Rank + Vel + Anti-Lag + Player-Proxy)
# ---------------------------------------------------------------------------
def wm(x, w):
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def charbonnier(x, c=0.015):
    return (x * x + c * c).sqrt() - c


def fit_affine_shared(x, y, w):
    """Clip-shared robust scale+shift fit of prediction x to target y (never cheats per-frame scale!)."""
    sl = (slice(None), slice(None, None, 3), slice(None, None, 3))
    xs, ys, ws = x[sl], y[sl], w[sl]
    mx = wm(xs, ws)
    my = wm(ys, ws)
    var = wm((xs - mx) ** 2, ws)
    cov = wm((xs - mx) * (ys - my), ws)
    a = (cov / var.clamp_min(1e-6)).clamp(1e-4, 50.0)
    b = my - a * mx
    return a, b


def warp_seq(x, grid):
    return F.grid_sample(x[:, None], grid, align_corners=True, mode='bilinear', padding_mode='border')[:, 0]


def player_proxy_disp(depth_seq, gamma=1.45):
    """Differentiable proxy of PiliVR TemporalDepthStabilizer + depth_normalization (p3..p97 + power-law remap).
    Scale-invariant: shrinking depth span gives ZERO cheating benefit!
    """
    # Subsample 4x4 for fast differentiable quantile estimation per frame, smoothed temporally like player EMA
    sub = depth_seq[:, ::4, ::4].reshape(depth_seq.shape[0], -1)
    q_lo = torch.quantile(sub, 0.03, dim=1)
    q_hi = torch.quantile(sub, 0.97, dim=1)
    # Smooth causal EMA over p3/p97 mimicking TemporalDepthStabilizer (alpha=0.25)
    lo_s, hi_s = [q_lo[0]], [q_hi[0]]
    for t in range(1, len(q_lo)):
        lo_s.append(0.75 * lo_s[-1] + 0.25 * q_lo[t])
        hi_s.append(0.75 * hi_s[-1] + 0.25 * q_hi[t])
    lo_t = torch.stack(lo_s).view(-1, 1, 1)
    hi_t = torch.stack(hi_s).view(-1, 1, 1)
    span = (hi_t - lo_t).clamp_min(0.05)
    norm = ((depth_seq - lo_t) / span).clamp(0.0, 1.0)
    # Near-field power-law remap (high slope near foreground = where stereo flicker & jelly hurt most!)
    disp = 1.0 - (1.0 - norm).clamp_min(1e-5).pow(gamma)
    return disp


def compute_video_loss(y, d_raw, batch, xy, flow_scale):
    """Compute full R5 multi-objective loss on a video clip (T, H, W) — ZERO R3 circular anchor!"""
    d, v, w = batch['d'], batch['v'], batch['w']
    vis, flow, hud_mask = batch['vis'], batch['flow'], batch['hud_mask']
    lum = batch['lum']
    ref = 0.78 * d + 0.22 * v

    a, b0 = fit_affine_shared(y, ref, w)
    s = y * a + b0
    a_r, b_r = fit_affine_shared(d_raw, ref, w)
    s_raw = d_raw * a_r + b_r

    # 1. Spatial SSI (85% temporal output + 15% single-frame DPT so frame-0 & backbone stay sharp)
    spatial_w = w * (1.0 + 1.0 * hud_mask)
    l_ssi = 0.85 * wm(charbonnier(s - ref, 0.015), spatial_w) + 0.15 * wm(charbonnier(s_raw - ref, 0.015), spatial_w)

    # 2. Multi-scale gradient / contour sharpness loss (against sharper DA3-Base teacher d)
    l_edge = 0.0
    for factor in (1, 2, 4):
        ds_z = s if factor == 1 else F.avg_pool2d(s[:, None], factor)[:, 0]
        dt_z = d if factor == 1 else F.avg_pool2d(d[:, None], factor)[:, 0]
        dl_z = lum if factor == 1 else F.avg_pool2d(lum[:, None], factor)[:, 0]
        dw_z = w if factor == 1 else F.avg_pool2d(w[:, None], factor)[:, 0]
        for (gs, gt, gl, pw) in [
            (ds_z[..., 1:] - ds_z[..., :-1], dt_z[..., 1:] - dt_z[..., :-1], dl_z[..., 1:] - dl_z[..., :-1], torch.minimum(dw_z[..., 1:], dw_z[..., :-1])),
            (ds_z[:, 1:, :] - ds_z[:, :-1, :], dt_z[:, 1:, :] - dt_z[:, :-1, :], dl_z[:, 1:, :] - dl_z[:, :-1, :], torch.minimum(dw_z[:, 1:, :], dw_z[:, :-1, :])),
        ]:
            hit = (gt.abs() > 0.016) & (gl.abs() > 0.025)
            l_edge = l_edge + wm((gs - gt).abs(), pw * (1.0 + 3.0 * hit.float())) / 6.0

    # 3. Multi-range local occlusion ranking loss (3px fine contour + 9px occlusion boundary)
    l_rank = 0.0
    for step_px, tau, margin in ((3, 0.03, 0.025), (9, 0.04, 0.040)):
        for ax in (1, 2):
            dd = d.narrow(ax, step_px, d.shape[ax] - step_px) - d.narrow(ax, 0, d.shape[ax] - step_px)
            dv = v.narrow(ax, step_px, v.shape[ax] - step_px) - v.narrow(ax, 0, v.shape[ax] - step_px)
            dl = lum.narrow(ax, step_px, lum.shape[ax] - step_px) - lum.narrow(ax, 0, lum.shape[ax] - step_px)
            ds = s.narrow(ax, step_px, s.shape[ax] - step_px) - s.narrow(ax, 0, s.shape[ax] - step_px)
            pw = torch.minimum(w.narrow(ax, step_px, w.shape[ax] - step_px), w.narrow(ax, 0, w.shape[ax] - step_px))
            keep = (dd.abs() > 0.055) & (dv.abs() > 0.040) & (dd * dv > 0) & (dl.abs() > 0.04)
            score = ds * dd.sign()
            l_rank = l_rank + wm(tau * F.softplus((margin - score) / tau), pw * keep.float()) / 4.0

    # 4. Teacher-anchored 1-hop + 2-hop temporal velocity consistency
    grid = xy + flow * flow_scale
    wt = vis * torch.minimum(w[1:], warp_seq(w[:-1], grid))
    v_vel = v[1:] - warp_seq(v[:-1], grid)
    s_vel = s[1:] - warp_seq(s[:-1], grid)
    l_vel = wm(charbonnier(s_vel - v_vel, 0.006), wt)

    # 2-hop consistency on T >= 3 (kills slow hidden-state drift over long shots!)
    if s.shape[0] >= 3:
        # Compose 2-step flow: sample flow[t-2] at xy + flow[t-1]
        fl_prev_warped = F.grid_sample(flow[:-1].permute(0, 3, 1, 2), grid[1:], align_corners=True, mode='bilinear', padding_mode='border').permute(0, 2, 3, 1)
        grid2 = xy + (flow[1:] + fl_prev_warped) * flow_scale
        vis2 = vis[1:] * warp_seq(vis[:-1], grid[1:])
        wt2 = (vis2 > 0.8).float() * torch.minimum(w[2:], warp_seq(w[:-2], grid2))
        s_vel2 = s[2:] - warp_seq(s[:-2], grid2)
        v_vel2 = v[2:] - warp_seq(v[:-2], grid2)
        l_vel = l_vel + 0.35 * wm(charbonnier(s_vel2 - v_vel2, 0.008), wt2)

    # 5. EXPLICIT ANTI-LAG / DISOCCLUSION RELEASE LOSS (Fixes R3/R4's 0.31-0.49 motion lag!)
    # Where pixels are disoccluded (1 - vis) OR depth genuinely jumps in image space (|ref[t]-ref[t-1]| > 0.08),
    # demand fast tracking of current frame's ref[t] AND accurate signed delta (s[t]-s[t-1])!
    disocc = (1.0 - vis) * w[1:]
    gt_img_dt = ref[1:] - ref[:-1]
    dyn_mask = (gt_img_dt.abs() > 0.08).float() * w[1:] * w[:-1]
    l_disocc = wm(charbonnier(s[1:] - ref[1:], 0.015), disocc + 1.5 * dyn_mask)
    s_img_dt = s[1:] - s[:-1]
    # Direct dynamic transition velocity matching (prevents ConvGRU from damping foreground motion!)
    l_motion = wm(charbonnier(s_img_dt - gt_img_dt, 0.015), dyn_mask)

    # 6. DIFFERENTIABLE PLAYER-PROXY STEREO LOSS (Directly optimizes post-remap p3..p97 stereo residual!)
    disp_s = player_proxy_disp(y)
    disp_v = player_proxy_disp(v.detach())
    disp_vel_s = disp_s[1:] - warp_seq(disp_s[:-1], grid)
    disp_vel_v = disp_v[1:] - warp_seq(disp_v[:-1], grid)
    l_player = wm(charbonnier(disp_vel_s - disp_vel_v, 0.004), wt)

    # 7. Mild flat-interior curvature guard (prevents background wobble without flattening faces)
    def bend(z):
        return (z[:, 1:-1, :-2] - 2 * z[:, 1:-1, 1:-1] + z[:, 1:-1, 2:]).abs() + (z[:, :-2, 1:-1] - 2 * z[:, 1:-1, 1:-1] + z[:, 2:, 1:-1]).abs()
    low = (bend(lum) < 0.045) & (bend(d) < 0.008) & (bend(v) < 0.008)
    l_flat = wm(F.relu(bend(s) - 0.004), low.float() * w[:, 1:-1, 1:-1])

    # 8. Scale-gauge regularizer (prevents AdamW weight_decay from shrinking arbitrary SSI depth magnitude; NOT an R3 anchor!)
    span_raw = (torch.quantile(d_raw[:, ::5, ::5], 0.95) - torch.quantile(d_raw[:, ::5, ::5], 0.05)).clamp_min(0.1)
    l_gauge = ((span_raw / 5.0) - 1.0).square()

    total = (
        1.00 * l_ssi
        + 0.45 * l_edge
        + 0.35 * l_rank
        + 0.90 * l_vel
        + 0.65 * l_disocc
        + 0.55 * l_motion
        + 1.20 * l_player
        + 0.10 * l_flat
        + 0.025 * l_gauge
    )
    return total, dict(
        ssi=float(l_ssi.detach()), edge=float(l_edge.detach()), rank=float(l_rank.detach()),
        vel=float(l_vel.detach()), motion=float(l_motion.detach()), player=float(l_player.detach()),
    )


def compute_rgbd_loss(y, d_raw, z_meters, is_sequence=True):
    """Measured RGB-D supervision (NYU & TUM): SSI + edge + multi-range local ranking + dynamic motion change!"""
    valid = ((z_meters > 0.35) & (z_meters < 7.5)).float()
    g = z_meters.clamp(0.35, 7.5).reciprocal()
    a, b0 = fit_affine_shared(y, g, valid)
    s = y * a + b0
    a_r, b_r = fit_affine_shared(d_raw, g, valid)
    s_raw = d_raw * a_r + b_r

    l_ssi = 0.85 * wm(charbonnier(s - g, 0.015), valid) + 0.15 * wm(charbonnier(s_raw - g, 0.015), valid)

    # Multi-range local occlusion ranking (3px & 9px matching TUM edge_order!)
    l_rank = 0.0
    for step_px in (3, 9):
        for ax in (1, 2):
            dg = g.narrow(ax, step_px, g.shape[ax] - step_px) - g.narrow(ax, 0, g.shape[ax] - step_px)
            ds = s.narrow(ax, step_px, s.shape[ax] - step_px) - s.narrow(ax, 0, s.shape[ax] - step_px)
            v_ok = valid.narrow(ax, step_px, valid.shape[ax] - step_px) * valid.narrow(ax, 0, valid.shape[ax] - step_px)
            keep = (v_ok > 0.5) & (dg.abs() > 0.055)
            margin = (dg.abs() * 0.35).clamp(0.02, 0.08)
            weight = keep.float() * (1.0 + (dg.abs() > 0.15).float())
            l_rank = l_rank + wm(0.015 * F.softplus((margin - dg.sign() * ds) / 0.015), weight) / 4.0

    # Temporal change supervision on TUM sequences (directly improves motion_projection & kills temporal lag!)
    l_temp = 0.0
    if is_sequence and y.shape[0] > 1:
        v_pair = valid[1:] * valid[:-1]
        dg_t = g[1:] - g[:-1]
        ds_t = s[1:] - s[:-1]
        # High weight on genuine depth changes (anti-lag!) + weight on stable regions (anti-jitter!)
        chg_w = v_pair * (1.0 + 3.0 * (dg_t.abs() > 0.04).float())
        l_temp = wm(charbonnier(ds_t - dg_t, 0.010), chg_w)

    total = 1.00 * l_ssi + 0.35 * l_rank + (0.65 * l_temp if is_sequence else 0.0)
    return total


# ---------------------------------------------------------------------------
# Data Pool Manager (Streams smoothly from SSD on Colab without OOM)
# ---------------------------------------------------------------------------
class R5DatasetPool:
    def __init__(self, raw_dir='r5_raw', prep_dir='r5_prepared', nyu_dir='nyu', tum_dir='depth_gt', tracks_dir='tracks'):
        self.raw_dir = Path(raw_dir)
        self.prep_dir = Path(prep_dir)
        self.nyu_dir = Path(nyu_dir)
        self.tum_dir = Path(tum_dir)
        self.tracks_dir = Path(tracks_dir)

        self.train_by_dom = defaultdict(list)
        self.dev_videos = []
        for meta_p in sorted(self.prep_dir.glob('*.json')):
            info = json.loads(meta_p.read_text())
            stem = info['clip']
            if not (self.raw_dir / f"{stem}.npz").exists() or not (self.prep_dir / f"{stem}.npz").exists():
                continue
            if info['split'] == 'train':
                self.train_by_dom[info['domain']].append(info)
            elif info['split'] == 'dev':
                self.dev_videos.append(info)

        self.avail_doms = [d for d in DOMAIN_WEIGHTS if len(self.train_by_dom[d]) > 0]
        self.dom_probs = np.array([DOMAIN_WEIGHTS[d] for d in self.avail_doms], dtype=np.float64)
        self.dom_probs /= self.dom_probs.sum()

        # NYU train & dev shards
        self.nyu_train = sorted(self.nyu_dir.glob('train*.npz'))
        self.nyu_dev = sorted(self.nyu_dir.glob('dev*.npz'))
        self.nyu_test = sorted(self.nyu_dir.glob('test*.npz'))

        # TUM splits
        self.tum_splits = json.loads(Path('splits_gt.json').read_text()) if Path('splits_gt.json').exists() else {}
        self.tum_train = [n for n, _ in self.tum_splits.get('train', []) if (self.tum_dir / f"{n}.npz").exists()]
        self.tum_dev = [n for n, _ in self.tum_splits.get('dev', []) if (self.tum_dir / f"{n}.npz").exists()]

        print(f"Dataset ready: train_vid={sum(len(v) for v in self.train_by_dom.values())} across {len(self.avail_doms)} doms, "
              f"dev_vid={len(self.dev_videos)}, nyu_tr={len(self.nyu_train)} shards, tum_tr={len(self.tum_train)}, tum_dev={len(self.tum_dev)}", flush=True)

    def sample_video(self, rng, seq_len=12, device='cuda'):
        dom = rng.choices(self.avail_doms, weights=self.dom_probs.tolist(), k=1)[0]
        info = rng.choice(self.train_by_dom[dom])
        stem = info['clip']
        with np.load(self.raw_dir / f"{stem}.npz") as zr, np.load(self.prep_dir / f"{stem}.npz") as zp:
            n = len(zr['rgb'])
            max_start = max(0, n - seq_len)
            s0 = rng.randint(0, max_start)
            idx = np.arange(s0, s0 + seq_len)
            rgb = zr['rgb'][idx].copy()
            d = zp['d'][idx].astype(np.float32).copy()
            v = zp['v'][idx].astype(np.float32).copy()
            w = zp['w'][idx].astype(np.float32).copy()
            flow = zp['flow'][s0:s0 + seq_len - 1].astype(np.float32).copy()
            vis = zp['vis'][s0:s0 + seq_len - 1].astype(np.float32).copy()

        # Anime on-2s repeated-frame cadence augmentation (exact zero-flow on held frames!)
        p_hold = 0.28 if dom == 'Animation' else 0.08
        if rng.random() < p_hold:
            for t in range(1, seq_len, 2):
                rgb[t] = rgb[t - 1]
                d[t] = d[t - 1]
                v[t] = v[t - 1]
                w[t] = w[t - 1]
                flow[t - 1] = 0.0
                vis[t - 1] = 1.0
                if t + 1 < seq_len:
                    # Flow from t+1 -> t equals original 2-step or keep masked out on jump transition
                    vis[t] = 0.0

        # Random horizontal flip (50%)
        if rng.random() < 0.5:
            rgb = rgb[:, :, ::-1].copy()
            d = d[:, :, ::-1].copy()
            v = v[:, :, ::-1].copy()
            w = w[:, :, ::-1].copy()
            vis = vis[:, :, ::-1].copy()
            flow = flow[:, :, ::-1].copy()
            flow[..., 0] = -flow[..., 0]

        rgb_t = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        d_t = torch.from_numpy(d).to(device)
        v_t = torch.from_numpy(v).to(device)
        w_t = torch.from_numpy(w).to(device)
        flow_t = torch.from_numpy(flow).to(device)
        vis_t = torch.from_numpy(vis).to(device)

        rgb_aug, hud_mask, ms_t = apply_video_augs(rgb_t, d_t, v_t, w_t, flow_t, vis_t, dom, rng)
        lum = rgb_t[:, 0] * 0.299 + rgb_t[:, 1] * 0.587 + rgb_t[:, 2] * 0.114  # clean luminance for edge weighting!
        return dict(rgb=rgb_aug, rgb_clean=rgb_t, d=d_t, v=v_t, w=w_t, flow=flow_t, vis=vis_t, lum=lum, hud_mask=hud_mask, ms=ms_t, domain=dom)

    def sample_tum(self, rng, seq_len=12, device='cuda'):
        scene = rng.choice(self.tum_train)
        with np.load(self.tum_dir / f"{scene}.npz") as z:
            n = len(z['rgb'])
            s0 = rng.randint(0, max(0, n - seq_len))
            rgb = z['rgb'][s0:s0 + seq_len]
            depth = z['z'][s0:s0 + seq_len].astype(np.float32) / 5000.0
            ts = z['timestamps'][s0:s0 + seq_len, 0]
            dt = np.diff(ts) * 1000.0
            ms = np.r_[0.0, np.clip(dt, 10.0, 120.0)].astype(np.float32)
        if rng.random() < 0.5:
            rgb = rgb[:, :, ::-1].copy()
            depth = depth[:, :, ::-1].copy()
        rgb_t = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        if rng.random() < 0.25:
            # Mild exposure/color jitter on TUM too
            g = math.exp(rng.uniform(-0.22, 0.22))
            rgb_t = (rgb_t * g).clamp(0.0, 1.0)
        return dict(rgb=rgb_t, z=torch.from_numpy(depth).to(device), ms=torch.from_numpy(ms).to(device))

    def sample_nyu(self, rng, batch_imgs=8, device='cuda'):
        shard = rng.choice(self.nyu_train)
        with np.load(shard) as z:
            n = len(z['rgb'])
            idx = rng.sample(range(n), min(batch_imgs, n))
            rgb = z['rgb'][idx]
            depth = z['z'][idx].astype(np.float32) / 5000.0
        if rng.random() < 0.5:
            rgb = rgb[:, :, ::-1].copy()
            depth = depth[:, :, ::-1].copy()
        rgb_t = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        # ms=0 -> tests frame-0 single-frame spatial accuracy!
        ms = torch.zeros(len(idx), device=device, dtype=torch.float32)
        return dict(rgb=rgb_t, z=torch.from_numpy(depth).to(device), ms=ms)


# ---------------------------------------------------------------------------
# Unified Evaluation (Dev Suite + Full Held-Out NYU-654 & TUM-19)
# ---------------------------------------------------------------------------
def eval_gt_sequence(pred, z_u16, static=False, rgb=None, tracks=None):
    """Exact same metric definition as r3_depth_1224/gt_metrics.py + motion_truth.py for 100% apples-to-apples!"""
    p = pred[:, ::3, ::3].astype('f')
    depth = z_u16[:, ::3, ::3].astype('f') / 5000.0
    valid = (depth > 0.3) & (depth < 8.0)
    target = np.reciprocal(depth.clip(0.3, 8.0))
    q = p[valid].astype('d'); g = target[valid].astype('d')
    a = ((q - q.mean()) * (g - g.mean())).mean() / max(1e-12, q.var())
    q0 = (p - q.mean()) * np.float32(a) + np.float32(g.mean())
    errors = np.abs(q0 - target)[valid]

    rng = np.random.default_rng(20261224)
    ii = rng.integers(0, p.shape[1] * p.shape[2], (len(p), 4096))
    jj = rng.integers(0, p.shape[1] * p.shape[2], (len(p), 4096))
    def at(x, k): return np.take_along_axis(x.reshape(len(x), -1), k, axis=1)
    hi, lo = at(target, ii), at(target, jj)
    pairs = at(valid, ii) & at(valid, jj) & (np.maximum(hi, lo) > 1.1 * np.minimum(hi, lo))
    rank = ((at(p, ii) - at(p, jj)) * (hi - lo) > 0)[pairs]

    # 9px edge order (matching motion_truth.py!)
    n_e = right_e = 0
    for axis in (1, 2):
        sl = [slice(None), slice(None, None, 3), slice(None, None, 3)]
        sl[axis] = slice(None, -9, 3)
        sr = sl.copy(); sr[axis] = slice(9, None, 3)
        za, zb = z_u16[tuple(sl)].astype('f'), z_u16[tuple(sr)].astype('f')
        dp = pred[tuple(sl)] - pred[tuple(sr)]
        ok_e = (za >= 1750) & (zb >= 1750) & (za <= 35000) & (zb <= 35000) & (np.maximum(za, zb) > 1.2 * np.minimum(za, zb))
        n_e += int(ok_e.sum())
        right_e += int(((dp[ok_e] * (zb[ok_e] - za[ok_e])) > 0).sum())

    res = dict(
        inv_mae=float(errors.mean()),
        order_pct=float(rank.mean() * 100.0),
        edge_order=float(right_e / max(1, n_e) * 100.0),
    )

    if tracks is not None and len(tracks) > 0:
        z6 = z_u16[:, ::6, ::6].astype('f') / 5000.0
        ok6 = (z6 > 0.3) & (z6 < 8.0)
        x6 = pred[:, ::6, ::6][ok6].astype('d')
        y6 = (1.0 / z6[ok6]).astype('d')
        sc6 = np.mean((x6 - x6.mean()) * (y6 - y6.mean())) / max(1e-12, x6.var())
        fi, r, c, vv, uu = tracks[:, :5].astype(int).T
        gt_d = tracks[:, 5]
        delta = sc6 * (pred[fi, r, c] - pred[fi - 4, vv, uu])
        res['motion_dir'] = float((delta * gt_d > 0).mean() * 100.0)
        res['motion_proj'] = float((delta * gt_d).sum() / max(1e-12, np.square(gt_d).sum()))
        res['motion_mae'] = float(np.abs(delta - gt_d).mean())

    if static and rgb is not None:
        rgb3 = rgb[:, ::3, ::3].astype('f')
        chg = np.abs(np.diff(rgb3, axis=0)).mean(3)
        dif = np.diff(depth, axis=0)
        ok_s = valid[1:] & valid[:-1]
        stable = ok_s & (np.abs(dif) < 0.018) & (chg < 7.0)
        motion = ok_s & (np.abs(dif) > 0.35) & (chg > 18.0)
        delta_q = np.diff(q0, axis=0); gt_q = np.diff(target, axis=0)
        res['stationary_mae'] = float(np.abs(delta_q[stable]).mean())
        ev = delta_q[motion] * np.sign(gt_q[motion])
        res['transition_strength'] = float(ev.mean() / max(1e-6, np.abs(gt_q[motion]).mean()))
        res['transition_order'] = float((ev > 0).mean() * 100.0)
    return res


@torch.no_grad()
def stream_predict(bb, head, rgb_u8, ms_np, device='cuda', chunk=16):
    """Run causal full-sequence inference at native 294x518 with exact FP32 state feedback."""
    bb.eval(); head.eval()
    T = len(rgb_u8)
    h = torch.zeros((1, 16, 21, 37), device=device, dtype=torch.float32)
    outs = []
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    for i in range(0, T, chunk):
        im = torch.from_numpy(rgb_u8[i:i + chunk]).to(device).permute(0, 3, 1, 2).float() / 255.0
        ms = torch.from_numpy(ms_np[i:i + chunk]).to(device).float()
        with torch.autocast('cuda', dtype=amp_dtype):
            f, g, d = bb.forward_frames(im, half_res_out=False)
        y, h = head.sequence(f[None].float(), g[None].float(), d[None].float(), ms[None], initial=h)
        outs.append(y[0].cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_dev(bb, head, pool, xy, flow_scale, device='cuda', max_vid=48):
    """Comprehensive multi-domain Dev evaluation (NYU + TUM + Dev Videos + HUD + Strobe)."""
    bb.eval(); head.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    fixed_hud = make_fixed_test_hud(H, W, 0).to(device)

    # 1. NYU dev (single-frame spatial accuracy)
    nyu_maes, nyu_ords = [], []
    for sp in pool.nyu_dev:
        with np.load(sp) as z:
            rgb, depth = z['rgb'], z['z']
        pred = stream_predict(bb, head, rgb, np.zeros(len(rgb), np.float32), device=device, chunk=16)
        for p_i, z_i in zip(pred, depth):
            r = eval_gt_sequence(p_i[None], z_i[None])
            nyu_maes.append(r['inv_mae']); nyu_ords.append(r['order_pct'])

    # 2. TUM dev (3 sequences: 1_xyz, 2_desk, 3_sitting_static)
    tum_rows = {}
    for sc in pool.tum_dev:
        with np.load(pool.tum_dir / f"{sc}.npz") as z:
            rgb, depth, ts = z['rgb'][:128], z['z'][:128], z['timestamps'][:128, 0]
        dt = np.diff(ts) * 1000.0
        ms = np.r_[0.0, np.clip(dt, 10.0, 120.0)].astype(np.float32)
        tr_p = pool.tracks_dir / f"{sc}.npz"
        tracks = np.load(tr_p)['tracks'] if tr_p.exists() else None
        if tracks is not None:
            tracks = tracks[tracks[:, 0] < len(rgb)]
        pred = stream_predict(bb, head, rgb, ms, device=device, chunk=16)
        tum_rows[sc] = eval_gt_sequence(pred, depth, tracks=tracks)

    # 3. Dev Videos (up to max_vid balanced clips x 32 frames: SSI, edge order, player-proxy res, motion, HUD, strobe!)
    vids = pool.dev_videos[:max_vid]
    vid_metrics = defaultdict(list)
    for info in vids:
        stem = info['clip']
        with np.load(pool.raw_dir / f"{stem}.npz") as zr, np.load(pool.prep_dir / f"{stem}.npz") as zp:
            n = min(32, len(zr['rgb']))
            rgb = zr['rgb'][:n]
            d = torch.from_numpy(zp['d'][:n].astype(np.float32)).to(device)
            v = torch.from_numpy(zp['v'][:n].astype(np.float32)).to(device)
            w = torch.from_numpy(zp['w'][:n].astype(np.float32)).to(device)
            flow = torch.from_numpy(zp['flow'][:n - 1].astype(np.float32)).to(device)
            vis = torch.from_numpy(zp['vis'][:n - 1].astype(np.float32)).to(device)
        fps = max(15.0, min(60.0, float(info.get('fps', 30.0))))
        ms_np = np.array([0.0] + [1000.0 / fps] * (n - 1), dtype=np.float32)

        y_np = stream_predict(bb, head, rgb, ms_np, device=device, chunk=16)
        y = torch.from_numpy(y_np).to(device)
        ref = 0.78 * d + 0.22 * v
        a, b0 = fit_affine_shared(y, ref, w)
        s = y * a + b0

        grid = xy + flow * flow_scale
        wt = vis * torch.minimum(w[1:], warp_seq(w[:-1], grid))
        # Spatial SSI MAE
        vid_metrics['ssi_mae'].append(float(wm((s - ref).abs(), w)))
        # Player-proxy stereo temporal residual (warped)
        disp_y = player_proxy_disp(y)
        disp_v = player_proxy_disp(v)
        vid_metrics['player_res'].append(float(wm((disp_y[1:] - warp_seq(disp_y[:-1], grid)).abs(), wt)))
        vid_metrics['player_vel_err'].append(float(wm(((disp_y[1:] - warp_seq(disp_y[:-1], grid)) - (disp_v[1:] - warp_seq(disp_v[:-1], grid))).abs(), wt)))
        # Disocclusion / dynamic tracking accuracy
        dyn = ((1.0 - vis) + 1.5 * ((ref[1:] - ref[:-1]).abs() > 0.08).float()) * w[1:]
        vid_metrics['disocc_mae'].append(float(wm((s[1:] - ref[1:]).abs(), dyn)))
        # Span ratio (anti-collapse check)
        span = float(torch.quantile(y[:, ::5, ::5], 0.95) - torch.quantile(y[:, ::5, ::5], 0.05))
        vid_metrics['span'].append(span)

        # Unseen HUD + Stage-Strobe robustness on first 16 frames of first 12 clips
        if len(vid_metrics['hud_delta']) < 12:
            im16 = torch.from_numpy(rgb[:16]).to(device).permute(0, 3, 1, 2).float() / 255.0
            alpha = fixed_hud[3:4][None]
            im_hud = (im16 * (1.0 - alpha) + fixed_hud[:3][None] * alpha).clamp(0, 1)
            rgb_hud = (im_hud.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
            y_hud = torch.from_numpy(stream_predict(bb, head, rgb_hud, ms_np[:16], device=device, chunk=16)).to(device)
            delta_h = (y_hud - y[:16]).abs() * a
            vid_metrics['hud_delta'].append(float(wm(delta_h, alpha[0, 0][None].expand(16, -1, -1))))

            # Alternating +/-28% stage strobe brightness flicker
            gains = torch.tensor([1.28 if t % 2 else 0.72 for t in range(16)], device=device).view(16, 1, 1, 1)
            rgb_str = ((im16 * gains).clamp(0, 1).permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
            y_str = torch.from_numpy(stream_predict(bb, head, rgb_str, ms_np[:16], device=device, chunk=16)).to(device)
            vid_metrics['strobe_delta'].append(float(((y_str - y[:16]).abs() * a).mean()))

    summary = dict(
        nyu_inv_mae=float(np.mean(nyu_maes)),
        nyu_order_pct=float(np.mean(nyu_ords)),
        tum_inv_mae=float(np.mean([r['inv_mae'] for r in tum_rows.values()])),
        tum_order_pct=float(np.mean([r['order_pct'] for r in tum_rows.values()])),
        tum_edge_order=float(np.mean([r['edge_order'] for r in tum_rows.values()])),
        tum_motion_proj=float(np.mean([r['motion_proj'] for r in tum_rows.values() if 'motion_proj' in r])) if any('motion_proj' in r for r in tum_rows.values()) else 0.0,
        tum_motion_dir=float(np.mean([r['motion_dir'] for r in tum_rows.values() if 'motion_dir' in r])) if any('motion_dir' in r for r in tum_rows.values()) else 0.0,
        vid_ssi_mae=float(np.mean(vid_metrics['ssi_mae'])),
        vid_player_res=float(np.mean(vid_metrics['player_res'])),
        vid_player_vel_err=float(np.mean(vid_metrics['player_vel_err'])),
        vid_disocc_mae=float(np.mean(vid_metrics['disocc_mae'])),
        vid_hud_delta=float(np.mean(vid_metrics['hud_delta'])),
        vid_strobe_delta=float(np.mean(vid_metrics['strobe_delta'])),
        vid_span=float(np.mean(vid_metrics['span'])),
    )
    return summary


@torch.no_grad()
def evaluate_heldout_rgbd(bb, head, pool, device='cuda'):
    """Full held-out NYU Test (654 images) + 19 TUM Test/Fresh/Regression sequences (including 3_walking_static!)."""
    bb.eval(); head.eval()
    nyu_maes, nyu_ords = [], []
    for sp in pool.nyu_test:
        with np.load(sp) as z:
            rgb, depth = z['rgb'], z['z']
        pred = stream_predict(bb, head, rgb, np.zeros(len(rgb), np.float32), device=device, chunk=16)
        for p_i, z_i in zip(pred, depth):
            r = eval_gt_sequence(p_i[None], z_i[None])
            nyu_maes.append(r['inv_mae']); nyu_ords.append(r['order_pct'])

    tum_res = {}
    for split_name in ('fresh', 'regression', 'test'):
        for sc, _ in pool.tum_splits.get(split_name, []):
            fp = pool.tum_dir / f"{sc}.npz"
            if not fp.exists():
                continue
            with np.load(fp) as z:
                rgb, depth, ts = z['rgb'], z['z'], z['timestamps'][:, 0]
            dt = np.diff(ts) * 1000.0
            ms = np.r_[0.0, np.clip(dt, 10.0, 120.0)].astype(np.float32)
            tr_p = pool.tracks_dir / f"{sc}.npz"
            tracks = np.load(tr_p)['tracks'] if tr_p.exists() else None
            pred = stream_predict(bb, head, rgb, ms, device=device, chunk=16)
            tum_res[sc] = eval_gt_sequence(pred, depth, static=(sc == '3_walking_static'), rgb=rgb, tracks=tracks)
            tum_res[sc]['split'] = split_name

    return dict(
        nyu_test_654=dict(count=len(nyu_maes), inv_mae=float(np.mean(nyu_maes)), order_pct=float(np.mean(nyu_ords))),
        tum_19_mean=dict(
            count=len(tum_res),
            inv_mae=float(np.mean([r['inv_mae'] for r in tum_res.values()])),
            order_pct=float(np.mean([r['order_pct'] for r in tum_res.values()])),
            edge_order=float(np.mean([r['edge_order'] for r in tum_res.values()])),
            motion_proj=float(np.mean([r['motion_proj'] for r in tum_res.values() if 'motion_proj' in r])),
            motion_dir=float(np.mean([r['motion_dir'] for r in tum_res.values() if 'motion_dir' in r])),
            walking_static=tum_res.get('3_walking_static', {}),
        ),
        tum_per_scene=tum_res,
    )


@torch.no_grad()
def save_probe(bb, head, pool, out_path, device='cuda'):
    """Save 10-step variable-ms FP32 probe (depth + state) for bit-exact ONNX verification."""
    bb.eval(); head.eval()
    bb.set_qat(False, False, False, False)
    head.set_qat(False, False, False)
    info = pool.dev_videos[0]
    with np.load(pool.raw_dir / f"{info['clip']}.npz") as z:
        rgb = z['rgb'][:10]
    ms = np.array([0.0, 17.0, 33.0, 50.0, 67.0, 80.0, 85.0, 33.0, 33.0, 17.0], dtype=np.float32)
    h = torch.zeros((1, 16, 21, 37), device=device, dtype=torch.float32)
    depths, states = [], []
    for i in range(len(rgb)):
        im = torch.from_numpy(rgb[i:i+1]).to(device).permute(0, 3, 1, 2).float() / 255.0
        f, g, d = bb.forward_frames(im, half_res_out=False)
        beta = float(math.exp(-ms[i] / 180.0) if 0 < ms[i] <= 80 else 0.0)
        z_obs, a_obs = head.encode_obs(f.float(), g.float(), F.avg_pool2d(d[:, None].float(), 14, 14))
        out, h = head.step_one(z_obs, a_obs, d[:, None].float(), h * beta)
        depths.append(out[0, 0].cpu().numpy())
        states.append(h[0].cpu().numpy())
    np.savez(out_path, rgb=rgb, ms=ms, depth=np.stack(depths), state=np.stack(states))
    print(f"Saved ONNX verification probe -> {out_path}", flush=True)


@torch.no_grad()
def calibrate_encoder_stats(bb, head, pool, device='cuda', n_clips=24):
    """Initialize head.center and head.scale from real DA2 fusion_stage.layers[0] statistics."""
    bb.eval()
    feats = []
    for info in pool.dev_videos[:n_clips]:
        with np.load(pool.raw_dir / f"{info['clip']}.npz") as z:
            rgb = z['rgb'][::4][:8]
        im = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        f, _, _ = bb.forward_frames(im, half_res_out=False)
        feats.append(f.cpu())
    cat = torch.cat(feats, dim=0)  # (N, 64, 21, 37)
    mu = cat.mean(dim=(0, 2, 3), keepdim=True).to(device)
    sd = cat.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-3).to(device)
    head.center.copy_(mu)
    head.scale.copy_(1.0 / sd)
    print(f"Calibrated encoder feature stats on {len(cat)} frames: mean_abs={mu.abs().mean():.3f}, mean_std={sd.mean():.3f}", flush=True)


def composite_score(m, base):
    """Balanced multi-objective selection score (lower is better). Enforces strict anti-lag & span guards!"""
    def rel(k): return m[k] / max(1e-6, base[k]) - 1.0
    score = (
        0.22 * rel('nyu_inv_mae')
        + 0.22 * rel('tum_inv_mae')
        + 0.16 * rel('vid_ssi_mae')
        + 0.18 * rel('vid_player_res')
        + 0.12 * rel('vid_disocc_mae')
        + 0.05 * rel('vid_hud_delta')
        + 0.05 * rel('vid_strobe_delta')
        - 0.015 * (m['tum_edge_order'] - base['tum_edge_order'])
    )
    # Hard anti-lag guard: penalize heavily if TUM motion_projection drops below 0.50!
    if m['tum_motion_proj'] < 0.50:
        score += 1.5 * (0.50 - m['tum_motion_proj'])
    # Anti-span-collapse guard: penalize if disparity span shrinks > 10% below base!
    if m['vid_span'] < 0.90 * base['vid_span']:
        score += 1.0 * (0.90 - m['vid_span'] / max(1e-6, base['vid_span']))
    return float(score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--arch', default='r5_convgru', choices=['r5_convgru', 'r4_coupled'])
    ap.add_argument('--unfreeze_vit', type=int, default=4)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--seq_len', type=int, default=12)
    ap.add_argument('--lr_vit', type=float, default=6e-6)
    ap.add_argument('--lr_dpt', type=float, default=3e-5)
    ap.add_argument('--lr_head', type=float, default=4e-4)
    ap.add_argument('--qat_steps', type=int, default=0)
    ap.add_argument('--resume_dir', default='')
    ap.add_argument('--eval_every', type=int, default=400)
    ap.add_argument('--eval_heldout', action='store_true')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path('r5_runs') / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = 'cuda'
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    print(f"=== Run {args.name} | arch={args.arch} unfreeze_vit={args.unfreeze_vit} steps={args.steps} qat={args.qat_steps} amp={amp_dtype} ===", flush=True)

    pool = R5DatasetPool()
    y_g, x_g = torch.meshgrid(torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device), indexing='ij')
    xy = torch.stack([x_g, y_g], dim=-1)[None]
    flow_scale = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1)], device=device)

    model_folder = sorted(glob.glob('Depth-Anything-V2-Small*'))[0]
    da2 = AutoModelForDepthEstimation.from_pretrained(model_folder).to(device)
    bb = DA2BackboneQAT(da2, unfreeze_vit_blocks=args.unfreeze_vit).to(device)
    head = R5TemporalHead(arch=args.arch).to(device)

    if args.resume_dir:
        rdir = Path(args.resume_dir)
        bb.da2.load_state_dict(load_file(str(rdir / 'backbone.safetensors')), strict=False)
        head.load_state_dict(load_file(str(rdir / 'head.safetensors')), strict=True)
        print(f"Resumed weights from {rdir}", flush=True)
    else:
        calibrate_encoder_stats(bb, head, pool, device=device)

    # Verify parameter counts & frame-0 zero-residual invariant before training!
    vit_params = [p for n, p in bb.da2.named_parameters() if p.requires_grad and n.startswith('backbone.')]
    dpt_params = [p for n, p in bb.da2.named_parameters() if p.requires_grad and n.startswith(('neck.', 'head.'))]
    head_params = list(head.parameters())
    print(f"Trainable params: ViT={sum(p.numel() for p in vit_params):,}, DPT={sum(p.numel() for p in dpt_params):,}, Head={sum(p.numel() for p in head_params):,}", flush=True)

    # Baseline step-0 evaluation (clean pretrained DA2-Small + zero-init temporal head)
    t0 = time.time()
    base_m = evaluate_dev(bb, head, pool, xy, flow_scale, device=device)
    (out_dir / 'baseline_dev.json').write_text(json.dumps(base_m, indent=2))
    print(f"[STEP 0 BASE] {json.dumps({k: round(v, 4) for k, v in base_m.items()})}", flush=True)

    all_params = vit_params + dpt_params + head_params
    ema_params = [p.detach().clone() for p in all_params]

    def run_phase(phase_name, total_steps, lr_scale, is_qat=False):
        if total_steps <= 0:
            return
        param_groups = []
        if vit_params:
            param_groups.append(dict(params=vit_params, lr=args.lr_vit * lr_scale, weight_decay=0.01))
        param_groups.append(dict(params=dpt_params, lr=args.lr_dpt * lr_scale, weight_decay=0.005))
        param_groups.append(dict(params=head_params, lr=args.lr_head * lr_scale, weight_decay=0.003))
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99))
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

        best_score = 1e9
        rng = random.Random(args.seed + (10000 if is_qat else 0))
        running = defaultdict(float); cnt = 0
        ev_step = min(args.eval_every, max(200, total_steps // 4)) if is_qat else args.eval_every

        for step in range(1, total_steps + 1):
            # Cosine LR with warmup
            warm = min(1.0, step / max(20.0, 0.05 * total_steps))
            cos = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            mult = warm * cos
            base_lrs = ([args.lr_vit * lr_scale] if vit_params else []) + [args.lr_dpt * lr_scale, args.lr_head * lr_scale]
            for gp, blr in zip(opt.param_groups, base_lrs):
                gp['lr'] = blr * mult

            # Enable hardware-faithful QAT flags cleanly during QAT phase
            if is_qat:
                freeze_obs = step > int(total_steps * 0.80)
                bb.set_qat(weight_qat=True, kv_u8_qat=True, act_a16_qat=True, freeze_obs=freeze_obs)
                head.set_qat(weight_qat=True, act_qat=True, freeze_obs=freeze_obs)
            else:
                bb.set_qat(False, False, False, False)
                head.set_qat(False, False, False)

            bb.train(); head.train()
            opt.zero_grad(set_to_none=True)

            step_loss = 0.0
            for _ in range(args.accum):
                # 75% balanced video + 13% TUM + 12% NYU (fixes R4's 58% indoor bias!)
                kind = rng.choices(['video', 'tum', 'nyu'], weights=[0.75, 0.13, 0.12], k=1)[0]
                if kind == 'video':
                    b = pool.sample_video(rng, seq_len=args.seq_len, device=device)
                    with torch.autocast('cuda', dtype=amp_dtype):
                        f, g, d_raw = bb.forward_frames(b['rgb'], half_res_out=False)
                    y, _ = head.sequence(f[None].float(), g[None].float(), d_raw[None].float(), b['ms'][None])
                    loss, stats = compute_video_loss(y[0], d_raw.float(), b, xy, flow_scale)

                    # During QAT: add explicit FP32-vs-QAT consistency loss + repeated-frame ms=17 stability!
                    if is_qat and rng.random() < 0.40:
                        with torch.no_grad():
                            bb.set_qat(False, False, False, False); head.set_qat(False, False, False)
                            with torch.autocast('cuda', dtype=amp_dtype):
                                ff, gg, dd = bb.forward_frames(b['rgb'], half_res_out=False)
                            y_fp, _ = head.sequence(ff[None].float(), gg[None].float(), dd[None].float(), b['ms'][None])
                            bb.set_qat(True, True, True, step > int(total_steps * 0.80))
                            head.set_qat(True, True, step > int(total_steps * 0.80))
                        span_fp = (y_fp[0, :, ::5, ::5].amax() - y_fp[0, :, ::5, ::5].amin()).clamp_min(0.1)
                        loss = loss + 0.30 * charbonnier((y[0] - y_fp[0].detach()) / span_fp, 0.01).mean()
                    for k, val in stats.items():
                        running[k] += val
                elif kind == 'tum':
                    b = pool.sample_tum(rng, seq_len=args.seq_len, device=device)
                    with torch.autocast('cuda', dtype=amp_dtype):
                        f, g, d_raw = bb.forward_frames(b['rgb'], half_res_out=False)
                    y, _ = head.sequence(f[None].float(), g[None].float(), d_raw[None].float(), b['ms'][None])
                    loss = compute_rgbd_loss(y[0], d_raw.float(), b['z'], is_sequence=True)
                else:
                    b = pool.sample_nyu(rng, batch_imgs=8, device=device)
                    with torch.autocast('cuda', dtype=amp_dtype):
                        f, g, d_raw = bb.forward_frames(b['rgb'], half_res_out=False)
                    y, _ = head.sequence(f[None].float(), g[None].float(), d_raw[None].float(), b['ms'][None])
                    loss = compute_rgbd_loss(y[0], d_raw.float(), b['z'], is_sequence=False)

                scaled_loss = loss / args.accum
                scaler.scale(scaled_loss).backward()
                step_loss += float(loss.detach()) / args.accum

            scaler.unscale_(opt)
            if vit_params:
                nn.utils.clip_grad_norm_(vit_params, 0.5)
            nn.utils.clip_grad_norm_(dpt_params, 1.0)
            nn.utils.clip_grad_norm_(head_params, 1.0)
            scaler.step(opt)
            scaler.update()

            # EMA update
            ema_alpha = max(0.004, 1.0 / (step + 5.0)) if not is_qat else max(0.008, 1.0 / (step + 5.0))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, all_params, ema_alpha)

            running['loss'] += step_loss; cnt += 1
            if step % 100 == 0 or step == 1:
                avg_l = running['loss'] / max(1, cnt)
                print(f"[{phase_name} {step:4d}/{total_steps}] loss={avg_l:.4f} lr_dpt={opt.param_groups[-2]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
                running.clear(); cnt = 0

            if step % ev_step == 0 or step == total_steps:
                # Evaluate EMA weights!
                backup = [p.detach().clone() for p in all_params]
                with torch.no_grad():
                    torch._foreach_copy_(all_params, ema_params)
                if is_qat:
                    bb.set_qat(True, True, True, True)
                    head.set_qat(True, True, True)
                else:
                    bb.set_qat(False, False, False, False)
                    head.set_qat(False, False, False)
                m = evaluate_dev(bb, head, pool, xy, flow_scale, device=device)
                sc = composite_score(m, base_m)
                row = dict(phase=phase_name, step=step, score=sc, metrics=m, elapsed_s=round(time.time() - t0, 1))
                (out_dir / f'{phase_name}_step{step}.json').write_text(json.dumps(row, indent=2))
                print(f"  [EVAL {phase_name} {step}] score={sc:+.4f} | nyu={m['nyu_inv_mae']:.4f} tum={m['tum_inv_mae']:.4f} "
                      f"eOrd={m['tum_edge_order']:.2f}% mProj={m['tum_motion_proj']:.3f} | "
                      f"vSSI={m['vid_ssi_mae']:.4f} pRes={m['vid_player_res']:.4f} disocc={m['vid_disocc_mae']:.4f} "
                      f"hud={m['vid_hud_delta']:.4f} strobe={m['vid_strobe_delta']:.4f} span={m['vid_span']:.2f}", flush=True)
                if sc < best_score:
                    best_score = sc
                    save_file(bb.trainable_weight_dict(), str(out_dir / 'backbone.safetensors'))
                    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(out_dir / 'head.safetensors'))
                    (out_dir / 'best_dev.json').write_text(json.dumps(row, indent=2))
                    print(f"  *** NEW BEST ({phase_name} step {step}, score={sc:+.4f}) saved! ***", flush=True)
                with torch.no_grad():
                    torch._foreach_copy_(all_params, backup)

        # Load best EMA checkpoint from this phase before moving to next phase / final eval!
        bb.da2.load_state_dict(load_file(str(out_dir / 'backbone.safetensors')), strict=False)
        head.load_state_dict(load_file(str(out_dir / 'head.safetensors')), strict=True)
        with torch.no_grad():
            torch._foreach_copy_(ema_params, all_params)

    # Phase 1: FP32/BF16 End-to-End Joint Training
    run_phase('joint', args.steps, lr_scale=1.0, is_qat=False)

    # Phase 2: Hardware-Faithful QAT (if qat_steps > 0)
    if args.qat_steps > 0:
        # Save clean pre-QAT snapshot for comparison
        pre_dir = out_dir / 'pre_qat'; pre_dir.mkdir(exist_ok=True)
        save_file(bb.trainable_weight_dict(), str(pre_dir / 'backbone.safetensors'))
        save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(pre_dir / 'head.safetensors'))
        run_phase('qat', args.qat_steps, lr_scale=0.22, is_qat=True)

    # Save exact PyTorch->ONNX probe
    save_probe(bb, head, pool, out_dir / 'probe.npz', device=device)

    # Full Held-Out Evaluation on NYU Test (654) & TUM (19 scenes) in BOTH FP32 and QAT-simulated modes
    if args.eval_heldout:
        print("=== Running Full Held-Out Evaluation (NYU-654 + TUM-19) ===", flush=True)
        bb.set_qat(False, False, False, False); head.set_qat(False, False, False)
        fp_ho = evaluate_heldout_rgbd(bb, head, pool, device=device)
        (out_dir / 'heldout_fp32.json').write_text(json.dumps(fp_ho, indent=2))
        print(f"HELD-OUT FP32: NYU654={fp_ho['nyu_test_654']} | TUM19={fp_ho['tum_19_mean']}", flush=True)

        # Warm up QAT observers on dev clips if not already calibrated, then evaluate QAT-simulated held-out!
        bb.set_qat(True, True, True, False); head.set_qat(True, True, False)
        bb.train(); head.train()
        with torch.no_grad():
            for info in pool.dev_videos[:16]:
                with np.load(pool.raw_dir / f"{info['clip']}.npz") as z:
                    im = torch.from_numpy(z['rgb'][:8]).to(device).permute(0, 3, 1, 2).float() / 255.0
                f, g, d = bb.forward_frames(im, half_res_out=False)
                head.sequence(f[None].float(), g[None].float(), d[None].float(), torch.full((1, 8), 33.3, device=device))
        bb.set_qat(True, True, True, True); head.set_qat(True, True, True)
        qat_ho = evaluate_heldout_rgbd(bb, head, pool, device=device)
        (out_dir / 'heldout_qat.json').write_text(json.dumps(qat_ho, indent=2))
        print(f"HELD-OUT QAT-SIM: NYU654={qat_ho['nyu_test_654']} | TUM19={qat_ho['tum_19_mean']}", flush=True)

    (out_dir / 'done').touch()
    print(f"=== Run {args.name} COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == '__main__':
    main()
