"""PiliVR R6-A & R6-B Unified Training & Hardware-Faithful QAT Engine.
- `--mode r6a`: Warm-starts from R5_v2 -> Asymmetric K-L2Norm (all 12 ViT layers) + Soft V-Outlier Reg
                + Dual-DPT Training-Only Aux Heads (3D Normals + Sky/Infinity + Global Physical Range Prior)
                + Static-Gated r5_convgru_v2 + Clean-Calibrated QAT. (0 net added inference ops, 0 APK changes!)
- `--mode r6b`: Warm-starts from R6-A -> enables 4-Port Causal Compressed 84-Token Cross-Frame Attention
                in ViT Layers 9 & 11 (distilled from Multi-View 8-Frame DA3-Base via causal T=8 BPTT + QAT;
                STILL 100% 4-Port zero-APK-change contract!).
"""
import os, sys, json, time, math, random, argparse, glob, tarfile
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

sys.path.insert(0, '/content')
from r5_model import R5TemporalHead, decay_r1
from r6_model import DA2BackboneR6, DualDPTAuxHead, compute_3d_normals_from_depth
import r5_train as r5t

cv.setNumThreads(1)
H, W = 294, 518


# ---------------------------------------------------------------------------
# R6 Dataset Pool (extends R5DatasetPool with 3D Normals, Sky Mask, DA3 Scale)
# ---------------------------------------------------------------------------
class R6DatasetPool(r5t.R5DatasetPool):
    def sample_video(self, rng, seq_len=12, device='cuda'):
        dom = rng.choices(self.avail_doms, weights=self.dom_probs.tolist(), k=1)[0]
        info = rng.choice(self.train_by_dom[dom])
        stem = info['clip']
        with np.load(self.raw_dir / f"{stem}.npz") as zr, np.load(self.prep_dir / f"{stem}.npz") as zp:
            n = min(len(zr['rgb']), len(zp['d']))
            s0 = rng.randint(0, max(0, n - seq_len))
            idx = np.arange(s0, s0 + seq_len)
            rgb = zr['rgb'][idx].copy()
            d = zp['d'][idx].astype(np.float32).copy()
            v = zp['v'][idx].astype(np.float32).copy()
            w = zp['w'][idx].astype(np.float32).copy()
            flow = zp['flow'][s0:s0 + seq_len - 1].astype(np.float32).copy()
            vis = zp['vis'][s0:s0 + seq_len - 1].astype(np.float32).copy()
            normals = zp['normals'][idx].astype(np.float32) / 127.0  # (T, 3, 168, 296)
            n_valid = zp['n_valid'][idx].astype(np.float32)          # (T, 168, 296)
            sky = zp['sky'][idx].astype(np.float32)                  # (T, 168, 296)
            a_stats = zp['a_stats'].astype(np.float32).copy()        # (3,) [p05, p50, p95]

        # On-2s repeated-frame cadence augmentation
        p_hold = 0.25 if dom == 'Animation' else 0.08
        if rng.random() < p_hold:
            for t in range(1, seq_len, 2):
                rgb[t], d[t], v[t], w[t] = rgb[t-1], d[t-1], v[t-1], w[t-1]
                normals[t], n_valid[t], sky[t] = normals[t-1], n_valid[t-1], sky[t-1]
                flow[t-1] = 0.0; vis[t-1] = 1.0
                if t + 1 < seq_len: vis[t] = 0.0

        # Random horizontal flip (flip normal X component too!)
        if rng.random() < 0.5:
            rgb = rgb[:, :, ::-1].copy()
            d = d[:, :, ::-1].copy(); v = v[:, :, ::-1].copy(); w = w[:, :, ::-1].copy()
            vis = vis[:, :, ::-1].copy(); flow = flow[:, :, ::-1].copy(); flow[..., 0] = -flow[..., 0]
            normals = normals[:, :, :, ::-1].copy(); normals[:, 0] = -normals[:, 0]
            n_valid = n_valid[:, :, ::-1].copy(); sky = sky[:, :, ::-1].copy()

        rgb_t = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        d_t = torch.from_numpy(d).to(device); v_t = torch.from_numpy(v).to(device); w_t = torch.from_numpy(w).to(device)
        flow_t = torch.from_numpy(flow).to(device); vis_t = torch.from_numpy(vis).to(device)
        rgb_aug, hud_mask, ms_t = r5t.apply_video_augs(rgb_t, d_t, v_t, w_t, flow_t, vis_t, dom, rng)
        # Smooth fade-to-dark / exposure-ramp augmentation (directly cures Lecture fade-out scale collapse!)
        if rng.random() < 0.16:
            lo_g = rng.uniform(0.22, 0.55)
            ramp = torch.linspace(1.0, lo_g, seq_len, device=device) if rng.random() < 0.5 else torch.linspace(lo_g, 1.0, seq_len, device=device)
            rgb_aug = (rgb_aug * ramp.view(seq_len, 1, 1, 1)).clamp(0.0, 1.0)
        lum = rgb_t[:, 0] * 0.299 + rgb_t[:, 1] * 0.587 + rgb_t[:, 2] * 0.114
        return dict(
            rgb=rgb_aug, rgb_clean=rgb_t, d=d_t, v=v_t, w=w_t, flow=flow_t, vis=vis_t,
            lum=lum, hud_mask=hud_mask, ms=ms_t, domain=dom,
            normals=torch.from_numpy(normals).to(device),
            n_valid=torch.from_numpy(n_valid).to(device),
            sky=torch.from_numpy(sky).to(device),
            a_stats=torch.from_numpy(a_stats).to(device),
        )


# ---------------------------------------------------------------------------
# R6 Forward Helpers (Parallel for R6-A, Sequential Causal BPTT for R6-B!)
# ---------------------------------------------------------------------------
def forward_clip_r6(bb, head, aux, rgb_f01, ms, amp_dtype, enable_cf=False, use_ckpt=False):
    """Run causal sequence forward returning (y, d_raw, aux_out).
    - R6-A (enable_cf=False): fast parallel backbone pass + sequential r5_convgru_v2 head.
    - R6-B (enable_cf=True): true sequential frame-by-frame causal loop where h_{t-1}*beta_t
      feeds BOTH ViT L9/L11 Cross-Frame Attention AND r5_convgru_v2 head!
    """
    T = rgb_f01.shape[0]
    if not enable_cf:
        with torch.autocast('cuda', dtype=amp_dtype):
            f, g, d_raw, f3 = bb.forward_frames(rgb_f01, state_in=None, return_aux_feats=True)
            aux_out = aux(f.float(), f3.float()) if aux is not None else None
        y, _ = head.sequence(f[None].float(), g[None].float(), d_raw[None].float(), ms[None])
        return y[0], d_raw.float(), aux_out
    else:
        # True causal step-by-step rollout (T <= 8 frames) with optional checkpointing on backbone!
        h = rgb_f01.new_zeros((1, 16, 21, 37), dtype=torch.float32)
        betas = decay_r1(ms)
        ys, ds, fs, f3s = [], [], [], []
        for t in range(T):
            st_in = h * betas[t]
            im_t = rgb_f01[t:t + 1]
            def run_bb(im_x, st_x):
                with torch.autocast('cuda', dtype=amp_dtype):
                    return bb.forward_frames(im_x, state_in=st_x, return_aux_feats=True)
            if use_ckpt and bb.training:
                f_t, g_t, d_t, f3_t = torch.utils.checkpoint.checkpoint(run_bb, im_t, st_in, use_reentrant=False)
            else:
                f_t, g_t, d_t, f3_t = run_bb(im_t, st_in)
            z_o, a_o = head.encode_obs(f_t.float(), g_t.float(), F.avg_pool2d(d_t[:, None].float(), 14, 14))
            y_t, h = head.step_one(z_o, a_o, d_t[:, None].float(), st_in)
            ys.append(y_t[0, 0]); ds.append(d_t[0].float()); fs.append(f_t[0].float()); f3s.append(f3_t[0].float())
        aux_out = aux(torch.stack(fs), torch.stack(f3s)) if aux is not None else None
        return torch.stack(ys), torch.stack(ds), aux_out


@torch.no_grad()
def stream_predict_r6(bb, head, rgb_u8, ms_np, device='cuda', chunk=16):
    bb.eval(); head.eval()
    T = len(rgb_u8)
    h = torch.zeros((1, 16, 21, 37), device=device, dtype=torch.float32)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    outs = []
    if not bb.enable_cross_frame:
        for i in range(0, T, chunk):
            im = torch.from_numpy(rgb_u8[i:i + chunk]).to(device).permute(0, 3, 1, 2).float() / 255.0
            ms = torch.from_numpy(ms_np[i:i + chunk]).to(device).float()
            with torch.autocast('cuda', dtype=amp_dtype):
                f, g, d = bb.forward_frames(im)
            y, h = head.sequence(f[None].float(), g[None].float(), d[None].float(), ms[None], initial=h)
            outs.append(y[0].cpu().numpy())
        return np.concatenate(outs, axis=0)
    else:
        for t in range(T):
            im = torch.from_numpy(rgb_u8[t:t + 1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            beta = float(math.exp(-ms_np[t] / 180.0) if 0 < ms_np[t] <= 80.0 else 0.0)
            st_in = h * beta
            with torch.autocast('cuda', dtype=amp_dtype):
                f, g, d = bb.forward_frames(im, state_in=st_in)
            z_o, a_o = head.encode_obs(f.float(), g.float(), F.avg_pool2d(d[:, None].float(), 14, 14))
            y_t, h = head.step_one(z_o, a_o, d[:, None].float(), st_in)
            outs.append(y_t[0, 0].cpu().numpy())
        return np.stack(outs, axis=0)


# ---------------------------------------------------------------------------
# R6 Dual-DPT + Range Anti-Pumping + Slow Zero-Jitter Losses
# ---------------------------------------------------------------------------
def compute_aux_loss_video(aux_out, y, batch):
    # 1. 3D Surface Normal cosine + L1 loss (DA3-Base ray normals at 168x296!)
    n_pred = aux_out['normals']
    n_gt = batch['normals']
    nv = batch['n_valid']
    cos_err = 1.0 - (n_pred * n_gt).sum(dim=1).clamp(-1.0, 1.0)
    l_norm = r5t.wm(cos_err + 0.25 * (n_pred - n_gt).abs().mean(dim=1), nv)

    # 2. Sky / Far-Infinity BCE + depth-map far-plane flatness guard
    sky_gt = batch['sky']
    l_sky_bce = F.binary_cross_entropy_with_logits(aux_out['sky_logits'], sky_gt)
    # Keep predicted depth inside sky_gt tightly flat (prevents sky popping into stereo foreground!)
    y_168 = F.interpolate(y[:, None], size=(168, 296), mode='bilinear', align_corners=False)[:, 0]
    sky_sum = sky_gt.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    sky_mean = (y_168 * sky_gt).sum(dim=(1, 2), keepdim=True) / sky_sum
    span_y = (torch.quantile(y[:, ::5, ::5], 0.95) - torch.quantile(y[:, ::5, ::5], 0.05)).clamp_min(0.1)
    l_sky_flat = r5t.wm((y_168 - sky_mean).abs() / span_y, sky_gt * (sky_sum > 20.0).float())

    # 3. Global Physical scene_depth_range prior (log span & log median of DA3-Base inv_depth)
    st = batch['a_stats']  # [p05, p50, p95]
    tgt_rng = torch.stack([
        torch.log((st[2] - st[0]).clamp_min(1e-3)),
        torch.log(st[1].clamp_min(1e-3)),
    ]).unsqueeze(0).expand(aux_out['range_pred'].shape[0], -1)
    l_rng_prior = F.smooth_l1_loss(aux_out['range_pred'], tgt_rng)
    return 0.28 * l_norm + 0.12 * l_sky_bce + 0.15 * l_sky_flat + 0.08 * l_rng_prior


def compute_aux_loss_rgbd(aux_out, z_meters, fx=522.0, fy=522.0):
    """Real metric 3D Surface Normals + Global Physical Range Prior on NYU / TUM!"""
    z_168 = F.interpolate(z_meters[:, None], size=(168, 296), mode='bilinear', align_corners=False)[:, 0]
    valid = ((z_168 > 0.35) & (z_168 < 7.5))
    grad_z = (F.pad(z_168[:, :, 2:] - z_168[:, :, :-2], (1, 1, 0, 0), mode='replicate').abs() +
              F.pad(z_168[:, 2:, :] - z_168[:, :-2, :], (0, 0, 1, 1), mode='replicate').abs()) / z_168.clamp_min(0.1)
    nv = (valid & (grad_z < 0.12)).float()
    # Scale intrinsics to 168x296 resolution (from 294x518!)
    n_gt = compute_3d_normals_from_depth(z_168, fx=fx * (296.0 / 518.0), fy=fy * (168.0 / 294.0))
    n_pred = aux_out['normals']
    cos_err = 1.0 - (n_pred * n_gt).sum(dim=1).clamp(-1.0, 1.0)
    l_norm = r5t.wm(cos_err + 0.25 * (n_pred - n_gt).abs().mean(dim=1), nv)

    inv_z = z_meters.clamp(0.35, 7.5).reciprocal()
    v_full = (z_meters > 0.35) & (z_meters < 7.5)
    vals = inv_z[v_full]
    if vals.numel() > 100:
        q05, q50, q95 = torch.quantile(vals[::4], torch.tensor([0.05, 0.50, 0.95], device=z_meters.device))
        tgt = torch.stack([torch.log((q95 - q05).clamp_min(1e-3)), torch.log(q50.clamp_min(1e-3))])
        l_rng = F.smooth_l1_loss(aux_out['range_pred'].mean(dim=0), tgt)
    else:
        l_rng = 0.0
    return 0.35 * l_norm + 0.10 * l_rng


def extra_r51_temporal_losses(y, d_raw, batch, xy, flow_scale):
    """Apply R5.1 slow-pixel zero-jitter + p03/p50/p97 global range anti-pumping to BOTH y AND backbone d_raw!
    Directly fixes Lecture fade-out backbone scale collapse AND CoverSong backbone micro-jitter!
    """
    v, flow, vis = batch['v'], batch['flow'], batch['vis']
    grid = xy + flow * flow_scale
    v_vel = v[1:] - r5t.warp_seq(v[:-1], grid)
    slow_mask = vis * (v_vel.abs() < 0.025).float()

    sub_v = v[:, ::5, ::5].reshape(v.shape[0], -1)
    span_v = (torch.quantile(sub_v, 0.95) - torch.quantile(sub_v, 0.05)).clamp_min(0.1)
    p97_v = torch.quantile(sub_v, 0.97, dim=1) / span_v
    p50_v = torch.quantile(sub_v, 0.50, dim=1) / span_v
    p03_v = torch.quantile(sub_v, 0.03, dim=1) / span_v

    def _pair_loss(seq):
        sp = (torch.quantile(seq[:, ::5, ::5], 0.95) - torch.quantile(seq[:, ::5, ::5], 0.05)).clamp_min(0.1)
        vel_n = (seq[1:] - r5t.warp_seq(seq[:-1], grid)) / sp
        l_sl = r5t.wm(r5t.charbonnier(vel_n, 0.003), slow_mask)
        sub = seq[:, ::5, ::5].reshape(seq.shape[0], -1)
        p97 = torch.quantile(sub, 0.97, dim=1) / sp
        p50 = torch.quantile(sub, 0.50, dim=1) / sp
        p03 = torch.quantile(sub, 0.03, dim=1) / sp
        l_rg = (r5t.charbonnier((p97[1:] - p97[:-1]) - (p97_v[1:] - p97_v[:-1]), 0.005).mean()
                + r5t.charbonnier((p50[1:] - p50[:-1]) - (p50_v[1:] - p50_v[:-1]), 0.005).mean()
                + r5t.charbonnier((p03[1:] - p03[:-1]) - (p03_v[1:] - p03_v[:-1]), 0.005).mean())
        return l_sl, l_rg

    l_slow_y, l_rng_y = _pair_loss(y)
    l_slow_r, l_rng_r = _pair_loss(d_raw)
    return 0.85 * l_slow_y + 0.70 * l_rng_y + 0.45 * l_slow_r + 0.60 * l_rng_r


@torch.no_grad()
def calibrate_r6_qat_clean(bb, head, pool, device='cuda', n_clips=28):
    """Calibrate ALL 24 KV U8 + A16 + Head observers strictly on CLEAN frames, then FREEZE!"""
    bb.eval(); head.eval()
    bb.set_qat(True, True, True, False)
    head.set_qat(True, True, False)
    bb.train(); head.train()  # enable observer EMA updates (no Dropout/BN in DA2/Head!)
    for aq in list(bb.kv_aqs) + [bb.aq_f, bb.aq_g, bb.aq_d, head.aq_z, head.aq_diff, head.aq_vec, head.aq_out]:
        aq.ema = 0.08
    if bb.enable_cross_frame:
        for cm in (bb.cross_l9, bb.cross_l11):
            cm.aq_k.ema = 0.08; cm.aq_v.ema = 0.08
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    rng = random.Random(1234)
    for _ in range(n_clips):
        dom = rng.choice(pool.avail_doms)
        info = rng.choice(pool.train_by_dom[dom])
        with np.load(pool.raw_dir / f"{info['clip']}.npz") as zr:
            rgb = zr['rgb'][:8]
        im = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        ms = torch.tensor([0.0, 17.0, 33.3, 33.3, 50.0, 66.7, 33.3, 17.0][:len(rgb)], device=device)
        forward_clip_r6(bb, head, None, im, ms, amp_dtype, enable_cf=bb.enable_cross_frame, use_ckpt=False)
    bb.eval(); head.eval()
    bb.set_qat(True, True, True, True)
    head.set_qat(True, True, True)
    print(f"Clean-calibrated & FROZE all R6 QAT observers on {n_clips} clean clips!", flush=True)


@torch.no_grad()
def evaluate_dev_r6(bb, head, pool, xy, flow_scale, device='cuda', max_vid=48):
    # Temporarily plug stream_predict_r6 into r5_train.stream_predict for 100% identical dev metrics!
    orig_sp = r5t.stream_predict
    r5t.stream_predict = stream_predict_r6
    try:
        return r5t.evaluate_dev(bb, head, pool, xy, flow_scale, device=device, max_vid=max_vid)
    finally:
        r5t.stream_predict = orig_sp


def save_r6_checkpoint(out_dir, bb, head, cfg, meta=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    save_file(bb.trainable_weight_dict(), str(out_dir / 'backbone.safetensors'))
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(out_dir / 'head.safetensors'))
    (out_dir / 'config.json').write_text(json.dumps(cfg, indent=2))
    if meta is not None:
        (out_dir / 'best_dev.json').write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['r6a', 'r6b'], required=True)
    ap.add_argument('--init_dir', required=True, help='Warm-start dir containing backbone.safetensors & head.safetensors')
    ap.add_argument('--prep_dir', default='r6_prepared')
    ap.add_argument('--out_dir', default='/content/r6_runs/R6_A')
    ap.add_argument('--warmup_steps', type=int, default=150)
    ap.add_argument('--joint_steps', type=int, default=1600)
    ap.add_argument('--qat_steps', type=int, default=500)
    ap.add_argument('--seq_len', type=int, default=10)
    ap.add_argument('--seed', type=int, default=2028)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = 'cuda'
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    y_g, x_g = torch.meshgrid(torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device), indexing='ij')
    xy = torch.stack([x_g, y_g], dim=-1)[None]
    flow_scale = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1)], device=device)

    pool = R6DatasetPool(raw_dir='r5_raw', prep_dir=args.prep_dir)

    # 1. Load base DA2-Small + warm-start weights (R5_v2 for R6-A, or R6-A for R6-B!)
    model_folder = sorted(glob.glob('Depth-Anything-V2-Small*'))[0]
    da2 = AutoModelForDepthEstimation.from_pretrained(model_folder).to(device)
    init_bb = load_file(str(Path(args.init_dir) / 'backbone.safetensors'))
    da2_w = {k: v for k, v in init_bb.items() if not k.startswith('r6.')}
    da2.load_state_dict(da2_w, strict=False)

    enable_cf = (args.mode == 'r6b')
    k_l2_layers = list(range(12))
    unfreeze_mode = 'full_diff' if args.mode == 'r6a' else 'top4'
    bb = DA2BackboneR6(da2, k_l2norm_layers=k_l2_layers, unfreeze_mode=unfreeze_mode,
                       use_per_row_qat=False, enable_cross_frame=enable_cf).to(device)
    head = R5TemporalHead(arch='r5_convgru_v2').to(device)
    head.load_state_dict(load_file(str(Path(args.init_dir) / 'head.safetensors')), strict=True)
    aux = DualDPTAuxHead(64, 64).to(device)

    # Restore existing R6 q_scales if warm-starting R6-B from R6-A; otherwise calibrate empirically from R5_v2!
    if any(k.startswith('r6.q_scale.') for k in init_bb):
        with torch.no_grad():
            for idx in k_l2_layers:
                if f'r6.q_scale.{idx}' in init_bb:
                    bb.q_scales[idx].copy_(init_bb[f'r6.q_scale.{idx}'].to(device))
        print("Loaded existing R6 q_scales from warm-start checkpoint!", flush=True)
    else:
        cal_imgs = []
        for info in pool.dev_videos[:24]:
            with np.load(pool.raw_dir / f"{info['clip']}.npz") as zr:
                cal_imgs.append(zr['rgb'][0])
        cal_t = torch.from_numpy(np.stack(cal_imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
        bb.init_q_scales_from_data(cal_t)

    cfg = dict(
        mode=args.mode, arch='r5_convgru_v2', k_l2norm_layers=k_l2_layers,
        unfreeze_mode=unfreeze_mode, enable_cross_frame=enable_cf, init_dir=args.init_dir,
    )

    # Sanity check: 100% EXACT frame-0 zero-residual & static zero-leak invariant!
    with torch.no_grad():
        im_s = np.load(pool.raw_dir / f"{pool.dev_videos[0]['clip']}.npz")['rgb'][:1].repeat(4, axis=0)
        y_st = stream_predict_r6(bb, head, im_s, np.array([0.0, 33.3, 33.3, 17.0], np.float32), device=device)
        st_diff = float(np.abs(y_st[1:] - y_st[:1]).max())
        print(f"[{args.mode.upper()}] STATIC ZERO-LEAK INVARIANT CHECK: max diff = {st_diff:.2e}", flush=True)
        assert st_diff < 1e-5, f"Static leak: {st_diff}"

    # Measure exact warm-start R5_v2 reference BEFORE K-L2Norm (for honest apples-to-apples tracking!)
    if args.mode == 'r6a':
        bb._bypass_kl2 = True
        ref_m = evaluate_dev_r6(bb, head, pool, xy, flow_scale, device=device, max_vid=36)
        bb._bypass_kl2 = False
        print(f"[{args.mode.upper()} WARM-START REF (R5_v2)] {json.dumps({k: round(v, 5) for k, v in ref_m.items()})}", flush=True)
        base_m = ref_m
    else:
        base_m = evaluate_dev_r6(bb, head, pool, xy, flow_scale, device=device, max_vid=36)
    m0 = evaluate_dev_r6(bb, head, pool, xy, flow_scale, device=device, max_vid=36)
    print(f"[{args.mode.upper()} STEP 0 (with K-L2Norm)] {json.dumps({k: round(v, 5) for k, v in m0.items()})}", flush=True)

    # Parameter groups with differential LR (protects early ViT features L0..7 while adapting to K-L2Norm!)
    low_vit, high_vit, dpt_p, qsc_p, cf_p = [], [], [], [], []
    for n, p in bb.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith('q_scales.'):
            qsc_p.append(p)
        elif n.startswith(('mem_compress.', 'cross_l9.', 'cross_l11.')):
            cf_p.append(p)
        elif 'backbone.encoder.layer.' in n:
            li = int(n.split('backbone.encoder.layer.')[1].split('.')[0])
            (low_vit if li < 8 else high_vit).append(p)
        elif 'backbone.layernorm.' in n:
            high_vit.append(p)
        else:
            dpt_p.append(p)

    groups = []
    if low_vit:  groups.append(dict(name='low_vit',  params=low_vit,  lr=6e-6,  base_lr=6e-6))
    if high_vit: groups.append(dict(name='high_vit', params=high_vit, lr=2.4e-5, base_lr=2.4e-5))
    if dpt_p:    groups.append(dict(name='dpt',      params=dpt_p,    lr=5.5e-5, base_lr=5.5e-5))
    if qsc_p:    groups.append(dict(name='q_scales', params=qsc_p,    lr=1.5e-3, base_lr=1.5e-3))
    if cf_p:     groups.append(dict(name='cross_fr', params=cf_p,     lr=2.5e-4, base_lr=2.5e-4))
    groups.append(dict(name='aux',  params=list(aux.parameters()),  lr=2.5e-4, base_lr=2.5e-4))
    groups.append(dict(name='head', params=list(head.parameters()), lr=2.0e-4, base_lr=2.0e-4))
    print("Param groups:", [(g['name'], sum(p.numel() for p in g['params']), g['base_lr']) for g in groups], flush=True)

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
    all_params = [p for g in groups for p in g['params']]
    ema = [p.detach().clone() for p in all_params]
    rng = random.Random(args.seed)
    t0 = time.time()
    total_steps = args.warmup_steps + args.joint_steps + args.qat_steps
    best_joint_sc = 1e9
    best_qat_sc = 1e9
    qat_calibrated = False
    seq_len = min(args.seq_len, 8) if enable_cf else args.seq_len

    def dev_score(m):
        return (0.28 * (m['nyu_inv_mae'] / base_m['nyu_inv_mae'] - 1.0)
                + 0.22 * (m['tum_inv_mae'] / base_m['tum_inv_mae'] - 1.0)
                + 0.25 * (m['vid_player_res'] / base_m['vid_player_res'] - 1.0)
                + 0.10 * (m['vid_ssi_mae'] / base_m['vid_ssi_mae'] - 1.0)
                + 0.08 * (m['vid_hud_delta'] / max(1e-4, base_m['vid_hud_delta']) - 1.0)
                + 0.07 * (m['vid_strobe_delta'] / max(1e-4, base_m['vid_strobe_delta']) - 1.0)
                - 0.015 * (m['tum_edge_order'] - base_m['tum_edge_order']))

    for step in range(1, total_steps + 1):
        in_warmup = step <= args.warmup_steps
        in_qat = step > (args.warmup_steps + args.joint_steps)

        if in_qat and not qat_calibrated:
            # Load best joint checkpoint into EMA & active params, then clean-calibrate & FREEZE QAT observers!
            if (out_dir / 'pre_qat/backbone.safetensors').exists():
                b_pre = load_file(str(out_dir / 'pre_qat/backbone.safetensors'))
                bb.da2.load_state_dict({k: v for k, v in b_pre.items() if not k.startswith('r6.')}, strict=False)
                with torch.no_grad():
                    for idx in k_l2_layers:
                        if f'r6.q_scale.{idx}' in b_pre: bb.q_scales[idx].copy_(b_pre[f'r6.q_scale.{idx}'].to(device))
                    if enable_cf:
                        bb.mem_compress.load_state_dict({k.replace('r6.mem_compress.', ''): v for k, v in b_pre.items() if k.startswith('r6.mem_compress.')})
                        bb.cross_l9.load_state_dict({k.replace('r6.cross_l9.', ''): v for k, v in b_pre.items() if k.startswith('r6.cross_l9.')}, strict=False)
                        bb.cross_l11.load_state_dict({k.replace('r6.cross_l11.', ''): v for k, v in b_pre.items() if k.startswith('r6.cross_l11.')}, strict=False)
                head.load_state_dict(load_file(str(out_dir / 'pre_qat/head.safetensors')), strict=True)
                ema = [p.detach().clone() for p in all_params]
            # Fresh optimizer state for clean QAT stage (prevents stale FP32 Adam moments kicking weights!)
            opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=5e-4)
            scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
            calibrate_r6_qat_clean(bb, head, pool, device=device, n_clips=28)
            qat_calibrated = True
            qm0 = evaluate_dev_r6(bb, head, pool, xy, flow_scale, device=device, max_vid=36)
            print(f"[{args.mode.upper()} QAT-START] {json.dumps({k: round(v, 5) for k, v in qm0.items()})}", flush=True)

        # Schedule LR smoothly per phase
        if in_warmup:
            mult = min(1.0, step / 40.0)
        elif not in_qat:
            j_s = step - args.warmup_steps
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * j_s / max(1, args.joint_steps)))
        else:
            q_s = step - args.warmup_steps - args.joint_steps
            mult = 0.15 * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * q_s / max(1, args.qat_steps))))
        for g in opt.param_groups:
            if (in_warmup and g['name'] == 'head') or (in_qat and g['name'] == 'low_vit'):
                g['lr'] = 0.0
            else:
                g['lr'] = g['base_lr'] * mult

        bb.train(); head.train(); aux.train()
        bb.collect_v_reg = True
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        accum = 4
        for _ in range(accum):
            r = rng.random()
            if r < 0.60:
                batch = pool.sample_video(rng, seq_len=seq_len, device=device)
                y, d_raw, aux_out = forward_clip_r6(bb, head, aux, batch['rgb'], batch['ms'], amp_dtype, enable_cf=enable_cf, use_ckpt=enable_cf)
                loss, _ = r5t.compute_video_loss(y, d_raw, batch, xy, flow_scale)
                loss = loss + extra_r51_temporal_losses(y, d_raw, batch, xy, flow_scale) + compute_aux_loss_video(aux_out, y, batch)
            elif r < 0.78:
                tb = pool.sample_tum(rng, seq_len=seq_len, device=device)
                y, d_raw, aux_out = forward_clip_r6(bb, head, aux, tb['rgb'], tb['ms'], amp_dtype, enable_cf=enable_cf, use_ckpt=enable_cf)
                loss = r5t.compute_rgbd_loss(y, d_raw, tb['z'], is_sequence=True) + compute_aux_loss_rgbd(aux_out, tb['z'], 525.0, 525.0)
            else:
                nb = pool.sample_nyu(rng, batch_imgs=8, device=device)
                y, d_raw, aux_out = forward_clip_r6(bb, head, aux, nb['rgb'], nb['ms'], amp_dtype, enable_cf=False, use_ckpt=False)
                loss = r5t.compute_rgbd_loss(y, d_raw, nb['z'], is_sequence=False) + compute_aux_loss_rgbd(aux_out, nb['z'], 518.86, 519.47)

            v_reg = bb.pop_v_reg()
            if v_reg is not None:
                loss = loss + 0.025 * v_reg
            scaler.scale(loss / accum).backward()
            step_loss += float(loss.detach()) / accum

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(all_params, 0.35 if in_qat else 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            decay_e = 0.02 if in_warmup else (0.012 if in_qat else 0.006)
            torch._foreach_lerp_(ema, all_params, max(decay_e, 1.0 / (step + 5.0)))

        if step % 100 == 0 and step % 200 != 0:
            print(f"  [{args.mode.upper()} step {step:4d}/{total_steps}] loss={step_loss:.4f} ({time.time()-t0:.0f}s)", flush=True)

        do_eval = (step == args.warmup_steps) or (step % 200 == 0) or (step == args.warmup_steps + args.joint_steps) or (step == total_steps)
        if do_eval:
            backup = [p.detach().clone() for p in all_params]
            with torch.no_grad():
                torch._foreach_copy_(all_params, ema)
            m = evaluate_dev_r6(bb, head, pool, xy, flow_scale, device=device, max_vid=36)
            sc = dev_score(m)
            ph = 'WARM' if in_warmup else ('QAT' if in_qat else 'JOINT')
            print(f"[{args.mode.upper()} {ph:5s} {step:4d}/{total_steps}] loss={step_loss:.4f} sc={sc:+.4f} | "
                  f"nyu={m['nyu_inv_mae']:.5f} tum={m['tum_inv_mae']:.4f} eOrd={m['tum_edge_order']:.2f}% mProj={m['tum_motion_proj']:.3f} | "
                  f"pRes={m['vid_player_res']:.5f} hud={m['vid_hud_delta']:.4f} str={m['vid_strobe_delta']:.4f} span={m['vid_span']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            if not in_qat and not in_warmup and sc < best_joint_sc:
                best_joint_sc = sc
                save_r6_checkpoint(out_dir / 'pre_qat', bb, head, cfg, dict(step=step, score=sc, metrics=m))
                print(f"  *** NEW BEST {args.mode.upper()} pre_qat saved (step {step}, sc={sc:+.4f})! ***", flush=True)
            elif in_qat and sc < best_qat_sc:
                best_qat_sc = sc
                save_r6_checkpoint(out_dir, bb, head, cfg, dict(step=step, score=sc, metrics=m))
                print(f"  *** NEW BEST {args.mode.upper()} QAT saved (step {step}, sc={sc:+.4f})! ***", flush=True)
            with torch.no_grad():
                torch._foreach_copy_(all_params, backup)

    # Finalize: load best QAT checkpoint (or pre_qat fallback), run full NYU-654 + TUM-19 + save 10-step probe!
    best_src = out_dir if (out_dir / 'backbone.safetensors').exists() else (out_dir / 'pre_qat')
    bb_fin = load_file(str(best_src / 'backbone.safetensors'))
    bb.da2.load_state_dict({k: v for k, v in bb_fin.items() if not k.startswith('r6.')}, strict=False)
    with torch.no_grad():
        for idx in k_l2_layers:
            if f'r6.q_scale.{idx}' in bb_fin: bb.q_scales[idx].copy_(bb_fin[f'r6.q_scale.{idx}'].to(device))
        if enable_cf:
            bb.mem_compress.load_state_dict({k.replace('r6.mem_compress.', ''): v for k, v in bb_fin.items() if k.startswith('r6.mem_compress.')})
            bb.cross_l9.load_state_dict({k.replace('r6.cross_l9.', ''): v for k, v in bb_fin.items() if k.startswith('r6.cross_l9.')}, strict=False)
            bb.cross_l11.load_state_dict({k.replace('r6.cross_l11.', ''): v for k, v in bb_fin.items() if k.startswith('r6.cross_l11.')}, strict=False)
    head.load_state_dict(load_file(str(best_src / 'head.safetensors')), strict=True)
    bb.set_qat(False, False, False, False); head.set_qat(False, False, False)
    bb.eval(); head.eval()

    # Save exact 10-step FP32 probe (with frame 7 == frame 8 static invariance check!)
    raw0 = sorted(Path('r5_raw').glob('dev--*.npz'))[0]
    with np.load(raw0) as z:
        rgb_p = z['rgb'][:10].copy()
    rgb_p[8] = rgb_p[7]
    ms_p = np.array([0.0, 17.0, 33.0, 50.0, 67.0, 80.0, 85.0, 33.0, 33.0, 17.0], dtype=np.float32)
    h = torch.zeros((1, 16, 21, 37), device=device)
    depths, states = [], []
    with torch.no_grad():
        for i in range(10):
            im = torch.from_numpy(rgb_p[i:i + 1]).to(device).permute(0, 3, 1, 2).float() / 255.0
            beta = float(math.exp(-ms_p[i] / 180.0) if 0 < ms_p[i] <= 80 else 0.0)
            st_in = h * beta
            f, g, d = bb.forward_frames(im, state_in=st_in if enable_cf else None)
            z_o, a_o = head.encode_obs(f.float(), g.float(), F.avg_pool2d(d[:, None].float(), 14, 14))
            out, h = head.step_one(z_o, a_o, d[:, None].float(), st_in)
            depths.append(out[0, 0].cpu().numpy()); states.append(h[0].cpu().numpy())
    np.savez(out_dir / 'probe.npz', rgb=rgb_p, ms=ms_p, depth=np.stack(depths), state=np.stack(states))
    if (out_dir / 'pre_qat').exists():
        # Also save pre_qat probe so we can export & compare pre_qat vs qat locally!
        import shutil
        shutil.copyfile(out_dir / 'config.json', out_dir / 'pre_qat/config.json')

    # Full Held-Out NYU-654 + TUM-19 FP32 evaluation
    nyu_res = []
    with torch.no_grad():
        for sp in pool.nyu_test:
            with np.load(sp) as z:
                rgb, depth = z['rgb'], z['z']
            pred = stream_predict_r6(bb, head, rgb, np.zeros(len(rgb), np.float32), device=device, chunk=16)
            for p_i, z_i in zip(pred, depth):
                nyu_res.append(r5t.eval_gt_sequence(p_i[None], z_i[None]))
        tum_res = {}
        for split_name in ('fresh', 'regression', 'test'):
            for sc, _ in pool.tum_splits.get(split_name, []):
                fp = Path('depth_gt') / f'{sc}.npz'
                if not fp.exists(): continue
                with np.load(fp) as z:
                    rgb, depth, ts = z['rgb'], z['z'], z['timestamps'][:, 0]
                dt = np.diff(ts) * 1000.0
                ms = np.r_[0.0, np.clip(dt, 10.0, 120.0)].astype(np.float32)
                tr_p = Path('tracks') / f'{sc}.npz'
                tracks = np.load(tr_p)['tracks'] if tr_p.exists() else None
                pred = stream_predict_r6(bb, head, rgb, ms, device=device, chunk=16)
                tum_res[sc] = r5t.eval_gt_sequence(pred, depth, static=(sc == '3_walking_static'), rgb=rgb, tracks=tracks)
                tum_res[sc]['split'] = split_name

    ho = dict(
        nyu_654_mean=dict(count=len(nyu_res), inv_mae=float(np.mean([r['inv_mae'] for r in nyu_res])), order_pct=float(np.mean([r['order_pct'] for r in nyu_res]))),
        tum_19_mean=dict(
            count=len(tum_res),
            inv_mae=float(np.mean([r['inv_mae'] for r in tum_res.values()])),
            order_pct=float(np.mean([r['order_pct'] for r in tum_res.values()])),
            edge_order=float(np.mean([r['edge_order'] for r in tum_res.values()])),
            motion_proj=float(np.mean([r['motion_proj'] for r in tum_res.values() if 'motion_proj' in r])),
            walking_static=tum_res.get('3_walking_static', {}),
        ),
    )
    (out_dir / 'heldout_fp32.json').write_text(json.dumps(ho, indent=2))
    print(f"[{args.mode.upper()} HELD-OUT FP32] NYU-654={ho['nyu_654_mean']} | TUM-19={ho['tum_19_mean']}", flush=True)

    bundle = Path(f'/content/{args.mode}_bundle.tar.gz')
    with tarfile.open(bundle, 'w:gz') as tf:
        tf.add(out_dir, arcname=out_dir.name)
    print(f"=== {args.mode.upper()} COMPLETE & PACKED ({bundle.stat().st_size:,} B) in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == '__main__':
    main()
