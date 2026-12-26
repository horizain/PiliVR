"""PiliVR R6-A & R6-B Teacher Labeling Pipeline (DA3-Base Single-View OR Multi-View 8-Frame + VDA-Small + 3D Normals + Sky).
Upgrades over r5_teachers.py:
  1. Saves DA3-Base raw metric/ray-consistent inverse depth scale (`a_scale`: [p05, p50, p95]) for Global Physical Range Prior!
  2. Computes exact 3D Surface Normals (`norm_gt` at 168x296 int8 [-127,127]) directly from DA3-Base ray depth!
  3. Computes clean Far-Infinity / Sky mask (`sky_gt` at 168x296 bool) where DA3-Base & VDA-Small agree on far tail!
  4. Optional `--multiview 8` mode (for R6-B!): passes 8-frame overlapping windows JOINTLY through DA3-Base's
     cross-view alternating attention (`d_model(chunk[None])`) so R6-B's causal 84-token Cross-Frame ViT distills
     TRUE multi-view 3D geometric consistency from DA3-Base!
"""
import os, sys, json, time, hashlib, argparse, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ.update(HF_HUB_OFFLINE='1', SDL_AUDIODRIVER='dummy', SDL_VIDEODRIVER='dummy')
sys.path[:0] = ['/content/da3/src', '/content/vda']

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/content')
import r5_teachers as r5t

cv.setNumThreads(1)
torch.manual_seed(2026)


@torch.inference_mode()
def infer_da3_multiview(x, d_model, amp_dtype, win=8, overlap=2):
    """Run DA3-Base in TRUE Multi-View mode (`x_win[None]`, shape [1, S, 3, H, W]) via affine-stitched windows.
    Gives genuine multi-view 3D cross-frame consistency (impossible with single-frame S=1!).
    """
    T = x.shape[0]
    def run_mv(chunk):
        try:
            with torch.autocast('cuda', dtype=amp_dtype):
                o = d_model(chunk[None], export_feat_layers=[])
            dep = o['depth'].float().reshape(len(chunk), 294, 518)
            if not dep.isfinite().all() or (dep > 0).float().mean() < 0.99:
                o = d_model.model(chunk[None], export_feat_layers=[])
                dep = o['depth'].float().reshape(len(chunk), 294, 518)
            return dep.clamp_min(1e-3).reciprocal()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            mid = len(chunk) // 2
            return torch.cat([run_mv(chunk[:mid]), run_mv(chunk[mid:])], dim=0)

    if win <= 1:
        # Single-view mode (fast, matches R5/R6-A)
        raw = []
        for z in x.split(4):
            with torch.autocast('cuda', dtype=amp_dtype):
                o = d_model(z[:, None], export_feat_layers=[])
            if not torch.isfinite(o['depth']).all():
                o = d_model.model(z[:, None], export_feat_layers=[])
            raw.append(o['depth'].float().reshape(len(z), 294, 518))
        return torch.cat(raw).clamp_min(1e-3).reciprocal()

    if T <= win:
        return run_mv(x)

    stride = max(1, win - overlap)
    starts = list(range(0, max(1, T - win), stride))
    if starts[-1] + win < T:
        starts.append(T - win)

    acc = None
    for s in starts:
        chunk_out = run_mv(x[s:s + win])
        if acc is None:
            acc = chunk_out
            cur_end = s + win
            continue
        ov = cur_end - s
        prev_ov = acc[-ov:, ::4, ::4].double()
        new_ov = chunk_out[:ov, ::4, ::4].double()
        mx, my = new_ov.mean(), prev_ov.mean()
        var = ((new_ov - mx) ** 2).mean().clamp_min(1e-10)
        cov = ((new_ov - mx) * (prev_ov - my)).mean()
        a = (cov / var).clamp(0.2, 5.0).float()
        b = (my - a.double() * mx).float()
        aligned = (chunk_out * a + b).clamp_min(1e-4)
        alpha = torch.linspace(0.0, 1.0, ov, device=x.device).view(ov, 1, 1)
        acc = torch.cat([acc[:-ov], acc[-ov:] * (1.0 - alpha) + aligned[:ov] * alpha, aligned[ov:]], dim=0)
        cur_end = s + win
    return acc


@torch.inference_mode()
def infer_r6_teachers(rgb, d_model, v_model, multiview=1):
    t = torch.from_numpy(rgb).to('cuda').float().permute(0, 3, 1, 2) / 255.0
    x = (t - t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    vd = r5t.infer_vda_long(x, v_model, amp_dtype, win=32, overlap=8)
    inv_d = infer_da3_multiview(x, d_model, amp_dtype, win=multiview, overlap=2)
    assert torch.isfinite(inv_d).all() and torch.isfinite(vd).all()

    # Compute 3D Surface Normals at DPT f3 resolution (168x296) directly on GPU from DA3 metric/ray depth (1/inv_d)!
    Z = F.interpolate(inv_d.clamp_min(1e-3).reciprocal()[:, None], size=(168, 296), mode='bilinear', align_corners=False)[:, 0]
    H0, W0 = 168, 296
    fx = fy = float(W0) * 0.92  # ~57 deg standard horizontal FOV prior for general video
    ys = torch.arange(H0, device='cuda', dtype=torch.float32).view(1, H0, 1)
    xs = torch.arange(W0, device='cuda', dtype=torch.float32).view(1, 1, W0)
    X = (xs - (W0 - 1) * 0.5) * Z / fx
    Y = (ys - (H0 - 1) * 0.5) * Z / fy
    P = torch.stack([X, Y, Z], dim=1)
    dx = F.pad(P[:, :, :, 2:] - P[:, :, :, :-2], (1, 1, 0, 0), mode='replicate') * 0.5
    dy = F.pad(P[:, :, 2:, :] - P[:, :, :-2, :], (0, 0, 1, 1), mode='replicate') * 0.5
    n = torch.cross(dy, dx, dim=1)
    n = n * torch.where(n[:, 2:3] > 0, -1.0, 1.0)
    n = F.normalize(n, p=2, dim=1, eps=1e-6)
    # Valid smooth normal mask (exclude huge depth jumps where finite diff straddles occlusion boundary!)
    grad_z = (F.pad(Z[:, :, 2:] - Z[:, :, :-2], (1, 1, 0, 0), mode='replicate').abs() +
              F.pad(Z[:, 2:, :] - Z[:, :-2, :], (0, 0, 1, 1), mode='replicate').abs()) / Z.clamp_min(1e-3)
    n_valid = (grad_z < 0.14)

    # Save compact int8 normals (-127..127) + valid mask + DA3 raw scale stats [p05, p50, p95]
    n_i8 = (n.clamp(-1.0, 1.0) * 127.0).round().to(torch.int8).cpu().numpy()
    nv_np = n_valid.cpu().numpy()
    inv_np = inv_d.cpu().numpy()
    a_stats = np.percentile(inv_np[:, ::5, ::5], [5, 50, 95]).astype(np.float32)
    return inv_np, vd.cpu().numpy(), n_i8, nv_np, a_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw_dir', default='r5_raw')
    ap.add_argument('--out_dir', default='r6_prepared')
    ap.add_argument('--multiview', type=int, default=1, help='1=single-view DA3 (R6-A), 8=multi-view 8-frame DA3 (R6-B)')
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    while not Path('versions.json').exists():
        time.sleep(3)

    d_model, v_model = r5t.load_teachers()
    print(f"R6 Teachers loaded (multiview={args.multiview}, GPU cap={torch.cuda.get_device_capability()}).", flush=True)

    seen_skip, in_flight, futs = set(), set(), []
    ok = skip = err = 0
    t0 = time.time()

    def finalize(f, meta, rgb, a, b, n_i8, nv_np, a_stats, corr):
        dst = out_dir / f.name
        meta_dst = out_dir / f.with_suffix('.json').name
        gray, flow, vis = r5t.compute_dis_flow(rgb)
        vis_mean = float(vis.mean())
        if vis_mean < 0.25:
            return ('skip', f.stem, f"low vis={vis_mean:.3f}")
        try:
            d_al, v_al, w_al, ab = r5t.align_teachers(a, b, (gray > 5) & (gray < 253))
        except AssertionError as e:
            return ('skip', f.stem, str(e))
        # Far-infinity / sky mask at 168x296: bottom 8% agreed by BOTH DA3-Base and VDA-Small!
        d_lo = np.percentile(d_al[:, ::5, ::5], 8)
        v_lo = np.percentile(v_al[:, ::5, ::5], 8)
        sky_full = ((d_al <= d_lo) & (v_al <= v_lo) & (w_al > 0.45)).astype(np.uint8)
        sky_168 = np.stack([cv.resize(s, (296, 168), interpolation=cv.INTER_NEAREST) for s in sky_full]).astype(bool)

        tmp = dst.with_suffix('.part.npz')
        np.savez(
            tmp,
            d=d_al.clip(-4, 4).astype(np.float16),
            v=v_al.clip(-4, 4).astype(np.float16),
            w=w_al.astype(np.float16),
            flow=flow.astype(np.float16),
            vis=vis,
            normals=n_i8,        # (T, 3, 168, 296) int8
            n_valid=nv_np,       # (T, 168, 296) bool
            sky=sky_168,         # (T, 168, 296) bool
            a_stats=a_stats,     # (3,) float32 [p05, p50, p95] of DA3-Base inv_depth
        )
        os.replace(tmp, dst)
        stats = dict(
            clip=f.stem, split=meta['split'], domain=meta['domain'],
            frames=int(len(rgb)), fps=float(meta.get('fps', 30.0)),
            correlation=corr, weight=float(w_al.mean()), visible=vis_mean,
            multiview=args.multiview, sha256=meta['sha256'],
        )
        meta_dst.write_text(json.dumps(stats, indent=2))
        return ('ok', f.stem, f"corr={corr:.3f} vis={vis_mean:.2f}")

    def drain(block=False):
        nonlocal ok, skip, err, futs
        keep = []
        for fn, fut in futs:
            if block or fut.done():
                in_flight.discard(fn)
                try:
                    kind, stem, msg = fut.result()
                    if kind == 'ok':
                        ok += 1
                        if ok % 20 == 0:
                            print(f"[r6_prep ok={ok} skip={skip}] {stem:34s} {msg} ({time.time()-t0:.0f}s)", flush=True)
                    else:
                        skip += 1; seen_skip.add(fn)
                except Exception:
                    err += 1; seen_skip.add(fn); traceback.print_exc()
            else:
                keep.append((fn, fut))
        futs = keep

    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            drain(block=False)
            raw_files = sorted(f for f in raw_dir.glob('*.npz') if not f.name.startswith('blind_r5--'))
            did_work = False
            for f in raw_files:
                if f.name in in_flight or f.name in seen_skip or not f.with_suffix('.json').exists():
                    continue
                dst = out_dir / f.name
                if dst.exists() and dst.with_suffix('.json').exists():
                    continue
                while len(futs) >= 10:
                    time.sleep(0.2); drain(block=False)
                did_work = True
                try:
                    meta = json.loads(f.with_suffix('.json').read_text())
                    rgb = np.load(f)['rgb'][:32]
                    if len(rgb) < 20:
                        seen_skip.add(f.name); continue
                    a, b, n_i8, nv_np, a_stats = infer_r6_teachers(rgb, d_model, v_model, multiview=args.multiview)
                    corr = float(np.median([float(np.corrcoef(i[::5, ::5].ravel(), j[::5, ::5].ravel())[0, 1]) for i, j in zip(a, b)]))
                    if not np.isfinite(corr) or corr < 0.45:
                        skip += 1; seen_skip.add(f.name); continue
                    in_flight.add(f.name)
                    futs.append((f.name, pool.submit(finalize, f, meta, rgb, a, b, n_i8, nv_np, a_stats, corr)))
                except Exception:
                    err += 1; seen_skip.add(f.name); traceback.print_exc()
            if not did_work:
                if (raw_dir / 'raw.done').exists():
                    drain(block=True); break
                time.sleep(3)

    (out_dir / 'done').touch()
    print(f"R6 Teacher Prep DONE: ok={ok} skip={skip} err={err} in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
