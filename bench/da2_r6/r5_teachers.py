"""Stage 1B: Dual-teacher labeling (DA3-Base + VDA-Small) + DIS optical flow + Blind-R5 flow cache.
- train & dev clips: compute DA3-Base inv_depth, VDA-Small temporal depth, Huber-IRLS alignment,
  agreement weights, and DIS optical flow + forward-backward visibility mask.
- blind_r5 clips: compute ONLY DIS optical flow + visibility mask + realistic frame timestamps (ms)
  for strictly unseen local QNN W8A16 closed-loop evaluation (NO teacher weights ever used in training!).
"""
import os, sys, json, time, hashlib, argparse, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ.update(HF_HUB_OFFLINE='1', SDL_AUDIODRIVER='dummy', SDL_VIDEODRIVER='dummy')
sys.path[:0] = ['/content/da3/src', '/content/vda']

import cv2 as cv
import numpy as np
import torch

cv.setNumThreads(1)
torch.manual_seed(2026)


def align_teachers(a, b, valid):
    """Clip-wise robust Huber-IRLS alignment of DA3-Base inv_depth (a) to VDA-Small (b)."""
    q05, q50, q95 = np.percentile(b[valid], [5, 50, 95])
    assert q95 - q05 > 1e-5, f"degenerate VDA span {q95 - q05}"
    b = (b - q50) / (q95 - q05)
    coeff = []
    for x, y, m in zip(a, b, valid):
        m = m[::4, ::4]
        xx = x[::4, ::4][m].astype('d')
        yy = y[::4, ::4][m].astype('d')
        weights = np.ones_like(xx)
        for _ in range(4):
            mx = np.average(xx, weights=weights)
            my = np.average(yy, weights=weights)
            A = (weights * (xx - mx) * (yy - my)).sum() / max(1e-12, (weights * (xx - mx) ** 2).sum())
            B = my - A * mx
            weights = np.minimum(1.0, 0.045 / np.maximum(1e-6, np.abs(A * xx + B - yy)))
        coeff.append((A, B))
    ab = np.array(coeff, 'f')
    assert np.all(ab[:, 0] > 0) and np.isfinite(ab).all(), "non-positive teacher slope"
    smooth = np.pad(ab, ((1, 1), (0, 0)), mode='edge')
    ab = 0.12 * smooth[2:] + 0.76 * ab + 0.12 * smooth[:-2]
    d = a * ab[:, 0, None, None] + ab[:, 1, None, None]
    w = valid.astype('f') / (1.0 + np.square((d - b) / 0.11))
    return d.astype('f'), b.astype('f'), w.astype('f'), ab


def compute_dis_flow(rgb):
    """Compute DIS optical flow (t -> t-1) and strict forward-backward consistency visibility mask."""
    gray = np.stack([cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in rgb])
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xy = np.mgrid[:294, :518][::-1].transpose(1, 2, 0).astype('f')
    flows, vis_list = [], []
    for prev, cur in zip(gray[:-1], gray[1:]):
        fl = dis.calc(cur, prev, None)
        rev = dis.calc(prev, cur, None)
        uv = xy + fl
        warped_rev = cv.remap(rev, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        warped_prev = cv.remap(prev.astype('f'), uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        err = np.linalg.norm(warped_rev + fl, axis=-1)
        diff = np.abs(warped_prev - cur.astype('f'))
        mask = (uv[..., 0] > 0) & (uv[..., 0] < 517) & (uv[..., 1] > 0) & (uv[..., 1] < 293) & (err < 1.2) & (diff < 24.0)
        flows.append(fl)
        vis_list.append(mask)
    return gray, np.stack(flows), np.stack(vis_list)


def load_teachers():
    from video_depth_anything.video_depth import VideoDepthAnything
    from depth_anything_3.api import DepthAnything3
    v = VideoDepthAnything(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
    v.load_state_dict(
        torch.load('Video-Depth-Anything-Small/video_depth_anything_vits.pth', weights_only=True, map_location='cpu'),
        strict=True
    )
    d = DepthAnything3.from_pretrained('DA3-BASE').eval().cuda()
    return d, v.cuda().eval()


@torch.inference_mode()
def infer_vda_long(x, v_model, amp_dtype, win=32, overlap=8):
    """Run VDA-Small (max 32 frames per pass) on arbitrary clip length via overlapping affine-stitched windows."""
    T = x.shape[0]
    def run_win(chunk):
        with torch.autocast('cuda', dtype=amp_dtype):
            out = v_model(chunk[None])[0].float()
        if not out.isfinite().all():
            out = v_model(chunk[None])[0].float()
        return out

    if T <= win:
        return run_win(x)

    stride = win - overlap
    starts = list(range(0, max(1, T - win), stride))
    if starts[-1] + win < T:
        starts.append(T - win)

    acc = None
    for idx_w, s in enumerate(starts):
        chunk_out = run_win(x[s:s + win])  # (win, H, W)
        if acc is None:
            acc = chunk_out
            cur_end = s + win
            continue
        ov = cur_end - s
        assert ov >= 4
        # Fit positive affine (a * new + b ≈ prev) on the overlap frames
        prev_ov = acc[-ov:, ::4, ::4].double()
        new_ov = chunk_out[:ov, ::4, ::4].double()
        mx, my = new_ov.mean(), prev_ov.mean()
        var = ((new_ov - mx) ** 2).mean().clamp_min(1e-10)
        cov = ((new_ov - mx) * (prev_ov - my)).mean()
        a = (cov / var).clamp(0.1, 10.0).float()
        b = (my - a.double() * mx).float()
        aligned = chunk_out * a + b
        # Smooth linear cross-fade over overlap region
        alpha = torch.linspace(0.0, 1.0, ov, device=x.device).view(ov, 1, 1)
        blended = acc[-ov:] * (1.0 - alpha) + aligned[:ov] * alpha
        acc = torch.cat([acc[:-ov], blended, aligned[ov:]], dim=0)
        cur_end = s + win
    assert acc.shape[0] == T
    return acc


@torch.inference_mode()
def infer_teachers(rgb, d_model, v_model):
    t = torch.from_numpy(rgb).to('cuda').float().permute(0, 3, 1, 2) / 255.0
    x = (t - t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    vd = infer_vda_long(x, v_model, amp_dtype, win=32, overlap=8)
    raw = []
    for z in x.split(4):
        with torch.autocast('cuda', dtype=amp_dtype):
            o = d_model(z[:, None], export_feat_layers=[])
        if not torch.isfinite(o['depth']).all():
            o = d_model.model(z[:, None], export_feat_layers=[])
        raw.append(o['depth'].float().reshape(len(z), 294, 518))
    depth = torch.cat(raw)
    assert torch.isfinite(depth).all() and torch.isfinite(vd).all() and (depth > 0).float().mean() > 0.999
    return depth.clamp_min(1e-3).reciprocal().cpu().numpy(), vd.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw_dir', default='r5_raw')
    ap.add_argument('--out_dir', default='r5_prepared')
    ap.add_argument('--blind_out', default='blind_r5_cache')
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    blind_out = Path(args.blind_out); blind_out.mkdir(parents=True, exist_ok=True)

    # Wait for fetch_models to finish before loading teachers
    while not Path('versions.json').exists():
        time.sleep(3)

    d_model, v_model = load_teachers()
    print(f"Teachers loaded (GPU cap={torch.cuda.get_device_capability()}). Streaming r5_raw/ with 4-worker CPU flow pool...", flush=True)

    seen_skip = set()
    in_flight = set()
    futs = []
    ok = skip = err = blind_ok = 0
    t0 = time.time()

    def finalize_blind(f):
        dst = blind_out / f.name
        meta = json.loads(f.with_suffix('.json').read_text())
        rgb = np.load(f)['rgb']
        assert hashlib.sha256(rgb).hexdigest() == meta['sha256']
        gray, flow, vis = compute_dis_flow(rgb)
        fps = max(15.0, min(60.0, float(meta.get('fps', 30.0))))
        dt = 1000.0 / fps
        ms = np.array([0.0] + [dt] * (len(rgb) - 1), dtype=np.float32)
        tmp = dst.with_suffix('.part.npz')
        np.savez(tmp, rgb=rgb, flow=flow.astype(np.float16), vis=vis, ms=ms)
        os.replace(tmp, dst)
        info = dict(meta, visible=float(vis.mean()), mean_flow=float(np.linalg.norm(flow, axis=-1).mean()), dt_ms=float(dt))
        dst.with_suffix('.json').write_text(json.dumps(info, indent=2))
        return ('blind', f.stem, f"vis={info['visible']:.2f} flow={info['mean_flow']:.1f}")

    def finalize_labeled(f, meta, rgb, a, b, corr):
        dst = out_dir / f.name
        meta_dst = out_dir / f.with_suffix('.json').name
        gray, flow, vis = compute_dis_flow(rgb)
        vis_mean = float(vis.mean())
        if vis_mean < 0.25:
            return ('skip', f.stem, f"low vis={vis_mean:.3f}")
        try:
            d_al, v_al, w_al, ab = align_teachers(a, b, (gray > 5) & (gray < 253))
        except AssertionError as e:
            return ('skip', f.stem, str(e))
        assert np.isfinite(flow).all() and np.isfinite(d_al).all() and np.isfinite(v_al).all()
        tmp = dst.with_suffix('.part.npz')
        np.savez(
            tmp,
            d=d_al.clip(-4, 4).astype(np.float16),
            v=v_al.clip(-4, 4).astype(np.float16),
            w=w_al.astype(np.float16),
            flow=flow.astype(np.float16),
            vis=vis,
            coeff=ab,
        )
        os.replace(tmp, dst)
        stats = dict(
            clip=f.stem, split=meta['split'], domain=meta['domain'],
            frames=int(len(rgb)), fps=float(meta.get('fps', 30.0)),
            correlation=corr, weight=float(w_al.mean()), visible=vis_mean,
            mean_flow=float(np.linalg.norm(flow, axis=-1).mean()), sha256=meta['sha256'],
        )
        meta_dst.write_text(json.dumps(stats, indent=2))
        return ('ok', f.stem, f"corr={corr:.3f} vis={vis_mean:.2f}")

    def drain(block=False):
        nonlocal ok, skip, err, blind_ok, futs
        keep = []
        for fn, fut in futs:
            if block or fut.done():
                in_flight.discard(fn)
                try:
                    kind, stem, msg = fut.result()
                    if kind == 'ok':
                        ok += 1
                        if ok % 15 == 0:
                            print(f"[prepared ok={ok} skip={skip} blind={blind_ok}] {stem:34s} {msg} ({time.time()-t0:.0f}s)", flush=True)
                    elif kind == 'blind':
                        blind_ok += 1
                        print(f"[blind_r5 {blind_ok:2d}] {stem:36s} {msg}", flush=True)
                    else:
                        skip += 1
                        seen_skip.add(fn)
                        print(f"[SKIP {msg}] {stem}", flush=True)
                except Exception:
                    err += 1
                    seen_skip.add(fn)
                    print(f"ERROR CPU {fn}:", flush=True)
                    traceback.print_exc()
            else:
                keep.append((fn, fut))
        futs = keep

    with ThreadPoolExecutor(max_workers=4) as cpu_pool:
        while True:
            drain(block=False)
            raw_files = sorted(raw_dir.glob('*.npz'))
            did_work = False

            for f in raw_files:
                if f.name in in_flight or f.name in seen_skip or not f.with_suffix('.json').exists():
                    continue
                if f.name.startswith('blind_r5--'):
                    dst = blind_out / f.name
                    if dst.exists() and dst.with_suffix('.json').exists():
                        continue
                    in_flight.add(f.name)
                    futs.append((f.name, cpu_pool.submit(finalize_blind, f)))
                    did_work = True
                    continue

                dst = out_dir / f.name
                meta_dst = out_dir / f.with_suffix('.json').name
                if dst.exists() and meta_dst.exists():
                    continue
                # Bound CPU queue depth to avoid RAM spike (max 12 clips in flight)
                while len(futs) >= 12:
                    time.sleep(0.2)
                    drain(block=False)
                did_work = True
                try:
                    meta = json.loads(f.with_suffix('.json').read_text())
                    rgb = np.load(f)['rgb']
                    assert hashlib.sha256(rgb).hexdigest() == meta['sha256']
                    a, b = infer_teachers(rgb, d_model, v_model)
                    corr_list = [float(np.corrcoef(i[::5, ::5].ravel(), j[::5, ::5].ravel())[0, 1]) for i, j in zip(a, b)]
                    corr = float(np.median(corr_list))
                    if not np.isfinite(corr) or corr < 0.45:
                        skip += 1
                        seen_skip.add(f.name)
                        print(f"[SKIP low corr={corr:.3f}] {f.stem}", flush=True)
                        continue
                    in_flight.add(f.name)
                    futs.append((f.name, cpu_pool.submit(finalize_labeled, f, meta, rgb, a, b, corr)))
                except Exception:
                    err += 1
                    seen_skip.add(f.name)
                    print(f"ERROR GPU {f.stem}:", flush=True)
                    traceback.print_exc()

            if not did_work:
                if (raw_dir / 'raw.done').exists():
                    drain(block=True)
                    break
                time.sleep(3)

    (blind_out / 'done').touch()
    (out_dir / 'done').touch()
    print(f"Stage 1B DONE: ok={ok} skip={skip} err={err} blind={blind_ok} total_time={time.time()-t0:.1f}s", flush=True)

if __name__ == '__main__':
    main()
