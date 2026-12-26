"""PiliVR R5.1 (R5_v2) End-to-End Export, QNN HTP V69 Compilation & Complete W8A16 Verification Suite.
Runs ALL apples-to-apples real HTP V69 W8A16 benchmarks comparing R3, R3-PC, R4, and R5_v2:
  1. PyTorch <-> ONNX 10-step closed-loop parity + exact static frame 7==8 zero-leak check
  2. QAIRT 2.53 HTP V69 compilation (160-frame closed-loop calib, --use_per_channel_quantization)
  3. Legacy long_q (11x12f, host 3ba0725 + h976 97679dd)
  4. Legacy sensorq (24 NYU + 4 TUM incl. 3_walking_static transition_strength)
  5. Irregular cadence (ms=17 spike, ms=80/81 cliff) + 120f long-rollout drift & state saturation
  6. Strictly unseen Blind-R5 (31 clips x 24f = 744 W8A16 frames across 10 domains) with full paired stats
  7. Synthetic HUD & Stage-Strobe W8A16 stress test (R4 vs R5_v2 on 10 Blind-R5 clips!)
  8. Legacy 39-blind + 54-test + 4-cadence FP32 replay.so comparison
"""
import os, sys, json, time, math, ctypes, argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import onnxruntime as ort

sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
import r5_export as r5e
import r5_local_eval as ev

cv.setNumThreads(1)
R4_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r4_depth_1225')
R5_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
RC_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/next_depth_1224/replay_cache')
CALIB_DIR = R5_DIR / 'r5_calib_clips'
H, W = 294, 518


def make_stress_hud(h=H, w=W):
    """Unseen deterministic HUD overlay for W8A16 stress testing."""
    z = np.zeros((h, w, 4), np.uint8)
    cv.rectangle(z, (340, 12), (506, 36), (18, 25, 40, 225), -1)
    cv.rectangle(z, (346, 18), (470, 25), (245, 115, 78, 250), -1)
    cv.circle(z, (42, 44), 28, (64, 80, 88, 205), -1)
    cv.circle(z, (42, 44), 25, (240, 230, 188, 255), 2)
    cv.putText(z, 'SCORE  9980', (155, 272), cv.FONT_HERSHEY_DUPLEX, 0.80, (20, 20, 20, 255), 4, cv.LINE_AA)
    cv.putText(z, 'SCORE  9980', (155, 272), cv.FONT_HERSHEY_DUPLEX, 0.80, (255, 255, 255, 255), 2, cv.LINE_AA)
    return z


def run_w8a16_hud_strobe_stress(models_dict, out_json, n_clips=10, n_frames=12):
    """Compare real QNN HTP V69 W8A16 HUD & Stage-Strobe invariance across models on unseen Blind-R5 clips!"""
    if Path(out_json).exists():
        return json.loads(Path(out_json).read_text())
    hud_rgba = make_stress_hud()
    alpha = hud_rgba[..., 3:4].astype(np.float32) / 255.0
    hud_rgb = hud_rgba[..., :3].astype(np.float32)
    hud_mask = (hud_rgba[..., 3] > 128)

    # Pick 1 unseen Blind-R5 clip per domain (10 domains!)
    by_dom = {}
    for f in sorted((R5_DIR / 'blind_r5_cache').glob('blind_r5--*.npz')):
        info = json.loads(f.with_suffix('.json').read_text())
        if info['domain'] not in by_dom:
            by_dom[info['domain']] = f
    files = list(by_dom.values())[:n_clips]

    clips = []
    for f in files:
        info = json.loads(f.with_suffix('.json').read_text())
        with np.load(f) as z:
            rgb = z['rgb'][:n_frames].copy()
            ms = z['ms'][:n_frames].copy()
        # HUD variant
        rgb_hud = np.clip(rgb.astype(np.float32) * (1.0 - alpha[None]) + hud_rgb[None] * alpha[None], 0, 255).round().astype(np.uint8)
        # Strobe variant (+/-28% alternating exposure flicker!)
        gains = np.array([1.28 if t % 2 else 0.72 for t in range(n_frames)], np.float32)[:, None, None, None]
        rgb_str = np.clip(rgb.astype(np.float32) * gains, 0, 255).round().astype(np.uint8)
        clips.append((info['domain'], f.stem, rgb, rgb_hud, rgb_str, ms))

    out = {}
    for tag, bin_path in models_dict.items():
        t0 = time.time()
        jobs = []
        for dom, stem, r0, rh, rs, ms in clips:
            jobs.append((f"{dom}__clean", r0, ms, False))
            jobs.append((f"{dom}__hud", rh, ms, False))
            jobs.append((f"{dom}__strobe", rs, ms, False))
        got = {}
        with ProcessPoolExecutor(max_workers=8, initializer=ev._init_qnn_worker, initargs=(bin_path, None)) as pool:
            for key, q_d, _, _, _ in pool.map(ev._run_qnn_job, jobs):
                got[key] = q_d
        hud_errs, str_errs = {}, {}
        for dom, *_ in clips:
            d0 = got[f"{dom}__clean"]
            dh = got[f"{dom}__hud"]
            ds = got[f"{dom}__strobe"]
            span = max(1e-5, float(np.ptp(np.percentile(d0[:, ::5, ::5], [5, 95]))))
            hud_errs[dom] = float(np.abs(dh - d0)[:, hud_mask].mean() / span)
            str_errs[dom] = float(np.abs(ds - d0).mean() / span)
        out[tag] = dict(
            hud_mean_rel=float(np.mean(list(hud_errs.values()))),
            strobe_mean_rel=float(np.mean(list(str_errs.values()))),
            per_domain_hud=hud_errs,
            per_domain_strobe=str_errs,
        )
        print(f"[W8A16 Stress {tag:8s}] HUD_rel={out[tag]['hud_mean_rel']:.5f} Strobe_rel={out[tag]['strobe_mean_rel']:.5f} ({time.time()-t0:.1f}s)", flush=True)
    Path(out_json).write_text(json.dumps(out, indent=2))
    return out


def run_fp32_legacy_suite(tag, onnx_path, out_json):
    """Run legacy 39-blind + 54-test + 4-cadence FP32 ONNX replay.so suite (apples-to-apples with R3/R4!)."""
    if Path(out_json).exists():
        return json.loads(Path(out_json).read_text())
    fn_3ba = ev.load_replay(R4_DIR / 'host/replay.so')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opt, providers=['CPUExecutionProvider'])

    res = defaultdict(dict)
    t0 = time.time()
    files = sorted(RC_DIR.glob('*.npz'))
    for i, f in enumerate(files, 1):
        prefix = f.stem.split('--')[0]
        if prefix not in ('blind', 'test', 'cadence'):
            continue
        with np.load(f) as z:
            rgb = z['rgb']; vis = z['vis']; fl = z['flow']
            ms = z['ms'] if 'ms' in z else np.array([0.0] + [33.3] * (len(rgb) - 1), np.float32)
        h = np.zeros((1, 16, 21, 37), np.float32)
        ys = []
        for t in range(len(rgb)):
            dt = float(ms[t])
            beta = np.float32(math.exp(-dt / 180.0) if 0 < dt <= 80.0 else 0.0)
            y, h = sess.run(None, {'image_rgb_u8': rgb[t].transpose(2, 0, 1)[None].astype(np.float32), 'state_in': h * beta})
            ys.append(y[0, 0])
        raw = np.stack(ys)
        skip = (ms <= 0) | (ms > 80)
        st = ev.eval_player_replay(raw, rgb, vis, fl, skip, fn_3ba)
        if st is not None:
            res[prefix][f.stem] = st
        if i % 20 == 0 or i == len(files):
            print(f"  [{tag} FP32 legacy {i}/{len(files)}] ({time.time()-t0:.0f}s)", flush=True)
    out = dict(res)
    Path(out_json).write_text(json.dumps(out, indent=2))
    for k in ('blind', 'test', 'cadence'):
        if k in out and out[k]:
            st_m = np.mean([v['stereo'] for v in out[k].values()])
            rw_m = np.mean([v['raw'] for v in out[k].values()])
            print(f"  [{tag} FP32 {k:7s} n={len(out[k]):2d}] stereo={st_m:.5f} raw={rw_m:.5f}", flush=True)
    return out


def print_full_scorecard(tag, run_dir, eval_dir):
    eval_dir = Path(eval_dir)
    # 1. long_q comparison
    plan = json.loads((R4_DIR / 'R4-review/long_q/plan.json').read_text())
    doms = list(plan.keys())
    clean9 = [d for d in doms if d not in ('TelevisionClip', 'HowTo')]
    lq_map = {
        'R3':    json.loads((R4_DIR / 'R4-review/long_q/R3.json').read_text()),
        'R3-PC': json.loads((R5_DIR / 'stage0/R3-PC_long_q.json').read_text()),
        'R4':    json.loads((R4_DIR / 'R4-review/long_q/selected.json').read_text()),
        'R5.0':  json.loads((R5_DIR / 'eval_r5/R5_qat250_long_q.json').read_text()),
        tag:     json.loads((eval_dir / f'{tag}_long_q.json').read_text()),
    }
    print("\n" + "=" * 96)
    print("1. REAL QNN HTP V69 W8A16 — LEGACY long_q (11 clips x 12f)")
    print("=" * 96)
    for k, v in lq_map.items():
        w11 = np.mean([v[d]['w8a16']['stereo'] for d in doms])
        f11 = np.mean([v[d]['fp32']['stereo'] for d in doms])
        r11 = np.mean([v[d]['w8a16']['raw'] for d in doms])
        c9 = np.mean([v[d]['w8a16']['stereo'] for d in clean9])
        sp = np.mean([v[d]['w8a16']['span'] for d in doms])
        dmae = np.mean([v[d]['q_err']['depth_rel_mae'] for d in doms]) if 'q_err' in v[doms[0]] else np.mean([e['depth_rel_mae'] for d in doms for e in v[d]['frame_errors']])
        smae = np.mean([v[d]['q_err']['state_mae'] for d in doms]) if 'q_err' in v[doms[0]] else np.mean([e['state_mae'] for d in doms for e in v[d]['frame_errors']])
        print(f"  {k:8s} | W8_st11={w11:.5f} FP_st11={f11:.5f} Qpen={100*(w11/f11-1):+6.2f}% | W8_raw={r11:.5f} Clean9={c9:.5f} span={sp:.2f} | dMAE={dmae:.5f} sMAE={smae:.5f}")
    print("\n  Per-domain W8A16 stereo (3ba0725):")
    for d in doms:
        r3p = lq_map['R3-PC'][d]['w8a16']['stereo']
        r4v = lq_map['R4'][d]['w8a16']['stereo']
        c_v = lq_map[tag][d]['w8a16']['stereo']
        print(f"    {d:15s}: R3-PC={r3p:.5f}  R4={r4v:.5f}  {tag}={c_v:.5f}  (vs R3-PC {100*(c_v/r3p-1):+6.2f}%, vs R4 {100*(c_v/r4v-1):+6.2f}%)")

    # 2. sensorq comparison
    print("\n" + "=" * 96)
    print("2. REAL QNN HTP V69 W8A16 — sensorq (24 NYU + 4 TUM incl. 3_walking_static)")
    print("=" * 96)
    sq_files = {
        'R3-PC': R5_DIR / 'baselines/R3-PC_sensorq.json',
        'R4':    R4_DIR / 'R4-review/sensorq/selected.json',
        'R5.0':  R5_DIR / 'eval_r5/R5_qat250_sensorq.json',
        tag:     eval_dir / f'{tag}_sensorq.json',
    }
    for k, fp in sq_files.items():
        if not fp.exists(): continue
        s = json.loads(fp.read_text())
        nyu_m = np.mean([v['inv_mae'] for v in s['nyu'].values()])
        tum_m = np.mean([v['inv_mae'] for v in s['tum'].values()])
        wt = s['tum']['3_walking_static']['transition_strength']
        ws = s['tum']['3_walking_static']['stationary_mae']
        print(f"  {k:8s} | NYU_W8_MAE={nyu_m:.5f}  TUM4_W8_MAE={tum_m:.5f}  walk_trans={wt:.4f}  walk_stat_mae={ws:.5f}")

    # 3. Irregular + 120f drift
    print("\n" + "=" * 96)
    print("3. REAL QNN HTP V69 W8A16 — IRREGULAR CADENCE (ms=17) & 120-FRAME DRIFT")
    print("=" * 96)
    for k, fp in [
        ('R3',    R5_DIR / 'baselines/R3_irr_drift.json'),
        ('R3-PC', R5_DIR / 'baselines/R3-PC_irr_drift.json'),
        ('R4',    R5_DIR / 'baselines/R4_irr_drift.json'),
        ('R5.0',  R5_DIR / 'eval_r5/R5_qat250_irr_drift.json'),
        (tag,     eval_dir / f'{tag}_irr_drift.json'),
    ]:
        if not fp.exists(): continue
        d = json.loads(fp.read_text())
        print(f"  {k:8s} | ms17_dMAE={d['ms17_depth_rel_mae']:.5f} ms17_sMAE={d['ms17_state_mae']:.5f} | sat98={d['long_120f_state_sat98_pct']:.2f}% drift={d['long_120f_cycle_drift_rel']:.5f} spanR={d['long_120f_span_ratio']:.3f}")

    # 4. Strictly Unseen Blind-R5 (31 clips x 24f = 744 W8A16 frames!)
    print("\n" + "=" * 96)
    print("4. STRICTLY UNSEEN BLIND-R5 (31 clips x 24f = 744 REAL QNN W8A16 FRAMES across 10 domains)")
    print("=" * 96)
    b_r3  = json.loads((R5_DIR / 'baselines/R3_blind_r5.json').read_text())
    b_r3p = json.loads((R5_DIR / 'baselines/R3-PC_blind_r5.json').read_text())
    b_r4  = json.loads((R5_DIR / 'baselines/R4_blind_r5.json').read_text())
    b_c   = json.loads((eval_dir / f'{tag}_blind_r5.json').read_text())
    keys = sorted(b_c.keys())
    for player_k in ('w8a16_3ba', 'w8a16_976'):
        print(f"\n  --- Player {player_k} (stereo residual, lower=better) ---")
        for bname, bdat in [('R3', b_r3), ('R3-PC', b_r3p), ('R4', b_r4)]:
            st = ev.paired_stats([bdat[k][player_k]['stereo'] for k in keys], [b_c[k][player_k]['stereo'] for k in keys])
            st_raw = ev.paired_stats([bdat[k][player_k]['raw'] for k in keys], [b_c[k][player_k]['raw'] for k in keys])
            st_p95 = ev.paired_stats([bdat[k][player_k]['p95'] for k in keys], [b_c[k][player_k]['p95'] for k in keys])
            print(f"    {tag} vs {bname:5s} STEREO | RoM={st['ratio_of_means_pct']:+6.2f}% (CI {st['rom_ci95'][0]:+.1f}..{st['rom_ci95'][1]:+.1f}%) | "
                  f"Med={st['median_rel_pct']:+6.2f}% (CI {st['med_ci95'][0]:+.1f}..{st['med_ci95'][1]:+.1f}%) | MeanRel={st['mean_rel_pct']:+6.2f}% | Wins={st['wins']} | p={st['wilcoxon_p']:.4f}")
            print(f"    {tag} vs {bname:5s} RAW/P95| RAW RoM={st_raw['ratio_of_means_pct']:+6.2f}% Med={st_raw['median_rel_pct']:+6.2f}% ({st_raw['wins']}) | P95 RoM={st_p95['ratio_of_means_pct']:+6.2f}% Med={st_p95['median_rel_pct']:+6.2f}% ({st_p95['wins']})")
    # Span & Q-error summary on Blind-R5
    for k, dat in [('R3', b_r3), ('R3-PC', b_r3p), ('R4', b_r4), (tag, b_c)]:
        sp = np.mean([dat[c]['w8a16_3ba']['span'] for c in keys])
        st_m = np.mean([dat[c]['w8a16_3ba']['stereo'] for c in keys])
        raw_m = np.mean([dat[c]['w8a16_3ba']['raw'] for c in keys])
        q_str = f"dMAE={np.mean([dat[c]['q_err']['depth_rel_mae'] for c in keys]):.5f} sMAE={np.mean([dat[c]['q_err']['state_mae'] for c in keys]):.5f}" if 'q_err' in dat[keys[0]] else ""
        print(f"  Summary {k:6s} | stereo={st_m:.5f} raw={raw_m:.5f} span={sp:.3f} {q_str}")
    # Per-domain Blind-R5 breakdown
    print("\n  Per-Domain Blind-R5 W8A16 Stereo (3ba0725):")
    by_dom = defaultdict(list)
    for k in keys:
        by_dom[b_c[k]['domain']].append(k)
    for dom in sorted(by_dom):
        ks = by_dom[dom]
        m_r3p = np.mean([b_r3p[k]['w8a16_3ba']['stereo'] for k in ks])
        m_r4  = np.mean([b_r4[k]['w8a16_3ba']['stereo'] for k in ks])
        m_c   = np.mean([b_c[k]['w8a16_3ba']['stereo'] for k in ks])
        print(f"    {dom:15s} (n={len(ks)}): R3-PC={m_r3p:.5f}  R4={m_r4:.5f}  {tag}={m_c:.5f}  (vs R3-PC {100*(m_c/m_r3p-1):+6.2f}%, vs R4 {100*(m_c/m_r4-1):+6.2f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', default=str(R5_DIR / 'R5_v2'))
    ap.add_argument('--tag', default='R5_v2')
    ap.add_argument('--eval_dir', default=str(R5_DIR / 'eval_r5v2'))
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    eval_dir = Path(args.eval_dir); eval_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag

    # Step 1: Export ONNX & verify PyTorch <-> ONNX parity + static frame 7==8 invariance!
    onnx_p = run_dir / 'da2_r1_518.onnx'
    if not onnx_p.exists():
        print(f"\n>>> [1/7] Exporting & Verifying {tag} ONNX <<<", flush=True)
        r5e.export_and_verify(str(run_dir))
    # Explicit static 7==8 check on probe.npz!
    if (run_dir / 'probe.npz').exists():
        opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(onnx_p), sess_options=opt, providers=['CPUExecutionProvider'])
        with np.load(run_dir / 'probe.npz') as z:
            h = np.zeros((1, 16, 21, 37), 'f')
            outs = []
            for i, ms in enumerate(z['ms']):
                beta = np.float32(math.exp(-ms / 180.0) if 0 < ms <= 80 else 0.0)
                y, h = sess.run(None, {'image_rgb_u8': z['rgb'][i:i+1].transpose(0, 3, 1, 2).astype('f'), 'state_in': h * beta})
                outs.append(y[0, 0])
            if np.array_equal(z['rgb'][7], z['rgb'][8]):
                sd = float(np.max(np.abs(outs[8] - outs[7])))
                print(f"[{tag}] ONNX EXACT STATIC FRAME 7==8 MAX DIFF = {sd:.2e}", flush=True)

    # Step 2: Compile QNN HTP V69 context binary (160-frame closed-loop calib, --use_per_channel_quantization)
    qnn_dir = run_dir / 'qnn'
    bin_p = qnn_dir / 'da2_r1_518_htp_v69.bin'
    if not bin_p.exists():
        print(f"\n>>> [2/7] Compiling {tag} QNN HTP V69 Binary <<<", flush=True)
        ev.build_r5_qnn_context(onnx_p, qnn_dir, CALIB_DIR, extra_flags=('--use_per_channel_quantization',), max_calib=160)

    # Step 3: Legacy long_q (11x12f W8A16 closed-loop)
    print(f"\n>>> [3/7] Running {tag} Legacy long_q (11x12f W8A16) <<<", flush=True)
    ev.run_legacy_long_q_fast(tag, bin_p, onnx_p, eval_dir / f'{tag}_long_q.json', workers=args.workers)

    # Step 4: Legacy sensorq (24 NYU + 4 TUM W8A16 closed-loop)
    print(f"\n>>> [4/7] Running {tag} Legacy sensorq (24 NYU + 4 TUM W8A16) <<<", flush=True)
    ev.run_sensor_q_fast(tag, bin_p, eval_dir / f'{tag}_sensorq.json', workers=args.workers)

    # Step 5: Irregular cadence + 120f long-rollout drift
    print(f"\n>>> [5/7] Running {tag} Irregular Cadence & 120f Drift (W8A16) <<<", flush=True)
    ev.run_irregular_and_drift(tag, bin_p, onnx_p, eval_dir / f'{tag}_irr_drift.json')

    # Step 6: Strictly Unseen Blind-R5 (31 clips x 24f = 744 W8A16 frames!)
    print(f"\n>>> [6/7] Running {tag} Strictly Unseen Blind-R5 (31 clips x 24f W8A16 + FP32) <<<", flush=True)
    ev.run_blind_r5(tag, bin_p, onnx_p, eval_dir / f'{tag}_blind_r5.json', workers=args.workers, max_frames=24, want_fp=True)

    # Step 7: Synthetic HUD & Stage-Strobe W8A16 Stress Test (R4 vs R5_v2!) + Legacy FP32 39-blind/54-test/4-cadence
    print(f"\n>>> [7/7] Running W8A16 HUD/Strobe Stress Test & Legacy FP32 Suite <<<", flush=True)
    r4_bin = R4_DIR / 'R4-review/selected/qnn/da2_r1_518_htp_v69.bin'
    if not r4_bin.exists():
        r4_bin = R4_DIR / 'selected/qnn/da2_r1_518_htp_v69.bin'
    if not r4_bin.exists():
        cands = list(R4_DIR.rglob('*htp_v69.bin'))
        r4_bin = cands[0] if cands else None
    models_s = {tag: bin_p}
    if r4_bin is not None and r4_bin.exists():
        models_s['R4'] = r4_bin
    run_w8a16_hud_strobe_stress(models_s, eval_dir / f'{tag}_hud_strobe_w8a16.json')
    run_fp32_legacy_suite(tag, onnx_p, eval_dir / f'{tag}_fp32_legacy.json')

    print_full_scorecard(tag, run_dir, eval_dir)


if __name__ == '__main__':
    main()
