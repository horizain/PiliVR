"""PiliVR R6-B End-to-End Export, HTP V69 Compilation & Complete 6-Generation Real W8A16 Benchmark Suite.
Compares R6B_preqat1600 & R6B_qat1800 head-to-head against R3, R3-PC, R4, R5_v2, and R6-A across:
  1. PyTorch <-> ONNX 10-step closed-loop parity + SmoothQuant-V (0 extra ops)
  2. QAIRT 2.53 HTP V69 compilation (160-frame closed-loop calib, exact 4-port contract & spillFill check)
  3. Real W8A16 long_q (11x12f) & sensorq (24 NYU + 4 TUM incl. 3_walking_static)
  4. Real W8A16 irregular cadence (ms=17) & 120f long-rollout drift
  5. Real W8A16 strictly unseen Blind-R5 (31 clips x 24f = 744 frames, all 10 domains) with full paired stats
  6. Real W8A16 HUD & Stage-Strobe stress test (10 domains)
"""
import os, sys, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r6_depth_1225')
import r5_local_eval as ev
import run_r5v2_full_eval as sc
import r6_export as r6e
import stage0_r6_gates_clean as g0

R4_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r4_depth_1225')
R5_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
R6_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r6_depth_1225')
CAL_DIR = R5_DIR / 'r5_calib_clips'
EV_OUT = R6_DIR / 'eval_r6b'
EV_OUT.mkdir(parents=True, exist_ok=True)


def print_6gen_summary(r6b_tags):
    plan = json.loads((R4_DIR / 'R4-review/long_q/plan.json').read_text())
    doms = list(plan.keys())
    clean9 = [d for d in doms if d not in ('TelevisionClip', 'HowTo')]
    lq_map = {
        'R3':    json.loads((R4_DIR / 'R4-review/long_q/R3.json').read_text()),
        'R3-PC': json.loads((R5_DIR / 'stage0/R3-PC_long_q.json').read_text()),
        'R4':    json.loads((R4_DIR / 'R4-review/long_q/selected.json').read_text()),
        'R5_v2': json.loads((R5_DIR / 'eval_r5v2/R5_v2_long_q.json').read_text()),
        'R6-A':  json.loads((R6_DIR / 'eval_r6a/R6A_qat1800_long_q.json').read_text()),
    }
    for t in r6b_tags:
        p = EV_OUT / f'{t}_long_q.json'
        if p.exists():
            lq_map[t] = json.loads(p.read_text())

    print("\n================ 6-GEN REAL QNN HTP V69 W8A16: long_q (11x12f) ================", flush=True)
    for k, v in lq_map.items():
        w11 = np.mean([v[d]['w8a16']['stereo'] for d in doms])
        f11 = np.mean([v[d]['fp32']['stereo'] for d in doms])
        r11 = np.mean([v[d]['w8a16']['raw'] for d in doms])
        c9 = np.mean([v[d]['w8a16']['stereo'] for d in clean9])
        sp = np.mean([v[d]['w8a16']['span'] for d in doms])
        dmae = np.mean([v[d]['q_err']['depth_rel_mae'] for d in doms]) if 'q_err' in v[doms[0]] else np.mean([e['depth_rel_mae'] for d in doms for e in v[d]['frame_errors']])
        smae = np.mean([v[d]['q_err']['state_mae'] for d in doms]) if 'q_err' in v[doms[0]] else np.mean([e['state_mae'] for d in doms for e in v[d]['frame_errors']])
        corr = np.mean([v[d]['q_err']['corr'] for d in doms]) if 'q_err' in v[doms[0]] else 0.0
        print(f"  {k:15s} | W8_st11={w11:.5f} FP_st11={f11:.5f} Qpen={100*(w11/f11-1):+6.2f}% | W8_raw={r11:.5f} Clean9={c9:.5f} span={sp:.2f} | dMAE={dmae:.5f} sMAE={smae:.5f} corr={corr:.5f}", flush=True)

    print("\n================ 6-GEN REAL QNN HTP V69 W8A16: sensorq (24 NYU + 4 TUM) ================", flush=True)
    sq_files = [
        ('R3-PC', R5_DIR / 'baselines/R3-PC_sensorq.json'),
        ('R4',    R4_DIR / 'R4-review/sensorq/selected.json'),
        ('R5_v2', R5_DIR / 'eval_r5v2/R5_v2_sensorq.json'),
        ('R6-A',  R6_DIR / 'eval_r6a/R6A_qat1800_sensorq.json'),
    ] + [(t, EV_OUT / f'{t}_sensorq.json') for t in r6b_tags]
    for k, fp in sq_files:
        if not fp.exists(): continue
        s = json.loads(fp.read_text())
        nyu_m = np.mean([v['inv_mae'] for v in s['nyu'].values()])
        tum_m = np.mean([v['inv_mae'] for v in s['tum'].values()])
        wt = s['tum']['3_walking_static']['transition_strength']
        ws = s['tum']['3_walking_static']['stationary_mae']
        print(f"  {k:15s} | NYU_W8_MAE={nyu_m:.5f}  TUM4_W8_MAE={tum_m:.5f}  walk_trans={wt:.4f}  walk_stat_mae={ws:.5f}", flush=True)


def print_6gen_blind_r5(w_tag):
    b_r3  = json.loads((R5_DIR / 'baselines/R3_blind_r5.json').read_text())
    b_r3p = json.loads((R5_DIR / 'baselines/R3-PC_blind_r5.json').read_text())
    b_r4  = json.loads((R5_DIR / 'baselines/R4_blind_r5.json').read_text())
    b_r5  = json.loads((R5_DIR / 'eval_r5v2/R5_v2_blind_r5.json').read_text())
    b_r6a = json.loads((R6_DIR / 'eval_r6a/R6A_qat1800_blind_r5.json').read_text())
    b_r6b = json.loads((EV_OUT / f'{w_tag}_blind_r5.json').read_text())
    keys = sorted(b_r6b.keys())

    print("\n================ 6-GEN STRICTLY UNSEEN BLIND-R5 (31 clips x 24f = 744 W8A16 FRAMES) ================", flush=True)
    for pk in ('w8a16_3ba', 'w8a16_976'):
        print(f"\n--- Player {pk} ---", flush=True)
        for bname, bdat in [('R3', b_r3), ('R3-PC', b_r3p), ('R4', b_r4), ('R5_v2', b_r5), ('R6-A', b_r6a)]:
            st = ev.paired_stats([bdat[k][pk]['stereo'] for k in keys], [b_r6b[k][pk]['stereo'] for k in keys])
            st_raw = ev.paired_stats([bdat[k][pk]['raw'] for k in keys], [b_r6b[k][pk]['raw'] for k in keys])
            print(f"  {w_tag} vs {bname:5s} STEREO | RoM={st['ratio_of_means_pct']:+6.2f}% (CI {st['rom_ci95'][0]:+.1f}..{st['rom_ci95'][1]:+.1f}%) | Med={st['median_rel_pct']:+6.2f}% (CI {st['med_ci95'][0]:+.1f}..{st['med_ci95'][1]:+.1f}%) | Wins={st['wins']} | p={st['wilcoxon_p']:.4f}", flush=True)
            print(f"  {w_tag} vs {bname:5s} RAW    | RAW RoM={st_raw['ratio_of_means_pct']:+6.2f}% Med={st_raw['median_rel_pct']:+6.2f}% ({st_raw['wins']})", flush=True)

    print("\n--- 6-Generation Master Summary (Blind-R5, 744 W8A16 frames) ---", flush=True)
    for k, dat in [('R3', b_r3), ('R3-PC', b_r3p), ('R4', b_r4), ('R5_v2', b_r5), ('R6-A', b_r6a), (w_tag, b_r6b)]:
        sp = np.mean([dat[c]['w8a16_3ba']['span'] for c in keys])
        st3 = np.mean([dat[c]['w8a16_3ba']['stereo'] for c in keys])
        st9 = np.mean([dat[c]['w8a16_976']['stereo'] for c in keys])
        rw = np.mean([dat[c]['w8a16_3ba']['raw'] for c in keys])
        dmae = np.mean([dat[c]['q_err']['depth_rel_mae'] for c in keys])
        smae = np.mean([dat[c]['q_err']['state_mae'] for c in keys])
        corr = np.mean([dat[c]['q_err']['corr'] for c in keys])
        print(f"  {k:14s} | st_3ba={st3:.5f} st_976={st9:.5f} raw={rw:.5f} span={sp:.3f} | dMAE={dmae:.5f} sMAE={smae:.5f} corr={corr:.5f}", flush=True)

    print("\n--- Per-Domain Blind-R5 W8A16 Stereo (3ba0725) ---", flush=True)
    by_dom = defaultdict(list)
    for k in keys: by_dom[b_r6b[k]['domain']].append(k)
    for dom in sorted(by_dom):
        ks = by_dom[dom]
        a, b, c, d, e = [np.mean([x[k]['w8a16_3ba']['stereo'] for k in ks]) for x in (b_r3p, b_r4, b_r5, b_r6a, b_r6b)]
        print(f"  {dom:15s} (n={len(ks)}): R3-PC={a:.5f}  R4={b:.5f}  R5_v2={c:.5f}  R6-A={d:.5f}  R6-B={e:.5f}  (vs R4 {100*(e/b-1):+6.2f}%, vs R6-A {100*(e/d-1):+6.2f}%)", flush=True)


def main():
    cands_dirs = []
    if (R6_DIR / 'R6_B/backbone.safetensors').exists():
        cands_dirs.append(('R6B_qat', R6_DIR / 'R6_B'))
    if (R6_DIR / 'R6_B/pre_qat/backbone.safetensors').exists():
        cands_dirs.append(('R6B_preqat', R6_DIR / 'R6_B/pre_qat'))
    assert cands_dirs, "No R6_B checkpoints found!"

    # 1. Export ONNX + lossless SmoothQuant-V & verify 10-step closed-loop parity!
    for tag, d in cands_dirs:
        if not (d / 'da2_r1_518.onnx').exists():
            print(f"\n>>> [EXPORT] {tag} ({d}) <<<", flush=True)
            r6e.export_r6(str(d), smooth_v=True)

    # 2. Compile QNN HTP V69 binaries (160-frame closed-loop calib, --use_per_channel_quantization)
    cands = []
    for tag, d in cands_dirs:
        bp = d / 'qnn/da2_r1_518_htp_v69.bin'
        if not bp.exists():
            print(f"\n>>> [COMPILE V69] {tag} <<<", flush=True)
            ev.build_r5_qnn_context(d / 'da2_r1_518.onnx', d / 'qnn', CAL_DIR, extra_flags=('--use_per_channel_quantization',), max_calib=160)
        net_info = g0.inspect_net(d / 'qnn/workdir.txt')
        print(f"[{tag}] HTP V69 net stats: {json.dumps(net_info)}", flush=True)
        cands.append((tag, bp, d / 'da2_r1_518.onnx'))

    # 3. Evaluate BOTH on real W8A16 long_q + sensorq
    for tag, bp, ox in cands:
        print(f"\n>>> [W8A16 EVAL] {tag}: long_q + sensorq <<<", flush=True)
        ev.run_legacy_long_q_fast(tag, bp, ox, EV_OUT / f'{tag}_long_q.json', workers=8)
        ev.run_sensor_q_fast(tag, bp, EV_OUT / f'{tag}_sensorq.json', workers=8)
    print_6gen_summary([c[0] for c in cands])

    # 4. Select winning R6-B checkpoint for full irr_drift + 31-clip Blind-R5 + HUD/Strobe!
    scores = {}
    for tag, bp, ox in cands:
        lq = json.loads((EV_OUT / f'{tag}_long_q.json').read_text())
        sq = json.loads((EV_OUT / f'{tag}_sensorq.json').read_text())
        w11 = np.mean([v['w8a16']['stereo'] for v in lq.values()])
        raw = np.mean([v['w8a16']['raw'] for v in lq.values()])
        nyu = np.mean([v['inv_mae'] for v in sq['nyu'].values()])
        tum = np.mean([v['inv_mae'] for v in sq['tum'].values()])
        scores[tag] = (w11 / 0.73 + raw / 0.0150 + nyu / 0.023 + tum / 0.030)
    winner = min(scores, key=scores.get)
    w_tag, w_bp, w_ox = [c for c in cands if c[0] == winner][0]
    print(f"\n*** SELECTED R6-B WINNER FOR FULL BLIND-R5 & STRESS TEST: {winner} (scores={scores}) ***", flush=True)

    ev.run_irregular_and_drift(w_tag, w_bp, w_ox, EV_OUT / f'{w_tag}_irr_drift.json')
    ev.run_blind_r5(w_tag, w_bp, w_ox, EV_OUT / f'{w_tag}_blind_r5.json', workers=8, max_frames=24, want_fp=True)
    sc.run_w8a16_hud_strobe_stress({w_tag: w_bp}, EV_OUT / f'{w_tag}_hud_strobe_w8a16.json')
    print_6gen_blind_r5(w_tag)


if __name__ == '__main__':
    main()
