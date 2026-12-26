"""PiliVR R6-A Complete Real QNN HTP V69 W8A16 Head-to-Head Verification Suite.
Compares R6_A_preqat1400 vs R6_A_qat1800 on long_q + sensorq against R3, R3-PC, R4, and R5_v2,
then runs full Blind-R5 (31 clips x 24f = 744 W8A16 frames) + irregular/120f drift + W8A16 HUD/Strobe stress
on the winning R6-A checkpoint!
"""
import os, sys, json, time, subprocess
from pathlib import Path
import numpy as np

sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
import r5_local_eval as ev
import run_r5v2_full_eval as sc

R4_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r4_depth_1225')
R5_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
R6_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r6_depth_1225')
EV_OUT = R6_DIR / 'eval_r6a'
EV_OUT.mkdir(parents=True, exist_ok=True)


def wait_for_r5v2_eval():
    """Avoid CPU contention with run_r5v2_full_eval.py if still running."""
    while True:
        out = subprocess.getoutput("pgrep -f '[r]un_r5v2_full_eval.py'").strip()
        if not out:
            return
        print(f"[wait] run_r5v2_full_eval.py (pid {out.splitlines()[0]}) still finishing; waiting 30s for clean CPU...", flush=True)
        time.sleep(30)


def summarize_cands(tags):
    plan = json.loads((R4_DIR / 'R4-review/long_q/plan.json').read_text())
    doms = list(plan.keys())
    clean9 = [d for d in doms if d not in ('TelevisionClip', 'HowTo')]
    lq_map = {
        'R3':    json.loads((R4_DIR / 'R4-review/long_q/R3.json').read_text()),
        'R3-PC': json.loads((R5_DIR / 'stage0/R3-PC_long_q.json').read_text()),
        'R4':    json.loads((R4_DIR / 'R4-review/long_q/selected.json').read_text()),
        'R5_v2': json.loads((R5_DIR / 'eval_r5v2/R5_v2_long_q.json').read_text()),
    }
    for t in tags:
        p = EV_OUT / f'{t}_long_q.json'
        if p.exists():
            lq_map[t] = json.loads(p.read_text())

    print("\n================ REAL QNN HTP V69 W8A16: long_q (11x12f) ================", flush=True)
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

    print("\n  Per-domain W8A16 stereo (3ba0725):", flush=True)
    for d in doms:
        line = f"    {d:15s}:"
        for k in ['R3-PC', 'R4', 'R5_v2'] + [t for t in tags if t in lq_map]:
            line += f"  {k}={lq_map[k][d]['w8a16']['stereo']:.5f}"
        print(line, flush=True)

    print("\n================ REAL QNN HTP V69 W8A16: sensorq (24 NYU + 4 TUM) ================", flush=True)
    sq_files = [
        ('R3-PC', R5_DIR / 'baselines/R3-PC_sensorq.json'),
        ('R4',    R4_DIR / 'R4-review/sensorq/selected.json'),
        ('R5_v2', R5_DIR / 'eval_r5v2/R5_v2_sensorq.json'),
    ] + [(t, EV_OUT / f'{t}_sensorq.json') for t in tags]
    for k, fp in sq_files:
        if not fp.exists(): continue
        s = json.loads(fp.read_text())
        nyu_m = np.mean([v['inv_mae'] for v in s['nyu'].values()])
        tum_m = np.mean([v['inv_mae'] for v in s['tum'].values()])
        wt = s['tum']['3_walking_static']['transition_strength']
        ws = s['tum']['3_walking_static']['stationary_mae']
        print(f"  {k:15s} | NYU_W8_MAE={nyu_m:.5f}  TUM4_W8_MAE={tum_m:.5f}  walk_trans={wt:.4f}  walk_stat_mae={ws:.5f}", flush=True)


def main():
    wait_for_r5v2_eval()
    cands = [
        ('R6A_preqat1400', R6_DIR / 'R6_A/pre_qat/qnn/da2_r1_518_htp_v69.bin', R6_DIR / 'R6_A/pre_qat/da2_r1_518.onnx'),
        ('R6A_qat1800',    R6_DIR / 'R6_A/qnn/da2_r1_518_htp_v69.bin',         R6_DIR / 'R6_A/da2_r1_518.onnx'),
    ]
    for tag, bp, ox in cands:
        print(f"\n>>> Evaluating {tag} on long_q + sensorq (W8A16) <<<", flush=True)
        ev.run_legacy_long_q_fast(tag, bp, ox, EV_OUT / f'{tag}_long_q.json', workers=8)
        ev.run_sensor_q_fast(tag, bp, EV_OUT / f'{tag}_sensorq.json', workers=8)
    summarize_cands([c[0] for c in cands])

    # Pick winning R6-A checkpoint based on combined W8A16 long_q + sensorq!
    scores = {}
    for tag, bp, ox in cands:
        lq = json.loads((EV_OUT / f'{tag}_long_q.json').read_text())
        sq = json.loads((EV_OUT / f'{tag}_sensorq.json').read_text())
        w11 = np.mean([v['w8a16']['stereo'] for v in lq.values()])
        raw = np.mean([v['w8a16']['raw'] for v in lq.values()])
        nyu = np.mean([v['inv_mae'] for v in sq['nyu'].values()])
        tum = np.mean([v['inv_mae'] for v in sq['tum'].values()])
        scores[tag] = (w11 / 0.73 + raw / 0.0155 + nyu / 0.023 + tum / 0.030)
    winner = min(scores, key=scores.get)
    w_tag, w_bp, w_ox = [c for c in cands if c[0] == winner][0]
    print(f"\n*** SELECTED R6-A WINNER FOR FULL BLIND-R5 & STRESS TEST: {winner} (scores={scores}) ***", flush=True)

    ev.run_irregular_and_drift(w_tag, w_bp, w_ox, EV_OUT / f'{w_tag}_irr_drift.json')
    ev.run_blind_r5(w_tag, w_bp, w_ox, EV_OUT / f'{w_tag}_blind_r5.json', workers=8, max_frames=24, want_fp=True)
    # Run W8A16 HUD/Strobe stress test on winner (reusing R5_v2 + R4 reference from eval_r5v2!)
    sc.run_w8a16_hud_strobe_stress({w_tag: w_bp}, EV_OUT / f'{w_tag}_hud_strobe_w8a16.json')
    sc.print_full_scorecard(w_tag, w_ox.parent, EV_OUT)


if __name__ == '__main__':
    main()
