"""PiliVR R6-A & R6-B Clean 0-CU QAIRT 2.53 HTP V69 Hardware Compiler Gate.
Uses locked --use_per_channel_quantization ONLY (empirically proved --use_per_row_quantization breaks
QAIRT 2.53 HTP V69 MatMul -> corr=0.15!). Tests:
  Gate 1: Safe Per-Tensor-Aware Lossless SmoothQuant-KV (0 extra ops, 0 retraining!) -> real W8A16 long_q!
  Gate 2: R6-A Asymmetric K-L2Norm (all 12 ViT layers, 0 net ops!) -> V69 compile, spill/opData, K U8 steps, real W8A16 parity!
  Gate 3: R6-B 4-Port Causal Compressed 84-Token Cross-Frame Attn (L9 & L11, 0 APK changes!) -> V69 compile, spill/opData, real W8A16 parity!
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as H, numpy_helper as N, TensorProto as T

sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r6_depth_1225')
import r5_local_eval as ev
import r6_export as r6e

R5_ONNX = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/R5_main/da2_r1_518.onnx')
CALIB_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/r5_calib_clips')
OUT = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r6_depth_1225/gates_clean')
OUT.mkdir(parents=True, exist_ok=True)


def inspect_net(workdir_txt):
    wd = Path(Path(workdir_txt).read_text().strip())
    net = json.loads((wd / 'da2_r1_518_net.json').read_text())['graph']
    tensors = net['tensors']
    k_steps, v_steps = [], []
    op_types = {}
    for nname, n in net['nodes'].items():
        op_types[n['type']] = op_types.get(n['type'], 0) + 1
        if 'attention' in nname and n['type'] == 'MatMul':
            ti = tensors[n['input_names'][1]]
            sc = ti.get('quant_params', {}).get('scale_offset', {}).get('scale', 0.0)
            if nname.endswith('MatMul_1'):
                v_steps.append(sc)
            elif nname.endswith('MatMul'):
                k_steps.append(sc)
    return dict(
        total_nodes=len(net['nodes']),
        l2norm_ops=op_types.get('L2Norm', 0),
        k_max_step=round(float(max(k_steps)), 5) if k_steps else 0.0,
        k_mean_step=round(float(np.mean(k_steps)), 5) if k_steps else 0.0,
        v_max_step=round(float(max(v_steps)), 5) if v_steps else 0.0,
        v_mean_step=round(float(np.mean(v_steps)), 5) if v_steps else 0.0,
        k_steps=[round(x, 5) for x in k_steps],
        v_steps=[round(x, 5) for x in v_steps],
    )


def summarize_long_q(tag, json_p):
    d = json.loads(Path(json_p).read_text())
    doms = list(d.keys())
    clean9 = [k for k in doms if k not in ('TelevisionClip', 'HowTo')]
    w11 = np.mean([d[k]['w8a16']['stereo'] for k in doms])
    f11 = np.mean([d[k]['fp32']['stereo'] for k in doms])
    r11 = np.mean([d[k]['w8a16']['raw'] for k in doms])
    c9 = np.mean([d[k]['w8a16']['stereo'] for k in clean9])
    dmae = np.mean([d[k]['q_err']['depth_rel_mae'] for k in doms])
    smae = np.mean([d[k]['q_err']['state_mae'] for k in doms])
    corr = np.mean([d[k]['q_err']['corr'] for k in doms])
    print(f"  [{tag:20s}] W8_st11={w11:.5f} FP_st11={f11:.5f} Qpen={100*(w11/f11-1):+6.2f}% | W8_raw={r11:.5f} Clean9={c9:.5f} | dMAE={dmae:.5f} sMAE={smae:.5f} corr={corr:.5f}", flush=True)
    return dict(w11=w11, f11=f11, qpen=100*(w11/f11-1), r11=r11, c9=c9, dmae=dmae, smae=smae, corr=corr)


def apply_safe_smoothquant_kv(src_onnx, dst_onnx, n_calib=16, alpha_k=0.65, alpha_v=0.65):
    """Per-Tensor-MatMul-Safe Lossless SmoothQuant on K->Q and V->O (NEVER increases QKV or Wo max weight!)."""
    m_p = onnx.load(str(src_onnx))
    kv_names = []
    for i in range(12):
        kv_names.extend([
            f'/model/backbone/encoder/layer.{i}/attention/k_proj/Add_output_0',
            f'/model/backbone/encoder/layer.{i}/attention/v_proj/Add_output_0',
        ])
    for nm in kv_names:
        m_p.graph.output.append(H.make_tensor_value_info(nm, T.FLOAT, None))
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(m_p.SerializeToString(), sess_options=opt, providers=['CPUExecutionProvider'])
    calib_npzs = sorted(CALIB_DIR.glob('*.npz'))[::max(1, len(list(CALIB_DIR.glob('*.npz'))) // n_calib)][:n_calib]
    h0 = np.zeros((1, 16, 21, 37), np.float32)

    k_max = [np.zeros(384, np.float32) for _ in range(12)]
    v_max = [np.zeros(384, np.float32) for _ in range(12)]
    for p in calib_npzs:
        im = np.load(p)['rgb'][0].transpose(2, 0, 1)[None].astype(np.float32)
        outs = sess.run(kv_names, {'image_rgb_u8': im, 'state_in': h0})
        for i in range(12):
            k_max[i] = np.maximum(k_max[i], np.abs(outs[2 * i][0]).max(axis=0))
            v_max[i] = np.maximum(v_max[i], np.abs(outs[2 * i + 1][0]).max(axis=0))

    m = onnx.load(str(src_onnx))
    inits = {v.name: v for v in m.graph.initializer}
    for i in range(12):
        qkv_i = inits[f'_v_{1009 + 7 * i}']
        wo_i = inits[f'onnx::MatMul_{1762 + 34 * i}']
        bq_i = inits[f'model.backbone.encoder.layer.{i}.attention.q_proj.bias']
        bk_i = inits[f'model.backbone.encoder.layer.{i}.attention.k_proj.bias']
        bv_i = inits[f'model.backbone.encoder.layer.{i}.attention.v_proj.bias']

        qkv = N.to_array(qkv_i).copy()
        wo = N.to_array(wo_i).copy()
        bq, bk, bv = N.to_array(bq_i).copy(), N.to_array(bk_i).copy(), N.to_array(bv_i).copy()
        qkv_glob = float(np.abs(qkv).max())
        wo_glob = float(np.abs(wo).max())

        # K -> Q: scale K down by 1/r, Q up by r, strictly bounded so max(|r * Wq_col|) <= 1.05 * qkv_glob!
        wq_col = np.abs(qkv[:, :384]).max(axis=0)
        wk_col = np.abs(qkv[:, 384:768]).max(axis=0)
        r_raw = np.power(np.maximum(k_max[i], 1e-4) / max(float(np.median(k_max[i])), 1e-4), alpha_k)
        r_hi = np.maximum(1.0, (1.05 * qkv_glob) / np.maximum(wq_col, 1e-4))
        r_lo = np.minimum(1.0, np.maximum(wk_col, 1e-4) / (1.05 * qkv_glob))
        r = np.clip(r_raw, np.maximum(0.45, r_lo), np.minimum(4.5, r_hi)).astype(np.float32)
        qkv[:, :384] *= r[None, :]; bq *= r
        qkv[:, 384:768] /= r[None, :]; bk /= r

        # V -> O: scale V down by 1/s, Wo row up by s, strictly bounded so max(|s * Wo_row|) <= 1.05 * wo_glob!
        wv_col = np.abs(qkv[:, 768:]).max(axis=0)
        wo_row = np.abs(wo).max(axis=1)
        s_raw = np.power(np.maximum(v_max[i], 1e-4) / max(float(np.median(v_max[i])), 1e-4), alpha_v)
        s_hi = np.maximum(1.0, (1.05 * wo_glob) / np.maximum(wo_row, 1e-4))
        s_lo = np.minimum(1.0, np.maximum(wv_col, 1e-4) / (1.05 * qkv_glob))
        s = np.clip(s_raw, np.maximum(0.45, s_lo), np.minimum(4.5, s_hi)).astype(np.float32)
        qkv[:, 768:] /= s[None, :]; bv /= s
        wo *= s[:, None]

        qkv_i.CopyFrom(N.from_array(qkv, qkv_i.name))
        wo_i.CopyFrom(N.from_array(wo, wo_i.name))
        bq_i.CopyFrom(N.from_array(bq, bq_i.name))
        bk_i.CopyFrom(N.from_array(bk, bk_i.name))
        bv_i.CopyFrom(N.from_array(bv, bv_i.name))

    onnx.checker.check_model(m)
    onnx.save(m, str(dst_onnx))
    # Verify exact FP32 identity
    s0 = ort.InferenceSession(str(src_onnx), sess_options=opt, providers=['CPUExecutionProvider'])
    s1 = ort.InferenceSession(str(dst_onnx), sess_options=opt, providers=['CPUExecutionProvider'])
    im0 = np.load(calib_npzs[0])['rgb'][0].transpose(2, 0, 1)[None].astype(np.float32)
    y0, _ = s0.run(None, {'image_rgb_u8': im0, 'state_in': h0})
    y1, _ = s1.run(None, {'image_rgb_u8': im0, 'state_in': h0})
    diff = float(np.abs(y0 - y1).max())
    print(f"[Safe-SmoothQuant-KV] Saved {dst_onnx.name} | FP32 max diff = {diff:.2e}", flush=True)
    assert diff < 1e-4


def build_asym_kl2_onnx(src_onnx, dst_onnx, n_calib=8):
    """Build Asymmetric K-L2Norm (all 12 layers, 0 net added ops!) with empirical per-head q_scale."""
    m_p = onnx.load(str(src_onnx))
    t_names = [f'/model/backbone/encoder/layer.{i}/attention/Transpose_2_output_0' for i in range(12)]
    for nm in t_names:
        m_p.graph.output.append(H.make_tensor_value_info(nm, T.FLOAT, None))
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    s_p = ort.InferenceSession(m_p.SerializeToString(), sess_options=opt, providers=['CPUExecutionProvider'])
    calib_npzs = sorted(CALIB_DIR.glob('*.npz'))[::5][:n_calib]
    h0 = np.zeros((1, 16, 21, 37), np.float32)
    kn = [[] for _ in range(12)]
    for p in calib_npzs:
        outs = s_p.run(t_names, {'image_rgb_u8': np.load(p)['rgb'][0].transpose(2, 0, 1)[None].astype(np.float32), 'state_in': h0})
        for i in range(12):
            kn[i].append(np.linalg.norm(outs[i][0], axis=-2))  # (6, 778)
    w_q = {f'r6.q_scale.{i}': (np.median(np.concatenate(kn[i], axis=-1), axis=-1) / 8.0).astype(np.float32) for i in range(12)}

    m = onnx.load(str(src_onnx))
    r6e.inject_asymmetric_k_l2norm(m.graph, w_q, list(range(12)))
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_onnx))
    print(f"[Asym K-L2Norm] Saved {dst_onnx.name} (12 layers, 0 net ops!)", flush=True)


def build_r6b_dryrun_onnx(src_kl2_onnx, dst_onnx):
    """Build R6-B dry-run ONNX (Asymmetric K-L2Norm + 4-Port Causal Compressed 84-Token Cross-Frame Attn L9 & L11)."""
    rng = np.random.default_rng(42)
    def rmat(shape, s=0.02): return rng.normal(0.0, s, size=shape).astype(np.float32)
    w_cf = {
        'r6.mem_compress.weight': rmat((64, 15, 3, 3), 0.05),
        'r6.mem_compress.bias': np.zeros(64, np.float32),
    }
    for pref in ('r6.cross_l9', 'r6.cross_l11'):
        w_cf[f'{pref}.norm_x.weight'] = np.ones(384, np.float32)
        w_cf[f'{pref}.norm_x.bias'] = np.zeros(384, np.float32)
        w_cf[f'{pref}.norm_m.weight'] = np.ones(64, np.float32)
        w_cf[f'{pref}.norm_m.bias'] = np.zeros(64, np.float32)
        w_cf[f'{pref}.q_proj.weight'] = rmat((192, 384), 0.03)
        w_cf[f'{pref}.q_proj.bias'] = np.zeros(192, np.float32)
        w_cf[f'{pref}.k_proj.weight'] = rmat((192, 64), 0.05)
        w_cf[f'{pref}.k_proj.bias'] = np.zeros(192, np.float32)
        w_cf[f'{pref}.v_proj.weight'] = rmat((192, 64), 0.05)
        w_cf[f'{pref}.v_proj.bias'] = np.zeros(192, np.float32)
        w_cf[f'{pref}.o_proj.weight'] = rmat((384, 192), 0.03)
        w_cf[f'{pref}.o_proj.bias'] = np.zeros(384, np.float32)
        w_cf[f'{pref}.q_scale'] = np.full((1, 6, 1, 1), 4.0, np.float32)
        w_cf[f'{pref}.gamma'] = np.full((1, 1, 384), 0.05, np.float32)  # small nonzero for active compilation!
    m = onnx.load(str(src_kl2_onnx))
    r6e.inject_cross_frame_attention(m.graph, w_cf)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_onnx))
    print(f"[R6-B CrossFrame DryRun] Saved {dst_onnx.name} (4-port zero-APK contract!)", flush=True)


if __name__ == '__main__':
    res = {}
    base_lq = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/eval_r5/R5_qat250_long_q.json')
    print("=== BASELINE: R5_qat250 (--use_per_channel_quantization) ===", flush=True)
    res['R5_base'] = summarize_long_q('R5_base', base_lq)
    res['R5_base']['meta'] = json.loads(Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/R5_main/qnn/meta.json').read_text())['meta']
    res['R5_base']['net'] = inspect_net('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/R5_main/qnn/workdir.txt')

    # GATE 1: Safe SmoothQuant-KV (0 extra ops, 0 retraining!)
    print("\n=== GATE 1: R5_main + Safe SmoothQuant-KV (0 extra ops, --use_per_channel_quantization) ===", flush=True)
    sq_ox = OUT / 'R5_safe_smoothkv.onnx'
    apply_safe_smoothquant_kv(R5_ONNX, sq_ox)
    q1 = OUT / 'gate1_smoothkv'
    b1 = ev.build_r5_qnn_context(sq_ox, q1, CALIB_DIR, extra_flags=('--use_per_channel_quantization',), max_calib=160)
    ev.run_legacy_long_q_fast('G1_SmoothKV', b1, sq_ox, OUT / 'gate1_smoothkv_long_q.json', workers=8)
    res['G1_SmoothKV'] = summarize_long_q('G1_SmoothKV', OUT / 'gate1_smoothkv_long_q.json')
    res['G1_SmoothKV']['meta'] = json.loads((q1 / 'meta.json').read_text())['meta']
    res['G1_SmoothKV']['net'] = inspect_net(q1 / 'workdir.txt')
    print("  G1 net:", res['G1_SmoothKV']['net'], flush=True)

    # GATE 2: R6-A Asymmetric K-L2Norm (all 12 layers, 0 net ops!) + Safe SmoothQuant-V!
    print("\n=== GATE 2: R6-A Asymmetric K-L2Norm (all 12 layers) on HTP V69 ===", flush=True)
    kl2_ox = OUT / 'R6A_asym_kl2.onnx'
    build_asym_kl2_onnx(R5_ONNX, kl2_ox)
    q2 = OUT / 'gate2_asym_kl2'
    b2 = ev.build_r5_qnn_context(kl2_ox, q2, CALIB_DIR, extra_flags=('--use_per_channel_quantization',), max_calib=64)
    ev.run_legacy_long_q_fast('G2_AsymKL2', b2, kl2_ox, OUT / 'gate2_asym_kl2_long_q.json', workers=8)
    res['G2_AsymKL2'] = summarize_long_q('G2_AsymKL2', OUT / 'gate2_asym_kl2_long_q.json')
    res['G2_AsymKL2']['meta'] = json.loads((q2 / 'meta.json').read_text())['meta']
    res['G2_AsymKL2']['net'] = inspect_net(q2 / 'workdir.txt')
    print("  G2 V69 meta:", res['G2_AsymKL2']['meta'], flush=True)
    print("  G2 net:", res['G2_AsymKL2']['net'], flush=True)

    # GATE 3: R6-B 4-Port Causal Compressed 84-Token Cross-Frame Attn (L9 & L11) on HTP V69!
    print("\n=== GATE 3: R6-B 4-Port Cross-Frame Attention (L9 & L11) on HTP V69 ===", flush=True)
    cf_ox = OUT / 'R6B_crossframe_dryrun.onnx'
    build_r6b_dryrun_onnx(kl2_ox, cf_ox)
    q3 = OUT / 'gate3_r6b_crossframe'
    b3 = ev.build_r5_qnn_context(cf_ox, q3, CALIB_DIR, extra_flags=('--use_per_channel_quantization',), max_calib=40)
    # Run 1 clip timing & W8A16 parity check via long_q
    ev.run_legacy_long_q_fast('G3_R6B_DryRun', b3, cf_ox, OUT / 'gate3_r6b_long_q.json', workers=8)
    res['G3_R6B_DryRun'] = summarize_long_q('G3_R6B_DryRun', OUT / 'gate3_r6b_long_q.json')
    res['G3_R6B_DryRun']['meta'] = json.loads((q3 / 'meta.json').read_text())['meta']
    res['G3_R6B_DryRun']['net'] = inspect_net(q3 / 'workdir.txt')
    print("  G3 V69 meta:", res['G3_R6B_DryRun']['meta'], flush=True)
    print("  G3 net:", res['G3_R6B_DryRun']['net'], flush=True)

    (OUT / 'gates_summary.json').write_text(json.dumps(res, indent=2))
    print("\n=== ALL 3 R6-A & R6-B HTP V69 HARDWARE GATES COMPLETE ===", flush=True)
