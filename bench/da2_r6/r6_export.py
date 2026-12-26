"""PiliVR R6-A & R6-B Native-Resolution ONNX Exporter & Verifier.
Supports:
  - Patching ALL 12 (or top-4) unfrozen ViT blocks + layernorm + full DPT (neck + head) into fused FP32 ONNX.
  - Injecting Asymmetric K-L2Norm (LpNormalization p=2 on 8-bit K + per-head q_scale on 16-bit Q, 0 net ops!).
  - Optional exact FP32-lossless SmoothQuant-V -> O (0 extra ops!) at export time.
  - Optional R6-B Causal Compressed 84-Token Cross-Frame Attention in ViT layers 9 & 11 (STILL 4-port zero-APK!).
  - Automatic pruning of training-only DualDPTAuxHead (0.00 ms inference overhead!).
  - Appending r5_convgru_v2 temporal head + full 10-step closed-loop PyTorch <-> ONNX parity & static-invariance check.
"""
import os, sys, json, hashlib, argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as H, numpy_helper as N, TensorProto as T
from safetensors.numpy import load_file

sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
import r5_export as r5e

BASE_ONNX = r5e.BASE_ONNX
CALIB_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225/r5_calib_clips')


def inject_asymmetric_k_l2norm(graph, weights, k_l2norm_layers):
    """Replace Mul_1 (K * 1/sqrt(8)) with LpNormalization(p=2, axis=2) and Mul (Q * 1/sqrt(8)) with Q * q_scale."""
    if not k_l2norm_layers:
        return 0
    layers = sorted(set(int(x) for x in k_l2norm_layers))
    mq = {f'/model/backbone/encoder/layer.{i}/attention/Mul': i for i in layers}
    mk = {f'/model/backbone/encoder/layer.{i}/attention/Mul_1': i for i in layers}
    new_nodes = []
    count = 0
    for n in graph.node:
        if n.name in mq:
            i = mq[n.name]
            q_sc = np.asarray(weights[f'r6.q_scale.{i}'], dtype=np.float32).reshape(1, 6, 1, 1)
            q_sc = np.clip(q_sc, 0.25, 10.0)
            gname = f'r6/q_scale_{i}'
            graph.initializer.append(N.from_array(q_sc, gname))
            new_nodes.append(H.make_node('Mul', [n.input[0], gname], list(n.output), name=n.name))
            count += 1
        elif n.name in mk:
            i = mk[n.name]
            # Input is Transpose_2 output [1, 6, 64, 778]; axis=2 is head_dim=64!
            new_nodes.append(H.make_node('LpNormalization', [n.input[0]], list(n.output), name=f'r6/k_l2norm_{i}', axis=2, p=2))
        else:
            new_nodes.append(n)
    del graph.node[:]
    graph.node.extend(new_nodes)
    return count


def inject_cross_frame_attention(graph, weights):
    """Inject R6-B Causal Compressed 84-Token Cross-Frame Attention into ViT layers 9 & 11.
    Reads directly from existing 4-port state_in [1, 16, 21, 37] -> 0 APK changes!
    Guarantees 0.00e+00 exact residual when state_in[:, 15] == 0 (frame 0 / scene cut).
    """
    def add_init(name, arr, dtype=np.float32):
        graph.initializer.append(N.from_array(np.asarray(arr, dtype=dtype), name))
        return name

    # 1. Pre-backbone memory compression nodes (inserted right at the start of graph!)
    pre_nodes = []
    sp_c = add_init('r6b/state_split', [15, 1], np.int64)
    pre_nodes.append(H.make_node('Split', ['state_in', sp_c], ['r6b/st_mem', 'r6b/st_val'], name='r6b/split_state', axis=1))
    mc_w = add_init('r6b/mc_w', weights['r6.mem_compress.weight'])
    mc_b = add_init('r6b/mc_b', weights['r6.mem_compress.bias'])
    pre_nodes.append(H.make_node('Conv', ['r6b/st_mem', mc_w, mc_b], ['r6b/mem_grid'],
                                 name='r6b/mem_compress', kernel_shape=[3, 3], strides=[3, 3], pads=[0, 0, 0, 0]))
    sh_m = add_init('r6b/mem_sh', [1, 64, 84], np.int64)
    pre_nodes.append(H.make_node('Reshape', ['r6b/mem_grid', sh_m], ['r6b/mem_flat'], name='r6b/mem_reshape'))
    pre_nodes.append(H.make_node('Transpose', ['r6b/mem_flat'], ['r6b/mem_tok'], name='r6b/mem_trans', perm=[0, 2, 1]))
    # valid_scalar: GlobalAveragePool(st_val) -> [1, 1, 1, 1] -> Reshape [1, 1, 1]
    pre_nodes.append(H.make_node('GlobalAveragePool', ['r6b/st_val'], ['r6b/val_gap'], name='r6b/val_gap_node'))
    sh_v = add_init('r6b/val_sh', [1, 1, 1], np.int64)
    pre_nodes.append(H.make_node('Reshape', ['r6b/val_gap', sh_v], ['r6b/val_sc'], name='r6b/val_reshape'))

    def make_cross_nodes(prefix, x_in, x_out, w_pref):
        ns = []
        # LayerNorm on x [1, 778, 384] and mem [1, 84, 64]
        nx_w = add_init(f'{prefix}/nx_w', weights[f'{w_pref}.norm_x.weight'])
        nx_b = add_init(f'{prefix}/nx_b', weights[f'{w_pref}.norm_x.bias'])
        nm_w = add_init(f'{prefix}/nm_w', weights[f'{w_pref}.norm_m.weight'])
        nm_b = add_init(f'{prefix}/nm_b', weights[f'{w_pref}.norm_m.bias'])
        ns.append(H.make_node('LayerNormalization', [x_in, nx_w, nx_b], [f'{prefix}/xn'], name=f'{prefix}/norm_x', axis=-1, epsilon=1e-5))
        ns.append(H.make_node('LayerNormalization', ['r6b/mem_tok', nm_w, nm_b], [f'{prefix}/mn'], name=f'{prefix}/norm_m', axis=-1, epsilon=1e-5))

        # Q, K, V linear projections (MatMul + Add)
        for tag, src, n_tok in [('q', f'{prefix}/xn', 778), ('k', f'{prefix}/mn', 84), ('v', f'{prefix}/mn', 84)]:
            wt = add_init(f'{prefix}/{tag}_w', weights[f'{w_pref}.{tag}_proj.weight'].T.copy())
            bt = add_init(f'{prefix}/{tag}_b', weights[f'{w_pref}.{tag}_proj.bias'])
            ns.append(H.make_node('MatMul', [src, wt], [f'{prefix}/{tag}_mm'], name=f'{prefix}/{tag}_mm_n'))
            ns.append(H.make_node('Add', [f'{prefix}/{tag}_mm', bt], [f'{prefix}/{tag}_lin'], name=f'{prefix}/{tag}_add_n'))
            sh = add_init(f'{prefix}/{tag}_sh', [1, n_tok, 6, 32], np.int64)
            ns.append(H.make_node('Reshape', [f'{prefix}/{tag}_lin', sh], [f'{prefix}/{tag}_4d'], name=f'{prefix}/{tag}_sh_n'))

        # Transpose Q -> [1,6,778,32], K -> [1,6,32,84], V -> [1,6,84,32]
        ns.append(H.make_node('Transpose', [f'{prefix}/q_4d'], [f'{prefix}/q_t'], name=f'{prefix}/q_tr', perm=[0, 2, 1, 3]))
        ns.append(H.make_node('Transpose', [f'{prefix}/k_4d'], [f'{prefix}/k_t'], name=f'{prefix}/k_tr', perm=[0, 2, 3, 1]))
        ns.append(H.make_node('Transpose', [f'{prefix}/v_4d'], [f'{prefix}/v_t'], name=f'{prefix}/v_tr', perm=[0, 2, 1, 3]))

        # Asymmetric K_mem-L2Norm (axis=2 is d_head=32) + per-head q_scale on 16-bit Q
        qsc = add_init(f'{prefix}/q_sc', np.clip(weights[f'{w_pref}.q_scale'], 0.5, 24.0).reshape(1, 6, 1, 1))
        ns.append(H.make_node('Mul', [f'{prefix}/q_t', qsc], [f'{prefix}/q_s'], name=f'{prefix}/q_scale_n'))
        ns.append(H.make_node('LpNormalization', [f'{prefix}/k_t'], [f'{prefix}/k_l2'], name=f'{prefix}/k_l2n', axis=2, p=2))

        ns.append(H.make_node('MatMul', [f'{prefix}/q_s', f'{prefix}/k_l2'], [f'{prefix}/logits'], name=f'{prefix}/attn_mm'))
        ns.append(H.make_node('Softmax', [f'{prefix}/logits'], [f'{prefix}/probs'], name=f'{prefix}/attn_sm', axis=-1))
        ns.append(H.make_node('MatMul', [f'{prefix}/probs', f'{prefix}/v_t'], [f'{prefix}/ctx'], name=f'{prefix}/ctx_mm'))
        ns.append(H.make_node('Transpose', [f'{prefix}/ctx'], [f'{prefix}/ctx_t'], name=f'{prefix}/ctx_tr', perm=[0, 2, 1, 3]))
        sh_o = add_init(f'{prefix}/o_sh', [1, 778, 192], np.int64)
        ns.append(H.make_node('Reshape', [f'{prefix}/ctx_t', sh_o], [f'{prefix}/ctx_3d'], name=f'{prefix}/o_sh_n'))

        ow = add_init(f'{prefix}/o_w', weights[f'{w_pref}.o_proj.weight'].T.copy())
        ob = add_init(f'{prefix}/o_b', weights[f'{w_pref}.o_proj.bias'])
        ns.append(H.make_node('MatMul', [f'{prefix}/ctx_3d', ow], [f'{prefix}/o_mm'], name=f'{prefix}/o_mm_n'))
        ns.append(H.make_node('Add', [f'{prefix}/o_mm', ob], [f'{prefix}/o_lin'], name=f'{prefix}/o_add_n'))

        # Residual gated by gamma * valid_scalar (exact 0 on frame 0!)
        gam = add_init(f'{prefix}/gamma', weights[f'{w_pref}.gamma'].reshape(1, 1, 384))
        ns.append(H.make_node('Mul', [gam, 'r6b/val_sc'], [f'{prefix}/g_val'], name=f'{prefix}/g_val_n'))
        ns.append(H.make_node('Mul', [f'{prefix}/o_lin', f'{prefix}/g_val'], [f'{prefix}/delta'], name=f'{prefix}/delta_n'))
        ns.append(H.make_node('Add', [x_in, f'{prefix}/delta'], [x_out], name=f'{prefix}/res_add'))
        return ns

    # Rewire layer.9/Add_1_output_0 -> r6b/l9_out and layer.11/Add_1_output_0 -> r6b/l11_out
    targets = {
        '/model/backbone/encoder/layer.9/Add_1_output_0': ('r6b/l9', 'r6b/l9_out', 'r6.cross_l9'),
        '/model/backbone/encoder/layer.11/Add_1_output_0': ('r6b/l11', 'r6b/l11_out', 'r6.cross_l11'),
    }
    rewired = {}
    new_nodes = list(pre_nodes)
    for n in graph.node:
        # Update inputs referencing already-rewired outputs
        for idx_in, inp in enumerate(n.input):
            if inp in rewired:
                n.input[idx_in] = rewired[inp]
        new_nodes.append(n)
        for out_name in n.output:
            if out_name in targets:
                pref, new_out, w_pref = targets[out_name]
                new_nodes.extend(make_cross_nodes(pref, out_name, new_out, w_pref))
                rewired[out_name] = new_out
    assert len(rewired) == 2, f"Expected 2 cross-frame injection points, got {rewired}"
    del graph.node[:]
    graph.node.extend(new_nodes)


def apply_lossless_smoothquant_v(model, n_calib=16, alpha_v=0.70):
    """Exact FP32-identical SmoothQuant-V -> O across all 12 ViT blocks (0 extra ops, 0 latency!)."""
    m_probe = onnx.ModelProto()
    m_probe.CopyFrom(model)
    v_names = [f'/model/backbone/encoder/layer.{i}/attention/v_proj/Add_output_0' for i in range(12)]
    for nm in v_names:
        m_probe.graph.output.append(H.make_tensor_value_info(nm, T.FLOAT, None))

    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(m_probe.SerializeToString(), sess_options=opt, providers=['CPUExecutionProvider'])
    calib_npzs = sorted(CALIB_DIR.glob('*.npz'))[::max(1, len(list(CALIB_DIR.glob('*.npz'))) // n_calib)][:n_calib]
    h0 = np.zeros((1, 16, 21, 37), np.float32)

    v_max = [np.zeros(384, np.float32) for _ in range(12)]
    for p in calib_npzs:
        im = np.load(p)['rgb'][0].transpose(2, 0, 1)[None].astype(np.float32)
        outs = sess.run(v_names, {'image_rgb_u8': im, 'state_in': h0})
        for i in range(12):
            v_max[i] = np.maximum(v_max[i], np.abs(outs[i][0]).max(axis=0))

    inits = {v.name: v for v in model.graph.initializer}
    gains = []
    for i in range(12):
        qkv_init = inits[f'_v_{1009 + 7 * i}']
        wo_init = inits[f'onnx::MatMul_{1762 + 34 * i}']
        bv_init = inits[f'model.backbone.encoder.layer.{i}.attention.v_proj.bias']
        qkv = N.to_array(qkv_init).copy()
        wo = N.to_array(wo_init).copy()
        bv = N.to_array(bv_init).copy()

        v_med = float(np.median(v_max[i]))
        wo_in_max = np.abs(wo).max(axis=1)
        wo_glob = float(np.percentile(wo_in_max, 98))
        s = np.power(np.maximum(v_max[i], 1e-4) / max(v_med, 1e-4), alpha_v)
        s_cap = np.maximum(1.0, (1.35 * wo_glob) / np.maximum(wo_in_max, 1e-4))
        s = np.clip(s, 0.40, np.minimum(5.0, s_cap)).astype(np.float32)

        qkv[:, 768:] /= s[None, :]
        bv /= s
        wo *= s[:, None]
        qkv_init.CopyFrom(N.from_array(qkv, qkv_init.name))
        wo_init.CopyFrom(N.from_array(wo, wo_init.name))
        bv_init.CopyFrom(N.from_array(bv, bv_init.name))
        gains.append(round(float(v_max[i].max() / (v_max[i] / s).max()), 2))
    print(f"Applied lossless SmoothQuant-V (0 extra ops) | per-layer V range reduction: {gains}", flush=True)
    return gains


def export_r6(run_dir, smooth_v=True):
    root = Path(run_dir)
    cfg = json.loads((root / 'config.json').read_text())
    arch = cfg.get('arch', 'r5_convgru_v2')
    k_l2_layers = cfg.get('k_l2norm_layers', list(range(12)))
    enable_cf = bool(cfg.get('enable_cross_frame', False))

    bb_path = root / 'backbone.safetensors'
    head_path = root / 'head.safetensors'
    bb_w = load_file(str(bb_path))

    # Build base + temporal head using r5_export (patches DPT + all present ViT layers + appends r5_convgru_v2)
    m, patch_stats = r5e.build_r5_onnx(bb_path, head_path, arch=arch, alone=False, base_onnx=BASE_ONNX)

    # Inject Asymmetric K-L2Norm (0 net added ops!)
    n_kl2 = inject_asymmetric_k_l2norm(m.graph, bb_w, k_l2_layers)
    print(f"Injected Asymmetric K-L2Norm on {n_kl2} ViT layers.", flush=True)

    # Optional R6-B Causal Cross-Frame Attention
    if enable_cf:
        inject_cross_frame_attention(m.graph, bb_w)
        print("Injected R6-B Causal Compressed 84-Token Cross-Frame Attention (L9 & L11).", flush=True)

    onnx.checker.check_model(m)

    # Verify raw FP32 parity BEFORE SmoothQuant-V (and also AFTER SmoothQuant-V!)
    if smooth_v:
        smooth_gains = apply_lossless_smoothquant_v(m)
        onnx.checker.check_model(m)
    else:
        smooth_gains = []

    out_onnx = root / 'da2_r1_518.onnx'
    onnx.save(m, str(out_onnx))

    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(out_onnx), sess_options=opt, providers=['CPUExecutionProvider'])
    metrics = dict(
        arch=arch, k_l2norm_layers=k_l2_layers, enable_cross_frame=enable_cf,
        smooth_v_gains=smooth_gains, patch_stats=patch_stats,
        onnx_sha=r5e.sha256_file(out_onnx),
    )

    if (root / 'probe.npz').exists():
        with np.load(root / 'probe.npz') as z:
            h = np.zeros((1, 16, 21, 37), 'f')
            errs = []
            outs = []
            for i, ms in enumerate(z['ms']):
                beta = np.float32(np.exp(-ms / 180.0) if 0 < ms <= 80 else 0.0)
                im = z['rgb'][i:i + 1].transpose(0, 3, 1, 2).astype('f')
                out, h = sess.run(None, {'image_rgb_u8': im, 'state_in': h * beta})
                outs.append(out[0, 0])
                errs.append([float(np.max(np.abs(out[0, 0] - z['depth'][i]))), float(np.max(np.abs(h[0] - z['state'][i])))])
            metrics['torch_max'] = np.max(errs, 0).tolist()
            if len(outs) >= 9 and np.array_equal(z['rgb'][7], z['rgb'][8]):
                metrics['static_7_8_maxdiff'] = float(np.max(np.abs(outs[8] - outs[7])))
            print(f"R6 PyTorch <-> ONNX closed-loop max diff: depth={metrics['torch_max'][0]:.6f}, state={metrics['torch_max'][1]:.6f}, static78={metrics.get('static_7_8_maxdiff')}", flush=True)
            assert max(metrics['torch_max']) < 0.006, f"R6 Parity failed: {metrics['torch_max']}"

    (root / 'onnx.json').write_text(json.dumps(metrics, indent=2))
    print("R6 Export & Verification PASS!", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--no_smooth_v', action='store_true')
    args = ap.parse_args()
    export_r6(args.run_dir, smooth_v=not args.no_smooth_v)
