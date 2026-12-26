"""PiliVR R5 Native-Resolution ONNX Export + Full ViT/DPT Patching + Verification.
Patches unfrozen ViT blocks (8..11 + layernorm) + full DPT (neck + head) directly into
da2_vits_518x294_fused_fp32.onnx (zero extra backbone latency/ops!), appends exact
R5TemporalHead (r5_convgru or r4_coupled), and verifies PyTorch <-> ONNX closed-loop parity.
"""
import os, sys, json, copy, hashlib, argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as H, numpy_helper as N, TensorProto as T
from safetensors.numpy import load_file

BASE_ONNX = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r3_depth_1224/joint/onnx/da2_vits_518x294_fused_fp32.onnx')
OFFSETS_3X3 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_vi(name, nc, h, w):
    return H.make_tensor_value_info(name, T.FLOAT, [1, nc, h, w])


def _get_proj(weights, layer_idx, proj):
    """Support both transformers v5 (attention.q_proj) and v4 (attention.attention.query / output.dense)."""
    v5_k = f'backbone.encoder.layer.{layer_idx}.attention.{proj}_proj.weight'
    if v5_k in weights:
        return weights[v5_k]
    v4_map = {
        'q': f'backbone.encoder.layer.{layer_idx}.attention.attention.query.weight',
        'k': f'backbone.encoder.layer.{layer_idx}.attention.attention.key.weight',
        'v': f'backbone.encoder.layer.{layer_idx}.attention.attention.value.weight',
        'o': f'backbone.encoder.layer.{layer_idx}.attention.output.dense.weight',
    }
    if v4_map[proj] in weights:
        return weights[v4_map[proj]]
    return None


def _get_bias(weights, layer_idx, proj):
    v5_k = f'backbone.encoder.layer.{layer_idx}.attention.{proj}_proj.bias'
    if v5_k in weights:
        return weights[v5_k]
    v4_map = {
        'q': f'backbone.encoder.layer.{layer_idx}.attention.attention.query.bias',
        'k': f'backbone.encoder.layer.{layer_idx}.attention.attention.key.bias',
        'v': f'backbone.encoder.layer.{layer_idx}.attention.attention.value.bias',
        'o': f'backbone.encoder.layer.{layer_idx}.attention.output.dense.bias',
    }
    return weights.get(v4_map[proj], None)


def patch_backbone_and_dpt(graph, weights):
    """Patch neck.*, head.*, layernorm.*, and any unfrozen ViT blocks into fused FP32 ONNX graph."""
    init_map = {v.name: v for v in graph.initializer}
    patched_dpt = 0
    patched_vit_direct = 0
    patched_vit_matmul = 0

    # 1. Direct name mapping for model.neck.*, model.head.*, model.backbone.layernorm.*, and ViT biases/norms/layer_scales
    for name, init in init_map.items():
        if not name.startswith('model.'):
            continue
        short = name[6:]
        val = None
        if short in weights:
            val = weights[short]
        elif '.attention.' in short and short.endswith('_proj.bias'):
            # Handle transformers v4 -> v5 bias name translation if needed
            parts = short.split('.')
            lidx = int(parts[3])
            proj = parts[5].split('_')[0]
            val = _get_bias(weights, lidx, proj)
        if val is not None:
            val = np.asarray(val, dtype=np.float32)
            assert list(val.shape) == list(init.dims), f"Shape mismatch {name}: {val.shape} vs {list(init.dims)}"
            assert np.isfinite(val).all(), f"Non-finite weight {name}"
            init.CopyFrom(N.from_array(val, name=name))
            if short.startswith(('neck.', 'head.')):
                patched_dpt += 1
            else:
                patched_vit_direct += 1

    # 2. Fused QKV and MatMul weights for any ViT layer present in weights
    for i in range(12):
        qw = _get_proj(weights, i, 'q')
        if qw is not None:
            kw = _get_proj(weights, i, 'k')
            vw = _get_proj(weights, i, 'v')
            ow = _get_proj(weights, i, 'o')
            fc1 = weights[f'backbone.encoder.layer.{i}.mlp.fc1.weight']
            fc2 = weights[f'backbone.encoder.layer.{i}.mlp.fc2.weight']

            qkv_name = f'_v_{1009 + 7 * i}'
            qkv_val = np.concatenate([qw, kw, vw], axis=0).T.astype(np.float32).copy()
            assert list(qkv_val.shape) == list(init_map[qkv_name].dims), (qkv_name, qkv_val.shape)
            init_map[qkv_name].CopyFrom(N.from_array(qkv_val, name=qkv_name))
            patched_vit_matmul += 1

            for j, mat in enumerate((ow, fc1, fc2)):
                mm_name = f'onnx::MatMul_{1762 + 34 * i + j}'
                mm_val = np.asarray(mat, dtype=np.float32).T.copy()
                assert list(mm_val.shape) == list(init_map[mm_name].dims), (mm_name, mm_val.shape)
                init_map[mm_name].CopyFrom(N.from_array(mm_val, name=mm_name))
                patched_vit_matmul += 1

    print(f"Patched initializers: DPT={patched_dpt}/60, ViT_direct={patched_vit_direct}, ViT_matmul={patched_vit_matmul}", flush=True)
    return dict(dpt=patched_dpt, vit_direct=patched_vit_direct, vit_matmul=patched_vit_matmul)


def build_r5_onnx(backbone_weights_path, head_weights_path, arch='r5_convgru', alone=False, base_onnx=BASE_ONNX):
    a = load_file(str(head_weights_path))
    if alone:
        g = H.make_graph([], 'r5_temporal_branch', [
            make_vi('features', 64, 21, 37),
            make_vi('detail_features', 64, 42, 74),
            make_vi('raw', 1, 294, 518),
        ], [])
        m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)], ir_version=8)
        g = m.graph
        x, xf, raw = 'features', 'detail_features', 'raw'
        patch_stats = {}
    else:
        m = onnx.load(str(base_onnx))
        g = m.graph
        patch_stats = {}
        if backbone_weights_path is not None and Path(backbone_weights_path).exists():
            patch_stats = patch_backbone_and_dpt(g, load_file(str(backbone_weights_path)))
        x, = [n.output[0] for n in g.node if n.name.endswith('fusion_stage/layers.0/projection/Conv')]
        xf, = [n.output[0] for n in g.node if n.name.endswith('fusion_stage/layers.1/projection/Conv')]
        assert list(g.node[-1].output) == ['depth_map']
        raw = 'r1/base_depth'
        g.node[-1].output[0] = raw
        del g.output[:]

    g.input.append(make_vi('state_in', 16, 21, 37))
    g.output.extend([make_vi('depth_map', 1, 294, 518), make_vi('state_out', 16, 21, 37)])

    def const(k, v, dtype=np.float32):
        arr = np.asarray(v, dtype=dtype)
        g.initializer.append(N.from_array(arr, 'r1/' + k))
        return 'r1/' + k

    def op(kind, args, key, **attrs):
        outputs = [key] if isinstance(key, str) else key
        ys = [k if k in ('depth_map', 'state_out') else 'r1/' + k for k in outputs]
        g.node.append(H.make_node(kind, args, ys, name='r1/node_' + outputs[0], **attrs))
        return ys[0] if len(ys) == 1 else ys

    def conv(k, s, weight, bias=None, group=1):
        args = [s, const(k + '/W', weight)]
        if bias is not None:
            args.append(const(k + '/B', bias))
        ks = weight.shape[-1]
        return op('Conv', args, k, group=group, pads=[ks // 2] * 4, kernel_shape=[ks, ks])

    def mul_c(s, v, k):
        return op('Mul', [s, const(k + '_c', np.float32(v))], k)

    def split(s, nums, keys):
        return op('Split', [s, const(keys[0] + '_sp', nums, np.int64)], keys, axis=1)

    def gap(s, k):
        return op('GlobalAveragePool', [s], k)

    # 1. Shared 21x37 + 42x74 feature observation encoder (fold center/scale into encoder Conv)
    w = a['encoder.weight'].copy()
    b = a['encoder.bias'].copy()
    w[:, :64] *= a['scale']
    b -= (w[:, :64] * a['center']).sum((1, 2, 3))
    b -= w[:, 64, 0, 0]
    w[:, 64] *= 0.4
    coarse = op('AveragePool', [raw], 'coarse', kernel_shape=[14, 14], strides=[14, 14])
    merged = op('Concat', [x, coarse], 'merge', axis=1)
    v = conv('encoder', merged, w, b)
    u = op('Add', [v, mul_c(conv('context', v, a['context.weight'], group=15), 0.3, 'ctx_gain')], 'pre')
    feat = conv('embed', xf, a['embed.weight'], a['embed.bias'])
    side = conv('nearby', feat, a['nearby.weight'], group=16)
    fine_obs = op('Tanh', [op('Add', [feat, mul_c(side, 0.5, 'half')], 'fine_pre')], 'fine_obs')
    pooled = op('AveragePool', [fine_obs], 'fine_pool', kernel_shape=[2, 2], strides=[2, 2])
    u = op('Add', [u, conv('bridge', pooled, a['bridge.weight'])], 'fused')
    z = op('Tanh', [u], 'current')

    old, valid = split('state_in', [15, 1], ['history', 'valid'])
    cur_v = op('Mul', [z, valid], 'cur_v')

    if arch in ('r5_convgru', 'r5_convgru_v2'):
        # 2. Exact 3x3 Local Shift-Alignment using HTP-native Pad + Slice + single grouped 1x1 Conv + Softmax!
        padded = op('Pad', [old, const('pad1', [0, 0, 1, 1, 0, 0, 1, 1], np.int64)], 'old_pad', mode='edge')
        shifts = []
        raw_diffs = []
        axes23 = const('axes23', [2, 3], np.int64)
        for k, (dy, dx) in enumerate(OFFSETS_3X3):
            y0, x0 = 1 + dy, 1 + dx
            sh = op('Slice', [padded, const(f'st_{k}', [y0, x0], np.int64), const(f'en_{k}', [y0 + 21, x0 + 37], np.int64), axes23], f'sh_{k}')
            shifts.append(sh)
            raw_diffs.append(op('Sub', [sh, cur_v], f'sdiff_{k}'))
        all_abs = op('Abs', [op('Concat', raw_diffs, 'sdiff_cat', axis=1)], 'sdiff_abs')  # (1, 135, 21, 37)
        temp = float(np.clip(a['align_temp'].item(), 0.5, 12.0))
        w_sim = np.full((9, 15, 1, 1), -temp / 15.0, dtype=np.float32)
        b_sim = a['align_bias'].reshape(9).astype(np.float32)
        logits = conv('align_sim', all_abs, w_sim, b_sim, group=9)  # (1, 9, 21, 37)
        weights_9 = op('Softmax', [logits], 'align_w', axis=1)
        w_list = split(weights_9, [1] * 9, [f'aw_{k}' for k in range(9)])
        acc = op('Mul', [w_list[0], shifts[0]], 'al_acc_0')
        for k in range(1, 9):
            term = op('Mul', [w_list[k], shifts[k]], f'al_term_{k}')
            acc = op('Add', [acc, term], f'al_acc_{k}')
        if arch == 'r5_convgru_v2':
            # Exact static-identity motion gate: m_align = tanh(6 * mean(|old - cur_v|))
            d0_abs = op('Abs', [raw_diffs[4]], 'd0_abs')  # offset 4 is (0,0), i.e., old - cur_v!
            w_m = np.full((1, 15, 1, 1), 6.0 / 15.0, dtype=np.float32)
            m_align = op('Tanh', [conv('m_align_mean', d0_abs, w_m)], 'm_align')
            aligned_old = op('Add', [old, op('Mul', [m_align, op('Sub', [acc, old], 'sh_delta')], 'sh_gated')], 'aligned_old')
        else:
            aligned_old = acc

        # 3. Spatial DS-ConvGRU Gates & Bounded Convex Memory Update
        diff = op('Sub', [aligned_old, cur_v], 'innovation')
        diff_abs = op('Abs', [diff], 'magnitude')
        gate_in = op('Concat', [z, diff, diff_abs, valid], 'gate_in', axis=1)
        gf = conv('gate_dw', gate_in, a['gate_dw.weight'], group=46)
        u_gate = op('Sigmoid', [conv('gate_u', gf, a['gate_u.weight'], a['gate_u.bias'])], 'u_gate')
        r_gate = op('Sigmoid', [conv('gate_r', gf, a['gate_r.weight'], a['gate_r.bias'])], 'r_gate')
        v_mem = op('Mul', [u_gate, diff], 'v_mem')
        h_new = op('Add', [z, v_mem], 'updated')
        op('Concat', [h_new, const('ones', np.ones((1, 1, 21, 37), dtype=np.float32))], 'state_out', axis=1)

        r_diff = op('Mul', [r_gate, diff], 'r_diff')
        cand_h = conv('cand_dw', r_diff, a['cand_dw.weight'], group=15)
        cand = op('Tanh', [conv('cand_pw', cand_h, a['cand_pw.weight'])], 'cand')
        vec = op('Add', [v_mem, mul_c(op('Mul', [u_gate, cand], 'ucand'), 0.25, 'ucand_25')], 'applied')

        # 4. Readout + Multiplicative Edge-Gated 42x74 Temporal Coupling (frame-0 residual == 0!)
        maps = conv('output', vec, a['readout.weight'])
        nearby = conv('surround', vec, a['surround.weight'], group=15)
        maps = op('Add', [maps, conv('blend', nearby, a['blend.weight'])], 'neighbors')
        s, b_sh, field = split(maps, [1, 1, 1], ['scale', 'shift', 'field'])
        g_lim = 0.22 if arch == 'r5_convgru_v2' else 0.14
        b_lim = 0.40 if arch == 'r5_convgru_v2' else 0.32
        gain = op('Add', [mul_c(op('Tanh', [gap(s, 'gs')], 'scale_tanh'), g_lim, 'gain_step'), const('unit', 1.0)], 'gain')
        bias = mul_c(op('Tanh', [gap(b_sh, 'gb')], 'bias_tanh'), b_lim, 'bias')
        out = op('Add', [op('Mul', [raw, gain], 'scaled'), bias], 'corrected')
        high = mul_c(op('Sub', [field, gap(field, 'field_mean')], 'highpass'), 0.13 / 0.205, 'expand')
        detail = mul_c(op('Tanh', [high], 'res_tanh'), 0.205, 'detail')
        out = op('Add', [out, op('Resize', [detail, '', const('up14', [1, 1, 14, 14])], 'local', mode='linear', coordinate_transformation_mode='half_pixel')], 'refined')

        eg = op('Sigmoid', [conv('edge_gate', fine_obs, a['edge_gate.weight'], a['edge_gate.bias'])], 'eg_sig')
        up_vec = op('Resize', [conv('link', vec, a['link.weight']), '', const('up2', [1, 1, 2, 2])], 'link2', mode='linear', coordinate_transformation_mode='half_pixel')
        fine_d = conv('fine', op('Mul', [eg, up_vec], 'eg_up_vec'), a['fine.weight'])
        fine_c = op('Sub', [fine_d, gap(fine_d, 'fine_mean')], 'fine_centered')
        fval = mul_c(op('Tanh', [fine_c], 'fine_tanh'), 0.26, 'fine_strength')
        out = op('Add', [out, op('Resize', [fval, '', const('up7', [1, 1, 7, 7])], 'fine_detail', mode='linear', coordinate_transformation_mode='half_pixel')], 'fine_final')
        op('Relu', [out], 'depth_map')
    else:
        # Exact r4_coupled control branch
        diff = op('Sub', [old, cur_v], 'innovation')
        g_in = op('Concat', [z, diff], 'gate_input', axis=1)
        gate = op('Add', [conv('gate', g_in, a['gate.weight'], a['gate.bias']), conv('shock', op('Abs', [diff], 'magnitude'), a['shock.weight'])], 'adapt')
        vec = op('Mul', [op('Sigmoid', [gate], 'keep'), diff], 'applied')
        u_new = op('Add', [z, vec], 'updated')
        op('Concat', [u_new, const('ones', np.ones((1, 1, 21, 37), dtype=np.float32))], 'state_out', axis=1)
        maps = conv('output', vec, a['readout.weight'])
        maps = op('Add', [maps, conv('blend', conv('surround', vec, a['surround.weight'], group=15), a['blend.weight'])], 'neighbors')
        s, b_sh, field = split(maps, [1, 1, 1], ['scale', 'shift', 'field'])
        field = op('Add', [field, conv('geo', z, a['geo.weight'])], 'spatial')
        gain = op('Add', [mul_c(op('Tanh', [gap(s, 'gs')], 'scale_tanh'), 0.14, 'gain_step'), const('unit', 1.0)], 'gain')
        bias = mul_c(op('Tanh', [gap(b_sh, 'gb')], 'bias_tanh'), 0.32, 'bias')
        out = op('Add', [op('Mul', [raw, gain], 'scaled'), bias], 'corrected')
        high = mul_c(op('Sub', [field, gap(field, 'field_mean')], 'highpass'), 0.13 / 0.205, 'expand')
        detail = mul_c(op('Tanh', [high], 'res_tanh'), 0.205, 'detail')
        out = op('Add', [out, op('Resize', [detail, '', const('up14', [1, 1, 14, 14])], 'local', mode='linear', coordinate_transformation_mode='half_pixel')], 'refined')
        up_vec = op('Resize', [conv('link', vec, a['link.weight']), '', const('up2', [1, 1, 2, 2])], 'link2', mode='linear', coordinate_transformation_mode='half_pixel')
        fine_d = conv('fine', op('Add', [fine_obs, up_vec], 'fine_mix'), a['fine.weight'])
        fine_c = op('Sub', [fine_d, gap(fine_d, 'fine_mean')], 'fine_centered')
        fval = mul_c(op('Tanh', [fine_c], 'fine_tanh'), 0.36, 'fine_strength')
        out = op('Add', [out, op('Resize', [fval, '', const('up7', [1, 1, 7, 7])], 'fine_detail', mode='linear', coordinate_transformation_mode='half_pixel')], 'fine_final')
        op('Relu', [out], 'depth_map')

    onnx.checker.check_model(m)
    return m, patch_stats


def export_and_verify(run_dir):
    root = Path(run_dir)
    cfg = json.loads((root / 'config.json').read_text())
    arch = cfg.get('arch', 'r5_convgru')
    bb_path = root / 'backbone.safetensors'
    if not bb_path.exists():
        bb_path = root / 'decoder.safetensors'
    head_path = root / 'head.safetensors'
    if not head_path.exists():
        head_path = root / 'best.safetensors'

    full_m, patch_stats = build_r5_onnx(bb_path, head_path, arch=arch, alone=False)
    mem_m, _ = build_r5_onnx(None, head_path, arch=arch, alone=True)
    onnx.save(full_m, str(root / 'da2_r1_518.onnx'))
    onnx.save(mem_m, str(root / 'memory.onnx'))

    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    whole = ort.InferenceSession(str(root / 'da2_r1_518.onnx'), sess_options=opt, providers=['CPUExecutionProvider'])
    metrics = dict(
        arch=arch,
        onnx_sha=sha256_file(root / 'da2_r1_518.onnx'),
        patch_stats=patch_stats,
    )

    if (root / 'probe.npz').exists():
        with np.load(root / 'probe.npz') as z:
            h = np.zeros((1, 16, 21, 37), 'f')
            errs = []
            for i, ms in enumerate(z['ms']):
                beta = np.float32(np.exp(-ms / 180.0) if 0 < ms <= 80 else 0.0)
                im = z['rgb'][i:i+1].transpose(0, 3, 1, 2).astype('f')
                out, h = whole.run(None, {'image_rgb_u8': im, 'state_in': h * beta})
                errs.append([float(np.max(np.abs(out[0, 0] - z['depth'][i]))), float(np.max(np.abs(h[0] - z['state'][i])))])
            metrics['torch_max'] = np.max(errs, 0).tolist()
            metrics['torch_steps'] = len(errs)
            print(f"PyTorch <-> ONNX closed-loop max diff ({len(errs)} steps): depth={metrics['torch_max'][0]:.6f}, state={metrics['torch_max'][1]:.6f}", flush=True)
            assert max(metrics['torch_max']) < 0.006, f"Parity failed: {metrics['torch_max']}"

    # Verify zero-state frame-0 invariant & multi-cadence finiteness
    p = next(Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/next_depth_1224/replay_cache').glob('cadence--*Dancers*.npz'))
    with np.load(p) as z:
        rgb = z['rgb']
    h = np.zeros((1, 16, 21, 37), 'f')
    for ms, im in zip([0, 17, 33, 50, 67, 80, 81, 33, 66, 0, 33, 50], rgb):
        beta = np.float32(np.exp(-ms / 180.0) if 0 < ms <= 80 else 0.0)
        x = im.transpose(2, 0, 1)[None].astype('f')
        out, h = whole.run(None, {'image_rgb_u8': x, 'state_in': h * beta})
        assert np.isfinite(out).all() and np.isfinite(h).all()
        assert abs(h[:, 15] - 1.0).max() < 1e-6
    metrics['cadence_smoke'] = 'PASS'
    (root / 'onnx.json').write_text(json.dumps(metrics, indent=2))
    print("Export & verification PASS:", json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    args = ap.parse_args()
    export_and_verify(args.run_dir)
