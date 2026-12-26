"""Stage 0 (0 CU): Fair R3-PC baseline + QAIRT 2.53 quantization ablations (FP16 recurrent head, SQNR/Percentile)."""
import os, sys, json, time, shutil, tempfile, subprocess, hashlib, concurrent.futures, ctypes
from pathlib import Path
import numpy as np
import cv2 as cv
import onnx, onnxruntime as ort

cv.setNumThreads(1)
R3_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r3_depth_1224')
R4_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r4_depth_1225')
R5_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
RC_DIR = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/next_depth_1224/replay_cache')
STAGE0 = R5_DIR / 'stage0'
STAGE0.mkdir(parents=True, exist_ok=True)
LIB_QNN = Path(os.environ['QNN_SDK_ROOT']) / 'lib/x86_64-linux-clang'
GRAPH = 'da2_r1_518'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def make_fp16_r1_overrides(onnx_path, out_json):
    """Put all r1/* recurrent branch ops/activations/weights in FP16 while keeping ViT+DPT in W8A16."""
    m = onnx.load(str(onnx_path))
    act = {}
    param = {}
    r1_inits = {v.name for v in m.graph.initializer if v.name.startswith('r1/')}
    for n in m.graph.node:
        if n.name.startswith('r1/') or any(o.startswith('r1/') or o in ('state_out', 'depth_map') for o in n.output):
            for o in n.output:
                act[o] = [{"bitwidth": 16, "dtype": "float"}]
            for inp in n.input:
                if inp in r1_inits:
                    param[inp] = [{"bitwidth": 16, "dtype": "float"}]
    act['state_in'] = [{"bitwidth": 16, "dtype": "float"}]
    overrides = {"activation_encodings": act, "param_encodings": param}
    Path(out_json).write_text(json.dumps(overrides, indent=2))
    print(f"Wrote FP16 r1 overrides: {len(act)} activations, {len(param)} params -> {out_json}", flush=True)
    return out_json

def build_variant(tag, onnx_path, calib_src_dir, extra_flags, fp16_r1=False):
    out = STAGE0 / tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done').exists():
        wd = Path((out / 'workdir.txt').read_text().strip())
        if (wd / f'libs/x86_64-linux-clang/lib{GRAPH}.so').exists():
            print(f"[{tag}] cached at {wd}", flush=True)
            return wd
    d = Path(tempfile.mkdtemp(prefix=f'r5s0-{tag}-', dir='/root/pili-stage'))
    (out / 'workdir.txt').write_text(str(d))
    base = Path('/mnt/d/Pico_Dev/PiliVR_DA2_Opt/colab_m1_1224/diverse/u1/qnn')
    io = (base / 'io.yaml').read_text()
    for port in ['state_in', 'state_out']:
        io += f'- IOName: {port}\n  Layout:\n    Model: NCHW\n    Custom: NHWC\n  Datatype: float32\n'
    (d / 'io.yaml').write_text(io)
    (d / 'htp.json').write_text((base / 'htp.json').read_text().replace('da2_518_a16', GRAPH))
    (d / 'backend.json').write_text(json.dumps(dict(
        backend_extensions=dict(
            shared_library_path=str(LIB_QNN / 'libQnnHtpNetRunExtensions.so'),
            config_file_path=str(d / 'htp.json')
        )
    )))
    for fn in ['calib.txt', 'inputs.txt']:
        shutil.copyfile(calib_src_dir / fn, d / fn)
    flags = list(extra_flags)
    if fp16_r1:
        ov = make_fp16_r1_overrides(onnx_path, d / 'overrides.json')
        flags.extend(['--quantization_overrides', str(ov)])

    def call(*args):
        t0 = time.time()
        with (d / 'build.log').open('a') as f:
            f.write('CMD: ' + ' '.join(map(str, args)) + '\n')
            subprocess.run(list(map(str, args)), cwd=d, stdout=f, stderr=subprocess.STDOUT, check=True)
        print(f"  [{tag}] {args[0]} OK ({time.time()-t0:.1f}s)", flush=True)

    call('qnn-onnx-converter', '--input_network', onnx_path.resolve(), '--custom_io', 'io.yaml',
         '--act_bitwidth', '16', '--weights_bitwidth', '8', '--bias_bitwidth', '32',
         *flags, '--input_list', 'calib.txt', '--output_path', f'{GRAPH}.cpp')
    call('qnn-model-lib-generator', '-c', f'{GRAPH}.cpp', '-b', f'{GRAPH}.bin', '-o', 'libs', '-t', 'x86_64-linux-clang')
    binfile = f'{GRAPH}_htp_v69'
    call('qnn-context-binary-generator', '--backend', LIB_QNN / 'libQnnHtp.so',
         '--model', f'libs/x86_64-linux-clang/lib{GRAPH}.so',
         '--config_file', 'backend.json', '--output_dir', '.', '--binary_file', binfile)
    call('qnn-context-binary-utility', '--context_binary', f'{binfile}.bin', '--json_file', 'context.json')
    info = json.loads((d / 'context.json').read_text())['info']['graphs'][0]['info']
    assert info['graphName'] == GRAPH
    for fn in ['context.json', 'build.log', f'{binfile}.bin']:
        shutil.copyfile(d / fn, out / fn)
    # Check spill/opData metadata
    import re
    txt = (d / 'context.json').read_text()
    meta = {k: re.findall(rf'"{k}"\s*:\s*([0-9]+)', txt) for k in ['spillFillBufferSize', 'opDataSize', 'constSize']}
    (out / 'meta.json').write_text(json.dumps(dict(bin_bytes=(d/f'{binfile}.bin').stat().st_size, meta=meta, flags=flags), indent=2))
    print(f"[{tag}] built bin={(d/f'{binfile}.bin').stat().st_size:,}B meta={meta}", flush=True)
    (out / 'done').touch()
    return d

# Load replay.so from R4 host (3ba0725) for exact apples-to-apples comparison
LIB_REPLAY = ctypes.CDLL(str(R4_DIR / 'host/replay.so'))
FN_REPLAY = LIB_REPLAY.replay_diagnostic
FN_REPLAY.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*4 + [ctypes.c_void_p]
H, W = 294, 518
XY = np.mgrid[:H, :W][::-1].transpose(1, 2, 0).astype('f')

def eval_stereo(raw, rgb, vis, fl, skip):
    n = len(raw)
    rgba = np.empty((n, H, W, 4), 'u1'); rgba[:, :, :, :3] = rgb; rgba[:, :, :, 3] = 255
    norm = np.empty_like(raw); fil = np.empty_like(raw); stereo = np.empty_like(raw)
    states = np.empty((n, 3), 'f')
    FN_REPLAY(raw.ctypes.data, rgba.ctypes.data, norm.ctypes.data, fil.ctypes.data, stereo.ctypes.data, W, H, n, 0, states.ctypes.data)
    delta = []
    for i in range(1, n):
        if skip[i]: continue
        ok = vis[i-1]
        if ok.mean() < 0.2: continue
        uv = XY + fl[i-1]
        err = [np.abs(x[i] - cv.remap(x[i-1], uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)) for x in (raw, norm, fil, stereo)]
        row = {k: float(e[ok].mean()) for k, e in zip(('raw', 'norm', 'filtered', 'stereo'), err)}
        row['p95'] = float(np.percentile(err[-1][ok], 95))
        delta.append(row)
    stats = {k: float(np.mean([v[k] for v in delta])) for k in delta[0]}
    stats['raw'] /= max(1e-6, float(np.ptp(np.percentile(raw[:, ::5, ::5], [5, 95]))))
    stats['span'] = float(np.ptp(np.percentile(stereo[:, ::5, ::5], [5, 95])))
    return stats

def run_long_q(tag, wd, onnx_path):
    res_file = STAGE0 / f'{tag}_long_q.json'
    if res_file.exists():
        print(f"[{tag}] long_q cached", flush=True)
        return json.loads(res_file.read_text())
    plan = json.loads((R4_DIR / 'R4-review/long_q/plan.json').read_text())
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opt, providers=['CPUExecutionProvider'])
    t0 = time.time()

    def process(item):
        dom, rec = item
        folder = wd / 'r5long' / dom
        folder.mkdir(parents=True, exist_ok=True)
        s = rec['start']
        with np.load(RC_DIR / (rec['key'] + '.npz')) as z:
            rgb = z['rgb'][s:s+12]; vis = z['vis'][s:s+11]; fl = z['flow'][s:s+11].astype('f')
        h = np.zeros((1, 16, 21, 37), 'f')
        x = h.copy()
        fp = []; q = []; errs = []
        for i, (im, dt) in enumerate(zip(rgb, rec['ms'])):
            beta = np.float32(np.exp(-dt / 180.0) if 0 < dt <= 80 else 0.0)
            ref, h = sess.run(None, dict(image_rgb_u8=im.transpose(2, 0, 1)[None].astype('f'), state_in=h * beta))
            fp.append(ref[0, 0])
            rdir = folder / f'step{i}'; dest = rdir / 'Result_0'
            raw_p = folder / f'{i}.raw'; st_p = folder / f'{i}.state'
            buf = x.transpose(0, 2, 3, 1) * beta
            if not (rdir / 'complete').exists():
                im.tofile(raw_p); buf.tofile(st_p)
                li = folder / 'list'
                li.write_text(f'image_rgb_u8:={raw_p} state_in:={st_p}\n')
                with (folder / 'run.log').open('a') as f:
                    subprocess.run(['qnn-net-run', '--backend', str(LIB_QNN / 'libQnnHtp.so'),
                                    '--model', f'libs/x86_64-linux-clang/lib{GRAPH}.so',
                                    '--config_file', 'backend.json', '--input_list', str(li),
                                    '--use_native_input_files', '--output_dir', str(rdir)],
                                   cwd=wd, stdout=f, stderr=subprocess.STDOUT, check=True)
                (rdir / 'complete').touch()
            y = np.fromfile(dest / 'depth_map.raw', 'f').reshape(ref.shape)
            x = np.fromfile(dest / 'state_out.raw', 'f').reshape(1, 21, 37, 16).transpose(0, 3, 1, 2)
            assert np.isfinite(y).all() and np.isfinite(x).all()
            q.append(y[0, 0])
            errs.append(dict(corr=float(np.corrcoef(y.ravel(), ref.ravel())[0, 1]),
                             depth_rel_mae=float(np.mean(np.abs(y - ref)) / max(1e-6, float(np.ptp(ref)))),
                             state_mae=float(np.mean(np.abs(h - x)))))
        ms_arr = np.array(rec['ms'])
        skip = (ms_arr <= 0) | (ms_arr > 80)
        return dom, dict(frame_errors=errs,
                         fp32=eval_stereo(np.stack(fp), rgb, vis, fl, skip),
                         w8a16=eval_stereo(np.stack(q), rgb, vis, fl, skip))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(pool.map(process, plan.items()))
    res_file.write_text(json.dumps(results, indent=2))
    print(f"[{tag}] long_q complete in {time.time()-t0:.1f}s", flush=True)
    return results

def summarize(all_res):
    plan = json.loads((R4_DIR / 'R4-review/long_q/plan.json').read_text())
    doms = list(plan.keys())
    clean_doms = [d for d in doms if d not in ('TelevisionClip', 'HowTo')]
    print("\n" + "="*100)
    print("STAGE 0 TRUE APPLES-TO-APPLES QUANTIZATION BENCHMARK (11 clips x 12 frames, host 3ba0725)")
    print("="*100)
    print(f"{'Model':14s} | {'W8_st(11)':9s} {'FP_st(11)':9s} {'Q-Pen':7s} | {'W8_raw':7s} {'Q_dMAE':7s} {'Q_sMAE':7s} | {'Clean9_st':9s} {'Clean9_raw':10s}")
    for tag, res in all_res.items():
        w_st = np.mean([res[d]['w8a16']['stereo'] for d in doms])
        f_st = np.mean([res[d]['fp32']['stereo'] for d in doms])
        w_raw = np.mean([res[d]['w8a16']['raw'] for d in doms])
        dmae = np.mean([e['depth_rel_mae'] for d in doms for e in res[d]['frame_errors']])
        smae = np.mean([e['state_mae'] for d in doms for e in res[d]['frame_errors']])
        c9_st = np.mean([res[d]['w8a16']['stereo'] for d in clean_doms])
        c9_raw = np.mean([res[d]['w8a16']['raw'] for d in clean_doms])
        print(f"{tag:14s} | {w_st:9.5f} {f_st:9.5f} {100*(w_st/f_st-1):+6.2f}% | {w_raw:7.5f} {dmae:7.5f} {smae:7.5f} | {c9_st:9.5f} {c9_raw:10.5f}")

    # Pairwise comparisons vs R3-PC!
    if 'R3-PC' in all_res:
        base = all_res['R3-PC']
        print("\n--- Relative to FAIR BASELINE R3-PC (conv per-channel) ---")
        for tag, res in all_res.items():
            if tag == 'R3-PC': continue
            a = np.array([base[d]['w8a16']['stereo'] for d in doms])
            b = np.array([res[d]['w8a16']['stereo'] for d in doms])
            ar = np.array([base[d]['w8a16']['raw'] for d in doms])
            br = np.array([res[d]['w8a16']['raw'] for d in doms])
            ac = np.array([base[d]['w8a16']['stereo'] for d in clean_doms])
            bc = np.array([res[d]['w8a16']['stereo'] for d in clean_doms])
            print(f"  {tag:14s} vs R3-PC: stereo11={100*(b.mean()/a.mean()-1):+6.2f}% (med={np.median(100*(b/a-1)):+6.2f}%, imp={(b<a).sum()}/11) | raw11={100*(br.mean()/ar.mean()-1):+6.2f}% | clean9_st={100*(bc.mean()/ac.mean()-1):+6.2f}% (med={np.median(100*(bc/ac-1)):+6.2f}%)")
        print("\nPer-clip W8A16 stereo: R3 (per-tensor) vs R3-PC (per-channel) vs R4 vs R4-FP16head:")
        tags = [t for t in ['R3', 'R3-PC', 'R4', 'R4-FP16head', 'R4-SQNR'] if t in all_res]
        print(f"{'Domain':15s} " + " ".join(f"{t:>11s}" for t in tags) + " | R4_vs_R3PC  FP16h_vs_R4")
        for d in doms:
            vals = [all_res[t][d]['w8a16']['stereo'] for t in tags]
            r4_vs_r3pc = 100*(all_res['R4'][d]['w8a16']['stereo']/all_res['R3-PC'][d]['w8a16']['stereo']-1)
            fp16_vs_r4 = 100*(all_res['R4-FP16head'][d]['w8a16']['stereo']/all_res['R4'][d]['w8a16']['stereo']-1) if 'R4-FP16head' in all_res else float('nan')
            print(f"{d:15s} " + " ".join(f"{v:11.5f}" for v in vals) + f" | {r4_vs_r3pc:+9.2f}% {fp16_vs_r4:+11.2f}%")

if __name__ == '__main__':
    r3_calib = Path((R3_DIR / 'selected/qnn/workdir.txt').read_text().strip())
    r4_calib = Path((R4_DIR / 'selected/qnn/workdir.txt').read_text().strip())
    r3_onnx = R3_DIR / 'selected/da2_r1_518.onnx'
    r4_onnx = R4_DIR / 'selected/da2_r1_518.onnx'

    all_res = {
        'R3': json.loads((R4_DIR / 'R4-review/long_q/R3.json').read_text()),
        'R4': json.loads((R4_DIR / 'R4-review/long_q/selected.json').read_text()),
    }

    wd_r3pc = build_variant('R3-PC', r3_onnx, r3_calib, ['--use_per_channel_quantization'])
    all_res['R3-PC'] = run_long_q('R3-PC', wd_r3pc, r3_onnx)

    try:
        wd_fp16 = build_variant('R4-FP16head', r4_onnx, r4_calib, ['--use_per_channel_quantization'], fp16_r1=True)
        all_res['R4-FP16head'] = run_long_q('R4-FP16head', wd_fp16, r4_onnx)
    except Exception as e:
        print(f"[R4-FP16head] FAILED: {e}", flush=True)

    try:
        wd_sqnr = build_variant('R4-SQNR', r4_onnx, r4_calib, ['--use_per_channel_quantization', '--act_quantizer_calibration', 'sqnr', '--param_quantizer_calibration', 'sqnr'])
        all_res['R4-SQNR'] = run_long_q('R4-SQNR', wd_sqnr, r4_onnx)
    except Exception as e:
        print(f"[R4-SQNR] FAILED: {e}", flush=True)

    summarize(all_res)
    (STAGE0 / 'summary_all.json').write_text(json.dumps({k: {d: {'w8a16': v[d]['w8a16'], 'fp32': v[d]['fp32']} for d in v} for k, v in all_res.items()}, indent=2))
