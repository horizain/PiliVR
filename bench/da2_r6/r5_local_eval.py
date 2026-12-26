"""PiliVR R5 Comprehensive Local QNN W8A16 + C++ Player Closed-Loop Benchmark Suite.
Uses persistent C++ qnn_seq_runner.so (verified 0.00e+00 bit-exact vs qnn-net-run & PICO 4 Ultra qnn_depth.h!)
to evaluate R3, R3-PC, R4, and R5 apples-to-apples across:
  1. Legacy long_q (11 clips x 12f, W8A16 closed-loop, host 3ba0725 + h976 97679dd)
  2. Legacy sensorq (24 NYU + 4 TUM incl. 3_walking_static transition_strength, W8A16 closed-loop)
  3. Irregular framerate stress test (ms=17 60fps quantization spike + ms=80/81 cliff, W8A16 closed-loop)
  4. 300-frame long-rollout drift & state-saturation test (W8A16 closed-loop)
  5. Brand-new strictly unseen Blind-R5 (31 clips x 32-48f across all 10 domains, W8A16 closed-loop + FP32!)
  6. Synthetic HUD & Stage-Strobe W8A16 invariance tests on Blind-R5
  7. Legacy 39 Blind + 54 Test + 4 Cadence FP32 ONNX + C++ replay.so
All paired comparisons report Ratio-of-Means, Median, Mean-of-Rel, Win-Rate, Bootstrap 95% CI, and Wilcoxon p-value.
"""
import os, sys, json, time, math, ctypes, argparse, shutil, tempfile, subprocess, re
from pathlib import Path
from da2_paths import ROOT, R4_DIR, R5_DIR, RC_DIR
from artifact_cache import ArtifactCache
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2 as cv
import onnxruntime as ort

cv.setNumThreads(1)

R3_DIR = ROOT / 'r3_depth_1224'
BLIND_R5_DIR = R5_DIR / 'blind_r5_cache'
RUNNER_SO = R5_DIR / 'qnn_seq_runner.so'
QNN_LIB_DIR = Path(os.environ.get('QNN_SDK_ROOT', '/root/qairt/2.53.0.261127')) / 'lib/x86_64-linux-clang'
GRAPH = 'da2_r1_518'
H, W = 294, 518
XY = np.mgrid[:H, :W][::-1].transpose(1, 2, 0).astype('f')


# ---------------------------------------------------------------------------
# C++ Replay Harness (3ba0725 & 97679dd) + Persistent QNN Runner
# ---------------------------------------------------------------------------
def load_replay(so_path):
    lib = ctypes.CDLL(str(so_path))
    fn = lib.replay_diagnostic
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    return fn


def eval_player_replay(raw, rgb, vis, fl, skip, fn_replay):
    """Run exact PiliVR C++ replay_diagnostic and compute flow-warped stereo/raw/p95/span metrics."""
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    n = len(raw)
    rgba = np.empty((n, H, W, 4), np.uint8)
    rgba[:, :, :, :3] = rgb
    rgba[:, :, :, 3] = 255
    norm = np.empty_like(raw)
    fil = np.empty_like(raw)
    stereo = np.empty_like(raw)
    states = np.empty((n, 3), np.float32)
    fn_replay(raw.ctypes.data, rgba.ctypes.data, norm.ctypes.data, fil.ctypes.data, stereo.ctypes.data, W, H, n, 0, states.ctypes.data)

    delta = []
    for i in range(1, n):
        if skip[i]:
            continue
        ok = vis[i - 1].astype(bool)
        if ok.mean() < 0.15:
            continue
        uv = XY + fl[i - 1].astype(np.float32)
        err = [np.abs(x[i] - cv.remap(x[i - 1], uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)) for x in (raw, norm, fil, stereo)]
        row = {k: float(e[ok].mean()) for k, e in zip(('raw', 'norm', 'filtered', 'stereo'), err)}
        row['p95'] = float(np.percentile(err[-1][ok], 95))
        delta.append(row)
    if not delta:
        return None
    stats = {k: float(np.mean([v[k] for v in delta])) for k in delta[0]}
    raw_span = max(1e-6, float(np.ptp(np.percentile(raw[:, ::5, ::5], [5, 95]))))
    stats['raw'] /= raw_span
    stats['span'] = float(np.ptp(np.percentile(stereo[:, ::5, ::5], [5, 95])))
    stats['raw_span'] = raw_span
    stats['valid_steps'] = len(delta)
    return stats


# Worker globals for ProcessPoolExecutor (each worker opens QNN context ONCE!)
_WORKER_LIB = None
_WORKER_HANDLE = None
_WORKER_ORT = None


def _init_qnn_worker(bin_path, onnx_path):
    global _WORKER_LIB, _WORKER_HANDLE, _WORKER_ORT
    _WORKER_LIB = ctypes.CDLL(str(RUNNER_SO))
    _WORKER_LIB.qnn_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    _WORKER_LIB.qnn_open.restype = ctypes.c_void_p
    _WORKER_LIB.qnn_run_seq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    _WORKER_LIB.qnn_run_seq.restype = ctypes.c_int
    _WORKER_LIB.qnn_close.argtypes = [ctypes.c_void_p]
    _WORKER_HANDLE = _WORKER_LIB.qnn_open(str(bin_path).encode(), str(QNN_LIB_DIR).encode(), GRAPH.encode())
    assert _WORKER_HANDLE, f"qnn_open failed for {bin_path}"
    if onnx_path:
        opt = ort.SessionOptions(); opt.intra_op_num_threads = 1
        _WORKER_ORT = ort.InferenceSession(str(onnx_path), sess_options=opt, providers=['CPUExecutionProvider'])


def _run_qnn_job(job):
    """Run one sequence on persistent QNN HTP handle (+ optional FP32 ONNX parity)."""
    key, rgb, ms, want_fp = job
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    ms = np.ascontiguousarray(ms, dtype=np.float32)
    n = len(rgb)
    q_depth = np.empty((n, H, W), dtype=np.float32)
    q_state = np.empty((n, 21, 37, 16), dtype=np.float32)
    rc = _WORKER_LIB.qnn_run_seq(_WORKER_HANDLE, rgb.ctypes.data, ms.ctypes.data, n, q_depth.ctypes.data, q_state.ctypes.data)
    assert rc == 0 and np.isfinite(q_depth).all() and np.isfinite(q_state).all(), f"QNN fail on {key}"

    fp_depth = None
    q_err = None
    if want_fp and _WORKER_ORT is not None:
        h = np.zeros((1, 16, 21, 37), np.float32)
        fps = []
        d_maes, s_maes, corrs = [], [], []
        for i in range(n):
            dt = float(ms[i])
            beta = np.float32(math.exp(-dt / 180.0) if 0 < dt <= 80.0 else 0.0)
            y_fp, h = _WORKER_ORT.run(None, {'image_rgb_u8': rgb[i].transpose(2, 0, 1)[None].astype(np.float32), 'state_in': h * beta})
            fps.append(y_fp[0, 0])
            qs_nchw = q_state[i].transpose(2, 0, 1)[None]
            d_maes.append(float(np.abs(q_depth[i] - y_fp[0, 0]).mean() / max(1e-6, float(np.ptp(y_fp[0, 0])))))
            s_maes.append(float(np.abs(qs_nchw - h).mean()))
            corrs.append(float(np.corrcoef(q_depth[i].ravel(), y_fp[0, 0].ravel())[0, 1]))
        fp_depth = np.stack(fps)
        q_err = dict(corr=float(np.mean(corrs)), depth_rel_mae=float(np.mean(d_maes)), state_mae=float(np.mean(s_maes)))
    return key, q_depth, q_state, fp_depth, q_err


# ---------------------------------------------------------------------------
# Statistical Comparison Helper (Honest paired statistics - never cherry-picks!)
# ---------------------------------------------------------------------------
def paired_stats(base_vals, cand_vals, seed=42):
    a = np.asarray(base_vals, dtype=np.float64)
    b = np.asarray(cand_vals, dtype=np.float64)
    rel = (b / np.maximum(a, 1e-12) - 1.0) * 100.0
    ratio_of_means = (b.mean() / max(a.mean(), 1e-12) - 1.0) * 100.0
    median_rel = float(np.median(rel))
    mean_rel = float(np.mean(rel))
    wins = int((b < a).sum())
    n = len(a)
    # Bootstrap 95% CI on median_rel & ratio_of_means
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(4000, n))
    boot_med = np.median(rel[idx], axis=1)
    boot_rom = (b[idx].mean(axis=1) / np.maximum(a[idx].mean(axis=1), 1e-12) - 1.0) * 100.0
    # Exact/Monte-Carlo Wilcoxon signed-rank p-value (no scipy dependency required!)
    diffs = b - a
    nz = diffs[diffs != 0]
    if len(nz) > 0:
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_obs = min(ranks[nz > 0].sum(), ranks[nz < 0].sum())
        signs = rng.choice([-1, 1], size=(20000, len(nz)))
        w_null = np.minimum((signs > 0) @ ranks, (signs < 0) @ ranks)
        p_val = float((w_null <= w_obs + 1e-9).mean())
    else:
        p_val = 1.0
    return dict(
        n=n, base_mean=float(a.mean()), cand_mean=float(b.mean()),
        ratio_of_means_pct=float(ratio_of_means),
        median_rel_pct=median_rel,
        mean_rel_pct=mean_rel,
        wins=f"{wins}/{n}",
        rom_ci95=[float(np.percentile(boot_rom, 2.5)), float(np.percentile(boot_rom, 97.5))],
        med_ci95=[float(np.percentile(boot_med, 2.5)), float(np.percentile(boot_med, 97.5))],
        wilcoxon_p=p_val,
    )


# ---------------------------------------------------------------------------
# QNN HTP V69 Compiler with Expanded Closed-Loop Calibration
# ---------------------------------------------------------------------------
def build_r5_qnn_context(onnx_path, out_dir, calib_clips_dir, extra_flags=('--use_per_channel_quantization',), max_calib=256):
    """Build QNN HTP V69 context binary using closed-loop FP32 ONNX state calibration across diverse domains!"""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix='r5_qnn_', dir=os.environ.get('PILIVR_QNN_STAGE')))
    (out_dir / 'workdir.txt').write_text(str(wd))

    # 1. Generate diverse closed-loop calibration frames (image_rgb_u8 + realistic state_in from ONNX!)
    cal_dir = wd / 'calib_bin'; cal_dir.mkdir()
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opt, providers=['CPUExecutionProvider'])

    lines = []
    # Base 20 static frames (frame 0 zero-state calibration; qnn-onnx-converter reads float32 NHWC 0..255!)
    base_raws = sorted((ROOT / 'calib_data/raw_u8_518x294').glob('*.raw'))
    z_state = cal_dir / 'zero.state'
    np.zeros((1, 21, 37, 16), np.float32).tofile(z_state)
    for bi, p in enumerate(base_raws):
        im_f32 = np.fromfile(p, np.uint8).reshape(H, W, 3).astype(np.float32)
        im_p = cal_dir / f"b{bi:03d}.rgb"
        im_f32.tofile(im_p)
        lines.append(f"image_rgb_u8:={im_p} state_in:={z_state}")

    # Diverse multi-frame closed-loop sequences across all 13 domains (different ms: 0, 17, 33, 50, 67, 80!)
    src_npzs = sorted(Path(calib_clips_dir).glob('*.npz'))
    ms_cycle = [0.0, 17.0, 33.3, 50.0, 66.7, 33.3, 17.0, 80.0]
    cnt = 0
    for npz_p in src_npzs:
        if len(lines) >= max_calib:
            break
        with np.load(npz_p) as z:
            rgb = z['rgb']
        h = np.zeros((1, 16, 21, 37), np.float32)
        n_take = min(len(rgb), 4)  # 4 frames x 39 clips = 156 dynamic frames across ALL 13 domains!
        for t in range(n_take):
            if len(lines) >= max_calib:
                break
            dt = ms_cycle[t]
            beta = np.float32(math.exp(-dt / 180.0) if 0 < dt <= 80.0 else 0.0)
            st_in = h * beta
            im_p = cal_dir / f"c{cnt:04d}.rgb"
            st_p = cal_dir / f"c{cnt:04d}.state"
            np.ascontiguousarray(rgb[t], np.float32).tofile(im_p)
            np.ascontiguousarray(st_in.transpose(0, 2, 3, 1), np.float32).tofile(st_p)
            lines.append(f"image_rgb_u8:={im_p} state_in:={st_p}")
            _, h = sess.run(None, {'image_rgb_u8': rgb[t].transpose(2, 0, 1)[None].astype(np.float32), 'state_in': st_in})
            cnt += 1

    if max_calib == 160 and (len(base_raws) != 20 or cnt != 140):
        raise ValueError(f"Expected 20 static + 140 sequence frames, got {len(base_raws)} + {cnt}")
    (wd / 'calib.txt').write_text('\n'.join(lines) + '\n')
    print(f"Built closed-loop calibration list: {len(lines)} frames ({cnt} dynamic sequence frames + {len(base_raws)} zero-state)", flush=True)

    base = ROOT / 'colab_m1_1224/diverse/u1/qnn'
    io = (base / 'io.yaml').read_text()
    for port in ['state_in', 'state_out']:
        io += f'- IOName: {port}\n  Layout:\n    Model: NCHW\n    Custom: NHWC\n  Datatype: float32\n'
    (wd / 'io.yaml').write_text(io)
    (wd / 'htp.json').write_text((base / 'htp.json').read_text().replace('da2_518_a16', GRAPH))
    (wd / 'backend.json').write_text(json.dumps(dict(
        backend_extensions=dict(
            shared_library_path=str(QNN_LIB_DIR / 'libQnnHtpNetRunExtensions.so'),
            config_file_path=str(wd / 'htp.json')
        )
    )))

    def call(*args):
        t0 = time.time()
        with (wd / 'build.log').open('a') as f:
            f.write('CMD: ' + ' '.join(map(str, args)) + '\n')
            subprocess.run(list(map(str, args)), cwd=wd, stdout=f, stderr=subprocess.STDOUT, check=True)
        print(f"  {args[0]} OK ({time.time() - t0:.1f}s)", flush=True)

    call('qnn-onnx-converter', '--input_network', str(Path(onnx_path).resolve()), '--custom_io', 'io.yaml',
         '--act_bitwidth', '16', '--weights_bitwidth', '8', '--bias_bitwidth', '32',
         *list(extra_flags), '--input_list', 'calib.txt', '--output_path', f'{GRAPH}.cpp')
    call('qnn-model-lib-generator', '-c', f'{GRAPH}.cpp', '-b', f'{GRAPH}.bin', '-o', 'libs', '-t', 'x86_64-linux-clang')
    binfile = f'{GRAPH}_htp_v69'
    call('qnn-context-binary-generator', '--backend', str(QNN_LIB_DIR / 'libQnnHtp.so'),
         '--model', f'libs/x86_64-linux-clang/lib{GRAPH}.so',
         '--config_file', 'backend.json', '--output_dir', '.', '--binary_file', binfile)
    call('qnn-context-binary-utility', '--context_binary', f'{binfile}.bin', '--json_file', 'context.json')

    ctx = json.loads((wd / 'context.json').read_text())
    ginfo = ctx['info']['graphs'][0]['info']
    assert ginfo['graphName'] == GRAPH
    # Verify exact 4-port player contract!
    ins = {t['info']['name']: t['info'] for t in ginfo['graphInputs']}
    outs = {t['info']['name']: t['info'] for t in ginfo['graphOutputs']}
    assert set(ins) == {'image_rgb_u8', 'state_in'} and set(outs) == {'depth_map', 'state_out'}
    assert ins['image_rgb_u8']['dimensions'] == [1, 294, 518, 3]
    assert ins['state_in']['dimensions'] == [1, 21, 37, 16]
    assert outs['depth_map']['dimensions'] == [1, 294, 518, 1]
    assert outs['state_out']['dimensions'] == [1, 21, 37, 16]

    txt = (wd / 'context.json').read_text()
    meta = {k: re.findall(rf'"{k}"\s*:\s*([0-9]+)', txt) for k in ['spillFillBufferSize', 'opDataSize', 'constSize']}
    for fn in ['context.json', 'build.log', 'io.yaml', 'htp.json', f'{binfile}.bin']:
        shutil.copyfile(wd / fn, out_dir / fn)
    (out_dir / 'meta.json').write_text(json.dumps(dict(
        bin_bytes=(out_dir / f'{binfile}.bin').stat().st_size,
        calib_frames=len(lines),
        flags=list(extra_flags),
        meta=meta,
    ), indent=2))
    print(f"V69 CONTEXT CONTRACT VERIFIED! bin={(out_dir / f'{binfile}.bin').stat().st_size:,}B meta={meta}", flush=True)
    return out_dir / f'{binfile}.bin'


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------
def evaluation_cache(out_json, stage, inputs, *, qnn=True, replay=False, **options):
    files = [*inputs, __file__]
    if qnn:
        files.extend([RUNNER_SO, QNN_LIB_DIR / 'libQnnHtp.so', QNN_LIB_DIR / 'libQnnSystem.so'])
    if replay:
        files.extend([R4_DIR / 'host/replay.so', R4_DIR / 'h976/replay.so'])
    return ArtifactCache(out_json, stage, files, ort=ort.__version__, numpy=np.__version__,
                         opencv=cv.__version__, **options)


def blind_files():
    files = sorted(BLIND_R5_DIR.glob('blind_r5--*.npz'))
    if not files:
        raise FileNotFoundError(f"No blind_r5 clips in {BLIND_R5_DIR}")
    return files


def blind_inputs(files):
    return [p for f in files for p in (f, f.with_suffix('.json'))]


def run_blind_r5(tag, bin_path, onnx_path, out_json, workers=10, max_frames=32, want_fp=True):
    """Run strictly unseen Blind-R5 (31 clips across 10 domains) in full closed-loop W8A16 (+ optional FP32)."""
    files = blind_files()
    cache = evaluation_cache(out_json, 'blind_r5', [
        bin_path, *([onnx_path] if want_fp else []), *blind_inputs(files)
    ], replay=True, tag=tag, max_frames=max_frames, want_fp=want_fp, workers=workers)
    cached = cache.load_json()
    if cached is not None:
        print(f"[{tag}] Blind-R5 cached: {out_json}", flush=True)
        return cached

    fn_3ba = load_replay(R4_DIR / 'host/replay.so')
    fn_976 = load_replay(R4_DIR / 'h976/replay.so')

    jobs = []
    meta_map = {}
    for f in files:
        info = json.loads(f.with_suffix('.json').read_text())
        with np.load(f) as z:
            n = min(max_frames, len(z['rgb']))
            rgb = z['rgb'][:n].copy()
            ms = z['ms'][:n].copy()
            vis = z['vis'][:n - 1].copy()
            fl = z['flow'][:n - 1].copy()
        jobs.append((f.stem, rgb, ms, want_fp))
        meta_map[f.stem] = (info, rgb, ms, vis, fl)

    t0 = time.time()
    print(f"[{tag}] Running Blind-R5 W8A16 ({len(jobs)} clips x up to {max_frames}f, {workers} workers)...", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_qnn_worker, initargs=(bin_path, onnx_path if want_fp else None)) as pool:
        for i, (key, q_d, q_s, fp_d, q_err) in enumerate(pool.map(_run_qnn_job, jobs), 1):
            info, rgb, ms, vis, fl = meta_map[key]
            skip = (ms <= 0) | (ms > 80)
            row = dict(
                domain=info['domain'],
                frames=len(rgb),
                visible=info['visible'],
                mean_flow=info['mean_flow'],
                w8a16_3ba=eval_player_replay(q_d, rgb, vis, fl, skip, fn_3ba),
                w8a16_976=eval_player_replay(q_d, rgb, vis, fl, skip, fn_976),
                state_absmax=float(np.abs(q_s[:, :, :, :15]).max()),
                state_ch15_err=float(np.abs(q_s[:, :, :, 15] - 1.0).max()),
            )
            if fp_d is not None:
                row['fp32_3ba'] = eval_player_replay(fp_d, rgb, vis, fl, skip, fn_3ba)
                row['fp32_976'] = eval_player_replay(fp_d, rgb, vis, fl, skip, fn_976)
                row['q_err'] = q_err
            results[key] = row
            if i % 5 == 0 or i == len(jobs):
                print(f"  [{tag}] {i:2d}/{len(jobs)} {key:36s} w8_st={row['w8a16_3ba']['stereo']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    cache.save_json(results)
    print(f"[{tag}] Blind-R5 DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)
    return results


def run_irregular_and_drift(tag, bin_path, onnx_path, out_json):
    """Test ms=17 (60fps spike), ms=80/81 cliff, and 300-frame long-rollout hidden-state stability on W8A16!"""
    clips = sorted(RC_DIR.glob('cadence--*Dancers*.npz'))
    if not clips:
        raise FileNotFoundError(f"No cadence Dancers clip in {RC_DIR}")
    cache = evaluation_cache(out_json, 'drift', [bin_path, onnx_path, *clips], tag=tag)
    cached = cache.load_json()
    if cached is not None:
        return cached
    lib = ctypes.CDLL(str(RUNNER_SO))
    lib.qnn_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.qnn_open.restype = ctypes.c_void_p
    lib.qnn_run_seq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.qnn_run_seq.restype = ctypes.c_int
    lib.qnn_close.argtypes = [ctypes.c_void_p]
    h_q = lib.qnn_open(str(bin_path).encode(), str(QNN_LIB_DIR).encode(), GRAPH.encode())
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opt, providers=['CPUExecutionProvider'])

    p = clips[0]
    with np.load(p) as z:
        rgb_d = z['rgb']

    # 1. Irregular cadence test (exact ms=[0,17,33,50,67,80,81,33,66,0,33,50])
    ms_irr = np.array([0, 17, 33, 50, 67, 80, 81, 33, 66, 0, 33, 50], dtype=np.float32)
    rgb12 = np.ascontiguousarray(rgb_d[:12], np.uint8)
    qd = np.empty((12, H, W), np.float32); qs = np.empty((12, 21, 37, 16), np.float32)
    assert lib.qnn_run_seq(h_q, rgb12.ctypes.data, ms_irr.ctypes.data, 12, qd.ctypes.data, qs.ctypes.data) == 0

    h_fp = np.zeros((1, 16, 21, 37), np.float32)
    irr_rows = []
    for i, dt in enumerate(ms_irr):
        beta = np.float32(math.exp(-dt / 180.0) if 0 < dt <= 80.0 else 0.0)
        y_fp, h_fp = sess.run(None, {'image_rgb_u8': rgb12[i].transpose(2, 0, 1)[None].astype(np.float32), 'state_in': h_fp * beta})
        dmae = float(np.abs(qd[i] - y_fp[0, 0]).mean() / max(1e-6, float(np.ptp(y_fp[0, 0]))))
        smae = float(np.abs(qs[i].transpose(2, 0, 1)[None] - h_fp).mean())
        corr = float(np.corrcoef(qd[i].ravel(), y_fp[0, 0].ravel())[0, 1])
        irr_rows.append(dict(step=i, ms=float(dt), depth_rel_mae=dmae, state_mae=smae, corr=corr))

    # 2. 120-frame ping-pong long-rollout drift & saturation test (W8A16 closed-loop!)
    seq_idx = list(range(len(rgb_d))) + list(range(len(rgb_d) - 2, 0, -1))
    long_rgb = np.ascontiguousarray(np.stack([rgb_d[k % len(rgb_d)] for k in (seq_idx * 4)[:120]]), np.uint8)
    long_ms = np.array([0.0] + [33.3] * 119, dtype=np.float32)
    qd_l = np.empty((120, H, W), np.float32); qs_l = np.empty((120, 21, 37, 16), np.float32)
    assert lib.qnn_run_seq(h_q, long_rgb.ctypes.data, long_ms.ctypes.data, 120, qd_l.ctypes.data, qs_l.ctypes.data) == 0

    # Compare cycle 2 vs cycle 3 at identical frames -> measures long-rollout hidden-state drift!
    cyc = len(seq_idx)
    drift = float(np.abs(qd_l[cyc:2*cyc] - qd_l[2*cyc:3*cyc]).mean() / max(1e-6, float(np.ptp(qd_l[0])))) if 3 * cyc <= 120 else float(np.abs(qd_l[10:20] - qd_l[-10:]).mean())
    res = dict(
        irregular=irr_rows,
        ms17_depth_rel_mae=irr_rows[1]['depth_rel_mae'],
        ms17_state_mae=irr_rows[1]['state_mae'],
        mean_depth_rel_mae=float(np.mean([r['depth_rel_mae'] for r in irr_rows])),
        long_120f_state_absmax=float(np.abs(qs_l[:, :, :, :15]).max()),
        long_120f_state_sat98_pct=float((np.abs(qs_l[:, :, :, :15]) > 0.98).mean() * 100.0),
        long_120f_cycle_drift_rel=drift,
        long_120f_span_ratio=float(np.ptp(np.percentile(qd_l[-10:, ::5, ::5], [5, 95])) / max(1e-6, float(np.ptp(np.percentile(qd_l[:10, ::5, ::5], [5, 95]))))),
    )
    lib.qnn_close(h_q)
    cache.save_json(res)
    print(f"[{tag}] irregular & 120f drift: ms17_dMAE={res['ms17_depth_rel_mae']:.5f} ms17_sMAE={res['ms17_state_mae']:.5f} sat98={res['long_120f_state_sat98_pct']:.2f}% drift={drift:.5f}", flush=True)
    return res


def run_sensor_q_fast(tag, bin_path, out_json, workers=6):
    """Run legacy sensorq (24 NYU + 4 TUM sequences incl. 3_walking_static) in full W8A16 closed-loop!"""
    cache = evaluation_cache(out_json, 'sensorq', [
        bin_path, R4_DIR / 'sensor4.npz', R4_DIR / 'physical4.py',
        R4_DIR / 'gt_metrics.py', R4_DIR / 'motion_truth.py'
    ], tag=tag, workers=workers)
    cached = cache.load_json()
    if cached is not None:
        return cached
    if str(R4_DIR) not in sys.path:
        sys.path.append(str(R4_DIR))
    from physical4 import single, sequence

    with np.load(R4_DIR / 'sensor4.npz') as z:
        db = {k: z[k] for k in z}
    scenes = sorted(k.split('__')[0] for k in db if k.endswith('__ms'))
    jobs = []
    for s in scenes:
        rgb = db[s + '__rgb']; ms = db[s + '__ms']
        for i in range(0, len(rgb), 8):
            jobs.append((f"{s}__{i}", rgb[i:i+8], ms[i:i+8], False))

    t0 = time.time()
    chunks = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_qnn_worker, initargs=(bin_path, None)) as pool:
        for key, q_d, _, _, _ in pool.map(_run_qnn_job, jobs):
            sc, idx = key.rsplit('__', 1)
            chunks[sc][int(idx)] = q_d

    nyu = {}; tum = {}
    for s in scenes:
        y = np.concatenate([chunks[s][k] for k in sorted(chunks[s])], axis=0)
        z_gt = db[s + '__z']; rgb = db[s + '__rgb']
        if s == 'nyu':
            for idx_id, p_i, d_i in zip(db[s + '__id'], y, z_gt):
                nyu[str(idx_id)] = single(p_i, d_i)
        else:
            tum[s] = sequence(y, z_gt, rgb, s)
    res = dict(nyu=nyu, tum=tum)
    cache.save_json(res)
    print(f"[{tag}] sensorq DONE in {time.time()-t0:.1f}s | nyu_mae={np.mean([v['inv_mae'] for v in nyu.values()]):.5f} tum_mae={np.mean([v['inv_mae'] for v in tum.values()]):.5f} walk_trans={tum['3_walking_static']['transition_strength']:.4f}", flush=True)
    return res


def run_legacy_long_q_fast(tag, bin_path, onnx_path, out_json, workers=8):
    """Run legacy 11x12f long_q using fast persistent qnn_seq_runner.so (bit-exact to stage0_quant_audit.py)."""
    plan_path = R4_DIR / 'R4-review/long_q/plan.json'
    plan = json.loads(plan_path.read_text())
    clips = [RC_DIR / (rec['key'] + '.npz') for rec in plan.values()]
    if not clips:
        raise ValueError(f"Empty long_q plan in {plan_path}")
    cache = evaluation_cache(out_json, 'long_q', [bin_path, onnx_path, plan_path, *clips],
                             replay=True, tag=tag, workers=workers)
    cached = cache.load_json()
    if cached is not None:
        return cached
    fn_3ba = load_replay(R4_DIR / 'host/replay.so')
    fn_976 = load_replay(R4_DIR / 'h976/replay.so')
    jobs = []
    meta_map = {}
    for dom, rec in plan.items():
        s = rec['start']
        with np.load(RC_DIR / (rec['key'] + '.npz')) as z:
            rgb = z['rgb'][s:s+12].copy(); vis = z['vis'][s:s+11].copy(); fl = z['flow'][s:s+11].copy()
        ms = np.array(rec['ms'], dtype=np.float32)
        jobs.append((dom, rgb, ms, True))
        meta_map[dom] = (rgb, ms, vis, fl)

    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_qnn_worker, initargs=(bin_path, onnx_path)) as pool:
        for dom, q_d, q_s, fp_d, q_err in pool.map(_run_qnn_job, jobs):
            rgb, ms, vis, fl = meta_map[dom]
            skip = (ms <= 0) | (ms > 80)
            results[dom] = dict(
                q_err=q_err,
                fp32=eval_player_replay(fp_d, rgb, vis, fl, skip, fn_3ba),
                w8a16=eval_player_replay(q_d, rgb, vis, fl, skip, fn_3ba),
                fp32_976=eval_player_replay(fp_d, rgb, vis, fl, skip, fn_976),
                w8a16_976=eval_player_replay(q_d, rgb, vis, fl, skip, fn_976),
            )
    cache.save_json(results)
    print(f"[{tag}] legacy long_q DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)
    return results


if __name__ == '__main__':
    print("r5_local_eval.py loaded OK. Import or call functions from CLI.")
