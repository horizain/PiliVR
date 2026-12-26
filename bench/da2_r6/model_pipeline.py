"""Shared, verified export and HTP build for R5_v2, R6-A and R6-B."""
import argparse
import json
import shutil
from pathlib import Path

import onnx
import onnxruntime as ort
import r5_export
import r5_local_eval as ev
import r6_export
from artifact_cache import ArtifactCache
from da2_paths import CALIB_DIR, ROOT, R6_DIR, RC_DIR


def export_r5_candidate(folder):
    folder = Path(folder)
    model = folder / 'da2_r1_518.onnx'
    inputs = [folder / 'config.json', r5_export.BASE_ONNX, r5_export.__file__]
    for preferred, legacy in [('backbone', 'decoder'), ('head', 'best')]:
        path = folder / f'{preferred}.safetensors'
        inputs.append(path if path.is_file() else folder / f'{legacy}.safetensors')
    if (folder / 'probe.npz').is_file():
        inputs.append(folder / 'probe.npz')
    cache = ArtifactCache(model, 'r5-export', [
        *inputs, *sorted(RC_DIR.glob('cadence--*Dancers*.npz'))
    ], companions=[folder / 'memory.onnx', folder / 'onnx.json'],
        onnx=onnx.__version__, ort=ort.__version__)
    if not cache.valid():
        r5_export.export_and_verify(str(folder))
        cache.record()
    return model


def export_candidate(folder):
    folder = Path(folder)
    model = folder / 'da2_r1_518.onnx'
    metrics = folder / 'onnx.json'
    clips = sorted(CALIB_DIR.glob('*.npz'))
    if not clips:
        raise FileNotFoundError(f"No calibration clips in {CALIB_DIR}")
    inputs = [folder / name for name in ('config.json', 'backbone.safetensors', 'head.safetensors', 'probe.npz')]
    cache = ArtifactCache(model, 'r6-export', [
        *inputs, r6_export.BASE_ONNX, r5_export.__file__, r6_export.__file__, *clips
    ], companions=[metrics], smooth_v=True, onnx=onnx.__version__, ort=ort.__version__)
    if not cache.valid():
        r6_export.export_r6(folder, smooth_v=True)
        cache.record()
    return model


def compile_candidate(model):
    out = model.parent / 'qnn'
    binary = out / 'da2_r1_518_htp_v69.bin'
    template = ROOT / 'colab_m1_1224/diverse/u1/qnn'
    tools = []
    for name in ('qnn-onnx-converter', 'qnn-model-lib-generator',
                 'qnn-context-binary-generator', 'qnn-context-binary-utility'):
        exe = shutil.which(name)
        if exe is None:
            raise FileNotFoundError(f"Missing {name} on PATH. Activate QAIRT first.")
        tools.append(exe)
    flags = ['--use_per_channel_quantization']
    cache = ArtifactCache(binary, 'r6-htp-v69', [
        model, ev.__file__, template / 'io.yaml', template / 'htp.json', *tools,
        ev.QNN_LIB_DIR / 'libQnnHtp.so', ev.QNN_LIB_DIR / 'libQnnHtpNetRunExtensions.so',
        *sorted((ROOT / 'calib_data/raw_u8_518x294').glob('*.raw')),
        *sorted(CALIB_DIR.glob('*.npz'))
    ], companions=[out / 'context.json', out / 'meta.json'], flags=flags, max_calib=160)
    if not cache.valid():
        ev.build_r5_qnn_context(model, out, CALIB_DIR, extra_flags=tuple(flags), max_calib=160)
        cache.record()
    return binary


def prepare_candidates(variant):
    parser = argparse.ArgumentParser(description=f'Export, compile and evaluate {variant} checkpoints')
    parser.add_argument('--run-dir', type=Path, default=R6_DIR / variant)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--export-only', action='store_true', help='Validate ONNX without QAIRT')
    modes.add_argument('--prepare-only', action='store_true', help='Stop after compiling the models')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    models = []
    # Verify every probe before spending time on the first HTP build.
    phases = [('preqat', root / 'pre_qat'), ('qat', root)]
    if variant == 'R6_B':
        # R6-B historically accepts a single checkpoint and prefers QAT in a tie.
        phases = [(name, p) for name, p in reversed(phases) if (p / 'backbone.safetensors').is_file()]
        if not phases:
            raise FileNotFoundError(f"No R6-B checkpoints in {root}")
    for phase, folder in phases:
        cfg = json.loads((folder / 'config.json').read_text())
        prefix = variant.replace('_', '')
        if cfg['mode'] != prefix.lower():
            raise ValueError(f"Wrong model variant in {folder}")
        tag = f'{prefix}_{phase}'
        if variant == 'R6_A':
            tag += str(json.loads((folder / 'best_dev.json').read_text())['step'])
        models.append((tag, export_candidate(folder)))
    if args.export_only:
        return []
    candidates = [(tag, compile_candidate(model), model) for tag, model in models]
    return [] if args.prepare_only else candidates
