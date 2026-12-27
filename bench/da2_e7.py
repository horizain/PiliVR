"""Compare postprocessing on frozen da2_eval outputs. No model inference.

python da2_e7.py WORK --output results.json --gles --ablate
The primary FP32 reference always uses the original E6 postprocessing.
An additional matched-reference comparison applies E7 to FP32 as well.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from da2_eval import TIERS, digest, normalized, save
from da2_replay import NATIVE, WITH_VOLUME, compare, compile_replay

E7, NO_ALIGN, NO_TEMPORAL, FIX_SCALE, FIX_CONV = 1, 2, 4, 8, 16


def compile_gles(folder, *, motion=False):
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    # Exclude the Android app header. Keep actual GLES shaders and dispatch code.
    header = (NATIVE / "disparity_gpu.h").read_text()
    (folder / "disparity_gpu.h").write_text(header.replace('#include "common.h"', ''))
    lib = folder / ("flow.so" if motion else "gles.so")
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", *(["-DPILI_DA2_E8=1"] if motion else []), "-I", str(folder),
                    "-I", str(NATIVE), str(NATIVE.parent / "tests/Da2GlesReplay.cpp"),
                    "-o", str(lib), "-lEGL", "-lGLESv2"], check=True)
    dll = ctypes.CDLL(str(lib))
    dll.renderer.restype = ctypes.c_char_p
    renderer = dll.renderer()
    if not renderer:
        raise RuntimeError("EGL context unavailable")
    dll.play.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4
    dll.play.restype = ctypes.c_int
    if motion:
        dll.playFlow.argtypes = dll.play.argtypes + [ctypes.c_void_p]
        dll.playFlow.restype = ctypes.c_int
        return dll.playFlow, renderer.decode()
    return dll.play, renderer.decode()


def load_clip(folder, width, height, clip, records, paths, graphs):
    ids = [i for i, r in enumerate(records) if r["clip"] == clip]
    if len(ids) < 2 or ids != list(range(ids[0], ids[-1]+1)):
        raise ValueError(f"Expected at least two contiguous frames for {clip}")
    rgb = np.stack([np.fromfile(paths[i], "u1").reshape(height, width, 3) for i in ids])
    rgba = np.pad(rgb, ((0, 0), (0, 0), (0, 0), (0, 1)), constant_values=255)
    arrays = {}
    for graph in ["fp32", *graphs]:
        files = [paths[i].with_suffix(".ref") if graph == "fp32" else
                 folder / graph / f"Result_{i}/depth_map.raw" for i in ids]
        raw = np.stack([np.fromfile(p, "<f4").reshape(height, width) for p in files])
        if not np.isfinite(raw).all():
            raise ValueError(f"Invalid depth in {graph}")
        arrays[graph.split("_")[-1]] = raw
    return rgba, arrays


def run_clip(cpu, gpu, rgba, arrays, ablate):
    n, h, w, _ = rgba.shape
    lum = rgba[..., :3].astype("f") @ np.array([.2126, .7152, .0722], "f") / 255
    def render(raw, flags, use_gl):
        norm, filtered, stereo = (np.empty_like(raw) for _ in range(3))
        states = np.empty((n, 4), "f")
        cpu(*(a.ctypes.data for a in (raw, rgba, norm, filtered, stereo)),
            w, h, n, flags | WITH_VOLUME, states.ctypes.data)
        pixels = {"cpu": stereo}
        if use_gl:
            gl_px = np.full_like(stereo, np.nan)
            status = gpu(*(a.ctypes.data for a in (norm, rgba, states, gl_px)),
                         w, h, n, (flags & E7) | WITH_VOLUME)
            if status:
                raise RuntimeError(f"GLES replay failed with status {status}")
            pixels["gles"] = gl_px
        if not all(np.isfinite(x).all() for x in (norm, filtered, *pixels.values())):
            raise ValueError("Nonfinite replay")
        return norm, filtered, pixels

    ref = render(arrays["fp32"], 0, gpu)
    matched = render(arrays["fp32"], E7, gpu)
    result = {"frames": n, "models": {}}
    for name, raw in [*arrays.items(), ("e7", arrays["e6"])]:
        pred = render(raw, E7 if name == "e7" else 0, gpu) if name != "fp32" else ref
        record = dict(norm_diff=float(np.max(np.abs(normalized(raw, lum)-pred[0]))),
                      filtered=compare(pred[1], ref[1]))
        for path, px in pred[2].items():
            record[path] = compare(px, ref[2][path])
            if name == "e7":
                record[path + "_matched"] = compare(px, matched[2][path])
        result["models"][name] = record
    if ablate:
        result["ablation"] = {}
        for tag, flags in (("no_align", NO_ALIGN), ("no_temporal", NO_TEMPORAL),
                           ("fixed_scale", FIX_SCALE), ("fixed_conv", FIX_CONV),
                           ("both_fixed", FIX_SCALE | FIX_CONV)):
            ref_px, model_px = [render(arrays[key], flags, False)[2]["cpu"]
                                for key in ("fp32", "e6")]
            result["ablation"][tag] = compare(model_px, ref_px)
    return result


def score(root, widths, cpu, gpu, ablate):
    scores = {}
    for w in widths:
        d = root / str(w)
        records = json.loads((d / "frames.json").read_text())
        paths = list(map(Path, (d / "inputs.txt").read_text().splitlines()))
        if len(records) != len(paths) or not paths:
            raise ValueError(f"Invalid manifest for {w}")
        for row, p in zip(records, paths):
            if digest(p.read_bytes()) != row["sha256"]:
                raise ValueError(f"Input changed at {p}")
        graphs = sorted(p.name for p in d.glob(f"da2_{w}_*") if p.is_dir())
        if f"da2_{w}_e6" not in graphs or any(not (d / g / "done").is_file() for g in graphs):
            raise ValueError(f"Missing or incomplete inference in {d}")
        scores[w] = {}
        for clip in dict.fromkeys(row["clip"] for row in records):
            rgba, models = load_clip(d, w, TIERS[w], clip, records, paths, graphs)
            scores[w][clip] = run_clip(cpu, gpu, rgba, models, ablate)
            print(w, clip, "OK", flush=True)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--width", type=int, choices=TIERS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gles", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cpu = compile_replay(Path(tmp), diagnostics=True)
        gpu, renderer = compile_gles(Path(tmp)) if args.gles else (None, None)
        scores = score(args.work, [args.width] if args.width else TIERS, cpu, gpu, args.ablate)
        save(args.output, dict(renderer=renderer, scores=scores))
