"""Compare Stage A x86 HTP model libraries on native RGB, before temporal filtering.

Run prepare once, then run for each model directory and use score to compare.
Example: python da2_eval.py prepare /tmp/holdout /data/PiliVR_DA2_Opt --holdout /data/y4m
         python da2_eval.py run /tmp/holdout /tmp/build/da2_448_mp
         python da2_eval.py score /tmp/holdout
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import cv2
import numpy as np
import onnxruntime as ort

from da2_qnn import TIERS, INPUT, check_context, save

CACHE = Path(__file__).resolve().parent / ".cache"
CLIPS = ("dark_static", "motion")


# Fixed byte ranges from the Xiph test-video collection. Use the first
# 34,215,001 bytes of each Y4M; see also bench/prepare.py for the dev clips.
HOLDOUT = {
    "station2_1080p25": "583632c662a6e4e910b20558ab2c4a4eff401876968e7f3ea3df35ef749b3f28",
    "blue_sky_1080p25": "c856215918f386b9b832799ae766590ee9f966bad0410fe624e81a688b85e6e2",
    "crowd_run_1080p50": "b66d7eca5d1ed45e7efcce99c489416b371aa60a3a54f5799fc3e3a1fa8cf348",
    "park_joy_1080p50": "08779273f44a9cc234f18e5a0fdb8d6e0bc475e63eadfd782b338587aef4d075",
}


def read_video(name, start, count, source=CACHE):
    stream = cv2.VideoCapture(str(source / (name + ".y4m")))
    try:
        if not stream.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Cannot seek to {start} in {name}")
        for i in range(count):
            ok, bgr = stream.read()
            if not ok:
                raise ValueError(f"Missing {name} frame {start+i}")
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        stream.release()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def holdout_clips(source, w, h, count):
    """Source-disjoint from development clips. Sample motion at 25 Hz."""
    def video(name, stride):
        frames = read_video(name, 1, 1 + (count - 1) * stride, source)
        return [cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
                for i, x in enumerate(frames) if i % stride == 0]

    rng = np.random.default_rng(41609)
    still = video("station2_1080p25", 1)[0]
    # Perturbations include chroma noise and a one-DN exposure step.
    dark = np.rint(still.astype("f") * .20)
    noisy = [np.clip(dark + rng.integers(-1, 2, dark.shape) + (i % 2),
                     0, 255).astype("u1") for i in range(count)]
    subtitles = video("blue_sky_1080p25", 1)
    for i, frame in enumerate(subtitles):
        if 0 < i < count - 1:
            for color, stroke in [(0, 4), (239, 1)]:
                cv2.putText(frame, "Station  04", (w//3, h*9//10),
                            cv2.FONT_HERSHEY_SIMPLEX, w/760,
                            (color,) * 3, stroke, cv2.LINE_AA)
    return {"station_dark": noisy, "crowd_run": video("crowd_run_1080p50", 2),
            "park_joy": video("park_joy_1080p50", 2), "sky_text": subtitles}


def development_clips(w, h, count):
    def scale(x):
        return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    still, = read_video("pedestrian_area", 65, 1)
    rng = np.random.default_rng(1701)
    dark = scale(still).astype(np.float32) * 0.25
    return {CLIPS[0]: [np.clip(np.rint(dark) + rng.integers(-1, 2, dark.shape),
                               0, 255).astype('u1') for _ in range(count)],
            CLIPS[1]: [scale(x) for x in read_video("rush_hour", 67, count)]}


def prepare(work, root, count, source=None):
    if source:
        if not 3 <= count <= 5:
            raise ValueError("Use 3 to 5 frames with the fixed holdout ranges")
        for name, expected in HOLDOUT.items():
            if digest((source / (name + ".y4m")).read_bytes()) != expected:
                raise ValueError(f"Unexpected source bytes for {name}")
    elif not 2 <= count <= 30:
        raise ValueError("Use 2 to 30 frames per development clip")
    work.mkdir(parents=True, exist_ok=False)
    if source:
        save(work / "sources.json", HOLDOUT)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    for w, h in TIERS.items():
        folder = work / str(w)
        folder.mkdir()
        tag = f"{w}x{h}"
        model = root / "onnx" / f"da2_vits_{tag}_fused_fp32.onnx"
        fp = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        calibration = {digest(p.read_bytes()) for p in
                       (root / "calib_data" / f"raw_u8_{tag}").glob("*.raw")}
        if not calibration:
            raise ValueError("Missing calibration data")
        clips = (holdout_clips(source, w, h, count) if source
                 else development_clips(w, h, count))
        files, records = [], []
        for clip, frames in clips.items():
            for idx, rgb in enumerate(frames):
                chw = rgb.transpose(2, 0, 1)
                if digest(chw.tobytes()) in calibration:
                    raise ValueError("Found exact calibration frame overlap")
                path = folder / f"{clip}_{idx:03d}.raw"
                rgb.tofile(path)
                files.append(str(path))
                pred, = fp.run(None, {INPUT: chw[None].astype(np.float32)})
                pred.astype('<f4').tofile(path.with_suffix('.ref'))
                records.append(dict(clip=clip, frame=idx, sha256=digest(rgb.tobytes())))
        save(folder / "frames.json", records)
        (folder / "inputs.txt").write_text("\n".join(files) + "\n")
        print(tag, len(files), "frames, no exact calibration duplicates", flush=True)


def run(work, directory):
    graph = directory.name
    width = int(graph.split('_')[1])
    check_context(directory / 'context.json', graph, width, TIERS[width])
    dest = work / str(width) / graph
    dest.mkdir(exist_ok=False)
    backend = Path(os.environ["QNN_SDK_ROOT"]) / "lib/x86_64-linux-clang/libQnnHtp.so"
    cmd = ["qnn-net-run", "--backend", str(backend), "--model",
           f"libs/x86_64-linux-clang/lib{graph}.so", "--config_file", "backend.json",
           "--input_list", str(dest.parent / "inputs.txt"), "--use_native_input_files",
           "--output_dir", str(dest)]
    (dest / "command.sh").write_text("cd " + shlex.quote(str(directory)) +
                                     "\n" + shlex.join(cmd) + "\n")
    with (dest / "run.log").open("w") as log:
        subprocess.run(cmd, cwd=directory, check=True, stdout=log, stderr=subprocess.STDOUT)
    (dest / "done").touch()


def normalized(depth, luminance):
    """Reproduce video.h's 512-bin range tracker before motion/temporal filters."""
    history = False
    out = []
    for raw, lum in zip(depth, luminance):
        lo, hi = raw.min(), raw.max()
        sample = lum.ravel()[::16]
        if hi - lo < 1e-6 or np.ptp((sample * 255).astype(int)) < 6:
            out.append(np.full_like(raw, 0.5))
            history = False
            continue
        scale = np.float32(511) / (hi-lo)
        bins = np.clip(((raw-lo)*scale).astype(np.int32), 0, 511)
        cdf = np.bincount(bins.ravel(), minlength=512).cumsum()
        bounds = np.searchsorted(cdf, [raw.size * p // 100 for p in (3, 97)])
        target = lo + bounds.astype(np.float32)/scale
        if history and np.mean(np.abs(sample-previous) > .14) <= .3:
            limits = .9 * limits + .1 * target
        else:
            limits = target
        previous, history = sample, True
        span = limits[1]-limits[0]
        inv = 1/span if span > 1e-5 else scale/max(1, bounds[1]-bounds[0])
        out.append(np.clip((raw-limits[0])*inv, 0, 1))
    return np.stack(out)


def edge_strength(x):
    dx = cv2.Sobel(x, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(x, cv2.CV_32F, 0, 1)
    return cv2.magnitude(dx, dy)


def metrics(y, ref, lum):
    estimates = normalized(y, lum)
    expected = normalized(ref, lum)
    static = np.ptp(ref, axis=(1, 2)) == 0
    if static.any():
        raise ValueError("Flat FP32 reference, undefined correlation")
    corr = [float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if np.ptp(a) else None
            for a, b in zip(y, ref)]
    delta = np.diff(estimates, axis=0)
    ref_delta = np.diff(expected, axis=0)
    edges = np.stack([edge_strength(x) for x in expected])
    pred_edges = np.stack([edge_strength(x) for x in estimates])
    strong = edges >= np.percentile(edges, 95, axis=(1, 2), keepdims=True)
    def mae(x):
        return float(np.abs(x).mean())
    return dict(corr=float(np.mean(corr)) if None not in corr else None, frame_corr=corr,
                raw_mae=mae(y-ref), normalized_mae=mae(estimates-expected),
                change=mae(delta), fp32_change=mae(ref_delta),
                change_error=mae(delta-ref_delta),
                edge_error=float(np.abs(pred_edges-edges)[strong].sum() /
                                 max(edges[strong].sum(), 1e-8)),
                flat_frames=int(np.sum(np.ptp(y, axis=(1, 2)) == 0)))


def score(work):
    result = {}
    for w, h in TIERS.items():
        folder = work / str(w)
        records = json.loads((folder / "frames.json").read_text())
        names = (folder / "inputs.txt").read_text().splitlines()
        if len(names) != len(records):
            raise ValueError("Manifest mismatch")
        rgb = []
        for name, row in zip(names, records):
            data = Path(name).read_bytes()
            if digest(data) != row['sha256']:
                raise ValueError(f"Changed input: {name}")
            rgb.append(np.frombuffer(data, 'u1').reshape(h, w, 3))
        lum = np.stack(rgb).astype('f') @ np.array([.2126, .7152, .0722], 'f') / 255
        def read(paths):
            frames = np.stack([np.fromfile(p, '<f4').reshape(h, w) for p in paths])
            if not np.isfinite(frames).all():
                raise ValueError("Non-finite model output")
            return frames
        refs = read(Path(name).with_suffix('.ref') for name in names)
        for graph in sorted(folder.glob(f"da2_{w}_*")):
            if not (graph / "done").exists():
                raise RuntimeError(f"Missing completed run in {graph}")
            pred = read(graph / f"Result_{i}/depth_map.raw" for i in range(len(names)))
            result[graph.name] = {}
            for clip in dict.fromkeys(r["clip"] for r in records):
                mask = np.array([r["clip"] == clip for r in records])
                result[graph.name][clip] = metrics(pred[mask], refs[mask], lum[mask])
    if not result:
        raise ValueError("No completed runs")
    save(work / "results.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("work", type=Path)
    prep.add_argument("root", type=Path)
    prep.add_argument("--count", type=int, default=4)
    prep.add_argument("--holdout", type=Path, help="Directory containing frozen Xiph Y4M ranges")
    bench = commands.add_parser("run")
    bench.add_argument("work", type=Path)
    bench.add_argument("directory", type=Path)
    commands.add_parser("score").add_argument("work", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work.resolve(), args.root.resolve(), args.count, args.holdout)
    elif args.action == "run":
        run(args.work.resolve(), args.directory.resolve())
    else:
        score(args.work.resolve())


if __name__ == "__main__":
    main()
