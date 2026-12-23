"""Analytic six-stage diagnostics for the E4 518 depth and stereo pipeline."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from da2_contour import manifest, sbs
from da2_contour_eval import load
from da2_contour_review import label
from da2_history_review import movie
from da2_layers import metadata
W, H = 1920, 1080
PW, PH = 518, 294
CW, CH = 352, 198
SCALE = 2
TW, TH = CW * SCALE, CH * SCALE
M, GAP, RGAP = 30, 36, 18
LABEL_H, HEADER = 58, 86
WIDTH = 2 * M + 2 * TW + GAP
HEIGHT = HEADER + 3 * (LABEL_H + TH + RGAP) + M
BG, OFF, DIM, TEAL = (13, 21, 34), (236, 242, 248), (176, 194, 213), (96, 220, 196)
U = np.arange(W, dtype='f')
SX, SY = np.arange(4, W, 8), np.arange(4, H, 8)
SCRIPTS = ("da2_depth_review.py", "da2_contour.py", "da2_layers.py", "da2_contour_eval.py",
           "da2_contour_review.py", "da2_history_review.py", "da2_history.py", "da2_sbs.py", "da2_qnn.py")

def crop_spec(crops, key):
    if not isinstance(crops, dict) or not isinstance(crops.get(key), dict):
        raise ValueError(f"Missing crop specification for {key}")
    it = crops[key]
    name = it.get("label")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid label for {key}")
    x, y, eye = int(it["x"]), int(it["y"]), int(it["eye"])
    if eye not in (0, 1):
        raise ValueError(f"Invalid crop eye for {key}")
    d = it.get("detail")
    if not isinstance(d, (list, tuple)) or len(d) != 4:
        raise ValueError(f"Invalid detail specification for {key}")
    detail = [int(v) for v in d]
    if detail[1] not in (0, 1):
        raise ValueError(f"Invalid detail eye for {key}")
    return dict(label=name, x=x, y=y, eye=eye, detail=detail)

def bounds(cx, cy):
    x0 = int(np.clip(int(cx) - CW // 2, 0, W - CW))
    y0 = int(np.clip(int(cy) - CH // 2, 0, H - CH))
    return x0, y0, x0 + CW, y0 + CH

def invert(code, ys, xs):
    ys, xs = np.asarray(ys, dtype=int), np.asarray(xs, dtype='f')
    out = []
    for eye in (0, 1):
        rows = np.empty((len(ys), len(xs)), 'f')
        sl = slice(eye * W, (eye + 1) * W)
        for k, y in enumerate(ys):
            c = code[y, sl].astype('f')
            s = np.maximum.accumulate(U + (c / 65535. - .5) * 192.)
            rows[k] = np.interp(xs, s, U, left=U[0], right=U[-1])
        out.append(rows)
    return out[0] - out[1]

def colorize(arr, lo, hi):
    span = hi - lo
    t = np.full(arr.shape, .5, 'f') if span <= 1e-9 else (arr.astype('f') - lo) / span
    g = (np.clip(t, 0, 1) * 255. + .5).astype('u1')
    return cv.applyColorMap(g, cv.COLORMAP_CIVIDIS)[..., ::-1].copy()

def compose(key, spec, index, b, imgs, raw_rng, disp_rng, detail_eye=None):
    x0, y0, x1, y1 = b
    frame = np.full((HEIGHT, WIDTH, 3), BG, 'u1')
    label(frame, f"{key.upper()}  /  source frame {index:03d}", M, 36, .66, OFF)
    e = lambda v: "L" if v == 0 else "R"
    sub = (f"E4 518 pipeline  /  crop x {x0}-{x1}, y {y0}-{y1}  /  "
           f"{CW}x{CH} at 2x  /  eyes L + R  /  preset eye {e(spec['eye'])}")
    if detail_eye is not None:
        sub += f"  /  detail eye {e(detail_eye)}"
    label(frame, sub, M, 64, .46, DIM)
    titles = ("Original RGB", "Raw QNN E4 inverse depth", "Pre-limit / after player filtering",
              "Final L-R disparity (px)", "Left eye final RGB", "Right eye final RGB")
    subs = ("source RGB, unmasked, same source crop",
            f"raw 518  /  near = bright (cividis)  /  fixed p1-p99 {raw_rng[0]:.4g}..{raw_rng[1]:.4g}",
            "player pre-limit surface  /  near = bright (cividis)  /  fixed [0, 1]",
            f"inverted code at source coords  /  near = bright  /  fixed {disp_rng[0]:+.2f}..{disp_rng[1]:+.2f} px",
            "L  /  final player RGB at the same source crop",
            "R  /  final player RGB at the same source crop")
    for j, (title, subtitle, im) in enumerate(zip(titles, subs, imgs)):
        r, c = divmod(j, 2)
        x, y = M + c * (TW + GAP), HEADER + r * (LABEL_H + TH + RGAP)
        label(frame, title, x, y + 21, .62, TEAL)
        label(frame, subtitle, x, y + 45, .43, DIM)
        frame[y + LABEL_H:y + LABEL_H + TH, x:x + TW] = cv.resize(im, (TW, TH), interpolation=cv.INTER_NEAREST)
    label(frame, "Analytic visualisation of existing captures  /  depth panels show shape only  /  near = bright  /  L = left eye, R = right eye",
          M, HEIGHT - 20, .42, DIM)
    return frame

def stages(rgb, raw_full, pre_full, code, pixels, b, rr, dr):
    x0, y0, x1, y1 = b
    disp = invert(code, np.arange(y0, y1), np.arange(x0, x1, dtype='f'))
    return [rgb[y0:y1, x0:x1], colorize(raw_full[y0:y1, x0:x1], rr[0], rr[1]),
            colorize(pre_full[y0:y1, x0:x1], 0., 1.), colorize(disp, dr[0], dr[1]),
            pixels[y0:y1, x0:x1], pixels[y0:y1, W + x0:W + x1]]

def export(infer_dir, base_dir, out, key, spec, crops_path):
    meta = manifest(infer_dir, 518)
    n = len(meta["frames"])
    bmeta = metadata(base_dir, {"start": meta["start"], "count": n})
    if (meta["context"] != bmeta["context"] or meta["start"] != bmeta["start"]
            or meta["fps"] != bmeta["fps"] or len(bmeta["frames"]) != n
            or meta.get("model") != bmeta.get("model")):
        raise ValueError(f"Unpaired E4 518 manifests for {key}")
    for a, b in zip(meta["frames"], bmeta["frames"], strict=True):
        if (a["index"] != b["index"] or a["source"] != b["source"]
                or a["input"] != b["input"] or a["depth"] != b["depth"]):
            raise ValueError(f"Unpaired inference frame {a['index']} for {key}")
    detail = spec["detail"]
    indices = [row["index"] for row in meta["frames"]]
    if detail[0] not in indices:
        raise ValueError(f"Missing detail frame {detail[0]} for {key}")
    vb = db = bounds(detail[2], detail[3])
    out.mkdir(parents=True, exist_ok=True)
    movie_path, png_path = out / f"{key}-stages.mp4", out / f"{key}-stages.png"
    raw_rng = disp_rng = still_sha = detail_bounds = None
    frame_hashes, seen = [], 0
    source = sbs.frames(Path(meta["video"]), meta["start"], n)
    with movie(movie_path, (WIDTH, HEIGHT), 5, n) as write:
        for i, (rgb, rate) in enumerate(source):
            a, b = meta["frames"][i], bmeta["frames"][i]
            if (rate != meta["fps"] or rgb.shape != (H, W, 3) or rgb.dtype != np.uint8
                    or sbs.sha(rgb) != a["source"]):
                raise ValueError(f"Source mismatch at {key} frame {i}")
            raw_input = (infer_dir / f"{i:05}.raw").read_bytes()
            if len(raw_input) != 3 * PW * PH:
                raise ValueError(f"Invalid input size at {key} frame {i}")
            small = np.frombuffer(raw_input, 'u1').reshape(PH, PW, 3)
            if sbs.sha(small) != a["input"]:
                raise ValueError(f"Input hash mismatch at {key} frame {i}")
            raw_depth = (infer_dir / f"qnn/Result_{i}/depth_map.raw").read_bytes()
            if len(raw_depth) != 4 * PW * PH:
                raise ValueError(f"Invalid depth size at {key} frame {i}")
            raw = np.frombuffer(raw_depth, '<f4').reshape(PH, PW)
            if not np.isfinite(raw).all() or sbs.sha(raw) != a["depth"]:
                raise ValueError(f"Depth mismatch at {key} frame {i}")
            pixels, code, before = load(base_dir / f"{i:03}.npz", b)
            if (pixels.shape != (H, 2 * W, 3) or pixels.dtype != np.uint8
                    or code.shape != (H, 2 * W) or code.dtype != np.uint16
                    or before.shape != (PH, PW) or before.dtype != np.float32
                    or not np.isfinite(before).all()):
                raise ValueError(f"Invalid replay arrays at {key} frame {i}")
            if i == 0:
                raw_rng = tuple(map(float, np.percentile(raw, (1, 99))))
                disp_rng = tuple(map(float, np.percentile(invert(code, SY, SX), (1, 99))))
                if not all(np.isfinite(raw_rng + disp_rng)):
                    raise ValueError("Nonfinite display limits")
            raw_full = cv.resize(raw, (W, H), interpolation=cv.INTER_LINEAR)
            pre_full = cv.resize(before, (W, H), interpolation=cv.INTER_LINEAR)
            imgs = stages(rgb, raw_full, pre_full, code, pixels, vb, raw_rng, disp_rng)
            idx = int(a["index"])
            write(compose(key, spec, idx, vb, imgs, raw_rng, disp_rng))
            if idx == detail[0]:
                dimgs = stages(rgb, raw_full, pre_full, code, pixels, db, raw_rng, disp_rng)
                png = compose(key, spec, idx, db, dimgs, raw_rng, disp_rng, detail[1])
                if not cv.imwrite(str(png_path), png[:, :, ::-1]):
                    raise IOError(f"Failed to write {png_path}")
                back = cv.imread(str(png_path), cv.IMREAD_UNCHANGED)
                if back is None or back.shape != png.shape or not np.array_equal(back, png[:, :, ::-1]):
                    raise ValueError(f"PNG did not round-trip losslessly: {png_path}")
                still_sha, detail_bounds = sbs.sha(png), db
            actual = [sbs.sha(x) for x in (rgb, small, raw, pixels, code, before)]
            expected = [a["source"], a["input"], a["depth"], b["rgb"], b["code"], b["before"]]
            if actual != expected:
                raise ValueError(f"Mutated inputs at {key} frame {i}")
            frame_hashes.append(dict(index=idx, source=actual[0], input=actual[1], depth=actual[2],
                                     pixels=actual[3], code=actual[4], before=actual[5]))
            seen += 1
    if seen != n or len(frame_hashes) != n:
        raise ValueError(f"Expected {n} frames for {key}, got {seen}")
    if still_sha is None or detail_bounds is None:
        raise ValueError(f"Missing detail frame {detail[0]} for {key}")
    root = Path(__file__).resolve().parent
    scripts = {name: sbs.sha((root / name).read_bytes()) for name in SCRIPTS}
    inputs = {"frames.json": sbs.sha((infer_dir / "frames.json").read_bytes()),
              "replay.json": sbs.sha((base_dir / "replay.json").read_bytes()),
              crops_path.name: sbs.sha(crops_path.read_bytes())}
    info = {
        "key": key, "label": spec["label"],
        "preset": {"x": spec["x"], "y": spec["y"], "eye": spec["eye"]},
        "detail": {"frame_index": detail[0], "eye": detail[1], "x": detail[2], "y": detail[3]},
        "crop": {"center": [detail[2], detail[3]], "bounds": list(vb), "size": [CW, CH], "scale": SCALE},
        "detail_crop": {"center": [detail[2], detail[3]], "bounds": list(detail_bounds),
                        "size": [CW, CH], "scale": SCALE},
        "limits": {"raw": list(raw_rng), "raw_percentiles": [1, 99], "raw_frame_index": meta["start"],
                   "pre": [0.0, 1.0], "disparity": list(disp_rng), "disparity_percentiles": [1, 99],
                   "disparity_sample": {"x_stride": 8, "y_stride": 8,
                                        "count": int(len(SX) * len(SY)), "frame_index": meta["start"]}},
        "source_frames": indices, "files": {"movie": movie_path.name, "still": png_path.name},
        "hashes": {"scripts": scripts, "inputs": inputs, "context": meta["context"],
                   "model": meta.get("model"), "stereo": bmeta.get("stereo"),
                   "probe": bmeta.get("probe"), "frames": frame_hashes, "still_pixels": still_sha,
                   "movie_file": sbs.sha(movie_path.read_bytes()), "still_file": sbs.sha(png_path.read_bytes())},
    }
    (out / f"{key}-review.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(key, n, "frames verified", flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("infer", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("crops", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    args = p.parse_args()
    cv.setNumThreads(2)
    crops = json.loads(args.crops.read_text(encoding="utf-8"))
    for key in args.keys:
        export(args.infer / key, args.base / key / "518", args.out, key,
               crop_spec(crops, key), args.crops)

if __name__ == "__main__":
    main()
