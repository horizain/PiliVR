"""Export centered-limiter review clips, stills, full SBS videos and an offline Chinese index."""
import argparse
from contextlib import ExitStack
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile

import cv2 as cv
import numpy as np

import da2_contour_eval as ev
from da2_contour_review import label, movie
import da2_sbs as sbs

W, H = 1920, 1080
FULL = (2 * W, H)
WIDTH, HEIGHT = 1600, 820
M, GAP = 30, 20
CW, CH = 500, 280
SW, SH = CW // 2, CH // 2
HEADER, LABEL_H, ROW_GAP = 108, 30, 16
BG, TEXT, DIM, TEAL = (13, 21, 34), (236, 242, 248), (167, 188, 208), (96, 220, 196)
SIDES = ("LEFT", "RIGHT")
KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def review_labels(shoulder, balanced):
    if shoulder and balanced:
        raise ValueError("Choose either shoulder or balanced")
    if shoulder:
        variant, limiter, limiter_zh = (
            "shoulder", "smooth shoulder", "平滑合并曲线")
    elif balanced:
        variant, limiter, limiter_zh = (
            "balanced", "balanced curve", "中点保持曲线")
    else:
        variant, limiter, limiter_zh = (
            "centered", "centered limiter", "居中限幅")
    return dict(
        variant=variant,
        limiter=limiter,
        limiter_zh=limiter_zh,
        columns=("E4 518", limiter, "abs RGB delta x4"),
        footer=f"PiliVR  /  E4 518  /  {limiter}  /  abs RGB delta x4 shows pixel changes",
        title=f"PiliVR · 518 {limiter_zh}逐帧检查",
        heading=f"518 {limiter_zh}逐帧检查",
    )


def key_name(key):
    if not isinstance(key, str) or not KEY_RE.fullmatch(key):
        raise ValueError(f"Unsafe key name: {key!r}")
    return key


def crop_spec(crops, key):
    if not isinstance(crops, dict) or not isinstance(crops.get(key), dict):
        raise ValueError(f"Missing crop specification for {key}")
    item = crops[key]
    title = item.get("label")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Invalid label for {key}")
    d = item.get("detail")
    if (not isinstance(d, list) or len(d) != 4
            or any(type(v) is not int for v in d)):
        raise ValueError(f"Invalid detail specification for {key}")
    frame, eye, x, y = d
    if eye not in (0, 1):
        raise ValueError(f"Invalid detail eye for {key}")
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError(f"Invalid detail coordinates for {key}")
    return dict(label=title.strip(), frame=frame, eye=eye, x=x, y=y)


def bounds(x, y):
    x0 = int(np.clip(x - SW // 2, 0, W - SW))
    y0 = int(np.clip(y - SH // 2, 0, H - SH))
    return x0, y0, x0 + SW, y0 + SH


def manifest(root, key):
    path = root / key / "518" / "replay.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(meta, dict) or meta.get("variant") != "518"
            or meta.get("width") != 518
            or meta.get("context") != sbs.E4_HASHES[518]):
        raise ValueError(f"Expected an E4 518 replay cache: {path}")
    frames = meta.get("frames")
    start, fps = meta.get("start"), meta.get("fps")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Empty replay cache: {path}")
    if type(start) is not int or start < 0:
        raise ValueError(f"Invalid start frame in {path}")
    if (isinstance(fps, bool) or not isinstance(fps, (int, float))
            or not math.isfinite(fps) or not 0 < fps <= 240):
        raise ValueError(f"Invalid source fps in {path}")
    if not isinstance(meta.get("video"), str) or not meta["video"]:
        raise ValueError(f"Missing source video in {path}")
    for i, row in enumerate(frames):
        if not isinstance(row, dict) or row.get("index") != start + i:
            raise ValueError(f"Nonconsecutive replay frame {i} in {path}")
    return meta


def finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def validate_pair(a, b, key):
    if (len(a["frames"]) != len(b["frames"]) or a["start"] != b["start"]
            or a["fps"] != b["fps"]):
        raise ValueError(f"Unpaired replay manifests for {key}")
    for i, (ra, rb) in enumerate(zip(a["frames"], b["frames"], strict=True)):
        if any(ra.get(k) != rb.get(k) for k in ("index", "source", "input", "depth")):
            raise ValueError(f"Different source input on {key} frame {i}")
        if any(not isinstance(ra.get(k), str) for k in ("source", "input", "depth")):
            raise ValueError(f"Missing source hash on {key} frame {i}")
        if type(ra.get("cut")) is not bool or ra.get("cut") != rb.get("cut"):
            raise ValueError(f"Unpaired cut flag on {key} frame {i}")
        for k in ("shift", "conv"):
            x, y = ra.get(k), rb.get(k)
            if not finite_number(x) or not finite_number(y) or float(x) != float(y):
                raise ValueError(f"Unpaired {k} on {key} frame {i}")
    return len(a["frames"])


def check_source(meta, key):
    path = Path(meta["video"])
    count = len(meta["frames"])
    seen = 0
    for rgb, rate in sbs.frames(path, meta["start"], count):
        row = meta["frames"][seen]
        if (abs(rate - meta["fps"]) > 1e-6 or rgb.shape != (H, W, 3)
                or rgb.dtype != np.uint8 or sbs.sha(rgb) != row["source"]):
            raise ValueError(f"Source input mismatch on {key} frame {seen}")
        seen += 1
    if seen != count:
        raise ValueError(f"Expected {count} source frames for {key}, got {seen}")


def validate_sources(a, b, key):
    check_source(a, key)
    if Path(a["video"]).resolve() != Path(b["video"]).resolve():
        check_source(b, key)


def arrays(data, key, i):
    pixels, code, before = data
    if (pixels.shape != (H, 2 * W, 3) or pixels.dtype != np.uint8
            or code.shape != (H, 2 * W) or code.dtype != np.uint16
            or before.shape != (sbs.TIERS[518], 518) or before.dtype != np.float32
            or not np.isfinite(before).all()):
        raise ValueError(f"Invalid replay arrays for {key} frame {i}")
    return pixels


def tiles(image, rectangle):
    x0, y0, x1, y1 = rectangle
    rows = []
    for eye in (0, 1):
        left = eye * W + x0
        base = image[0][y0:y1, left:left + SW]
        cand = image[1][y0:y1, left:left + SW]
        delta = np.abs(base.astype("i2") - cand.astype("i2")) * 4
        delta = np.minimum(delta, 255).astype("u1")
        rows.append([cv.resize(p, (CW, CH), interpolation=cv.INTER_NEAREST)
                     for p in (base, cand, delta)])
    return rows


def compose(key, index, rectangle, views, subtitle, labels=None):
    if labels is None:
        labels = review_labels(False, False)
    x0, y0, x1, y1 = rectangle
    image = np.full((HEIGHT, WIDTH, 3), BG, "u1")
    label(image, f"{key.upper()}  /  source frame {index:03d}", M, 38, .68, TEXT)
    label(image, f"crop x {x0}-{x1}, y {y0}-{y1}  /  2x nearest  /  {subtitle}",
          M, 66, .44, DIM)
    for j, title in enumerate(labels["columns"]):
        label(image, title, M + j * (CW + GAP), 94, .58, TEAL if j else TEXT)
    for eye, side in enumerate(SIDES):
        top = HEADER + eye * (LABEL_H + CH + ROW_GAP)
        label(image, side, M, top + 21, .62, TEAL)
        for j in range(3):
            x = M + j * (CW + GAP)
            image[top + LABEL_H:top + LABEL_H + CH, x:x + CW] = views[eye][j]
    label(image, labels["footer"], M, HEIGHT - 22, .42, DIM)
    return image


def write_png(path, image):
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".png")
    os.close(fd)
    tmp = Path(name)
    try:
        if not cv.imwrite(str(tmp), image[:, :, ::-1]):
            raise OSError(f"Failed to write {path}")
        back = cv.imread(str(tmp), cv.IMREAD_UNCHANGED)
        if back is None or back.shape != image.shape or not np.array_equal(back, image[:, :, ::-1]):
            raise ValueError(f"PNG did not round-trip losslessly: {path}")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def export(base, cand, out, key, spec, labels=None):
    if labels is None:
        labels = review_labels(False, False)
    a = manifest(base, key)
    b = manifest(cand, key)
    slope = b.get("slope", {})
    if not isinstance(slope, dict):
        raise ValueError(f"Invalid slope metadata for {key}")
    actual = slope.get("variant", "centered")
    if actual != labels["variant"]:
        raise ValueError(
            f"Expected {labels['variant']} candidate for {key}, got {actual}")
    n = validate_pair(a, b, key)
    if not any(row["index"] == spec["frame"] for row in a["frames"]):
        raise ValueError(f"Missing detail frame {spec['frame']} for {key}")
    validate_sources(a, b, key)
    rectangle = bounds(spec["x"], spec["y"])
    out.mkdir(parents=True, exist_ok=True)
    slow_path = out / f"{key}-slow.mp4"
    original_path = out / f"{key}-original-sbs.mp4"
    candidate_path = out / f"{key}-candidate-sbs.mp4"
    detail_path = out / f"{key}-detail.png"
    still = None
    with ExitStack() as stack:
        def encode(path, size, fps):
            return stack.enter_context(movie(path, size, fps, n))

        slow = encode(slow_path, (WIDTH, HEIGHT), 5)
        full = (encode(original_path, FULL, a["fps"]),
                encode(candidate_path, FULL, b["fps"]))
        for i in range(n):
            ra, rb = a["frames"][i], b["frames"][i]
            pa = arrays(ev.load(base / key / "518" / f"{i:03}.npz", ra), key, i)
            pb = arrays(ev.load(cand / key / "518" / f"{i:03}.npz", rb), key, i)
            full[0](pa)
            full[1](pb)
            views = tiles((pa, pb), rectangle)
            idx = ra["index"]
            slow(compose(key, idx, rectangle, views, "5 fps", labels))
            if idx == spec["frame"]:
                still = compose(key, idx, rectangle, views, "detail", labels)
    if still is None:
        raise ValueError(f"Missing detail frame {spec['frame']} for {key}")
    write_png(detail_path, still)
    files = (slow_path, original_path, candidate_path, detail_path)
    if any(not path.is_file() for path in files):
        raise ValueError(f"Incomplete output for {key}")
    print(key, n, "frames verified", flush=True)
    return dict(key=key, label=spec["label"], start=a["start"], count=n,
                fps=float(a["fps"]), detail_frame=spec["frame"],
                bounds=rectangle,
                files=dict(slow=slow_path.name, original=original_path.name,
                           candidate=candidate_path.name, detail=detail_path.name))


def index_html(out, items, labels=None):
    if labels is None:
        labels = review_labels(False, False)
    cards = []
    for item in items:
        key = item["key"]
        title = html.escape(item["label"])
        files = item["files"]
        x0, y0, x1, y1 = item["bounds"]
        end = item["start"] + item["count"] - 1
        fps = f"{item['fps']:g}"
        cards.append(f"""<section class="clip" id="{key}">
<div class="clip-head"><h2>{title}</h2><span class="meta">{key} · 源帧 {item['start']:03d}–{end:03d} · {item['count']} 帧</span></div>
<p class="lead">上排 LEFT，下排 RIGHT。三列依次为 E4 518、{labels['limiter_zh']}（{labels['limiter']}）与绝对 RGB 差值 ×4；两行使用同一固定裁切 x {x0}–{x1}, y {y0}–{y1}，2× 最近邻放大。</p>
<figure><img src="{files['detail']}" alt="{title} 源帧 {item['detail_frame']:03d} 双眼局部对比" loading="lazy" decoding="async"><figcaption>细节静帧 · 源帧 {item['detail_frame']:03d} · 双眼局部放大 2 倍</figcaption></figure>
<video controls muted loop playsinline preload="none" poster="{files['detail']}"><source src="{files['slow']}" type="video/mp4">浏览器无法解码此视频，请直接打开下方 MP4。</video>
<nav class="links" aria-label="下载与全幅视频"><a href="{files['slow']}">慢放对照 · 5 fps</a><a href="{files['original']}">原始全幅 SBS · 3840×1080 · {fps} fps</a><a href="{files['candidate']}">候选全幅 SBS · 3840×1080 · {fps} fps</a></nav>
</section>""")
    page = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{labels['title']}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b1118;color:#e8f0f8;font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1320px;margin:0 auto;padding:40px 24px 64px}}
header{{margin-bottom:28px}}
small{{color:#7fe3cd;font-weight:650;letter-spacing:.08em}}
h1{{font-size:clamp(26px,3.4vw,42px);line-height:1.25;margin:8px 0 10px;font-weight:680}}
.sub{{color:#a9bacb;margin:0}}
.clip{{background:#111b26;border:1px solid #223242;border-radius:16px;padding:24px;margin:22px 0}}
.clip-head{{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px 18px;margin-bottom:6px}}
h2{{font-size:clamp(20px,2.4vw,28px);margin:0}}
.meta{{color:#7fe3cd;font-size:14px;font-weight:600}}
.lead{{color:#b8c8d8;margin:6px 0 16px}}
figure{{margin:0 0 16px}}
img,video{{display:block;width:100%;height:auto;border-radius:10px;background:#070b10}}
figcaption{{color:#8fa5ba;font-size:13px;padding-top:8px}}
video{{margin-bottom:14px;outline:1px solid #223242}}
.links{{display:flex;flex-wrap:wrap;gap:10px 20px}}
a{{color:#83e6cf;text-decoration:none;border-bottom:1px solid #2a625a}}
a:hover{{color:#c5fff3;border-color:#83e6cf}}
.note{{margin-top:28px;padding:14px 18px;border-left:3px solid #7fe3cd;background:#111b26;color:#b8c8d8;border-radius:0 8px 8px 0}}
</style>
<main>
<header><small>PiliVR / DA2 E4 518</small><h1>{labels['heading']}</h1><p class="sub">慢放对照、细节静帧与全幅 SBS 原始 / 候选视频，全部使用相对链接，无需联网或脚本。</p></header>
{''.join(cards)}
<p class="note">说明：绝对 RGB 差值面板为 |原始 − 候选| × 4，亮起表示画面发生了变化，并不表示误差大小。</p>
</main>
</html>
"""
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("cand", type=Path)
    p.add_argument("crops", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    curve = p.add_mutually_exclusive_group()
    curve.add_argument("--shoulder", action="store_true",
                       help="label the candidate as smooth shoulder instead of centered limiter")
    curve.add_argument("--balanced", action="store_true",
                       help="label the candidate as balanced curve instead of centered limiter")
    args = p.parse_args()
    labels = review_labels(args.shoulder, args.balanced)
    cv.setNumThreads(2)
    crops = json.loads(args.crops.read_text(encoding="utf-8"))
    keys = [key_name(key) for key in args.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate key names")
    specs = {key: crop_spec(crops, key) for key in keys}
    args.out.mkdir(parents=True, exist_ok=True)
    items = [export(args.base, args.cand, args.out, key, specs[key], labels)
             for key in keys]
    index_html(args.out, items, labels)


if __name__ == "__main__":
    main()
