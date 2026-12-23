"""Export background-anchor review clips, stills, full SBS videos and an offline Chinese index."""
import argparse
from contextlib import ExitStack
import html
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import da2_contour_eval as ev
from da2_slope_review import (W, H, movie, label, key_name, crop_spec, manifest,
                              validate_pair, validate_sources, arrays, write_png)

CW, CH = 480, 288
SW, SH = CW // 2, CH // 2
FULL = (2 * W, H)
M, GAP, ROW_LABEL, ROW_GAP = 22, 14, 50, 14
HEADER, FOOTER = 92, 46
WIDTH = 2 * M + ROW_LABEL + 4 * CW + 3 * GAP
HEIGHT = HEADER + 2 * CH + ROW_GAP + FOOTER
COL_X = M + ROW_LABEL
BG, TEXT, DIM, TEAL = (13, 21, 34), (236, 242, 248), (167, 188, 208), (96, 220, 196)
POS, NEG = (255, 72, 32), (32, 168, 255)
TITLES = ("E4 518", "spatial anchor", "temporal anchor", "temporal - base px")
MOTION_TITLES = ("E4 518", "spatial anchor", "motion correction", "motion correction - base px")
CONTINUITY_TITLES = ("E4 518", "spatial anchor", "Continuity", "Continuity - base px")
SIDES = ("LEFT", "RIGHT")


def bounds(x, y):
    x0 = int(np.clip(x - SW // 2, 0, W - SW))
    y0 = int(np.clip(y - SH // 2, 0, H - SH))
    return x0, y0, x0 + SW, y0 + SH


def delta_px(base, cand):
    return (cand.astype("f") - base.astype("f")) * (192. / 65535.)


def heat(delta):
    v = np.clip(delta, -4., 4.).astype("f") / 4.
    out = np.zeros(delta.shape + (3,), "u1")
    pos, neg = v > 0, v < 0
    if pos.any():
        out[pos] = np.rint(np.asarray(POS, "f") * v[pos][:, None]).clip(0, 255).astype("u1")
    if neg.any():
        out[neg] = np.rint(np.asarray(NEG, "f") * (-v[neg])[:, None]).clip(0, 255).astype("u1")
    return out


def tiles(base, spatial, temporal, base_code, temporal_code, rect):
    x0, y0, x1, y1 = rect
    rows = []
    for eye in (0, 1):
        off = eye * W
        imgs = [cv.resize(px[y0:y1, off + x0:off + x1], (CW, CH),
                          interpolation=cv.INTER_NEAREST)
                for px in (base, spatial, temporal)]
        d = delta_px(base_code[y0:y1, off + x0:off + x1],
                     temporal_code[y0:y1, off + x0:off + x1])
        imgs.append(cv.resize(heat(d), (CW, CH), interpolation=cv.INTER_NEAREST))
        rows.append(imgs)
    return rows


def compose(key, index, rect, rows, subtitle, mode="position"):
    x0, y0, x1, y1 = rect
    image = np.full((HEIGHT, WIDTH, 3), BG, "u1")
    label(image, f"{key.upper()}  /  source frame {index:03d}  /  {subtitle}",
          M, 30, .78, TEXT)
    temporal = {"motion": "motion correction",
                "continuity": "Continuity"}.get(mode, "temporal")
    label(image, f"crop x {x0}-{x1}, y {y0}-{y1}  /  2x nearest  /  "
                 f"same original crop both eyes  /  {temporal} - base inverse sample px",
          M, 54, .50, DIM)
    titles = {"motion": MOTION_TITLES, "continuity": CONTINUITY_TITLES}.get(mode, TITLES)
    for j, title in enumerate(titles):
        label(image, title, COL_X + j * (CW + GAP), 80, .58, TEAL if j else TEXT)
    for eye, side in enumerate(SIDES):
        top = HEADER + eye * (CH + ROW_GAP)
        label(image, side, M, top + CH // 2 + 5, .58, TEAL)
        for j in range(4):
            x = COL_X + j * (CW + GAP)
            image[top:top + CH, x:x + CW] = rows[eye][j]
    note = (f"heat = {temporal} - base inverse sample horizontal shift  /  clamp +/-4 px  /  "
            "0 black  /  warm positive  /  cool negative")
    label(image, note, M, HEIGHT - 14, .42, DIM)
    bar = np.repeat(heat(np.linspace(-4., 4., 160, dtype="f")[None, :]), 8, axis=0)
    bx, by = WIDTH - M - 160, HEIGHT - 38
    image[by:by + 8, bx:bx + 160] = bar
    label(image, "-4 px", bx, HEIGHT - 14, .42, DIM)
    label(image, "0", bx + 78, HEIGHT - 14, .42, DIM)
    label(image, "+4 px", bx + 128, HEIGHT - 14, .42, DIM)
    return image


def check_background(base, cand, name, key):
    bk, ck = set(base) - {"frames"}, set(cand) - {"frames"}
    if bk - ck:
        raise ValueError(f"{key}: candidate metadata missing {sorted(bk - ck)}")
    extra = ck - bk
    if extra - {"background"}:
        raise ValueError(f"{key}: unexpected candidate metadata {sorted(extra - {'background'})}")
    for field in bk:
        if base[field] != cand[field]:
            raise ValueError(f"{key}: mismatched metadata {field}")
    bg = cand.get("background")
    if not isinstance(bg, dict) or bg.get("variant") != name:
        raise ValueError(f"{key}: expected {name} background metadata")
    if not any(field != "variant" and bg[field] not in (None, "", {}, []) for field in bg):
        raise ValueError(f"{key}: missing background provenance")


def export(base, out, dest, key, spec, mode="position"):
    a = manifest(base, key)
    b = manifest(out / "spatial", key)
    c = manifest(out / "temporal", key)
    check_background(a, b, "spatial", key)
    check_background(a, c, "temporal", key)
    n = validate_pair(a, b, key)
    if validate_pair(a, c, key) != n or len(a["frames"]) != n:
        raise ValueError(f"Unpaired background manifests for {key}")
    if (Path(a["video"]).resolve() != Path(b["video"]).resolve()
            or Path(a["video"]).resolve() != Path(c["video"]).resolve()):
        raise ValueError(f"Different source video for {key}")
    for i, (ra, rb, rc) in enumerate(zip(a["frames"], b["frames"], c["frames"], strict=True)):
        if not (isinstance(ra.get("before"), str)
                and ra["before"] == rb.get("before") == rc.get("before")):
            raise ValueError(f"Unpaired pre-limit surface on {key} frame {i}")
        for row in (rb, rc):
            if any(not isinstance(row.get(k), str) or not row[k]
                   for k in ("rgb", "code", "before")):
                raise ValueError(f"Missing candidate hash on {key} frame {i}")
    validate_sources(a, b, key)
    indices = [row["index"] for row in a["frames"]]
    if spec["frame"] not in indices:
        raise ValueError(f"Missing detail frame {spec['frame']} for {key}")
    detail_i = indices.index(spec["frame"])
    rect = bounds(spec["x"], spec["y"])
    dest.mkdir(parents=True, exist_ok=True)
    slow_path = dest / f"{key}-slow.mp4"
    original_path = dest / f"{key}-original-sbs.mp4"
    temporal_path = dest / f"{key}-temporal-sbs.mp4"
    detail_image = fallback_image = best_image = None
    active = None
    best = (-1, -1)
    first_counts = None
    first_index = None
    cmp = dict(changed_frames=0, max_frame_changed=0, max_channel_diff=0,
               diff_sum=0, elements=0)
    with ExitStack() as stack:
        slow = stack.enter_context(movie(slow_path, (WIDTH, HEIGHT), 5, n))
        original = stack.enter_context(movie(original_path, FULL, a["fps"], n))
        temporal = stack.enter_context(movie(temporal_path, FULL, c["fps"], n))
        for i in range(n):
            ra, rb, rc = a["frames"][i], b["frames"][i], c["frames"][i]
            bp, bc, bb = ev.load(base / key / "518" / f"{i:03}.npz", ra)
            sp, sc, sb = ev.load(out / "spatial" / key / "518" / f"{i:03}.npz", rb)
            tp, tc, tb = ev.load(out / "temporal" / key / "518" / f"{i:03}.npz", rc)
            arrays((bp, bc, bb), key, i)
            arrays((sp, sc, sb), key, i)
            arrays((tp, tc, tb), key, i)
            if not (np.array_equal(bb, sb) and np.array_equal(bb, tb)):
                raise ValueError(f"Different pre-limit surface on {key} frame {i}")
            x0, y0, x1, y1 = rect
            spatial_crop = temporal_crop = 0
            for eye in (0, 1):
                off = eye * W
                spatial_crop += int(np.count_nonzero(
                    bc[y0:y1, off + x0:off + x1] != sc[y0:y1, off + x0:off + x1]))
                temporal_crop += int(np.count_nonzero(
                    bc[y0:y1, off + x0:off + x1] != tc[y0:y1, off + x0:off + x1]))
            spatial_full = int(np.count_nonzero(bc != sc))
            temporal_full = int(np.count_nonzero(bc != tc))
            diff = cv.absdiff(bp, tp)
            nchanged = int(np.count_nonzero(np.any(diff != 0, axis=2)))
            if nchanged:
                cmp["changed_frames"] += 1
            cmp["max_frame_changed"] = max(cmp["max_frame_changed"], nchanged)
            cmp["max_channel_diff"] = max(cmp["max_channel_diff"], int(diff.max()))
            cmp["diff_sum"] += int(diff.sum(dtype=np.int64))
            cmp["elements"] += diff.size
            rows = tiles(bp, sp, tp, bc, tc, rect)
            idx = int(ra["index"])
            slow(compose(key, idx, rect, rows, "5 fps", mode))
            original(bp)
            temporal(tp)
            if i == 0:
                first_index = idx
                first_counts = dict(temporal_crop=temporal_crop, spatial_crop=spatial_crop,
                                    temporal_full=temporal_full, spatial_full=spatial_full)
                fallback_image = compose(key, idx, rect, rows,
                                         "active fallback / no temporal change in crop", mode)
            if i == detail_i:
                detail_image = compose(key, idx, rect, rows, "detail", mode)
            if temporal_crop > 0 and (temporal_crop, spatial_crop) > best:
                best = (temporal_crop, spatial_crop)
                active = dict(frame=idx, temporal_crop=temporal_crop, spatial_crop=spatial_crop,
                              temporal_full=temporal_full, spatial_full=spatial_full,
                              fallback=False)
                best_image = compose(
                    key, idx, rect, rows,
                    f"active / temporal {temporal_crop} px, spatial {spatial_crop} px in crop",
                    mode)
    if detail_image is None:
        raise ValueError(f"Missing detail frame {spec['frame']} for {key}")
    if active is None:
        if fallback_image is None or first_counts is None:
            raise ValueError(f"No frames for {key}")
        active = dict(frame=first_index, fallback=True, **first_counts)
        active_image = fallback_image
    else:
        active_image = best_image
    write_png(dest / f"{key}-detail.png", detail_image)
    write_png(dest / f"{key}-active.png", active_image)
    files = (slow_path, original_path, temporal_path,
             dest / f"{key}-detail.png", dest / f"{key}-active.png")
    if any(not path.is_file() for path in files):
        raise ValueError(f"Incomplete output for {key}")
    mean_abs = cmp["diff_sum"] / cmp["elements"] if cmp["elements"] else 0.0
    info = dict(key=key, label=spec["label"], start=int(a["start"]), count=n,
                fps=float(a["fps"]), detail_frame=spec["frame"], detail_eye=spec["eye"],
                bounds=rect, active=active,
                compare=dict(changed_frames=cmp["changed_frames"],
                             max_frame_changed=cmp["max_frame_changed"],
                             max_channel_diff=cmp["max_channel_diff"],
                             mean_abs_diff=round(mean_abs, 6)),
                files=dict(slow=slow_path.name, detail=f"{key}-detail.png",
                           active=f"{key}-active.png", original=original_path.name,
                           temporal=temporal_path.name))
    print(key, n, "frames verified", active, flush=True)
    return info


def index_html(out, items, mode="position"):
    temporal = {"motion": "运动纠偏", "continuity": "连续性纠偏"}.get(mode, "跨帧稳定版")
    cards = []
    for item in items:
        key = item["key"]
        title = html.escape(item["label"])
        files = item["files"]
        x0, y0, x1, y1 = item["bounds"]
        end = item["start"] + item["count"] - 1
        fps = f"{item['fps']:g}"
        act = item["active"]
        cmp = item["compare"]
        if act["fallback"]:
            act_text = f"固定裁切内没有{temporal}修正像素，回退到源帧 {act['frame']:03d}"
        else:
            act_text = (f"固定裁切内{temporal}修正像素 {act['temporal_crop']}，"
                        f"单帧校正版修正像素 {act['spatial_crop']}，选取源帧 {act['frame']:03d}")
        cmp_text = (f"编码前逐帧比较原始与{temporal}全幅画面，差异帧 {cmp['changed_frames']}/{item['count']}，"
                    f"单帧最大变化像素 {cmp['max_frame_changed']}，最大通道差 {cmp['max_channel_diff']}，"
                    f"平均绝对差 {cmp['mean_abs_diff']:.6f}")
        cards.append(f"""<section class="clip" id="{key}">
<div class="clip-head"><h2>{title}</h2><span class="meta">{key} · 源帧 {item['start']:03d}–{end:03d} · {item['count']} 帧 · {fps} fps</span></div>
<p class="lead">上排 LEFT，下排 RIGHT。四列依次为 E4 518、单帧校正版、{temporal}与{temporal}相对原版的逆采样横向变化。两行使用同一原始裁切 x {x0}–{x1}，y {y0}–{y1}，2 倍整数最近邻放大。热图截断到正负 4 像素，零为黑色，暖色为正，冷色为负。</p>
<p class="lead">{act_text}。{cmp_text}。</p>
<figure><img src="{files['detail']}" alt="{title} 固定细节帧 源帧 {item['detail_frame']:03d}" loading="lazy" decoding="async"><figcaption>固定细节帧 · 源帧 {item['detail_frame']:03d} · 双眼固定裁切 2× 最近邻</figcaption></figure>
<figure><img src="{files['active']}" alt="{title} 活动帧 源帧 {act['frame']:03d}" loading="lazy" decoding="async"><figcaption>活动帧 · {act_text}</figcaption></figure>
<video controls muted loop playsinline preload="none" poster="{files['detail']}"><source src="{files['slow']}" type="video/mp4">浏览器无法解码此视频，请直接打开下方链接。</video>
<h3>原始全幅 SBS · 3840×1080 · {fps} fps</h3>
<video controls muted loop playsinline preload="none" poster="{files['detail']}"><source src="{files['original']}" type="video/mp4">浏览器无法解码此视频，请直接打开下方链接。</video>
<h3>{temporal}全幅 SBS · 3840×1080 · {fps} fps</h3>
<video controls muted loop playsinline preload="none" poster="{files['detail']}"><source src="{files['temporal']}" type="video/mp4">浏览器无法解码此视频，请直接打开下方链接。</video>
<nav class="links" aria-label="文件链接"><a href="{files['slow']}">慢放对照 · 5 fps</a><a href="{files['detail']}">固定细节帧 PNG</a><a href="{files['active']}">活动帧 PNG</a><a href="{files['original']}">原始全幅 SBS MP4</a><a href="{files['temporal']}">{temporal}全幅 SBS MP4</a></nav>
</section>""")
    if mode == "continuity":
        limits = ("单帧校正版与连续性纠偏都只改写逆采样映射，画面仍由原始帧采样得到，不会生成新的纹理内容。"
                  "连续性纠偏依赖历史状态，输出颜色始终取自当前帧；"
                  "重置、首帧、切镜或缺少可用支持时返回原始映射，不回退到单帧校正版；"
                  "历史保存用于匹配的灰度与深度，从不采样历史 RGB 用于输出。"
                  "单帧校正版不使用历史，只在当前帧内修正映射。"
                  "热图只比较连续性纠偏与原始映射，不显示单帧校正版的映射变化。"
                  "固定裁切只覆盖局部区域，活动帧按裁切内修正像素数选取，不代表整体质量排序。"
                  "全幅视频经过有损编码，编码前比较结果已单独列出。")
    elif mode == "motion":
        limits = ("单帧校正版与运动纠偏都只改写逆采样映射，画面仍由原始帧采样得到，不会生成新的纹理内容。"
                  "运动纠偏依赖历史状态，运动时使用保持的先前映射作为运动先验，输出颜色始终取自当前帧；"
                  "重置、首帧、切镜或缺少可用支持时返回原始映射，不回退到单帧校正版；"
                  "历史保存用于匹配的灰度与深度，从不采样历史 RGB 用于输出。"
                  "单帧校正版不使用历史，只在当前帧内修正映射。"
                  "热图只比较运动纠偏与原始映射，不显示单帧校正版的映射变化。"
                  "固定裁切只覆盖局部区域，活动帧按裁切内修正像素数选取，不代表整体质量排序。"
                  "全幅视频经过有损编码，编码前比较结果已单独列出。")
    else:
        limits = ("单帧校正版与跨帧稳定版都只改写逆采样映射，画面仍由原始帧采样得到，不会生成新的纹理内容。"
                  "跨帧稳定版依赖历史状态，首帧、切镜或缺少可用历史时回退到单帧校正版；"
                  "历史保存用于匹配的灰度与深度，输出颜色始终取自当前帧，从不采样历史 RGB。"
                  "单帧校正版不使用历史，只在当前帧内修正映射。"
                  "热图只比较跨帧稳定版与原始映射，不显示单帧校正版的映射变化。"
                  "固定裁切只覆盖局部区域，活动帧按裁切内修正像素数选取，不代表整体质量排序。"
                  "全幅视频经过有损编码，编码前比较结果已单独列出。")
    page = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiliVR · E4 518 背景锚点逐帧检查</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b1118;color:#e8f0f8;font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1680px;margin:0 auto;padding:40px 24px 64px}}
header{{margin-bottom:28px}}
small{{color:#7fe3cd;font-weight:650;letter-spacing:.08em}}
h1{{font-size:clamp(26px,3.4vw,42px);line-height:1.25;margin:8px 0 10px;font-weight:680}}
h2{{font-size:clamp(20px,2.4vw,28px);margin:0}}
h3{{font-size:15px;color:#a9bacb;margin:18px 0 8px;font-weight:600}}
.sub{{color:#a9bacb;margin:0}}
.clip{{background:#111b26;border:1px solid #223242;border-radius:16px;padding:24px;margin:22px 0}}
.clip-head{{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px 18px;margin-bottom:6px}}
.meta{{color:#7fe3cd;font-size:14px;font-weight:600}}
.lead{{color:#b8c8d8;margin:6px 0 12px}}
figure{{margin:0 0 16px}}
img,video{{display:block;width:100%;height:auto;border-radius:10px;background:#070b10}}
figcaption{{color:#8fa5ba;font-size:13px;padding-top:8px}}
video{{margin-bottom:14px;outline:1px solid #223242}}
.links{{display:flex;flex-wrap:wrap;gap:10px 20px}}
a{{color:#83e6cf;text-decoration:none;border-bottom:1px solid #2a625a}}
a:hover{{color:#c5fff3;border-color:#83e6cf}}
.note{{margin-top:28px;padding:14px 18px;border-left:3px solid #7fe3cd;background:#111b26;color:#b8c8d8;border-radius:0 8px 8px 0}}
.note h2{{font-size:20px;margin-bottom:6px}}
</style>
<main>
<header><small>PiliVR / DA2 E4 518</small><h1>518 背景锚点逐帧检查</h1><p class="sub">慢放对照、固定裁切细节、活动帧以及原始与{temporal}全幅 SBS 视频，全部使用相对链接，无需联网或脚本。</p></header>
{''.join(cards)}
<section class="note"><h2>证据说明</h2><p>热图计算方式为{temporal}逆采样映射减原始逆采样映射，再换算为横向像素，截断到正负 4 像素。零值显示黑色，正值显示暖色，负值显示冷色。固定裁切对左右眼使用同一原始坐标，放大使用 2 倍整数最近邻。活动帧按固定裁切内{temporal}与原始映射不同的像素数选取，并列时比较单帧校正版计数并保留较早帧。编码前比较数据来自写入编码器之前的全幅 RGB 数组。</p></section>
<section class="note"><h2>候选局限</h2><p>{limits}</p></section>
</main>
</html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")


def temporal_mode(out, key):
    meta = manifest(out / "temporal", key)
    bg = meta.get("background")
    if bg is None:
        return "position"
    if not isinstance(bg, dict):
        raise ValueError(f"{key}: invalid temporal background metadata")
    prov = bg.get("provenance")
    if prov is None:
        return "position"
    if not isinstance(prov, dict):
        raise ValueError(f"{key}: invalid temporal background provenance")
    method = prov.get("method", "position")
    if method not in ("position", "motion", "continuity"):
        raise ValueError(f"{key}: unknown temporal background method {method!r}")
    return method


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("crops", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("keys", nargs="+")
    args = p.parse_args()
    cv.setNumThreads(2)
    crops = json.loads(args.crops.read_text(encoding="utf-8"))
    keys = [key_name(key) for key in args.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate key names")
    specs = {key: crop_spec(crops, key) for key in keys}
    modes = {key: temporal_mode(args.out, key) for key in keys}
    if len(set(modes.values())) > 1:
        raise ValueError("Mixed temporal background methods across keys")
    mode = modes[keys[0]]
    args.dest.mkdir(parents=True, exist_ok=True)
    items = [export(args.base, args.out, args.dest, key, specs[key], mode) for key in keys]
    index_html(args.dest, items, mode)


if __name__ == "__main__":
    main()
