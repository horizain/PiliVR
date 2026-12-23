"""Paired evaluation of P6 on P4/P5 geometry derived from 518 captures."""
import argparse
from collections import Counter, deque
import csv
import json
import math
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file, load
from da2_history import H, W, Source, edges, project, rgb_samples, sbs
from da2_history_eval import Score, compare, samples
from da2_layers import metadata
from da2_p3_artifacts import flags
from da2_p3_eval import automated, color_edges

NAMES = ("518", "p4", "clean", "p6")
REQUIRED = ("rgb_width", "rgb_jump", "edge_disparity", "visible_mae",
            "static_delta", "trail_pct", "stretch_px", "stripe_rate",
            "stripe_run", "texture_mae", "width_mae", "false_color_pct")
RADIUS = 32
SCRIPT = Path(__file__).resolve()


def _sha(array):
    return sbs.sha(np.ascontiguousarray(array))


def check_image(image):
    if (not isinstance(image, np.ndarray) or image.shape != (H, 2 * W, 3)
            or image.dtype != np.uint8):
        raise ValueError("Unexpected renderer image")


def check_stats(stats):
    if not isinstance(stats, dict):
        raise ValueError("Expected flat numeric renderer statistics")
    out = {}
    for key, value in stats.items():
        if (not isinstance(key, str) or isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, float, np.integer, np.floating))):
            raise ValueError("Expected flat numeric renderer statistics")
        value = int(value) if isinstance(value, (int, np.integer)) else float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite renderer statistic")
        out[key] = value
    return out


def _manifest(base, key):
    root = base / key / "518"
    data = json.loads((root / "replay.json").read_text())
    frames = data.get("frames")
    start = data.get("start")
    if (not isinstance(start, int) or isinstance(start, bool) or start < 0
            or not isinstance(frames, list) or not frames):
        raise ValueError("Invalid 518 replay")
    m = metadata(root, dict(start=start, count=len(frames)))
    fps = m.get("fps")
    if (not isinstance(fps, (int, float)) or isinstance(fps, bool)
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError("Invalid replay fps")
    return m


def _read_frame(base, m, index, rgb, rate):
    row = m["frames"][index]
    if (rate != m["fps"] or _sha(rgb) != row["source"]
            or row["index"] != m["start"] + index):
        raise ValueError("Unpaired or unordered source frame")
    orig, code, pre = load(base / f"{index:03}.npz", row)
    return row, orig, code, pre


def _snapshot(now, code, e, orig, p4, clean, donors, past):
    arrays = {"orig": orig, "p4": p4, "clean": clean, "code": code,
              "now.rgb": now.rgb, "now.gray": now.gray, "now.depth": now.depth}
    for k, v in e.items():
        if isinstance(v, np.ndarray):
            arrays["e." + k] = v
    for k in ("row", "col", "age"):
        arrays["donor." + k] = donors[k]
    for j, src in enumerate(past):
        arrays[f"past{j}.rgb"] = src.rgb
        arrays[f"past{j}.gray"] = src.gray
        arrays[f"past{j}.depth"] = src.depth
    return {k: _sha(v) for k, v in arrays.items()}


def _add_width_mae(score, now, code, views, e):
    sel = e["y"] % 6 == 0
    x, y, s = e["x"][sel], e["y"][sel], e["s"][sel]
    if not len(x):
        score.add("width_mae", np.empty((len(NAMES), 0), 'f'), np.empty(0, bool))
        return
    zero = np.broadcast_to(np.uint16(32768), (H, 2 * W))
    tiled = np.concatenate((now.rgb, now.rgb), axis=1)
    source_good, source_width, _ = color_edges(now, zero, (tiled,), x, y, s)
    arm_good, arm_width, _ = color_edges(now, code, views, x, y, s)
    score.add("width_mae", np.abs(arm_width - source_width), source_good & arm_good)


def _add_texture(score, now, code, views, e):
    x, y, s, eye = (e[k] for k in ("x", "y", "s", "eye"))
    if not len(x):
        empty = np.empty((len(NAMES), 0), 'f')
        mask = np.empty(0, bool)
        score.add("texture_mae", empty, mask)
        score.add("false_color_pct", empty, mask)
        return
    ref = x - s * 52
    far = s * (project(code, ref, y, eye) - ref)
    stable = np.abs(now.depth[y, ref] - e["far"]) < .055
    u = x[:, None] - s[:, None] * np.arange(6, 25)
    yy = np.broadcast_to(y[:, None], u.shape)
    q = u + s[:, None] * np.rint(far[:, None]).astype(int) + eye[:, None] * W
    src = q - eye[:, None] * W - s[:, None] * far[:, None]
    truth = rgb_samples(now.rgb, src.ravel(), yy.ravel()).reshape(u.shape + (3,))
    shown = samples(views, yy, q)
    err = np.abs(shown - truth).mean(-1)
    limit = e["far"] + .30 * (e["near"] - e["far"])
    visible = stable[:, None] & (now.depth[yy, u] < limit[:, None])
    patch = now.rgb[yy[:, :, None],
                    u[:, :, None] + np.arange(-3, 4)].astype('f')
    textured = visible & (np.ptp(patch, axis=2).max(-1) >= 14)
    score.add("texture_mae", err, textured)
    score.add("false_color_pct", 100. * (err > 16), textured)


def _run_mask(sy, sx, flagged):
    run = np.zeros(len(flagged), bool)
    idx = np.flatnonzero(flagged)
    if len(idx) >= 3:
        keys = sy[idx].astype(np.int64) * (2 * W) + sx[idx]
        splits = np.flatnonzero(np.diff(keys) != 1) + 1
        starts = np.r_[0, splits]
        lengths = np.r_[splits, len(idx)] - starts
        ok = lengths >= 3
        if ok.any():
            run[idx[np.repeat(ok, lengths)]] = True
    return run


def _add_stripes(score, views, code, e):
    bands = []
    for eye in (0, 1):
        q = np.rint(project(code, e["x"], e["y"], eye)).astype(int)
        bands.append((e["y"] * 2 * W + eye * W + q)[:, None] +
                     np.arange(-RADIUS, RADIUS + 1))
    pos = np.unique(np.vstack(bands))
    pos = pos[(pos >= 0) & (pos < H * 2 * W)]
    sy, sx = np.divmod(pos, 2 * W)
    inside = (sy > 0) & (sy < H - 1) & (sx > 0) & (sx < 2 * W - 1)
    sy, sx = sy[inside], sx[inside]
    vertical, runs = [], []
    for view in views:
        _, flag = flags(view, sy, sx)
        vertical.append(flag)
        runs.append(_run_mask(sy, sx, flag))
    vertical, runs = np.stack(vertical), np.stack(runs)
    score.add("stripe_rate", 1000. * vertical, None)
    score.add("stripe_run", 1000. * runs, None)
    return {name: dict(stripe_n=len(sx),
                       stripe_vertical_px=int(vertical[j].sum()),
                       stripe_run_px=int(runs[j].sum()))
            for j, name in enumerate(NAMES)}


def evaluate(base, out, key):
    from da2_p4 import Renderer as P4Renderer
    from da2_p5 import Renderer as P5Renderer
    from da2_p6 import Renderer as P6Renderer

    base, out = Path(base), Path(out)
    m = _manifest(base, key)
    count = len(m["frames"])
    cache, reports = out / "cache" / key, out / "reports" / key
    if cache.exists() or reports.exists():
        raise FileExistsError("Output already exists")
    cache.mkdir(parents=True, exist_ok=False)
    p4_renderer, p5_renderer, p6_renderer = P4Renderer(), P5Renderer(), P6Renderer()
    scores, stats_sum, records = Score(NAMES), {}, []
    history, prev = deque(maxlen=6), None
    inputs = sbs.frames(m["video"], m["start"], count)
    queue, loaded = deque(), 0

    def load_item(j):
        rgb, rate = next(inputs)
        row, orig, code, pre = _read_frame(base / key / "518", m, j, rgb, rate)
        return dict(index=j, row=row, now=Source.make(rgb, pre),
                    orig=orig, code=code)

    for _ in range(min(4, count)):
        queue.append(load_item(loaded))
        loaded += 1
    for i in range(count):
        item = queue.popleft()
        if item["index"] != i or loaded > count:
            raise ValueError("Unordered stream")
        r, orig, code, now = item["row"], item["orig"], item["code"], item["now"]
        cut = bool(r["cut"])
        if cut:
            history.clear()
            prev = None
        future = []
        for nxt in queue:
            if nxt["row"]["cut"]:
                break
            future.append(nxt["now"])
        e = edges(now, code)
        past4 = list(history)[:4]
        _, _, p4, trace, p4_stats = p4_renderer.render(
            now, code, e, orig, past4, future, cut)
        check_image(p4)
        p4_stats = check_stats(p4_stats)
        donors = {"row": trace["row"], "col": trace["col"], "age": trace["age"]}
        clean, _, _, p5_stats = p5_renderer.render(
            now, code, e, p4, donors, past4, cut)
        check_image(clean)
        p5_stats = check_stats(p5_stats)
        drow, dcol = trace["row"], trace["col"]
        if len(drow) and not np.array_equal(clean[drow, dcol], p4[drow, dcol]):
            raise ValueError("P5 clean changed a P4 donor site")
        snapshot = _snapshot(now, code, e, orig, p4, clean, donors, past4)
        result, mask, p6_stats = p6_renderer.render(
            now, code, e, orig, p4, clean, donors, past4, cut)
        if _snapshot(now, code, e, orig, p4, clean, donors, past4) != snapshot:
            raise ValueError("P6 renderer mutated inputs")
        check_image(result)
        if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
                or mask.dtype != np.uint8 or np.any(mask > 1)):
            raise ValueError("Unexpected P6 mask")
        if not np.array_equal(mask, np.any(result != clean, axis=2).astype('u1')):
            raise ValueError("P6 mask does not exactly mark changes from clean")
        p6_stats = check_stats(p6_stats)
        for stat in ("changed", "protected_donors"):
            if stat not in p6_stats:
                raise ValueError(f"Missing P6 statistic {stat}")
            if not isinstance(p6_stats[stat], int) or p6_stats[stat] < 0:
                raise ValueError(f"Invalid P6 statistic {stat}")
        if p6_stats["changed"] != int(mask.sum()):
            raise ValueError("P6 changed count does not match mask")
        if len(drow) and not np.array_equal(result[drow, dcol], p4[drow, dcol]):
            raise ValueError("P6 changed a P4 donor site")
        if (cut or len(e["x"]) == 0) and (
                not np.array_equal(result, clean) or np.any(mask)):
            raise ValueError("P6 must leave clean unchanged on cut or no edges")

        views = (orig, p4, clean, result)
        e_compare = dict(e)
        e_compare["age"] = np.zeros(len(e["x"]), 'u1')
        metrics = compare(now, code, views, e_compare, mask, history, prev, names=NAMES)
        automated(now, code, views, e,
                  None if prev is None else (history[0], prev[1], prev[0]), metrics)
        _add_width_mae(metrics, now, code, views, e)
        _add_texture(metrics, now, code, views, e)
        stripe_detail = _add_stripes(metrics, views, code, e)
        row_metrics = metrics.rows()
        detail = {}
        for stage, st in (("p4", p4_stats), ("p5", p5_stats), ("p6", p6_stats)):
            for k, v in st.items():
                field = f"{stage}_{k}"
                detail[field] = v
                stats_sum[field] = stats_sum.get(field, 0) + v
        counts_detail = {f"n_{k}": int(v) for k, v in metrics.count.items()}
        for metric in REQUIRED:
            counts_detail.setdefault(f"n_{metric}", 0)
        mask_sha, mask_px = _sha(mask), int(mask.sum())
        digests = [_sha(v) for v in views]
        for j, name in enumerate(NAMES):
            row = dict(index=r["index"], variant=name, source=r["source"],
                       input=r["input"], depth=r["depth"], rgb=digests[j],
                       mask=mask_sha, mask_px=mask_px, cut=cut,
                       **row_metrics[name], **counts_detail,
                       **stripe_detail[name], **detail)
            for metric in REQUIRED:
                row.setdefault(metric, None)
            records.append(row)
        np.savez(cache / f"{i:03}.npz", p4=p4, clean=clean, p6=result, mask=mask)
        scores.join(metrics)
        history.appendleft(now)
        prev = views, code, mask
        if loaded < count:
            queue.append(load_item(loaded))
            loaded += 1

    if loaded != count or queue:
        raise ValueError("Incomplete source stream")
    for metric in REQUIRED:
        scores.count.setdefault(metric, 0)
    results = scores.rows()
    for name in NAMES:
        for metric in REQUIRED:
            results[name].setdefault(metric, None)
    methods = {SCRIPT.name: sbs.sha(SCRIPT.read_bytes())}
    for name in ("da2_p6.py", "da2_history.py", "da2_history_eval.py",
                 "da2_p3_eval.py", "da2_p3_artifacts.py", "da2_p4.py",
                 "da2_p5.py", "da2_p5_source.py", "da2_contour_eval.py",
                 "da2_contour.py", "da2_layers.py", "da2_sbs.py"):
        path = SCRIPT.with_name(name)
        if path.exists():
            methods[name] = sbs.sha(path.read_bytes())
    module = sys.modules.get(P6Renderer.__module__)
    if module is not None and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve()
        methods[path.name] = sbs.sha(path.read_bytes())
    info = dict(start=int(m["start"]), frames=int(count), fps=m["fps"],
                context=m["context"], results=results,
                samples={k: int(v) for k, v in scores.count.items()},
                stats=stats_sum, scripts=methods, video=Path(m["video"]).name)
    reports.mkdir(parents=True, exist_ok=False)
    (reports / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n")
    csv_file(reports / "frames.csv", records)
    print(key, "verified", len(records), flush=True)


def frames(base, out, key):
    base, out = Path(base), Path(out)
    m = _manifest(base, key)
    refs = {}
    with (out / "reports" / key / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate reported frame")
            refs[pair] = row
    cache = out / "cache" / key
    seen = 0
    for i, (rgb, rate) in enumerate(sbs.frames(m["video"], m["start"], len(m["frames"]))):
        row = m["frames"][i]
        if rate != m["fps"] or _sha(rgb) != row["source"]:
            raise ValueError("Unpaired replay source")
        orig, _, _ = load(base / key / "518" / f"{i:03}.npz", row)
        with np.load(cache / f"{i:03}.npz") as data:
            p4, clean, p6, mask = data["p4"], data["clean"], data["p6"], data["mask"]
        check_image(p4)
        check_image(clean)
        check_image(p6)
        if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
                or mask.dtype != np.uint8 or np.any(mask > 1)
                or not np.array_equal(mask, np.any(p6 != clean, axis=2).astype('u1'))):
            raise ValueError("Cached mask mismatch")
        views = (orig, p4, clean, p6)
        digests = [_sha(v) for v in views]
        mask_sha = _sha(mask)
        for name, digest in zip(NAMES, digests, strict=True):
            ref = refs.get((row["index"], name))
            if (ref is None or ref.get("source") != row["source"]
                    or ref.get("input") != row["input"]
                    or ref.get("depth") != row["depth"]
                    or ref.get("rgb") != digest or ref.get("mask") != mask_sha
                    or ("mask_px" in ref and int(ref["mask_px"]) != int(mask.sum()))):
                raise ValueError("Cached replay mismatch")
        seen += 1
        yield i, row, views, mask
    if seen != len(m["frames"]) or len(refs) != seen * len(NAMES):
        raise ValueError("Incomplete replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for clip_key in args.keys:
        evaluate(args.base, args.out, clip_key)
