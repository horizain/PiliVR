"""Preset-region verification of P6 horizontal stroke runs against E4 518 and clean."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_review import label
from da2_history import H, W
from da2_history_review import CH, CW
from da2_p6_eval import NAMES, frames

DW, DH = 180, 110
SCRIPT = "bench/da2_p6_roi.py"
TITLES = ("E4 518", "P4", "Clean", "P6")
CSV_FIELDS = ("frame", "eye", "variant", "detail", "raw", "supported", "extra",
              "steps", "removed", "added", "changed", "delta", "raw_rate",
              "supported_rate", "extra_rate", "steps_rate", "removed_rate",
              "added_rate", "changed_rate")


def detect(image):
    """Vertical-neighbour spike flags inside bounds, kept only in runs of >=3."""
    a = image.astype("i2")
    up, c, down = a[:-2], a[1:-1], a[2:]
    odd = (np.abs(up - down).sum(-1) < 24) & (np.abs(2 * c - up - down).sum(-1) > 96)
    spikes = np.zeros(image.shape[:2], "u1")
    spikes[1:-1] = odd
    runs = cv.morphologyEx(spikes, cv.MORPH_OPEN, np.ones((1, 3), "u1"),
                           borderType=cv.BORDER_CONSTANT, borderValue=0)
    return runs.astype(bool)


def near(mask):
    return cv.dilate(mask.astype("u1"), np.ones((3, 5), "u1"),
                     borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def eye_crop(image, x, y, eye):
    q = eye * W + x
    return image[y - CH // 2:y + CH // 2, q - CW // 2:q + CW // 2]


def rates(area, frames):
    denom = area * frames

    def rate(n):
        return round(n * 1e6 / denom, 4) if denom else 0.0
    return rate


def steps(views, reference):
    def vertical(image):
        a = image.astype("i2")
        return np.abs(a[1:] - a[:-1]).mean(-1)
    base = vertical(views[reference])
    out = {}
    for k in NAMES:
        if k == reference:
            out[k] = 0
            continue
        flags = ((base <= 8) & (vertical(views[k]) >= 24)).astype("u1")
        runs = cv.morphologyEx(flags, cv.MORPH_OPEN, np.ones((1, 3), "u1"),
                               borderType=cv.BORDER_CONSTANT, borderValue=0)
        out[k] = int(runs.sum())
    return out


def measure(views, area, frame_count):
    raw = {k: detect(views[k]) for k in NAMES}
    reference = near(raw["518"])
    extra = {k: raw[k] & ~reference for k in NAMES}
    p6_near = near(raw["p6"])
    clean_near = near(raw["clean"])
    removed = extra["clean"] & ~p6_near
    added = extra["p6"] & ~clean_near
    step_counts = steps(views, "518")
    rate = rates(area, frame_count)
    variants, deltas, changed_n = {}, {}, {}
    for k in NAMES:
        diff = np.abs(views[k].astype("i2") - views["clean"].astype("i2"))
        changed = diff.max(-1) > 0
        n_changed = int(changed.sum())
        changed_n[k] = n_changed
        deltas[k] = float(diff[changed].mean()) if n_changed else 0.0
        counts = dict(raw=int(raw[k].sum()),
                      supported=int((raw[k] & reference).sum()),
                      extra=int(extra[k].sum()),
                      steps=step_counts[k])
        d = {}
        for name, value in counts.items():
            d[name] = value
            d[name + "_rate"] = rate(value)
        d["changed"] = n_changed
        d["changed_rate"] = rate(n_changed)
        d["delta"] = round(deltas[k], 6)
        variants[k] = d
    pair = {}
    for name, n in (("removed", int(removed.sum())), ("added", int(added.sum()))):
        pair[name] = n
        pair[name + "_rate"] = rate(n)
    return variants, pair, deltas, changed_n, raw


def add_counts(total, variants, pair):
    for k, d in variants.items():
        t = total["variants"].setdefault(k, {})
        for name in ("raw", "supported", "extra", "steps", "changed"):
            t[name] = t.get(name, 0) + d[name]
        t["delta_sum"] = t.get("delta_sum", 0.0) + d["delta"] * d["changed"]
    for name in ("removed", "added"):
        total["p6_clean"][name] = total["p6_clean"].get(name, 0) + pair[name]


def finalize(total, area, frame_count):
    rate = rates(area, frame_count)
    variants = {}
    for k, t in total["variants"].items():
        d = {name: int(t[name]) for name in
             ("raw", "supported", "extra", "steps", "changed")}
        for name in ("raw", "supported", "extra", "steps", "changed"):
            d[name + "_rate"] = rate(d[name])
        d["delta"] = round(t["delta_sum"] / d["changed"], 6) if d["changed"] else 0.0
        variants[k] = d
    pair = {}
    for name in ("removed", "added"):
        n = int(total["p6_clean"].get(name, 0))
        pair[name] = n
        pair[name + "_rate"] = rate(n)
    return dict(area=area, frames=frame_count, variants=variants, p6_clean=pair)


def add_rows(rows, frame, eye, detail, variants, pair):
    for name in NAMES:
        d = variants[name]
        p6 = name == "p6"
        rows.append(dict(
            frame=frame, eye=eye, variant=name, detail=detail,
            raw=d["raw"], supported=d["supported"], extra=d["extra"],
            steps=d["steps"], removed=pair["removed"] if p6 else 0,
            added=pair["added"] if p6 else 0,
            changed=d["changed"], delta=d["delta"],
            raw_rate=d["raw_rate"], supported_rate=d["supported_rate"],
            extra_rate=d["extra_rate"], steps_rate=d["steps_rate"],
            removed_rate=pair["removed_rate"] if p6 else 0.0,
            added_rate=pair["added_rate"] if p6 else 0.0,
            changed_rate=d["changed_rate"]))


def load_report(cfg, out, key):
    ref = cfg.get("report")
    if ref is None:
        path = out / "reports" / key / "summary.json"
        return json.loads(path.read_text()) if path.exists() else None
    if isinstance(ref, str):
        path = Path(ref)
        if not path.is_absolute():
            path = out / path
        return json.loads(path.read_text())
    return ref


def check_report(report, key, counts, detail, seen_detail):
    if report is None:
        return
    expected = report.get("frames", report.get("count"))
    if expected is not None:
        try:
            expected = len(expected) if isinstance(expected, list) else int(expected)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: invalid report frame count") from exc
        if expected != counts:
            raise ValueError(f"{key}: {counts} frames != report {expected}")
    rdetail = report.get("detail")
    if rdetail is not None:
        if isinstance(rdetail, dict):
            frame, eye = rdetail.get("frame"), rdetail.get("eye")
        elif isinstance(rdetail, (list, tuple)):
            frame = rdetail[0] if rdetail else None
            eye = rdetail[1] if len(rdetail) > 1 else None
        else:
            frame, eye = rdetail, None
        if detail is None or frame is None or int(frame) != detail[0] or (
                eye is not None and int(eye) != detail[1]):
            raise ValueError(f"{key}: detail preset does not match report")
        if not seen_detail:
            raise ValueError(f"{key}: detail frame {detail[0]} not seen")


def montage(path, key, detail, views, raw):
    frame, eye, x, y = detail
    pw, ph = DW * 2, DH * 2
    gap, margin, header = 10, 14, 44
    width = margin * 2 + len(NAMES) * pw + gap * (len(NAMES) - 1)
    row_h = 18 + ph
    height = header + row_h * 2 + gap + margin
    board = np.full((height, width, 3), (13, 21, 34), "u1")
    label(board, f"{key.upper()} ROI detail / frame {frame:03} / eye {eye} / "
                 f"{DW}x{DH} / 2x nearest", margin, 27, .58, (93, 225, 195))
    y0 = header
    for j, name in enumerate(NAMES):
        a = margin + j * (pw + gap)
        patch = views[name]
        highlighted = (patch.astype("f") * .35).astype("u1")
        highlighted[raw[name]] = (255, 70, 100)
        label(board, f"{TITLES[j]}  run px {int(raw[name].sum())}",
              a, y0 + 13, .5)
        board[y0 + 18:y0 + 18 + ph, a:a + pw] = cv.resize(
            patch, (pw, ph), interpolation=cv.INTER_NEAREST)
        y1 = y0 + row_h + gap
        label(board, "raw runs highlighted", a, y1 + 13, .5, (255, 160, 180))
        board[y1 + 18:y1 + 18 + ph, a:a + pw] = cv.resize(
            highlighted, (pw, ph), interpolation=cv.INTER_NEAREST)
    if not cv.imwrite(str(path), board[:, :, ::-1]):
        raise IOError(path)


def main(base, out, keys):
    crops = json.loads((out / "crops.json").read_text())
    for key in keys:
        cfg = crops[key]
        x, y, eye = int(cfg["x"]), int(cfg["y"]), int(cfg["eye"])
        if not (CW // 2 <= x <= W - CW // 2 and CH // 2 <= y <= H - CH // 2):
            raise ValueError(f"{key}: crop center out of bounds")
        detail = cfg.get("detail")
        if detail is not None:
            detail = [int(v) for v in detail]
            if len(detail) != 4 or detail[1] not in (0, 1):
                raise ValueError(f"{key}: invalid detail preset")
            _, de, dx, dy = detail
            if not (DW // 2 <= dx <= W - DW // 2 and DH // 2 <= dy <= H - DH // 2):
                raise ValueError(f"{key}: detail center out of bounds")
        rows = []
        total = dict(variants={}, p6_clean={})
        detail_total = dict(variants={}, p6_clean={})
        counts = 0
        seen_detail = False
        for i, r, views, mask in frames(base, out, key):
            index = r["index"]
            idx = {name: v for name, v in zip(NAMES, views)}
            for side in (0, 1):
                combined = {name: eye_crop(idx[name], x, y, side) for name in NAMES}
                variants, pair, deltas, changed_n, raw = measure(
                    combined, CW * CH, 1)
                add_counts(total, variants, pair)
                add_rows(rows, index, side, 0, variants, pair)
            if detail is not None and index == detail[0]:
                seen_detail = True
                _, de, dx, dy = detail
                q = de * W + dx
                sl = (slice(dy - DH // 2, dy + DH // 2),
                      slice(q - DW // 2, q + DW // 2))
                patch = {name: idx[name][sl] for name in NAMES}
                variants, pair, deltas, changed_n, raw = measure(patch, DW * DH, 1)
                add_counts(detail_total, variants, pair)
                add_rows(rows, index, de, 1, variants, pair)
                folder = out / "reports" / key
                folder.mkdir(parents=True, exist_ok=True)
                montage(folder / "roi_detail.png", key, detail, patch, raw)
            counts += 1
        if detail is not None and not seen_detail:
            raise ValueError(f"{key}: detail frame {detail[0]} not seen")
        check_report(load_report(cfg, out, key), key, counts, detail, seen_detail)
        folder = out / "reports" / key
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "roi.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        summary = dict(
            script=SCRIPT, script_sha256=digest,
            scripts={Path(SCRIPT).name: digest},
            key=key, label=cfg.get("label", key), frames=counts,
            crop=dict(x=x, y=y, eye=eye, width=CW, height=CH,
                      detail=detail, detail_width=DW, detail_height=DH),
            combined=finalize(total, 2 * CW * CH, counts),
            detail=finalize(detail_total, DW * DH, 1) if seen_detail else None)
        if seen_detail:
            summary["detail"].update(frame=detail[0], eye=detail[1],
                                     x=detail[2], y=detail[3])
        (folder / "roi.json").write_text(
            json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    a = p.parse_args()
    main(a.base, a.out, a.keys)
