"""Trace P4/P6 contour and unsupported-run maps through every render stage."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_history import H, W, Source, edges, sbs
from da2_history_review import CH, CW
from da2_p4 import Renderer as P4Renderer
from da2_p6_eval import NAMES, _manifest, _read_frame, _sha, check_image
from da2_p6_roi import DW, DH, detect, near

STAGES = ("spatial", "stable", "p4", "clean", "p6")
MODES = ("steps", "extra")
PRIORS = ("spatial", "stable", "p4", "clean")
SCRIPT = "bench/da2_p4mesh_trace.py"


def metric_fields():
    fields = []
    for mode in MODES:
        for stage in STAGES:
            fields.append(f"{mode}_{stage}")
        for stage in PRIORS:
            fields.append(f"{mode}_p6_and_{stage}")
        for prev, cur in zip(STAGES, STAGES[1:]):
            fields.append(f"{mode}_{prev}_to_{cur}_added")
            fields.append(f"{mode}_{prev}_to_{cur}_removed")
        for stage in STAGES:
            fields.append(f"{mode}_p6_earliest_{stage}")
    fields.append("steps_p4_touching_donor")
    return tuple(fields)


FIELDS = metric_fields()
CSV_FIELDS = ("frame", "eye", "detail") + FIELDS


def vertical(image):
    a = image.astype("i2")
    return np.abs(a[1:] - a[:-1]).mean(-1)


def step_map(image, reference_vertical):
    flags = ((reference_vertical <= 8) & (vertical(image) >= 24)).astype("u1")
    runs = cv.morphologyEx(flags, cv.MORPH_OPEN, np.ones((1, 3), "u1"),
                           borderType=cv.BORDER_CONSTANT, borderValue=0)
    return runs.astype(bool)


def eye_crop(image, x, y, eye):
    q = eye * W + x
    return image[y - CH // 2:y + CH // 2, q - CW // 2:q + CW // 2]


def donor_touch(steps, trace, x0, y0, width, height):
    row, col = np.asarray(trace["row"]), np.asarray(trace["col"])
    if not len(row):
        return 0
    inside = ((row >= y0) & (row < y0 + height) &
              (col >= x0) & (col < x0 + width))
    if not inside.any():
        return 0
    donor = np.zeros((height, width), bool)
    donor[row[inside] - y0, col[inside] - x0] = True
    return int((steps & (donor[:-1] | donor[1:])).sum())


def analyze(views, trace, x0, y0, width, height):
    orig = views["orig"]
    base = vertical(orig)
    steps = {stage: step_map(views[stage], base) for stage in STAGES}
    reference = near(detect(orig))
    extra = {stage: detect(views[stage]) & ~reference for stage in STAGES}
    out = {}
    for mode, maps in (("steps", steps), ("extra", extra)):
        for stage in STAGES:
            out[f"{mode}_{stage}"] = int(maps[stage].sum())
        p6 = maps["p6"]
        for stage in PRIORS:
            out[f"{mode}_p6_and_{stage}"] = int((p6 & maps[stage]).sum())
        for prev, cur in zip(STAGES, STAGES[1:]):
            out[f"{mode}_{prev}_to_{cur}_added"] = int(
                (maps[cur] & ~maps[prev]).sum())
            out[f"{mode}_{prev}_to_{cur}_removed"] = int(
                (maps[prev] & ~maps[cur]).sum())
        remaining = p6.copy()
        for stage in STAGES:
            hit = remaining & maps[stage]
            out[f"{mode}_p6_earliest_{stage}"] = int(hit.sum())
            remaining &= ~maps[stage]
    out["steps_p4_touching_donor"] = donor_touch(
        steps["p4"], trace, x0, y0, width, height)
    return out


def add_metrics(total, values):
    for field in FIELDS:
        total[field] += values[field]


def refs_from_csv(out, key):
    refs = {}
    with (out / "reports" / key / "frames.csv").open() as handle:
        for row in csv.DictReader(handle):
            pair = (int(row["index"]), row["variant"])
            if pair in refs:
                raise ValueError("Duplicate reported frame")
            refs[pair] = row
    return refs


def verify_views(refs, row, views, mask):
    digests = [_sha(v) for v in views]
    mask_sha = _sha(mask) if mask is not None else None
    mask_px = int(mask.sum()) if mask is not None else None
    for name, digest in zip(NAMES, digests, strict=True):
        ref = refs.get((row["index"], name))
        if (ref is None or ref.get("source") != row["source"]
                or ref.get("input") != row["input"]
                or ref.get("depth") != row["depth"]
                or ref.get("rgb") != digest):
            raise ValueError("Cached replay mismatch")
        if mask is not None and (
                ref.get("mask") != mask_sha
                or ("mask_px" in ref and int(ref["mask_px"]) != mask_px)):
            raise ValueError("Cached replay mask mismatch")


def verify_roi(roi, totals, detail_totals, has_detail):
    combined = roi["combined"]["variants"]
    for stage in ("p4", "clean", "p6"):
        for mode in MODES:
            want = int(combined[stage][mode])
            got = int(totals[f"{mode}_{stage}"])
            if got != want:
                raise ValueError(
                    f"ROI mismatch combined {stage} {mode}: {got} != {want}")
    if has_detail and roi.get("detail"):
        detail = roi["detail"]["variants"]
        for stage in ("p4", "clean", "p6"):
            for mode in MODES:
                want = int(detail[stage][mode])
                got = int(detail_totals[f"{mode}_{stage}"])
                if got != want:
                    raise ValueError(
                        f"ROI mismatch detail {stage} {mode}: {got} != {want}")


def mode_summary(total):
    modes = {}
    for mode in MODES:
        item = dict(
            stage_counts={s: total[f"{mode}_{s}"] for s in STAGES},
            p6_same_location={s: total[f"{mode}_p6_and_{s}"] for s in PRIORS},
            transitions={
                f"{prev}->{cur}": dict(
                    added=total[f"{mode}_{prev}_to_{cur}_added"],
                    removed=total[f"{mode}_{prev}_to_{cur}_removed"])
                for prev, cur in zip(STAGES, STAGES[1:])},
            p6_earliest_stage={
                s: total[f"{mode}_p6_earliest_{s}"] for s in STAGES})
        if mode == "steps":
            item["p4_steps_touching_donor"] = total["steps_p4_touching_donor"]
        modes[mode] = item
    return modes


def source_hashes():
    names = ("da2_p4mesh_trace.py", "da2_p4.py", "da2_p6_eval.py",
             "da2_p6_roi.py", "da2_history.py", "da2_history_review.py",
             "da2_p3.py", "da2_p3_capture.py", "da2_sbs.py",
             "da2_contour_eval.py", "da2_layers.py")
    here = Path(__file__).resolve().parent
    return {name: sbs.sha((here / name).read_bytes())
            for name in names if (here / name).exists()}


def parse_crop(cfg, key):
    x, y, eye = int(cfg["x"]), int(cfg["y"]), int(cfg["eye"])
    if eye not in (0, 1):
        raise ValueError(f"{key}: invalid crop eye")
    if not (CW // 2 <= x <= W - CW // 2 and CH // 2 <= y <= H - CH // 2):
        raise ValueError(f"{key}: crop center out of bounds")
    detail = cfg.get("detail")
    if detail is not None:
        detail = [int(v) for v in detail]
        if len(detail) != 4 or detail[1] not in (0, 1):
            raise ValueError(f"{key}: invalid detail preset")
        _, _, dx, dy = detail
        if not (DW // 2 <= dx <= W - DW // 2 and DH // 2 <= dy <= H - DH // 2):
            raise ValueError(f"{key}: detail center out of bounds")
    return x, y, eye, detail


def trace_key(base, out, key, crops):
    cfg = crops[key]
    x, y, eye, detail = parse_crop(cfg, key)
    m = _manifest(base, key)
    count = len(m["frames"])
    refs = refs_from_csv(out, key)
    cache = out / "cache" / key
    p4_renderer = P4Renderer()
    history, queue, loaded = deque(maxlen=6), deque(), 0
    inputs = sbs.frames(m["video"], m["start"], count)

    def load_item(j):
        rgb, rate = next(inputs)
        row, orig, code, pre = _read_frame(base / key / "518", m, j, rgb, rate)
        return dict(index=j, row=row, now=Source.make(rgb, pre),
                    orig=orig, code=code)

    for _ in range(min(4, count)):
        queue.append(load_item(loaded))
        loaded += 1

    totals = {field: 0 for field in FIELDS}
    detail_totals = {field: 0 for field in FIELDS}
    rows, seen, seen_detail = [], 0, False
    for i in range(count):
        item = queue.popleft()
        if item["index"] != i or loaded > count:
            raise ValueError("Unordered stream")
        r = item["row"]
        orig, code, now = item["orig"], item["code"], item["now"]
        cut = bool(r["cut"])
        if cut:
            history.clear()
        future = []
        for nxt in queue:
            if nxt["row"]["cut"]:
                break
            future.append(nxt["now"])
        e = edges(now, code)
        past4 = list(history)[:4]
        spatial, stable, p4, trace, _ = p4_renderer.render(
            now, code, e, orig, past4, future, cut)
        check_image(spatial)
        check_image(stable)
        check_image(p4)
        with np.load(cache / f"{i:03}.npz") as data:
            p4_cached, clean, p6 = data["p4"], data["clean"], data["p6"]
            mask = data["mask"] if "mask" in data.files else None
        check_image(p4_cached)
        check_image(clean)
        check_image(p6)
        if not np.array_equal(p4_cached, p4):
            raise ValueError(f"{key}: P4 replay differs from cached frame {i}")
        if mask is not None:
            if (not isinstance(mask, np.ndarray) or mask.shape != (H, 2 * W)
                    or mask.dtype != np.uint8 or np.any(mask > 1)
                    or not np.array_equal(
                        mask, np.any(p6 != clean, axis=2).astype("u1"))):
                raise ValueError("Cached mask mismatch")
        verify_views(refs, r, (orig, p4_cached, clean, p6), mask)
        views = {"orig": orig, "spatial": spatial, "stable": stable,
                 "p4": p4, "clean": clean, "p6": p6}
        for side in (0, 1):
            crop = {name: eye_crop(views[name], x, y, side)
                    for name in ("orig",) + STAGES}
            values = analyze(crop, trace, side * W + x - CW // 2,
                             y - CH // 2, CW, CH)
            add_metrics(totals, values)
            rows.append(dict(frame=r["index"], eye=side, detail=0, **values))
        if detail is not None and r["index"] == detail[0]:
            seen_detail = True
            _, de, dx, dy = detail
            q = de * W + dx
            sl = (slice(dy - DH // 2, dy + DH // 2),
                  slice(q - DW // 2, q + DW // 2))
            crop = {name: views[name][sl] for name in ("orig",) + STAGES}
            values = analyze(crop, trace, q - DW // 2, dy - DH // 2, DW, DH)
            add_metrics(detail_totals, values)
            rows.append(dict(frame=r["index"], eye=de, detail=1, **values))
        seen += 1
        history.appendleft(now)
        if loaded < count:
            queue.append(load_item(loaded))
            loaded += 1

    if loaded != count or queue:
        raise ValueError("Incomplete source stream")
    if seen != count or len(refs) != seen * len(NAMES):
        raise ValueError("Incomplete replay")
    if detail is not None and not seen_detail:
        raise ValueError(f"{key}: detail frame {detail[0]} not seen")

    folder = out / "reports" / key
    roi = json.loads((folder / "roi.json").read_text())
    verify_roi(roi, totals, detail_totals, detail is not None)

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hashes = source_hashes()
    summary = dict(
        script=SCRIPT,
        script_sha256=hashes.get(Path(SCRIPT).name),
        scripts=hashes,
        key=key, label=cfg.get("label", key), frames=count,
        crop=dict(x=x, y=y, eye=eye, width=CW, height=CH,
                  detail=detail, detail_width=DW, detail_height=DH),
        donor_touch_rule="trace donor pixel in either adjacent crop row at same column",
        combined=dict(both_eyes=2, modes=mode_summary(totals)),
        detail=(dict(frame=detail[0], eye=detail[1], x=detail[2], y=detail[3],
                     modes=mode_summary(detail_totals))
                if detail is not None else None),
        roi_verified=dict(path=f"reports/{key}/roi.json", ok=True,
                          stages=("p4", "clean", "p6"), modes=MODES))
    (folder / "trace.json").write_text(
        json.dumps(summary, indent=1, allow_nan=False) + "\n")
    print(key, "traced", count, flush=True)


def main(base, out, keys):
    cv.setNumThreads(1)
    crops = json.loads((out / "crops.json").read_text())
    for key in keys:
        trace_key(Path(base), Path(out), key, crops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    main(args.base, args.out, args.keys)
