"""Descriptive person-edge background drift diagnostic for E4 518 captures.

Measures signed residual and current excess at source-space probes against a
remote 58 px background reference using identical source motion and original
518 projections. Read-only finite-sample diagnostic; no thresholds or labels.
"""
import argparse
import csv
import math
from itertools import groupby
from pathlib import Path

from da2_background_detail import load_code
from da2_background_motion import _project_interp
from da2_history import H, W
import da2_slope_review as sr

ARMS = ("baseline", "spatial", "motion")
REMOTE_PX = 58.0
MARGIN = 2.0
PROBE_FIELDS = ("key", "frame", "track", "x", "s", "eye", "y",
                "distance", "u", "q", "h_dx", "h_dy", "h_status")


def _num(row, name):
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Bad {name} in probes row") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {name} in probes row")
    return value


def _int(row, name):
    try:
        text = row[name].strip()
        if not text:
            raise ValueError
        return int(text)
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Bad {name} in probes row") from exc


def read_probes(path, wanted):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        names = tuple(reader.fieldnames or ())
        missing = [name for name in PROBE_FIELDS if name not in names]
        if missing:
            raise ValueError(f"Probes CSV missing columns: {missing}")
        for raw in reader:
            key = (raw["key"] or "").strip()
            if key not in wanted or (raw["h_status"] or "").strip() != "visible":
                continue
            frame = _int(raw, "frame")
            x = _num(raw, "x")
            s = _int(raw, "s")
            eye = _int(raw, "eye")
            y = _int(raw, "y")
            distance = _num(raw, "distance")
            u = _num(raw, "u")
            _int(raw, "q")
            h_dx = _num(raw, "h_dx")
            h_dy = _num(raw, "h_dy")
            if s not in (-1, 1) or eye not in (0, 1) or not 0 <= y < H:
                raise ValueError(f"Invalid probe geometry: {raw}")
            if not 6.0 <= distance <= 32.0:
                raise ValueError(f"Distance out of range: {raw}")
            if abs(u - (x - s * distance)) > 1e-2:
                raise ValueError(f"Probe u does not match x-s*distance: {raw}")
            rows.append(dict(
                key=key, frame=frame, track=(raw["track"] or "").strip(),
                x=x, s=s, eye=eye, y=y, distance=distance, u=u,
                h_dx=h_dx, h_dy=h_dy))
    return rows


def _inside(q, y):
    return (math.isfinite(q) and math.isfinite(y)
            and MARGIN <= q <= W - 1.0 - MARGIN
            and MARGIN <= y <= H - 1.0 - MARGIN)


def _project(code, x, y, eye):
    return float(_project_interp(code, x, y, eye))


def _probe_measure(sample, cur, prev):
    x, y, s, eye = sample["x"], sample["y"], sample["s"], sample["eye"]
    u, h_dx, h_dy = sample["u"], sample["h_dx"], sample["h_dy"]
    y_prev = y + h_dy
    u_prev = u + h_dx
    remote = x - s * REMOTE_PX
    remote_prev = remote + h_dx
    if not all(_inside(q, yy) for q, yy in
               ((u, y), (u_prev, y_prev), (remote, y), (remote_prev, y_prev))):
        return None
    q_cur = {arm: _project(cur[arm], u, y, eye) for arm in ARMS}
    q_prev = {arm: _project(prev[arm], u_prev, y_prev, eye) for arm in ARMS}
    ref_cur = _project(cur["baseline"], remote, y, eye)
    ref_prev = _project(prev["baseline"], remote_prev, y_prev, eye)
    if not (all(_inside(q_cur[arm], y) and _inside(q_prev[arm], y_prev)
                for arm in ARMS)
            and _inside(ref_cur, y) and _inside(ref_prev, y_prev)):
        return None
    remote_motion = ref_cur - ref_prev
    remote_disp = ref_cur - remote
    residual = {arm: s * ((q_cur[arm] - q_prev[arm]) - remote_motion)
                for arm in ARMS}
    excess = {arm: s * ((q_cur[arm] - u) - remote_disp)
              for arm in ARMS}
    if not all(math.isfinite(value)
               for value in (*residual.values(), *excess.values())):
        raise ValueError("Non-finite drift measurement")
    col_now = int(round(q_cur["baseline"]))
    row_now = y
    col_prev = int(round(q_prev["baseline"]))
    row_prev = int(round(y_prev))
    changed_now, changed_prev = {}, {}
    for arm in ARMS:
        if arm == "baseline":
            changed_now[arm] = changed_prev[arm] = False
            continue
        idx_now = eye * W + col_now
        idx_prev = eye * W + col_prev
        changed_now[arm] = bool(
            cur[arm][row_now, idx_now] != cur["baseline"][row_now, idx_now])
        changed_prev[arm] = bool(
            prev[arm][row_prev, idx_prev] != prev["baseline"][row_prev, idx_prev])
    return dict(
        key=sample["key"], frame=sample["frame"], track=sample["track"],
        distance=sample["distance"], residual=residual, excess=excess,
        changed_now=changed_now, changed_prev=changed_prev)


def measure_key(key, probes, roots):
    metas = {arm: sr.manifest(roots[arm], key) for arm in ARMS}
    n = sr.validate_pair(metas["baseline"], metas["spatial"], key)
    if sr.validate_pair(metas["baseline"], metas["motion"], key) != n:
        raise ValueError(f"Unpaired replay manifests for {key}")
    frames = metas["baseline"]["frames"]
    pos = {int(row["index"]): i for i, row in enumerate(frames)}
    dirs = {arm: roots[arm] / key / "518" for arm in ARMS}
    selected = []
    for sample in probes:
        i = pos.get(sample["frame"])
        if i is not None and i > 0 and not frames[i]["cut"]:
            selected.append((i, sample))
    selected.sort(key=lambda item: item[0])
    records = []
    prev_i = None
    prev_codes = None
    for i, grouped in groupby(selected, key=lambda item: item[0]):
        group = [sample for _, sample in grouped]
        cur = {arm: load_code(dirs[arm] / f"{i:03}.npz",
                              metas[arm]["frames"][i]) for arm in ARMS}
        if prev_i == i - 1:
            prev = prev_codes
        else:
            prev = {arm: load_code(dirs[arm] / f"{i - 1:03}.npz",
                                   metas[arm]["frames"][i - 1]) for arm in ARMS}
        for sample in group:
            rec = _probe_measure(sample, cur, prev)
            if rec is not None:
                records.append(rec)
        prev_i, prev_codes = i, cur
    return records


DRIFT_FIELDS = ["key", "frame", "track", "distance"]
SUMMARY_FIELDS = ["key", "matched_n", "baseline_positive", "baseline_negative"]
for _arm in ARMS:
    DRIFT_FIELDS += [f"{_arm}_residual_px", f"{_arm}_excess_px"]
for _arm in ARMS:
    DRIFT_FIELDS += [f"{_arm}_changed_now", f"{_arm}_changed_prev"]
for _arm in ARMS:
    SUMMARY_FIELDS += [
        f"{_arm}_abs_residual_mean_px", f"{_arm}_abs_excess_mean_px",
        f"{_arm}_changed_now_frac", f"{_arm}_changed_prev_frac",
        f"{_arm}_changed_now_or_prev_frac"]


def _fmt(value):
    value = float(value)
    if value == 0.0:
        value = 0.0
    return f"{value:.6f}"


def write_drift(path, records):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=DRIFT_FIELDS,
                                lineterminator="\n")
        writer.writeheader()
        for rec in records:
            row = dict(key=rec["key"], frame=rec["frame"], track=rec["track"],
                       distance=f"{rec['distance']:.6g}")
            for arm in ARMS:
                row[f"{arm}_residual_px"] = _fmt(rec["residual"][arm])
                row[f"{arm}_excess_px"] = _fmt(rec["excess"][arm])
                row[f"{arm}_changed_now"] = bool(rec["changed_now"][arm])
                row[f"{arm}_changed_prev"] = bool(rec["changed_prev"][arm])
            writer.writerow(row)


def _summary_row(label, records):
    n = len(records)
    out = {
        "key": label, "matched_n": n,
        "baseline_positive": sum(r["residual"]["baseline"] > 0 for r in records),
        "baseline_negative": sum(r["residual"]["baseline"] < 0 for r in records),
    }
    for arm in ARMS:
        columns = (f"{arm}_abs_residual_mean_px", f"{arm}_abs_excess_mean_px",
                   f"{arm}_changed_now_frac", f"{arm}_changed_prev_frac",
                   f"{arm}_changed_now_or_prev_frac")
        if n == 0:
            out.update({name: "" for name in columns})
            continue
        out[columns[0]] = _fmt(math.fsum(abs(r["residual"][arm])
                                         for r in records) / n)
        out[columns[1]] = _fmt(math.fsum(abs(r["excess"][arm])
                                         for r in records) / n)
        out[columns[2]] = _fmt(sum(r["changed_now"][arm] for r in records) / n)
        out[columns[3]] = _fmt(sum(r["changed_prev"][arm] for r in records) / n)
        out[columns[4]] = _fmt(sum(bool(r["changed_now"][arm] or
                                        r["changed_prev"][arm])
                                   for r in records) / n)
    return out


def write_summary(path, keys, per_key, pooled):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS,
                                lineterminator="\n")
        writer.writeheader()
        for key in keys:
            writer.writerow(_summary_row(key, per_key[key]))
        writer.writerow(_summary_row("pooled", pooled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    keys = [sr.key_name(key) for key in args.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate key names")
    probes = read_probes(args.probes, set(keys))
    by_key = {key: [sample for sample in probes if sample["key"] == key]
              for key in keys}
    roots = {"baseline": args.base,
             "spatial": args.motion / "spatial",
             "motion": args.motion / "temporal"}
    args.dest.mkdir(parents=True, exist_ok=True)
    per_key = {key: measure_key(key, by_key[key], roots) for key in keys}
    pooled = [record for key in keys for record in per_key[key]]
    write_drift(args.dest / "drift.csv", pooled)
    write_summary(args.dest / "drift-summary.csv", keys, per_key, pooled)


if __name__ == "__main__":
    main()
