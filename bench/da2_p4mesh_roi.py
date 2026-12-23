"""ROI verification of the P4 mesh variant against cached P4/P5/P6 views."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv

import da2_p6_roi as p6roi
from da2_history import W
from da2_p4mesh_eval import NAMES, P6_NAMES, frames

DW, DH = p6roi.DW, p6roi.DH
CW, CH = p6roi.CW, p6roi.CH
CSV_FIELDS = p6roi.CSV_FIELDS
SCRIPT = "bench/da2_p4mesh_roi.py"


def _load_crops(out, p6_run):
    path = out / "crops.json"
    if not path.is_file():
        alt = p6_run / "crops.json"
        if not alt.is_file():
            raise FileNotFoundError(path)
        out.mkdir(parents=True, exist_ok=True)
        path.write_bytes(alt.read_bytes())
    return json.loads(path.read_text())


def _check_p6_counts(p6_run, key, combined):
    folder = p6_run / "reports" / key
    expected = {}
    if (folder / "roi.json").is_file():
        report = json.loads((folder / "roi.json").read_text())
        variants = report.get("combined", {}).get("variants", {})
        for name in P6_NAMES:
            item = variants.get(name)
            if not isinstance(item, dict):
                raise ValueError(f"Missing P6 ROI variant {name}")
            expected[name] = (int(item["extra"]), int(item["steps"]))
    elif (folder / "roi.csv").is_file():
        sums = {name: [0, 0] for name in P6_NAMES}
        with (folder / "roi.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row.get("detail") not in ("0", 0) or row.get("variant") not in sums:
                    continue
                item = sums[row["variant"]]
                item[0] += int(row["extra"])
                item[1] += int(row["steps"])
        expected = {name: tuple(v) for name, v in sums.items()}
    else:
        return
    for name in P6_NAMES:
        got = (int(combined["variants"][name]["extra"]),
               int(combined["variants"][name]["steps"]))
        if got != expected[name]:
            raise ValueError(f"P6 ROI extra/steps mismatch for {name}: {got} != {expected[name]}")


def _scripts(digest):
    scripts = {Path(SCRIPT).name: digest}
    for name in ("da2_p4mesh_eval.py", "da2_p4mesh.py", "da2_p6_roi.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            scripts[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return scripts


def main(base, p6_run, out, keys):
    base, p6_run, out = Path(base), Path(p6_run), Path(out)
    crops = _load_crops(out, p6_run)
    old_names = p6roi.NAMES
    p6roi.NAMES = NAMES
    try:
        for key in keys:
            cfg = crops[key]
            x, y, eye = int(cfg["x"]), int(cfg["y"]), int(cfg["eye"])
            if not (CW // 2 <= x <= W - CW // 2
                    and CH // 2 <= y <= p6roi.H - CH // 2):
                raise ValueError(f"{key}: crop center out of bounds")
            detail = cfg.get("detail")
            if detail is not None:
                detail = [int(v) for v in detail]
                if len(detail) != 4 or detail[1] not in (0, 1):
                    raise ValueError(f"{key}: invalid detail preset")
                _, de, dx, dy = detail
                if not (DW // 2 <= dx <= W - DW // 2
                        and DH // 2 <= dy <= p6roi.H - DH // 2):
                    raise ValueError(f"{key}: detail center out of bounds")
            rows = []
            total = dict(variants={}, p6_clean={})
            detail_total = dict(variants={}, p6_clean={})
            counts = 0
            seen_detail = False
            for i, r, views, mask in frames(base, p6_run, out, key):
                index = r["index"]
                idx = {name: v for name, v in zip(NAMES, views)}
                for side in (0, 1):
                    combined = {name: p6roi.eye_crop(idx[name], x, y, side)
                                for name in NAMES}
                    variants, pair, deltas, changed_n, raw = p6roi.measure(
                        combined, CW * CH, 1)
                    p6roi.add_counts(total, variants, pair)
                    p6roi.add_rows(rows, index, side, 0, variants, pair)
                if detail is not None and index == detail[0]:
                    seen_detail = True
                    _, de, dx, dy = detail
                    q = de * W + dx
                    sl = (slice(dy - DH // 2, dy + DH // 2),
                          slice(q - DW // 2, q + DW // 2))
                    patch = {name: idx[name][sl] for name in NAMES}
                    variants, pair, deltas, changed_n, raw = p6roi.measure(
                        patch, DW * DH, 1)
                    p6roi.add_counts(detail_total, variants, pair)
                    p6roi.add_rows(rows, index, de, 1, variants, pair)
                counts += 1
            if detail is not None and not seen_detail:
                raise ValueError(f"{key}: detail frame {detail[0]} not seen")
            p6roi.check_report(
                p6roi.load_report(cfg, out, key), key, counts, detail,
                seen_detail)
            folder = out / "reports" / key
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "roi.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=CSV_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            combined = p6roi.finalize(total, 2 * CW * CH, counts)
            summary = dict(
                script=SCRIPT, script_sha256=digest,
                scripts=_scripts(digest),
                key=key, label=cfg.get("label", key), frames=counts,
                crop=dict(x=x, y=y, eye=eye, width=CW, height=CH,
                          detail=detail, detail_width=DW, detail_height=DH),
                combined=combined,
                detail=(p6roi.finalize(detail_total, DW * DH, 1)
                        if seen_detail else None))
            if seen_detail:
                summary["detail"].update(
                    frame=detail[0], eye=detail[1], x=detail[2], y=detail[3])
            _check_p6_counts(p6_run, key, combined)
            (folder / "roi.json").write_text(
                json.dumps(summary, indent=1, allow_nan=False) + "\n")
    finally:
        p6roi.NAMES = old_names


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("p6_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cv.setNumThreads(1)
    main(args.base, args.p6_run, args.out, args.keys)


if __name__ == "__main__":
    cli()
