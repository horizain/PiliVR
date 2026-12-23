"""P6 synchronized stereo sheets, slow-motion films, detail patches, and offline viewer."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_review import label
from da2_history import H, W
from da2_history_review import SIZE, crop, film, movie, sheet
from da2_p5_review import board, mark_mask, patch, write_png
from da2_p6_eval import NAMES, frames

COMPARE_TITLES = ("E4 518", "P5  /  Clean", "P6  /  contour + texture")
ISOLATE_TITLES = ("P4  /  baseline", "P5  /  Clean", "P6  /  contour + texture")
DETAIL_TITLES = ("E4 518", "P4  /  baseline", "P5  /  Clean",
                 "P6  /  contour + texture")
DETAIL_VIEWS = tuple(NAMES.index(k) for k in ("518", "p4", "clean", "p6"))


def film_5fps(tiles, names, key, index, eye):
    frame = film(tiles, names, key, index, eye)
    frame[:40, :640] = (13, 21, 34)
    label(frame, f"{key.upper()}    /    frame {index:03}    /    5 fps",
          16, 28, .62, (96, 220, 196))
    return frame


def crop_spec(crops, key):
    if not isinstance(crops, dict) or key not in crops:
        raise ValueError(f"Missing crop specification for {key}")
    item = crops[key]
    if not isinstance(item, dict):
        raise ValueError(f"Invalid crop specification for {key}")
    x, y = int(item["x"]), int(item["y"])
    eye = int(item["eye"])
    if eye not in (0, 1):
        raise ValueError(f"Invalid crop eye for {key}")
    label_text = item["label"]
    if not isinstance(label_text, str) or not label_text:
        raise ValueError(f"Invalid label for {key}")
    detail = item.get("detail")
    if detail is not None:
        if not isinstance(detail, (list, tuple)) or len(detail) != 4:
            raise ValueError(f"Invalid detail specification for {key}")
        detail = [int(v) for v in detail]
        if detail[1] not in (0, 1):
            raise ValueError(f"Invalid detail eye for {key}")
    return dict(label=label_text, x=x, y=y, eye=eye, detail=detail)


def export(base, out, dest, key, spec):
    x, y, eye, detail = spec["x"], spec["y"], spec["eye"], spec["detail"]
    report = json.loads((out / "reports" / key / "summary.json").read_text(
        encoding="utf-8"))
    n = int(report["frames"])
    fps = report["fps"]
    folder = dest / key
    folder.mkdir(exist_ok=True, parents=True)
    counts, peak, seen, wrote_detail = [], -1, 0, False
    best_diff, change, change_patches = -1, None, None
    with ExitStack() as stack:
        def encode(name, size, rate):
            return stack.enter_context(
                movie(dest / f"{key}-{name}.mp4", size, rate, n))
        full = [encode(tag + "-sbs", (2 * W, H), fps)
                for tag in ("518", "p4", "clean", "p6")]
        compare_movie = encode("compare", SIZE, 5)
        isolate_movie = encode("isolate", SIZE, 5)
        for i, r, views, mask in frames(base, out, key):
            seen += 1
            for write, view in zip(full, views, strict=True):
                write(view)
            tiles = [crop(view, x, y) for view in views]
            overlay, count = mark_mask(mask, x, y)
            counts.append(count)
            sheet(folder / f"{i:03}.webp", tiles, overlay)
            image = film_5fps([tiles[0], tiles[2], tiles[3]], COMPARE_TITLES,
                              key, r["index"], eye)
            compare_movie(image)
            isolate_movie(film_5fps([tiles[1], tiles[2], tiles[3]],
                                    ISOLATE_TITLES, key, r["index"], eye))
            if sum(count) > peak:
                peak = sum(count)
                write_png(dest / f"{key}-compare.png", image)
            if detail is not None and int(r["index"]) == detail[0]:
                d_eye, d_x, d_y = detail[1], detail[2], detail[3]
                patches = [patch(views[k], d_eye, d_x, d_y).copy()
                           for k in DETAIL_VIEWS]
                write_png(dest / f"detail-{key}.png",
                          board(DETAIL_TITLES,
                                f"{key.upper()}   {r['index']:03}    /    "
                                f"{'left' if d_eye == 0 else 'right'} eye",
                                patches))
                wrote_detail = True
            diff = cv.absdiff(views[3], views[2]).max(axis=-1)
            top = int(diff.max())
            if top > best_diff:
                best_diff = top
                row, col = divmod(int(np.argmax(diff)), 2 * W)
                c_eye, c_x, c_y = col // W, col % W, row
                change = dict(index=r["index"], eye=int(c_eye),
                              x=int(c_x), y=int(c_y))
                change_patches = [patch(views[k], c_eye, c_x, c_y).copy()
                                  for k in DETAIL_VIEWS]
    if seen != n or len(counts) != n:
        raise ValueError(f"{key}: expected {n} frames, got {seen}")
    if detail is not None and not wrote_detail:
        raise ValueError(f"Missing detail frame for {key}")
    if change is None or change_patches is None:
        raise ValueError(f"Missing change frame for {key}")
    write_png(dest / f"change-{key}.png",
              board(DETAIL_TITLES,
                    f"{key.upper()}   frame {change['index']:03}    /    "
                    f"{'left' if change['eye'] == 0 else 'right'} eye   "
                    f"x {change['x']}  y {change['y']}    /    "
                    f"2x  max |P6-Clean|",
                    change_patches))
    (folder / "crop.json").write_text(
        json.dumps(dict(x=x, y=y, eye=eye, counts=counts, change=change)) + "\n",
        encoding="utf-8")
    print(key, n, "verified", peak, flush=True)


def index(out, dest, keys, crops):
    data = {}
    for key in keys:
        spec = crop_spec(crops, key)
        report = json.loads((out / "reports" / key / "summary.json").read_text(
            encoding="utf-8"))
        n = int(report["frames"])
        support = json.loads((dest / key / "crop.json").read_text(encoding="utf-8"))
        counts = support.get("counts")
        if not isinstance(counts, list) or len(counts) != n:
            raise ValueError("Missing synchronized crop")
        if any(not (dest / key / f"{i:03}.webp").is_file() for i in range(n)):
            raise ValueError("Missing synchronized crop")
        for suffix in ("compare", "isolate", "518-sbs", "p4-sbs",
                       "clean-sbs", "p6-sbs"):
            if not (dest / f"{key}-{suffix}.mp4").is_file():
                raise ValueError(f"Missing {key}-{suffix}")
        if not (dest / f"{key}-compare.png").is_file():
            raise ValueError(f"Missing {key}-compare.png")
        clean_counts = []
        for value in counts:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("Invalid crop counts")
            clean_counts.append([int(value[0]), int(value[1])])
        change = support.get("change")
        if change is not None:
            if not isinstance(change, dict):
                raise ValueError("Invalid change metadata")
            if not (dest / f"change-{key}.png").is_file():
                change = None
        item = dict(label=spec["label"], x=spec["x"], y=spec["y"],
                    eye=spec["eye"], counts=clean_counts,
                    start=int(report["start"]), frames=n, fps=report["fps"],
                    results=report["results"], samples=report["samples"],
                    detail=(dest / f"detail-{key}.png").is_file(),
                    change=change)
        data[key] = item
    html = Path(__file__).with_name("da2_p6_view.html").read_text(encoding="utf-8")
    page = html.replace("/*REPORT*/{}",
                        json.dumps(data, ensure_ascii=False, allow_nan=False))
    if page == html:
        raise ValueError("Viewer template placeholder missing")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(2)
    crops = json.loads((args.out / "crops.json").read_text(encoding="utf-8"))
    if args.index_only:
        index(args.out, args.dest, args.keys, crops)
    else:
        for key in args.keys:
            export(args.base, args.out, args.dest, key, crop_spec(crops, key))
