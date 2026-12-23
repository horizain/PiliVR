"""P5 synchronized stereo sheets, slow-motion films, detail and change patches, and offline viewer."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_review import label
from da2_history import H, W, clips
from da2_history_review import CH, CW, LABELS, SIZE, crop, film, movie, sheet
from da2_p3_artifacts import DETAIL
from da2_p3_review import CROPS
from da2_p5_eval import NAMES, frames

ACCENT = (255, 172, 98)
ALPHA = 200
PW, PH = 180, 110
COMPARE_TITLES = ("E4 518", "P4  /  baseline", "P5  /  separation + contrast")
ISOLATE_TITLES = ("P4  /  baseline", "Clean  /  separation",
                  "P5  /  separation + contrast")
DETAIL_TITLES = ("E4 518", "P4  /  baseline", "Clean  /  separation",
                 "P5  /  separation + contrast")
DETAIL_VIEWS = tuple(NAMES.index(k) for k in ("518", "p4", "clean", "p5"))


def patch(view, eye, x, y):
    x0 = min(max(x - PW // 2, 0), W - PW)
    y0 = min(max(y - PH // 2, 0), H - PH)
    left = eye * W + x0
    return view[y0:y0 + PH, left:left + PW]


def board(titles, headline, patches):
    image = np.full((306, 1503, 3), (13, 21, 34), "u1")
    for j, title in enumerate(titles):
        label(image, title, 18 + 369 * j, 31, .62,
              (93, 225, 195) if j == 3 else (233, 240, 247))
    label(image, headline, 18, 58, .55, (148, 184, 207))
    for j, tile in enumerate(patches):
        a = 18 + 369 * j
        image[68:288, a:a + 360] = cv.resize(tile, (360, 220), interpolation=cv.INTER_NEAREST)
    return image


def write_png(path, image):
    if not cv.imwrite(str(path), image[:, :, ::-1]):
        raise IOError(f"Failed to write {path}")


def mark_mask(mask, x, y):
    cut = crop(mask[:, :, None], x, y)[:, :, 0] > 0
    overlay = np.zeros((2 * CH, CW, 4), "u1")
    overlay[cut] = (ACCENT[2], ACCENT[1], ACCENT[0], ALPHA)
    return overlay, [int(cut[:CH].sum()), int(cut[CH:].sum())]


def export(root, work, out, dest, key):
    x, y, eye = CROPS[key]
    folder = dest / key
    folder.mkdir(exist_ok=True, parents=True)
    n = clips()[key]["count"]
    detail = DETAIL.get(key)
    counts, peak, seen, wrote_detail = [], -1, 0, False
    best_diff, change, change_patches = -1, None, None
    with ExitStack() as stack:
        def encode(name, size, fps):
            return stack.enter_context(movie(dest / f"{key}-{name}.mp4", size, fps, n))
        full = [encode(tag + "-sbs", (2 * W, H), 25) for tag in ("518", "p4", "clean", "p5")]
        compare = encode("compare", SIZE, 5)
        isolate = encode("isolate", SIZE, 5)
        for i, r, views, mask in frames(root, work, out, key):
            seen += 1
            for write, view in zip(full, (views[0], views[2], views[3], views[4]), strict=True):
                write(view)
            tiles = [crop(view, x, y) for view in views]
            overlay, count = mark_mask(mask, x, y)
            counts.append(count)
            sheet(folder / f"{i:03}.webp", tiles, overlay)
            image = film([tiles[0], tiles[2], tiles[4]], COMPARE_TITLES, key, r["index"], eye)
            compare(image)
            isolate(film([tiles[2], tiles[3], tiles[4]], ISOLATE_TITLES, key, r["index"], eye))
            if sum(count) > peak:
                peak = sum(count)
                write_png(dest / f"{key}-compare.png", image)
            if detail and r["index"] == detail[0]:
                d_eye, d_x, d_y = detail[1], detail[2], detail[3]
                patches = [patch(views[k], d_eye, d_x, d_y) for k in DETAIL_VIEWS]
                write_png(dest / f"detail-{key}.png",
                          board(DETAIL_TITLES,
                                f"{key.upper()}   {r['index']:03}    /    "
                                f"{'left' if d_eye == 0 else 'right'} eye", patches))
                wrote_detail = True
            diff = cv.absdiff(views[4], views[2]).max(axis=-1)
            top = int(diff.max())
            if top > best_diff:
                best_diff = top
                row, col = divmod(int(np.argmax(diff)), 2 * W)
                c_eye, c_x, c_y = col // W, col % W, row
                change = dict(index=r["index"], eye=c_eye, x=int(c_x), y=int(c_y))
                change_patches = [patch(views[k], c_eye, c_x, c_y).copy() for k in DETAIL_VIEWS]
    if seen != n or len(counts) != n:
        raise ValueError(f"{key}: expected {n} frames, got {seen}")
    if detail and not wrote_detail:
        raise ValueError(f"Missing detail frame for {key}")
    if change is None or change_patches is None:
        raise ValueError(f"Missing change frame for {key}")
    write_png(dest / f"change-{key}.png",
              board(DETAIL_TITLES,
                    f"{key.upper()}   frame {change['index']:03}    /    "
                    f"{'left' if change['eye'] == 0 else 'right'} eye   "
                    f"x {change['x']}  y {change['y']}    /    2x  max |P5-P4|",
                    change_patches))
    (folder / "crop.json").write_text(
        json.dumps(dict(x=x, y=y, eye=eye, counts=counts, change=change)) + "\n")
    print(key, n, "verified", peak, flush=True)


def clean(root, work, out, dest, key):
    target = dest / f"{key}-clean-sbs.mp4"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    n = clips()[key]["count"]
    seen = 0
    with movie(target, (2 * W, H), 25, n) as write:
        for _, _, views, _ in frames(root, work, out, key):
            seen += 1
            write(views[3])
    if seen != n:
        raise ValueError(f"{key}: expected {n} frames, got {seen}")
    print(key, n, "clean verified", flush=True)


def index(work, out, dest, keys):
    data = {}
    for key in keys:
        spec = clips()[key]
        report = json.loads((out / "reports" / key / "summary.json").read_text())
        support = json.loads((dest / key / "crop.json").read_text())
        n = spec["count"]
        if len(support["counts"]) != n:
            raise ValueError("Missing synchronized crop")
        if any(not (dest / key / f"{i:03}.webp").is_file() for i in range(n)):
            raise ValueError("Missing synchronized crop")
        for suffix in ("compare", "isolate", "518-sbs", "p4-sbs", "clean-sbs", "p5-sbs"):
            if not (dest / f"{key}-{suffix}.mp4").is_file():
                raise ValueError(f"Missing {key}-{suffix}")
        if not (dest / f"{key}-compare.png").is_file():
            raise ValueError(f"Missing {key}-compare.png")
        item = dict(support)
        meta = item.pop("change", None)
        item.update(label=LABELS[key], start=spec["start"],
                    results=report["results"], samples=report["samples"],
                    detail=(dest / f"detail-{key}.png").is_file(),
                    change=meta if meta and (dest / f"change-{key}.png").is_file() else None)
        data[key] = item
    html = Path(__file__).with_name("da2_p5_view.html").read_text()
    page = html.replace("/*REPORT*/{}", json.dumps(data, ensure_ascii=False, allow_nan=False))
    if page == html:
        raise ValueError("Viewer template placeholder missing")
    (dest / "index.html").write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "out", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("clips", nargs="*")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--index-only", action="store_true")
    mode.add_argument("--clean-only", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(2)
    keys = args.clips or list(clips())
    if args.index_only:
        index(args.work, args.out, args.dest, keys)
    elif args.clean_only:
        for key in keys:
            clean(args.root, args.work, args.out, args.dest, key)
    else:
        for key in keys:
            export(args.root, args.work, args.out, args.dest, key)
