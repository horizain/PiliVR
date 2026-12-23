"""P4 synchronized stereo sheets, slow-motion films, detail patches, and offline viewer."""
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
from da2_p4_eval import NAMES, frames

COLORS = {"old": (0xF5, 0xD6, 0x60, 205), "new": (0x62, 0xAC, 0xFF, 205)}
COMPARE_TITLES = ("E4 518", "P3  /  bidirectional", "P4  /  bidirectional")
ISOLATE_TITLES = ("Spatial  /  current frame", "Stable  /  motion", "P4  /  bidirectional")
DETAIL_TITLES = ("E4 518", "P3  /  bidirectional", "Spatial  /  current frame", "P4  /  bidirectional")
DETAIL_VIEWS = tuple(NAMES.index(k) for k in ("518", "p3", "spatial", "p4"))


def overlay(trace, x, y):
    col = trace["col"] % W - x + CW // 2
    row = trace["row"] - y + CH // 2
    valid = (col >= 0) & (col < CW) & (row >= 0) & (row < CH)
    image = np.zeros((2 * CH, CW, 4), "u1")
    rows = row + CH * (trace["col"] // W)
    age = trace["age"]
    for color, active in ((COLORS["old"], valid & (age < 0)), (COLORS["new"], valid & (age > 0))):
        image[rows[active], col[active]] = color
    return image, [int((valid & (age < 0)).sum()), int((valid & (age > 0)).sum())]


def detail_board(key, index, eye, views):
    board = np.full((306, 1503, 3), (13, 21, 34), "u1")
    for j, title in enumerate(DETAIL_TITLES):
        label(board, title, 18 + 369 * j, 31, .62, (93, 225, 195) if j == 3 else (233, 240, 247))
    label(board, f"{key.upper()}   {index:03}    /    {'left' if eye == 0 else 'right'} eye",
          18, 58, .55, (148, 184, 207))
    _, _, px, py = DETAIL[key]
    q = eye * W + px
    for j, k in enumerate(DETAIL_VIEWS):
        patch = views[k][py - 55:py + 55, q - 90:q + 90]
        a = 18 + 369 * j
        board[68:288, a:a + 360] = cv.resize(patch, (360, 220), interpolation=cv.INTER_NEAREST)
    return board


def export(root, work, out, dest, key):
    x, y, eye = CROPS[key]
    folder = dest / key
    folder.mkdir(exist_ok=True, parents=True)
    n = clips()[key]["count"]
    detail = DETAIL.get(key)
    counts, peak, seen, wrote_detail = [], -1, 0, False
    with ExitStack() as stack:
        def encode(name, size, fps):
            return stack.enter_context(movie(dest / f"{key}-{name}.mp4", size, fps, n))
        full = [encode(tag + "-sbs", (2 * W, H), 25) for tag in ("518", "p3", "p4")]
        compare = encode("compare", SIZE, 5)
        isolate = encode("isolate", SIZE, 5)
        for i, r, views, trace in frames(root, work, out, key):
            seen += 1
            for write, view in zip(full, (views[0], views[3], views[6]), strict=True):
                write(view)
            tiles = [crop(view, x, y) for view in views]
            marks, count = overlay(trace, x, y)
            counts.append(count)
            sheet(folder / f"{i:03}.webp", tiles, marks)
            image = film([tiles[0], tiles[3], tiles[6]], COMPARE_TITLES, key, r["index"], eye)
            compare(image)
            isolate(film([tiles[4], tiles[5], tiles[6]], ISOLATE_TITLES, key, r["index"], eye))
            if sum(count) > peak:
                peak = sum(count)
                if not cv.imwrite(str(dest / f"{key}-compare.png"), image[:, :, ::-1]):
                    raise IOError("Failed to write poster")
            if detail and r["index"] == detail[0]:
                board = detail_board(key, r["index"], detail[1], views)
                if not cv.imwrite(str(dest / f"detail-{key}.png"), board[:, :, ::-1]):
                    raise IOError("Failed to write detail comparison")
                wrote_detail = True
    if seen != n or len(counts) != n:
        raise ValueError(f"{key}: expected {n} frames, got {seen}")
    if detail and not wrote_detail:
        raise ValueError(f"Missing detail frame for {key}")
    (folder / "crop.json").write_text(json.dumps(dict(x=x, y=y, eye=eye, counts=counts)) + "\n")
    print(key, n, "verified", peak, flush=True)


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
        for suffix in ("compare", "isolate", "518-sbs", "p3-sbs", "p4-sbs"):
            if not (dest / f"{key}-{suffix}.mp4").is_file():
                raise ValueError(f"Missing {key}-{suffix}")
        data[key] = dict(**support, label=LABELS[key], start=spec["start"],
                         results=report["results"], samples=report["samples"],
                         detail=(dest / f"detail-{key}.png").is_file())
    html = Path(__file__).with_name("da2_p4_view.html").read_text()
    page = html.replace("/*REPORT*/{}", json.dumps(data, ensure_ascii=False, allow_nan=False))
    if page == html:
        raise ValueError("Viewer template placeholder missing")
    (dest / "index.html").write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "out", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("clips", nargs="*")
    p.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(2)
    keys = args.clips or list(clips())
    if args.index_only:
        index(args.work, args.out, args.dest, keys)
    else:
        for key in keys:
            export(args.root, args.work, args.out, args.dest, key)
