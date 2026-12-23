"""Known-background control for P4 renderers on a moving synthetic occluder."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from da2_contour_eval import csv_file
from da2_history import H, W, clips, edges, sbs
from da2_history_control import HALF, occlude
from da2_history_eval import Score, samples
from da2_p4 import Renderer

NAMES = ("518", "spatial", "stable", "p4")
FG = np.array([202, 52, 41], "f")
MARGIN = 40
WIDTH = 12


def evaluate(root, dest, key):
    spec = clips()[key]
    meta = json.loads((root / "base" / key / "518" / "replay.json").read_text())
    if len(meta["frames"]) < spec["count"]:
        raise ValueError("Short control replay")
    video = sbs.frames(meta["video"], spec["start"], spec["count"])
    renderer = Renderer()
    queue, past, older = deque(), deque(maxlen=4), None
    total, renderer_counts = Score(NAMES), Counter()
    records = []
    for i in range(spec["count"]):
        while len(queue) < 4 and len(queue) + i < spec["count"]:
            j = len(queue) + i
            frame, rate = next(video)
            if rate != meta["fps"] or sbs.sha(frame) != meta["frames"][j]["source"]:
                raise ValueError("Control source mismatch")
            center = 960 - 18 * (j - spec["count"] // 2)
            now, base, code = occlude(frame, center)
            queue.append((frame, center, now, base, code))
        bg, center, now, base, code = queue.popleft()
        row = meta["frames"][i]
        if sbs.sha(bg) != row["source"]:
            raise ValueError("Control source mismatch")
        future = [item[2] for item in queue]
        e = edges(now, code)
        spatial, stable, p4, trace, stats = renderer.render(
            now, code, e, base, list(past), future, i == 0)
        views = (base, spatial, stable, p4)
        score = Score(NAMES)
        left, right = center - HALF, center + HALF
        y = np.arange(16, H - 16)[:, None]
        for side, eye, sign, start, adjacent in (
                ("leading", 0, 1, left, older),
                ("trailing", 1, -1, right - 1, queue[0][0] if queue else None)):
            u = start + sign * np.arange(1, 7)
            col = u + W * eye
            truth = bg[y, u].astype("f")
            shown = samples(views, y, col)
            err = np.abs(shown - truth).mean(-1)
            score.add(side + "_mae", err)
            score.add(side + "_bad_pct", 100. * (err > 20))
            if adjacent is not None:
                other = adjacent[y, u].astype("f")
                moving = np.abs(truth - other).mean(-1) > 20
                ghost = np.abs(shown - other).mean(-1) + 6 < err
                score.add(side + "_ghost_pct", 100. * ghost, moving)
        fg_mask = np.zeros((H, 2 * W), bool)
        for side, start, sign in (("leading", left + MARGIN, 1),
                                  ("trailing", right - MARGIN, -1)):
            x = start + sign * np.arange(WIDTH)
            for eye in (0, 1):
                col = x + W * eye
                fg_mask[16:H - 16, col] = True
                err = np.abs(samples(views, y, col) - FG).mean(-1)
                name = f"fg_{side}_eye{eye}"
                score.add(name + "_mae", err)
                score.add(name + "_bad_pct", 100. * (err > 20))
                score.add("fg_mae", err)
                score.add("fg_bad_pct", 100. * (err > 20))
        tr, tc = trace["row"], trace["col"]
        if len(tr) and fg_mask[tr, tc].any():
            raise ValueError("Temporal donor inside known opaque foreground")
        frame_stats = {}
        if isinstance(stats, dict):
            for k, v in stats.items():
                if isinstance(v, (bool, int, np.integer)):
                    frame_stats[f"render_{k}"] = int(v)
                elif isinstance(v, (float, np.floating)) and np.isfinite(v):
                    frame_stats[f"render_{k}"] = float(v)
        renderer_counts.update(frame_stats)
        total.join(score)
        for name, metrics in score.rows().items():
            records.append(dict(index=row.get("index", spec["start"] + i),
                                source=row["source"], center=center, variant=name,
                                **metrics, **{"n_" + k: v for k, v in score.count.items()},
                                **frame_stats))
        older = bg
        past.appendleft(now)
    dest.mkdir(parents=True, exist_ok=True)
    csv_file(dest / "control.csv", records)
    data = dict(frames=spec["count"], samples=total.count,
                results=total.rows(), counts=dict(renderer_counts))
    (dest / "control.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(key, total.count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(2)
    for key in args.clips or ("walk", "bike", "road"):
        evaluate(args.root, args.out / "reports" / key, key)
