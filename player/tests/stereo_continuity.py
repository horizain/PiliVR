"""Detect local monocular steps and blocks that flash for one exposure.

Use the direct-source crops accepted by stereo_motion.py. The archived RGB
rows start at y=108, the flipped eyes at y=109. Use only the known 64-frame
fixture or its disjoint 60-frame holdout. No output-dependent ROI selection.
Requires NumPy and OpenCV. The original geometry checks remain independent.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def luma(pixels):
    rgb = pixels.astype(np.int16)
    return (rgb[..., 0] + 2 * rgb[..., 1] + rgb[..., 2] + 2) // 4


def flashes(views, first):
    """Connect equal-polarity excursions, only on a stable source footprint."""
    kernel = np.ones((3, 77), np.uint8)
    events = []
    for i in range(1, len(views) - 1):
        before, now, after = luma(views[i - 1:i + 2])
        span = np.ptp([before[0], now[0], after[0]], axis=0).astype(np.uint8)
        stable = cv2.dilate(span, kernel) <= 8
        stable[:, :38] = stable[:, -38:] = False
        stable[0] = stable[-1] = False
        for eye in (0, 1):
            j = eye + 1
            for sign in (1, -1):
                strength = np.minimum(sign * (now[j] - before[j]), sign * (now[j] - after[j]))
                for threshold in (12, 20, 32):
                    mask = (strength >= threshold) & stable
                    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
                    for x, y, w, h, area in stats[1:]:
                        if area >= 16 and w >= 4 and h >= 3:
                            events.append(dict(frame=first + i, eye=eye, threshold=threshold,
                                               sign=sign, x=768 + int(x), y=109 + 2 * int(y),
                                               width=int(w), heightRows=int(h), samples=int(area)))
    return sorted(events, key=lambda item: -item["samples"])


def tracks(view):
    """Retain per-row half-height positions and visibility from stereo_motion.door."""
    g = view[..., 1226 - 768:1285 - 768, 1].astype(np.float32)
    lo = np.median(g[..., :8], axis=-1)
    hi = np.median(g[..., -8:], axis=-1)
    half = (lo + hi) / 2
    up = (g[..., 1:] >= half[..., None]) & (g[..., :-1] < half[..., None])
    k = up.argmax(axis=-1)
    i, j = np.arange(len(g))[:, None], np.arange(g.shape[1])
    a, b = g[i, j, k], g[i, j, k + 1]
    x = 1226 + k + (half - a) / np.maximum(1, b - a)
    valid = (hi - lo > 51) & (hi > 147) & (up.sum(axis=-1) == 1) & (b - a > 10)
    return x, valid


def stationary(source, x, ok):
    still = np.abs(np.diff(luma(source[:, :, 1226 - 768:1285 - 768]), axis=0)).max(axis=2) <= 8
    y = 109 + 2 * np.arange(source.shape[1])
    return (still & ok[1:] & ok[:-1] & (np.abs(np.diff(x, axis=0)) < .25)
            & (y >= 160) & (y <= 888))


def monocular(views, first):
    """Subtract the input motion before reducing to a statistic for each eye."""
    x, valid = tracks(views[:, 0])
    keep = stationary(views[:, 0], x, valid)
    positions, masks = zip(*(tracks(views[:, i]) for i in (1, 2)))
    use = masks[0] & masks[1]
    eligible = keep & use[1:] & use[:-1]
    steps = np.diff(np.stack(positions) - x, axis=1)
    jumps = (np.abs(steps) > 6) & eligible
    stats = dict(sourcePairs=int(keep.sum()), valid=int(eligible.sum()),
                 invalid=int((keep & ~eligible).sum()), over6=int(jumps.any(axis=0).sum()),
                 over6ByEye=jumps.sum(axis=(1, 2)).tolist())
    if first <= 161 and first + len(views) > 162:
        t = 161 - first
        j = (np.arange(161, 190, 2) - 109) // 2
        good = eligible[t, j]
        rows = steps[:, t, j[good]]
        stats["event"] = dict(valid=int(good.sum()), source=float(np.median(np.diff(x, axis=0)[t, j])),
                              median=np.median(rows, axis=1).tolist() if rows.size else None,
                              maxAbs=np.abs(rows).max(axis=1).tolist() if rows.size else None)
    return stats


def assess(views, first):
    if (first, len(views)) not in ((102, 64), (168, 60)):
        raise ValueError("Expected exposures 102..165 or 168..227")
    if views.shape[1:] != (3, 432, 608, 3) or views.dtype != np.uint8:
        raise ValueError("Expected decoded RGB, left and right eye crops in uint8")
    events = flashes(views, first)
    pulse = {}
    for level in (12, 20, 32):
        subset = [e for e in events if e["threshold"] == level]
        pulse[level] = dict(count=len(subset), samples=sum(e["samples"] for e in subset))
    report = dict(first=first, frames=len(views), pulse=pulse, door=monocular(views, first))
    failures = []
    if pulse[20]["count"] > 6:
        failures.append("stableBlocks")
    if first == 102:
        point = views[157 - first:159 - first, :, (189 - 109) // 2, 1263 - 768, 1]
        report["contact"] = dict(source=point[:, 0].tolist(), left=point[:, 1].tolist())
        if np.ptp(point[:, 0]) > 8 or np.ptp(point[:, 1]) > 8:
            failures.append("backgroundContact")
        event = report["door"]["event"]
        if event["valid"] != 15 or max(map(abs, event["median"])) >= 1:
            failures.append("monocularDoor")
    return report, events, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--first", type=int, choices=(102, 168), required=True)
    args = parser.parse_args()
    report, events, failures = assess(np.load(args.views, mmap_mode="r"), args.first)
    print(json.dumps(dict(result=report, events=events, failures=failures), indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
