"""Image checks for the frozen 120 direct exposures, frames 48 through 167.

This adds the stricter known-clip gates to the general stereo tests. The
registration buffer, individual observations and optics need separate audits.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import stereo_continuity as continuity
import stereo_motion as motion


def combs(views):
    """Count columns with repeated dark/light changes in a 24-row window."""
    hits = []
    for k, crop in enumerate(views[:, :, 156:267, 32:416], 48):
        intensity = crop.astype(np.uint16).sum(axis=-1) // 3
        dark = intensity < 34
        decisive = dark | (intensity >= 55)
        rows = np.arange(1, intensity.shape[1] + 1)[None, :, None]
        last = np.maximum.accumulate(rows * decisive, axis=1)
        state = np.take_along_axis(dark, np.maximum(last - 1, 0), axis=1)
        changes = np.diff(state, axis=1) & (last[:, :-1] > 0)
        running = np.pad(np.cumsum(changes, axis=1), ((0, 0), (1, 0), (0, 0)))
        windows = running[:, 23:] - running[:, :-23]
        # Exclude stripes in the original within one parallax footprint.
        ignore = cv2.dilate(windows[0].astype(np.uint8), np.ones((3, 77), np.uint8)) >= 4
        ignore[:, :38] = ignore[:, -38:] = True
        for eye, counts in enumerate(windows[1:]):
            counts[ignore] = 0
            for x in np.flatnonzero(counts.max(axis=0) >= 6):
                y = counts[:, x].argmax()
                hits.append(dict(k=k, eye=eye, x=int(x) + 800, firstY=421 + 2 * int(y),
                                 count=int(counts[y, x])))
    return hits


def separation(views, reference):
    """Preserve the full precision of motion.geometry and record pose identity."""
    prior = {f.source_id: f for f in motion.scan(reference) if not f.equal_eyes}
    pairs = []
    for k, f in enumerate(motion.scan(views), 102):
        before = prior.pop(f.source_id, None)
        if before is None:
            continue
        rows = before.rows & f.rows
        if rows.sum() < 6:
            continue
        a, b = (np.median(v.leg[rows]) - v.disparity for v in (before, f))
        pairs.append(dict(k=k, source=f.source_id.hex(), rows=int(rows.sum()),
                          before=float(a), after=float(b)))
    if len(pairs) < 5:
        raise ValueError("Insufficient distinct matching poses")
    a, b = np.median([[p["before"], p["after"]] for p in pairs], axis=0)
    if a <= 0:
        raise ValueError("Nonpositive reference separation")
    return dict(reference=float(a), current=float(b), retention=float(b / a), poses=pairs)


def assess(views, reference):
    expected = (120, 3, 432, 608, 3)
    if any(v.shape != expected or v.dtype != np.uint8 for v in (views, reference)):
        raise ValueError("Expected 120 direct source, left, right RGB8 crops")
    if not np.array_equal(views[:, 0], reference[:, 0]):
        raise ValueError("Mismatched direct source pictures")
    marked = slice(102 - 48, 166 - 48)
    image, ref = views[marked], reference[marked]
    result, events, failures = continuity.assess(image, 102)
    geometry, errors = motion.geometry(image, ref, retain=.9847)
    failures.extend(errors)
    detail = separation(image, ref)
    hits = combs(views)
    if result["pulse"][20]["count"] > 5 and "stableBlocks" not in failures:
        failures.append("stableBlocks")
    if result["door"]["over6"]:
        failures.append("monocularRows")
    if geometry.get("over3PxByEye") != [0, 0]:
        failures.append("legCurvature")
    if len(hits) > 12:
        failures.append("combColumns")
    result.update(geometry=geometry, separation=detail, events=events,
                  comb=dict(cols6=len(hits), cols8=sum(t["count"] >= 8 for t in hits), hits=hits))
    return result, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    result, failures = assess(np.load(args.views, mmap_mode="r"), np.load(args.reference, mmap_mode="r"))
    print(json.dumps(dict(result=result, failures=failures), indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
