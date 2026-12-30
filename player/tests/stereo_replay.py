"""Frozen 518 rehearsal. Output equality is a prerequisite for a speed-only change.
A repeatability pass is deliberately separate from release acceptance.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import stereo_motion


WARMUP = 48
SCORED = 120
SHAPE = (SCORED * 2, 3, 432, 608, 4)
FRAME_MS = 1000 / 30


def parse_index(lines):
    """Each pair is a midpoint at half phase followed by its right source endpoint."""
    rows = [row.split() for row in lines if row.strip()]
    if len(rows) != SCORED * 2:
        raise ValueError("Missing frozen outputs")
    keys = []
    last = None
    for n, row in enumerate(rows):
        if len(row) != 11:
            raise ValueError("Invalid frozen index")
        index, kind, a, b, digest = map(int, row[:5])
        if index != WARMUP + n // 2 or kind != 1 - n % 2 or a <= 0 or not 0 <= digest < 2**64:
            raise ValueError("Output identity mismatch")
        if kind:
            if not 31_000_000 <= b - a <= 35_000_000 or (last is not None and a != last):
                raise ValueError("Broken interpolation pair")
            last = b
        elif a != last or b != last:
            raise ValueError("Wrong source endpoint")
        if not all(math.isfinite(float(x)) for x in row[5:9]) or float(row[5]) <= 0:
            raise ValueError("Invalid projection")
        keys.append((index, kind, a, b))
    return rows, keys


def read_renders(path):
    import numpy as np
    if path.stat().st_size != math.prod(SHAPE):
        raise ValueError("Missing or extra crop bytes")
    frames = np.memmap(path, mode="r", dtype=np.uint8, shape=SHAPE)
    return frames[..., :3]


def profile(records):
    """Freeze usable rows, report tails per eye and count affected frames."""
    import numpy as np
    rows = [q.rows for q in records if q.rows.sum() >= 6]
    values = [q.curvature[:, q.rows] for q in records if q.rows.sum() >= 6]
    if not values:
        raise ValueError("No visible smooth contours")
    bad = np.hstack(values) > 3
    return dict(frames=len(rows), rows=bad.shape[1], badRows=bad.sum(1).tolist(),
                badFrames=np.stack([(v > 3).any(1) for v in values]).sum(0).tolist(),
                p95=np.percentile(np.hstack(values), 95, axis=1).round(5).tolist(),
                mask=hashlib.sha256(np.stack([r.rows for r in records]).tobytes()).hexdigest())


def analyze(views):
    import numpy as np
    if len(views) % 2:
        raise ValueError("Incomplete pair")
    records = list(stereo_motion.scan(views))
    sources = records[1::2]
    if len({r.source_id for r in sources}) != len(sources):
        raise ValueError("Duplicate source")
    if np.ptp([r.jamb for r in sources]) > 1:
        raise ValueError("Unstable reference jamb")
    result = {}
    for name, seq in (("source", sources), ("mid", records[::2]), ("sequence", records)):
        steps = np.abs(np.diff([q.disparity for q in seq]))
        result[name] = dict(flat=sum(q.equal_eyes for q in seq), jumps=int((steps > 6).sum()),
                            maxStep=round(float(steps.max()), 6))
        if name != "sequence":
            result[name].update(profile(seq))
    return records, result


def thresholds(ref, new):
    """The common mask has already been fixed by the reference. Do not reward blur."""
    failures = []
    for field in ("badRows", "badFrames"):
        left, right = new[field]
        if left > ref[field][0]:
            failures.append(field + "Left")
        if right * 2 > ref[field][1]:
            failures.append(field + "Right")
    return failures


def compare_group(reference, candidate):
    import numpy as np
    if len(reference) != len(candidate):
        raise ValueError("Missing poses")
    pinned, separation, curvature = [], [], [[], []]
    for a, b in zip(reference, candidate):
        if a.rows.sum() < 6:
            continue
        if not b.rows[a.rows].all():
            raise ValueError("A previously visible contour was lost")
        pinned.append(b._replace(rows=a.rows))
        separation.append([np.median(q.leg[a.rows]) - q.disparity for q in (a, b)])
        for out, q in zip(curvature, (a, b)):
            out.extend(q.curvature[:, a.rows].ravel())
    if len(pinned) < 5:
        raise ValueError("Need five comparable poses")
    before, after = np.median(separation, axis=0)
    if before <= 0:
        raise ValueError("No positive reference disparity")
    report = profile(pinned)
    failures = thresholds(profile(reference), report)
    if after < .8 * before:
        failures.append("foregroundSeparation")
    if np.percentile(curvature[1], 95) > np.percentile(curvature[0], 95) + 1:
        failures.append("roughness")
    report["referencePx"], report["candidatePx"] = float(before), float(after)
    return report, failures


def paired(ref, new):
    if len(ref) != len(new) or any(a.source_id != b.source_id for a, b in zip(ref[1::2], new[1::2])):
        raise ValueError("Decoded inputs differ")
    report, failures = {}, []
    for name, start in (("source", 1), ("mid", 0)):
        report[name], issues = compare_group(ref[start::2], new[start::2])
        failures.extend(name + "." + issue for issue in issues)
    return report, failures


def backgrounds(points, sharpness):
    """Pixel observations, eye x (old,new) x common tracks x (a,b) x (near,far).
    Each track is a pair of consecutive observations of the same wall. The
    far feature measures camera motion. Missing observations must not be masked.
    """
    import numpy as np
    if (points.ndim != 5 or points.shape[:2] != (2, 2) or points.shape[2] < 5 or
            points.shape[3:] != (2, 2) or sharpness.shape != points.shape[:3] or
            not np.isfinite(points).all() or not np.isfinite(sharpness).all() or
            np.any(sharpness <= 0)):
        raise ValueError("Incomplete background tracks")
    drift = points[..., 0] - points[..., 1]
    steps = np.abs(drift[..., 1] - drift[..., 0])
    scores = np.percentile(steps, 95, axis=2)
    failures = []
    for side, (before, after), detail in zip(("left", "right"), scores, sharpness):
        if after > before / 2 and (after > 1 or after > before):
            failures.append(side + ".backgroundMotion")
        if np.median(detail[1]) < np.median(detail[0]):
            failures.append(side + ".lostDetail")
    return scores.tolist(), failures


def sustain(summary, factor, latency, reference_latency):
    """Whole-interval rates in addition to the existing counter-window medians."""
    duration = summary["durationMs"] / 1000
    if factor not in (1, 2) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid steady interval")
    rates = {k: summary[k] / duration for k in ("source", "depth", "output", "present")}
    if not all(math.isfinite(v) and v >= 0 for v in [*rates.values(), latency, reference_latency]):
        raise ValueError("Invalid rate or latency")
    failures = [k for k, v in rates.items() if v < 28.5 * (factor if k in ("output", "present") else 1)]
    if latency > reference_latency + FRAME_MS:
        failures.append("deliveryP95")
    if not 0 <= summary["thermalMax"] < 3:
        failures.append("thermal")
    return rates, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["repeat", "quality"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_index", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("candidate_index", type=Path)
    parser.add_argument("--tracks", type=Path, help="NPZ with points and sharpness for the pinned tracks")
    args = parser.parse_args()
    try:
        import numpy as np
        a, aid = parse_index(args.reference_index.read_text().splitlines())
        b, bid = parse_index(args.candidate_index.read_text().splitlines())
        if aid != bid:
            raise ValueError("Cross-run endpoint mismatch")
        va, vb = read_renders(args.reference), read_renders(args.candidate)
        ref, baseline = analyze(va)
        cur, candidate = analyze(vb)
        if any(row["flat"] for row in baseline.values()):
            raise ValueError("Reference is not fully stereo")
        failures = [key for key, row in candidate.items() if row["flat"] or row["jumps"]]
        result = dict(operation=args.operation, reference=baseline, candidate=candidate)
        if args.operation == "repeat":
            if any(x[:9] != y[:9] or x[10] != y[10] for x, y in zip(a, b)):
                failures.append("fullRenderOrPose")
            if baseline != candidate or not all(np.array_equal(x, y) for x, y in zip(va, vb)):
                failures.append("cropOrMask")
        else:
            result["paired"], issues = paired(ref, cur)
            failures.extend(issues)
            if not args.tracks:
                failures.append("missingBackgroundTracks")
            else:
                with np.load(args.tracks, allow_pickle=False) as f:
                    if not np.array_equal(f["endpoints"], aid):
                        raise ValueError("Background tracks refer to another sequence")
                    result["driftP95"], issues = backgrounds(f["points"], f["sharpness"])
                failures.extend(issues)
        print(json.dumps(dict(**result, failures=failures), indent=2))
        return int(bool(failures))
    except (ValueError, ImportError, OSError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
