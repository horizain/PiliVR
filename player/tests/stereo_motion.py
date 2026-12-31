"""Offline checks for a steady, uncut 1080p30 shot. See stereo_motion.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import NamedTuple


class Frame(NamedTuple):
    source_id: bytes
    jamb: float
    disparity: float
    equal_eyes: bool
    rows: object
    leg: object
    curvature: object


def playback(lines, factor, minimum=0.95, *, require_camera=False):
    """VIDEO and CADENCE use independent clocks. Never zip their windows."""
    windows = {"VIDEO": [], "CADENCE": []}
    for line in lines:
        fields = line.split()
        if not fields or fields[0] not in windows:
            continue
        windows[fields[0]].append(dict(x.split("=", 1) for x in fields[1:] if "=" in x))
    # Discard each reporter's startup and shutdown windows. A status snapshot
    # alone cannot distinguish a cold start from sustained poor playback.
    video, cadence = (windows[k][1:-1] for k in ("VIDEO", "CADENCE"))
    if min(len(video), len(cadence)) < 2:
        raise ValueError("Need at least four raw VIDEO and four CADENCE windows")
    if factor not in (1, 2) or not 0 < minimum <= 1:
        raise ValueError("Invalid playback target")
    try:
        contexts = {(int(w["stream"]), int(w["level"])) for w in video + cadence}
        modes = {int(w["mode"]) for w in video}
        fps = [float(w["trackFps"]) for w in video + cadence]
        if (len(contexts) != 1 or next(iter(contexts))[1] not in (1, 2, 3)
                or len(modes) != 1 or not modes <= {448, 518}
                or not all(29.9 <= rate <= 30.1 for rate in fps)
                or any(w["view"] != "0" or w["eco"] != "false" for w in cadence)):
            raise ValueError
        counts = {k: [int(w[k]) for w in video] for k in ("flat", "expired")}
        rates = {k: [float(w[k]) for w in cadence]
                 for k in ("latchFps", "acceptedDepthFps", "outputFps", "presentFps")}
        if any(not 0 <= x < math.inf for seq in (*counts.values(), *rates.values()) for x in seq):
            raise ValueError
    except (KeyError, ValueError, OverflowError):
        raise ValueError("Need one consistent 3D stream, 30 fps, normal view and complete counters") from None
    medians = {k: statistics.median(v) for k, v in rates.items()}
    source = statistics.median(fps)
    failures = [k for k, v in medians.items()
                if v < minimum * source * (factor if k in ("outputFps", "presentFps") else 1)]
    # Counts are not fractions. A VIDEO window can include intermediate frames.
    if sum(counts["flat"]):
        failures.append("flat")
    report = dict(videoWindows=len(video), cadenceWindows=len(cadence), factor=factor,
                  flat=sum(counts["flat"]), expired=sum(counts["expired"]),
                  medianFps={k: round(v, 3) for k, v in medians.items()})
    if require_camera:
        # A fast fallback can pass every cadence test while distorting the
        # source pictures or the midpoints. Check each VIDEO window alone.
        try:
            rows = [(int(w["frames"]), int(w["cameraFrames"]), int(w["cameraMidFrames"]))
                    for w in video]
        except (KeyError, ValueError) as error:
            raise ValueError("Missing camera path counters in VIDEO") from error
        if any(n <= 0 or real < 0 or mid < 0 for n, real, mid in rows):
            raise ValueError("Invalid camera path counters in VIDEO")
        if any(real + mid != n or not real or bool(mid) != (factor == 2)
               for n, real, mid in rows):
            failures.append("cameraPath")
        report["cameraFrames"] = sum(real for _, real, _ in rows)
        report["cameraMidFrames"] = sum(mid for _, _, mid in rows)
    return report, failures


def door(view):
    """Track the bright right jamb independently in decoded RGB and both eyes."""
    import numpy as np
    channel = view[:, :, 1226 - 768:1285 - 768, 1].astype(np.float32)
    dark = np.median(channel[:, :, :8], axis=2)
    bright = np.median(channel[:, :, -8:], axis=2)
    half = (dark + bright) / 2
    up = ((channel[:, :, 1:] >= half[:, :, None]) &
          (channel[:, :, :-1] < half[:, :, None]))
    k = up.argmax(axis=2)
    a, b = np.arange(3)[:, None], np.arange(channel.shape[1])
    left, right = channel[a, b, k], channel[a, b, k + 1]
    x = 1226 + k + (half - left) / np.maximum(1, right - left)
    valid = (bright - dark > 51) & (bright > 147) & (up.sum(axis=2) == 1) & (right - left > 10)
    y = 109 + 2 * b
    use = valid.all(axis=0) & (y >= 160) & (y <= 888)
    if use.sum() < 100:
        raise ValueError("Insufficient common unoccluded door rows")
    # The camera is fixed. Use a fixed slope only to check for shot changes.
    source = float(np.median((x[0] + 0.0148 * y)[use]))
    return source, float(np.median((x[1] - x[2])[use]))


def silhouette(view):
    """Subpixel wall-to-leg transition. Never select rows by the desired shift."""
    import numpy as np
    g = view[:, 257:376, 22:236, 1].astype(np.float32)
    down = (g[:, :, :-1] >= 122) & (g[:, :, 1:] < 122)
    k = down.argmax(axis=2)
    a, b = np.arange(3)[:, None], np.arange(g.shape[1])
    start = g[a, b, k]
    x = 790 + k + (start - 122) / np.maximum(1, start - g[a, b, k + 1])
    left = (g[a, b, (k - 5).clip(min=0)] + g[a, b, (k - 8).clip(min=0)]) / 2
    right = (g[a, b, (k + 5).clip(max=213)] + g[a, b, (k + 9).clip(max=213)]) / 2
    valid = down.any(axis=2) & (k > 11) & (k <= 200) & (left >= 131) & (right <= 116) & (left - right > 43)
    valid[0] &= (x[0] >= 838) & (x[0] <= 953)
    valid[1:] &= np.abs(x[1:] - x[:1]) < 43
    good = valid.all(axis=0)
    use = good[:-2] & good[1:-1] & good[2:]
    use &= (np.abs(np.diff(x[0], n=2)) < 1) & (np.abs(x[0, 2:] - x[0, :-2]) < 7)
    return use, (x[1] - x[2])[1:-1], np.abs(np.diff(x[1:], n=2, axis=1))


def scan(views):
    import numpy as np
    if views.dtype != np.uint8 or views.ndim != 5 or views.shape[1:] != (3, 432, 608, 3) or len(views) < 5:
        raise ValueError("Expected N x 3 x 432 x 608 x 3 RGB8, at least five source frames")
    for view in views:
        source, disparity = door(view)
        yield Frame(hashlib.sha256(view[0].tobytes()).digest(), source, disparity,
                    np.array_equal(view[1], view[2]), *silhouette(view))


def geometry(views, reference=None, jump=6.0, retain=0.8, margin=1.0):
    import numpy as np
    if not 0 < jump < math.inf or not 0 < retain <= 1 or not 0 <= margin < math.inf:
        raise ValueError("Invalid geometry limits")
    records = list(scan(views))
    if len({r.source_id for r in records}) < 5:
        raise ValueError("Need five different poses in the motion sequence")
    if np.ptp([r.jamb for r in records]) > 2:
        raise ValueError("Door moved in decoded RGB, expected a fixed shot")
    steps = np.abs(np.diff([r.disparity for r in records]))
    report = dict(sourceFrames=len(records), equalEyes=sum(r.equal_eyes for r in records),
                  doorJumps=int((steps > jump).sum()), maxDoorStepPx=round(float(steps.max()), 3))
    failures = [k for k in ("equalEyes", "doorJumps") if report[k]]
    visible = [r.curvature[:, r.rows] for r in records if not r.equal_eyes and r.rows.sum() >= 6]
    if visible:
        data = np.hstack(visible)
        report.update(legRows=data.shape[1], over3PxByEye=(data > 3).sum(axis=1).tolist())
    if reference is not None:
        # Match exact RGB content, not a player clock. Use the same scanlines in
        # both versions. A repeated capture must not count as a new pose.
        old = {r.source_id: r for r in scan(reference) if not r.equal_eyes}
        pairs, roughness = [], [[], []]
        for r in records:
            prior = old.pop(r.source_id, None)
            if prior is None:
                continue
            common = prior.rows & r.rows
            if common.sum() < 6:
                continue
            pairs.append([np.median(q.leg[common]) - q.disparity for q in (prior, r)])
            for samples, q in zip(roughness, (prior, r)):
                samples.extend(q.curvature[:, common].ravel())
        if len(pairs) < 5:
            raise ValueError("Need five distinct identical source crops with a measurable contour")
        before, after = np.median(pairs, axis=0)
        if before <= 0:
            raise ValueError("Reference lacks positive foreground separation")
        p95 = [float(np.percentile(v, 95)) for v in roughness]
        report.update(matched=len(pairs), referenceSeparationPx=round(float(before), 3),
                      separationPx=round(float(after), 3),
                      contourP95Px=[round(v, 3) for v in p95])
        if after < retain * before:
            failures.append("foregroundSeparation")
        if p95[1] > p95[0] + margin:
            failures.append("contourRoughness")
    return report, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="raw release VIDEO and CADENCE log")
    parser.add_argument("--factor", type=int, choices=(1, 2), help="expected output per source frame")
    parser.add_argument("--require-camera", action="store_true",
                        help="verify DA2 camera rendering for both real and interpolated frames")
    parser.add_argument("--minimum", type=float, default=0.95)
    parser.add_argument("--views", type=Path, help="decoded, left and right RGB crops in a .npy file")
    parser.add_argument("--reference", type=Path, help="same shot, same optics and strength")
    parser.add_argument("--jump", type=float, default=6.0)
    parser.add_argument("--retain", type=float, default=0.8)
    parser.add_argument("--margin", type=float, default=1.0, help="allowed contour p95 increase in pixels")
    args = parser.parse_args()
    if not (args.log or args.views) or (args.reference and not args.views):
        parser.error("Supply --log or --views. A reference requires --views.")
    if bool(args.log) != bool(args.factor):
        parser.error("Specify --log and --factor together")
    if args.require_camera and not args.log:
        parser.error("--require-camera needs --log")
    reports, failures = {}, []
    if args.log:
        with args.log.open(errors="replace") as lines:
            reports["playback"], problems = playback(lines, args.factor, args.minimum,
                                                     require_camera=args.require_camera)
        failures.extend(problems)
    if args.views:
        import numpy as np
        def load(path):
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(data, np.ndarray):
                raise ValueError("Expected .npy array")
            return data
        reference = load(args.reference) if args.reference else None
        reports["geometry"], problems = geometry(load(args.views), reference, args.jump, args.retain, args.margin)
        failures.extend(problems)
    print(json.dumps(dict(reports, failures=failures), indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError, EOFError) as error:
        print(f"Invalid capture: {error}", file=sys.stderr)
        sys.exit(2)
