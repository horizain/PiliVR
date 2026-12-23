"""GLES regression on cached, uncaptioned E4 clips. See docs/DA2_SBS.md."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import da2_sbs as sbs


def inspect(rgb, pixels, audit):
    """Bound RGB by the inverse sample's local support, allowing RCAS overshoot."""
    a = audit.reshape(1080, 2, 1920, 4)[::4, :, 96:-96:4]
    dst = pixels.reshape(1080, 2, 1920, 4)[::4, :, 96:-96:4, :3].astype('i')
    dx = ((a[..., 1].astype('i')*256+a[..., 2])/65535-.5)*192
    x = np.rint(dx+np.arange(96, 1824, 4)).astype('i')
    y = np.arange(0, 1080, 4)[:, None, None]
    # Radius two includes bilinear interpolation at the four RCAS neighbours.
    kernel = np.ones((3, 5), 'u1')
    lo = cv.erode(rgb, kernel)[y, x].astype('i')
    hi = cv.dilate(rgb, kernel)[y, x].astype('i')
    # |w| <= .1 so the largest overshoot is .4/(1-.4) of local range.
    # Allow rounding of the offset, texture sampler, output and IGN dither.
    outside = np.maximum(lo-dst, dst-hi) > (hi-lo)*(2/3)+4
    nonlocal_rgb = np.any(outside, axis=3) & (a[..., 3] == 255)
    shift = dx[:, 1]-dx[:, 0]
    p5, p95 = np.percentile(shift, [5, 95])
    return int(nonlocal_rgb.sum()), float(p95-p5)


def candidate_depths(candidate, meta):
    """Keep the hard E4 fingerprint check when replaying an alternate 518 graph."""
    from model_assets import E4_TILE_HASHES
    info = json.loads((candidate/"summary.json").read_text())
    if (meta["width"] != 518 or info["baseline_sha256"] != meta["context"]
            or info["context_sha256"] != E4_TILE_HASHES[info["plan"]]
            or info["frames"] != info["exact"]):
        raise ValueError("Expected a verified 518 attention comparison")
    with (candidate/"frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    walk = [(i, r) for i, r in enumerate(rows) if r["scene"] == "walk"]
    if len(rows) != info["frames"] or len(walk) != len(meta["frames"]):
        raise ValueError("Need the complete walk sequence")
    paths = []
    for (i, r), frame in zip(walk, meta["frames"]):
        if r["rgb_sha256"] != frame["input"] or r["candidate_sha256"] != frame["depth"]:
            raise ValueError("Mismatched walk frame")
        paths.append(candidate/f"output/Result_{i}/depth_map.raw")
    return paths


def replay(gl, work, candidate=None):
    meta = json.loads((work/"frames.json").read_text())
    w = meta["width"]
    h = sbs.TIERS[w]
    records = meta["frames"]
    if not records or meta["context"] != sbs.E4_HASHES[w]:
        raise ValueError("Expected a nonempty E4 replay")
    depths = candidate_depths(candidate, meta) if candidate else None
    rgb_out = np.empty((1080, 3840, 4), 'u1')
    audit = np.empty_like(rgb_out)
    state = np.empty(3, 'f')
    box = np.zeros(4, 'i')
    rows = []
    if gl.startReplay(w, h, 1920, 1):
        raise RuntimeError("GLES setup failed")
    try:
        source = sbs.frames(Path(meta["video"]), meta["start"], len(records))
        for i, (rgb, fps) in enumerate(source):
            r = records[i]
            small = np.fromfile(work/f"{i:05}.raw", 'u1').reshape(h, w, 3)
            depth_path = depths[i] if depths else work/f"qnn/Result_{i}/depth_map.raw"
            raw = np.fromfile(depth_path, '<f4').reshape(h, w)
            if (fps != meta["fps"] or r["index"] != meta["start"]+i or any(r.get("box", []))
                    or [sbs.sha(x) for x in (rgb, small, raw)] != [r[k] for k in ("source","input","depth")]):
                raise ValueError(f"Frame {i} must match its uncaptioned E4 cache")
            if gl.renderFrame(*(v.ctypes.data for v in (rgb, small, raw, rgb_out, audit, state, box)), None):
                raise RuntimeError(f"Render failed at {i}")
            a, frame = audit[::-1], rgb_out[::-1]
            m = sbs.measure(a, frame[..., :3], rgb, None)
            leaks, span = inspect(rgb, frame, a)
            rows.append(dict(index=r["index"], nonlocal_rgb=leaks, span_px=span,
                             rgb=sbs.sha(frame[..., :3].copy()), **m))
    finally:
        gl.stopReplay()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="E4 inference cache for walk or road")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--candidate", type=Path, help="da2_attention_eval results for the full walk")
    args = parser.parse_args()
    cv.setNumThreads(2)
    with tempfile.TemporaryDirectory() as tmp:
        rows = replay(sbs.build(Path(tmp)), args.work, args.candidate)
    if args.report:
        args.report.write_text(json.dumps(rows, indent=2)+"\n")
    bad = [r["index"] for r in rows if r["fold_pairs"] or r["extreme_pairs"] or r["nonlocal_rgb"]]
    span = np.median([r["span_px"] for r in rows])
    print(f"{args.work.name}: {len(rows)} frames, median disparity span {span:.2f} px")
    if bad or span < 10:
        raise SystemExit(f"Check warp/locality on frames {bad} and stereo depth range")


if __name__ == "__main__":
    main()
