import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import da2_depth_stages as d


def ramp(shape, edge_x, sign, width=80):
    h, w = shape
    xs = (np.arange(w) + .5) * 1920 / w - .5
    if sign > 0:
        values = np.clip((xs - (edge_x - width / 2)) / width, 0, 1)
    else:
        values = np.clip(((edge_x + width / 2) - xs) / width, 0, 1)
    return np.tile(values, (h, 1)).astype("f4")


def test_synthetic_ramp_offsets():
    shape = (294, 518)
    raw = ramp(shape, 900, 1)
    edge = (895., 100, 1)
    measured = d.raw_measure(raw, edge)
    assert abs(measured["raw_width"] - 48) < 4, measured
    assert abs(measured["raw_offset"] - 5) < 1.5, measured
    left = d.raw_measure(ramp(shape, 900, -1), (895., 100, -1))
    assert abs(left["raw_width"] - 48) < 4, left
    assert abs(left["raw_offset"] - 5) < 1.5, left
    assert d.raw_measure(np.zeros(shape, "f4"), edge) == {}
    pixels = np.zeros((1080, 3840, 3), "u1")
    xs = np.arange(1920, dtype="f")
    disp = 10 * np.clip((xs - 860) / 80, 0, 1)
    left = ((.5 - disp / 384) * 65535).round().clip(0, 65535).astype("u2")
    right = ((.5 + disp / 384) * 65535).round().clip(0, 65535).astype("u2")
    code = np.zeros((1080, 3840), "u2")
    code[:, :1920], code[:, 1920:] = left, right
    result = d.silhouette((pixels, code, raw), edge)
    assert abs(result["pre_width"] - 48) < 4, result
    assert abs(result["pre_offset"] - 5) < 1.5, result
    assert abs(result["sbs_width"] - 48) < 4, result
    assert abs(result["sbs_offset"] - 5) < 1.5, result


def test_robust_affine_alignment():
    prev = np.linspace(0, 10, 40)
    cur = (prev - 3) / 2
    cur[:2] += 5
    a, b = d.robust_affine(prev, cur)
    assert abs(a - 2) < .05 and abs(b - 3) < .2, (a, b)
    residual = np.abs(prev - (a * cur + b))
    assert np.median(residual) < .05
    flat_a, flat_b = d.robust_affine(prev, np.full_like(prev, 4.))
    assert flat_a == 1. and abs(flat_b - np.median(prev - 4)) < 1e-6
    neg_a, _ = d.robust_affine(prev, -prev)
    assert neg_a == 1.
    aligned = d.residual_stats(prev, 3 * prev + 7)
    assert aligned["aligned_mean"] < 1e-4
    assert aligned["unaligned_mean"] > .1
    assert d.residual_stats(np.zeros_like(prev), prev) is None


def track_rows():
    rows = []
    valid = [True, True, False, True, True]
    for j, frame in enumerate(range(10, 15)):
        row = dict(frame=frame, track="t", edge_valid=valid[j], common_valid=valid[j],
                   raw_width=2., pre_width=2., sbs_width=2.,
                   raw_offset=float(j), pre_offset=2. * j, sbs_offset=3. * j,
                   source_rgb=4., left_rgb=5., right_rgb=6.)
        rows.append(row)
    return rows


def test_temporal_gap_cut_exclusion():
    spec = {"tracks": [{"name": "t", "x": [0] * 5}]}
    summary = d.summarize_tracks(track_rows(), spec, {14: True})["t"]
    assert summary["common_valid"] == 4
    assert summary["pairs"] == 1
    assert summary["raw_offset_change_mean"] == 1.
    assert summary["pre_offset_change_mean"] == 2.
    assert summary["sbs_offset_change_mean"] == 3.
    assert summary["raw_width_mean"] == 2.
    frames = [{"cut": True}, {"cut": True}, {"cut": False}]
    assert [d.allowed_pair(frames, i) for i in range(3)] == [False, False, True]
    skipped = d.pair_row(0, 1, (None, None, None), (None, None, None),
                         np.zeros((1, 2)), np.zeros((1, 2)))
    assert skipped["status"] == "low_support" and skipped["support"] == 0


def main():
    test_synthetic_ramp_offsets()
    test_robust_affine_alignment()
    test_temporal_gap_cut_exclusion()
    print("PASS da2_depth_stages")


if __name__ == "__main__":
    main()
