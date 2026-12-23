"""Host-only P4 checks on synthetic stereo layers."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

from da2_history import H, W, Source, project  # noqa: E402
from da2_p3 import validate  # noqa: E402
from da2_p4 import Renderer  # noqa: E402

FG = (220, 40, 20)
BG = (20, 80, 200)
ORIG = 77


def enc(disp):
    return np.rint((np.asarray(disp, "f") / 192 + .5) * 65535).clip(0, 65535).astype("u2")


def make_code(nl=10, bl=2, nr=10, br=2, x=800):
    q = np.arange(W)
    left = np.where(q < x, -bl, -nl)
    right = np.where(q < x - nr, br, nr)
    code = np.empty((H, 2 * W), "u2")
    code[:, :W] = enc(left)
    code[:, W:] = enc(right)
    return code


def make_code_left_fg(x=800, nl=10, bl=2, nr=10, br=2):
    q = np.arange(W)
    left = np.where(q < x + nr, -nr, -br)
    right = np.where(q < x + nl, nr, br)
    code = np.empty((H, 2 * W), "u2")
    code[:, :W] = enc(left)
    code[:, W:] = enc(right)
    return code


def scene(fg=FG, bg=BG, left_fg=False, hidden=False):
    rgb = np.empty((H, W, 3), "u1")
    rgb[:, :] = bg
    if left_fg:
        rgb[:, :800] = fg
        depth = np.full((H, W), .55, "f")
        depth[:, :800] = .79
    else:
        rgb[:, 800:] = fg
        depth = np.full((H, W), .55, "f")
        depth[:, 800:] = .79
    if hidden:
        rgb[:, 800:] = (60, 160, 220)
        depth[:, 800:] = .55
    return Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), depth)


def textured_scene(fg, alt, bg, x=800):
    rgb = np.empty((H, W, 3), "u1")
    rgb[:, :] = bg
    region = rgb[:, x:]
    region[:] = fg
    yy, xx = np.mgrid[0:H, x:W]
    region[(((xx // 4) + (yy // 4)) & 1) == 0] = alt
    depth = np.full((H, W), .55, "f")
    depth[:, x:] = .79
    return Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), depth)


def make_edge(code, left_fg=False, x=800):
    rows = np.arange(430, 471)
    xs = np.full(len(rows), x, "i4")
    s = np.full(len(rows), -1 if left_fg else 1, "i4")
    eye = (s < 0).astype("i4")
    front = project(code, xs, rows, eye)
    sample = xs - s * 40
    back = s * (project(code, sample, rows, eye) - sample)
    return dict(x=xs, y=rows, s=s, eye=eye, front=front, back=back,
                near=np.full(len(xs), .79, "f"), far=np.full(len(xs), .55, "f"),
                gap=front - xs - back)


def empty_edge():
    return {k: np.empty(0, "f" if k in ("front", "back", "near", "far", "gap") else "i4")
            for k in ("x", "y", "s", "eye", "front", "back", "near", "far", "gap")}


def first_red(img, row, eye, start=760, stop=860):
    for q in range(start, stop):
        r, g, b = (int(v) for v in img[row, eye * W + q])
        if r > 150 and r > b + 80:
            return q
    return None


class P4(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.orig = np.full((H, 2 * W, 3), ORIG, "u1")
        self.code = make_code()
        self.now = scene()
        self.e = make_edge(self.code)

    def assert_rgb(self, actual, expected, tol=1):
        np.testing.assert_allclose(np.asarray(actual, "i"), np.asarray(expected, "i"),
                                   atol=tol, rtol=0)

    def test_empty_input(self):
        out = Renderer().render(self.now, self.code, empty_edge(), self.orig, [], [], False)
        spatial, stable, p4, trace, stats = out
        for view in (spatial, stable, p4):
            self.assertEqual(view.shape, (H, 2 * W, 3))
            self.assertEqual(view.dtype, np.uint8)
            np.testing.assert_array_equal(view, self.orig)
        self.assertEqual(len(trace["row"]), 0)
        self.assertTrue(all(isinstance(v, (int, float)) for v in stats.values()))
        self.assertEqual(stats["supported"], 0)
        self.assertEqual(stats["p4_recovered"], 0)

    def test_layers_both_eyes_gap_and_strips(self):
        spatial, stable, p4, trace, stats = Renderer().render(
            self.now, self.code, self.e, self.orig, [], [], False)
        row = 450
        # Left reveal eye: background until 801, safe background in 802..809,
        # foreground anchored on the right-layer boundary at 810.
        for q in (780, 790, 801, 802, 809):
            self.assert_rgb(spatial[row, q], BG)
        for q in range(810, 819):
            self.assert_rgb(spatial[row, q], FG)
        # Tapered support end sits between the layer colour and the original.
        self.assertFalse(np.array_equal(spatial[row, 820], self.orig[row, 820]))
        self.assertFalse(np.array_equal(spatial[row, 820], np.array(FG, "u1")))
        # Right (non-reveal) eye: near-over-far visibility across the overlap.
        for q in (780, 788):
            self.assert_rgb(spatial[row, W + q], BG)
        for q in range(790, 799):
            self.assert_rgb(spatial[row, W + q], FG)
        # Bit-exact outside the paired silhouette strips in either eye.
        for eye in (0, 1):
            a = eye * W
            self.assertTrue(np.array_equal(spatial[:, a:a + 740], self.orig[:, a:a + 740]))
            self.assertTrue(np.array_equal(spatial[:, a + 850:a + W],
                                         self.orig[:, a + 850:a + W]))
        self.assertTrue(np.array_equal(spatial[:400], self.orig[:400]))
        self.assertTrue(np.array_equal(spatial[500:], self.orig[500:]))
        # No fallback to foreground colour inside the gap or vice versa.
        self.assertTrue(np.all(spatial[row, 802:810, 2] > 150))
        self.assertTrue(np.all(spatial[row, 810:819, 0] > 180))
        self.assertGreater(stats["spatial_gap"], 0)
        self.assertGreater(stats["empty"], 0)
        self.assertEqual(len(trace["row"]), 0)

    def test_right_eye_reveal_for_left_foreground(self):
        code = make_code_left_fg()
        now = scene(left_fg=True)
        e = make_edge(code, left_fg=True)
        spatial, _, _, _, stats = Renderer().render(now, code, e, self.orig, [], [], False)
        row = 450
        # Reveal eye is the right eye; gap 790..797 is safe background.
        for q in range(781, 790):
            self.assert_rgb(spatial[row, W + q], FG)
        for q in range(790, 798):
            self.assert_rgb(spatial[row, W + q], BG)
        self.assertTrue(np.array_equal(spatial[:, :740], self.orig[:, :740]))
        self.assertGreater(stats["empty"], 0)

    def test_isolated_row_untouched(self):
        e = {k: v.copy() for k, v in self.e.items()}
        e = {k: v[:1] for k, v in e.items()}
        spatial, _, _, _, stats = Renderer().render(
            self.now, self.code, e, self.orig, [], [], False)
        np.testing.assert_array_equal(spatial, self.orig)
        self.assertEqual(stats["supported"], 0)

    def test_motion_temporal_smoothing_and_cut(self):
        row = 450
        old = textured_scene((200, 130, 20), (160, 100, 10), (20, 100, 150))
        renderer = Renderer()
        first, _, _, _, _ = renderer.render(
            old, self.code, self.e, self.orig, [], [], False)
        code2 = make_code(nl=14, nr=14)
        now2 = textured_scene((255, 70, 120), (160, 30, 40), (30, 70, 230))
        e2 = make_edge(code2)
        # This field from P2 measures background texture availability; moving
        # foreground must still be tracked.
        e2["confidence"] = np.zeros(len(e2["x"]), "f")
        spatial, stable, _, _, stats = renderer.render(
            now2, code2, e2, self.orig, [old], [], False)
        self.assertGreater(stats["temporal_edges"], 0)
        self.assertGreater(stats["temporal_pixels"], 0)
        self.assertGreater(stats["temporal_shift"], 0)
        # Current geometry moves with the disparity change; temporal smoothing
        # moves partway from the previous contour without fixing the weight.
        pl, pr = first_red(first, row, 0), first_red(first, row, 1)
        cl, cr = first_red(spatial, row, 0), first_red(spatial, row, 1)
        sl, sr = first_red(stable, row, 0), first_red(stable, row, 1)
        for q in (pl, pr, cl, cr, sl, sr):
            self.assertIsNotNone(q)
        self.assertTrue(2 <= cl - pl <= 6, (pl, cl))
        self.assertTrue(2 <= pr - cr <= 6, (pr, cr))
        self.assertGreater(sl, pl)
        self.assertLess(sl, cl)
        self.assertGreater(sr, cr)
        self.assertLess(sr, pr)
        # Smoothed geometry re-renders current-frame RGB; the earlier frame's
        # green-rich palette must not leak into either output.
        band = slice(410, 491)
        self.assertLessEqual(int(spatial[band, :, 1].max()), 80)
        self.assertLessEqual(int(stable[band, :, 1].max()), 80)
        self.assertFalse(np.array_equal(stable, spatial))
        # Cut clears tracked geometry even if a past list is still supplied.
        spatial3, stable3, _, _, stats3 = renderer.render(
            now2, code2, e2, self.orig, [old], [], True)
        np.testing.assert_array_equal(spatial3, spatial)
        np.testing.assert_array_equal(stable3, spatial3)
        self.assertLessEqual(int(stable3[band, :, 1].max()), 80)
        self.assertEqual(stats3["temporal_edges"], 0)
        self.assertEqual(stats3["temporal_pixels"], 0)

    def test_recover_uses_gap_planes_and_keeps_rest_exact(self):
        old = scene(hidden=True)
        past = [old, old]
        spatial, stable, p4, trace, stats = Renderer().render(
            self.now, self.code, self.e, self.orig, past, [], False)
        self.assertGreater(len(trace["row"]), 0)
        self.assertEqual(len(trace["row"]), stats["p4_recovered"])
        mask = validate(stable, p4, trace, self.e, past, [])
        self.assertEqual(int(mask.sum()), len(trace["row"]))
        row = 450
        # Interior of the verified gap takes the hidden far colour; the filtered
        # 5x7 support boundary is partially blended.
        sel = ((trace["row"] == row) & (trace["col"] >= 803) &
               (trace["col"] <= 808))
        cols, alpha = trace["col"][sel], trace["alpha"][sel]
        order = np.argsort(cols)
        cols, alpha = cols[order], alpha[order]
        self.assertEqual(cols.tolist(), list(range(803, 809)))
        donor = np.array((60, 160, 220))
        # Center 804..807 fully recovered against the tiled donor RGB.
        np.testing.assert_array_equal(alpha[1:5], 1)
        self.assert_rgb(p4[row, 804:808], np.tile(donor, (4, 1)))
        # Boundary columns are strict partial blends with the actual alpha.
        for k in (0, 5):
            col, a = int(cols[k]), float(alpha[k])
            self.assertTrue(0 < a < 1, (col, a))
            expected = np.rint((1 - a) * stable[row, col] + a * donor)
            self.assert_rgb(p4[row, col], expected)
            self.assertFalse(np.array_equal(p4[row, col], stable[row, col]))
            self.assertFalse(np.array_equal(p4[row, col], donor.astype("u1")))
        np.testing.assert_array_equal(p4[row, 802], stable[row, 802])
        np.testing.assert_array_equal(p4[row, 809], stable[row, 809])
        self.assertFalse(np.array_equal(p4[row, 802:810], stable[row, 802:810]))
        np.testing.assert_array_equal(p4[row, 810:819], stable[row, 810:819])
        np.testing.assert_array_equal(p4[row, 790:802], stable[row, 790:802])
        np.testing.assert_array_equal(p4[mask == 0], stable[mask == 0])
        self.assertTrue(np.any(p4 != stable))
        self.assertEqual(stats["validated"], len(trace["row"]))
        self.assertGreater(stats["p4_older"], 0)
        self.assertEqual(stats["p4_later"], 0)

    def test_conflicting_contours_write_and_donate_nothing(self):
        old = scene(hidden=True)
        dup = {k: np.concatenate([v, v]) for k, v in self.e.items()}
        spatial, stable, p4, trace, stats = Renderer().render(
            self.now, self.code, dup, self.orig, [old, old], [], False)
        for view in (spatial, stable, p4):
            np.testing.assert_array_equal(view, self.orig)
        self.assertEqual(len(trace["row"]), 0)
        self.assertEqual(stats["supported"], 0)
        self.assertEqual(stats["empty"], 0)
        self.assertEqual(stats["p4_recovered"], 0)
        self.assertGreater(stats["spatial_conflicts"] + stats["stable_conflicts"], 0)

    def test_stats_are_flat_numbers(self):
        _, _, _, _, stats = Renderer().render(
            self.now, self.code, self.e, self.orig, [], [], False)
        for key, value in stats.items():
            self.assertIsInstance(key, str)
            self.assertNotIsInstance(value, bool)
            self.assertIsInstance(value, (int, float))


if __name__ == "__main__":
    unittest.main()
