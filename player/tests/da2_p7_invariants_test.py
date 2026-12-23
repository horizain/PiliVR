"""Invariant tests for the bounded P7 renderer on actual sparse reveal edits."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "acceptance"))

import da2_p7  # noqa: E402
from da2_history import H, W  # noqa: E402
from da2_p7 import D_MIN, D_MAX  # noqa: E402
from da2_p7_quality import fixture  # noqa: E402


def original_u(code, y, eye, q):
    c = code[y, eye * W + q].astype("f")
    return float(q) + (float(c) / 65535.0 - 0.5) * 192.0


class P7Invariants(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)

    def render_recorded(self, f):
        xs, ys, colors = [], [], []
        real = da2_p7.rgb_samples

        def record(rgb, x, y):
            out = real(rgb, x, y)
            xs.append(np.asarray(x, "f").copy())
            ys.append(np.asarray(y, "i8").copy())
            colors.append(np.rint(out).clip(0, 255).astype("u1"))
            return out

        with mock.patch.object(da2_p7, "rgb_samples", record):
            result, mask, stats = da2_p7.Renderer().render(
                f["now"], f["code"], f["e"], f["orig"], [], False)
        if not xs:
            return (result, mask, stats, np.empty(0, "f"), np.empty(0, "i8"),
                    np.empty((0, 3), "u1"))
        return (result, mask, stats, np.concatenate(xs), np.concatenate(ys),
                np.concatenate(colors))

    def test_accepted_sparse_edits_preserve_bounded_horizontal_intervals(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                result, mask, stats, us, rows, colors = self.render_recorded(f)
                self.assertGreater(stats["accepted"], 0)
                self.assertGreater(stats["changed"], 0)
                self.assertEqual(stats["changed"], int(mask.sum()))
                self.assertEqual(len(us), stats["accepted"])
                self.assertEqual(len(us), int(mask.sum()))

                eye = f["eye"]
                edits = {}
                for r, c in zip(*np.nonzero(mask)):
                    hit = np.flatnonzero(
                        (rows == r) & np.all(colors == result[r, c], axis=1))
                    self.assertEqual(len(hit), 1)
                    q = int(c) - eye * W
                    self.assertEqual((r, q) in edits, False)
                    edits[(int(r), q)] = float(us[hit[0]])

                checked = 0
                for (r, q), un in edits.items():
                    for q2 in (q - 1, q + 1):
                        if not 0 <= q2 < W:
                            continue
                        u2 = edits.get((r, q2))
                        if u2 is None:
                            u2 = original_u(f["code"], r, eye, q2)
                        gap = (u2 - un) if q2 > q else (un - u2)
                        self.assertGreaterEqual(gap, D_MIN)
                        self.assertLessEqual(gap, D_MAX)
                        checked += 1
                self.assertGreater(checked, 0)
                expected = sum(
                    1 for q in (q for _, q in edits) for n in (q - 1, q + 1)
                    if 0 <= n < W)
                self.assertEqual(checked, expected)

    def test_conflicting_duplicate_proposals_are_rejected(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                e = f["e"]
                idx = slice(10, 11)
                dup = {k: np.concatenate([v[idx], v[idx]]) for k, v in e.items()}
                dup["far"][1] += 0.02
                self.assertNotEqual(dup["far"][0], dup["far"][1])
                snap = f["orig"].copy()
                result, mask, stats = da2_p7.Renderer().render(
                    f["now"], f["code"], dup, f["orig"], [], False)
                self.assertGreater(stats["candidates"], 0)
                self.assertGreater(stats["conflicts"], 0)
                self.assertEqual(stats["accepted"], 0)
                self.assertEqual(stats["changed"], 0)
                self.assertEqual(int(mask.sum()), 0)
                np.testing.assert_array_equal(result, snap)
                np.testing.assert_array_equal(f["orig"], snap)

    def test_depth_occluder_rejects_without_edits(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                now = f["now"]
                now.depth = now.depth.copy()
                if sign > 0:
                    now.depth[:, 872:900] = 0.80
                else:
                    now.depth[:, 900:929] = 0.80
                snap = f["orig"].copy()
                result, mask, stats = da2_p7.Renderer().render(
                    now, f["code"], f["e"], f["orig"], [], False)
                self.assertGreater(stats["candidates"], 0)
                self.assertEqual(stats["far_ok"], 0)
                self.assertEqual(stats["accepted"], 0)
                self.assertEqual(stats["changed"], 0)
                self.assertEqual(int(mask.sum()), 0)
                np.testing.assert_array_equal(result, snap)
                np.testing.assert_array_equal(f["orig"], snap)


if __name__ == "__main__":
    unittest.main()
