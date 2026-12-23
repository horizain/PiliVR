"""Host-only P5 checks on synthetic stereo layers."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

from da2_history import H, W, Source, project  # noqa: E402
from da2_history_control import occlude  # noqa: E402
from da2_p4 import Renderer as P4  # noqa: E402
from da2_p5 import Renderer  # noqa: E402
KEYS = ("x", "y", "s", "eye", "front", "back", "near", "far", "gap")
def empty_edges():
    return {k: np.empty(0, "f" if k in KEYS[4:] else "i4") for k in KEYS}
def empty_donors():
    return {k: np.empty(0, "i") for k in ("row", "col", "age")}
def render_orig(rgb, code):
    x = np.arange(W, dtype="f")[None, :]
    y = np.broadcast_to(np.arange(H, dtype="f")[:, None], (H, W))
    out = np.empty((H, 2 * W, 3), "u1")
    for eye in (0, 1):
        c = code[:, eye * W:(eye + 1) * W].astype("f") / 65535
        out[:, eye * W:(eye + 1) * W] = cv.remap(
            rgb, np.clip(x + (c - .5) * 192, 0, W - 1), y, cv.INTER_LINEAR)
    return out
def ramp_case(sign):
    center = 800 + 150 * sign
    left, right = center - 150, center + 150
    _, _, code = occlude(np.full((H, W, 3), 40, "u1"), center)
    xx = np.arange(W, dtype="f")[None, :]
    ramp = np.broadcast_to(np.rint(255 * np.clip((xx - 792) / 16, 0, 1)).astype("u1"), (H, W))
    rgb = np.stack([ramp, np.full((H, W), 50, "u1"), 255 - ramp], -1).astype("u1")
    old_rgb = rgb.copy()
    hv = np.broadcast_to(np.rint(255 * np.clip((xx - 740) / 140, 0, 1)).astype("u1"), (H, W))
    hidden = np.stack([hv, np.full((H, W), 150, "u1"), np.full((H, W), 220, "u1")], -1).astype("u1")
    old_rgb[:, left:right] = hidden[:, left:right]
    depth = np.full((H, W), .58, "f"); depth[:, left:right] = .80
    now = Source.make(rgb, cv.resize(depth, (518, 294), interpolation=cv.INTER_AREA))
    old = Source.make(old_rgb, cv.resize(np.full((H, W), .58, "f"), (518, 294),
                                         interpolation=cv.INTER_AREA))
    rows = np.arange(350, 651)
    x, s = np.full(len(rows), 800, "i4"), np.full(len(rows), sign, "i4")
    eye = (s < 0).astype("i4")
    front = project(code, x, rows, eye)
    sample = x - s * 40
    back = s * (project(code, sample, rows, eye) - sample)
    e = dict(x=x, y=rows, s=s, eye=eye, front=front, back=back,
             near=np.full(len(rows), .80, "f"), far=np.full(len(rows), .58, "f"),
             gap=(front - x) * s - back)
    past = [old, old]
    _, _, p4, trace, _ = P4().render(now, code, e, render_orig(rgb, code), past, [], False)
    donors = {k: trace[k].copy() for k in ("row", "col", "age")}
    return now, code, e, p4, donors, past
class P5(unittest.TestCase):
    def check_views(self, clean, p5, p4, mask):
        for view in (clean, p5):
            self.assertEqual((view.shape, view.dtype), (p4.shape, np.uint8))
            self.assertTrue(np.isfinite(view).all())
        self.assertEqual((mask.shape, mask.dtype), ((H, 2 * W), np.uint8))
        self.assertTrue(np.isin(mask, (0, 1)).all())
    def check_stats(self, stats):
        keys = ("candidates", "accepted", "changed_clean", "changed_p5")
        self.assertTrue(all(key in stats for key in keys))
        for key, value in stats.items():
            self.assertIsInstance(key, str)
            self.assertNotIsInstance(value, bool)
            self.assertIsInstance(value, (int, float))
            self.assertTrue(np.isfinite(value))
    def test_empty_uniform_unchanged(self):
        p4 = np.full((H, 2 * W, 3), (70, 80, 90), "u1")
        rgb = p4[:, :W].copy()
        now = Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), np.full((H, W), .58, "f"))
        clean, p5, mask, stats = Renderer().render(
            now, np.full((H, 2 * W), 32768, "u2"), empty_edges(), p4,
            empty_donors(), [], False)
        self.check_views(clean, p5, p4, mask)
        np.testing.assert_array_equal(clean, p4)
        np.testing.assert_array_equal(p5, p4)
        self.assertFalse(mask.any())
        self.check_stats(stats)
        self.assertEqual((stats["candidates"], stats["accepted"],
                          stats["changed_clean"], stats["changed_p5"]), (0, 0, 0, 0))
    def test_high_contrast_ramp_both_signs(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                now, code, e, p4, donors, past = ramp_case(sign)
                snap = (now.rgb.copy(), now.gray.copy(), now.depth.copy(), code.copy(),
                        {k: v.copy() for k, v in e.items()}, p4.copy(),
                        {k: v.copy() for k, v in donors.items()},
                        [(p.rgb.copy(), p.gray.copy(), p.depth.copy()) for p in past])
                clean, p5, mask, stats = Renderer().render(
                    now, code, e, p4, donors, past, False)
                self.check_views(clean, p5, p4, mask)
                changed_clean = np.any(clean != p4, axis=2)
                changed_p5 = np.any(p5 != p4, axis=2)
                np.testing.assert_array_equal(mask, (changed_clean | changed_p5).astype("u1"))
                self.assertTrue(changed_clean.any() and changed_p5.any())
                self.assertTrue(np.any(p5 != clean))
                self.check_stats(stats)
                self.assertGreater(stats["candidates"], 0)
                self.assertTrue(0 < stats["accepted"] <= stats["candidates"])
                self.assertGreater(stats["changed_clean"], 0)
                self.assertGreater(stats["changed_p5"], 0)
                rows, cols = np.where(changed_clean | changed_p5)
                self.assertTrue(np.all((rows >= e["y"].min() - 20) &
                                       (rows <= e["y"].max() + 20)))
                self.assertTrue(np.all(np.abs(cols % W - 800) <= 160))
                for value, saved in ((now.rgb, snap[0]), (now.gray, snap[1]),
                                     (now.depth, snap[2]), (code, snap[3])):
                    np.testing.assert_array_equal(value, saved)
                for key in e:
                    np.testing.assert_array_equal(e[key], snap[4][key])
                for key in donors:
                    np.testing.assert_array_equal(donors[key], snap[6][key])
                np.testing.assert_array_equal(p4, snap[5])
                for old, saved in zip(past, snap[7]):
                    for value, before in zip((old.rgb, old.gray, old.depth), saved):
                        np.testing.assert_array_equal(value, before)
                pick = np.flatnonzero(changed_clean | changed_p5)[:8]
                prow, pcol = pick // (2 * W), pick % (2 * W)
                assert len(prow)
                new_donors = dict(row=prow.astype("i8"), col=pcol.astype("i8"),
                                  age=np.zeros(len(prow), "i4"))
                c2, p5_2, m2, _ = Renderer().render(
                    now, code, e, p4, new_donors, past, False)
                self.check_views(c2, p5_2, p4, m2)
                self.assertTrue(mask[prow, pcol].all())
                self.assertFalse(m2[prow, pcol].any())
                np.testing.assert_array_equal(c2[prow, pcol], p4[prow, pcol])
                np.testing.assert_array_equal(p5_2[prow, pcol], p4[prow, pcol])
    def test_cut_with_past_matches_fresh(self):
        a, b = ramp_case(1), ramp_case(-1)
        renderer = Renderer()
        renderer.render(a[0], a[1], a[2], a[3], a[4], a[5], False)
        p4 = b[3]
        cut = renderer.render(b[0], b[1], b[2], p4, b[4], [a[0], a[0]], True)
        fresh = Renderer()
        fresh_cut = fresh.render(b[0], b[1], b[2], p4, b[4], [], True)
        for result in (cut, fresh_cut):
            self.check_views(result[0], result[1], p4, result[2])
            np.testing.assert_array_equal(result[0], p4)
            np.testing.assert_array_equal(result[1], p4)
            self.assertFalse(result[2].any())
            self.assertEqual((result[3]["candidates"], result[3]["accepted"],
                              result[3]["changed_clean"], result[3]["changed_p5"]),
                             (0, 0, 0, 0))
        for left, right in zip(cut[:3], fresh_cut[:3]):
            np.testing.assert_array_equal(left, right)
        for key in ("candidates", "accepted", "changed_clean", "changed_p5"):
            self.assertEqual(cut[3][key], fresh_cut[3][key])
        next_args = (a[0], a[1], a[2], a[3], a[4], [b[0], b[0]], False)
        next_warm = renderer.render(*next_args)
        next_fresh = fresh.render(*next_args)
        for left, right in zip(next_warm[:3], next_fresh[:3]):
            np.testing.assert_array_equal(left, right)
        for key in ("candidates", "accepted", "changed_clean", "changed_p5"):
            self.assertEqual(next_warm[3][key], next_fresh[3][key])
        self.assertTrue(next_warm[2].any())
        self.assertGreater(next_warm[3]["changed_clean"], 0)
        self.assertGreater(next_warm[3]["changed_p5"], 0)
    def test_duplicated_conflicting_sites_fail_closed(self):
        now, code, e, p4, donors, past = ramp_case(1)
        n = len(e["x"])
        dup = {k: np.concatenate([v, v]) for k, v in e.items()}
        dup["near"][n:] += .02; dup["far"][n:] -= .02
        clean, p5, mask, stats = Renderer().render(
            now, code, dup, p4, donors, past, False)
        self.check_views(clean, p5, p4, mask)
        np.testing.assert_array_equal(clean, p4)
        np.testing.assert_array_equal(p5, p4)
        self.assertFalse(mask.any())
        self.check_stats(stats)
        self.assertEqual((stats["accepted"], stats["changed_clean"],
                          stats["changed_p5"]), (0, 0, 0))
if __name__ == "__main__":
    unittest.main()
