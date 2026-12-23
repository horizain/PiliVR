"""Contract tests for the motion-compensating background Anchor."""
import json
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da2_background_test import (  # noqa: E402
    H, W, ROWS, KEYS, fixture, decode, snap, assert_snap, empty_edge)
from da2_background_motion import Anchor  # noqa: E402


class BackgroundMotionAnchor(unittest.TestCase):
    def result(self, f, spatial, temporal, stats):
        code = f["code"]
        for out in (spatial, temporal):
            self.assertEqual(out.shape, code.shape)
            self.assertEqual(out.dtype, np.uint16)
        json.dumps(stats)
        for k in KEYS:
            self.assertIn(k, stats)
            self.assertIs(type(stats[k]), int)
            self.assertGreaterEqual(stats[k], 0)
        self.assertEqual(stats["edges"], len(f["e"]["x"]))
        self.assertEqual(stats["spatial_pixels"], int((spatial != code).sum()))
        self.assertEqual(stats["temporal_pixels"], int((temporal != code).sum()))

    def geometry(self, f, out, *, edits=True):
        code, eye, sign, x0 = f["code"], f["eye"], f["sign"], f["x0"]
        changed = out != code
        if edits:
            self.assertTrue(changed.any())
        else:
            self.assertFalse(changed.any())
        other = (1 - eye) * W
        np.testing.assert_array_equal(out[:, other:other + W], code[:, other:other + W])
        keep = np.ones(H, dtype=bool)
        keep[ROWS] = False
        np.testing.assert_array_equal(out[keep], code[keep])
        u0 = decode(code, ROWS, eye)
        u1 = decode(out, ROWS, eye)
        if edits:
            ch = changed[ROWS][:, eye * W:(eye + 1) * W]
            self.assertFalse((ch & ((u0 - x0) * sign >= -.25)).any())
            self.assertTrue(((x0 - u0[ch]) * sign > .25).all())
            self.assertTrue(((x0 - u1[ch]) * sign > 0).all())
        du = np.diff(u1, axis=1)
        self.assertTrue(((du >= .5 - .01) & (du <= 2 + .01)).all())

    def test_near_disparity_motion_correction(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0 = fixture(sign, near=11.0)
                f1 = fixture(sign, near=14.0)
                self.assertEqual(f0["far"], f1["far"])
                self.assertEqual(f0["x0"], f1["x0"])
                np.testing.assert_array_equal(f0["now"].rgb, f1["now"].rgb)
                np.testing.assert_array_equal(f0["now"].depth, f1["now"].depth)
                s0, s1 = snap(f0), snap(f1)
                a = Anchor()
                sp0, tp0, st0 = a.process(f0["now"], f0["code"], f0["e"], 0)
                self.result(f0, sp0, tp0, st0)
                self.geometry(f0, sp0)
                self.geometry(f0, tp0, edits=False)
                np.testing.assert_array_equal(tp0, f0["code"])
                self.assertEqual(st0["temporal_pixels"], 0)
                self.assertEqual(st0["history"], 0)
                sp0c, tp0c = sp0.copy(), tp0.copy()
                sp1, tp1, st1 = a.process(f1["now"], f1["code"], f1["e"], 1)
                self.result(f1, sp1, tp1, st1)
                self.geometry(f1, sp1)
                self.geometry(f1, tp1)
                self.assertGreater(st1["temporal_pixels"], 0)
                np.testing.assert_array_equal(sp0, sp0c)
                np.testing.assert_array_equal(tp0, tp0c)
                assert_snap(f0, s0)
                assert_snap(f1, s1)
                u0 = decode(f1["code"], ROWS, f1["eye"])
                us = decode(sp1, ROWS, f1["eye"])
                ut = decode(tp1, ROWS, f1["eye"])
                q = np.arange(W, dtype="f")
                far_u = (q - sign * f1["far"])[None, :]
                ch = (tp1 != f1["code"])[ROWS][:, f1["eye"] * W:(f1["eye"] + 1) * W]
                before = np.abs(u0 - far_u)
                after = np.abs(ut - far_u)
                self.assertLess(float(after[ch].mean()), float(before[ch].mean()))
                self.assertGreater(float(before[ch].mean() - after[ch].mean()), 1e-3)
                ds = sign * (us - u0)
                dt = sign * (ut - u0)
                self.assertTrue((dt >= -.02).all())
                self.assertTrue((dt <= ds + .02).all())

    def test_first_gap_cut_and_missing_support(self):
        f0 = fixture(1, near=11.0)
        f1 = fixture(1, near=14.0)
        a = Anchor()
        sp, tp, st = a.process(f0["now"], f0["code"], f0["e"], 10)
        self.result(f0, sp, tp, st)
        np.testing.assert_array_equal(tp, f0["code"])
        self.assertEqual(st["temporal_pixels"], 0)
        self.assertEqual(st["history"], 0)

        gap = Anchor()
        gap.process(f0["now"], f0["code"], f0["e"], 10)
        out = gap.process(f1["now"], f1["code"], f1["e"], 12)
        fresh = Anchor().process(f1["now"], f1["code"], f1["e"], 12)
        self.result(f1, *out)
        np.testing.assert_array_equal(out[1], f1["code"])
        self.assertEqual(out[2]["temporal_pixels"], 0)
        for x, y in zip(out[:2], fresh[:2]):
            np.testing.assert_array_equal(x, y)
        for k in KEYS:
            self.assertEqual(out[2][k], fresh[2][k])

        cut = Anchor()
        cut.process(f0["now"], f0["code"], f0["e"], 10)
        out = cut.process(f1["now"], f1["code"], f1["e"], 11, cut=True)
        fresh = Anchor().process(f1["now"], f1["code"], f1["e"], 11, cut=True)
        self.result(f1, *out)
        np.testing.assert_array_equal(out[1], f1["code"])
        for x, y in zip(out[:2], fresh[:2]):
            np.testing.assert_array_equal(x, y)
        for k in KEYS:
            self.assertEqual(out[2][k], fresh[2][k])

        missing = Anchor()
        missing.process(f0["now"], f0["code"], f0["e"], 10)
        e = empty_edge()
        out = missing.process(f1["now"], f1["code"], e, 11)
        self.result(dict(f1, e=e), *out)
        np.testing.assert_array_equal(out[0], f1["code"])
        np.testing.assert_array_equal(out[1], f1["code"])
        self.assertEqual(out[2]["temporal_pixels"], 0)
        out = missing.process(f1["now"], f1["code"], f1["e"], 12)
        self.result(f1, *out)
        np.testing.assert_array_equal(out[1], f1["code"])
        self.assertEqual(out[2]["temporal_pixels"], 0)

    def test_causal_and_stable_repeats(self):
        frames = [fixture(1, near=11.0), fixture(1, near=14.0)]
        a = Anchor()
        prefix = []
        for i, f in enumerate(frames):
            out = a.process(f["now"], f["code"], f["e"], 20 + i)
            self.result(f, *out)
            prefix.append((out[0].copy(), out[1].copy(), dict(out[2])))
        b = Anchor()
        for i, f in enumerate(frames):
            out = b.process(f["now"], f["code"], f["e"], 20 + i)
            np.testing.assert_array_equal(out[0], prefix[i][0])
            np.testing.assert_array_equal(out[1], prefix[i][1])
            for k in KEYS:
                self.assertEqual(out[2][k], prefix[i][2][k])

        f = fixture(1, near=11.0)
        c = Anchor()
        first = c.process(f["now"], f["code"], f["e"], 3)
        same = c.process(f["now"], f["code"], f["e"], 3)
        for x, y in zip(first[:2], same[:2]):
            np.testing.assert_array_equal(x, y)
        for k in KEYS:
            self.assertEqual(first[2][k], same[2][k])
        nxt = c.process(f["now"], f["code"], f["e"], 4)
        self.result(f, *nxt)
        self.geometry(f, nxt[0])
        self.geometry(f, nxt[1], edits=False)
        np.testing.assert_array_equal(nxt[0], first[0])
        np.testing.assert_array_equal(nxt[1], f["code"])
        self.assertEqual(nxt[2]["temporal_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
