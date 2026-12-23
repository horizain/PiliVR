"""Contract tests for the continuity background Anchor."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da2_background_test import (  # noqa: E402
    H, W, ROWS, KEYS, fixture, decode, snap, assert_snap, empty_edge)
from da2_background_continuity import Anchor  # noqa: E402
from da2_background_motion import Anchor as MotionAnchor  # noqa: E402

class BackgroundContinuityAnchor(unittest.TestCase):
    def check(self, f, spatial, temporal, stats):
        code = f["code"]
        for out in (spatial, temporal):
            self.assertEqual((out.shape, out.dtype), (code.shape, np.uint16))
        for k in KEYS:
            self.assertIn(k, stats); self.assertIs(type(stats[k]), int)
            self.assertGreaterEqual(stats[k], 0)
        self.assertEqual(stats["edges"], len(f["e"]["x"]))
        self.assertEqual(stats["spatial_pixels"], int((spatial != code).sum()))
        self.assertEqual(stats["temporal_pixels"], int((temporal != code).sum()))

    def geometry(self, f, out, *, edits=True, spatial=None, cap=True):
        code, eye, sign, x0 = f["code"], f["eye"], f["sign"], f["x0"]
        changed = out != code; self.assertEqual(bool(changed.any()), edits)
        other = (1 - eye) * W
        np.testing.assert_array_equal(out[:, other:other + W], code[:, other:other + W])
        keep = np.ones(H, dtype=bool); keep[ROWS] = False
        np.testing.assert_array_equal(out[keep], code[keep])
        u0, u1 = decode(code, ROWS, eye), decode(out, ROWS, eye)
        ch = changed[ROWS][:, eye * W:(eye + 1) * W]
        if edits:
            self.assertFalse((ch & ((u0 - x0) * sign >= -.25)).any())
            self.assertTrue(((x0 - u0[ch]) * sign > .25).all())
            self.assertTrue(((x0 - u1[ch]) * sign > 0).all())
        du = np.diff(u1, axis=1)
        self.assertTrue(((du >= .49) & (du <= 2.01)).all())
        if spatial is not None:
            us = decode(spatial, ROWS, eye); dt = sign * (u1 - u0)
            self.assertTrue((dt >= -.02).all())
            self.assertTrue((np.abs(u1 - u0) <= 1.02).all())
            self.assertTrue((dt[ch] > 0).all())
            if cap:
                self.assertTrue((dt <= np.abs(us - u0) + .02).all())

    def step(self, anchor, f, index, *, cut=False, edits=True, spatial=False,
             cap=True):
        out = anchor.process(f["now"], f["code"], f["e"], index, cut)
        self.check(f, *out)
        self.geometry(f, out[0])
        self.geometry(f, out[1], edits=edits,
                      spatial=out[0] if spatial else None, cap=cap)
        ref = MotionAnchor().process(f["now"], f["code"], f["e"], index, cut)[0]
        np.testing.assert_array_equal(out[0], ref)
        return out

    def same(self, f, got, want):
        self.check(f, *got)
        for a, b in zip(got[:2], want[:2]):
            np.testing.assert_array_equal(a, b)
        for k in KEYS:
            self.assertEqual(got[2][k], want[2][k])

    def test_temporal_contract(self):
        for sign in (1, -1):
            f0, f1, f2 = (fixture(sign, near=n) for n in (11.0, 14.0, 13.9))
            s0, s1, s2 = snap(f0), snap(f1), snap(f2)
            self.assertEqual((f0["far"], f0["x0"]), (f1["far"], f1["x0"]))
            np.testing.assert_array_equal(f0["now"].rgb, f1["now"].rgb)
            np.testing.assert_array_equal(f0["now"].depth, f1["now"].depth)
            a = Anchor()
            sp0, tp0, st0 = self.step(a, f0, 0, edits=False)
            self.assertEqual((st0["temporal_pixels"], st0["history"]), (0, 0))
            sp1, tp1, st1 = self.step(a, f1, 1, spatial=True)
            self.assertGreater(st1["temporal_pixels"], 0)
            for index in (1, 2):
                same = a.process(f1["now"], f1["code"], f1["e"], index)
                self.check(f1, *same)
                for x, y in zip(same[:2], (sp1, tp1)):
                    np.testing.assert_array_equal(x, y)
            b = Anchor()
            rp0, rt0, rst0 = self.step(b, f1, 0, edits=False)
            self.assertEqual((rst0["temporal_pixels"], rst0["history"]), (0, 0))
            rp1, rt1, rst1 = self.step(b, f0, 1, edits=False)
            self.assertEqual((rst1["temporal_pixels"], rst1["history"]), (0, 0))
            c = Anchor()
            outs = [self.step(c, f0, 10, edits=False),
                    self.step(c, f1, 11, spatial=True),
                    self.step(c, f2, 12, spatial=True, cap=False)]
            self.assertGreater(outs[1][2]["temporal_pixels"], 0)
            self.assertGreater(outs[2][2]["temporal_pixels"], 0)
            for f, s in zip((f0, f1, f2), (s0, s1, s2)):
                assert_snap(f, s)

    def test_reset_and_counters(self):
        for sign in (1, -1):
            f0, f1 = fixture(sign, near=11.0), fixture(sign, near=14.0)
            s0, s1 = snap(f0), snap(f1)
            a = Anchor()
            a.process(f0["now"], f0["code"], f0["e"], 10)
            sp, tp, st = a.process(f1["now"], f1["code"], f1["e"], 11)
            self.check(f1, sp, tp, st); self.assertGreater(st["temporal_pixels"], 0)
            out = a.process(f1["now"], f1["code"], f1["e"], 12, cut=True)
            fresh = Anchor().process(f1["now"], f1["code"], f1["e"], 12, cut=True)
            self.same(f1, out, fresh)
            np.testing.assert_array_equal(out[1], f1["code"])
            b = Anchor()
            b.process(f0["now"], f0["code"], f0["e"], 10)
            b.process(f1["now"], f1["code"], f1["e"], 11)
            out = b.process(f1["now"], f1["code"], f1["e"], 13)
            fresh = Anchor().process(f1["now"], f1["code"], f1["e"], 13)
            self.same(f1, out, fresh)
            np.testing.assert_array_equal(out[1], f1["code"])
            c = Anchor()
            c.process(f0["now"], f0["code"], f0["e"], 10)
            c.process(f1["now"], f1["code"], f1["e"], 11)
            e = empty_edge()
            out = c.process(f1["now"], f1["code"], e, 12)
            self.check(dict(f1, e=e), *out)
            for arr in out[:2]:
                np.testing.assert_array_equal(arr, f1["code"])
            for k in KEYS:
                self.assertEqual(out[2][k], 0)
            out = c.process(f1["now"], f1["code"], f1["e"], 13)
            fresh = Anchor().process(f1["now"], f1["code"], f1["e"], 13)
            self.same(f1, out, fresh)
            assert_snap(f0, s0); assert_snap(f1, s1)


if __name__ == "__main__":
    unittest.main()
