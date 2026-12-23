"""Synthetic visible-background contract tests for the offline Anchor."""
from functools import lru_cache
from pathlib import Path
import json
import sys
import unittest

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from da2_background import Anchor  # noqa: E402
from da2_history import H, W, Source, edges  # noqa: E402

ROWS = np.arange(400, 436)
X0 = 900
DF, DN = 5.0, 13.0
SPAN = (-32.0, 10.0)
KEYS = ("edges", "proposed", "history", "spatial_pixels", "temporal_pixels")
FIELDS = ("x", "y", "s", "eye", "front", "back", "near", "far", "gap")


@lru_cache(maxsize=1)
def _background():
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.empty((H, W, 3), "f")
    rgb[..., 0] = 128 + 70 * np.sin(xx * 2 * np.pi / 67 + yy * .03)
    rgb[..., 1] = 128 + 70 * np.sin(xx * 2 * np.pi / 89 + 1 + yy * .02)
    rgb[..., 2] = 128 + 60 * np.sin(xx * 2 * np.pi / 113 + 2 - yy * .015)
    return np.rint(rgb).clip(0, 255).astype("u1")


def enc(disp):
    return np.rint((np.asarray(disp, "f") / 192 + .5) * 65535).clip(0, 65535).astype("u2")


def shift(sign, q_far, far=DF, near=DN):
    q = np.arange(W, dtype="f")
    r = (q - q_far) * sign
    t = np.clip((r - SPAN[0]) / (SPAN[1] - SPAN[0]), 0, 1)
    return far + (near - far) * (t * t * (3 - 2 * t))


def fixture(sign, *, x0=X0, far=DF, near=DN):
    rgb = _background().copy()
    depth = np.full((H, W), .50, "f")
    if sign > 0:
        rgb[:, x0:] = (250, 5, 5)
        depth[ROWS, x0:] = .80
    else:
        rgb[:, :x0] = (5, 250, 250)
        depth[ROWS, :x0] = .80
    eye = 0 if sign > 0 else 1
    q_far = x0 + sign * far
    d = shift(sign, q_far, far, near)
    code = np.full((H, 2 * W), int(enc(0)), "u2")
    code[ROWS, eye * W:(eye + 1) * W] = enc(-sign * d)[None, :]
    now = Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), depth)
    return dict(now=now, code=code, e=edges(now, code), x0=float(x0), eye=eye,
                sign=sign, far=float(far), near=float(near), q_far=float(q_far))


def empty_edge():
    return {k: np.empty(0, "f" if k in ("x", "front", "back", "near", "far", "gap") else "i8")
            for k in FIELDS}


def decode(code, rows, eye):
    c = code[rows, eye * W:(eye + 1) * W].astype("f")
    return np.arange(W, dtype="f")[None, :] + (c / 65535 - .5) * 192


def snap(f):
    return (f["code"].copy(), f["now"].rgb.copy(), f["now"].gray.copy(),
            f["now"].depth.copy(), {k: v.copy() for k, v in f["e"].items()})


def assert_snap(f, s):
    np.testing.assert_array_equal(f["code"], s[0])
    np.testing.assert_array_equal(f["now"].rgb, s[1])
    np.testing.assert_array_equal(f["now"].gray, s[2])
    np.testing.assert_array_equal(f["now"].depth, s[3])
    for k, v in s[4].items():
        np.testing.assert_array_equal(f["e"][k], v)


class BackgroundAnchor(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)

    def check_result(self, f, spatial, temporal, stats):
        code = f["code"]
        self.assertEqual(spatial.shape, code.shape)
        self.assertEqual(temporal.shape, code.shape)
        self.assertEqual(spatial.dtype, np.uint16)
        self.assertEqual(temporal.dtype, np.uint16)
        json.dumps(stats)
        for k in KEYS:
            self.assertIn(k, stats)
            self.assertIs(type(stats[k]), int)
            self.assertGreaterEqual(stats[k], 0)
        self.assertEqual(stats["edges"], len(f["e"]["x"]))
        self.assertEqual(stats["spatial_pixels"], int((spatial != code).sum()))
        self.assertEqual(stats["temporal_pixels"], int((temporal != code).sum()))

    def check_geometry(self, f, out, *, edits=True):
        code, eye, sign, x0 = f["code"], f["eye"], f["sign"], f["x0"]
        changed = out != code
        if edits:
            self.assertTrue(changed.any())
        other = (1 - eye) * W
        np.testing.assert_array_equal(out[:, other:other + W], code[:, other:other + W])
        keep = np.ones(H, dtype=bool)
        keep[ROWS] = False
        np.testing.assert_array_equal(out[keep], code[keep])
        ch = changed[ROWS][:, eye * W:(eye + 1) * W]
        u0, u1 = decode(code, ROWS, eye), decode(out, ROWS, eye)
        q = np.arange(W, dtype="f")
        r = (q - f["q_far"]) * sign
        far_u = (q - sign * f["far"])[None, :]
        self.assertFalse((ch & ((u0 - x0) * sign >= -.25)).any())
        self.assertTrue(((x0 - u0[ch]) * sign > .25).all())
        self.assertTrue(((x0 - u1[ch]) * sign > 0).all())
        stable = r <= -32
        self.assertFalse((ch & stable).any())
        near0 = (far_u - u0) * sign
        near1 = (far_u - u1) * sign
        self.assertTrue((near1[ch] >= -.75).all())
        self.assertTrue((near1[ch] <= near0[ch] + .75).all())
        du = np.diff(u1, axis=1)
        self.assertTrue(((du >= .5 - .01) & (du <= 2 + .01)).all())

    def check_toward(self, f, out):
        u0, u1 = decode(f["code"], ROWS, f["eye"]), decode(out, ROWS, f["eye"])
        q = np.arange(W, dtype="f")
        r = (q - f["q_far"]) * f["sign"]
        probe = (r >= -27) & (r <= -6)
        far_u = (q - f["sign"] * f["far"])[None, :]
        before = float(np.abs(u0 - far_u)[:, probe].mean())
        after = float(np.abs(u1 - far_u)[:, probe].mean())
        self.assertGreater(before, 1.5)
        self.assertLess(after, before * .75)
        self.assertGreater(before - after, .5)

    def same_result(self, f, a, b):
        s, t, st = a
        self.check_result(f, s, t, st)
        np.testing.assert_array_equal(s, b[0])
        np.testing.assert_array_equal(t, b[1])
        for k in KEYS:
            self.assertEqual(st[k], b[2][k])

    def test_empty_evidence_is_noop(self):
        f = fixture(1)
        s0 = snap(f)
        e = empty_edge()
        spatial, temporal, stats = Anchor().process(f["now"], f["code"], e, 0)
        np.testing.assert_array_equal(spatial, f["code"])
        np.testing.assert_array_equal(temporal, f["code"])
        self.check_result(dict(f, e=e), spatial, temporal, stats)
        for k in KEYS:
            self.assertEqual(stats[k], 0)
        assert_snap(f, s0)

    def test_both_directions_edit_visible_background(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                self.assertEqual(len(f["e"]["x"]), len(ROWS))
                self.assertGreaterEqual(
                    float(np.diff(decode(f["code"], ROWS, f["eye"]), axis=1).min()), .70)
                s0 = snap(f)
                a = Anchor()
                spatial0, temporal0, stats0 = a.process(f["now"], f["code"], f["e"], 0)
                self.check_result(f, spatial0, temporal0, stats0)
                self.check_geometry(f, spatial0)
                self.check_toward(f, spatial0)
                for i in (1, 2):
                    spatial, temporal, stats = a.process(f["now"], f["code"], f["e"], i)
                self.check_result(f, spatial, temporal, stats)
                for out in (spatial, temporal):
                    self.check_geometry(f, out)
                    self.check_toward(f, out)
                self.assertGreater(stats["proposed"], 0)
                self.assertGreater(stats["spatial_pixels"], len(ROWS) * 4)
                self.assertGreater(stats["temporal_pixels"], len(ROWS) * 4)
                assert_snap(f, s0)

    def test_freeze_matches_spatial_without_drift(self):
        f = fixture(1)
        s0 = snap(f)
        a = Anchor()
        first = prev_t = prev_h = None
        for i in range(16):
            spatial, temporal, stats = a.process(f["now"], f["code"], f["e"], i)
            self.check_result(f, spatial, temporal, stats)
            if first is None:
                first = spatial.copy()
            else:
                np.testing.assert_array_equal(spatial, first)
            if i == 15:
                np.testing.assert_array_equal(temporal, spatial)
                np.testing.assert_array_equal(temporal, prev_t)
                self.assertEqual(stats["temporal_pixels"], stats["spatial_pixels"])
                self.assertEqual(stats["history"], prev_h)
            prev_t, prev_h = temporal.copy(), stats["history"]
        assert_snap(f, s0)

    def test_gap_cut_and_reset_clear_history(self):
        f0 = fixture(1, x0=900, far=DF)
        f1 = fixture(1, x0=912, far=DF + .6)
        f2 = fixture(1, x0=924, far=DF - .3)
        a = Anchor()
        a.process(f0["now"], f0["code"], f0["e"], 10)
        b = Anchor()
        self.same_result(f1, a.process(f1["now"], f1["code"], f1["e"], 15),
                         b.process(f1["now"], f1["code"], f1["e"], 15))
        self.same_result(f2, a.process(f2["now"], f2["code"], f2["e"], 16),
                         b.process(f2["now"], f2["code"], f2["e"], 16))
        c = Anchor()
        c.process(f0["now"], f0["code"], f0["e"], 20)
        d = Anchor()
        self.same_result(f1, c.process(f1["now"], f1["code"], f1["e"], 21, cut=True),
                         d.process(f1["now"], f1["code"], f1["e"], 21, cut=True))
        self.same_result(f2, c.process(f2["now"], f2["code"], f2["e"], 22),
                         d.process(f2["now"], f2["code"], f2["e"], 22))

    def test_moving_step_history_is_causal_limited_and_stale_free(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                frames = [fixture(sign, x0=X0 + sign * 12 * i,
                                  far=DF + (.3 if i % 2 == 0 else -.3))
                          for i in range(5)]
                s0 = snap(frames[0])
                anchor = Anchor()
                first = None
                prefix = []
                history_effect = False
                for i, f in enumerate(frames):
                    spatial, temporal, stats = anchor.process(
                        f["now"], f["code"], f["e"], 100 + i)
                    if i:
                        solo = Anchor().process(f["now"], f["code"], f["e"], 100 + i)
                        history_effect |= (not np.array_equal(temporal, solo[1]) or
                                           not np.array_equal(temporal, spatial))
                    self.check_result(f, spatial, temporal, stats)
                    self.check_geometry(f, spatial)
                    self.check_toward(f, spatial)
                    if stats["temporal_pixels"]:
                        self.check_geometry(f, temporal)
                        self.check_toward(f, temporal)
                    else:
                        self.check_geometry(f, temporal, edits=False)
                    self.assertGreater(stats["spatial_pixels"], len(ROWS) * 4)
                    if i == 0:
                        first = (spatial, temporal, spatial.copy(), temporal.copy())
                    if i < 2:
                        prefix.append((spatial.copy(), temporal.copy()))
                self.assertTrue(history_effect)
                np.testing.assert_array_equal(first[0], first[2])
                np.testing.assert_array_equal(first[1], first[3])
                causal = Anchor()
                for i, f in enumerate(frames[:2]):
                    spatial, temporal, _ = causal.process(
                        f["now"], f["code"], f["e"], 100 + i)
                    np.testing.assert_array_equal(spatial, prefix[i][0])
                    np.testing.assert_array_equal(temporal, prefix[i][1])
                s_last = snap(frames[-1])
                gone = _background().copy()
                depth = np.full((H, W), .50, "f")
                now = Source(gone, cv.cvtColor(gone, cv.COLOR_RGB2GRAY), depth)
                code = frames[-1]["code"]
                e = edges(now, code)
                self.assertEqual(len(e["x"]), 0)
                spatial, temporal, stats = anchor.process(now, code, e, 100 + len(frames))
                np.testing.assert_array_equal(spatial, code)
                np.testing.assert_array_equal(temporal, code)
                for k in ("edges", "proposed", "spatial_pixels", "temporal_pixels"):
                    self.assertEqual(stats[k], 0)
                assert_snap(frames[0], s0)
                assert_snap(frames[-1], s_last)
                del frames, prefix, first, s0, s_last


    def test_single_row_edge_is_noop(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                one = {k: v[:1] for k, v in f["e"].items()}
                s0 = snap(f)
                spatial, temporal, stats = Anchor().process(
                    f["now"], f["code"], one, 0)
                np.testing.assert_array_equal(spatial, f["code"])
                np.testing.assert_array_equal(temporal, f["code"])
                self.check_result(dict(f, e=one), spatial, temporal, stats)
                self.assertEqual(stats["spatial_pixels"], 0)
                self.assertEqual(stats["temporal_pixels"], 0)
                assert_snap(f, s0)

    def test_missing_evidence_clears_maps_without_stale_cache(self):
        for sign in (1, -1):
            f0 = fixture(sign, x0=X0, far=DF)
            f1 = fixture(sign, x0=X0 + sign * 6, far=DF + .15)
            s0 = snap(f1)
            for delta in (0, 1):
                for cut in (False, True):
                    with self.subTest(sign=sign, delta=delta, cut=cut):
                        a = Anchor()
                        a.process(f0["now"], f0["code"], f0["e"], 10)
                        s1, t1, _ = a.process(
                            f1["now"], f1["code"], f1["e"], 11)
                        self.assertFalse(np.array_equal(t1, s1))
                        e = empty_edge()
                        s, t, st = a.process(
                            f1["now"], f1["code"], e, 11 + delta, cut=cut)
                        np.testing.assert_array_equal(s, f1["code"])
                        np.testing.assert_array_equal(t, f1["code"])
                        self.check_result(dict(f1, e=e), s, t, st)
                        for k in KEYS:
                            self.assertEqual(st[k], 0)
                        got = a.process(
                            f1["now"], f1["code"], f1["e"], 12 + delta)
                        fresh = Anchor().process(
                            f1["now"], f1["code"], f1["e"], 12 + delta)
                        self.same_result(f1, got, fresh)
            assert_snap(f1, s0)

    def test_all_cutoff_transitions(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0 = fixture(sign, x0=X0, far=DF)
                f1 = fixture(sign, x0=X0 + sign * 12, far=DF + .3)
                fresh = {
                    True: Anchor().process(f0["now"], f0["code"], f0["e"], 100),
                    False: Anchor().process(f1["now"], f1["code"], f1["e"], 101),
                }
                for prev_cut in (False, True):
                    for delta in (0, 1, 2):
                        for cut in (False, True):
                            for same in (False, True):
                                with self.subTest(prev_cut=prev_cut, delta=delta,
                                                  cut=cut, same=same):
                                    a = Anchor()
                                    a.process(f0["now"], f0["code"], f0["e"], 100,
                                              cut=prev_cut)
                                    f = f0 if same else f1
                                    got = a.process(
                                        f["now"], f["code"], f["e"], 100 + delta,
                                        cut=cut)
                                    if not same and delta == 1 and not cut:
                                        self.check_result(f, *got)
                                        np.testing.assert_array_equal(
                                            got[0], fresh[False][0])
                                        self.assertFalse(np.array_equal(got[1], got[0]))
                                        self.assertGreater(got[2]["history"], 0)
                                    else:
                                        self.same_result(f, got, fresh[same])
                a = Anchor()
                a.process(f0["now"], f0["code"], f0["e"], 100)
                hist = a.process(f1["now"], f1["code"], f1["e"], 101)
                self.assertFalse(np.array_equal(hist[1], hist[0]))
                for idx in (101, 102):
                    cached = a.process(f1["now"], f1["code"], f1["e"], idx)
                    self.same_result(f1, cached, hist)
                cut = a.process(f1["now"], f1["code"], f1["e"], 102, cut=True)
                self.same_result(f1, cut, fresh[False])

    def test_static_background_translating_foreground_stability(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f0 = fixture(sign, x0=X0, far=DF)
                f1 = fixture(sign, x0=X0 + sign * 6, far=DF + .15)
                a = Anchor()
                _, t0, _ = a.process(f0["now"], f0["code"], f0["e"], 10)
                spatial, temporal, stats = a.process(
                    f1["now"], f1["code"], f1["e"], 11)
                self.check_result(f1, spatial, temporal, stats)
                self.check_geometry(f1, spatial)
                self.check_geometry(f1, temporal)
                eye = slice(f1["eye"] * W, (f1["eye"] + 1) * W)
                sup0 = (t0 != f0["code"])[ROWS][:, eye]
                sup1 = (temporal != f1["code"])[ROWS][:, eye]
                update = (temporal != spatial)[ROWS][:, eye] & sup0 & sup1
                self.assertTrue(update.any())
                base = decode(f1["code"], ROWS, f1["eye"])
                sp = decode(spatial, ROWS, f1["eye"])
                tm = decode(temporal, ROWS, f1["eye"])
                last = decode(t0, ROWS, f1["eye"])
                self.assertTrue(((sp - base) != (tm - base))[update].all())
                self.assertTrue((np.abs(tm - last)[update] <
                                 np.abs(sp - last)[update]).all())
                for out in (spatial, temporal):
                    changed = (out != f1["code"])[ROWS][:, eye]
                    self.assertFalse(
                        (changed & ((base - f1["x0"]) * sign >= -.25)).any())


if __name__ == "__main__":
    unittest.main()
