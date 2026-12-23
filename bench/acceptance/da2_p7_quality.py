"""Host-only P7 checks on synthetic E4 518 reveal steps."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

from da2_history import H, W, Source, project, rgb_samples  # noqa: E402
from da2_p7 import Renderer  # noqa: E402

ROWS = np.arange(400, 424)
X0 = 900
DF, DN = 8.0, 20.0


def enc(disp):
    return np.rint((np.asarray(disp, "f") / 192 + .5) * 65535).clip(0, 65535).astype("u2")


def sample(rgb, x, y):
    x = np.clip(np.asarray(x, "f"), 0, W - 1.001)
    y = np.asarray(y, "f")
    flat = rgb_samples(rgb, x.ravel(), y.ravel())
    return np.rint(flat).clip(0, 255).astype("u1").reshape(x.shape + (3,))


def fixture(sign):
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.empty((H, W, 3), "f")
    rgb[..., 0] = 128 + 80 * np.sin(xx * 2 * np.pi / 11 + yy * .03)
    rgb[..., 1] = 128 + 80 * np.sin(xx * 2 * np.pi / 17 + 1 + yy * .02)
    rgb[..., 2] = 128 + 70 * np.sin(xx * 2 * np.pi / 23 + 2 - yy * .015)
    rgb = np.rint(rgb).clip(0, 255).astype("u1")
    if sign > 0:
        rgb[:, X0:] = (220, 40, 20)
    else:
        rgb[:, :X0] = (20, 200, 100)
    depth = np.full((H, W), .50, "f")
    if sign > 0:
        depth[:, X0:] = .80
    else:
        depth[:, :X0] = .80
    now = Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), depth)

    eye = 0 if sign > 0 else 1
    code = np.full((H, 2 * W), enc(0), "u2")
    q = np.arange(W, dtype="f")
    q_far = X0 + sign * DF
    d = (q_far - q) * sign
    t = np.clip((27.0 - d) / (27.0 - 3.0), 0, 1)
    disp = DF + (DN - DF) * t * t * (3 - 2 * t)
    code[ROWS, eye * W:(eye + 1) * W] = enc(-sign * disp)[None, :]

    orig = np.full((H, 2 * W, 3), 33, "u1")
    for y in ROWS:
        u = q + (code[y, eye * W:(eye + 1) * W].astype("f") / 65535 - .5) * 192
        orig[y, eye * W:(eye + 1) * W] = sample(rgb, u, np.full(W, float(y)))
        orig[y, (1 - eye) * W:(2 - eye) * W] = rgb[y]

    x = np.full(len(ROWS), float(X0), "f")
    y = ROWS.astype("i8")
    s = np.full(len(ROWS), float(sign), "f")
    e_eye = np.full(len(ROWS), eye, "i8")
    front = project(code, x, y, e_eye)
    back_x = x - s * 40
    back = s * (project(code, back_x, y, e_eye) - back_x)
    e = dict(x=x, y=y, s=s, eye=e_eye, front=front, back=back,
             near=np.full(len(y), .80, "f"), far=np.full(len(y), .50, "f"),
             gap=(front - x) * s - back)
    return dict(now=now, code=code, e=e, orig=orig, q_far=q_far, eye=eye,
                sign=sign, q=q)


def empty_edge():
    return {k: np.empty(0, "f" if k in ("front", "back", "near", "far", "gap") else "i4")
            for k in ("x", "y", "s", "eye", "front", "back", "near", "far", "gap")}


class P7(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)

    def check_contract(self, f, result, mask, stats, result_shape, orig):
        self.assertEqual(result.shape, result_shape)
        self.assertEqual(result.dtype, orig.dtype)
        self.assertEqual(mask.shape, (H, 2 * W))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)).issubset({0, 1}))
        expected = np.any(result != orig, axis=2).astype("u1")
        np.testing.assert_array_equal(mask, expected)
        self.assertTrue(all(isinstance(v, (int, float)) and np.isfinite(v)
                            for v in stats.values()))
        self.assertEqual(stats["edges"], len(f["e"]["x"]))
        self.assertEqual(stats["changed"], int(mask.sum()))

    def test_empty_and_cut_are_byte_exact(self):
        orig = np.full((H, 2 * W, 3), 77, "u1")
        rgb = np.zeros((H, W, 3), "u1")
        now = Source(rgb, np.zeros((H, W), "u1"), np.zeros((H, W), "f"))
        result, mask, stats = Renderer().render(
            now, np.zeros((H, 2 * W), "u2"), empty_edge(), orig, [], False)
        np.testing.assert_array_equal(result, orig)
        self.assertEqual(int(mask.sum()), 0)
        self.assertEqual(stats["edges"], 0)
        self.assertEqual(stats["changed"], 0)
        self.assertTrue(all(v == 0 for v in stats.values()))

        f = fixture(1)
        e0 = {k: v.copy() for k, v in f["e"].items()}
        orig0 = f["orig"].copy()
        result, mask, stats = Renderer().render(
            f["now"], f["code"], f["e"], f["orig"], [f["now"]], True)
        np.testing.assert_array_equal(result, orig0)
        self.assertEqual(int(mask.sum()), 0)
        self.assertEqual(stats["edges"], len(f["e"]["x"]))
        self.assertEqual(stats["changed"], 0)
        self.assertTrue(all(v == 0 for k, v in stats.items() if k != "edges"))
        for k in e0:
            np.testing.assert_array_equal(f["e"][k], e0[k])
        np.testing.assert_array_equal(f["orig"], orig0)

    def test_both_directions_reduce_known_stretch(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                f = fixture(sign)
                now, code, e, orig = f["now"], f["code"], f["e"], f["orig"]
                snap = dict(code=code.copy(), orig=orig.copy(), rgb=now.rgb.copy(),
                            depth=now.depth.copy(),
                            e={k: v.copy() for k, v in e.items()})
                result, mask, stats = Renderer().render(
                    now, code, e, orig, [now], False)
                self.check_contract(f, result, mask, stats, orig.shape, orig)
                self.assertGreater(stats["changed"], 0)
                self.assertGreater(stats["compressed"], 0)
                self.assertGreater(stats["far_ok"], 0)
                self.assertGreater(stats["supported"], 0)
                np.testing.assert_array_equal(code, snap["code"])
                np.testing.assert_array_equal(orig, snap["orig"])
                np.testing.assert_array_equal(now.rgb, snap["rgb"])
                np.testing.assert_array_equal(now.depth, snap["depth"])
                for k in e:
                    np.testing.assert_array_equal(e[k], snap["e"][k])

                eye, sign0, qf = f["eye"], f["sign"], f["q_far"]
                rows = ROWS[4:-4]
                qs = np.rint(qf - sign0 * np.arange(6, 27)).astype(int)
                ufar = f["q"][qs] - sign0 * DF
                xx = np.broadcast_to(ufar[None, :], (len(rows), len(qs)))
                yy = np.broadcast_to(rows[:, None].astype("f"), xx.shape)
                ideal = sample(now.rgb, xx, yy)
                old = orig[rows[:, None], eye * W + qs[None, :]]
                new = result[rows[:, None], eye * W + qs[None, :]]
                before = np.abs(old.astype("f") - ideal).mean()
                after = np.abs(new.astype("f") - ideal).mean()
                self.assertGreater(before, 25.0)
                self.assertLess(after, before * .75)
                self.assertGreater(before - after, 15.0)

                # Other eye, unrelated rows and far shoulder stay bit-exact.
                np.testing.assert_array_equal(
                    result[:, (1 - eye) * W:(2 - eye) * W],
                    orig[:, (1 - eye) * W:(2 - eye) * W])
                outside = np.setdiff1d(np.arange(H), ROWS)
                np.testing.assert_array_equal(result[outside], orig[outside])
                if sign0 > 0:
                    shoulder = np.arange(0, int(qf - 55))
                    protected = np.arange(int(qf), W)
                else:
                    shoulder = np.arange(int(qf + 56), W)
                    protected = np.arange(0, int(qf) + 1)
                for cols in (shoulder, protected):
                    np.testing.assert_array_equal(
                        result[np.ix_(rows, eye * W + cols)],
                        orig[np.ix_(rows, eye * W + cols)])
                # Every edit lies on the visible far side near the reveal edge.
                rr, cc = np.where(mask)
                loc = cc - eye * W
                self.assertTrue(np.all(cc // W == eye))
                self.assertTrue(np.all((loc - qf) * (-sign0) > 0))
                self.assertTrue(np.all((loc - qf) * (-sign0) < 30))

    def test_isolated_row_rejected(self):
        f = fixture(1)
        e = {k: v[10:11] for k, v in f["e"].items()}
        result, mask, stats = Renderer().render(
            f["now"], f["code"], e, f["orig"], [], False)
        np.testing.assert_array_equal(result, f["orig"])
        self.assertEqual(int(mask.sum()), 0)
        self.assertGreater(stats["isolated"], 0)
        self.assertEqual(stats["accepted"], 0)
        self.assertEqual(stats["changed"], 0)


if __name__ == "__main__":
    unittest.main()
