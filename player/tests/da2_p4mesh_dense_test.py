"""Regression checks for the dense (>MAX_DENSE_LAYERS) _compose fallback."""
from pathlib import Path
import sys
import unittest

import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

from da2_p4mesh import CONFLICT_DEPTH, MAX_DENSE_LAYERS, Renderer  # noqa: E402


def expected(base, depth, alpha, premult, track, tie=True):
    order = np.argsort(-depth, kind="stable")
    d, a, p, t = depth[order], alpha[order].astype("f"), premult[order].astype("f"), track[order]
    has_tie = False
    if tie:
        for i in range(1, len(d)):
            if abs(d[i] - d[i - 1]) <= CONFLICT_DEPTH and t[i] != t[i - 1]:
                has_tie = True
    if has_tie:
        a = a * 0.5
        p = p * 0.5
    trans = np.cumprod(1.0 - a)
    pre = np.r_[np.float32(1.0), trans[:-1]]
    val = np.sum(pre[:, None] * p, axis=0) + trans[-1] * base.astype("f")
    return np.rint(val).clip(0, 255).astype("u1"), has_tie


class DenseComposeTest(unittest.TestCase):
    def run_case(self, keys, depths, alphas, rgbs, tracks, base_rgb, n_pix):
        orig = np.zeros((1, n_pix, 3), "u1")
        for k, v in base_rgb.items():
            orig[0, k] = v
        rec = {name: [] for name in ("keys", "depth", "alpha", "rgb", "track")}
        for i in range(len(keys)):
            ks = np.asarray([keys[i]], "i4")
            rec["keys"].append(ks)
            rec["depth"].append(np.asarray([depths[i]], "f"))
            rec["alpha"].append(np.asarray([alphas[i]], "f"))
            rec["rgb"].append(np.asarray([rgbs[i]], "f"))
            rec["track"].append(np.asarray([tracks[i]], "i4"))
        stats = {"conflicts": 0}
        out, stats = Renderer()._compose(rec, orig, stats)
        return out, stats

    def test_dense_order_nonzero_keys(self):
        n = 3
        keys = [1] * (MAX_DENSE_LAYERS + 2) + [2] * (MAX_DENSE_LAYERS + 1)
        L = len(keys)
        depths = [10.0 + 0.01 * i for i in range(L)]
        alphas = [0.07 + 0.003 * i for i in range(L)]
        rgbs = [[20.0 + 7 * i, 10.0 + 5 * i, 200.0 - 4 * i] for i in range(L)]
        tracks = [i % 3 for i in range(L)]
        base = {0: [10, 20, 30], 1: [100, 110, 120], 2: [50, 60, 70]}
        out, stats = self.run_case(keys, depths, alphas, rgbs, tracks, base, n)
        self.assertEqual(stats["conflicts"], 0)
        for k in (1, 2):
            sel = [i for i, kk in enumerate(keys) if kk == k]
            want, _ = expected(np.asarray(base[k], "f"),
                               np.asarray([depths[i] for i in sel], "f"),
                               np.asarray([alphas[i] for i in sel], "f"),
                               np.asarray([rgbs[i] for i in sel], "f"),
                               np.asarray([tracks[i] for i in sel], "i4"))
            np.testing.assert_array_equal(out[0, k], want)
        self.assertEqual(list(out[0, 0]), base[0])
        # Order matters: reversing depths must change pixel 1.
        rev_depths = list(reversed(depths))
        out2, _ = self.run_case(keys, rev_depths, alphas, rgbs, tracks, base, n)
        self.assertFalse(np.array_equal(out[0, 1], out2[0, 1]))

    def test_dense_tie_halves_all_layers(self):
        L = MAX_DENSE_LAYERS + 2
        key = 3
        keys = [key] * L
        depths = [10.0 - 0.2 * i for i in range(L)]
        alphas = [0.12] * L
        rgbs = [[200.0, 40.0, 30.0] if i % 2 else [30.0, 180.0, 60.0] for i in range(L)]
        tracks = [1] * L
        # Adjacent pair #3/#4 tied depth, different track.
        depths[3] = 9.4
        depths[4] = 9.4 + 0.5 * CONFLICT_DEPTH
        tracks[4] = 2
        base = {key: [80, 90, 100]}
        out, stats = self.run_case(keys, depths, alphas, rgbs, tracks, base, 5)
        self.assertEqual(stats["conflicts"], 1)
        want, has_tie = expected(np.asarray(base[key], "f"),
                                 np.asarray(depths, "f"), np.asarray(alphas, "f"),
                                 np.asarray(rgbs, "f"), np.asarray(tracks, "i4"))
        self.assertTrue(has_tie)
        np.testing.assert_array_equal(out[0, key], want)
        # Verify all layers were halved, not just from the tie onward.
        out_no_tie, _ = self.run_case(keys, depths, alphas, rgbs, [1] * L, base, 5)
        want_no_tie, _ = expected(np.asarray(base[key], "f"),
                                  np.asarray(depths, "f"), np.asarray(alphas, "f"),
                                  np.asarray(rgbs, "f"), np.ones(L, "i4"))
        np.testing.assert_array_equal(out_no_tie[0, key], want_no_tie)
        self.assertFalse(np.array_equal(out[0, key], want_no_tie))

    def test_dense_separate_groups(self):
        L = MAX_DENSE_LAYERS + 1
        keys = [2] * L + [4] * L
        depths = ([20.0 - 0.05 * i for i in range(L)] * 2)
        alphas = [0.05 * (i + 1) for i in range(2 * L)]
        rgbs = [[i * 6.0, 100.0, 255.0 - i * 5.0] for i in range(2 * L)]
        tracks = [i % 2 for i in range(2 * L)]
        base = {2: [5, 6, 7], 4: [240, 230, 220]}
        out, stats = self.run_case(keys, depths, alphas, rgbs, tracks, base, 6)
        self.assertEqual(stats["conflicts"], 0)
        for k in (2, 4):
            sel = [i for i, kk in enumerate(keys) if kk == k]
            want, _ = expected(np.asarray(base[k], "f"),
                               np.asarray([depths[i] for i in sel], "f"),
                               np.asarray([alphas[i] for i in sel], "f"),
                               np.asarray([rgbs[i] for i in sel], "f"),
                               np.asarray([tracks[i] for i in sel], "i4"))
            np.testing.assert_array_equal(out[0, k], want)


if __name__ == "__main__":
    unittest.main()
