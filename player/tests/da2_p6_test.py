"""Host-only P6 checks on synthetic stereo layers."""
from functools import lru_cache
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "bench"
for _path in (str(BENCH), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from da2_history import H, W, Source  # noqa: E402
from da2_p5 import Renderer as P5  # noqa: E402
from da2_p5_test import empty_donors, empty_edges, ramp_case, render_orig  # noqa: E402
from da2_p6 import Renderer, _step_guard  # noqa: E402

MARGIN_Y, MARGIN_X = 64, 256
REQUIRED = ("changed", "protected_donors")


def donor_mask(donors):
    mask = np.zeros((H, 2 * W), bool)
    row = np.asarray(donors.get("row", ()), "i8")
    col = np.asarray(donors.get("col", ()), "i8")
    ok = (row >= 0) & (row < H) & (col >= 0) & (col < 2 * W)
    mask[row[ok], col[ok]] = True
    return mask


@lru_cache(None)
def make_case(sign):
    now, code, e, p4, donors, past = ramp_case(sign)
    orig = render_orig(now.rgb, code)
    clean = P5().render(now, code, e, p4, donors, past, False)[0]
    return now, code, e, orig, p4, clean, donors, past


@lru_cache(None)
def streak_case():
    now, code, e, orig, p4, clean, donors, past = make_case(1)
    x0 = int(round(float(np.median(e["x"]))))
    y0 = int(round(float(np.median(e["y"]))))
    bad = clean.copy()
    inject = np.zeros((H, 2 * W), bool)
    cols = np.arange(x0 - 16, x0 + 18)
    inject[y0, cols] = True
    inject[y0, cols + W] = True
    inject &= ~donor_mask(donors)
    bad[inject] = (255, 0, 255)
    return now, code, e, orig, p4, clean, bad, inject, donors, past


def snapshot(now, code, e, orig, p4, clean, donors, past):
    return dict(
        now=(now.rgb.copy(), now.gray.copy(), now.depth.copy()),
        code=code.copy(),
        e={k: np.array(v, copy=True) for k, v in e.items()},
        orig=orig.copy(), p4=p4.copy(), clean=clean.copy(),
        donors={k: np.array(v, copy=True) for k, v in donors.items()},
        past=[(p.rgb.copy(), p.gray.copy(), p.depth.copy()) for p in past])


class P6(unittest.TestCase):
    def check_stats(self, stats, mask=None):
        self.assertIsInstance(stats, dict)
        for key, value in stats.items():
            self.assertIsInstance(key, str)
            self.assertNotIsInstance(value, (bool, np.bool_))
            self.assertIsInstance(value, (int, float, np.integer, np.floating))
            self.assertEqual(np.ndim(value), 0)
            self.assertTrue(np.isfinite(value))
        for key in REQUIRED:
            self.assertIn(key, stats)
            self.assertGreaterEqual(stats[key], 0)
        if mask is not None:
            self.assertEqual(int(stats["changed"]), int(mask.sum()))

    def check_render(self, result, mask, stats, clean):
        self.assertEqual(result.shape, clean.shape)
        self.assertEqual(result.shape, (H, 2 * W, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.dtype, clean.dtype)
        self.assertEqual((mask.shape, mask.dtype), ((H, 2 * W), np.uint8))
        self.assertTrue(np.isin(mask, (0, 1)).all())
        np.testing.assert_array_equal(mask, np.any(result != clean, axis=2).astype("u1"))
        self.check_stats(stats, mask)

    def check_snapshot(self, snap, now, code, e, orig, p4, clean, donors, past):
        for value, saved in zip((now.rgb, now.gray, now.depth), snap["now"]):
            np.testing.assert_array_equal(value, saved)
        np.testing.assert_array_equal(code, snap["code"])
        self.assertEqual(set(e), set(snap["e"]))
        for key in e:
            np.testing.assert_array_equal(e[key], snap["e"][key])
        for value, saved in zip((orig, p4, clean), (snap["orig"], snap["p4"], snap["clean"])):
            np.testing.assert_array_equal(value, saved)
        self.assertEqual(set(donors), set(snap["donors"]))
        for key in donors:
            np.testing.assert_array_equal(donors[key], snap["donors"][key])
        self.assertEqual(len(past), len(snap["past"]))
        for item, saved in zip(past, snap["past"]):
            for value, before in zip((item.rgb, item.gray, item.depth), saved):
                np.testing.assert_array_equal(value, before)

    def test_empty_uniform_unchanged(self):
        p4 = np.full((H, 2 * W, 3), (70, 80, 90), "u1")
        rgb = p4[:, :W].copy()
        now = Source(rgb, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), np.full((H, W), .58, "f"))
        code = np.full((H, 2 * W), 32768, "u2")
        orig = render_orig(rgb, code)
        clean = P5().render(now, code, empty_edges(), p4, empty_donors(), [], False)[0]
        result, mask, stats = Renderer().render(
            now, code, empty_edges(), orig, p4, clean, empty_donors(), [], False)
        self.check_render(result, mask, stats, clean)
        np.testing.assert_array_equal(result, clean)
        self.assertFalse(mask.any())
        self.assertEqual(stats["changed"], 0)
        self.assertEqual(stats["protected_donors"], 0)

    def test_no_edges_returns_clean_unchanged(self):
        now, code, e, orig, p4, clean, donors, past = make_case(1)
        empty = empty_edges()
        before = snapshot(now, code, empty, orig, p4, clean, donors, past)
        result, mask, stats = Renderer().render(
            now, code, empty, orig, p4, clean, donors, past, False)
        self.check_render(result, mask, stats, clean)
        np.testing.assert_array_equal(result, clean)
        self.assertFalse(mask.any())
        self.assertEqual(stats["changed"], 0)
        self.check_snapshot(before, now, code, empty, orig, p4, clean, donors, past)

    def test_supported_contour_both_signs(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                now, code, e, orig, p4, clean, donors, past = make_case(sign)
                before = snapshot(now, code, e, orig, p4, clean, donors, past)
                result, mask, stats = Renderer().render(
                    now, code, e, orig, p4, clean, donors, past, False)
                self.check_render(result, mask, stats, clean)
                self.check_snapshot(before, now, code, e, orig, p4, clean, donors, past)
                sites = donor_mask(donors)
                self.assertTrue(sites.any())
                np.testing.assert_array_equal(result[sites], clean[sites])
                np.testing.assert_array_equal(clean[sites], p4[sites])
                np.testing.assert_array_equal(result[sites], p4[sites])
                changed = mask.astype(bool)
                if changed.any():
                    rows, cols = np.where(changed)
                    lo = int(e["y"].min()) - MARGIN_Y
                    hi = int(e["y"].max()) + MARGIN_Y
                    self.assertTrue(np.all((rows >= lo) & (rows <= hi)))
                    center = float(np.median(e["x"]))
                    self.assertTrue(np.all(np.abs((cols % W) - center) <= MARGIN_X))

    def test_cut_with_past_matches_fresh(self):
        a, b = make_case(1), make_case(-1)
        renderer = Renderer()
        renderer.render(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], False)
        cut = renderer.render(b[0], b[1], b[2], b[3], b[4], b[5], b[6],
                              [a[0], a[0]], True)
        fresh = Renderer()
        fresh_cut = fresh.render(b[0], b[1], b[2], b[3], b[4], b[5], b[6], [], True)
        for out in (cut, fresh_cut):
            self.check_render(out[0], out[1], out[2], b[5])
            np.testing.assert_array_equal(out[0], b[5])
            self.assertFalse(out[1].any())
            self.assertEqual(out[2]["changed"], 0)
        np.testing.assert_array_equal(cut[0], fresh_cut[0])
        np.testing.assert_array_equal(cut[1], fresh_cut[1])
        for key in REQUIRED:
            self.assertEqual(cut[2][key], fresh_cut[2][key])
        args = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], [b[0], b[0]], False)
        warm, cold = renderer.render(*args), fresh.render(*args)
        self.check_render(warm[0], warm[1], warm[2], a[5])
        self.check_render(cold[0], cold[1], cold[2], a[5])
        np.testing.assert_array_equal(warm[0], cold[0])
        np.testing.assert_array_equal(warm[1], cold[1])
        for key in REQUIRED:
            self.assertEqual(warm[2][key], cold[2][key])

    def test_donor_sites_invariant(self):
        now, code, e, orig, p4, clean, bad, inject, donors, past = streak_case()
        base_args = (now, code, e, orig, p4, bad)
        result, mask, stats = Renderer().render(
            *base_args, donors, past, False)
        self.check_render(result, mask, stats, bad)
        changed = np.argwhere(mask == 1)
        self.assertGreater(len(changed), 0)
        protected = donor_mask(donors)
        changed = changed[~protected[changed[:, 0], changed[:, 1]]]
        self.assertGreater(len(changed), 0)
        pick = np.linspace(0, len(changed) - 1, min(8, len(changed))).astype(int)
        row = changed[pick, 0].astype("i8")
        col = changed[pick, 1].astype("i8")
        new_donors = {k: np.array(v, copy=True) for k, v in donors.items()}
        new_donors["row"] = np.concatenate([new_donors["row"].astype("i8"), row])
        new_donors["col"] = np.concatenate([new_donors["col"].astype("i8"), col])
        new_donors["age"] = np.concatenate([
            new_donors["age"].astype("i8"), np.zeros(len(row), "i8")])
        before = snapshot(now, code, e, orig, p4, bad, new_donors, past)
        result2, mask2, stats2 = Renderer().render(
            *base_args, new_donors, past, False)
        self.check_render(result2, mask2, stats2, bad)
        self.check_snapshot(
            before, now, code, e, orig, p4, bad, new_donors, past)
        self.assertFalse(mask2[row, col].any())
        np.testing.assert_array_equal(result2[row, col], bad[row, col])
        same_p4 = np.all(bad[row, col] == p4[row, col], axis=1)
        if same_p4.any():
            np.testing.assert_array_equal(
                result2[row[same_p4], col[same_p4]],
                p4[row[same_p4], col[same_p4]])
        self.assertGreater(stats2["protected_donors"], stats["protected_donors"])

    def test_single_row_streak_repair_preserves_unrelated(self):
        now, code, e, orig, p4, clean, bad, inject, donors, past = streak_case()
        before = snapshot(now, code, e, orig, p4, bad, donors, past)
        result, mask, stats = Renderer().render(
            now, code, e, orig, p4, bad, donors, past, False)
        self.check_render(result, mask, stats, bad)
        self.check_snapshot(before, now, code, e, orig, p4, bad, donors, past)
        changed = mask.astype(bool)
        fixed = changed & inject
        self.assertTrue(fixed.any())
        error_before = np.abs(bad[fixed].astype("f") - clean[fixed].astype("f")).mean()
        error_after = np.abs(result[fixed].astype("f") - clean[fixed].astype("f")).mean()
        self.assertLess(error_after, error_before)
        sites = donor_mask(donors)
        self.assertTrue(sites.any())
        np.testing.assert_array_equal(result[sites], clean[sites])
        np.testing.assert_array_equal(result[sites], p4[sites])
        center = float(np.median(e["x"]))
        rows = np.arange(H)[:, None]
        cols = np.arange(2 * W)[None, :]
        near = ((rows >= int(e["y"].min()) - MARGIN_Y) &
                (rows <= int(e["y"].max()) + MARGIN_Y) &
                (np.abs((cols % W) - center) <= MARGIN_X))
        unrelated = ~near
        np.testing.assert_array_equal(result[unrelated], bad[unrelated])
        changed_rows, changed_cols = np.where(changed)
        self.assertTrue(np.all(near[changed_rows, changed_cols]))

    def test_two_row_inherited_streak_removed(self):
        now, code, e, orig, p4, clean, donors, past = make_case(1)
        x0 = int(round(float(np.median(e["x"]))))
        y0 = int(round(float(np.median(e["y"]))))
        inject = np.zeros((H, 2 * W), bool)
        cols = np.r_[np.arange(x0 - 12, x0 - 7), np.arange(x0, x0 + 13)]
        for row in (y0, y0 + 1):
            inject[row, cols] = True
            inject[row, cols + W] = True
        inject &= ~donor_mask(donors)
        bad_clean = clean.copy()
        bad_p4 = p4.copy()
        for layer in (bad_clean, bad_p4):
            layer[inject] = (255, 0, 255)
        result, mask, stats = Renderer().render(
            now, code, e, orig, bad_p4, bad_clean, donors, past, False)
        self.check_render(result, mask, stats, bad_clean)
        fixed = inject & np.any(result != bad_clean, axis=2)
        self.assertTrue(fixed.any())
        np.testing.assert_array_equal(result[inject], clean[inject])

    def test_guided_zero_compat_and_four_row_serration(self):
        now, code, e, orig, p4, clean, donors, past = make_case(1)
        x0 = int(round(float(np.median(e["x"]))))
        y0 = int(round(float(np.median(e["y"]))))
        sites = donor_mask(donors)
        bad_orig, bad_p4, bad_clean = orig.copy(), p4.copy(), clean.copy()
        band = np.zeros((H, 2 * W), bool)
        band[y0:y0 + 4, x0 + 7:x0 + 18] = True
        self.assertFalse((band & sites).any())
        off = np.array([0, 60, 0])
        for layer in (bad_p4, bad_clean):
            layer[band] = np.clip(
                clean[band].astype(int) + off, 0, 255).astype("u1")
        stripe = np.zeros((H, 2 * W), bool)
        cols = np.arange(x0 - 16, x0 + 18)
        stripe[440, cols] = True
        stripe[440, cols + W] = True
        stripe &= ~sites
        for layer in (bad_orig, bad_p4, bad_clean):
            layer[stripe] = (255, 0, 255)
        zr, zc = y0 + 60, x0 + 8
        self.assertFalse(sites[zr, zc] or band[zr, zc] or stripe[zr, zc])
        bad_orig[zr, zc] = (200, 100, 50)
        for dy in (-6, -5, -4, 4, 5, 6):
            self.assertGreater(np.linalg.norm(
                bad_orig[zr, zc].astype("f") -
                bad_orig[zr + dy, zc].astype("f")), 12.0)
        with np.errstate(invalid="raise"):
            result, mask, stats = Renderer().render(
                now, code, e, bad_orig, bad_p4, bad_clean, donors, past, False)
        self.check_render(result, mask, stats, bad_clean)
        self.assertGreater(stats["guided"], 0)
        np.testing.assert_array_equal(result[band], clean[band])
        self.assertTrue(mask[band].all())
        np.testing.assert_array_equal(result[stripe], bad_clean[stripe])
        self.assertFalse(mask[stripe].any())
        np.testing.assert_array_equal(result[sites], clean[sites])
        np.testing.assert_array_equal(result[sites], p4[sites])
        np.testing.assert_array_equal(result[zr, zc], bad_clean[zr, zc])
        self.assertFalse(mask[zr, zc])

    def test_soft_ramp_keeps_clean_unmix(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                now, code, e, orig, p4, clean, donors, past = make_case(sign)
                result, mask, stats = Renderer().render(
                    now, code, e, orig, p4, clean, donors, past, False)
                self.check_render(result, mask, stats, clean)
                y0 = int(round(float(np.median(e["y"]))))
                span = int(e["y"].max() - e["y"].min())
                rows = np.zeros(H, bool)
                rows[max(0, y0 - span // 4):min(H, y0 + span // 4 + 1)] = True
                sel = rows[:, None] & np.any(clean != p4, axis=2)
                self.assertTrue(sel.any())
                np.testing.assert_array_equal(result[sel], clean[sel])

    def test_genuine_horizontal_stripe_kept(self):
        now, code, e, orig, p4, clean, donors, past = make_case(1)
        x0 = int(round(float(np.median(e["x"]))))
        y0 = int(round(float(np.median(e["y"]))))
        inject = np.zeros((H, 2 * W), bool)
        cols = np.arange(x0 - 16, x0 + 18)
        inject[y0, cols] = True
        inject[y0, cols + W] = True
        inject &= ~donor_mask(donors)
        orig2, p4_2, clean2 = orig.copy(), p4.copy(), clean.copy()
        for layer in (orig2, p4_2, clean2):
            layer[inject] = (255, 0, 255)
        result, mask, stats = Renderer().render(
            now, code, e, orig2, p4_2, clean2, donors, past, False)
        self.check_render(result, mask, stats, clean2)
        np.testing.assert_array_equal(result[inject], clean2[inject])
        self.assertFalse(mask[inject].any())

    def test_step_guard_multirow_steps_vs_both_originals(self):
        orig = np.full((H, 2 * W, 3), (60, 80, 100), "u1")
        p4 = orig.copy()
        result = p4.copy()
        y0, x0 = 120, 300
        band = []
        offs = ((0, 80, 0), (0, 0, 80))
        for k in range(4):
            row = y0 + k
            cols = np.arange(x0 + k, x0 + k + 9)
            for col in list(cols) + list(cols + W):
                band.append(row * (2 * W) + col)
            mask = np.r_[cols, cols + W]
            result[row, mask] = np.clip(
                p4[row, mask].astype(int) + offs[k % 2], 0, 255).astype("u1")
        fringe_cols = np.arange(x0, x0 + 9)
        fringe_mask = np.r_[fringe_cols, fringe_cols + W]
        fy = y0 - 3
        fringe = fy * (2 * W) + fringe_mask
        result[fy, fringe_mask] = (60, 88, 100)
        donor_key = int((y0 + 1) * (2 * W) + x0 + 4)
        stripe_y, stripe_x = 500, 250
        scols = np.arange(stripe_x, stripe_x + 9)
        smask = np.r_[scols, scols + W]
        orig[stripe_y, smask] = (255, 0, 255)
        result[stripe_y, smask] = (255, 0, 255)
        stripe_keys = stripe_y * (2 * W) + smask
        blur_y, blur_x = 700, 250
        bcols = np.arange(blur_x, blur_x + 9)
        bmask = np.r_[bcols, bcols + W]
        blur_keys = []
        for k in range(6):
            row = blur_y + k
            val = 3 * (k + 1)
            result[row, bmask] = (60, 80 + val, 100)
            blur_keys.extend(row * (2 * W) + bmask)
        keys = np.unique(np.array(band + list(fringe) + list(stripe_keys) +
                                  blur_keys, "i8"))
        donors = {"row": np.array([donor_key // (2 * W)], "i8"),
                  "col": np.array([donor_key % (2 * W)], "i8")}
        dkeys = np.array([donor_key], "i8")
        before_orig, before_p4 = orig.copy(), p4.copy()
        donor_val = result[y0 + 1, x0 + 4].copy()
        changed = _step_guard(result, orig, p4, keys, dkeys)
        self.assertGreater(changed, 0)
        np.testing.assert_array_equal(orig, before_orig)
        np.testing.assert_array_equal(p4, before_p4)
        for k in range(4):
            row = y0 + k
            cols = np.arange(x0 + k, x0 + k + 9)
            mask = np.r_[cols, cols + W]
            mask = mask[row * (2 * W) + mask != donor_key]
            np.testing.assert_array_equal(result[row, mask], p4[row, mask])
        np.testing.assert_array_equal(result[y0 + 1, x0 + 4], donor_val)
        np.testing.assert_array_equal(
            result[stripe_y, smask],
            np.tile(np.array((255, 0, 255), "u1"), (len(smask), 1)))
        residual = np.linalg.norm(
            result[fy, fringe_mask].astype("f") -
            p4[fy, fringe_mask].astype("f"), axis=-1)
        self.assertTrue(np.all((residual > 2.0) & (residual < 7.0)))
        for k, row in enumerate(range(blur_y, blur_y + 6)):
            vals = np.array((60, 80 + 3 * (k + 1), 100), "u1")
            np.testing.assert_array_equal(
                result[row, bmask], np.tile(vals, (len(bmask), 1)))

    def test_malformed_donors_raise(self):
        now, code, e, orig, p4, clean, donors, past = make_case(1)
        r = e["y"][0]
        bad_donors = (
            {"row": np.array([r], "i8")},
            {"row": np.array([r], "i8"), "col": np.empty(0, "i8")},
            {"row": np.array([float(r)]), "col": np.array([0.0])},
            {"row": np.array([H], "i8"), "col": np.array([0], "i8")},
            {"row": np.array([0], "i8"), "col": np.array([2 * W], "i8")},
        )
        for bad in bad_donors:
            with self.subTest(donors=bad), self.assertRaises(ValueError):
                Renderer().render(
                    now, code, e, orig, p4, clean, bad, past, False)


if __name__ == "__main__":
    unittest.main()
