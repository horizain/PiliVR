"""Host-only checks for the P4 mesh renderer."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

from da2_history import H, W, Source, project  # noqa: E402
from da2_p4mesh import Renderer  # noqa: E402

NL, BL, NR, BR = 10, 2, 10, 2
X0, Y0, SLOPE = 800.0, 450.0, 1.5
ROWS = np.arange(430, 471)


def enc(disp):
    return np.rint((np.asarray(disp, "f") / 192.0 + 0.5) * 65535).clip(0, 65535).astype("u2")


def xref(y):
    return X0 + SLOPE * (np.asarray(y, "f") - Y0)


def xb(y):
    return xref(y) - 0.5


def bg_pattern(u):
    u = np.asarray(u, "f")
    r = 38 + 70 * (0.5 + 0.5 * np.sin(u * 0.61))
    g = 95 + 80 * (0.5 + 0.5 * np.sin(u * 0.37 + 1.1))
    b = 165 + 65 * (0.5 + 0.5 * np.sin(u * 0.23 + 2.3))
    return np.stack([r, g, b], axis=-1)


def fg_pattern(u, v):
    u, v = np.broadcast_arrays(np.asarray(u, "f"), np.asarray(v, "f"))
    r = 218 + 25 * (0.5 + 0.5 * np.sin(u * 0.83))
    g = 48 + 38 * (0.5 + 0.5 * np.sin(u * 0.51 + v * 0.23))
    b = 34 + 20 * (0.5 + 0.5 * np.cos(u * 0.47))
    return np.stack([r, g, b], axis=-1)


def make_code_left(slope=SLOPE, x0=X0):
    q = np.arange(W, dtype="f")
    yr = np.arange(H, dtype="f")
    xr = x0 + slope * (yr - Y0)
    bL = np.rint(xr + NR).astype("i4")
    bR = np.rint(xr + NL).astype("i4")
    left = np.where(q[None, :] < bL[:, None], -NR, -BR)
    right = np.where(q[None, :] < bR[:, None], NL, BR)
    code = np.empty((H, 2 * W), "u2")
    code[:, :W] = enc(left)
    code[:, W:] = enc(right)
    return code


def make_left_source(blur=0.0):
    rgb = np.empty((H, W, 3), "f")
    u = np.arange(W, dtype="f")
    base = bg_pattern(u)
    rgb[:] = base[None, :, :]
    lo, hi = 410, 491
    yv = np.arange(lo, hi, dtype="f")[:, None]
    uv = u[None, :]
    x = X0 + SLOPE * (yv - Y0) - 0.5
    if blur > 0:
        fgc = 0.5 * (1.0 + np.tanh((x - uv) / blur))
    else:
        fgc = np.clip(x - uv + 0.5, 0.0, 1.0)
    fg = fg_pattern(uv, yv)
    rgb[lo:hi] = fgc[..., None] * fg + (1.0 - fgc[..., None]) * base[None, :, :]
    rgb8 = np.rint(np.clip(rgb, 0, 255)).astype("u1")
    return Source(rgb8, cv.cvtColor(rgb8, cv.COLOR_RGB2GRAY), np.zeros((H, W), "f"))


def make_edge_left(code):
    rows = ROWS
    xr = X0 + SLOPE * (rows.astype("f") - Y0)
    pat = np.array([1.0, -1.0, 0.0, 1.0, -1.0])
    xn = np.rint(xr + pat[np.arange(len(rows)) % len(pat)]).astype("f")
    s = -np.ones(len(rows), "i4")
    eye = np.ones(len(rows), "i4")
    front = project(code, xn, rows, eye)
    sample = xn - s * 36.0
    back = s * (project(code, sample, rows, eye) - sample)
    return dict(x=xn, y=rows, s=s, eye=eye,
                front=front.astype("f"), back=back.astype("f"),
                near=np.full(len(rows), 0.79, "f"),
                far=np.full(len(rows), 0.55, "f"),
                gap=(front - xn - back).astype("f"),
                confidence=np.ones(len(rows), "f"))


def make_code(slope=SLOPE, x0=X0):
    q = np.arange(W, dtype="f")
    yr = np.arange(H, dtype="f")
    xr = x0 + slope * (yr - Y0)
    bl = np.rint(xr).astype("i4")
    br = np.rint(xr - NR).astype("i4")
    left = np.where(q[None, :] < bl[:, None], -BL, -NL)
    right = np.where(q[None, :] < br[:, None], BR, NR)
    code = np.empty((H, 2 * W), "u2")
    code[:, :W] = enc(left)
    code[:, W:] = enc(right)
    return code


def make_source(blur=0.0, slope=SLOPE, x0=X0):
    rgb = np.empty((H, W, 3), "f")
    u = np.arange(W, dtype="f")
    base = bg_pattern(u)
    rgb[:] = base[None, :, :]
    lo, hi = 410, 491
    yv = np.arange(lo, hi, dtype="f")[:, None]
    uv = u[None, :]
    x = x0 + slope * (yv - Y0) - 0.5
    if blur > 0:
        a = 0.5 * (1.0 + np.tanh((uv - x) / blur))
    else:
        a = np.clip(uv + 0.5 - x, 0.0, 1.0)
    fg = fg_pattern(uv, yv)
    bg = base[None, :, :]
    rgb[lo:hi] = (1.0 - a[..., None]) * bg + a[..., None] * fg
    rgb8 = np.rint(np.clip(rgb, 0, 255)).astype("u1")
    gray = cv.cvtColor(rgb8, cv.COLOR_RGB2GRAY)
    depth = np.zeros((H, W), "f")
    return Source(rgb8, gray, depth)


def make_edge(rows=ROWS, slope=SLOPE, x0=X0, noise=True, code=None):
    rows = np.asarray(rows, "i4")
    xr = x0 + slope * (rows.astype("f") - Y0)
    if noise:
        pat = np.array([1.0, -1.0, 0.0, 1.0, -1.0])
        xn = np.rint(xr + pat[np.arange(len(rows)) % len(pat)])
    else:
        xn = np.rint(xr)
    s = np.ones(len(rows), "i4")
    eye = np.zeros(len(rows), "i4")
    if code is None:
        code = make_code(slope, x0)
    front = project(code, xn, rows, eye)
    sample = xn - s * 36.0
    back = s * (project(code, sample, rows, eye) - sample)
    return dict(
        x=xn.astype("f"), y=rows, s=s, eye=eye,
        front=front.astype("f"), back=back.astype("f"),
        near=np.full(len(rows), 0.79, "f"),
        far=np.full(len(rows), 0.55, "f"),
        gap=(front - xn - back).astype("f"), confidence=np.ones(len(rows), "f"))


def target_band(rows, cols, eye, slope=SLOPE, x0=X0, sub=3):
    """Supersampled continuous warp target (background continues behind fg)."""
    rows = np.asarray(rows, "i4")
    cols = np.asarray(cols, "i4")
    Y, Q = np.meshgrid(rows.astype("f"), cols.astype("f"), indexing="ij")
    offs = (np.arange(sub, dtype="f") + 0.5) / sub - 0.5
    acc = np.zeros(Y.shape + (3,), "f")
    for dy in offs:
        for dx in offs:
            ys = Y + dy
            qs = Q + dx
            x = x0 + slope * (ys - Y0) - 0.5
            if eye == 0:
                qfg = x + NL
                fg = qs >= qfg
                u = np.where(fg, qs - NL, qs - BL)
                col = np.where(fg[..., None], fg_pattern(u, ys),
                               bg_pattern(u))
            else:
                qfg = x - NR
                fg = qs >= qfg
                u = np.where(fg, qs + NR, qs + BR)
                col = np.where(fg[..., None], fg_pattern(u, ys),
                               bg_pattern(u))
            acc += col
    return np.rint(acc / (sub * sub)).clip(0, 255).astype("u1")


class P4Mesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.code = make_code()
        cls.now = make_source(blur=0.0)
        cls.e = make_edge()
        cls.orig = np.full((H, 2 * W, 3), 61, "u1")

    def check_invariants(self, out, mask, stats, orig, edges=None):
        self.assertEqual(out.shape, orig.shape)
        self.assertEqual(out.dtype, orig.dtype)
        self.assertEqual(mask.shape, (H, 2 * W))
        self.assertEqual(mask.dtype, np.uint8)
        exact = np.any(out != orig, axis=2).astype("u1")
        np.testing.assert_array_equal(mask, exact)
        self.assertTrue(set(np.unique(mask)).issubset({0, 1}))
        for k, v in stats.items():
            self.assertIsInstance(k, str)
            self.assertIsInstance(v, (int, float))
            self.assertNotIsInstance(v, (bool, np.bool_))
        self.assertEqual(stats["edges"],
                         len(self.e["x"]) if edges is None else edges)

    def test_empty_and_cut_leave_orig_exact_and_no_mutation(self):
        orig = self.orig.copy()
        now = self.now
        code = self.code
        e = self.e
        snap = {k: np.array(v, copy=True) for k, v in e.items()}
        rgb0 = now.rgb.copy()
        code0 = code.copy()
        empty = {k: np.empty(0, "f" if v.dtype.kind == "f" else "i4")
                 for k, v in e.items()}
        out, mask, stats = Renderer().render(now, code, empty, orig, [], False)
        np.testing.assert_array_equal(out, orig)
        self.assertEqual(int(mask.sum()), 0)
        self.assertEqual(stats["changed"], 0)
        self.assertEqual(stats["edges"], 0)
        self.assertEqual(stats["linked_edges"], 0)
        for k, v in stats.items():
            self.assertIsInstance(v, (int, float))
        # cut discards geometry and still leaves orig byte-exact
        out2, mask2, stats2 = Renderer().render(
            now, code, e, orig, [now], True)
        np.testing.assert_array_equal(out2, orig)
        self.assertEqual(int(mask2.sum()), 0)
        self.assertEqual(stats2["edges"], len(e["x"]))
        self.assertEqual(stats2["linked_edges"], 0)
        # no input was mutated
        np.testing.assert_array_equal(now.rgb, rgb0)
        np.testing.assert_array_equal(code, code0)
        for k in e:
            np.testing.assert_array_equal(e[k], snap[k])
        np.testing.assert_array_equal(orig, self.orig)

    def test_slanted_sharp_both_eyes_coverage_and_continuity(self):
        orig = np.full((H, 2 * W, 3), 61, "u1")
        out, mask, stats = Renderer().render(
            self.now, self.code, self.e, orig, [], False)
        self.check_invariants(out, mask, stats, orig)
        self.assertGreater(stats["linked_edges"], 30)
        self.assertGreater(stats["tracks"], 0)
        self.assertGreater(stats["strips"], 20)
        self.assertGreater(stats["changed"], 2000)
        self.assertGreater(stats["gap_records"], 100)
        self.assertGreater(stats["far_records"], 0)
        # both eyes are edited and the two layers cover a nontrivial band
        for eye in (0, 1):
            a = eye * W
            m = mask[:, a:a + W]
            self.assertGreater(int(m.sum()), 500)
        rows = np.arange(436, 465)
        cnt = []
        for y in rows:
            m = mask[y, :]
            self.assertGreater(int(m.sum()), 15)
            cnt.append(int(m.sum()))
        # no empty row in the interior and no isolated on/off endpoints
        self.assertGreater(min(cnt[3:-3]), 20)
        # vertical continuity: edited band follows the slanted contour
        centers = []
        for y in rows:
            xs = np.flatnonzero(mask[y, :W] > 0)
            self.assertGreater(len(xs), 0)
            centers.append(float(xs.mean()))
        centers = np.asarray(centers)
        slope_fit = np.polyfit(rows.astype("f"), centers, 1)[0]
        self.assertGreater(slope_fit, 0.05)
        self.assertTrue(np.all(np.abs(np.diff(centers)) < 12.0))
        # endpoint rows fade rather than jumping to full strength
        def strength(y):
            return float(np.abs(out[y].astype("i") - orig[y].astype("i")).sum())
        s_mid = strength(int(ROWS[len(ROWS) // 2]))
        s_edge0 = strength(int(ROWS[0]))
        s_edge1 = strength(int(ROWS[-1]))
        self.assertGreater(s_mid, 0)
        self.assertLess(s_edge0, 0.5 * s_mid)
        self.assertLess(s_edge1, 0.5 * s_mid)
        # untouched rows far away stay byte-exact
        np.testing.assert_array_equal(out[:420], orig[:420])
        np.testing.assert_array_equal(out[480:], orig[480:])

    def test_soft_motion_edge_preserves_profile(self):
        now = make_source(blur=2.2)
        code = make_code()
        e = make_edge(code=code)
        orig = np.full((H, 2 * W, 3), 61, "u1")
        out, mask, stats = Renderer().render(now, code, e, orig, [], False)
        self.check_invariants(out, mask, stats, orig)
        self.assertGreater(stats["linked_edges"], 30)
        self.assertGreater(stats["changed"], 1000)
        # shifted foreground boundary on the reveal left eye, soft not binary
        y = 455
        qfg = int(round(xb(y) + NL))
        row = out[y, :W].astype("f")
        seg = row[qfg - 5:qfg + 6]
        # intermediate values across the shifted soft profile exist
        span = seg.max(axis=0) - seg.min(axis=0)
        mids = (seg > seg.min(axis=0) + 0.2 * span) & (seg < seg.max(axis=0) - 0.2 * span)
        self.assertTrue(mids.any(), (qfg, seg))
        # no hard binary switch between adjacent pixels at the edge
        jumps = np.abs(np.diff(seg, axis=0)).max(axis=1)
        self.assertGreaterEqual(int((jumps > 8).sum()), 1)
        self.assertLess(float(jumps.max()), 190.0)
        # right eye also edited
        self.assertGreater(int(mask[:, W:].sum()), 500)

    def test_known_disparity_direction_both_eyes(self):
        orig = np.full((H, 2 * W, 3), 61, "u1")
        out, mask, stats = Renderer().render(
            self.now, self.code, self.e, orig, [], False)
        y = 452
        x = xb(y)
        # reveal left eye: foreground is shifted +NL; right eye: shifted -NR
        left = out[y, :W].astype("f")
        right = out[y, W:].astype("f")
        # red foreground vs blue background distinguishes the sides
        ql = int(round(x + NL))
        qr = int(round(x - NR))
        self.assertGreater(left[ql + 4, 0], left[ql + 4, 2] + 50)
        self.assertLess(left[ql - 12, 0], left[ql - 12, 2] - 20)
        self.assertGreater(right[qr + 5, 0], right[qr + 5, 2] + 50)
        self.assertLess(right[qr - 5, 0], right[qr - 5, 2] - 20)
        # foreground boundary shifted by full disparity, not shrunken
        def edge_q(img, start, stop, direction=1):
            for q in range(start, stop, direction):
                if img[q, 0] > img[q, 2] + 40:
                    return q
            return None
        e_l = edge_q(left, 700, 900, 1)
        e_r = edge_q(right, 600, 900, 1)
        self.assertIsNotNone(e_l)
        self.assertIsNotNone(e_r)
        self.assertLess(abs(e_l - (x + NL)), 3.5)
        self.assertLess(abs(e_r - (x - NR)), 3.5)

    def test_left_foreground_reveals_right_eye_textured_gap(self):
        code = make_code_left()
        now = make_left_source()
        e = make_edge_left(code)
        orig = np.full((H, 2 * W, 3), 61, "u1")
        out, mask, stats = Renderer().render(now, code, e, orig, [], False)
        self.check_invariants(out, mask, stats, orig, edges=len(e["x"]))
        self.assertGreater(stats["linked_edges"], 30)
        self.assertGreater(stats["gap_records"], 100)
        self.assertGreater(int(mask[:, W:].sum()), 500)
        self.assertGreater(int(mask[:, :W].sum()), 500)
        y = 452
        x = xb(y)
        # right eye is the reveal eye; foreground left of xb, gap to its right
        qfg = int(round(x - NL))
        qbg = int(round(x - BR))
        row = out[y, W:].astype("f")
        self.assertGreater(row[qfg - 3, 0], row[qfg - 3, 2] + 40)
        # gap carries blue background texture, not foreground red
        gap = row[qfg + 2:qbg - 1]
        self.assertTrue(len(gap) > 0)
        self.assertTrue(np.all(gap[:, 2] > gap[:, 0] + 25))
        self.assertGreater(float(gap[:, 2].std()), 2.0)
        # non-reveal left eye also follows the opposite shift direction
        left = out[y, :W].astype("f")
        self.assertGreater(left[qbg + 5, 0], left[qbg + 5, 2] + 40)

    def test_disconnected_jump_and_missing_rows_do_not_connect(self):
        code = make_code()
        now = self.now
        # two blocks in the same rows but far apart in x -> ambiguous/gated
        rows_a = np.arange(430, 446)
        rows_b = np.arange(446, 462)
        ea = make_edge(rows=rows_a, code=code)
        eb = make_edge(rows=rows_b, slope=SLOPE, x0=X0 + 220.0, code=code)
        jump = {k: np.concatenate([ea[k], eb[k]]) for k in ea}
        orig = np.full((H, 2 * W, 3), 61, "u1")
        out, mask, stats = Renderer().render(now, code, jump, orig, [], False)
        self.check_invariants(out, mask, stats, orig, edges=len(jump["x"]))
        self.assertGreaterEqual(stats["tracks"], 1)
        # the middle column region between the two parts is never bridged
        mid_cols = slice(960, 980)
        self.assertEqual(int(mask[446:462, mid_cols].sum()), 0)
        # a ten-row hole in a single contour must stay untouched there
        e_full = make_edge(code=code)
        keep = ~((e_full["y"] >= 440) & (e_full["y"] <= 449))
        e_hole = {k: v[keep] for k, v in e_full.items()}
        out2, mask2, stats2 = Renderer().render(
            now, code, e_hole, orig, [], False)
        self.check_invariants(out2, mask2, stats2, orig,
                              edges=len(e_hole["x"]))
        self.assertEqual(int(mask2[440:450].sum()), 0)
        self.assertGreater(stats2["changed"], 100)

    def test_synthetic_improvement_vs_518_without_shrinking_disparity(self):
        now = make_source(0.0)
        code = make_code()
        e = make_edge(code=code)
        # Build a 518-like baseline in a band: smooth target outside the
        # silhouette strips, per-row nearest warp + flat safe gap inside.
        rows = np.arange(425, 477)
        cols = np.arange(735, 875)
        target = np.empty((H, 2 * W, 3), "u1")
        target[:] = 37
        for eye in (0, 1):
            t = target_band(rows, cols, eye)
            target[rows[:, None], eye * W + cols[None, :]] = t
        orig = target.copy()
        for eye in (0, 1):
            for y in rows:
                xrow = xb(y)
                qfg = xrow + NL if eye == 0 else xrow - NR
                qbg = xrow + BL if eye == 0 else xrow - BR
                lo = int(np.floor(qbg - 22))
                hi = int(np.ceil(qfg + 7)) if eye == 0 else int(np.ceil(qbg + 3))
                qs = np.arange(lo, hi + 1)
                inside = (qs >= 0) & (qs < W)
                qs = qs[inside]
                qf = qs.astype("f")
                if eye == 0:
                    gap = (qf >= qbg) & (qf < qfg)
                    fg = qf >= qfg
                    src_u = np.where(fg, qf - NL, qf - BL)
                    # nearest source on fg/bg, constant safe bg clone in gap
                    safe_u = np.clip(np.rint(xrow - 5.0), 0, W - 1)
                    src_u = np.where(gap, safe_u, src_u)
                else:
                    fg = qf >= qfg
                    src_u = np.where(fg, qf + NR, qf + BR)
                    gap = np.zeros(len(qs), "?")
                    safe_u = None
                su = np.clip(np.rint(src_u), 0, W - 1).astype("i4")
                vals = now.rgb[int(y), su]
                # flat, nearest-neighbour per-row baseline with hard jumps
                col = eye * W + qs
                orig[int(y), col] = vals
        out, mask, stats = Renderer().render(now, code, e, orig, [], False)
        self.check_invariants(out, mask, stats, orig)
        self.assertGreater(stats["changed"], 700)
        self.assertGreater(stats["gap_records"], 100)
        # compare only in the band where the baseline has silhouette strips
        band = np.zeros((H, 2 * W), bool)
        band[rows.min():rows.max() + 1, :W] = False
        for eye in (0, 1):
            for y in rows:
                xrow = xb(y)
                qfg = xrow + NL if eye == 0 else xrow - NR
                qbg = xrow + BL if eye == 0 else xrow - BR
                lo = int(np.floor(qbg - 20))
                hi = int(np.ceil(qfg + 5)) if eye == 0 else int(np.ceil(qbg + 1))
                band[int(y), eye * W + lo:eye * W + hi] = True
        sel = band & (target != 37).all(axis=2)
        err_orig = np.abs(orig[sel].astype("f") - target[sel].astype("f")).mean()
        err_mesh = np.abs(out[sel].astype("f") - target[sel].astype("f")).mean()
        self.assertLess(err_mesh, err_orig * 0.72, (err_orig, err_mesh))
        # full disparity is preserved: locate fg edge in the result per eye
        y = 450
        x = xb(y)
        left = out[y, :W].astype("f")
        ql = int(round(x + NL))
        qr = int(round(x - NR))
        # interior fg samples match target red fg and are far from reduced shifts
        self.assertGreater(left[ql + 3, 0], left[ql + 3, 2] + 50)
        self.assertGreater(out[y, W + qr + 3, 0], out[y, W + qr + 3, 2] + 50)
        # search for the actual transition near target boundary
        def fg_start(row, start, stop):
            for q in range(start, stop):
                if row[q, 0] > row[q, 2] + 50:
                    return q
            return None
        lpos = fg_start(left, 700, 900)
        self.assertIsNotNone(lpos)
        self.assertLess(abs(lpos - (x + NL)), 3.0)
        right = out[y, W:].astype("f")
        rpos = None
        for q in range(650, 900):
            if right[q, 0] > right[q, 2] + 50:
                rpos = q
                break
        self.assertIsNotNone(rpos)
        self.assertLess(abs(rpos - (x - NR)), 3.0)


if __name__ == "__main__":
    unittest.main()
