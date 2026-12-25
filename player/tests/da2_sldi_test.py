"""Deterministic architectural invariant tests for bench/da2_sldi.py (Track 3B)."""

import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import da2_sldi as sldi_mod  # noqa: E402


def _make_textured_bg(h=540, w=960, seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 95.0 + 45.0 * np.sin(xx * 0.055) + 25.0 * np.cos(yy * 0.045)
    g = 115.0 + 40.0 * np.cos((xx + yy) * 0.04) + 20.0 * np.sin(xx * 0.09)
    b = 130.0 + 35.0 * np.sin((xx - yy) * 0.05) + 20.0 * np.cos(yy * 0.08)
    noise = rng.normal(0.0, 6.0, size=(h, w, 3)).astype(np.float32)
    return np.clip(np.stack([r, g, b], axis=2) + noise, 10, 245).astype(np.uint8)


def _make_moving_fg_sequence(n_frames=8, h=540, w=960, x0=300, vx=16, box_w=130,
                             bg_override=None, include_mid_layer=False):
    base_bg = _make_textured_bg(h, w, seed=11) if bg_override is None else bg_override
    yy_fg, xx_fg = np.mgrid[0:h, 0:w].astype(np.float32)
    fg_tex = np.clip(
        np.stack([
            215.0 + 20.0 * np.sin(xx_fg * 0.12),
            65.0 + 25.0 * np.cos(yy_fg * 0.10),
            55.0 + 20.0 * np.sin((xx_fg + yy_fg) * 0.08),
        ], axis=2),
        10,
        245,
    ).astype(np.uint8)

    frames, depths = [], []
    for t in range(n_frames):
        bg = bg_override(t) if callable(bg_override) else base_bg.copy()
        cx = x0 + t * vx
        x_lo = max(40, cx - box_w // 2)
        x_hi = min(w - 40, cx + box_w // 2)
        y_lo, y_hi = int(h * 0.20), int(h * 0.82)

        rgb = bg.copy()
        rgb[y_lo:y_hi, x_lo:x_hi] = fg_tex[y_lo:y_hi, x_lo:x_hi]

        d_hi = np.full((h, w), 0.18, dtype=np.float32)
        if include_mid_layer:
            # Narrow midground railing/shoulder (~12px at 960 -> ~6px at 518) sitting
            # directly between close foreground (0.90) and far background (0.18),
            # creating a true 3-layer crossing inside the 15x15 band neighborhood.
            mx_lo = max(10, x_lo - 12)
            mx_hi = min(w - 10, x_hi + 12)
            d_hi[y_lo:y_hi, mx_lo:mx_hi] = 0.54
            rgb[y_lo:y_hi, mx_lo:x_lo] = np.array([60, 190, 90], dtype=np.uint8)
            rgb[y_lo:y_hi, x_hi:mx_hi] = np.array([60, 190, 90], dtype=np.uint8)
        d_hi[y_lo:y_hi, x_lo:x_hi] = 0.90

        d518 = cv.resize(d_hi, (sldi_mod.DW, sldi_mod.DH), interpolation=cv.INTER_AREA)
        frames.append(rgb)
        depths.append(d518.astype(np.float32))
    return frames, depths


class Da2SldiInvariantTest(unittest.TestCase):
    def test_01_out_of_band_byte_identity_and_zero_rivalry(self):
        frames, depths = _make_moving_fg_sequence(n_frames=6, vx=18)
        sldi = sldi_mod.SLDI(lookahead_k=0, scale=0.5)
        run = sldi.run_sequence(frames, depths, keep_images=True)
        res = run["results"][-1]

        # 1) Strict 100.0% out-of-band byte identity on BOTH eyes
        self.assertEqual(res["audit"]["out_of_band_exact_rate"], 1.0)
        oob_l = ~res["dilated_band_left"]
        oob_r = ~res["dilated_band_right"]
        self.assertTrue(oob_l.any() and oob_r.any())
        self.assertTrue(np.array_equal(res["left"][oob_l], res["base_left"][oob_l]))
        self.assertTrue(np.array_equal(res["right"][oob_r], res["base_right"][oob_r]))
        self.assertGreater(res["audit"]["active_band_pct"], 1.0)

        # 2) Unified source-space BG_filled -> zero binocular rivalry on shared revealed texels
        bg_filled = res["bg_filled"]
        rev_l = (res["w_ldi_left"] > 0.25) & (res["alpha_eff_left"] < 0.05)
        rev_r = (res["w_ldi_right"] > 0.25) & (res["alpha_eff_right"] < 0.05)
        self.assertTrue(rev_l.any(), "Expected revealed background pixels in left eye")
        self.assertTrue(rev_r.any(), "Expected revealed background pixels in right eye")

        # Every eye pixel's bg_shared matches the exact unified source bg_filled(vf, uf)
        ufl, vfl = res["bg_uf_left"][rev_l], res["bg_vf_left"][rev_l]
        ufr, vfr = res["bg_uf_right"][rev_r], res["bg_vf_right"][rev_r]
        ref_l = sldi_mod._remap(bg_filled, ufl, vfl, interp=cv.INTER_LINEAR, border=cv.BORDER_REPLICATE)
        ref_r = sldi_mod._remap(bg_filled, ufr, vfr, interp=cv.INTER_LINEAR, border=cv.BORDER_REPLICATE)
        self.assertLess(float(np.max(np.abs(res["bg_shared_left"][rev_l] - ref_l))), 1e-4)
        self.assertLess(float(np.max(np.abs(res["bg_shared_right"][rev_r] - ref_r))), 1e-4)

        # Mutually visible source background locations sampled by BOTH eyes are consistent (zero rivalry)
        ul, vl = res["bg_u_left"][rev_l], res["bg_v_left"][rev_l]
        ur, vr = res["bg_u_right"][rev_r], res["bg_v_right"][rev_r]
        common = set(zip(vl.tolist(), ul.tolist())) & set(zip(vr.tolist(), ur.tolist()))
        if common:
            sample = list(common)[:200]
            l_ref = {(int(v), int(u)): bg_filled[int(v), int(u)] for v, u in sample}
            l_map = {(int(v), int(u)): (uf, vf, c) for v, u, uf, vf, c in
                     zip(vl, ul, ufl, vfl, res["bg_shared_left"][rev_l])}
            r_map = {(int(v), int(u)): (uf, vf, c) for v, u, uf, vf, c in
                     zip(vr, ur, ufr, vfr, res["bg_shared_right"][rev_r])}
            for k in sample:
                uf1, vf1, c1 = l_map[k]
                uf2, vf2, c2 = r_map[k]
                # Both eyes evaluate the identical single source field bg_filled
                e1 = float(np.max(np.abs(c1 - sldi_mod._remap(bg_filled, np.array([uf1], 'f4'), np.array([vf1], 'f4'))[0])))
                e2 = float(np.max(np.abs(c2 - sldi_mod._remap(bg_filled, np.array([uf2], 'f4'), np.array([vf2], 'f4'))[0])))
                self.assertLess(max(e1, e2), 1e-4, "Non-zero binocular rivalry vs unified source BG_filled")

    def test_02_paired_fallback_symmetry_on_3layer_conflict(self):
        frames, depths = _make_moving_fg_sequence(n_frames=3, vx=10, include_mid_layer=True)
        sldi = sldi_mod.SLDI(lookahead_k=0, scale=0.5)
        run = sldi.run_sequence(frames, depths, keep_images=True)
        res = run["results"][-1]

        self.assertTrue(res["conflict_mask"].any(), "Expected 3-layer crossing to trigger source-space conflict_mask")
        # Conflict gate zeros band_conf strictly in source space -> both eyes fall back identically
        self.assertEqual(float(np.max(res["band_conf"][res["conflict_mask"]])), 0.0)
        self.assertGreater(res["audit"]["paired_fallback_pct"], 0.0)
        # Wherever source band_conf is 0 everywhere (full conflict test via manual check), eyes match base
        # Verify out-of-band exactness remains 100%
        self.assertEqual(res["audit"]["out_of_band_exact_rate"], 1.0)

    def test_03_overlay_mask_isolation(self):
        frames, depths = _make_moving_fg_sequence(n_frames=5, vx=14)
        # Put a bright HUD / subtitle box in the bottom strip with an artificial depth cliff inside it
        ov518 = np.zeros((sldi_mod.DH, sldi_mod.DW), dtype=np.uint8)
        ov518[220:275, 110:410] = 255

        for t in range(len(frames)):
            # Corrupt RGB and depth inside the HUD strip
            frames[t][405:505, 200:760] = np.array([255, 255, 0], dtype=np.uint8)
            depths[t][225:270, 120:400] = 0.95

        sldi = sldi_mod.SLDI(lookahead_k=0, scale=0.5)
        run = sldi.run_sequence(frames, depths, overlay_masks=ov518, keep_images=True)
        res = run["results"][-1]

        ov_bool = ov518 >= 128
        # 1) Masked HUD never triggers band splitting
        self.assertEqual(float(np.max(res["band_conf"][ov_bool])), 0.0)
        # 2) Masked HUD never enters background registration blocks
        ov_blk = cv.resize(ov_bool.astype(np.float32), (sldi_mod.LW, sldi_mod.LH), interpolation=cv.INTER_LINEAR)
        ov_blk = ov_blk.reshape(sldi_mod.BH, 8, sldi_mod.BW, 8).max(axis=(1, 3)) > 0.5
        self.assertFalse(bool(np.any(res["reg_bg_blocks"][ov_blk])))
        # 3) Masked HUD never writes into the 960x540 background pool
        ov960 = cv.resize(ov_bool.astype(np.float32), (sldi_mod.SW, sldi_mod.SH), interpolation=cv.INTER_NEAREST) > 0.5
        self.assertFalse(bool(np.any(res["pool_write_mask"][ov960])))
        self.assertEqual(int(np.max(res["pool"].bg_obs_cnt[ov960])), 0)

    def test_04_dynamic_background_guard(self):
        static_bg = _make_textured_bg(540, 960, seed=21)

        def flashing_bg(t):
            bg = static_bg.copy()
            # Realistic stage LED panel (~11% of frame area, does NOT trigger global scene cut)
            # flashing sharply between dark blue and bright magenta on every frame.
            if t % 2 == 0:
                bg[60:260, 60:340] = np.array([25, 35, 190], dtype=np.uint8)
            else:
                bg[60:260, 60:340] = np.array([235, 45, 210], dtype=np.uint8)
            return bg

        frames, depths = _make_moving_fg_sequence(n_frames=6, x0=560, vx=16, bg_override=flashing_bg)
        sldi = sldi_mod.SLDI(lookahead_k=0, scale=0.5)
        run = sldi.run_sequence(frames, depths, keep_images=True)
        res = run["results"][-1]

        self.assertEqual(res["audit"]["cut"], 0, "Local stage LED panel must not trigger a global scene cut")
        self.assertGreater(res["audit"]["dynamic_bg_pct"], 5.0, "Flashing stage LED panel must be detected as dynamic")
        dyn = res["dynamic_mask"]
        self.assertFalse(bool(np.any(res["pool_write_mask"][dyn])), "Dynamic tiles must not write into pool")
        self.assertFalse(bool(np.any(res["pool_borrow_mask"][dyn])), "Dynamic tiles must not borrow from pool")
        # Inside dynamic tiles, L1b borrow count must be strictly 0
        self.assertEqual(int(np.count_nonzero((res["bg_tier"] == sldi_mod.TIER_L1B) & dyn)), 0)

    def test_05_vod_lookahead_gain_and_scene_cut_truncation(self):
        # Continuous rightward motion over static textured background -> K=3 should borrow future real BG (L1a > 0)
        frames, depths = _make_moving_fg_sequence(n_frames=8, x0=240, vx=24, box_w=120)
        sldi_k0 = sldi_mod.SLDI(lookahead_k=0, scale=0.5)
        sldi_k3 = sldi_mod.SLDI(lookahead_k=3, scale=0.5)
        run_k0 = sldi_k0.run_sequence(frames, depths, keep_images=True)
        run_k3 = sldi_k3.run_sequence(frames, depths, keep_images=True)

        l1a_k0 = sum(a["l1a_px"] for a in run_k0["audits"])
        l1a_k3 = sum(a["l1a_px"] for a in run_k3["audits"])
        self.assertEqual(l1a_k0, 0)
        self.assertGreater(l1a_k3, 0, "VOD K=3 lookahead must achieve positive L1a future background recovery")

        # Hard scene cut between frame 2 and frame 3 -> frame 2 MUST NOT borrow across the cut!
        cut_frames = [f.copy() for f in frames]
        cut_depths = [d.copy() for d in depths]
        # Replace post-cut frames (t >= 3) with a completely different bright scene
        for t in range(3, len(cut_frames)):
            cut_frames[t] = np.full_like(cut_frames[t], [235, 225, 200], dtype=np.uint8)
            cut_depths[t] = np.full_like(cut_depths[t], 0.25, dtype=np.float32)

        sldi_cut = sldi_mod.SLDI(lookahead_k=3, scale=0.5)
        run_cut = sldi_cut.run_sequence(cut_frames, cut_depths, keep_images=True)
        # Frame 2 is immediately before the hard cut at frame 3 -> zero future pixels borrowed
        self.assertEqual(run_cut["audits"][2]["l1a_px"], 0, "Lookahead borrowed across a hard scene cut!")
        self.assertEqual(int(np.count_nonzero(run_cut["results"][2]["bg_src_offset"] > 0)), 0)
        self.assertEqual(run_cut["audits"][3]["cut"], 1, "Scene cut at frame 3 should be detected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
