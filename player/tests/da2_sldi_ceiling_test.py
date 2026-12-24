"""Deterministic unit & invariant tests for bench/da2_sldi_ceiling.py (Track 3A)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import da2_sldi_ceiling as ceiling  # noqa: E402


class Da2SldiCeilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = ceiling.run_benchmark(size=(640, 360), frames=12, verbose=False)

    def test_01_gt_mask_gt_bg_ceiling(self):
        for scen in ceiling.SCENARIO_NAMES:
            base = self.results[scen]["SingleLayer_Base"]
            gt = self.results[scen]["LDI_GT_Mask_GT_Bg"]
            self.assertGreater(gt["halo_psnr_db"], 36.0, f"{scen} GT halo PSNR too low")
            self.assertLess(gt["disocc_mae"], 2.0, f"{scen} GT disocc MAE too high")
            self.assertLess(
                gt["bg_drag_px"],
                0.2 * base["bg_drag_px"],
                f"{scen} GT bg_drag did not drop >80% vs SingleLayer_Base",
            )
            self.assertEqual(gt["bino_rivalry"], 0.0, f"{scen} GT binocular rivalry non-zero")

    def test_02_2d_normal_decontam_beats_base(self):
        for scen in ("motion_blur_edge", "angled_pillar_35deg"):
            base = self.results[scen]["SingleLayer_Base"]
            est = self.results[scen]["LDI_Est_Mask_GT_Bg"]
            self.assertGreater(est["halo_psnr_db"], base["halo_psnr_db"], scen)
            self.assertLess(
                est["edge_bleed_mae"],
                0.5 * base["edge_bleed_mae"],
                f"{scen} 2D-normal decontamination failed to cut edge_bleed_mae >50%",
            )
            self.assertLess(est["disocc_mae"], base["disocc_mae"], scen)
            self.assertEqual(est["bino_rivalry"], 0.0, scen)

    def test_03_full_source_ldi_beats_base_on_static_bg(self):
        for scen in ("hard_person_static_bg", "motion_blur_edge", "angled_pillar_35deg"):
            base = self.results[scen]["SingleLayer_Base"]
            full = self.results[scen]["LDI_Est_Mask_Est_Bg"]
            self.assertLess(
                full["bg_drag_px"],
                0.5 * base["bg_drag_px"],
                f"{scen} full sLDI bg_drag_px did not drop >=50%",
            )
            self.assertLess(
                full["disocc_mae"],
                0.8 * base["disocc_mae"],
                f"{scen} full sLDI disocc_mae did not drop markedly",
            )
            self.assertGreater(full["halo_psnr_db"], base["halo_psnr_db"], scen)
            self.assertEqual(full["bino_rivalry"], 0.0, scen)

    def test_04_dynamic_background_guard(self):
        guarded, unguarded = ceiling.measure_dynamic_guard(size=(640, 360), frames=12)
        bench_dyn = self.results["dynamic_stage_bg"]["LDI_Est_Mask_Est_Bg"]
        self.assertAlmostEqual(guarded["dyn_bg_stale_pct"], bench_dyn["dyn_bg_stale_pct"], places=4)
        self.assertLess(
            guarded["dyn_bg_stale_pct"],
            8.0,
            f"guarded dyn_bg_stale_pct too high: {guarded['dyn_bg_stale_pct']}",
        )
        self.assertLess(
            guarded["dyn_bg_stale_pct"],
            0.5 * unguarded["dyn_bg_stale_pct"],
            f"guard failed to halve stale copies: guarded={guarded['dyn_bg_stale_pct']} vs unguarded={unguarded['dyn_bg_stale_pct']}",
        )
        self.assertLess(
            guarded["disocc_mae"],
            unguarded["disocc_mae"],
            "guard should also reduce disocc_mae on changing background",
        )

    def test_05_reproducibility(self):
        again = ceiling.run_benchmark(size=(640, 360), frames=12, verbose=False)
        self.assertEqual(again, self.results)


if __name__ == "__main__":
    unittest.main(verbosity=2)
