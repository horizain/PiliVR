"""Deterministic negative controls for the v19 frozen replay contract."""
import unittest
import stereo_replay as replay
try:
    import numpy as np
except ImportError:
    np = None


class Contracts(unittest.TestCase):
    def test_incomplete_or_crossed_pair(self):
        lines = []
        for i in range(replay.WARMUP, replay.WARMUP + replay.SCORED):
            for mid in (1, 0):
                lines.append(f"{i} {mid} {(i-mid)*33333333} {i*33333333} 22 .037 .14 0 0 1 1")
        replay.parse_index(lines)
        shifted = lines.copy()
        midpoint = shifted[2].split()
        midpoint[2] = str(int(midpoint[2]) + 1)
        shifted[2] = " ".join(midpoint)
        for bad in (lines[:-1], lines[1:] + [lines[0]], [lines[2]] + lines[1:], shifted):
            with self.assertRaises(ValueError):
                replay.parse_index(bad)

    def test_rare_folds_must_improve_in_rows_and_poses(self):
        ref = dict(badFrames=[3, 29], badRows=[3, 62])
        cur = dict(badFrames=[3, 14], badRows=[3, 31])
        self.assertFalse(replay.thresholds(ref, cur))
        cur["badFrames"] = [3, 15]
        self.assertEqual(replay.thresholds(ref, cur), ["badFramesRight"])
        cur["badRows"] = [4, 32]
        self.assertEqual(set(replay.thresholds(ref, cur)), {"badFramesRight", "badRowsLeft", "badRowsRight"})

    def test_steady_rate_is_not_enough(self):
        s = dict(durationMs=10000, source=285, depth=285, output=570, present=570, thermalMax=0)
        self.assertEqual(replay.sustain(s, 2, 120, 100)[1], [])
        s.update(thermalMax=3, depth=284, present=569)
        self.assertEqual(set(replay.sustain(s, 2, 134, 100)[1]),
                         {"thermal", "depth", "present", "deliveryP95"})


@unittest.skipIf(np is None, "NumPy required for pixel tests")
class Pixels(unittest.TestCase):
    @staticmethod
    def sample():
        v = np.full((12, 3, 432, 608, 3), 187, np.uint8)
        for n, frame in enumerate(v):
            for image, sign in zip(frame, (0, 1, -1)):
                x = 135 + n + sign * 12
                image[:, x:x + 78] = 80
                image[:, 355:485 + sign * 5] = 85
        return v

    def test_equal_midpoint_or_missing_reference_rows(self):
        views = self.sample()
        base, _ = replay.analyze(views)
        views[0, 1:] = views[0, 0]
        _, summary = replay.analyze(views)
        self.assertEqual(summary["mid"]["flat"], 1)
        self.assertEqual(summary["source"]["flat"], 0)
        altered = base.copy()
        altered[2] = altered[2]._replace(rows=np.zeros_like(base[2].rows))
        with self.assertRaises(ValueError):
            replay.paired(base, altered)
        self.assertFalse(replay.paired(base, base)[1])

    def test_moving_camera_and_wrong_background(self):
        pts = np.zeros((2, 2, 12, 2, 2))
        pts[:, :, :, 1] = 6
        scores, issues = replay.backgrounds(pts, np.ones((2, 2, 12)))
        self.assertEqual(scores, [[0, 0], [0, 0]])
        self.assertFalse(issues)
        pts[1, 0, :, 1, 0] += 4
        pts[1, 1, :, 1, 0] += 3
        sharp = np.ones((2, 2, 12))
        sharp[0, 1] *= .9
        self.assertEqual(replay.backgrounds(pts, sharp)[1], ["left.lostDetail", "right.backgroundMotion"])
        pts[1, 1, :, 1, 0] -= 1
        sharp.fill(1)
        self.assertFalse(replay.backgrounds(pts, sharp)[1])
        pts[0, 1, 1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            replay.backgrounds(pts, sharp)


if __name__ == "__main__":
    unittest.main()
