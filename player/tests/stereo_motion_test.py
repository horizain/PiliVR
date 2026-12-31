"""Synthetic controls for the on-device motion audit. No headset or media required."""
import unittest

import stereo_motion as audit

try:
    import numpy as np
except ImportError:
    np = None


def log(present=60, depth=30, flat=0, factor=2):
    # Reporters are independent. In particular, these are not frame-by-frame
    # pairs, and an XR refresh is not evidence of a new video frame.
    def video(flat_count):
        return (f"VIDEO stream=1 mode=518 level=3 trackFps=30.00 flat={flat_count} "
                f"expired={min(flat_count, 14)}")

    def cadence(rate):
        return ("CADENCE stream=1 level=3 trackFps=30.00 view=0 eco=false "
                f"latchFps=30 acceptedDepthFps={depth} outputFps={30 * factor} presentFps={rate}")

    return [video(5), cadence(3), "XR focused=1 display=72.0", cadence(present),
            video(flat), cadence(present), video(0), cadence(present), cadence(4), video(2)]


class Playback(unittest.TestCase):
    def test_independent_windows_and_rate(self):
        for factor in (1, 2):
            report, failures = audit.playback(log(30 * factor, factor=factor), factor)
            self.assertFalse(failures)
            self.assertEqual((report["videoWindows"], report["cadenceWindows"]), (2, 3))
            self.assertEqual(report["flat"], 0)

    def test_new_frames_and_flat_fallback(self):
        report, failures = audit.playback(log(27.3, 9.91, 28), 2)
        self.assertEqual(report["expired"], 14)
        self.assertEqual(set(failures), {"presentFps", "acceptedDepthFps", "flat"})
        self.assertEqual(audit.playback(log(12.67), 2)[1], ["presentFps"])
        self.assertEqual(audit.playback(log(flat=1), 2)[1], ["flat"])

    def test_invalid_samples_cannot_pass(self):
        for sample in (log()[:5], log(float("nan")), log(depth=-1)):
            with self.assertRaises(ValueError):
                audit.playback(sample, 2)
        for token, new in (("stream=1", "stream=2"), ("mode=518", "mode=448"),
                           ("flat=0", ""), ("trackFps=30.00", "trackFps=0")):
            sample = log()
            sample[4] = sample[4].replace(token, new)
            with self.assertRaises(ValueError):
                audit.playback(sample, 2)

    def test_renderer_fallback_at_full_rate(self):
        with self.assertRaises(ValueError):
            audit.playback(log(), 2, require_camera=True)
        for factor in (1, 2):
            sample = log(30 * factor, factor=factor)
            for i in (4, 6):
                sample[i] += (f" frames={90 * factor} cameraFrames=90 "
                              f"cameraMidFrames={90 * (factor - 1)}")
            report, failures = audit.playback(sample, factor, require_camera=True)
            self.assertFalse(failures)
            self.assertEqual(report["cameraMidFrames"], 180 * (factor - 1))
            sample[4] = sample[4].replace("cameraFrames=90", "cameraFrames=89")
            self.assertEqual(audit.playback(sample, factor, require_camera=True)[1], ["cameraPath"])
        sample[4] = sample[4].replace("cameraFrames=89", "cameraFrames=180").replace(
            "cameraMidFrames=90", "cameraMidFrames=0")
        self.assertEqual(audit.playback(sample, 2, require_camera=True)[1], ["cameraPath"])


@unittest.skipIf(np is None, "NumPy is required for RGB comparisons")
class Geometry(unittest.TestCase):
    @staticmethod
    def scene(leg=12):
        views = np.full((5, 3, 432, 608, 3), 187, np.uint8)
        for n, frame in enumerate(views):
            for image, direction in zip(frame, (0, 1, -1)):
                # Fixed backdrop. The silhouette moves independently.
                x = 135 + 2 * n + leg * direction
                image[:, x:x + 78] = 80
                image[:, 355:485 + direction * 5] = 85
        return views

    def test_flat_and_jump(self):
        views = self.scene()
        self.assertEqual(audit.geometry(views)[1], [])
        views[2, 1:] = views[2, 0]
        report, failures = audit.geometry(views)
        self.assertEqual(report["doorJumps"], 2)
        self.assertEqual(report["equalEyes"], 1)
        self.assertEqual(set(failures), {"equalEyes", "doorJumps"})

    def test_no_credit_for_flattening_foreground(self):
        reference = self.scene()[::-1]
        report, failures = audit.geometry(self.scene(6), reference)
        self.assertEqual(report["matched"], 5)
        self.assertEqual(report["referenceSeparationPx"], 14)
        self.assertEqual(report["separationPx"], 2)
        self.assertEqual(failures, ["foregroundSeparation"])
        self.assertFalse(audit.geometry(self.scene(), reference)[1])

    def test_jagged_contour_is_independent_of_door_motion(self):
        reference = self.scene()
        views = reference.copy()
        # Move both eyes together so the foreground disparity cannot change.
        views[:, 1:, ::2, :300] = np.roll(views[:, 1:, ::2, :300], 3, axis=3)
        report, failures = audit.geometry(views, reference)
        self.assertEqual(report["doorJumps"], 0)
        self.assertEqual(report["contourP95Px"], [0.0, 6.0])
        self.assertEqual(failures, ["contourRoughness"])

    def test_incompatible_input(self):
        views = self.scene()
        with self.assertRaises(ValueError):
            audit.geometry(views[:4])
        with self.assertRaises(ValueError):
            audit.geometry(views[:, :, :, :-1])
        duplicate = views.copy()
        duplicate[1:] = duplicate[0]
        with self.assertRaises(ValueError):
            audit.geometry(duplicate, views)
        views[0, 0, :, 480:495] = 85
        with self.assertRaises(ValueError):
            audit.geometry(views)


if __name__ == "__main__":
    unittest.main()
