"""Offline regression tests for collect.py. No device connection required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import timing_summary
from verify import video_windows


class VideoTiming(unittest.TestCase):
    window = "VIDEO stream=1 mode=518 frames=90 inferred=90 fps=30.0 skipped=0"

    def test_stages(self):
        trace = "\n".join([
            "GPU_TIMING width=518 stage=disp gpuMs=99.0",
            self.window,
            "QNN_TIMING width=518 packMs=0.2 executeMs=14.5 totalMs=14.7",
            "PIPE_TIMING width=518 processMs=21.0 dispHostMs=0.6",
            "GPU_TIMING width=448 stage=disp gpuMs=12.0",
            "GPU_TIMING width=518 stage=luma gpuMs=0.2",
            "GPU_TIMING width=518 stage=flow gpuMs=1.5",
            "GPU_TIMING width=518 stage=disp gpuMs=3.2",
            "GPU_TIMING width=518 stage=disp gpuMs=1.8",
            self.window,
        ])
        report = timing_summary(trace, 518)
        self.assertEqual(report["stage_samples"]["dispGpuMs"], 2)
        self.assertEqual(report["dispGpuMs"], {"p50": 1.8, "p95": 3.2})
        self.assertEqual(report["flowGpuMs"]["p50"], 1.5)
        self.assertEqual(report["processMs"]["p95"], 21.0)
        self.assertEqual(report["dispHostMs"]["p50"], 0.6)
        self.assertEqual(report["totalMs"]["p95"], 14.7)

    def test_video_window_versions(self):
        for host in ("", "dispMs", "dispHostMs"):
            line = "VIDEO stream=1 mode=518 level=2 frames=90 "
            if host:
                line += "inferred=90 "
            line += "skipped=1 fps=30.0 avg=23.5 max=29.2 infer=20.1 "
            if host:
                line += f"ncnn=18.0 mot=0.0 {host}=0.5 "
            line += "pts=40000000 eye=2400x1350"
            self.assertEqual(video_windows(line, 518, 2400),
                             [("90", "1", "30.0", "23.5", "29.2", "20.1")])
            self.assertFalse(video_windows(line, 448, 2400))

    def test_full_windows_and_30fps_budget(self):
        trace="\n".join([
            self.window,
            "QNN_TIMING width=518 packMs=0.2 executeMs=32.0 totalMs=32.2",
            "PIPE_TIMING width=518 processMs=41.5 dispHostMs=1.0 captureMs=5.4 postMs=1.9 slotMs=0.1",
            "GPU_TIMING width=518 stage=stereo gpuMs=6.2",
            "QNN_TIMING width=518 packMs=0.3 executeMs=34.1 totalMs=34.4",
            "PIPE_TIMING width=518 processMs=45.0 dispHostMs=1.1 captureMs=6.1 postMs=-1.0 slotMs=0.3",
            self.window+" misses=0 waits=24 prefetched=11 trackFps=29.970 signalFps=29.9",
            "QNN_TIMING width=518 packMs=5.0 executeMs=88.0 totalMs=93.0",
        ])
        report=timing_summary(trace,518)
        self.assertEqual(report["over_30fps_budget"],{"executeMs":1,"processMs":2})
        self.assertEqual(report["qnn_samples"],2)
        self.assertEqual(report["stereoGpuMs"]["p50"],6.2)
        self.assertEqual(report["captureMs"]["p95"],6.1)
        self.assertEqual(report["slotMs"]["p95"],0.3)
        self.assertEqual(report["stage_samples"]["postMs"],1)
        self.assertEqual(report["trackFps"],[29.97])
        self.assertEqual(report["signalFps"],[29.9])
        self.assertEqual((report["misses"],report["waits"],report["prefetched"]),(0,24,11))

    def test_unavailable(self):
        report = timing_summary(self.window + "\n" + self.window, 518)
        self.assertEqual(report["stage_samples"]["dispGpuMs"], 0)
        self.assertNotIn("dispGpuMs", report)
        self.assertNotIn("flowGpuMs", report)

    def test_interpolated_window_rejected(self):
        with self.assertRaises(ValueError):
            timing_summary(self.window + "\n" + self.window.replace("frames=90", "frames=180"), 518)


if __name__ == "__main__":
    unittest.main()
