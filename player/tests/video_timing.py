"""Offline regression tests for collect.py. No device connection required."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import timing_summary
import collect
from verify import video_windows


class VideoTiming(unittest.TestCase):
    window = "VIDEO stream=1 mode=518 frames=90 inferred=90 fps=30.0 skipped=0"

    def test_av1_status_exposes_decoder_without_paths(self):
        log = ("12-26 12:00:00.000 I/PiliPlayer(  123): AV1 stream=3 decoder=c2.qti.av1.decoder "
               "hardware=true shown=120 skipped=1 path=private.mp4 clockMs=71137 decoder=private.mp4\n"
               "12-26 12:00:01.000 I/PiliPlayer(  123): STATS stream=3 played=80 video=0 shown=0 lost=0")
        with patch.object(collect, "adb", side_effect=["123", log]), patch("builtins.print") as out:
            collect.status()
        line = str(out.call_args_list)
        self.assertIn("decoder=c2.qti.av1.decoder", line)
        self.assertIn("shown=120", line)
        self.assertIn("played=80", line)
        self.assertNotIn("shown=0", line)
        self.assertNotIn("private", line)
        self.assertNotIn("71137", line)
        log+="\n12-26 12:00:02.000 I/PiliPlayer(  123): STATS stream=4 played=100 video=64 shown=59 lost=5"
        with patch.object(collect, "adb", side_effect=["123", log]), patch("builtins.print") as out:
            collect.status()
        line=str(out.call_args_list)
        self.assertNotIn("c2.qti.av1.decoder", line)
        self.assertIn("shown=59", line)

    def test_status_reports_rates_and_first_frame_without_paths(self):
        log = ("12-26 12:00:00.000 I/PiliPlayer(  123): CADENCE stream=3 level=0 view=0 trackFps=25.00 "
               "signalFps=25.00 latchFps=24.98 outputFps=24.98 presentFps=24.97 software=false file=private.mp4\n"
               "12-26 12:00:01.000 I/PiliPlayer(  123): LOCAL stream=4 decoderError=true latched=0 path=/private\n")
        with patch.object(collect, "adb", side_effect=["123", log]), patch("builtins.print") as out:
            collect.status()
        lines = " ".join(str(call) for call in out.call_args_list)
        self.assertIn("presentFps=24.97", lines)
        self.assertIn("decoderError=true latched=0", lines)
        self.assertNotIn("private", lines)

    def test_status_isolates_compositor_metrics_by_exact_package(self):
        line="12-26 12:00:01.000 I/PxrMetric(  123): "
        package=collect.PACKAGE+".mac"
        log=(line+"FPS=61/90,FrmGpu=17.34ms,ATWGPU=16.52ms,FrmLate=27,VsyncDelay=2,"
             "LayerCnt=4,Pkg="+package+",FrmId=4321,MTP=private\n"+
             line+"FPS=33/90,Pkg="+collect.PACKAGE+",FrmId=2222\n")
        with patch.object(collect,"adb",side_effect=["123",log]),patch("builtins.print") as out:
            collect.status(package)
        out.assert_called_once_with("12:00:01.000 METRIC FPS=61/90 FrmGpu=17.34ms ATWGPU=16.52ms FrmLate=27 VsyncDelay=2 LayerCnt=4")

    def test_status_motion_counts_only(self):
        fields=("MOTION stream=3 src=90 mid=88 predicted=1 pairs=89 cuts=1 unpaired=0 "
                "omitted=0 maxReady=3 maxGapMs=27.78 windowMs=3000.00 "
                "oneTick=125 twoTicks=52 threePlus=2 withXrGap=1 fourPlus=1 repeatedSpan=3")
        log="12-26 12:00:02.000 I/PiliXR(  123): "+fields+" file=private.mp4 src=private"
        with patch.object(collect,"adb",side_effect=["123",log]),patch("builtins.print") as out:
            collect.status()
        out.assert_called_once_with("12:00:02.000 "+fields)

    def test_status_eco_cadence(self):
        fields="ECO requested=1 active=1 periodNs=25000000"
        log="12-26 12:00:02.000 I/PiliXR(  123): "+fields+" file=private.mp4"
        with patch.object(collect,"adb",side_effect=["123",log]),patch("builtins.print") as out:
            collect.status()
        out.assert_called_once_with("12:00:02.000 "+fields)

    def test_status_display_shortcut(self):
        prefix="12-26 12:00:02.000 I/PiliPlayer(  123): DISPLAY "
        for preset in ("1920 playbackHz=72 saved=false","2400 playbackHz=90 saved=true"):
            log=prefix+"preset="+preset+"\n"+prefix+"preset="+preset+" path=private.mp4"
            with patch.object(collect,"adb",side_effect=["123",log]),patch("builtins.print") as out:
                collect.status()
            out.assert_called_once_with("12:00:02.000 DISPLAY preset="+preset)
            with patch.object(collect,"adb",side_effect=["123",log+"\n"+prefix+"saved eye=2880"]),patch("builtins.print") as out:
                collect.status()
            out.assert_not_called()

    def test_status_depth_alignment(self):
        fields="VIDEO stream=1 pts=1000000000 inputPts=1033333000 leadUs=33333 exact=90 warped=0 flat=0"
        log="12-26 12:00:03.000 I/PiliXR(  123): "+fields+" inputPts=private.mp4"
        with patch.object(collect,"adb",side_effect=["123",log]),patch("builtins.print") as out:
            collect.status()
        out.assert_called_once_with("12:00:03.000 "+fields)

    def test_stages(self):
        trace = "\n".join([
            "GPU_TIMING width=518 stage=disp gpuMs=99.0",
            self.window,
            "QNN_TIMING width=518 packMs=0.2 executeMs=14.5 totalMs=14.7",
            "PIPE_TIMING width=518 processMs=21.0 dispHostMs=0.6",
            "GPU_TIMING width=448 stage=disp gpuMs=12.0",
            "GPU_TIMING width=518 stage=luma gpuMs=0.2",
            "GPU_TIMING width=518 stage=flow gpuMs=1.5",
            "GPU_TIMING width=518 stage=mid gpuMs=3.5",
            "GPU_TIMING width=518 stage=disp gpuMs=3.2",
            "GPU_TIMING width=518 stage=disp gpuMs=1.8",
            self.window,
        ])
        report = timing_summary(trace, 518)
        self.assertEqual(report["stage_samples"]["dispGpuMs"], 2)
        self.assertEqual(report["dispGpuMs"], {"p50": 1.8, "p95": 3.2})
        self.assertEqual(report["midGpuMs"]["p50"], 3.5)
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

    def test_htp_samples(self):
        line="HTP_PROFILE width=518 accelMs=28.1 npuMs=27.0 waitMs=1.1 hostRpcMs=29.0 dspRpcMs=-1.0 vtcmMs=0.0 powerMs=-1.0"
        call="QNN_TIMING width=518 packMs=0.2 executeMs=29.7 totalMs=30.0 shared="
        report=timing_summary("\n".join([line,self.window,call+"1",line,call+"0",
            line.replace("518","448"),self.window,line]),518)
        self.assertEqual(report["io_samples"],{"shared":1,"raw":1})
        self.assertEqual(report["stage_samples"]["npuMs"],1)
        self.assertEqual(report["stage_samples"]["executeMs"],2)
        self.assertEqual(report["hostRpcMs"]["p95"],29.0)
        self.assertEqual(report["waitMs"]["p50"],1.1)
        self.assertEqual(report["vtcmMs"]["p95"],0)
        self.assertNotIn("dspRpcMs",report)
        self.assertNotIn("powerMs",report)

    def test_trial_uses_fixed_demo_without_gestures(self):
        with patch.object(sys,"argv",["collect.py","--e4-trial","heads2"]), \
             patch.object(collect,"packaged_widths",return_value=(448,518)), \
             patch.object(collect,"checked_apk") as check, patch.object(collect,"run") as run:
            collect.main()
        check.assert_called_once_with(collect.BUILD/"PiliVR-518-heads2-30fps-test.apk")
        run.assert_called_once_with("30fps","sustain",eye=2400,width=518,variant="518-heads2")

    def test_unavailable(self):
        report = timing_summary(self.window + "\n" + self.window, 518)
        self.assertEqual(report["stage_samples"]["dispGpuMs"], 0)
        self.assertNotIn("dispGpuMs", report)
        self.assertNotIn("flowGpuMs", report)

    def test_async_windows_use_independent_depth_counts(self):
        line=self.window.replace("inferred=90", "inferred=40")+" asyncDepth=1 reused=45 flat=5 maxAgeMs=103.5"
        report=timing_summary("\n".join([self.window,line,line]),518)
        self.assertEqual(report["depth"],dict(inferred=80,reused=90,flat=10,maxAgeMs=103.5))
        self.assertEqual(report["window_fps"],[30.,30.])

    def test_paired_depth_windows(self):
        good=self.window+" asyncDepth=1 acceptedDepthFps=30.00 exact=90 flat=0"
        late=self.window.replace("inferred=90","inferred=89")+" asyncDepth=1 acceptedDepthFps=29.67 exact=88 flat=1"
        report=timing_summary("\n".join([self.window,good,late]),518)
        self.assertEqual(report["depth"]["inferred"],179)
        self.assertEqual(report["depth"]["exact"],178)
        self.assertEqual(report["acceptedDepthFps"],[30.,29.67])

    def test_interpolated_window_rejected(self):
        with self.assertRaises(ValueError):
            timing_summary(self.window + "\n" + self.window.replace("frames=90", "frames=180"), 518)


if __name__ == "__main__":
    unittest.main()
