"""Failure examples for the fixed-work performance gate. No headset required."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from stereo_budget import GROUPS, compare, parse
from stereo_motion import playback


def records(costs=(44, 45), both=True, start=48):
    rows = [f"begin mode {int(both)} start {start} count {GROUPS} refresh 72"]
    for i in range(start - 2, start + GROUPS):
        for kind in range(int(both), -1, -1):
            rows.append(f"ref {i} {kind} {i * 2 + kind} 210 217 611417 1 .037 .145")
    for cost in costs:
        for n in range(GROUPS):
            rows.append(f"fence 0 {start+n} {n+1} {(n+1)*cost}")
        rows.append(f"time 0 {cost} 0 {GROUPS} {GROUPS}")
    return rows


class TimingControls(unittest.TestCase):
    def test_speedup_needs_two_independent_decisions(self):
        ref = parse(records((54, 58)), 48, True)
        fast = compare(ref, parse(records((38, 39)), 48, True))
        self.assertTrue(fast["beyondNoise"])
        self.assertFalse(fast["withinBudget"])
        self.assertGreater(fast["excessMs"], 5)
        near = compare(ref, parse(records((52, 52)), 48, True))
        self.assertFalse(near["beyondNoise"])
        accepted = compare(ref, parse(records((32, 33)), 48, True))
        self.assertTrue(accepted["withinBudget"] and accepted["beyondNoise"])

    def test_coverage_and_identity(self):
        rows = records()
        ref = parse(rows, 48, True)
        for start, both in ((48, False), (118, True)):
            with self.assertRaises(ValueError):
                parse(rows, start, both)
        for broken in (rows[1:], rows[:-1], rows[:10]+rows[11:], rows[:35]+rows[36:],
                       rows[:-11], rows[:8]+rows[9:10]+rows[8:9]+rows[10:]):
            with self.assertRaises(ValueError):
                parse(broken, 48, True)
        for old, new in (("ref 49 1 99", "ref 49 1 98"), (".037", ".036")):
            other = [r.replace(old, new) for r in rows]
            with self.assertRaises(ValueError):
                compare(ref, parse(other, 48, True))

    def test_impossible_timings_and_pixel_difference(self):
        for wrong in ("time 0 15 0 10 10", "time 0 nan 0 10 10", "time 0 45 1 10 10",
                      "time 0 45 0 10 11", "time 1 45 0 10 10", "mismatch 0 57"):
            with self.assertRaises(ValueError):
                parse(records()[:-1] + [wrong], 48, True)

    def test_missing_oracle_arm(self):
        with self.assertRaises(ValueError):
            parse(records(), 48, True, baseline=True)

    def test_stereo_without_flat_frames_can_still_miss_half_the_sources(self):
        video = "VIDEO stream=1 mode=518 level=3 trackFps=30 flat=0 expired=0"
        cadence = ("CADENCE stream=1 level=3 view=0 trackFps=30 eco=false "
                   "latchFps=15.675 acceptedDepthFps=15.675 outputFps=31.335 presentFps=31.105")
        report, failures = playback([video, cadence] * 4, 2)
        self.assertEqual(report["flat"], 0)
        self.assertEqual(set(failures), {"latchFps", "acceptedDepthFps", "outputFps", "presentFps"})


class PlaybackTrace(unittest.TestCase):
    def test_expired_then_gap_then_late_result(self):
        # This is an observation of v18. It pins the failure that the audit
        # must detect, without requiring newer players to produce that failure.
        tests = Path(__file__).resolve().parent
        trace = tests / "data" / "stereo_gap_518.events"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "trace"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-pthread",
                            "-I", tests.parent / "native", tests / "StereoPlaybackTraceTest.cpp",
                            "-o", exe], check=True)
            output = subprocess.check_output([exe, trace], text=True)
            counts = dict(word.split("=") for word in output.split())
            self.assertEqual((counts["expired"], counts["missing"], counts["flat"]), ("2", "1", "3"))
            self.assertEqual((counts["selections"], counts["sources"], counts["xr"]), ("4", "4", "7"))
            # The buffered output may consume the old generation only at the
            # recorded boundary. Pretending it was a normal selection must fail.
            corrupted = Path(tmp) / "invalid.events"
            before = trace.read_text()
            after = before.replace("18 68 10 913617000", "18 68 2 913617000", 1)
            self.assertNotEqual(after, before)
            corrupted.write_text(after)
            result = subprocess.run([exe, corrupted], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("wrong shot", result.stderr)


if __name__ == "__main__":
    unittest.main()
