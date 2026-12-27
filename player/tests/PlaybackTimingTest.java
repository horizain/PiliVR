package dev.pilivr.zipplayer;

final class PlaybackTimingTest {
    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }

    public static void main(String[] args) {
        check(PlaybackTiming.stickSeekTarget(250, 10000, 400) == 250, "short film must not rewind on forward");
        check(PlaybackTiming.stickSeekTarget(400, -5000, 400) == 0, "rewind from short film end");
        check(PlaybackTiming.stickSeekTarget(9990, 10000, 10000) == 9990, "inside end guard");
        check(PlaybackTiming.stickSeekTarget(9001, 10000, 10000) == 9500, "subsecond forward");
        check(PlaybackTiming.stickSeekTarget(100, -5000, 0) == 0, "clamp at start");
        check(PlaybackTiming.stickSeekTarget(100, 10000, 0) == 10100, "unknown duration");
        check(PlaybackTiming.stickSeekLabel(0).equals("保持当前"), "no change");
        check(PlaybackTiming.stickSeekLabel(499).equals("快进 +0.499s"), "small positive delta");
        check(PlaybackTiming.stickSeekLabel(-1).equals("回退 -0.001s"), "small negative delta");
        check(PlaybackTiming.stickSeekLabel(-500).equals("回退 -0.5s"), "half second");
        check(PlaybackTiming.stickSeekLabel(10000).equals("快进 +10s"), "whole seconds");
        PlaybackTiming.DashSeek paused = new PlaybackTiming.DashSeek();
        check(paused.position(89400) == 89400 && paused.take() == -1, "ordinary pause leaves clock alone");
        paused.select(82900);
        check(paused.position(80150) == 82900, "ignore old time after a paused seek");
        paused.select(230);
        paused.select(0);
        check(paused.pending() && paused.position(68983) == 0, "zero replaces the previous target");
        check(paused.take() == 0 && paused.take() == -1, "apply the latest seek once on resume");
        check(!paused.pending() && paused.position(400) == 400, "resume follows media time");
        paused.select(89400);
        check(paused.take() == 89400 && paused.position(89662) == 89662, "nonzero resume");
        paused.select(15500);
        paused.clear();
        check(!paused.pending() && paused.take() == -1, "never seek the next movie");
        long idle = PlaybackTiming.DashSeek.REOPEN_AFTER_MS;
        paused.pause(100);
        check(paused.reopenTarget(100 + idle) == -1, "ordinary long pause keeps the same player");
        paused.select(5000);
        check(paused.reopenTarget(99 + idle) == -1, "short pause reuses the input");
        paused.select(0);
        check(paused.reopenTarget(100 + idle) == 0, "long pause includes time before selecting zero");
        paused.select(82900);
        check(paused.reopenTarget(80000) == 82900, "reopen at the last selection");
        paused.clear();
        check(paused.reopenTarget(90000) == -1 && paused.take() == -1, "reopen clears old state");
        paused.pause(90000);
        paused.select(100);
        check(paused.reopenTarget(90001) == -1 && paused.take() == 100, "next pause starts fresh");
        long wait = PlaybackTiming.DashSeek.CHECK_AFTER_MS;
        paused.submitted(89400, 0);
        check(paused.checkTarget(wait, true, 100) == -1, "completed seek");
        check(paused.checkTarget(wait * 2, true, 0) == -1, "no retry during later rebuffer");
        paused.submitted(82900, 0);
        paused.submitted(0, 400);
        check(paused.checkTarget(wait, true, 0) == -1, "new seek resets the deadline");
        check(paused.checkTarget(wait + 400, true, 0) == 0, "check stuck seek at zero");
        check(paused.checkTarget(wait * 2, true, 0) == -1, "retry only once");
        paused.submitted(10, 0);
        check(paused.checkTarget(wait, true, 5) == -1, "leave partial buffering alone");
        paused.submitted(20, 0);
        check(paused.checkTarget(wait * 2, false, 0) == -1, "no retry while paused");
        check(paused.checkTarget(wait * 2 + 1, true, 0) == -1, "fresh window on resume");
        paused.select(0);
        check(paused.checkTarget(wait * 4, true, 0) == -1, "selection supersedes old request");
        paused.submitted(30, 0);
        paused.clear();
        check(paused.checkTarget(wait * 2, true, 0) == -1, "no retry after stream replacement");
        for (float aspect : new float[]{16f/9, 4f/3, 9f/16, 2.39f, 1f, 32f/9}) {
            int w = PlaybackTiming.overlayWidth(aspect, false);
            // Scale a logical square into the physical canvas, then through the eye viewport.
            double horizontal = (1280.0 / w) * (aspect * 1080 / 1280);
            double vertical = 1080.0 / 720;
            check(Math.abs(horizontal / vertical - 1) < .002, "stretched text " + aspect);
            check(PlaybackTiming.overlayWidth(aspect, true) == 1280, "cover crop " + aspect);
        }
        check(PlaybackTiming.overlayWidth(Float.NaN, false) == 1280, "missing dimensions");

        PlaybackTiming.VodFetch fetch = new PlaybackTiming.VodFetch();
        int[] loads = {0};
        Runnable old = fetch.defer(100, () -> loads[0]++);
        check(fetch.cancel() == old, "dequeued old callback");
        Runnable current = fetch.defer(350, () -> loads[0]++);
        old.run();
        check(loads[0] == 0 && !fetch.ready(849) && fetch.ready(850), "stale callback cleared deadline");
        current.run();
        current.run();
        check(loads[0] == 1 && fetch.cancel() == null, "only the current callback can run once");
        Runnable seek = fetch.defer(1000, () -> loads[0]++);
        check(fetch.cancel() == seek && fetch.ready(1100), "seek cancels delay immediately");
        seek.run();
        check(loads[0] == 1, "dequeued callback after seek");

        PlaybackTiming.VodClock clock = new PlaybackTiming.VodClock();
        check(clock.sample(98000, 0, 0, 1) == 98000, "start");
        for (int t = 16; t <= 2000; t += 16) {
            long shown = clock.sample(98000, t, t/40*40, 1);
            check(shown == 98000 + t, "stopped before final decoded frame " + t);
        }
        check(clock.sample(98000, 3000, 2000, 1) == 100700, "bounded free run");
        check(clock.sample(98000, 9000, 2000, 1) == 100700, "buffering");
        check(clock.sample(500, 9010, 9010, 1) == 500, "seek backwards");
        check(clock.sample(500, 9110, 9110, 1) == 600, "after seek");
        check(clock.sample(580, 9120, 9120, 1) >= 600, "coarse tick must not reverse");
        clock.reset();
        check(clock.sample(5000, 9900, 9900, 2) == 5000, "resume");
        check(clock.sample(5000, 10000, 10000, 2) == 5200, "double speed");
        clock.reset();
        for (int t = 0; t <= 1700; t += 17) {
            check(clock.sample(0, t, t, .5f) == Math.round(t * .5), "fractional speed drift");
        }

        PlaybackTiming.VideoOutput output = new PlaybackTiming.VideoOutput();
        for (int i = 0; i < 30; ++i)
            check(!output.needsSample(i * 400L, i, true), "smooth playback avoids VLC stats");
        check(output.needsSample(12800, 29, true) && !output.stalled(12800, 450), "first sample");
        check(!output.stalled(14000, 450), "no pictures during a slow input");
        check(!output.needsSample(14400, 29, false), "paused or buffering");
        check(!output.needsSample(24400, 29, true), "resume starts a new window");
        check(output.needsSample(25600, 29, true) && !output.stalled(25600, 471), "baseline after pause");
        check(!output.stalled(26000, 482), "short delay");
        check(!output.needsSample(26400, 30, true), "fresh texture cancels retry");
        check(output.needsSample(27600, 30, true) && !output.stalled(27600, 500), "new gap");
        check(!output.stalled(28400, 504), "too few pictures");
        check(output.stalled(28800, 532), "VLC advances but texture stopped");
        output.reset(false);
        check(!output.needsSample(30000, 30, true) && !output.needsSample(34000, 30, true),
                "no retry loop across decoder restarts");
        output.reset(true);
        check(!output.needsSample(36000, 30, true) && output.needsSample(37200, 30, true),
                "new movie has a new retry budget");
        check(!output.stalled(37200, 23) && !output.stalled(38000, 2), "counter reset");
        output.reset(false);
        check(!output.stalled(40000, 64), "seek clears an outstanding sample");
        PlaybackTiming.LocalStartup startup = new PlaybackTiming.LocalStartup();
        startup.reset(118);
        check(!startup.timedOut(0, 118, true, true), "open");
        check(!startup.timedOut(5000, 119, true, true), "single clear frame");
        check(!startup.timedOut(5500, 119, false, true), "paused");
        check(!startup.timedOut(90000, 119, true, true), "resume without counting menu time");
        check(startup.timedOut(91000, 119, true, true), "no video after Playing");
        check(!startup.timedOut(98000, 119, true, true), "retry only once");
        startup.reset(119);
        check(!startup.timedOut(0, 119, true, false), "opening");
        check(!startup.timedOut(6000, 119, true, false), "allow slow startup");
        check(startup.timedOut(12000, 119, true, false), "opening timeout");
        startup.reset(119);
        check(!startup.timedOut(0, 119, true, false), "slow provider");
        check(!startup.timedOut(11000, 119, true, true), "fresh decoder window after slow open");
        check(!startup.timedOut(12000, 121, true, true), "frames after slow open");
        startup.reset(130);
        check(!startup.timedOut(0, 130, true, true), "new stream");
        check(!startup.timedOut(300, 132, true, true), "video arrived");
        check(!startup.timedOut(30000, 132, true, true), "no startup retry mid-playback");
        System.out.println("PASS overlay geometry, VOD clock, local startup and retry guards");
    }
}
