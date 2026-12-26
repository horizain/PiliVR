package dev.pilivr.zipplayer;

final class PlaybackTimingTest {
    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }

    public static void main(String[] args) {
        for (float aspect : new float[]{16f/9, 4f/3, 9f/16, 2.39f, 1f, 32f/9}) {
            int w = PlaybackTiming.overlayWidth(aspect, false);
            // Scale a logical square into the physical canvas, then through the eye viewport.
            double horizontal = (1280.0 / w) * (aspect * 1080 / 1280);
            double vertical = 1080.0 / 720;
            check(Math.abs(horizontal / vertical - 1) < .002, "stretched text " + aspect);
            check(PlaybackTiming.overlayWidth(aspect, true) == 1280, "cover crop " + aspect);
        }
        check(PlaybackTiming.overlayWidth(Float.NaN, false) == 1280, "missing dimensions");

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
