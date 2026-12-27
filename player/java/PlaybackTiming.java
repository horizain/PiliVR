package dev.pilivr.zipplayer;

// Time arguments use the same monotonic uptime clock as the frame callbacks.
final class PlaybackTiming {
    static long stickSeekTarget(long baseMs, long deltaMs, long durationMs) {
        if (deltaMs <= 0) return Math.max(0, baseMs + deltaMs);
        // Once inside the end guard, pushing forward must not rewind the video.
        long limit = durationMs > 0 ? Math.max(baseMs, durationMs - 500) : Long.MAX_VALUE;
        return baseMs + Math.min(deltaMs, limit - baseMs);
    }

    static String stickSeekLabel(long deltaMs) {
        if (deltaMs == 0) return "保持当前";
        String seconds = java.math.BigDecimal.valueOf(deltaMs, 3).stripTrailingZeros().toPlainString();
        return (deltaMs > 0 ? "快进 +" : "回退 ") + seconds + "s";
    }

    static int overlayWidth(float aspect, boolean cover) {
        // Keep a 720-unit vertical coordinate system for the lane and font sizes.
        // Cover crops into the full 16:9 panel, fit uses the visible movie rectangle.
        return cover || !(aspect > .05f && aspect < 20f) ? 1280 : Math.round(720f * aspect);
    }

    // Handler.removeCallbacks cannot retract a callback that has already
    // been dequeued. Only the currently scheduled task owns the deadline.
    static final class VodFetch {
        static final long DELAY_MS = 500;
        private Runnable pending;
        private long notBefore;

        synchronized Runnable defer(long now, Runnable enqueue) {
            notBefore = now + DELAY_MS;
            pending = new Runnable() {
                @Override public void run() {
                    synchronized (VodFetch.this) {
                        if (pending != this) return;
                        pending = null;
                        enqueue.run();
                    }
                }
            };
            return pending;
        }

        synchronized Runnable cancel() {
            Runnable old = pending;
            pending = null;
            return old;
        }

        synchronized boolean ready(long now) {
            return pending == null || now >= notBefore;
        }
    }

    static final class VodClock {
        private long lastRaw, tickAt, sampledAt;
        private double videoMs;
        private boolean valid;

        synchronized void reset() { valid = false; }

        synchronized long sample(long raw, long now, long frameAt, float rate) {
            raw = Math.max(0, raw);
            if (!valid || raw < lastRaw - 200 || (raw != lastRaw && Math.abs(raw - videoMs) > 650)) {
                valid = true;
                sampledAt = tickAt = now;
                videoMs = lastRaw = raw;
                return raw;
            }
            // A decoder can keep delivering the last GOP after VLC's last time event.
            // Only extrapolate while one of those two sources is still advancing.
            long until = Math.min(now, Math.max(tickAt, frameAt) + 700);
            videoMs += Math.max(0L, until - sampledAt) * (double)rate;
            sampledAt = now;
            if (raw != lastRaw) {
                lastRaw = raw;
                tickAt = now;
                // Coarse position ticks may trail the rendered frame by a fraction of a second.
                videoMs = Math.max(videoMs, raw);
            }
            return Math.round(videoMs);
        }
    }

    static final class LocalStartup {
        private long lastCheck, elapsed, firstCount;
        private boolean done, playing;

        void reset(long frames) {
            lastCheck = -1;
            elapsed = 0;
            firstCount = frames;
            done = playing = false;
        }

        boolean timedOut(long now, long frames, boolean running, boolean started) {
            if (done) return false;
            // Ignore a single clear buffer left by the preceding VLC output.
            if (frames - firstCount >= 2) {
                done = true;
                return false;
            }
            if (!running) {
                lastCheck = -1;
                return false;
            }
            if (started && !playing) {
                // Opening a slow provider must not consume the decoder's first-frame window.
                playing = true;
                elapsed = 0;
                lastCheck = now;
            }
            if (lastCheck >= 0) elapsed += now - lastCheck;
            lastCheck = now;
            if (elapsed < (started ? 6000 : 12000)) return false;
            done = true;
            return true;
        }
    }
}
