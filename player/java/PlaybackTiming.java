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

    // A DASH seek while VLC is paused can advance its output clock. Keep the
    // last selection (including zero) until the decoder is running again.
    static final class DashSeek {
        // On PICO the old DASH input can stay at 0% buffering after about
        // ten seconds idle. Reopen only when resuming with a new selection.
        static final long REOPEN_AFTER_MS = 8000;
        static final long CHECK_AFTER_MS = 2500;
        private long targetMs = -1, pausedAt = -1;
        private long sentMs = -1, checkAt;

        void pause(long now) { pausedAt = now; }
        void select(long ms) { targetMs = ms; sentMs = -1; }
        boolean pending() { return targetMs >= 0; }
        long position(long reportedMs) { return pending() ? targetMs : reportedMs; }
        void clear() { targetMs = pausedAt = sentMs = -1; }

        long reopenTarget(long now) {
            return pausedAt >= 0 && now - pausedAt >= REOPEN_AFTER_MS ? targetMs : -1;
        }

        long take() {
            long ms = targetMs;
            targetMs = pausedAt = -1;
            return ms;
        }

        // A shorter pause can also leave the input stuck. Check a submitted
        // seek once, never a normal rebuffer or a replacement stream.
        void submitted(long ms, long now) {
            sentMs = ms;
            checkAt = now + CHECK_AFTER_MS;
        }

        long checkTarget(long now, boolean running, int buffering) {
            if (sentMs < 0) return -1;
            if (!running) checkAt = now + CHECK_AFTER_MS;
            if (now < checkAt) return -1;
            long ms = sentMs;
            sentMs = -1;
            return buffering == 0 ? ms : -1;
        }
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

    // VLC can report Playing even though the DASH input has stopped sending
    // data. Watch the decoder, the media clock and buffering together. Keep
    // the retry budget across player replacement, including a CDN fallback.
    static final class DashStall {
        static final int WAIT = 0, RETRY = 1, FAILED = 2, COMPLETE = 3;
        private long since = -1, frames, position;
        private int highWater;
        private boolean playing, retried, failed;

        void reset(boolean newSelection) {
            since = -1;
            if (newSelection) retried = failed = false;
        }

        int observe(long now, boolean requested, boolean started, long latched, long ms, int buffer) {
            if (failed) return WAIT;
            if (!requested) {
                since = -1;
                return WAIT;
            }
            if (since < 0 || frames != latched || ms > position + 100 || (started && !playing)) {
                frames = latched;
                position = ms;
                highWater = buffer;
                playing = started;
                since = now;
            } else if (buffer > highWater) {
                highWater = buffer;
                since = now;
            }
            if (now - since < (retried || !started ? 12000 : 6000)) return WAIT;
            return retry();
        }

        // A truncated DASH range can produce EndReached instead of an
        // error. Compare against the length of this stream, never against
        // the duration of a whole multi-part entry in the catalogue.
        int end(long ms, long length, boolean rendered) {
            if (failed) return WAIT;
            if (length > 0 ? ms >= length - 2500 : rendered) return COMPLETE;
            return retry();
        }

        private int retry() {
            if (retried) {
                failed = true;
                return FAILED;
            }
            retried = true;
            since = -1;
            return RETRY;
        }
    }

    // A healthy VLC clock can hide a dead SurfaceTexture listener. Only
    // inspect VLC stats after a gap, then require continued video output.
    static final class VideoOutput {
        private long lastFrame, quietSince = -1, sampledAt;
        private int pictures = -1;
        private boolean retried;

        void reset(boolean newMovie) {
            quietSince = -1;
            pictures = -1;
            if (newMovie) retried = false;
        }

        boolean needsSample(long now, long frames, boolean playing) {
            if (retried) return false;
            if (!playing || quietSince < 0 || frames != lastFrame) {
                lastFrame = frames;
                quietSince = playing ? now : -1;
                pictures = -1;
                return false;
            }
            return now - quietSince >= 1000;
        }

        boolean stalled(long now, int displayed) {
            if (retried || quietSince < 0) return false;
            if (pictures < 0 || displayed < pictures) {
                sampledAt = now;
                pictures = displayed;
            }
            if (now - sampledAt < 800 || displayed - pictures < 5) return false;
            retried = true;
            return true;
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
