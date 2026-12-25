package dev.pilivr.zipplayer;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.PorterDuff;
import android.graphics.Typeface;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.view.Surface;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import kotlin.Unit;

public final class DanmakuOverlay {
    interface TimeSource { long nowMs(); }

    private static final String TAG = "PiliDanmaku";
    private static final int WIDTH = 1280, HEIGHT = 720;
    private static final long FRAME_MS = 16L;

    private final TimeSource timeSource;
    private final Runnable onFramePosted;
    private final DanmakuEngine engine = new DanmakuEngine();
    private final HandlerThread thread;
    private final Handler handler;
    private final ExecutorService networkExecutor;
    private final Object surfaceLock = new Object();
    private final Object liveLock = new Object();
    private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.SUBPIXEL_TEXT_FLAG);
    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.SUBPIXEL_TEXT_FLAG);
    private final Set<Integer> loadingSegments = new HashSet<>();
    private final Map<Integer, Long> segmentRetryAt = new HashMap<>();
    private final AtomicInteger generation = new AtomicInteger();

    private Surface surface;
    private volatile LiveDanmakuClient liveClient;
    private volatile DanmakuConfig config = new DanmakuConfig(true, 0.50f, 1.0f, 0.85f, 1.0f);
    private volatile boolean playing, isLive, activeMedia, shutdown, loggedFirstDraw, loggedDrawErr;
    private volatile boolean useHardwareCanvas = true;
    private volatile float playbackRate = 1.0f;
    private volatile long displayDelayMs = 0L;
    private volatile long activeCid;
    private long anchorVideoMs, anchorUptimeMs, lastRawVideoMs, lastSmoothMs;
    private boolean smoothClockValid;
    private Catalogue api;

    private final Runnable drawTick = new Runnable() {
        @Override public void run() {
            if (shutdown) return;
            long t0 = SystemClock.uptimeMillis();
            try {
                drawFrame(false);
            } catch (RuntimeException ignored) {
            }
            if (shouldTick()) {
                long elapsed = SystemClock.uptimeMillis() - t0;
                long delay = Math.max(1L, FRAME_MS - elapsed);
                try { handler.postDelayed(this, delay); } catch (RuntimeException ignored) {}
            }
        }
    };

    public DanmakuOverlay(TimeSource timeSource) {
        this(timeSource, null);
    }

    public DanmakuOverlay(TimeSource timeSource, Runnable onFramePosted) {
        this.timeSource = timeSource;
        this.onFramePosted = onFramePosted;
        Typeface bold = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD);
        strokePaint.setTypeface(bold);
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeWidth(3.5f);
        strokePaint.setStrokeJoin(Paint.Join.ROUND);
        fillPaint.setTypeface(bold);
        fillPaint.setStyle(Paint.Style.FILL);
        thread = new HandlerThread("PiliDanmaku");
        thread.setDaemon(true);
        thread.start();
        handler = new Handler(thread.getLooper());
        networkExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "PiliDanmakuNet");
            t.setDaemon(true);
            return t;
        });
    }

    private boolean hasSurface() {
        synchronized (surfaceLock) {
            return surface != null && surface.isValid();
        }
    }

    private boolean shouldTick() {
        return !shutdown && playing && config.getEnabled() && activeMedia && hasSurface();
    }

    private void kick() {
        if (shutdown) return;
        try {
            handler.removeCallbacks(drawTick);
            handler.post(drawTick);
        } catch (RuntimeException ignored) {}
    }

    private void postClear() {
        if (shutdown) return;
        try { handler.post(() -> drawFrame(true)); } catch (RuntimeException ignored) {}
    }

    public void attachSurface(Surface surface) {
        synchronized (surfaceLock) { this.surface = surface; }
        Log.i(TAG, "attachSurface valid=" + (surface != null && surface.isValid()));
        postClear();
        kick();
    }

    public void detachSurface() {
        synchronized (surfaceLock) { this.surface = null; }
    }

    public void setConfig(DanmakuConfig cfg) {
        if (cfg == null || shutdown) return;
        config = cfg;
        if (!cfg.getEnabled()) postClear();
        else kick();
    }

    public void setPlaying(boolean playing) {
        if (this.playing != playing) smoothClockValid = false;
        this.playing = playing;
        if (playing) kick();
    }

    public void setPlaybackRate(float rate) {
        playbackRate = Math.max(0.5f, Math.min(2.0f, rate));
        smoothClockValid = false;
    }

    public void setDisplayDelayMs(long delayMs) { displayDelayMs = Math.max(0L, Math.min(300L, delayMs)); }

    private long smoothVodTimeMs() {
        long raw = Math.max(0L, (timeSource != null ? timeSource.nowMs() : 0L) - displayDelayMs);
        long up = SystemClock.uptimeMillis();
        float rate = playbackRate;
        boolean jumped = false;
        if (!smoothClockValid) {
            anchorVideoMs = raw;
            anchorUptimeMs = up;
            lastRawVideoMs = raw;
            lastSmoothMs = raw;
            smoothClockValid = true;
            return raw;
        }
        if (raw != lastRawVideoMs) {
            long predicted = anchorVideoMs + Math.round((up - anchorUptimeMs) * rate);
            if (raw < lastRawVideoMs - 200L || Math.abs(raw - predicted) > 650L) {
                // Real seek or large discontinuity
                anchorVideoMs = raw;
                anchorUptimeMs = up;
                lastSmoothMs = raw;
                jumped = true;
            } else {
                // Normal coarse LibVLC tick (~250ms): gently re-anchor without backward jump
                anchorVideoMs = raw;
                anchorUptimeMs = up;
            }
            lastRawVideoMs = raw;
        }
        // Cap free-run to 700ms so danmaku pauses cleanly if video stalls/buffers
        long dt = Math.max(0L, Math.min(700L, up - anchorUptimeMs));
        long est = anchorVideoMs + Math.round(dt * rate);
        if (!jumped && est < lastSmoothMs && (lastSmoothMs - est) < 300L) {
            est = lastSmoothMs;
        }
        lastSmoothMs = est;
        return est;
    }

    public void openVod(Video item, Catalogue api) {
        openVod(item, api, Math.max(0L, timeSource != null ? timeSource.nowMs() : 0L));
    }

    public void openVod(Video item, Catalogue api, long initialTimeMs) {
        stopLiveClient();
        int gen = generation.incrementAndGet();
        engine.reset();
        smoothClockValid = false;
        loggedFirstDraw = false;
        synchronized (loadingSegments) {
            loadingSegments.clear();
            segmentRetryAt.clear();
        }
        activeCid = item != null ? item.getCid() : 0L;
        isLive = false;
        this.api = api;
        activeMedia = item != null && activeCid > 0L && api != null;
        long startMs = Math.max(0L, initialTimeMs);
        if (activeMedia && startMs > 0L) engine.seek(startMs);
        Log.i(TAG, "openVod cid=" + activeCid + " startMs=" + startMs + " active=" + activeMedia
            + " playing=" + playing + " enabled=" + config.getEnabled() + " surface=" + hasSurface());
        postClear();
        if (!activeMedia || gen != generation.get()) return;
        int seg = (int) (startMs / DanmakuEngine.SEGMENT_MS) + 1;
        ensureSegment(seg);
        if (seg != 1) ensureSegment(1);
        kick();
    }

    public void openLive(Video item, Catalogue api) {
        stopLiveClient();
        final int gen = generation.incrementAndGet();
        engine.reset();
        synchronized (loadingSegments) {
            loadingSegments.clear();
            segmentRetryAt.clear();
        }
        activeCid = 0L;
        isLive = true;
        this.api = api;
        activeMedia = item != null && api != null && item.getRoomId() > 0L;
        postClear();
        if (!activeMedia) return;
        final long roomId = item.getRoomId();
        try {
            networkExecutor.execute(() -> {
                LiveDanmakuClient client = null;
                try {
                    LiveDanmuInfo info = api.liveDanmuInfo(roomId);
                    if (info == null || shutdown || gen != generation.get() || !activeMedia) return;
                    client = new LiveDanmakuClient(info.getHost(), info.getPort(), info.getToken(), roomId,
                        info.getUid(), dm -> {
                            if (activeMedia && gen == generation.get() && !shutdown)
                                engine.pushLive(dm, SystemClock.uptimeMillis());
                            return Unit.INSTANCE;
                        }, status -> Unit.INSTANCE);
                    synchronized (liveLock) {
                        if (shutdown || gen != generation.get() || !activeMedia) {
                            client.stop();
                            return;
                        }
                        if (liveClient != null) liveClient.stop();
                        liveClient = client;
                    }
                    client.start();
                } catch (Exception ex) {
                    if (client != null) client.stop();
                }
            });
        } catch (RuntimeException ignored) {}
        kick();
    }

    public void onSeek(long timeMs) {
        smoothClockValid = false;
        engine.seek(Math.max(0L, timeMs));
        if (!isLive && activeMedia) {
            int seg = (int) (Math.max(0L, timeMs) / DanmakuEngine.SEGMENT_MS) + 1;
            ensureSegment(seg);
            ensureSegment(seg + 1);
        }
        kick();
    }

    public void close() {
        stopLiveClient();
        generation.incrementAndGet();
        activeMedia = false;
        isLive = false;
        activeCid = 0L;
        api = null;
        smoothClockValid = false;
        engine.reset();
        synchronized (loadingSegments) {
            loadingSegments.clear();
            segmentRetryAt.clear();
        }
        postClear();
    }

    public void shutdown() {
        if (shutdown) return;
        close();
        shutdown = true;
        stopLiveClient();
        networkExecutor.shutdownNow();
        try { handler.removeCallbacksAndMessages(null); } catch (RuntimeException ignored) {}
        drawFrame(true);
        detachSurface();
        thread.quitSafely();
    }

    private void stopLiveClient() {
        LiveDanmakuClient old;
        synchronized (liveLock) {
            old = liveClient;
            liveClient = null;
        }
        if (old != null) {
            try { old.stop(); } catch (Exception ignored) {}
        }
    }

    private void ensureSegment(int seg) {
        if (seg < 1 || shutdown || isLive || !activeMedia) return;
        final long cid = activeCid;
        final Catalogue catalog = api;
        if (cid <= 0L || catalog == null) return;
        final int gen = generation.get();
        synchronized (loadingSegments) {
            if (loadingSegments.contains(seg) || engine.hasSegment(seg)) return;
            Long retry = segmentRetryAt.get(seg);
            if (retry != null && retry > SystemClock.uptimeMillis()) return;
            loadingSegments.add(seg);
        }
        try {
            networkExecutor.execute(() -> {
                boolean ok = false;
                try {
                    List<DanmakuItem> items = null;
                    try {
                        byte[] bytes = catalog.danmakuSegment(cid, seg);
                        if (bytes != null && bytes.length > 0)
                            items = DanmakuParser.INSTANCE.parseSegSo(bytes);
                    } catch (Exception ex) {
                        Log.w(TAG, "seg.so failed cid=" + cid + " seg=" + seg + ": " + ex.getMessage());
                    }
                    if ((items == null || items.isEmpty()) && seg == 1) {
                        try {
                            byte[] xml = catalog.danmakuListXml(cid);
                            if (xml != null && xml.length > 0)
                                items = DanmakuParser.INSTANCE.parseListXml(xml);
                        } catch (Exception ex) {
                            Log.w(TAG, "list.so failed cid=" + cid + ": " + ex.getMessage());
                        }
                    }
                    if (gen == generation.get() && activeMedia && !isLive) {
                        if (items != null) {
                            Log.i(TAG, "loaded cid=" + cid + " seg=" + seg + " items=" + items.size());
                            engine.loadSegment(seg, items);
                            ok = true;
                            kick();
                        } else {
                            Log.w(TAG, "empty/failed cid=" + cid + " seg=" + seg);
                        }
                    } else ok = true;
                } catch (Exception ex) {
                    Log.w(TAG, "ensureSegment unexpected cid=" + cid + " seg=" + seg, ex);
                } finally {
                    synchronized (loadingSegments) {
                        loadingSegments.remove(seg);
                        if (!ok) segmentRetryAt.put(seg, SystemClock.uptimeMillis() + 15000L);
                    }
                }
            });
        } catch (RuntimeException ex) {
            synchronized (loadingSegments) { loadingSegments.remove(seg); }
        }
    }

    private void drawFrame(boolean clearOnly) {
        synchronized (surfaceLock) {
            Surface s = surface;
            if (s == null || !s.isValid()) return;
            DanmakuConfig cfg = config;
            if (!clearOnly && (!playing || !cfg.getEnabled() || !activeMedia)) return;
            List<ActiveDanmaku> items = null;
            if (!clearOnly) {
                long now = isLive ? SystemClock.uptimeMillis() : smoothVodTimeMs();
                int seg = (int) (Math.max(0L, now) / DanmakuEngine.SEGMENT_MS) + 1;
                if (!isLive) ensureSegment(seg);
                items = engine.step(now, WIDTH, HEIGHT, cfg, (text, px) -> {
                    fillPaint.setTextSize(px);
                    return fillPaint.measureText(text);
                });
            }
            Canvas c = null;
            try {
                if (useHardwareCanvas) {
                    try {
                        c = s.lockHardwareCanvas();
                    } catch (Throwable hwEx) {
                        useHardwareCanvas = false;
                        Log.w(TAG, "lockHardwareCanvas unavailable, falling back to software", hwEx);
                        c = s.lockCanvas(null);
                    }
                } else {
                    c = s.lockCanvas(null);
                }
                if (c == null) return;
                c.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR);
                if (items != null) {
                    if (!items.isEmpty() && !loggedFirstDraw) {
                        loggedFirstDraw = true;
                        Log.i(TAG, "first draw items=" + items.size() + " cid=" + activeCid);
                    }
                    for (ActiveDanmaku ad : items) {
                        DanmakuItem dm = ad.getItem();
                        float px = ad.getFontPx();
                        strokePaint.setTextSize(px);
                        fillPaint.setTextSize(px);
                        int alphaByte = Math.max(0, Math.min(255, Math.round(ad.getAlpha() * 255f)));
                        strokePaint.setColor(alphaByte << 24);
                        fillPaint.setColor((alphaByte << 24) | (dm.getColor() & 0xFFFFFF));
                        c.drawText(dm.getText(), ad.getX(), ad.getY(), strokePaint);
                        c.drawText(dm.getText(), ad.getX(), ad.getY(), fillPaint);
                    }
                }
            } catch (Exception ex) {
                if (!loggedDrawErr) {
                    loggedDrawErr = true;
                    Log.e(TAG, "drawFrame failed", ex);
                }
            } finally {
                if (c != null) {
                    try {
                        s.unlockCanvasAndPost(c);
                        if (onFramePosted != null) onFramePosted.run();
                    } catch (Exception ex) {
                        if (!loggedDrawErr) {
                            loggedDrawErr = true;
                            Log.e(TAG, "unlockCanvasAndPost failed", ex);
                        }
                    }
                }
            }
        }
    }
}
