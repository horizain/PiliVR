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
    private static final String TAG = "PiliDanmaku";
    private static final int HEIGHT = 720;
    private static final long FRAME_MS = 16L;

    private final PlaybackTiming.VodClock clock = new PlaybackTiming.VodClock();
    private volatile long positionMs, lastFrameUptimeMs;
    private volatile int logicalWidth = 1280;
    private boolean surfaceEmpty;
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
    private Catalogue api;
    // Serializes media changes, deferred dispatch and segment bookkeeping.
    // Network I/O and surface operations always run outside this monitor.
    private final PlaybackTiming.VodFetch vodFetch = new PlaybackTiming.VodFetch();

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

    public DanmakuOverlay() {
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
        if (this.playing == playing) return;
        clock.reset();
        this.playing = playing;
        if (playing) kick();
    }

    public void setPlaybackRate(float rate) {
        playbackRate = Math.max(0.5f, Math.min(2.0f, rate));
        clock.reset();
    }

    public void setDisplayDelayMs(long delayMs) { displayDelayMs = Math.max(0L, Math.min(300L, delayMs)); }

    public void setViewport(float aspect, boolean cover) {
        logicalWidth = PlaybackTiming.overlayWidth(aspect, cover);
    }

    public void onVideoFrame(long uptimeMs) { lastFrameUptimeMs = uptimeMs; }
    public void onPosition(long ms) { if (ms >= 0) positionMs = ms; }

    private long smoothVodTimeMs() {
        return clock.sample(positionMs - displayDelayMs, SystemClock.uptimeMillis(),
                lastFrameUptimeMs, playbackRate);
    }

    private void cancelPendingVodFetch() {
        Runnable r = vodFetch.cancel();
        if (r != null) handler.removeCallbacks(r);
    }

    private int resetMediaLocked() {
        cancelPendingVodFetch();
        int gen = generation.incrementAndGet();
        activeMedia = false;
        activeCid = 0L;
        api = null;
        isLive = false;
        clock.reset();
        engine.reset();
        loadingSegments.clear();
        segmentRetryAt.clear();
        return gen;
    }

    public void openVod(Video item, Catalogue api, long initialTimeMs) {
        long startMs = Math.max(0L, initialTimeMs);
        synchronized (vodFetch) {
            final int gen = resetMediaLocked();
            positionMs = startMs;
            loggedFirstDraw = false;
            activeCid = item != null ? item.getCid() : 0L;
            this.api = api;
            activeMedia = activeCid > 0L && api != null;
            if (activeMedia) {
                if (startMs > 0L) engine.seek(startMs);
                final int seg = (int) (startMs / DanmakuEngine.SEGMENT_MS) + 1;
                Runnable fetch = vodFetch.defer(SystemClock.uptimeMillis(), () -> {
                    if (gen == generation.get()) ensureSegmentLocked(seg);
                });
                handler.postDelayed(fetch, PlaybackTiming.VodFetch.DELAY_MS);
            }
        }
        stopLiveClient();
        Log.i(TAG, "openVod cid=" + activeCid + " startMs=" + startMs + " active=" + activeMedia
            + " playing=" + playing + " enabled=" + config.getEnabled() + " surface=" + hasSurface());
        postClear();
        if (activeMedia) kick();
    }

    public void openLive(Video item, Catalogue api) {
        final int gen;
        synchronized (vodFetch) {
            gen = resetMediaLocked();
            isLive = true;
            activeMedia = item != null && api != null && item.getRoomId() > 0L;
        }
        stopLiveClient();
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
                            synchronized (vodFetch) {
                                if (activeMedia && gen == generation.get() && !shutdown)
                                    engine.pushLive(dm, SystemClock.uptimeMillis());
                            }
                            return Unit.INSTANCE;
                        }, status -> Unit.INSTANCE, info.getHosts());
                    synchronized (liveLock) {
                        if (shutdown || gen != generation.get() || !activeMedia) {
                            client.stop();
                            return;
                        }
                        if (liveClient != null) liveClient.stop();
                        liveClient = client;
                        client.start();
                    }
                } catch (Exception ex) {
                    if (client != null) client.stop();
                }
            });
        } catch (RuntimeException ignored) {}
        kick();
    }

    public void onSeek(long timeMs) {
        final long target = Math.max(0L, timeMs);
        synchronized (vodFetch) {
            cancelPendingVodFetch();
            positionMs = target;
            clock.reset();
            engine.seek(target);
            if (!isLive && activeMedia) {
                int seg = (int) (target / DanmakuEngine.SEGMENT_MS) + 1;
                ensureSegmentLocked(seg);
                ensureSegmentLocked(seg + 1);
            }
        }
        kick();
    }

    public void close() {
        synchronized (vodFetch) { resetMediaLocked(); }
        stopLiveClient();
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

    private void ensureSegmentLocked(int seg) {
        if (seg < 1 || shutdown || isLive || !activeMedia) return;
        final long cid = activeCid;
        final Catalogue catalog = api;
        if (cid <= 0L || catalog == null) return;
        final int gen = generation.get();
        if (loadingSegments.contains(seg) || engine.hasSegment(seg)) return;
        Long retry = segmentRetryAt.get(seg);
        if (retry != null && retry > SystemClock.uptimeMillis()) return;
        loadingSegments.add(seg);
        try {
            networkExecutor.execute(() -> {
                boolean ok = false;
                try {
                    if (gen != generation.get()) return;
                    List<DanmakuItem> items = null;
                    try {
                        byte[] bytes = catalog.danmakuSegment(cid, seg);
                        if (bytes != null && bytes.length > 0)
                            items = DanmakuParser.INSTANCE.parseSegSo(bytes);
                    } catch (Exception ex) {
                        Log.w(TAG, "seg.so failed cid=" + cid + " seg=" + seg + ": " + ex.getMessage());
                    }
                    if ((items == null || items.isEmpty()) && seg == 1 && gen == generation.get()) {
                        try {
                            byte[] xml = catalog.danmakuListXml(cid);
                            if (xml != null && xml.length > 0)
                                items = DanmakuParser.INSTANCE.parseListXml(xml);
                        } catch (Exception ex) {
                            Log.w(TAG, "list.so failed cid=" + cid + ": " + ex.getMessage());
                        }
                    }
                    synchronized (vodFetch) {
                        if (gen != generation.get()) return;
                        if (items != null) {
                            engine.loadSegment(seg, items);
                            ok = true;
                        }
                    }
                    if (ok) kick();
                    else Log.w(TAG, "empty/failed cid=" + cid + " seg=" + seg);
                } catch (Exception ex) {
                    Log.w(TAG, "ensureSegment unexpected cid=" + cid + " seg=" + seg, ex);
                } finally {
                    synchronized (vodFetch) {
                        if (gen == generation.get()) {
                            loadingSegments.remove(seg);
                            if (!ok) segmentRetryAt.put(seg, SystemClock.uptimeMillis() + 15000L);
                        }
                    }
                }
            });
        } catch (RuntimeException ex) {
            loadingSegments.remove(seg);
        }
    }

    private void drawFrame(boolean clearOnly) {
        synchronized (surfaceLock) {
            Surface s = surface;
            if (s == null || !s.isValid()) return;
            DanmakuConfig cfg = config;
            if (!clearOnly && (!playing || !cfg.getEnabled() || !activeMedia)) return;
            int width = logicalWidth;
            List<ActiveDanmaku> items = null;
            if (!clearOnly) {
                final long now;
                synchronized (vodFetch) {
                    now = isLive ? SystemClock.uptimeMillis() : smoothVodTimeMs();
                    if (!isLive && vodFetch.ready(SystemClock.uptimeMillis())) {
                        int seg = (int) (now / DanmakuEngine.SEGMENT_MS) + 1;
                        ensureSegmentLocked(seg);
                        if (now % DanmakuEngine.SEGMENT_MS >= DanmakuEngine.SEGMENT_MS - 60_000L) {
                            ensureSegmentLocked(seg + 1);
                        }
                    }
                }
                items = engine.step(now, width, HEIGHT, cfg, (text, px) -> {
                    fillPaint.setTextSize(px);
                    return fillPaint.measureText(text);
                });
                if (items.isEmpty() && surfaceEmpty) return;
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
                c.scale((float)c.getWidth() / width, (float)c.getHeight() / HEIGHT);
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
                        surfaceEmpty = items == null || items.isEmpty();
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
