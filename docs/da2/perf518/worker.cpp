// Exercise the published Movie::run loop with deterministic frame arrival.
// The graphics, Android and HTP interfaces below are stubs, not timing models.
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
#define PILI_DA2_VARIANT "a16"
#define PILI_TEST 0
#define LOGI(...)
#define LOGE(...)
#define GL_TRIANGLES 0
#define GL_TEXTURE0 0
#define glActiveTexture(...)
#define glViewport(...)
#define glDrawArrays(...)
#define use(...)
#define copyLuma(...)
#define estimate(...)
#define drawMid(...)
#define effectiveShift(...) 0.01f
#define uploadPhoto(...) true
double millis(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
namespace pilivr {
struct TemporalFrameParams {};
} // namespace pilivr
struct Q {
    double executeMs() { return 0.; }
};
struct Stub {
    void cancel(int) {}
    void reset() {}
    void resetTemporal() {}
    bool init() { return true; }
};
struct Zip {
    int w = 518, h = 294, depth = 0, priorDepthTex = 0;
    bool history = false;
    float sceneScale = 1.f, convState = .08f;
    Q *qnn = nullptr;
    Stub stabilizer;
    pilivr::TemporalFrameParams lastTempParams;
};
struct App {
    std::atomic<uint64_t> signaled{1}, revision{1}, photoSerial{0}, subtitleResetSerial{0};
    std::atomic<int> captionMode{0}, epoch{1}, inspection{0}, mode{518};
    std::atomic<bool> photoMode{false}, photoSbs{false}, preview{false}, videoSbs{false};
    std::atomic<float> aspect{1.7f};
    bool playing = true, quit = false, interpolate = false;
    std::atomic<bool> interpActive{false};
    int stream = 1, baseline = 10000, renderWidth = 2400, strength = 2, spaceDepth = 100;
    uint64_t outputPeriodNs = 0;
    std::atomic<float> realFps{0}, interpFps{0};
    std::mutex workMutex;
    std::condition_variable cv;
    int frames[1]{};
};
struct Movie {
    // Cases correspond to the mode column in results/perf518/worker.csv.
    int scenario = 0, processed = 0, queued = 0, prefetch = 0, canceled = 0, late = 0, attempts = 0;
    int64_t seen = 0, activeFrame = 0, drawn = 0, prev = 0;
    bool hasSubtitle = false, motionReady = true;
    int captionBox = 0, subtitleRetries = 0, lastSubtitle = 0, photoTexture = 0;
    uint64_t photoUploaded = 0;
    int64_t photoTimestamp = 0;
    float signalFps = 0, graphMs = 0, processMs = 0;
    std::unique_ptr<Zip> z518{new Zip}, z448{new Zip}, z322, z644;
    Stub rgbaReadback, motionReadback, disparityGpu;
    App app;
    struct Pending {
        bool valid = false, temporalCandidate = false, reproject = false;
        int sourceIndex = -1, rgbaToken = 0, motionToken[2] = {};
        int64_t timestamp = 0;
        Clock::time_point started;
        Zip *zip = nullptr;
        void clear() { *this = Pending{}; }
    } pending;
    int fbo = 0, rgb[2] = {0, 1}, version[2] = {};
    std::unique_ptr<int> texture{new int};
    float transform[16];
    // In case 2 the seventh notification repeats the last decoded timestamp.
    int ASurfaceTexture_updateTexImage(int *) {
        seen = app.signaled;
        if (scenario == 2 && seen % 7 == 0) {
            seen--;
            app.signaled++;
        }
        return 0;
    }
    void ASurfaceTexture_getTransformMatrix(int *, float *) {}
    int64_t ASurfaceTexture_getTimestamp(int *) { return seen * 33333333; }
    void attach(int, int idx) { version[idx] = seen; }
    Zip &getZip(int mode) { return mode == 518 ? *z518 : *z448; }
    bool queueCapture(Zip &z, int idx, int64_t pts, Clock::time_point start, bool temporal) {
        assert(!pending.valid && int64_t(version[idx]) * 33333333 == pts);
        ++attempts;
        if (scenario == 5 && attempts % 9 == 0) {
            app.signaled++;
            return false;
        }
        ++queued;
        pending.valid = true;
        pending.zip = &z;
        pending.sourceIndex = idx;
        pending.timestamp = pts;
        pending.started = start;
        pending.temporalCandidate = temporal;
        return true;
    }
    bool pollCapture(float, float, bool interpolation, double &, double &, double &, double &,
                     bool &cut) {
        // Every PBO needs one more poll. A pending poll must preserve the capture.
        if (late++ % 2 == 0)
            return false;
        assert(pending.valid && pending.zip == &getZip(app.mode));
        activeFrame = pending.timestamp;
        assert(int64_t(version[pending.sourceIndex]) * 33333333 == activeFrame);
        cut = false;
        pending.zip->history = true;
        if (scenario != 1)
            app.signaled++;
        return true;
    }
    int reserveFrame() { return 0; }
    template <typename... T> void draw2d(int &, int tex, T...) {
        drawn = int64_t(version[tex]) * 33333333;
        assert(activeFrame == drawn);
        if (pending.valid) {
            ++prefetch;
            assert(pending.timestamp > drawn && pending.sourceIndex != tex);
        }
    }
    bool publish(int &, int, int, int, int, int64_t pts, uint64_t &counter, Clock::time_point) {
        if (scenario == 4 && pts != activeFrame) {
            assert(pts > prev && pts < activeFrame);
            return true;
        }
        assert(pts == drawn && pts > prev);
        prev = pts;
        ++processed;
        if (scenario == 1)
            app.signaled++;
        // Change tier after the next input was queued, before it can be consumed.
        if (scenario == 3 && processed % 7 == 0) {
            if (pending.valid)
                canceled++;
            app.mode = app.mode == 518 ? 448 : 518;
            app.epoch++;
            app.revision++;
            app.signaled++;
        }
        if (processed == 180)
            app.quit = true;
        return true;
    }
#include "run.inc"
};
int main() {

    for (int scenario = 0; scenario < 6; ++scenario) {
        Movie m;
        m.scenario = scenario;
        m.app.interpolate = scenario == 4;
        m.run();
        printf("mode %d queued=%d prefetched=%d canceled=%d published=%d\n", scenario, m.queued,
               m.prefetch, m.canceled, m.processed);
        fflush(stdout);
        assert(m.processed == 180 && m.queued == m.processed + m.canceled + int(m.pending.valid));
        if (scenario == 1 || scenario == 4)
            assert(m.prefetch == 0);
        else
            assert(m.prefetch > 125);
        if (scenario == 3)
            assert(m.canceled > 15);
    }
}
