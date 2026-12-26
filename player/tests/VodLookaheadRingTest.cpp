#include "vod_lookahead_ring.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using pilivr::VodEmitDecision;
using pilivr::VodLookaheadRing;
using pilivr::VodRingSlot;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
}

constexpr int64_t kFramePeriodNs = 33333333LL;

int pushFrame(VodLookaheadRing& ring, int64_t ptsNs, bool sceneCut, VodEmitDecision& out) {
    const int s = ring.acquireWriteSlot();
    out = ring.commitPush(s, ptsNs, sceneCut, !sceneCut);
    return s;
}

void testLiveMode() {
    VodLookaheadRing ring;
    ring.configure(3, true);
    check(ring.targetK() == 0, "live mode forces targetK=0 even when 3 requested");
    check(!ring.isActive(), "live mode isActive() is false");
    check(ring.expectedDelayMs(33333333LL) == 0, "live mode expectedDelayMs is 0");

    int prevRender = -1;
    for (int i = 0; i < 20; ++i) {
        VodEmitDecision d;
        const int s = pushFrame(ring, i * kFramePeriodNs, false, d);
        check(s != prevRender, "live acquire never clobbers last emitted slot");
        check(d.emitReady && d.renderSlot == s, "live mode emits immediately on written slot");
        check(d.futureCount == 0 && !d.cutTruncated && d.effectiveK == 0, "live decision has zero lookahead");
        check(d.futureSlots[0] == -1 && d.futureSlots[1] == -1 && d.futureSlots[2] == -1,
              "live futureSlots stay -1");
        check(ring.pendingCount() == 0, "live mode buffers nothing");
        prevRender = d.renderSlot;
    }

    ring.configure(5, false);
    check(ring.targetK() == VodLookaheadRing::kMaxK, "targetK clamps to kMaxK");
    ring.configure(-4, false);
    check(ring.targetK() == 0, "negative targetK clamps to 0");
    ring.configure(2, true);
    check(ring.targetK() == 0, "isLive overrides non-zero targetK");
}

void testVodWarmupAndSteadyState() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    check(ring.targetK() == 3 && ring.isActive(), "VOD K=3 active");

    std::vector<int64_t> emittedPts;
    int lastRender = -1;

    for (int f = 0; f < 20; ++f) {
        const int s = ring.acquireWriteSlot();
        check(s >= 0 && s < VodLookaheadRing::kCapacity, "acquire returns valid slot index");
        check(s != lastRender, "acquireWriteSlot never returns lastEmittedSlot (frame " + std::to_string(f) + ")");

        const VodEmitDecision d = ring.commitPush(s, f * kFramePeriodNs, false, true);
        if (f == 0) {
            check(d.emitReady && d.renderSlot == s, "frame 0 emits immediately with zero stall");
            check(d.futureCount == 0 && !d.cutTruncated && d.effectiveK == 0,
                  "frame 0 has futureCount=0 effectiveK=0");
            emittedPts.push_back(ring.slot(d.renderSlot).ptsNs);
            lastRender = d.renderSlot;
        } else if (f <= 3) {
            check(!d.emitReady && d.renderSlot == -1, "frames 1..3 buffer without emitting");
            check(ring.pendingCount() == f, "pendingCount grows during warm-up");
        } else {
            check(d.emitReady && d.effectiveK == 3, "steady state emits with effectiveK=3");
            check(d.futureCount == 3 && !d.cutTruncated, "steady state provides 3 future slots");
            emittedPts.push_back(ring.slot(d.renderSlot).ptsNs);
            lastRender = d.renderSlot;
            for (int j = 0; j < d.futureCount; ++j) {
                const int fs = d.futureSlots[j];
                check(fs >= 0 && fs != d.renderSlot, "future slot valid and distinct from render slot");
                check(ring.slot(fs).ptsNs == (f - 2 + j) * kFramePeriodNs,
                      "future slot chronological PTS order");
            }
        }
    }

    check(emittedPts.size() == 17, "f0..f16 emitted (17 frames)");
    for (size_t i = 0; i < emittedPts.size(); ++i) {
        check(emittedPts[i] == static_cast<int64_t>(i) * kFramePeriodNs,
              "emitted PTS strictly monotonic f" + std::to_string(i) + " with zero drops/duplicates");
    }
}

void testNoOverwriteCollision() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    std::vector<int> slotFrame(VodLookaheadRing::kCapacity, -1);
    std::vector<bool> frameRendered(30, false);
    int lastRenderSlot = -1;

    for (int f = 0; f < 30; ++f) {
        for (int idx = 0; idx < VodLookaheadRing::kCapacity; ++idx) {
            if (slotFrame[idx] >= 0 && !frameRendered[slotFrame[idx]]) {
                check(ring.slot(idx).ptsNs == slotFrame[idx] * kFramePeriodNs,
                      "unrendered frame PTS intact before acquire");
            }
        }

        const int s = ring.acquireWriteSlot();
        check(s >= 0 && s < VodLookaheadRing::kCapacity, "write slot in range");
        if (s < 0) break;
        check(s != lastRenderSlot, "write slot != lastRenderSlot");
        for (int idx = 0; idx < VodLookaheadRing::kCapacity; ++idx) {
            if (idx == s && slotFrame[idx] >= 0) {
                check(frameRendered[slotFrame[idx]] || idx == lastRenderSlot,
                      "write slot never clobbers an unrendered or protected slot");
            }
        }

        VodEmitDecision d = ring.commitPush(s, f * kFramePeriodNs, false, true);
        slotFrame[s] = f;
        if (d.emitReady) {
            const int renderedFrame = static_cast<int>(ring.slot(d.renderSlot).ptsNs / kFramePeriodNs);
            check(!frameRendered[renderedFrame], "frame rendered at most once");
            frameRendered[renderedFrame] = true;
            lastRenderSlot = d.renderSlot;
            for (int j = 0; j < d.futureCount; ++j) {
                const int futureFrame = static_cast<int>(ring.slot(d.futureSlots[j]).ptsNs / kFramePeriodNs);
                check(!frameRendered[futureFrame], "future slot not already rendered");
            }
        }
    }
}

void testSceneCutTruncation() {
    const int cutPositions[3] = {0, 1, 2};
    const int expectedCounts[3] = {0, 1, 2};

    for (int caseIdx = 0; caseIdx < 3; ++caseIdx) {
        VodLookaheadRing cutRing;
        cutRing.configure(3, false);
        VodEmitDecision d;
        pushFrame(cutRing, 0, false, d);
        pushFrame(cutRing, 1, false, d);
        pushFrame(cutRing, 2, false, d);
        pushFrame(cutRing, 3, false, d);
        // Pending {f1,f2,f3}; push 4 renders f1 with futures {f2,f3,f4}.
        for (int i = 0; i < VodLookaheadRing::kCapacity; ++i) {
            if (cutRing.slot(i).occupied && cutRing.slot(i).ptsNs == (2 + cutPositions[caseIdx])) {
                cutRing.slot(i).sceneCut = true;
            }
        }
        pushFrame(cutRing, 4, cutPositions[caseIdx] == 2, d);
        check(d.emitReady && d.renderSlot >= 0, "cut case emits render frame");
        check(d.futureCount == expectedCounts[caseIdx],
              "cut at j=" + std::to_string(cutPositions[caseIdx]) +
                  " yields expected futureCount");
        check(d.cutTruncated, "cutTruncated=true when lookahead shortened");
        for (int j = 0; j < d.futureCount; ++j) {
            check(cutRing.slot(d.futureSlots[j]).ptsNs == 2 + j, "pre-cut future slots are exact prefix");
        }

        bool recovered = false;
        for (int64_t f = 5; f <= 12; ++f) {
            pushFrame(cutRing, f, false, d);
            if (d.emitReady && cutRing.slot(d.renderSlot).ptsNs > 2 + cutPositions[caseIdx]) {
                if (d.futureCount == 3 && !d.cutTruncated) {
                    recovered = true;
                    break;
                }
            }
        }
        check(recovered, "futureCount recovers to 3 after scene cut passes");
    }

    VodLookaheadRing r2;
    r2.configure(3, false);
    VodEmitDecision d;
    pushFrame(r2, 0, false, d);
    pushFrame(r2, 1, false, d);
    pushFrame(r2, 2, false, d);
    pushFrame(r2, 3, true, d);
    pushFrame(r2, 4, false, d);
    check(d.futureCount == 1 && d.cutTruncated && d.futureSlots[0] >= 0 &&
              r2.slot(d.futureSlots[0]).ptsNs == 2,
          "commitPush sceneCut flag truncates at j=1");
}

void testFlushNext() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    VodEmitDecision d;
    for (int64_t f = 0; f <= 5; ++f) {
        pushFrame(ring, f, false, d);
    }
    check(ring.pendingCount() == 3, "before flush 3 frames remain buffered");

    const int expectedFuture[3] = {2, 1, 0};
    for (int i = 0; i < 3; ++i) {
        const VodEmitDecision fd = ring.flushNext();
        check(fd.emitReady, "flushNext emits remaining frame");
        check(ring.slot(fd.renderSlot).ptsNs == (3 + i), "flushNext chronological order");
        check(fd.futureCount == expectedFuture[i], "flushNext futureCount sequence 2,1,0");
        check(!fd.cutTruncated, "no cut during clean flush");
        for (int j = 0; j < fd.futureCount; ++j) {
            check(ring.slot(fd.futureSlots[j]).ptsNs == 4 + i + j, "flush future PTS order");
        }
    }
    check(ring.pendingCount() == 0, "ring empty after drain");
    const VodEmitDecision end = ring.flushNext();
    check(!end.emitReady && end.renderSlot == -1 && end.futureCount == 0,
          "flushNext returns emitReady=false once empty");

    VodLookaheadRing cutRing;
    cutRing.configure(3, false);
    pushFrame(cutRing, 0, false, d);
    pushFrame(cutRing, 1, false, d);
    pushFrame(cutRing, 2, false, d);
    pushFrame(cutRing, 3, false, d);
    pushFrame(cutRing, 4, true, d);
    const VodEmitDecision f0 = cutRing.flushNext();
    check(f0.emitReady && cutRing.slot(f0.renderSlot).ptsNs == 2, "cut flush first frame is f2");
    check(f0.futureCount == 1 && f0.cutTruncated, "cut respected during flush");
    const VodEmitDecision f1 = cutRing.flushNext();
    check(f1.emitReady && cutRing.slot(f1.renderSlot).ptsNs == 3, "cut flush second frame is f3");
    check(f1.futureCount == 0 && f1.cutTruncated, "cut frame itself excluded from lookahead of f3");
}

void testResetPreservesTextures() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    for (int i = 0; i < VodLookaheadRing::kCapacity; ++i) {
        VodRingSlot& s = ring.slot(i);
        s.occupied = true;
        s.rgbTex = 100 + i;
        s.halfRgbTex = 150 + i;
        s.smallTex = 200 + i;
        s.preDepthTex = 300 + i;
        s.fwdFlowTex = 400 + i;
        s.revFlowTex = 500 + i;
        s.overlayMaskTex = 600 + i;
        s.hasOverlayMask = true;
        s.smoothDepth = {1.0f, 2.0f};
    }
    VodEmitDecision d;
    pushFrame(ring, 0, false, d);
    pushFrame(ring, 1, false, d);
    check(ring.pendingCount() == 1, "queue non-empty before reset");

    ring.reset();
    check(ring.pendingCount() == 0, "reset clears pending queue");
    for (int i = 0; i < VodLookaheadRing::kCapacity; ++i) {
        const VodRingSlot& s = ring.slot(i);
        check(!s.occupied, "reset clears occupied flag");
        check(s.rgbTex == static_cast<unsigned>(100 + i) &&
                  s.halfRgbTex == static_cast<unsigned>(150 + i) &&
                  s.smallTex == static_cast<unsigned>(200 + i) &&
                  s.preDepthTex == static_cast<unsigned>(300 + i) &&
                  s.fwdFlowTex == static_cast<unsigned>(400 + i) &&
                  s.revFlowTex == static_cast<unsigned>(500 + i) &&
                  s.overlayMaskTex == static_cast<unsigned>(600 + i),
              "reset preserves all texture handle IDs");
    }

    pushFrame(ring, 999, false, d);
    check(d.emitReady && d.futureCount == 0 && d.effectiveK == 0, "post-reset frame 0 immediate emit");

    pushFrame(ring, 1000, false, d);
    check(!d.emitReady, "second frame buffered again");
    ring.configure(3, false);
    check(ring.pendingCount() == 1, "same targetK configure preserves queue");
    ring.configure(2, false);
    check(ring.targetK() == 2 && ring.pendingCount() == 0, "changed targetK configure resets queue");
}

void testExpectedDelayMs() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    check(ring.expectedDelayMs(1000000000LL / 24) == 125, "24fps K=3 -> 125ms");
    check(ring.expectedDelayMs(40000000LL) == 120, "25fps K=3 -> 120ms");
    check(ring.expectedDelayMs(33333333LL) == 100, "30fps K=3 -> 100ms");
    check(ring.expectedDelayMs(16666667LL) == 50, "60fps K=3 -> 50ms");
    check(ring.expectedDelayMs(0) == 100, "unknown period (0) falls back to 33.333ms -> 100ms");
    check(ring.expectedDelayMs(-1) == 100, "negative period falls back -> 100ms");
    check(ring.expectedDelayMs(200000000LL) == 0, "200ms skips lookahead");
    check(ring.expectedDelayMs(7999999LL) == 100, "just below 8ms bound falls back -> 100ms");
    check(ring.expectedDelayMs(8000000LL) == 24, "8ms boundary accepted (3*8=24ms)");
    check(ring.expectedDelayMs(100000000LL) == 100, "100ms period uses one frame");

    ring.configure(2, false);
    check(ring.expectedDelayMs(33333333LL) == 67, "K=2 at 30fps rounds to 67ms");
    ring.configure(0, false);
    check(ring.expectedDelayMs(33333333LL) == 0, "K=0 expectedDelayMs is 0");
}

void testDuplicateAndBudget() {
    constexpr int64_t ms = 1000000;
    for (int period : {16, 40, 50, 60, 80, 100, 160}) {
        VodLookaheadRing ring;
        ring.configure(3, false);
        const int k = std::min(3, 150 / period);
        for (int i=0; i<12; ++i) {
            const int64_t pts = (i+1)*period*ms;
            VodEmitDecision d;
            pushFrame(ring, pts, false, d);
            check(d.emitReady == (i == 0 || i > k), "warmup respects time budget");
            if (d.emitReady) {
                const auto lag = pts - ring.slot(d.renderSlot).ptsNs;
                check(lag == (i == 0 ? 0 : k*period*ms), "steady delay follows adaptive K");
                check(lag <= 150*ms && ring.activeDelayMs() == lag/ms, "actual PTS and audio delay match");
                check(d.effectiveK == (i == 0 ? 0 : k), "effective K reflects available slots");
            }
            const int pending = ring.pendingCount(), delay = ring.activeDelayMs();
            pushFrame(ring, pts, true, d);
            check(!d.emitReady && ring.pendingCount()==pending && ring.activeDelayMs()==delay,
                  "UI redraw must not enqueue, emit, or change latency");
        }
    }
}

void testVariablePtsAndGpuFailure() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    VodEmitDecision d;
    int64_t last = -1;
    for (int t : {10, 50, 84, 125, 161, 242, 327, 497, 540, 580, 620, 660}) {
        const int64_t pts = t * 1000000LL;
        pushFrame(ring, pts, false, d);
        if (!d.emitReady) continue;
        auto& frame = ring.slot(d.renderSlot);
        frame.rgbTex = 42;
        frame.capL = 11;
        frame.sceneScale = 0.75f;
        pilivr::CaptureRenderTarget target{};
        check(ring.finishRender(d.renderSlot, true, &target) && target.ptsNs > last,
              "irregular playback stays monotonic");
        check(target.ptsNs == frame.ptsNs && target.rgbTex == 42 &&
              target.sceneScale == 0.75f && target.capBox.left == 11,
              "GPU success selects RGB and metadata from the delayed frame");
        last = target.ptsNs;
        check(pts-last <= 150000000 && ring.activeDelayMs() == (pts-last)/1000000,
              "irregular cadence uses real delay, including gap and recovery");
    }
    pushFrame(ring, 700000000, false, d);
    check(d.emitReady && ring.slot(d.renderSlot).ptsNs < 700000000, "delayed render before failure");
    pilivr::CaptureRenderTarget current{true, 99, 700000000, 0.5f, 0.25f, {1, 2, 3, 4}};
    check(!ring.finishRender(d.renderSlot, false, &current) && ring.pendingCount()==0 && ring.activeDelayMs()==0,
          "GPU failure discards delayed frames and clears latency");
    check(current.emitReady && current.rgbTex==99 && current.ptsNs==700000000 &&
          current.convState==0.5f && current.sceneScale==0.25f &&
          current.capBox.left==1 && current.capBox.top==2 && current.capBox.right==3 && current.capBox.bottom==4,
          "CPU depth keeps current RGB, PTS, scene parameters and caption box");
    pushFrame(ring, 740000000, false, d);
    check(d.emitReady && ring.slot(d.renderSlot).ptsNs == 740000000, "recovery starts from current frame");
    ring.reset();
    pushFrame(ring, 740000000, false, d);
    check(d.emitReady, "reset allows repeated PTS on seek");
}

void testJitterAndStalls() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    const int ms[] = {39, 41, 42, 37, 75, 76, 80, 40, 24, 43, 33, 317, 30, 120, 47, 52};
    int64_t pts = 0, displayed = 0;
    for (int i=0; i<512; ++i) {
        pts += int64_t(ms[i%16])*1000000;
        VodEmitDecision d;
        pushFrame(ring, pts, false, d);
        if (d.emitReady) {
            const auto& s = ring.slot(d.renderSlot);
            check(s.ptsNs > displayed, "no duplicate or backwards output");
            if (i%16==11) check(s.sceneCut && !s.hasFlow, "stall invalidates stale motion");
            displayed = s.ptsNs;
        }
        if (ring.isWarmedUp()) {
            check(pts-displayed <= VodLookaheadRing::kBudgetNs, "budget during cadence changes");
            check(ring.activeDelayMs() == (pts-displayed)/1000000, "PTS tracks held and emitted frames");
        }
    }
}

void testFlushThenResume() {
    VodLookaheadRing ring;
    ring.configure(3, false);
    check(ring.activeDelayMs() == 0 && !ring.isWarmedUp(),
          "initial activeDelayMs is 0 before warm-up");

    VodEmitDecision d;
    for (int64_t f = 0; f <= 4; ++f) {
        pushFrame(ring, f*kFramePeriodNs, false, d);
    }
    check(ring.isWarmedUp(), "steady state reached before flush");
    check(ring.activeDelayMs() > 0 && ring.activeDelayMs() == 100,
          "activeDelayMs > 0 at steady state");
    check(d.emitReady && d.effectiveK == 3 && d.futureCount == 3,
          "steady state decision before flush");

    for (int i = 0; i < 3; ++i) {
        check(ring.pendingCount() == 3 - i, "pending count before flush step");
        const VodEmitDecision fd = ring.flushNext();
        check(fd.emitReady, "flushNext emits buffered frame");
        check(ring.pendingCount() == 2 - i, "pending count after flush step");
    }
    check(ring.pendingCount() == 0, "ring empty after 3rd flush");
    check(!ring.isWarmedUp(), "isWarmedUp false after draining flush");
    check(ring.activeDelayMs() == 0, "activeDelayMs drops to 0 once drained");

    const int64_t base = 100*kFramePeriodNs;
    pushFrame(ring, base, false, d);
    check(d.emitReady && d.effectiveK == 0 && d.futureCount == 0,
          "very first resumed frame emits immediately with effectiveK=0");
    check(ring.activeDelayMs() == 0, "resumed frame 0 activeDelayMs is 0");

    for (int64_t f = 1; f <= 3; ++f) {
        pushFrame(ring, base + f*kFramePeriodNs, false, d);
        check(!d.emitReady && d.renderSlot == -1, "resumed frames 1..3 buffer cleanly");
        check(ring.pendingCount() == static_cast<int>(f), "resumed pendingCount grows");
        check(ring.activeDelayMs() == 0, "activeDelayMs stays 0 during re-warm-up");
    }

    pushFrame(ring, base + 4*kFramePeriodNs, false, d);
    check(d.emitReady && d.effectiveK == 3 && d.futureCount == 3,
          "resumed frame 4 resumes steady-state effectiveK=3 futureCount=3");
    check(ring.isWarmedUp() && ring.activeDelayMs() > 0,
          "resumed steady-state isWarmedUp and activeDelayMs > 0");

    for (int i = 0; i < VodLookaheadRing::kCapacity; ++i) {
        ring.slot(i).capL = 10 + i;
        ring.slot(i).capT = 20 + i;
        ring.slot(i).capR = 30 + i;
        ring.slot(i).capB = 40 + i;
        ring.slot(i).capW = 50 + i;
        ring.slot(i).capH = 60 + i;
        ring.slot(i).rgbTex = 700 + i;
    }
    ring.reset();
    for (int i = 0; i < VodLookaheadRing::kCapacity; ++i) {
        const VodRingSlot& s = ring.slot(i);
        check(s.capL == 0 && s.capT == 0 && s.capR == 0 && s.capB == 0 && s.capW == 0 && s.capH == 0,
              "reset clears caption box fields");
        check(s.rgbTex == static_cast<unsigned>(700 + i), "reset preserves rgbTex handle");
    }
    check(ring.activeDelayMs() == 0 && !ring.isWarmedUp(), "reset clears warm-up");
}

}  // namespace

int main() {
    testLiveMode();
    testVodWarmupAndSteadyState();
    testNoOverwriteCollision();
    testSceneCutTruncation();
    testFlushNext();
    testFlushThenResume();
    testResetPreservesTextures();
    testExpectedDelayMs();
    testDuplicateAndBudget();
    testVariablePtsAndGpuFailure();
    testJitterAndStalls();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) FAILED\n";
        return 1;
    }
    std::cout << "All VodLookaheadRing tests PASSED\n";
    return 0;
}
