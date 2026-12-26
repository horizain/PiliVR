#pragma once

#include "caption.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace pilivr {

struct VodRingSlot {
    bool occupied = false;
    uint64_t seq = 0;
    int64_t ptsNs = 0;
    bool sceneCut = false;
    bool hasFlow = false;
    float convState = 0.14f;
    float sceneScale = 1.0f;
    int w = 0, h = 0;
    unsigned rgbTex = 0, halfRgbTex = 0, smallTex = 0, preDepthTex = 0, fwdFlowTex = 0, revFlowTex = 0, overlayMaskTex = 0;
    bool hasOverlayMask = false;
    int capL = 0, capT = 0, capR = 0, capB = 0, capW = 0, capH = 0;
    std::vector<float> smoothDepth;
};

struct CaptureRenderTarget {
    bool emitReady=true;
    unsigned rgbTex=0;
    int64_t ptsNs=0;
    float convState=0.14f;
    float sceneScale=1.f;
    CaptionBox capBox{};
};

struct VodEmitDecision {
    bool emitReady = false;
    int renderSlot = -1;
    int futureCount = 0;
    int futureSlots[3]{-1, -1, -1};
    bool cutTruncated = false;
    int effectiveK = 0;
};

class VodLookaheadRing {
public:
    static constexpr int kCapacity = 5;
    static constexpr int kMaxK = 3;
    static constexpr int64_t kBudgetNs = 150000000;

    void configure(int targetK, bool isLive) {
        const int effectiveTarget = isLive ? 0 : std::clamp(targetK, 0, kMaxK);
        if (effectiveTarget != targetK_) {
            targetK_ = effectiveTarget;
            reset();
        }
    }

    void reset() {
        pending_.clear();
        lastEmittedSlot_ = -1;
        emittedFirst_ = false;
        warmedUp_ = false;
        for (auto& s : slots_) {
            s.occupied = false;
            s.capL = s.capT = s.capR = s.capB = s.capW = s.capH = 0;
        }
    }

    int acquireWriteSlot() {
        for (int i = 0; i < kCapacity; ++i) {
            if (!isProtected(i)) {
                slots_[i].occupied = true;
                return i;
            }
        }
        return -1;
    }

    VodEmitDecision commitPush(int slotIdx, int64_t ptsNs, bool sceneCut, bool hasFlow) {
        VodEmitDecision out;
        if (slotIdx < 0 || slotIdx >= kCapacity) {
            return out;
        }

        // The renderer can be woken by a redraw without a new SurfaceTexture.
        // Only advance the future window for a distinct source frame.
        int64_t period = 0;
        if (targetK_ && emittedFirst_) {
            const int latest = pending_.empty() ? lastEmittedSlot_ : pending_.back();
            const int64_t previous = slots_[latest].ptsNs;
            if (ptsNs == previous) return out;
            if (ptsNs < previous) {
                pending_.clear();
                emittedFirst_ = warmedUp_ = false;
                sceneCut = true;
                hasFlow = false;
            } else {
                period = ptsNs - previous;
            }
        }

        auto& s = slots_[slotIdx];
        s.occupied = true;
        s.ptsNs = ptsNs;
        s.sceneCut = sceneCut;
        s.hasFlow = hasFlow;

        if (targetK_ == 0) {
            pending_.clear();
            out.emitReady = true;
            out.renderSlot = slotIdx;
            out.effectiveK = 0;
            lastEmittedSlot_ = slotIdx;
            emittedFirst_ = true;
            warmedUp_ = true;
            return out;
        }

        if (!emittedFirst_) {
            out.emitReady = true;
            out.renderSlot = slotIdx;
            out.effectiveK = 0;
            lastEmittedSlot_ = slotIdx;
            emittedFirst_ = true;
            return out;
        }

        pending_.push_back(slotIdx);
        // Do not compensate a long queue by clamping just the reported delay.
        // Expire old frames on stalls, and shorten the window at low rates.
        while (pending_.size() > 1 && ptsNs - slots_[pending_.front()].ptsNs > kBudgetNs) {
            pending_.erase(pending_.begin());
            auto& next = slots_[pending_.front()];
            next.sceneCut = true;
            next.hasFlow = false;
        }
        // When cadence speeds up, holding the last output to grow K must
        // also fit the budget. Otherwise render the next queued frame now.
        if (pendingCount() <= framesWithinBudget(period) &&
            (!warmedUp_ || ptsNs - slots_[lastEmittedSlot_].ptsNs <= kBudgetNs)) return out;
        warmedUp_ = true;
        return popAndCollect();
    }

    VodEmitDecision flushNext() {
        if (pending_.empty()) {
            return VodEmitDecision{};
        }
        VodEmitDecision out = popAndCollect();
        if (pending_.empty()) {
            emittedFirst_ = false;
            warmedUp_ = false;
        }
        return out;
    }

    int expectedDelayMs(int64_t sourcePeriodNs) const {
        const int64_t period = sourcePeriodNs >= 8000000 ? sourcePeriodNs : 33333333;
        return roundedMs(framesWithinBudget(period) * period);
    }

    // Only a successful delayed GPU dispatch may replace the current RGB/PTS.
    // The CPU fallback uses the current frame's guide, depth and overlay.
    bool finishRender(int slotIdx, bool gpuOk, CaptureRenderTarget* target = nullptr) {
        if (!gpuOk || slotIdx < 0 || slotIdx != lastEmittedSlot_) {
            reset();
            return false;
        }
        if (target) {
            const auto& s = slots_[slotIdx];
            *target = {true, s.rgbTex, s.ptsNs, s.convState, s.sceneScale,
                       CaptionBox{s.capL, s.capT, s.capR, s.capB}};
        }
        return true;
    }

    VodRingSlot& slot(int idx) { return slots_[idx]; }
    const VodRingSlot& slot(int idx) const { return slots_[idx]; }
    int targetK() const { return targetK_; }
    int pendingCount() const { return static_cast<int>(pending_.size()); }
    bool isActive() const { return targetK_ > 0; }
    bool isWarmedUp() const { return warmedUp_; }
    int activeDelayMs() const {
        if (!warmedUp_ || pending_.empty()) return 0;
        return roundedMs(slots_[pending_.back()].ptsNs - slots_[lastEmittedSlot_].ptsNs);
    }

private:
    int framesWithinBudget(int64_t period) const {
        return period > 0 ? int(std::min<int64_t>(targetK_, kBudgetNs / period)) : targetK_;
    }
    static int roundedMs(int64_t ns) { return int((ns + 500000) / 1000000); }

    bool isProtected(int idx) const {
        if (idx == lastEmittedSlot_) {
            return true;
        }
        for (int p : pending_) {
            if (p == idx) {
                return true;
            }
        }
        return false;
    }

    VodEmitDecision popAndCollect() {
        VodEmitDecision out;
        out.emitReady = true;
        out.renderSlot = pending_.front();
        pending_.erase(pending_.begin());
        lastEmittedSlot_ = out.renderSlot;
        out.effectiveK = pendingCount();

        const int avail = std::min(targetK_, static_cast<int>(pending_.size()));
        for (int j = 0; j < avail; ++j) {
            const int fs = pending_[j];
            if (slots_[fs].sceneCut) {
                out.cutTruncated = true;
                break;
            }
            out.futureSlots[out.futureCount++] = fs;
        }
        return out;
    }

    VodRingSlot slots_[kCapacity];
    std::vector<int> pending_;
    int targetK_ = 0;
    int lastEmittedSlot_ = -1;
    bool emittedFirst_ = false;
    bool warmedUp_ = false;
};

}  // namespace pilivr
