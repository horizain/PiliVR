#pragma once

#include <algorithm>
#include <cmath>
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
        if (static_cast<int>(pending_.size()) < targetK_ + 1) {
            return out;
        }

        warmedUp_ = true;
        return popAndCollect(true);
    }

    VodEmitDecision flushNext() {
        if (pending_.empty()) {
            return VodEmitDecision{};
        }
        VodEmitDecision out = popAndCollect(targetK_ > 0);
        if (pending_.empty()) {
            emittedFirst_ = false;
            warmedUp_ = false;
        }
        return out;
    }

    int expectedDelayMs(int64_t sourcePeriodNs) const {
        if (targetK_ == 0) {
            return 0;
        }
        const double periodMs = (sourcePeriodNs >= 8000000LL && sourcePeriodNs <= 100000000LL)
            ? static_cast<double>(sourcePeriodNs) * 1e-6
            : 33.333;
        return std::clamp(static_cast<int>(std::lround(static_cast<double>(targetK_) * periodMs)), 0, 150);
    }

    VodRingSlot& slot(int idx) { return slots_[idx]; }
    const VodRingSlot& slot(int idx) const { return slots_[idx]; }
    int targetK() const { return targetK_; }
    int pendingCount() const { return static_cast<int>(pending_.size()); }
    bool isActive() const { return targetK_ > 0; }
    bool isWarmedUp() const { return warmedUp_; }
    int activeDelayMs(int64_t sourcePeriodNs) const { return (targetK_ > 0 && warmedUp_) ? expectedDelayMs(sourcePeriodNs) : 0; }

private:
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

    VodEmitDecision popAndCollect(bool activeLatency) {
        VodEmitDecision out;
        out.emitReady = true;
        out.renderSlot = pending_.front();
        pending_.erase(pending_.begin());
        lastEmittedSlot_ = out.renderSlot;
        out.effectiveK = activeLatency ? targetK_ : 0;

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
