#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

enum class DepthAction { InferFull, PropagateFlow };

struct DepthCadenceConfig {
    float highFpsThreshold = 45.f;
    int64_t highFpsPeriodNs = 22000000LL;
    double targetInferIntervalMs = 31.0;
    int maxConsecutivePropagated = 2;
    int64_t maxGapNs = 80000000LL;
};

struct DepthCadenceInput {
    int64_t ptsNs = 0;
    int64_t lastInferPtsNs = 0;
    int64_t sourcePeriodNs = 0;
    float trackFps = 0.f;
    double lastInferMs = 0.0;
    int consecutivePropagated = 0;
    bool enabled = true;
    bool motionReady = false;
    bool interpolating = false;
    bool hasAnchorDepth = false;
    bool sceneCut = false;
    bool settingsChanged = false;
    bool pausedOrPreview = false;
};

inline DepthAction decideDepthAction(const DepthCadenceInput& in, const DepthCadenceConfig& cfg = {}) {
    if (!in.enabled || !in.motionReady || in.interpolating || !in.hasAnchorDepth
        || in.sceneCut || in.settingsChanged || in.pausedOrPreview) {
        return DepthAction::InferFull;
    }
    if (in.consecutivePropagated >= cfg.maxConsecutivePropagated) {
        return DepthAction::InferFull;
    }
    const int64_t ptsDeltaNs = in.ptsNs - in.lastInferPtsNs;
    if (in.lastInferPtsNs <= 0 || ptsDeltaNs <= 0 || ptsDeltaNs > cfg.maxGapNs) {
        return DepthAction::InferFull;
    }

    const bool isHighFps =
        (std::isfinite(in.trackFps) && in.trackFps >= cfg.highFpsThreshold)
        || (in.sourcePeriodNs > 0 && in.sourcePeriodNs <= cfg.highFpsPeriodNs);
    const bool isOverloaded =
        in.sourcePeriodNs > 0 && in.lastInferMs > 0.0
        && (in.lastInferMs * 1.05 > double(in.sourcePeriodNs) * 1e-6);

    if (!isHighFps && !isOverloaded) {
        return DepthAction::InferFull;
    }

    double intervalMs = cfg.targetInferIntervalMs;
    if (isHighFps) {
        const double budgetMs = in.lastInferMs > 0.0
            ? std::min(in.lastInferMs * 1.10, 50.0)
            : cfg.targetInferIntervalMs;
        intervalMs = std::max(cfg.targetInferIntervalMs, budgetMs);
    } else {
        intervalMs = std::min(in.lastInferMs * 1.05, 66.0);
    }

    if (double(ptsDeltaNs) * 1e-6 < intervalMs * 0.92) {
        return DepthAction::PropagateFlow;
    }
    return DepthAction::InferFull;
}
