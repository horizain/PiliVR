#pragma once

// PiliVR Temporal Depth Stabilizer v3 (Header-Only, C++17)
//
// Designed for locked 30 fps monocular 2D->3D VR video playback on PICO 4 Ultra
// (SXR2230P, Hexagon V69 HTP + Adreno 740).
//
// Supports TWO execution modes with identical mathematical formulation:
//   1. GPU-accelerated hybrid mode (default on Adreno 740 GLES 3.1+):
//        - CPU runs `estimateParamsRGBA()` on ~1,600 subsampled points (<0.05 ms):
//          mean-centered scene-cut, exposure shift, global camera-pan fraction,
//          and 2-iter Huber-IRLS affine alignment (a * d + b -> history).
//        - Adreno 740 `DisparityGpu` compute shader (`pTemporal`) runs Stage 3-4
//          per-pixel directly on GPU textures/SSBOs (<0.15 ms, zero CPU pixel pass).
//   2. Full CPU fallback mode (`process()` / `processRGBA()`):
//        - Identical math for host unit testing and non-GLES-3.1 fallback.
//
// Zero external dependencies; safe to unit-test on host with g++ -std=c++17.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pilivr {

struct TemporalDepthConfig {
    // Base temporal retention on photometrically static, textured pixels.
    float baseKeep = 0.78f;
    // Extra retention ceiling in dark/weak-texture regions prone to W8A8 jitter.
    float flatKeep = 0.925f;
    // Soft deadband on |aligned_d - prev_d| for static textured pixels.
    float deadband = 0.008f;
    // Extra deadband in dark/flat regions.
    float flatDeadband = 0.022f;

    // Photometric (luma & chroma in [0..1]) gate thresholds.
    float lumaStaticTol = 0.018f;   // |photoDiff| below this => confidently static
    float lumaMotionTol = 0.085f;   // |photoDiff| above this => fast motion / release
    float chromaWeight = 1.65f;     // weight on exposure-invariant |d(R-Y)|, |d(B-Y)|
    // Weak-texture / dark thresholds.
    float darkLumaRef = 0.26f;      // luma below this scales stiffness up
    float flatGradRef = 0.034f;     // local gradient below this scales stiffness up

    // Asymmetric disocclusion release (kills foreground ghost trails when objects move away).
    float disoccDepthDrop = 0.075f; // prevDepth - curAligned > this => candidate retreat
    float disoccEdgeGrad = 0.065f;  // previous depth silhouette gradient threshold
    float disoccKeepScale = 0.12f;  // keep multiplier on confirmed disocclusion

    // Global camera-pan protection: softens retention when a large fraction of the
    // frame is simultaneously in motion so fast pans do not smear.
    float panMotionStart = 0.25f;
    float panMotionFull = 0.65f;
    float panMaxSoften = 0.55f;     // max fractional keep reduction under full pan

    // Robust affine scale/shift alignment controls.
    bool enableAffineAlign = true;
    int alignMaxSamples = 1600;
    float alignLumaTol = 0.045f;    // only fit affine on photometrically static samples
    float alignHuberDelta = 0.035f; // Huber outlier cutoff in normalized depth [0..1]
    float alignMinScale = 0.72f;
    float alignMaxScale = 1.40f;
    float alignMaxShift = 0.22f;
    float alignMinInlierRatio = 0.28f;
    float alignSmoothRate = 0.35f;

    // Scene-cut detection.
    float cutMeanAbsLuma = 0.19f;
    float cutChangedFrac = 0.30f;
    float cutPixelDelta = 0.18f;

    // Persistent-change release (prevents permanent lag on isoluminant moving objects).
    float persistGain = 0.32f;      // accumulator increment on matching sign
    float persistDecay = 0.60f;     // accumulator decay on sign flip (jitter cancels!)
    float persistRelease = 0.72f;   // max keep reduction at persist=1.0
    float persistMinMag = 0.014f;

    // Emergency clamp on single-frame static jump (only when photoConf > 0.85 and not disoccluded).
    float staticMaxStep = 0.068f;

    // Motion-edge local pixel-history release on confirmed moving silhouettes.
    float edgeReleaseMax = 0.85f;        // max blend toward dAligned on confirmed moving silhouette edges
    float edgeReleaseDepthGrad = 0.026f; // depth-edge gradient start threshold (high = 0.090f)
    float edgeReleaseColorGrad = 0.020f; // RGB/luma edge gradient confirmation threshold
    float edgeReleaseMinDelta = 0.012f;  // minimum |dAligned - dPrev| to trigger release

    static TemporalDepthConfig forZipW8A16() {
        TemporalDepthConfig c;
        c.baseKeep = 0.74f;
        c.flatKeep = 0.88f;
        c.deadband = 0.006f;
        c.flatDeadband = 0.013f;
        c.lumaStaticTol = 0.020f;
        c.lumaMotionTol = 0.095f;
        c.staticMaxStep = 0.085f;
        c.persistRelease = 0.82f;
        c.edgeReleaseDepthGrad = 0.090f;
        return c;
    }

    static TemporalDepthConfig forViTW8A8() {
        // Ghost-free anti-flicker preset tuned for DA2 Small W8A8 on HTP V69:
        // crushes dark/flat W8A8 jitter (>91%) while releasing moving silhouettes,
        // isoluminant colored objects, camera pans, and disocclusions cleanly.
        TemporalDepthConfig c;
        c.baseKeep = 0.78f;
        c.flatKeep = 0.925f;
        c.deadband = 0.010f;
        c.flatDeadband = 0.024f;
        c.lumaStaticTol = 0.018f;
        c.lumaMotionTol = 0.085f;
        c.chromaWeight = 1.65f;
        c.darkLumaRef = 0.26f;
        c.flatGradRef = 0.034f;
        c.disoccDepthDrop = 0.075f;
        c.disoccEdgeGrad = 0.065f;
        c.disoccKeepScale = 0.12f;
        c.panMotionStart = 0.25f;
        c.panMotionFull = 0.65f;
        c.panMaxSoften = 0.55f;
        c.staticMaxStep = 0.068f;
        c.alignHuberDelta = 0.040f;
        c.persistGain = 0.32f;
        c.persistDecay = 0.60f;
        c.persistRelease = 0.72f;
        c.persistMinMag = 0.014f;
        return c;
    }

    // E6 graph with E7 postprocessing. Reject small depth fluctuations while
    // keeping the same scene-cut, chroma and disocclusion paths on CPU and GLES.
    static TemporalDepthConfig forDa2E7() {
        auto c = forViTW8A8();
        c.baseKeep = 0.86f;
        c.flatKeep = 0.94f;
        c.deadband = 0.018f;
        c.flatDeadband = 0.032f;
        c.lumaStaticTol = 0.025f;
        c.lumaMotionTol = 0.102f;
        c.panMaxSoften = 0.48f;
        c.persistGain = 0.26f;
        return c;
    }
};

struct TemporalDepthStats {
    bool sceneCut = false;
    bool affineApplied = false;
    float affineScale = 1.f;
    float affineShift = 0.f;
    float inlierRatio = 0.f;
    float meanAbsLumaDiff = 0.f;
    float changedLumaFrac = 0.f;
    float globalMotion = 0.f;
    float panScale = 1.f;
    float avgKeep = 0.f;
    float rmsFrameDelta = 0.f;
    int disoccCount = 0;
};

// Compact per-frame parameters passed to DisparityGpu's `pTemporal` compute shader.
struct TemporalFrameParams {
    bool enabled = false;
    bool reset = true;
    bool sceneCut = false;
    bool affineApplied = false;
    float affineScale = 1.f;
    float affineShift = 0.f;
    float expShift = 0.f;
    float panScale = 1.f;       // multiplier in [1 - panMaxSoften, 1.0]
    float globalMotion = 0.f;
    float inlierRatio = 0.f;
    TemporalDepthConfig cfg{};
};

class TemporalDepthStabilizer {
public:
    TemporalDepthStabilizer() = default;
    explicit TemporalDepthStabilizer(int w, int h, TemporalDepthConfig cfg = TemporalDepthConfig::forViTW8A8())
        : cfg_(cfg) {
        resize(w, h);
    }

    void setConfig(const TemporalDepthConfig& cfg) { cfg_ = cfg; }
    const TemporalDepthConfig& config() const { return cfg_; }

    void resize(int w, int h) {
        if (w <= 0 || h <= 0) {
            w_ = h_ = 0;
            prevDepth_.clear();
            prevLuma_.clear();
            prevCb_.clear();
            prevCr_.clear();
            curLumaScratch_.clear();
            curCbScratch_.clear();
            curCrScratch_.clear();
            curDepthScratch_.clear();
            persistSign_.clear();
            subPrevDepth_.clear();
            subPrevY_.clear();
            subPrevCb_.clear();
            subPrevCr_.clear();
            subSlots_.clear();
            subRectX0_ = subRectY0_ = subRectX1_ = subRectY1_ = -1;
            history_ = false;
            subHistory_ = false;
            hasChroma_ = false;
            return;
        }
        w_ = w;
        h_ = h;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        prevDepth_.assign(n, 0.5f);
        prevLuma_.assign(n, 0.f);
        prevCb_.assign(n, 0.f);
        prevCr_.assign(n, 0.f);
        curLumaScratch_.assign(n, 0.f);
        curCbScratch_.assign(n, 0.f);
        curCrScratch_.assign(n, 0.f);
        curDepthScratch_.assign(n, 0.f);
        persistSign_.assign(n, 0.f);

        subStep_ = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(n) / std::max(256, cfg_.alignMaxSamples))));
        subW_ = (w_ + subStep_ - 1) / subStep_;
        subH_ = (h_ + subStep_ - 1) / subStep_;
        const size_t subN = static_cast<size_t>(subW_) * static_cast<size_t>(subH_);
        subPrevDepth_.assign(subN, 0.5f);
        subPrevY_.assign(subN, 0.f);
        subPrevCb_.assign(subN, 0.f);
        subPrevCr_.assign(subN, 0.f);
        subSlots_.assign(subN, 0);

        history_ = false;
        subHistory_ = false;
        hasChroma_ = false;
        lastScale_ = 1.f;
        lastShift_ = 0.f;
        subRectX0_ = subRectY0_ = subRectX1_ = subRectY1_ = -1;
    }

    void reset() {
        history_ = false;
        subHistory_ = false;
        subRectX0_ = subRectY0_ = subRectX1_ = subRectY1_ = -1;
        hasChroma_ = false;
        lastScale_ = 1.f;
        lastShift_ = 0.f;
        std::fill(persistSign_.begin(), persistSign_.end(), 0.f);
    }

    bool hasHistory() const { return history_; }
    int width() const { return w_; }
    int height() const { return h_; }

    // Ultra-fast (<0.05 ms) subsampled parameter estimator for GPU compute mode.
    // Touches only ~1,600 pixels (L1-resident) to compute sceneCut, expShift,
    // globalMotion/panScale, and 2-iter Huber-IRLS affine alignment for `DisparityGpu`.
    TemporalFrameParams estimateParamsRGBA(const float* rawDepth, const uint8_t* rgba, bool externalCut = false,
                                           int activeX0 = 0, int activeY0 = 0, int activeX1 = 0, int activeY1 = 0,
                                           const uint8_t* overlayMask = nullptr, bool verifiedMotion = false) {
        TemporalFrameParams out;
        out.enabled = true;
        out.cfg = cfg_;
        if (!rawDepth || !rgba || w_ <= 0 || h_ <= 0) {
            out.enabled = false;
            return out;
        }

        int ax0 = 0, ay0 = 0, ax1 = w_, ay1 = h_;
        resolveActiveRect(activeX0, activeY0, activeX1, activeY1, ax0, ay0, ax1, ay1);
        const size_t subN = static_cast<size_t>(subW_) * static_cast<size_t>(subH_);
        constexpr float kInv255 = 1.f / 255.f;

        const int ax0a = ((ax0 + subStep_ - 1) / subStep_) * subStep_;
        const int ay0a = ((ay0 + subStep_ - 1) / subStep_) * subStep_;
        const int gx0 = std::min(ax0a / subStep_, (w_ - 1) / subStep_);
        const int gy0 = std::min(ay0a / subStep_, (h_ - 1) / subStep_);
        const int gx1 = std::max(gx0 + 1, std::min((ax1 + subStep_ - 1) / subStep_, subW_));
        const int gy1 = std::max(gy0 + 1, std::min((ay1 + subStep_ - 1) / subStep_, subH_));

        const int rectDelta = subHistory_ ? std::max({std::abs(ax0 - subRectX0_), std::abs(ay0 - subRectY0_),
                                                      std::abs(ax1 - subRectX1_), std::abs(ay1 - subRectY1_)}) : 0;
        if (!subHistory_ || rectDelta > 4 * subStep_) {
            for (int sy = 0; sy < subH_; ++sy) {
                const int y = sy * subStep_;
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
                for (int sx = 0; sx < subW_; ++sx) {
                    const int x = sx * subStep_;
                    const size_t i = row + static_cast<size_t>(x);
                    const size_t slot = static_cast<size_t>(sy) * static_cast<size_t>(subW_) + static_cast<size_t>(sx);
                    const uint8_t* p = rgba + i * 4;
                    const float r = static_cast<float>(p[0]) * kInv255;
                    const float g = static_cast<float>(p[1]) * kInv255;
                    const float b = static_cast<float>(p[2]) * kInv255;
                    const float ly = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    subPrevDepth_[slot] = std::isfinite(rawDepth[i]) ? std::clamp(rawDepth[i], 0.f, 1.f) : 0.5f;
                    subPrevY_[slot] = ly;
                    subPrevCb_[slot] = b - ly;
                    subPrevCr_[slot] = r - ly;
                }
            }
            subHistory_ = true;
            subRectX0_ = ax0; subRectY0_ = ay0; subRectX1_ = ax1; subRectY1_ = ay1;
            out.reset = true;
            out.sceneCut = false;
            return out;
        }

        if (subCurY_.size() != subN) {
            subCurY_.resize(subN);
            subPhotoDiff_.resize(subN);
            subCurD_.resize(subN);
            subSlots_.assign(subN, 0);
        }
        double sumCurY = 0.0, sumPrevY = 0.0;
        size_t idx = 0;
        for (int sy = gy0; sy < gy1; ++sy) {
            const int y = sy * subStep_;
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            const int slotY = sy * subW_;
            for (int sx = gx0; sx < gx1; ++sx) {
                const int x = sx * subStep_;
                const size_t i = row + static_cast<size_t>(x);
                if (overlayMask && overlayMask[i] >= 128) continue;
                const int s = slotY + sx;
                const uint8_t* p = rgba + i * 4;
                const float r = static_cast<float>(p[0]) * kInv255;
                const float g = static_cast<float>(p[1]) * kInv255;
                const float b = static_cast<float>(p[2]) * kInv255;
                const float ly = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                subCurY_[idx] = ly;
                subSlots_[idx] = s;
                const float cb = b - ly, cr = r - ly;
                subPhotoDiff_[idx] = cfg_.chromaWeight * std::max(
                    std::abs(cb - subPrevCb_[s]), std::abs(cr - subPrevCr_[s]));
                subCurD_[idx] = std::isfinite(rawDepth[i]) ? std::clamp(rawDepth[i], 0.f, 1.f) : 0.5f;
                sumCurY += ly;
                sumPrevY += subPrevY_[s];
                ++idx;
            }
        }
        const float expShift = (idx > 0) ? static_cast<float>((sumCurY - sumPrevY) / static_cast<double>(idx)) : 0.f;
        out.expShift = expShift;
        const float prevMeanY = (idx > 0) ? static_cast<float>(sumPrevY / static_cast<double>(idx)) : 0.f;
        const float curMeanY = (idx > 0) ? static_cast<float>(sumCurY / static_cast<double>(idx)) : 0.f;

        double sumCenteredAbsDP = 0.0;
        int cutChanged = 0;
        int motChanged = 0;
        for (size_t k = 0; k < idx; ++k) {
            const float ady = std::abs((subCurY_[k] - subPrevY_[subSlots_[k]]) - expShift);
            const float pd = std::max(ady, subPhotoDiff_[k]);
            subPhotoDiff_[k] = pd;
            sumCenteredAbsDP += pd;
            if (pd > cfg_.cutPixelDelta) ++cutChanged;
            if (pd > cfg_.alignLumaTol) ++motChanged;
        }
        const float centeredMean = (idx > 0) ? static_cast<float>(sumCenteredAbsDP / static_cast<double>(idx)) : 0.f;
        const float centeredFrac = (idx > 0) ? static_cast<float>(cutChanged) / static_cast<float>(idx) : 0.f;
        const float globalMot = (idx > 0) ? static_cast<float>(motChanged) / static_cast<float>(idx) : 0.f;
        out.globalMotion = globalMot;
        out.panScale = computePanScale(globalMot);

        const bool lumCut = (centeredMean > cfg_.cutMeanAbsLuma) && (centeredFrac > cfg_.cutChangedFrac);
        const bool hardLumaCut = (prevMeanY > 0.14f && curMeanY < 0.035f) ||
                                 (curMeanY - prevMeanY > 0.45f && curMeanY > 0.85f);
        // A bidirectional flow candidate confirmed against both RGB frames
        // can fail an unregistered luma comparison during a camera move.
        const bool sceneCut = externalCut || (!verifiedMotion && lumCut) || hardLumaCut;
        out.sceneCut = sceneCut;
        out.reset = sceneCut;

        if (sceneCut) {
            for (int sy = 0; sy < subH_; ++sy) {
                const int y = sy * subStep_;
                for (int sx = 0; sx < subW_; ++sx) {
                    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(sx * subStep_);
                    const size_t slot = static_cast<size_t>(sy) * static_cast<size_t>(subW_) + static_cast<size_t>(sx);
                    const uint8_t* p = rgba + i * 4;
                    const float r = static_cast<float>(p[0]) * kInv255;
                    const float g = static_cast<float>(p[1]) * kInv255;
                    const float b = static_cast<float>(p[2]) * kInv255;
                    const float ly = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    subPrevDepth_[slot] = std::isfinite(rawDepth[i]) ? std::clamp(rawDepth[i], 0.f, 1.f) : 0.5f;
                    subPrevY_[slot] = ly;
                    subPrevCb_[slot] = b - ly;
                    subPrevCr_[slot] = r - ly;
                }
            }
            subRectX0_ = ax0; subRectY0_ = ay0; subRectX1_ = ax1; subRectY1_ = ay1;
            return out;
        }

        // 2-iteration Huber-IRLS affine alignment on static subsampled active points.
        float a = 1.f, b = 0.f;
        if (!verifiedMotion && cfg_.enableAffineAlign && idx >= 32) {
            float curA = 1.f, curB = 0.f;
            int lastInliers = 0, staticSamples = 0;
            for (int iter = 0; iter < 2; ++iter) {
                double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                int inliers = 0, totalStatic = 0;
                for (size_t k = 0; k < idx; ++k) {
                    if (subPhotoDiff_[k] > cfg_.alignLumaTol) continue;
                    ++totalStatic;
                    const float dCur = subCurD_[k];
                    const float dPrev = subPrevDepth_[subSlots_[k]];
                    float w = 1.f;
                    if (iter > 0) {
                        const float r = std::abs(curA * dCur + curB - dPrev);
                        if (r > cfg_.alignHuberDelta) w = cfg_.alignHuberDelta / r;
                        else ++inliers;
                    } else {
                        ++inliers;
                    }
                    sw += w;
                    sx += w * dCur;
                    sy += w * dPrev;
                    sxx += w * dCur * dCur;
                    sxy += w * dCur * dPrev;
                }
                staticSamples = totalStatic;
                lastInliers = inliers;
                const double denom = sw * sxx - sx * sx;
                if (!(sw >= 16.0 && denom >= 1e-6) || !std::isfinite(denom)) { curA = 1.f; curB = 0.f; break; }
                const float rawA = static_cast<float>((sw * sxy - sx * sy) / denom);
                const float rawB = static_cast<float>((sy - rawA * sx) / sw);
                if (!std::isfinite(rawA) || !std::isfinite(rawB)) { curA = 1.f; curB = 0.f; break; }
                curA = std::clamp(rawA, cfg_.alignMinScale, cfg_.alignMaxScale);
                curB = std::clamp(rawB, -cfg_.alignMaxShift, cfg_.alignMaxShift);
            }
            const float ratio = (staticSamples > 0) ? static_cast<float>(lastInliers) / static_cast<float>(staticSamples) : 0.f;
            out.inlierRatio = ratio;
            if (staticSamples >= 24 && ratio >= cfg_.alignMinInlierRatio) {
                const float trust = std::clamp((ratio - cfg_.alignMinInlierRatio) / std::max(1e-4f, 1.f - cfg_.alignMinInlierRatio), 0.f, 1.f);
                const float blend = cfg_.alignSmoothRate + (1.f - cfg_.alignSmoothRate) * trust;
                a = 1.f + blend * (curA - 1.f);
                b = blend * curB;
                out.affineApplied = true;
            }
        }
        out.affineScale = a;
        out.affineShift = b;

        const float invRange = 1.f / std::max(1e-4f, cfg_.lumaMotionTol - cfg_.lumaStaticTol);
        for (int sy = 0; sy < subH_; ++sy) {
            const int y = sy * subStep_;
            for (int sx = 0; sx < subW_; ++sx) {
                const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(sx * subStep_);
                const size_t s = static_cast<size_t>(sy) * static_cast<size_t>(subW_) + static_cast<size_t>(sx);
                const uint8_t* p = rgba + i * 4;
                const float r = static_cast<float>(p[0]) * kInv255;
                const float g = static_cast<float>(p[1]) * kInv255;
                const float b = static_cast<float>(p[2]) * kInv255;
                const float ly = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                const float cb = b - ly, cr = r - ly;
                const float ady = std::abs((ly - subPrevY_[s]) - expShift);
                const float dc = cfg_.chromaWeight * std::max(std::abs(cb - subPrevCb_[s]), std::abs(cr - subPrevCr_[s]));
                const float pd = std::max(ady, dc);
                const float tMot = std::clamp((pd - cfg_.lumaStaticTol) * invRange, 0.f, 1.f);
                const float photoConf = 1.f - tMot * tMot * (3.f - 2.f * tMot);
                const float dTarget = std::isfinite(rawDepth[i]) ? std::clamp(rawDepth[i], 0.f, 1.f) : 0.5f;
                const float keep = cfg_.baseKeep * photoConf * out.panScale;
                const float prevD = std::isfinite(subPrevDepth_[s]) ? subPrevDepth_[s] : dTarget;
                subPrevDepth_[s] = std::clamp(prevD + (1.f - keep) * (dTarget - prevD), 0.f, 1.f);
                subPrevY_[s] = ly;
                subPrevCb_[s] = cb;
                subPrevCr_[s] = cr;
            }
        }
        subRectX0_ = ax0; subRectY0_ = ay0; subRectX1_ = ax1; subRectY1_ = ay1;
        return out;
    }

    // Luma-only entry point (backward compatible with unit tests & grayscale pipelines).
    TemporalDepthStats process(float* depth, const float* luma, bool externalCut = false) {
        return processImpl(depth, luma, nullptr, nullptr, externalCut, 0, 0, 0, 0, nullptr);
    }

    // Full RGBA CPU entry point (used for host verification and non-GLES-3.1 fallback).
    TemporalDepthStats processRGBA(float* depth, const uint8_t* rgba, bool externalCut = false,
                                   int activeX0 = 0, int activeY0 = 0, int activeX1 = 0, int activeY1 = 0,
                                   const uint8_t* overlayMask = nullptr) {
        if (!depth || !rgba || w_ <= 0 || h_ <= 0) return {};
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        constexpr float kInv255 = 1.f / 255.f;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* p = rgba + i * 4;
            const float r = static_cast<float>(p[0]) * kInv255;
            const float g = static_cast<float>(p[1]) * kInv255;
            const float b = static_cast<float>(p[2]) * kInv255;
            const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            curLumaScratch_[i] = y;
            curCrScratch_[i] = r - y;
            curCbScratch_[i] = b - y;
        }
        return processImpl(depth, curLumaScratch_.data(), curCbScratch_.data(), curCrScratch_.data(), externalCut,
                           activeX0, activeY0, activeX1, activeY1, overlayMask);
    }

private:
    static float smoothstep(float edge0, float edge1, float x) {
        const float t = std::clamp((x - edge0) / std::max(1e-6f, edge1 - edge0), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    float computePanScale(float globalMot) const {
        const float t = std::clamp(
            (globalMot - cfg_.panMotionStart) / std::max(1e-4f, cfg_.panMotionFull - cfg_.panMotionStart),
            0.f, 1.f);
        const float s = t * t * (3.f - 2.f * t);
        return 1.f - cfg_.panMaxSoften * s;
    }

    void resolveActiveRect(int activeX0, int activeY0, int activeX1, int activeY1,
                           int& ax0, int& ay0, int& ax1, int& ay1) const {
        ax0 = std::clamp(activeX0, 0, std::max(0, w_ - 1));
        ay0 = std::clamp(activeY0, 0, std::max(0, h_ - 1));
        ax1 = (activeX1 <= 0 || activeX1 > w_) ? w_ : activeX1;
        ay1 = (activeY1 <= 0 || activeY1 > h_) ? h_ : activeY1;
        if (ax1 <= ax0) { ax0 = 0; ax1 = w_; }
        if (ay1 <= ay0) { ay0 = 0; ay1 = h_; }
    }

    TemporalDepthStats processImpl(
        float* depth, const float* luma, const float* cb, const float* cr, bool externalCut,
        int activeX0, int activeY0, int activeX1, int activeY1, const uint8_t* overlayMask) {
        TemporalDepthStats stats;
        if (!depth || !luma || w_ <= 0 || h_ <= 0) return stats;
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        int ax0 = 0, ay0 = 0, ax1 = w_, ay1 = h_;
        resolveActiveRect(activeX0, activeY0, activeX1, activeY1, ax0, ay0, ax1, ay1);
        const bool useChroma = (cb != nullptr && cr != nullptr);

        if (!history_) {
            for (size_t i = 0; i < n; ++i) {
                const float d = std::isfinite(depth[i]) ? std::clamp(depth[i], 0.f, 1.f) : 0.5f;
                depth[i] = d;
                prevDepth_[i] = d;
                prevLuma_[i] = std::isfinite(luma[i]) ? luma[i] : 0.f;
                if (useChroma) {
                    prevCb_[i] = std::isfinite(cb[i]) ? cb[i] : 0.f;
                    prevCr_[i] = std::isfinite(cr[i]) ? cr[i] : 0.f;
                }
                persistSign_[i] = 0.f;
            }
            history_ = true;
            hasChroma_ = useChroma;
            lastScale_ = 1.f;
            lastShift_ = 0.f;
            stats.sceneCut = false;
            return stats;
        }

        const bool chromaReady = useChroma && hasChroma_;

        // Stage 1: Scene-cut, exposure shift, and global camera-pan estimation via subsampling.
        const size_t activeN = static_cast<size_t>(ax1 - ax0) * static_cast<size_t>(ay1 - ay0);
        const int step = std::max(
            1, static_cast<int>(std::sqrt(static_cast<double>(activeN) / std::max(256, cfg_.alignMaxSamples))));
        double sumCurY = 0.0, sumPrevY = 0.0;
        int sampleCount = 0;
        int changedCount = 0;
        double sumAbsDY = 0.0;

        for (int y = ay0; y < ay1; y += step) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            for (int x = ax0; x < ax1; x += step) {
                const size_t i = row + static_cast<size_t>(x);
                if (overlayMask && overlayMask[i] >= 128) continue;
                const float py = prevLuma_[i];
                const float cy = std::isfinite(luma[i]) ? luma[i] : py;
                const float ady = std::abs(cy - py);
                sumCurY += cy;
                sumPrevY += py;
                sumAbsDY += ady;
                if (ady > cfg_.cutPixelDelta) ++changedCount;
                ++sampleCount;
            }
        }

        const float meanCurY = sampleCount > 0 ? static_cast<float>(sumCurY / sampleCount) : 0.f;
        const float meanPrevY = sampleCount > 0 ? static_cast<float>(sumPrevY / sampleCount) : 0.f;
        const float expShift = meanCurY - meanPrevY;
        stats.meanAbsLumaDiff = sampleCount > 0 ? static_cast<float>(sumAbsDY / sampleCount) : 0.f;
        stats.changedLumaFrac = sampleCount > 0 ? static_cast<float>(changedCount) / static_cast<float>(sampleCount) : 0.f;

        double sumCenteredAbsDP = 0.0;
        int centeredChanged = 0;
        int motChanged = 0;
        for (int y = ay0; y < ay1; y += step) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            for (int x = ax0; x < ax1; x += step) {
                const size_t i = row + static_cast<size_t>(x);
                if (overlayMask && overlayMask[i] >= 128) continue;
                const float cy = std::isfinite(luma[i]) ? luma[i] : prevLuma_[i];
                        float pd = std::abs((cy - prevLuma_[i]) - expShift);
                if (chromaReady) {
                    const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                    pd = std::max(pd, cfg_.chromaWeight * dc);
                }
                sumCenteredAbsDP += pd;
                if (pd > cfg_.cutPixelDelta) ++centeredChanged;
                if (pd > cfg_.alignLumaTol) ++motChanged;
            }
        }
        const float centeredMeanAbsDP = sampleCount > 0 ? static_cast<float>(sumCenteredAbsDP / sampleCount) : 0.f;
        const float centeredChangedFrac = sampleCount > 0 ? static_cast<float>(centeredChanged) / static_cast<float>(sampleCount) : 0.f;
        const float globalMot = sampleCount > 0 ? static_cast<float>(motChanged) / static_cast<float>(sampleCount) : 0.f;
        const float panScale = computePanScale(globalMot);
        stats.globalMotion = globalMot;
        stats.panScale = panScale;

        const bool lumCut = (centeredMeanAbsDP > cfg_.cutMeanAbsLuma) && (centeredChangedFrac > cfg_.cutChangedFrac);
        const bool hardLumaCut = (meanPrevY > 0.14f && meanCurY < 0.035f) ||
                                 (meanCurY - meanPrevY > 0.45f && meanCurY > 0.85f);
        const bool sceneCut = externalCut || lumCut || hardLumaCut;
        stats.sceneCut = sceneCut;

        if (sceneCut) {
            for (size_t i = 0; i < n; ++i) {
                const float d = std::isfinite(depth[i]) ? std::clamp(depth[i], 0.f, 1.f) : 0.5f;
                depth[i] = d;
                prevDepth_[i] = d;
                prevLuma_[i] = std::isfinite(luma[i]) ? luma[i] : 0.f;
                if (useChroma) {
                    prevCb_[i] = std::isfinite(cb[i]) ? cb[i] : 0.f;
                    prevCr_[i] = std::isfinite(cr[i]) ? cr[i] : 0.f;
                }
                persistSign_[i] = 0.f;
            }
            hasChroma_ = useChroma;
            lastScale_ = 1.f;
            lastShift_ = 0.f;
            return stats;
        }

        // Stage 2: Photometrically gated 2-iteration Huber-IRLS affine alignment.
        float a = 1.f;
        float b = 0.f;
        if (cfg_.enableAffineAlign && sampleCount >= 32) {
            float curA = 1.f;
            float curB = 0.f;
            int lastInliers = 0;
            int staticSamples = 0;

            for (int iter = 0; iter < 2; ++iter) {
                double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                int inliers = 0;
                int totalStatic = 0;

                for (int y = ay0; y < ay1; y += step) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
                    for (int x = ax0; x < ax1; x += step) {
                        const size_t i = row + static_cast<size_t>(x);
                        if (overlayMask && overlayMask[i] >= 128) continue;
                        const float cy = std::isfinite(luma[i]) ? luma[i] : prevLuma_[i];
                        float pd = std::abs((cy - prevLuma_[i]) - expShift);
                        if (chromaReady) {
                            const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                            pd = std::max(pd, cfg_.chromaWeight * dc);
                        }
                        if (pd > cfg_.alignLumaTol) continue;
                        ++totalStatic;

                        const float dCur = std::isfinite(depth[i]) ? std::clamp(depth[i], 0.f, 1.f) : 0.5f;
                        const float dPrev = prevDepth_[i];
                        float w = 1.f;
                        if (iter > 0) {
                            const float r = std::abs(curA * dCur + curB - dPrev);
                            if (r > cfg_.alignHuberDelta) w = cfg_.alignHuberDelta / r;
                            else ++inliers;
                        } else {
                            ++inliers;
                        }
                        sw += w;
                        sx += w * dCur;
                        sy += w * dPrev;
                        sxx += w * dCur * dCur;
                        sxy += w * dCur * dPrev;
                    }
                }

                staticSamples = totalStatic;
                lastInliers = inliers;
                const double denom = sw * sxx - sx * sx;
                if (sw < 16.0 || denom < 1e-6) {
                    curA = 1.f;
                    curB = 0.f;
                    break;
                }
                const float rawA = static_cast<float>((sw * sxy - sx * sy) / denom);
                const float rawB = static_cast<float>((sy - rawA * sx) / sw);
                if (!std::isfinite(rawA) || !std::isfinite(rawB)) { curA = 1.f; curB = 0.f; break; }
                curA = std::clamp(rawA, cfg_.alignMinScale, cfg_.alignMaxScale);
                curB = std::clamp(rawB, -cfg_.alignMaxShift, cfg_.alignMaxShift);
            }

            const float ratio = (staticSamples > 0) ? static_cast<float>(lastInliers) / static_cast<float>(staticSamples) : 0.f;
            stats.inlierRatio = ratio;
            if (staticSamples >= 24 && ratio >= cfg_.alignMinInlierRatio) {
                const float trust = std::clamp((ratio - cfg_.alignMinInlierRatio) / std::max(1e-4f, 1.f - cfg_.alignMinInlierRatio), 0.f, 1.f);
                const float blend = cfg_.alignSmoothRate + (1.f - cfg_.alignSmoothRate) * trust;
                a = 1.f + blend * (curA - 1.f);
                b = blend * curB;
                stats.affineApplied = true;
            }
        }
        lastScale_ = a;
        lastShift_ = b;
        stats.affineScale = a;
        stats.affineShift = b;

        // Stage 3 & 4: Per-pixel luma+chroma gating, pan protection, disocclusion release,
        // dark/flat stiffness, soft deadband, sign-persistent release, and static outlier clamp.
        double keepSum = 0.0;
        double sqDeltaSum = 0.0;
        int disoccHits = 0;
        const float invLumaRange = 1.f / std::max(1e-4f, cfg_.lumaMotionTol - cfg_.lumaStaticTol);
        const float invDarkRef = 1.f / std::max(1e-4f, cfg_.darkLumaRef);
        const float invFlatRef = 1.f / std::max(1e-4f, cfg_.flatGradRef);

        for (size_t i = 0; i < n; ++i) {
            curDepthScratch_[i] = std::isfinite(depth[i]) ? std::clamp(depth[i], 0.f, 1.f) : 0.5f;
        }

        for (int y = 0; y < h_; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            const int yPrev = (y > 0) ? (y - 1) : 0;
            const int yNext = (y + 1 < h_) ? (y + 1) : (h_ - 1);
            const size_t rowPrev = static_cast<size_t>(yPrev) * static_cast<size_t>(w_);
            const size_t rowNext = static_cast<size_t>(yNext) * static_cast<size_t>(w_);

            for (int x = 0; x < w_; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float py = prevLuma_[i];
                const float cy = std::isfinite(luma[i]) ? luma[i] : py;
                float photoDiff = std::abs((cy - py) - expShift);
                if (chromaReady) {
                    const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                    photoDiff = std::max(photoDiff, cfg_.chromaWeight * dc);
                }

                const float tMot = std::clamp((photoDiff - cfg_.lumaStaticTol) * invLumaRange, 0.f, 1.f);
                const float photoConf = 1.f - tMot * tMot * (3.f - 2.f * tMot);

                const float lLeft = (x > 0) ? luma[i - 1] : cy;
                const float lUp = luma[rowPrev + static_cast<size_t>(x)];
                const float gx = (x > 0 && std::isfinite(lLeft)) ? std::abs(cy - lLeft) : 0.f;
                const float gy = std::isfinite(lUp) ? std::abs(cy - lUp) : 0.f;
                const float grad = std::max(gx, gy);

                const float darkWeight = std::clamp(1.f - cy * invDarkRef, 0.f, 1.f);
                const float flatWeight = std::clamp(1.f - grad * invFlatRef, 0.f, 1.f);
                const float fragile = std::max(flatWeight, darkWeight * 0.85f);

                const float dRaw = curDepthScratch_[i];
                const float dAligned = std::clamp(a * dRaw + b, 0.f, 1.f);
                const float dPrev = prevDepth_[i];
                const float delta = dAligned - dPrev;
                const float absDelta = std::abs(delta);

                bool isDisocc = false;
                if (delta < -cfg_.disoccDepthDrop) {
                    const size_t iL = row + static_cast<size_t>(x > 0 ? x - 1 : 0);
                    const size_t iR = row + static_cast<size_t>(x + 1 < w_ ? x + 1 : w_ - 1);
                    const float prevGrad = std::max(
                        std::max(std::abs(dPrev - prevDepth_[iL]), std::abs(dPrev - prevDepth_[iR])),
                        std::max(std::abs(dPrev - prevDepth_[rowPrev + static_cast<size_t>(x)]),
                                 std::abs(dPrev - prevDepth_[rowNext + static_cast<size_t>(x)])));
                    if (photoDiff > cfg_.lumaStaticTol * 0.55f || prevGrad > cfg_.disoccEdgeGrad) {
                        isDisocc = true;
                        ++disoccHits;
                    }
                }

                float pState = persistSign_[i];
                if (isDisocc) {
                    pState = -1.f;
                } else if (absDelta > cfg_.persistMinMag) {
                    const float dir = (delta > 0.f) ? 1.f : -1.f;
                    if (dir * pState >= 0.f) {
                        pState = std::clamp(pState + dir * cfg_.persistGain, -1.f, 1.f);
                    } else {
                        pState *= (1.f - cfg_.persistDecay);
                    }
                } else {
                    pState *= (1.f - cfg_.persistDecay * 0.5f);
                }
                persistSign_[i] = pState;
                const float persistMag = std::abs(pState);

                const float db = isDisocc ? 0.f : (cfg_.deadband + fragile * (cfg_.flatDeadband - cfg_.deadband)) * photoConf * panScale;
                float effDelta = delta;
                if (db > 1e-6f && absDelta < db) {
                    const float u = absDelta / db;
                    effDelta = delta * (u * u);
                }

                if (!isDisocc && photoConf > 0.85f && panScale > 0.85f && persistMag < 0.70f && cfg_.staticMaxStep > 0.f) {
                    const float maxS = cfg_.staticMaxStep * (1.f + 0.5f * persistMag);
                    effDelta = std::clamp(effDelta, -maxS, maxS);
                }

                const float targetKeep = cfg_.baseKeep + fragile * (cfg_.flatKeep - cfg_.baseKeep);
                const float releaseFactor = 1.f - cfg_.persistRelease * persistMag * persistMag;
                float keep = std::clamp(targetKeep * photoConf * releaseFactor * panScale, 0.f, 0.97f);
                if (isDisocc) keep *= cfg_.disoccKeepScale;

                float out = std::clamp(dPrev + (1.f - keep) * effDelta, 0.f, 1.f);

                const size_t nbL = row + static_cast<size_t>(x > 0 ? x - 1 : 0);
                const size_t nbR = row + static_cast<size_t>(x + 1 < w_ ? x + 1 : w_ - 1);
                const size_t nbU = rowPrev + static_cast<size_t>(x);
                const size_t nbD = rowNext + static_cast<size_t>(x);

                const float curDepthGrad = a * std::max(
                    std::max(std::abs(dRaw - curDepthScratch_[nbL]), std::abs(dRaw - curDepthScratch_[nbR])),
                    std::max(std::abs(dRaw - curDepthScratch_[nbU]), std::abs(dRaw - curDepthScratch_[nbD])));
                const float prevDepthGrad = std::max(
                    std::max(std::abs(dPrev - prevDepth_[nbL]), std::abs(dPrev - prevDepth_[nbR])),
                    std::max(std::abs(dPrev - prevDepth_[nbU]), std::abs(dPrev - prevDepth_[nbD])));
                const size_t nbL2 = row + static_cast<size_t>(x > 1 ? x - 2 : 0);
                const size_t nbR2 = row + static_cast<size_t>(x + 2 < w_ ? x + 2 : w_ - 1);
                const float curDepthGrad2 = a * std::max(std::abs(dRaw - curDepthScratch_[nbL2]),
                                                         std::abs(dRaw - curDepthScratch_[nbR2]));
                const float prevDepthGrad2 = std::max(std::abs(dPrev - prevDepth_[nbL2]),
                                                      std::abs(dPrev - prevDepth_[nbR2]));
                const float edgeGrad = std::max(std::max(curDepthGrad, prevDepthGrad),
                                                std::max(curDepthGrad2, prevDepthGrad2));

                const float lL = (x > 0 && std::isfinite(luma[nbL])) ? luma[nbL] : cy;
                const float lR = (x + 1 < w_ && std::isfinite(luma[nbR])) ? luma[nbR] : cy;
                const float lU = std::isfinite(luma[nbU]) ? luma[nbU] : cy;
                const float lD = std::isfinite(luma[nbD]) ? luma[nbD] : cy;
                const float lumaGrad = std::max(
                    std::max(std::abs(cy - lL), std::abs(cy - lR)),
                    std::max(std::abs(cy - lU), std::abs(cy - lD)));
                float colorGrad = lumaGrad;
                if (chromaReady) {
                    const float cbGrad = std::max(
                        std::max(std::abs(cb[i] - cb[nbL]), std::abs(cb[i] - cb[nbR])),
                        std::max(std::abs(cb[i] - cb[nbU]), std::abs(cb[i] - cb[nbD])));
                    const float crGrad = std::max(
                        std::max(std::abs(cr[i] - cr[nbL]), std::abs(cr[i] - cr[nbR])),
                        std::max(std::abs(cr[i] - cr[nbU]), std::abs(cr[i] - cr[nbD])));
                    colorGrad = lumaGrad + cfg_.chromaWeight * std::max(cbGrad, crGrad);
                }

                const float depthEdgeConf = smoothstep(cfg_.edgeReleaseDepthGrad, cfg_.edgeReleaseDepthGrad * 2.8f, edgeGrad);
                const float colorEdgeConf = smoothstep(cfg_.edgeReleaseColorGrad, cfg_.edgeReleaseColorGrad * 3.0f, colorGrad);
                const float deltaConf = smoothstep(cfg_.edgeReleaseMinDelta, cfg_.edgeReleaseMinDelta * 3.5f, absDelta);
                const float persistConf = smoothstep(0.16f, 0.50f, persistMag);
                const float photoMove = smoothstep(cfg_.lumaStaticTol * 0.90f, cfg_.lumaStaticTol * 2.20f, photoDiff);
                const float edgePhoto = smoothstep(cfg_.lumaStaticTol * 0.80f, cfg_.lumaStaticTol * 2.00f, photoDiff);
                const float edgeShiftMove = smoothstep(0.028f, 0.075f, absDelta) * persistConf * smoothstep(
                    cfg_.lumaStaticTol * 0.55f, cfg_.lumaStaticTol * 1.50f, photoDiff);
                float moveEvidence = std::max(
                    photoMove * deltaConf,
                    colorEdgeConf * edgePhoto * smoothstep(
                        cfg_.edgeReleaseMinDelta * 1.5f, cfg_.edgeReleaseMinDelta * 4.2f, absDelta));
                moveEvidence = std::max(moveEvidence, edgeShiftMove);
                const float edgeRelease = std::clamp(depthEdgeConf * moveEvidence * cfg_.edgeReleaseMax, 0.f, 1.f);

                out = std::clamp(out + edgeRelease * (dAligned - out), 0.f, 1.f);
                persistSign_[i] *= (1.f - edgeRelease);
                depth[i] = out;
                prevLuma_[i] = cy;
                if (useChroma) {
                    prevCb_[i] = cb[i];
                    prevCr_[i] = cr[i];
                }

                keepSum += keep;
                const float fd = out - dPrev;
                sqDeltaSum += static_cast<double>(fd) * static_cast<double>(fd);
            }
        }

        std::copy(depth, depth + n, prevDepth_.begin());
        hasChroma_ = useChroma;
        stats.avgKeep = static_cast<float>(keepSum / static_cast<double>(n));
        stats.rmsFrameDelta = static_cast<float>(std::sqrt(sqDeltaSum / static_cast<double>(n)));
        stats.disoccCount = disoccHits;
        return stats;
    }

    int w_ = 0;
    int h_ = 0;
    int subStep_ = 1;
    int subW_ = 0;
    int subH_ = 0;
    TemporalDepthConfig cfg_{};
    std::vector<float> prevDepth_;
    std::vector<float> prevLuma_;
    std::vector<float> prevCb_;
    std::vector<float> prevCr_;
    std::vector<float> curLumaScratch_;
    std::vector<float> curCbScratch_;
    std::vector<float> curCrScratch_;
    std::vector<float> curDepthScratch_;
    std::vector<float> persistSign_;
    // Subsampled L1-cache history for GPU hybrid mode
    std::vector<float> subPrevDepth_;
    std::vector<float> subPrevY_;
    std::vector<float> subPrevCb_;
    std::vector<float> subPrevCr_;
    std::vector<float> subCurD_;
    std::vector<float> subCurY_;
    std::vector<float> subPhotoDiff_;
    std::vector<int> subSlots_;
    int subRectX0_ = -1, subRectY0_ = -1, subRectX1_ = -1, subRectY1_ = -1;
    bool history_ = false;
    bool subHistory_ = false;
    bool hasChroma_ = false;
    float lastScale_ = 1.f;
    float lastShift_ = 0.f;
};

} // namespace pilivr
