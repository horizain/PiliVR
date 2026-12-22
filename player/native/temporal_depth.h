#pragma once

// PiliVR Temporal Depth Stabilizer v2 (Header-Only, C++17)
//
// Designed for locked 30 fps monocular 2D->3D VR video playback on PICO 4 Ultra
// (SXR2230P, Hexagon V69 HTP + Adreno 740).
//
// Root causes targeted:
//   1. Single-frame ViT depth breathing (e.g. DA2 Small W8A8 TUM flicker=0.067
//      vs ZipDepth 0.040) where global scale/shift oscillates frame-to-frame.
//   2. W8A8 activation-quantization jitter in weak-texture and dark scenes.
//   3. Moving-object depth ghosting (lingering foreground trails on isoluminant
//      colored motion or foreground-retreat disocclusion edges).
//
// Pipeline (single CPU pass after subsampled IRLS affine fit):
//   Stage 1: Mean-centered luma + chroma scene-cut & exposure-shift detection
//   Stage 2: Photometrically gated 2-iter Huber-IRLS affine alignment (a*d+b -> h_{t-1})
//   Stage 3: Luma + exposure-invariant chroma (R-Y / B-Y) photometric confidence
//            + asymmetric disocclusion release on retreating foreground silhouettes
//   Stage 4: Dark/flat stiffness boost + soft cubic deadband + sign-persistent release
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
        return c;
    }

    static TemporalDepthConfig forViTW8A8() {
        // Ghost-free anti-flicker preset tuned for DA2 Small W8A8 on HTP V69:
        // crushes dark/flat W8A8 jitter (>90%) while releasing moving silhouettes,
        // isoluminant colored objects, and disocclusions within 1-2 frames.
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
        c.staticMaxStep = 0.068f;
        c.alignHuberDelta = 0.040f;
        c.persistGain = 0.32f;
        c.persistDecay = 0.60f;
        c.persistRelease = 0.72f;
        c.persistMinMag = 0.014f;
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
    float avgKeep = 0.f;
    float rmsFrameDelta = 0.f;
    int disoccCount = 0;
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
            persistSign_.clear();
            history_ = false;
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
        persistSign_.assign(n, 0.f);
        history_ = false;
        hasChroma_ = false;
        lastScale_ = 1.f;
        lastShift_ = 0.f;
    }

    void reset() {
        history_ = false;
        hasChroma_ = false;
        lastScale_ = 1.f;
        lastShift_ = 0.f;
        std::fill(persistSign_.begin(), persistSign_.end(), 0.f);
    }

    bool hasHistory() const { return history_; }
    int width() const { return w_; }
    int height() const { return h_; }

    // Luma-only entry point (backward compatible with unit tests & grayscale pipelines).
    TemporalDepthStats process(float* depth, const float* luma, bool externalCut = false) {
        return processImpl(depth, luma, nullptr, nullptr, externalCut);
    }

    // Full RGBA entry point: extracts Rec.709 luma + exposure-invariant chroma (R-Y, B-Y)
    // so isoluminant colored moving objects release cleanly in 1 frame with zero ghosting.
    TemporalDepthStats processRGBA(float* depth, const uint8_t* rgba, bool externalCut = false) {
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
        return processImpl(depth, curLumaScratch_.data(), curCbScratch_.data(), curCrScratch_.data(), externalCut);
    }

private:
    TemporalDepthStats processImpl(
        float* depth, const float* luma, const float* cb, const float* cr, bool externalCut) {
        TemporalDepthStats stats;
        if (!depth || !luma || w_ <= 0 || h_ <= 0) return stats;
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        const bool useChroma = (cb != nullptr && cr != nullptr);

        // First frame: initialize history directly.
        if (!history_) {
            for (size_t i = 0; i < n; ++i) {
                const float d = std::clamp(depth[i], 0.f, 1.f);
                depth[i] = d;
                prevDepth_[i] = d;
                prevLuma_[i] = luma[i];
                if (useChroma) {
                    prevCb_[i] = cb[i];
                    prevCr_[i] = cr[i];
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

        // Stage 1: Scene-cut & global exposure-shift estimation via subsampling.
        const int step = std::max(
            1, static_cast<int>(std::sqrt(static_cast<double>(n) / std::max(256, cfg_.alignMaxSamples))));
        double sumCurY = 0.0, sumPrevY = 0.0;
        int sampleCount = 0;
        int changedCount = 0;
        double sumAbsDY = 0.0;

        for (int y = 0; y < h_; y += step) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            for (int x = 0; x < w_; x += step) {
                const size_t i = row + static_cast<size_t>(x);
                const float cy = luma[i];
                const float py = prevLuma_[i];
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

        // Recompute mean-centered photometric change to avoid false cuts on auto-exposure steps.
        double sumCenteredAbsDP = 0.0;
        int centeredChanged = 0;
        if (std::abs(expShift) > 0.015f || chromaReady) {
            for (int y = 0; y < h_; y += step) {
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
                for (int x = 0; x < w_; x += step) {
                    const size_t i = row + static_cast<size_t>(x);
                    float pd = std::abs((luma[i] - prevLuma_[i]) - expShift);
                    if (chromaReady) {
                        const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                        pd = std::max(pd, cfg_.chromaWeight * dc);
                    }
                    sumCenteredAbsDP += pd;
                    if (pd > cfg_.cutPixelDelta) ++centeredChanged;
                }
            }
        } else {
            sumCenteredAbsDP = sumAbsDY;
            centeredChanged = changedCount;
        }
        const float centeredMeanAbsDP = sampleCount > 0 ? static_cast<float>(sumCenteredAbsDP / sampleCount) : 0.f;
        const float centeredChangedFrac = sampleCount > 0 ? static_cast<float>(centeredChanged) / static_cast<float>(sampleCount) : 0.f;

        const bool lumCut = (centeredMeanAbsDP > cfg_.cutMeanAbsLuma) && (centeredChangedFrac > cfg_.cutChangedFrac);
        const bool sceneCut = externalCut || lumCut;
        stats.sceneCut = sceneCut;

        if (sceneCut) {
            for (size_t i = 0; i < n; ++i) {
                const float d = std::clamp(depth[i], 0.f, 1.f);
                depth[i] = d;
                prevDepth_[i] = d;
                prevLuma_[i] = luma[i];
                if (useChroma) {
                    prevCb_[i] = cb[i];
                    prevCr_[i] = cr[i];
                }
                persistSign_[i] = 0.f;
            }
            hasChroma_ = useChroma;
            lastScale_ = 1.f;
            lastShift_ = 0.f;
            return stats;
        }

        // Stage 2: Photometrically gated 2-iteration Huber-IRLS affine alignment (a * d + b -> prevDepth).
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

                for (int y = 0; y < h_; y += step) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
                    for (int x = 0; x < w_; x += step) {
                        const size_t i = row + static_cast<size_t>(x);
                        float pd = std::abs((luma[i] - prevLuma_[i]) - expShift);
                        if (chromaReady) {
                            const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                            pd = std::max(pd, cfg_.chromaWeight * dc);
                        }
                        if (pd > cfg_.alignLumaTol) continue;
                        ++totalStatic;

                        const float dCur = std::clamp(depth[i], 0.f, 1.f);
                        const float dPrev = prevDepth_[i];
                        float w = 1.f;
                        if (iter > 0) {
                            const float r = std::abs(curA * dCur + curB - dPrev);
                            if (r > cfg_.alignHuberDelta) {
                                w = cfg_.alignHuberDelta / r;
                            } else {
                                ++inliers;
                            }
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
                curA = std::clamp(rawA, cfg_.alignMinScale, cfg_.alignMaxScale);
                curB = std::clamp(rawB, -cfg_.alignMaxShift, cfg_.alignMaxShift);
            }

            const float ratio = (staticSamples > 0) ? static_cast<float>(lastInliers) / static_cast<float>(staticSamples) : 0.f;
            stats.inlierRatio = ratio;
            if (staticSamples >= 24 && ratio >= cfg_.alignMinInlierRatio) {
                const float trust = std::clamp((ratio - cfg_.alignMinInlierRatio) / (1.f - cfg_.alignMinInlierRatio), 0.f, 1.f);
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

        // Stage 3 & 4: Per-pixel luma+chroma gating, asymmetric disocclusion release,
        // dark/flat stiffness, soft deadband, sign-persistent release, and static outlier clamp.
        double keepSum = 0.0;
        double sqDeltaSum = 0.0;
        int disoccHits = 0;
        const float invLumaRange = 1.f / std::max(1e-4f, cfg_.lumaMotionTol - cfg_.lumaStaticTol);
        const float invDarkRef = 1.f / std::max(1e-4f, cfg_.darkLumaRef);
        const float invFlatRef = 1.f / std::max(1e-4f, cfg_.flatGradRef);

        for (int y = 0; y < h_; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            const int yPrev = (y > 0) ? (y - 1) : 0;
            const int yNext = (y + 1 < h_) ? (y + 1) : (h_ - 1);
            const size_t rowPrev = static_cast<size_t>(yPrev) * static_cast<size_t>(w_);
            const size_t rowNext = static_cast<size_t>(yNext) * static_cast<size_t>(w_);

            for (int x = 0; x < w_; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float cy = luma[i];
                const float py = prevLuma_[i];
                float photoDiff = std::abs((cy - py) - expShift);
                if (chromaReady) {
                    const float dc = std::max(std::abs(cb[i] - prevCb_[i]), std::abs(cr[i] - prevCr_[i]));
                    photoDiff = std::max(photoDiff, cfg_.chromaWeight * dc);
                }

                // Smoothstep photometric confidence: 1.0 when static, 0.0 on motion/disocclusion.
                const float tMot = std::clamp((photoDiff - cfg_.lumaStaticTol) * invLumaRange, 0.f, 1.f);
                const float photoConf = 1.f - tMot * tMot * (3.f - 2.f * tMot);

                // Inline local luminance gradient magnitude for weak-texture detection.
                const float gx = (x > 0) ? std::abs(cy - luma[i - 1]) : 0.f;
                const float gy = std::abs(cy - luma[rowPrev + static_cast<size_t>(x)]);
                const float grad = std::max(gx, gy);

                const float darkWeight = std::clamp(1.f - cy * invDarkRef, 0.f, 1.f);
                const float flatWeight = std::clamp(1.f - grad * invFlatRef, 0.f, 1.f);
                const float fragile = std::max(flatWeight, darkWeight * 0.85f);

                // Aligned current prediction vs stabilized history.
                const float dRaw = std::clamp(depth[i], 0.f, 1.f);
                const float dAligned = std::clamp(a * dRaw + b, 0.f, 1.f);
                const float dPrev = prevDepth_[i];
                const float delta = dAligned - dPrev;
                const float absDelta = std::abs(delta);

                // Asymmetric disocclusion detection:
                // When foreground retreats (dPrev -> much lower dAligned) AND either
                // mild photometric change occurred OR this pixel sat on a previous foreground edge,
                // release immediately so no ghostly foreground silhouette lingers in background.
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

                // Sign-persistent accumulator: cancels zero-mean oscillation while releasing on real motion.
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

                // Soft deadband: eliminates micro-quantization wobble on static pixels.
                const float db = isDisocc ? 0.f : (cfg_.deadband + fragile * (cfg_.flatDeadband - cfg_.deadband)) * photoConf;
                float effDelta = delta;
                if (db > 1e-6f && absDelta < db) {
                    const float u = absDelta / db;
                    effDelta = delta * (u * u);
                }

                // Emergency static outlier clamp: stops single-frame ViT/W8A8 spikes from popping.
                if (!isDisocc && photoConf > 0.85f && persistMag < 0.70f && cfg_.staticMaxStep > 0.f) {
                    const float maxS = cfg_.staticMaxStep * (1.f + 0.5f * persistMag);
                    effDelta = std::clamp(effDelta, -maxS, maxS);
                }

                // Compute adaptive retention factor.
                const float targetKeep = cfg_.baseKeep + fragile * (cfg_.flatKeep - cfg_.baseKeep);
                const float releaseFactor = 1.f - cfg_.persistRelease * persistMag * persistMag;
                float keep = std::clamp(targetKeep * photoConf * releaseFactor, 0.f, 0.97f);
                if (isDisocc) keep *= cfg_.disoccKeepScale;

                const float out = std::clamp(dPrev + (1.f - keep) * effDelta, 0.f, 1.f);
                depth[i] = out;
                prevDepth_[i] = out;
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

        hasChroma_ = useChroma;
        stats.avgKeep = static_cast<float>(keepSum / static_cast<double>(n));
        stats.rmsFrameDelta = static_cast<float>(std::sqrt(sqDeltaSum / static_cast<double>(n)));
        stats.disoccCount = disoccHits;
        return stats;
    }

    int w_ = 0;
    int h_ = 0;
    TemporalDepthConfig cfg_{};
    std::vector<float> prevDepth_;
    std::vector<float> prevLuma_;
    std::vector<float> prevCb_;
    std::vector<float> prevCr_;
    std::vector<float> curLumaScratch_;
    std::vector<float> curCbScratch_;
    std::vector<float> curCrScratch_;
    std::vector<float> persistSign_;
    bool history_ = false;
    bool hasChroma_ = false;
    float lastScale_ = 1.f;
    float lastShift_ = 0.f;
};

} // namespace pilivr
