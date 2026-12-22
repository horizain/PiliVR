#include "temporal_depth.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float computeFlicker(const std::vector<std::vector<float>>& seq) {
    double sum = 0.0;
    size_t count = 0;
    for (size_t t = 1; t < seq.size(); ++t) {
        for (size_t i = 0; i < seq[t].size(); ++i) {
            sum += std::abs(seq[t][i] - seq[t - 1][i]);
            ++count;
        }
    }
    return count > 0 ? static_cast<float>(sum / static_cast<double>(count)) : 0.f;
}

float maxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

std::vector<std::vector<float>> runLegacyBlend(
    const std::vector<std::vector<float>>& depths,
    const std::vector<std::vector<float>>& lumas) {
    const size_t n = depths[0].size();
    std::vector<float> smooth = depths[0];
    std::vector<float> lastLuma = lumas[0];
    std::vector<std::vector<float>> out;
    out.push_back(smooth);
    for (size_t t = 1; t < depths.size(); ++t) {
        for (size_t i = 0; i < n; ++i) {
            float d = depths[t][i];
            const float ly = lumas[t][i];
            const float prev = smooth[i];
            const float keep = 0.78f * std::max(0.f, 1.f - 7.5f * std::abs(ly - lastLuma[i])) *
                               std::max(0.f, 1.f - 6.f * std::abs(d - prev));
            d += keep * (prev - d);
            smooth[i] = d;
            lastLuma[i] = ly;
        }
        out.push_back(smooth);
    }
    return out;
}

} // namespace

int main() { std::setvbuf(stdout, nullptr, _IONBF, 0);
    // 1. Static dark-scene W8A8/ViT flicker + spikes vs legacy EMA.
    {
        const int W = 128, H = 72, T = 40;
        const size_t N = static_cast<size_t>(W * H);
        std::mt19937 rng(42);
        std::normal_distribution<float> jitter(0.f, 0.032f);
        std::uniform_real_distribution<float> prob(0.f, 1.f);
        std::uniform_real_distribution<float> spike(-0.18f, 0.18f);

        std::vector<float> baseDepth(N);
        std::vector<float> baseLuma(N, 0.14f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                baseDepth[static_cast<size_t>(y * W + x)] = 0.25f + 0.50f * (static_cast<float>(x) / W);
            }
        }

        std::vector<std::vector<float>> depths(T, baseDepth);
        std::vector<std::vector<float>> lumas(T, baseLuma);
        for (int t = 1; t < T; ++t) {
            for (size_t i = 0; i < N; ++i) {
                float noise = jitter(rng);
                if (prob(rng) < 0.04f) noise += spike(rng);
                depths[t][i] = std::clamp(baseDepth[i] + noise, 0.f, 1.f);
                lumas[t][i] = std::clamp(baseLuma[i] + 0.002f * std::sin(t + static_cast<float>(i)), 0.f, 1.f);
            }
        }

        const float rawFlicker = computeFlicker(depths);
        const auto legacyOut = runLegacyBlend(depths, lumas);
        const float legacyFlicker = computeFlicker(legacyOut);

        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        std::vector<std::vector<float>> newOut;
        for (int t = 0; t < T; ++t) {
            std::vector<float> d = depths[t];
            stab.process(d.data(), lumas[t].data(), false);
            newOut.push_back(std::move(d));
        }
        const float newFlicker = computeFlicker(newOut);
        const float reductionVsRaw = 100.f * (1.f - newFlicker / rawFlicker);
        const float reductionVsLegacy = 100.f * (1.f - newFlicker / legacyFlicker);

        std::printf("[Test 1] Dark W8A8/ViT flicker: raw=%.5f legacy=%.5f new=%.5f (vs raw -%.1f%%, vs legacy -%.1f%%)\n",
                    rawFlicker, legacyFlicker, newFlicker, reductionVsRaw, reductionVsLegacy);
        assert(newFlicker < legacyFlicker * 0.25f);
        assert(reductionVsRaw > 90.f);
    }

    // 2. Global affine scale/shift breathing lock (DA2 Small ViT mode).
    {
        const int W = 96, H = 54, T = 30;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> gt(N), luma(N);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                gt[i] = 0.20f + 0.60f * (static_cast<float>(x) / W);
                luma[i] = 0.30f + 0.40f * (static_cast<float>(y) / H);
            }
        }
        std::vector<std::vector<float>> depths(T, gt), lumas(T, luma);
        for (int t = 1; t < T; ++t) {
            const float s = (t % 2 == 0) ? 0.88f : 1.14f;
            const float b = (t % 2 == 0) ? 0.06f : -0.07f;
            for (size_t i = 0; i < N; ++i) {
                depths[t][i] = std::clamp(gt[i] * s + b, 0.f, 1.f);
            }
        }

        const float rawFlicker = computeFlicker(depths);
        const float legacyFlicker = computeFlicker(runLegacyBlend(depths, lumas));
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        std::vector<std::vector<float>> newOut;
        for (int t = 0; t < T; ++t) {
            std::vector<float> d = depths[t];
            stab.process(d.data(), lumas[t].data(), false);
            newOut.push_back(std::move(d));
        }
        const float newFlicker = computeFlicker(newOut);
        std::printf("[Test 2] Affine breathing lock: raw=%.5f legacy=%.5f new=%.5f (vs legacy -%.1f%%)\n",
                    rawFlicker, legacyFlicker, newFlicker, 100.f * (1.f - newFlicker / legacyFlicker));
        assert(newFlicker < 0.002f);
    }

    // 3. Fast-motion / luma release (zero ghosting).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N, 0.2f), y0(N, 0.4f);
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.process(d0.data(), y0.data(), false);

        std::vector<float> d1(N, 0.2f), y1(N, 0.4f);
        for (int y = 10; y < 26; ++y) {
            for (int x = 20; x < 44; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                d1[i] = 0.85f;
                y1[i] = 0.80f;
            }
        }
        stab.process(d1.data(), y1.data(), false);
        const float fgCenter = d1[static_cast<size_t>(18 * W + 32)];
        std::printf("[Test 3] Fast-motion release: target=0.850 actual=%.4f\n", fgCenter);
        assert(std::abs(fgCenter - 0.85f) < 0.005f);
    }

    // 4. Isoluminant persistent-change convergence (zero permanent lag).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N, 0.3f), y0(N, 0.5f);
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forZipW8A16());
        stab.process(d0.data(), y0.data(), false);

        std::vector<float> target(N, 0.3f);
        for (int y = 10; y < 26; ++y) {
            for (int x = 20; x < 44; ++x) {
                target[static_cast<size_t>(y * W + x)] = 0.65f;
            }
        }
        float center = 0.3f;
        for (int t = 0; t < 18; ++t) {
            std::vector<float> d = target;
            stab.process(d.data(), y0.data(), false);
            center = d[static_cast<size_t>(18 * W + 32)];
        }
        std::printf("[Test 4] Isoluminant convergence (18f): target=0.650 actual=%.4f\n", center);
        assert(center > 0.58f);
    }

    // 5. Scene-cut detection & clean reset.
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N, 0.2f), y0(N, 0.1f);
        for (size_t i = 0; i < N; ++i) {
            y0[i] = (i % 2 == 0) ? 0.1f : 0.8f;
        }
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.process(d0.data(), y0.data(), false);

        std::vector<float> d1(N, 0.75f), y1(N, 0.1f);
        for (size_t i = 0; i < N; ++i) {
            y1[i] = (i % 2 == 0) ? 0.85f : 0.05f;
        }
        const auto st = stab.process(d1.data(), y1.data(), false);
        std::printf("[Test 5] Scene-cut reset: cut=%d maxErr=%.6f\n", st.sceneCut ? 1 : 0, maxAbsErr(d1, std::vector<float>(N, 0.75f)));
        assert(st.sceneCut);
        assert(maxAbsErr(d1, std::vector<float>(N, 0.75f)) < 1e-5f);
    }

    // 6. Auto-exposure immunity (uniform +0.25 shift must NOT trigger scene cut).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N, 0.4f), y0(N, 0.3f);
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.process(d0.data(), y0.data(), false);

        std::vector<float> d1(N, 0.42f), y1(N, 0.55f);
        const auto st = stab.process(d1.data(), y1.data(), false);
        std::printf("[Test 6] Exposure-shift immunity: cut=%d\n", st.sceneCut ? 1 : 0);
        assert(!st.sceneCut);
    }

    // 7. Isoluminant colored object motion via processRGBA (zero chroma ghosting!).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        // Background: teal (0, 128, 128) -> Y ≈ 0.395
        // Moving foreground: red-orange (220, 62, 130) -> Y ≈ 0.394 (almost identical luma!)
        std::vector<uint8_t> rgba0(N * 4, 255), rgba1(N * 4, 255);
        std::vector<float> d0(N, 0.25f), d1(N, 0.25f);
        for (size_t i = 0; i < N; ++i) {
            rgba0[i * 4 + 0] = 0;   rgba0[i * 4 + 1] = 128; rgba0[i * 4 + 2] = 128;
            rgba1[i * 4 + 0] = 0;   rgba1[i * 4 + 1] = 128; rgba1[i * 4 + 2] = 128;
        }
        // Frame 0: foreground at x=[12..28], Frame 1: moved to x=[28..44]
        for (int y = 10; y < 26; ++y) {
            for (int x = 12; x < 28; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                rgba0[i * 4 + 0] = 220; rgba0[i * 4 + 1] = 62; rgba0[i * 4 + 2] = 130;
                d0[i] = 0.85f;
            }
            for (int x = 28; x < 44; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                rgba1[i * 4 + 0] = 220; rgba1[i * 4 + 1] = 62; rgba1[i * 4 + 2] = 130;
                d1[i] = 0.85f;
            }
        }
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.processRGBA(d0.data(), rgba0.data(), false);
        stab.processRGBA(d1.data(), rgba1.data(), false);

        const float vacatedTrail = d1[static_cast<size_t>(18 * W + 20)]; // should be 0.25 (zero ghost!)
        const float newFg = d1[static_cast<size_t>(18 * W + 36)];        // should be 0.85
        std::printf("[Test 7] Isoluminant chroma motion (1f): vacated=%.4f (target 0.25) newFg=%.4f (target 0.85)\n",
                    vacatedTrail, newFg);
        assert(std::abs(vacatedTrail - 0.25f) < 0.01f);
        assert(std::abs(newFg - 0.85f) < 0.01f);
    }

    // 8. Foreground retreat / disocclusion edge release (kills lingering ghost trail).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N, 0.20f), y0(N, 0.40f);
        for (int y = 8; y < 28; ++y) {
            for (int x = 16; x < 32; ++x) {
                d0[static_cast<size_t>(y * W + x)] = 0.82f;
                y0[static_cast<size_t>(y * W + x)] = 0.415f; // almost same luma as background!
            }
        }
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.process(d0.data(), y0.data(), false);

        // Next frame: foreground edge retreats 1px right (x=16 is uncovered background, mild dY=0.015)
        std::vector<float> d1(N, 0.20f), y1(N, 0.40f);
        for (int y = 8; y < 28; ++y) {
            for (int x = 17; x < 33; ++x) {
                d1[static_cast<size_t>(y * W + x)] = 0.82f;
                y1[static_cast<size_t>(y * W + x)] = 0.415f;
            }
        }
        const auto st = stab.process(d1.data(), y1.data(), false);
        const float uncovered = d1[static_cast<size_t>(18 * W + 16)];
        std::printf("[Test 8] Disocclusion edge release (1f): uncovered=%.4f (target 0.20, disoccHits=%d)\n",
                    uncovered, st.disoccCount);
        assert(st.disoccCount >= 18);
        assert(uncovered < 0.28f); // immediately collapsed toward background, no ghost!
    }

    // 9. Throughput benchmark @ DA2 unified tiers (322x182, 518x294, 644x364) with RGBA.
    for (auto res : {std::pair<int, int>{322, 182}, std::pair<int, int>{518, 294}, std::pair<int, int>{644, 364}}) {
        const int W = res.first, H = res.second;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d(N, 0.5f);
        std::vector<uint8_t> rgba(N * 4, 128);
        for (size_t i = 0; i < N; ++i) {
            d[i] = 0.2f + 0.6f * (static_cast<float>(i % W) / W);
            rgba[i * 4 + 0] = static_cast<uint8_t>((i * 3) & 255);
            rgba[i * 4 + 1] = static_cast<uint8_t>((i * 5) & 255);
            rgba[i * 4 + 2] = static_cast<uint8_t>((i * 7) & 255);
        }
        pilivr::TemporalDepthStabilizer stab(W, H, pilivr::TemporalDepthConfig::forViTW8A8());
        stab.processRGBA(d.data(), rgba.data(), false);
        const int iters = 60;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < iters; ++k) {
            stab.processRGBA(d.data(), rgba.data(), false);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("[Bench] DA2 %dx%d processRGBA: %.3f ms/frame (host CPU -O2)\n", W, H, ms);
    }

    std::printf("ALL 9 TEMPORAL DEPTH ANTI-FLICKER & ZERO-GHOSTING TESTS PASSED\n");
    return 0;
}
