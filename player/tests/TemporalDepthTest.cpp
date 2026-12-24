#include "temporal_depth.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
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

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool e7 = argc == 2 && std::strcmp(argv[1], "--e7") == 0;
    if (argc != 1 && !e7) return 2;
    const auto preset = e7 ? pilivr::TemporalDepthConfig::forDa2E7()
                           : pilivr::TemporalDepthConfig::forViTW8A8();
    std::printf("DA2 filter: %s\n", e7 ? "E7" : "original");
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

        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, e7 ? preset : pilivr::TemporalDepthConfig::forZipW8A16());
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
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

    // 9. Fast horizontal Camera Pan protection (softens panScale, avoids full-screen smear).
    {
        const int W = 96, H = 54;
        const size_t N = static_cast<size_t>(W * H);
        auto renderPanFrame = [&](int shiftX, std::vector<float>& d, std::vector<uint8_t>& rgba) {
            d.assign(N, 0.25f);
            rgba.assign(N * 4, 255);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const int wx = (x + shiftX + W * 4) % W;
                    const size_t i = static_cast<size_t>(y * W + x);
                    // Vertical stripes with moderate contrast so pan moves ~55% of pixels
                    // without triggering a hard scene cut (sceneCutFrac=0.58).
                    const bool pillar = ((wx / 8) % 2 == 0) && (x < (W * 9) / 10);
                    const uint8_t v = pillar ? 155 : 115;
                    rgba[i * 4 + 0] = v;
                    rgba[i * 4 + 1] = v;
                    rgba[i * 4 + 2] = v;
                    d[i] = pillar ? 0.78f : 0.28f;
                }
            }
        };
        std::vector<float> d0, d1;
        std::vector<uint8_t> rgba0, rgba1;
        renderPanFrame(0, d0, rgba0);
        renderPanFrame(4, d1, rgba1); // 4px horizontal pan shifts pillar edges across ~50% of frame

        pilivr::TemporalDepthStabilizer stab(W, H, preset);
        stab.processRGBA(d0.data(), rgba0.data(), false);
        const auto st = stab.processRGBA(d1.data(), rgba1.data(), false);

        // Also check estimateParamsRGBA panScale on the same pan transition.
        pilivr::TemporalDepthStabilizer stabGpu(W, H, preset);
        std::vector<float> g0, g1;
        std::vector<uint8_t> gr0, gr1;
        renderPanFrame(0, g0, gr0);
        renderPanFrame(4, g1, gr1);
        stabGpu.estimateParamsRGBA(g0.data(), gr0.data(), false);
        const auto params = stabGpu.estimateParamsRGBA(g1.data(), gr1.data(), false);

        std::printf("[Test 9] Camera Pan protection: cut=%d globalMotion=%.3f panScale=%.3f (st.panScale=%.3f)\n",
                    params.sceneCut ? 1 : 0, params.globalMotion, params.panScale, st.panScale);
        assert(!params.sceneCut);
        assert(params.globalMotion > 0.35f);
        assert(params.panScale < 0.85f);
        assert(st.panScale < 0.85f);
    }

    // 10. Dark Fade-out / Fade-in immunity (gradual uniform ramp must NOT trigger false scene cut).
    {
        const int W = 64, H = 36;
        const size_t N = static_cast<size_t>(W * H);
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
        std::vector<float> baseD(N);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                baseD[static_cast<size_t>(y * W + x)] = 0.25f + 0.50f * (static_cast<float>(x) / W);
            }
        }
        int falseCuts = 0;
        // Fade out from 0.65 -> 0.15, then fade back in 0.15 -> 0.65
        for (int step = 0; step < 20; ++step) {
            const float luma = (step <= 10) ? (0.65f - 0.05f * step) : (0.15f + 0.05f * (step - 10));
            const uint8_t v = static_cast<uint8_t>(std::clamp(luma * 255.f, 0.f, 255.f));
            std::vector<uint8_t> rgba(N * 4, 255);
            for (size_t i = 0; i < N; ++i) {
                rgba[i * 4 + 0] = v;
                rgba[i * 4 + 1] = v;
                rgba[i * 4 + 2] = v;
            }
            std::vector<float> d = baseD;
            const auto st = stab.processRGBA(d.data(), rgba.data(), false);
            if (step > 0 && st.sceneCut) ++falseCuts;
        }
        std::printf("[Test 10] Dark Fade-out/Fade-in immunity (20f): falseCuts=%d\n", falseCuts);
        assert(falseCuts == 0);
    }

    // 11. Hybrid GPU path estimateParamsRGBA() affine recovery + cut parity.
    {
        const int W = 128, H = 72;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> d0(N), d1(N);
        std::vector<uint8_t> rgba(N * 4, 255);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                d0[i] = 0.20f + 0.60f * (static_cast<float>(x) / W);
                // Simulate DA2 breathing: d1 = (d0 - 0.05) / 1.10 -> inverse affine should recover a≈1.10, b≈0.05
                d1[i] = std::clamp((d0[i] - 0.05f) / 1.10f, 0.f, 1.f);
                const uint8_t v = static_cast<uint8_t>(60 + (y * 150) / H);
                rgba[i * 4 + 0] = v;
                rgba[i * 4 + 1] = v;
                rgba[i * 4 + 2] = v;
            }
        }
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
        const auto p0 = stab.estimateParamsRGBA(d0.data(), rgba.data(), false);
        assert(p0.enabled && p0.reset);
        const auto p1 = stab.estimateParamsRGBA(d1.data(), rgba.data(), false);
        std::printf("[Test 11] estimateParamsRGBA affine recovery: a=%.4f (target 1.100) b=%.4f (target 0.050) applied=%d cut=%d\n",
                    p1.affineScale, p1.affineShift, p1.affineApplied ? 1 : 0, p1.sceneCut ? 1 : 0);
        assert(p1.enabled && !p1.reset && !p1.sceneCut);
        assert(p1.affineApplied);
        assert(std::abs(p1.affineScale - 1.10f) < 0.03f);
        assert(std::abs(p1.affineShift - 0.05f) < 0.03f);
    }

    // Repeated identical RGB with a sustained depth step must still converge.
    // A seek must discard both full-resolution and subsampled history.
    {
        constexpr int W = 96, H = 54, N = W * H;
        pilivr::TemporalDepthStabilizer cpu(W, H, preset), gpu(W, H, preset);
        std::vector<uint8_t> rgba(N * 4, 110);
        std::vector<float> d(N), source(N);
        for (int i = 0; i < N; ++i) source[i] = 0.2f + 0.5f * (i % W) / W;
        for (int t = 0; t <= 24; ++t) {
            d = source;
            if (t > 0) {
                for (int y = 20; y < 34; ++y)
                    for (int x = 40; x < 56; ++x) d[y * W + x] += 0.20f;
            }
            const auto params = gpu.estimateParamsRGBA(d.data(), rgba.data());
            assert(params.reset == (t == 0));
            assert(params.cfg.baseKeep == preset.baseKeep);
            const auto stats = cpu.processRGBA(d.data(), rgba.data());
            assert(!stats.sceneCut);
        }
        const float residual = std::abs(d[N/2 + W/2] - source[N/2 + W/2] - 0.2f);
        std::printf("[Tracking] Persistent step error after 24 frames %.6f\n", residual);
        assert(residual < 0.02f);
        std::fill(d.begin(), d.end(), 0.19f);
        assert(gpu.estimateParamsRGBA(d.data(), rgba.data(), true).reset);
        assert(cpu.processRGBA(d.data(), rgba.data(), true).sceneCut);
        assert(std::all_of(d.begin(), d.end(), [](float v) { return v == 0.19f; }));
        gpu.reset();
        cpu.reset();
        assert(!cpu.hasHistory());
        assert(gpu.estimateParamsRGBA(source.data(), rgba.data()).reset);
        d = source;
        cpu.processRGBA(d.data(), rgba.data());
        assert(d == source);
    }

    // 12. NaN / Inf injection must never poison output or history state.
    {
        constexpr int W = 64, H = 36, N = W * H;
        std::vector<uint8_t> rgba(N * 4, 120);
        std::vector<float> d0(N), d1(N);
        for (int i = 0; i < N; ++i) { d0[i] = 0.25f + 0.5f * float(i % W) / W; d1[i] = d0[i] + 0.03f; }
        pilivr::TemporalDepthStabilizer stab(W, H, preset), est(W, H, preset);
        stab.processRGBA(d0.data(), rgba.data(), false);
        est.estimateParamsRGBA(d0.data(), rgba.data(), false);
        for (int k : {0, 17, W / 2, N / 3, N - 1, N - 2}) {
            d1[k] = (k % 2 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                 : std::numeric_limits<float>::infinity();
        }
        stab.processRGBA(d1.data(), rgba.data(), false);
        for (float v : d1) assert(std::isfinite(v));
        const auto p1 = est.estimateParamsRGBA(d1.data(), rgba.data(), false);
        assert(std::isfinite(p1.affineScale) && std::isfinite(p1.affineShift) &&
               std::isfinite(p1.expShift) && std::isfinite(p1.panScale));
        std::vector<float> lumaNan(N, 0.5f);
        lumaNan[10] = std::numeric_limits<float>::quiet_NaN();
        lumaNan[20] = -std::numeric_limits<float>::infinity();
        std::vector<float> dl(N, 0.4f);
        stab.process(dl.data(), lumaNan.data(), false);
        for (float v : dl) assert(std::isfinite(v));
        // Follow-up clean frames remain finite and non-degenerate.
        for (int t = 0; t < 5; ++t) {
            std::vector<float> dc = d0;
            const auto st = stab.processRGBA(dc.data(), rgba.data(), false);
            assert(!st.sceneCut);
            for (float v : dc) assert(std::isfinite(v));
            const auto p = est.estimateParamsRGBA(dc.data(), rgba.data(), false);
            assert(std::isfinite(p.affineScale) && std::isfinite(p.affineShift));
        }
        std::printf("[Test 12] NaN/Inf injection: all outputs and params finite\n");
    }

    // 13. Letterbox / pillarbox black-bar exclusion via active-frame bounds.
    {
        constexpr int W = 128, H = 96;
        const int y0 = 20, y1 = H - 20;
        const size_t N = static_cast<size_t>(W * H);
        auto makeLetterbox = [&](int barV, bool flipDepth, std::vector<float>& d, std::vector<uint8_t>& rgba) {
            d.assign(N, 0.3f);
            rgba.assign(N * 4, uint8_t(barV));
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t i = static_cast<size_t>(y * W + x);
                    uint8_t* q = &rgba[i * 4];
                    if (y >= y0 && y < y1) {
                        const uint8_t v = uint8_t(110 + ((x + y) % 7));
                        q[0] = v; q[1] = v; q[2] = v; q[3] = 255;
                        d[i] = 0.25f + 0.5f * float(x) / W;
                    } else {
                        q[3] = 255;
                        d[i] = flipDepth ? 0.9f : 0.2f;
                    }
                }
            }
        };
        std::vector<float> d0, d1;
        std::vector<uint8_t> r0, r1;
        makeLetterbox(0, false, d0, r0);
        makeLetterbox(250, true, d1, r1); // bars flash black -> near-white with fake near depth

        pilivr::TemporalDepthStabilizer gpuSt(W, H, preset), cpuSt(W, H, preset), fullEst(W, H, preset);
        gpuSt.estimateParamsRGBA(d0.data(), r0.data(), false, 0, y0, 0, y1);
        cpuSt.processRGBA(d0.data(), r0.data(), false, 0, y0, 0, y1);
        fullEst.estimateParamsRGBA(d0.data(), r0.data(), false);
        std::vector<float> dFull = d1;
        const auto pf = fullEst.estimateParamsRGBA(dFull.data(), r1.data(), false);

        auto dActGpu = d1;
        const auto pg = gpuSt.estimateParamsRGBA(dActGpu.data(), r1.data(), false, 0, y0, 0, y1);
        const auto stCpu = cpuSt.processRGBA(dActGpu.data(), r1.data(), false, 0, y0, 0, y1);
        std::printf("[Test 13] Letterbox active-rect exclusion: active expShift=%.5f cut=%d (full-frame expShift=%.3f cut=%d)\n",
                    pg.expShift, pg.sceneCut ? 1 : 0, pf.expShift, pf.sceneCut ? 1 : 0);
        assert(!pg.sceneCut && !pg.reset && std::abs(pg.expShift) < 1e-4f && pg.globalMotion < 0.01f);
        assert(std::abs(pg.affineScale - 1.f) < 0.02f && std::abs(pg.affineShift) < 0.02f);
        assert(!stCpu.sceneCut && stCpu.meanAbsLumaDiff < 1e-3f && stCpu.globalMotion < 0.01f);
        assert(std::abs(pf.expShift) > 0.2f); // sanity: bars truly flash without exclusion

        // Pillarbox activeX0/activeX1 with activeY1=0 default and pillarbox flash in columns.
        pilivr::TemporalDepthStabilizer pilEst(W, H, preset);
        std::vector<float> pd0, pd1;
        std::vector<uint8_t> pr0, pr1;
        makeLetterbox(120, false, pd0, pr0);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            if (x < 24 || x >= W - 24) {
                size_t i = size_t(y * W + x);
                pr0[i * 4] = pr0[i * 4 + 1] = pr0[i * 4 + 2] = 0;
                pd0[i] = 0.5f;
            }
        }
        pr1 = pr0; pd1 = pd0;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            if (x < 24 || x >= W - 24) {
                size_t i = size_t(y * W + x);
                pr1[i * 4] = pr1[i * 4 + 1] = pr1[i * 4 + 2] = 245;
                pd1[i] = 0.05f;
            }
        }
        pilEst.estimateParamsRGBA(pd0.data(), pr0.data(), false, 24, 0, W - 24, 0);
        const auto pp = pilEst.estimateParamsRGBA(pd1.data(), pr1.data(), false, 24, 0, W - 24, 0);
        assert(!pp.sceneCut && std::abs(pp.expShift) < 1e-4f && pp.globalMotion < 0.01f);
    }

    // 14. Sudden bright-to-black hard cut & sudden flash detection (exposure shift cannot hide them).
    {
        constexpr int W = 96, H = 54, N = W * H;
        pilivr::TemporalDepthStabilizer cpuSt(W, H, preset), gpuSt(W, H, preset);
        std::vector<uint8_t> rBright(N * 4, 108), rBlack(N * 4, 4);
        std::vector<float> d0(N, 0.25f), dBlack(N, 0.78f);
        cpuSt.processRGBA(d0.data(), rBright.data(), false);
        gpuSt.estimateParamsRGBA(d0.data(), rBright.data(), false);
        const auto stB = cpuSt.processRGBA(dBlack.data(), rBlack.data(), false);
        const auto pB = gpuSt.estimateParamsRGBA(dBlack.data(), rBlack.data(), false);
        std::printf("[Test 14] Hard-cut near-black: processCut=%d estCut=%d; ",
                    stB.sceneCut ? 1 : 0, pB.sceneCut ? 1 : 0);
        assert(stB.sceneCut && pB.sceneCut && pB.reset);
        assert(maxAbsErr(dBlack, std::vector<float>(N, 0.78f)) < 1e-5f);

        pilivr::TemporalDepthStabilizer cpuF(W, H, preset), gpuF(W, H, preset);
        std::vector<uint8_t> rDim(N * 4, 60), rFlash(N * 4, 240);
        std::vector<float> dF0(N, 0.3f), dFlash(N, 0.15f);
        cpuF.processRGBA(dF0.data(), rDim.data(), false);
        gpuF.estimateParamsRGBA(dF0.data(), rDim.data(), false);
        const auto stF = cpuF.processRGBA(dFlash.data(), rFlash.data(), false);
        const auto pF = gpuF.estimateParamsRGBA(dFlash.data(), rFlash.data(), false);
        std::printf("flashCut=(%d,%d)\n", stF.sceneCut ? 1 : 0, pF.sceneCut ? 1 : 0);
        assert(stF.sceneCut && pF.sceneCut && pF.reset);
    }

    // 15. setConfig() updates behavior and exposed config snapshot.
    {
        constexpr int W = 96, H = 54, N = W * H;
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
        auto custom = preset;
        custom.baseKeep = 0.55f;
        custom.enableAffineAlign = false;
        stab.setConfig(custom);
        assert(stab.config().baseKeep == 0.55f && !stab.config().enableAffineAlign);
        std::vector<float> d0(N), d1(N);
        std::vector<uint8_t> rgba(N * 4, 110);
        for (int i = 0; i < N; ++i) { d0[i] = 0.2f + 0.6f * float(i % W) / W; d1[i] = std::clamp(d0[i] * 1.1f - 0.04f, 0.f, 1.f); }
        stab.estimateParamsRGBA(d0.data(), rgba.data(), false);
        const auto p = stab.estimateParamsRGBA(d1.data(), rgba.data(), false);
        assert(p.cfg.baseKeep == 0.55f && !p.affineApplied && p.affineScale == 1.f);
        stab.setConfig(preset);
        assert(stab.config().baseKeep == preset.baseKeep && stab.config().enableAffineAlign);
        std::printf("[Test 15] setConfig: custom cfg applied (affine disabled) and restored cleanly\n");
    }

    // 16. 1000-frame drift stability in estimateParamsRGBA() and recovery afterwards.
    {
        constexpr int W = 160, H = 90, N = W * H;
        pilivr::TemporalDepthStabilizer est(W, H, preset);
        std::vector<float> base(N), d(N);
        std::vector<uint8_t> rgba(N * 4, 128);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            base[y * W + x] = 0.2f + 0.5f * (float(x) / W) + 0.1f * std::sin(float(y) * 0.08f);
            const uint8_t v = uint8_t(90 + 60 * (float(x) / W));
            rgba[(y * W + x) * 4] = rgba[(y * W + x) * 4 + 1] = rgba[(y * W + x) * 4 + 2] = v;
        }
        std::mt19937 rng(1234);
        std::normal_distribution<float> jitter(0.f, 0.012f);
        for (int t = 0; t < 1000; ++t) {
            for (int i = 0; i < N; ++i) d[i] = std::clamp(base[i] + jitter(rng), 0.f, 1.f);
            const auto p = est.estimateParamsRGBA(d.data(), rgba.data(), false);
            assert(p.sceneCut == false);
            assert(p.reset == (t == 0));
            assert(std::isfinite(p.affineScale) && std::isfinite(p.affineShift) && std::isfinite(p.expShift));
            if (t > 0) {
                assert(p.affineScale > 0.92f && p.affineScale < 1.08f);
                assert(std::abs(p.affineShift) < 0.04f && std::abs(p.expShift) < 0.02f);
            }
        }
        // True affine shift after 1000 frames must still be recovered accurately (no history drift).
        std::vector<float> dMoved(N);
        for (int i = 0; i < N; ++i) dMoved[i] = std::clamp((base[i] + 0.04f) / 1.12f, 0.f, 1.f);
        const auto rec = est.estimateParamsRGBA(dMoved.data(), rgba.data(), false);
        std::printf("[Test 16] 1000-frame estimateParamsRGBA drift stable -> post-drift recovery a=%.4f b=%.4f\n",
                    rec.affineScale, rec.affineShift);
        assert(rec.affineApplied && !rec.sceneCut);
        assert(std::abs(rec.affineScale - 1.12f) < 0.03f && std::abs(rec.affineShift + 0.04f) < 0.03f);
    }

    // 17. Non-multiple-of-subStep letterbox active rect: grid-aligned sampling must not
    // misalign history slots or produce false scene cuts.
    {
        constexpr int W = 384, H = 224;
        constexpr int ax0 = 5, ay0 = 19, ax1 = W - 3, ay1 = H - 17; // none are multiples of subStep (7)
        pilivr::TemporalDepthStabilizer est(W, H, preset);
        std::vector<float> d(W * H);
        std::vector<uint8_t> rgba(W * H * 4);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                d[i] = 0.15f + 0.6f * (0.5f + 0.5f * std::sin(0.17f * x + 0.11f * y));
                const uint8_t v = static_cast<uint8_t>(60 + 140 * (0.5f + 0.5f * std::sin(0.31f * x - 0.23f * y)));
                rgba[i * 4] = static_cast<uint8_t>(v);
                rgba[i * 4 + 1] = static_cast<uint8_t>(v);
                rgba[i * 4 + 2] = static_cast<uint8_t>(v);
                rgba[i * 4 + 3] = 255;
            }
        }
        for (int t = 0; t < 20; ++t) {
            const auto p = est.estimateParamsRGBA(d.data(), rgba.data(), false, ax0, ay0, ax1, ay1);
            assert(p.reset == (t == 0));
            assert(!p.sceneCut);
            if (t > 0) {
                assert(std::abs(p.expShift) < 0.005f);
                assert(p.globalMotion < 0.01f);
            }
        }
        std::printf("[Test 17] Non-multiple-of-subStep letterbox active rect stays slot-aligned without false cuts\n");
    }

    // 18. 1px active rect jitter does not reset temporal history; large rect jumps do.
    {
        constexpr int W = 448, H = 252;
        pilivr::TemporalDepthStabilizer est(W, H, preset);
        std::vector<float> d(W * H);
        std::vector<uint8_t> rgba(W * H * 4, 120);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                d[y * W + x] = 0.2f + 0.6f * (static_cast<float>(x) / W);
            }
        }
        const auto first = est.estimateParamsRGBA(d.data(), rgba.data(), false, 0, 29, W, H - 29);
        assert(first.reset);
        for (int t = 1; t <= 24; ++t) {
            const int jx0 = (t % 3) - 1;
            const int jy0 = ((t + 1) % 3) - 1;
            const int jx1 = ((t + 2) % 3) - 1;
            const int jy1 = (t % 2) ? 1 : -1;
            const auto p = est.estimateParamsRGBA(d.data(), rgba.data(), false,
                                                  jx0, 29 + jy0, W + jx1, H - 29 + jy1);
            assert(!p.reset && !p.sceneCut);
        }
        const auto bigShift = est.estimateParamsRGBA(d.data(), rgba.data(), false,
                                                     0, 29 + 5 * 7, W, H - 29);
        assert(bigShift.reset);
        std::printf("[Test 18] 1px active rect jitter avoids reset; >4*subStep shift still resets\n");
    }

    // 19. CPU disocclusion neighbor gradient reads immutable prevDepth, not in-place output.
    {
        constexpr int W = 64, H = 48, Xc = 20;
        auto cfg = preset;
        cfg.enableAffineAlign = false;
        cfg.lumaStaticTol = 0.01f;
        cfg.disoccDepthDrop = 0.05f;
        cfg.disoccEdgeGrad = 0.05f;
        cfg.disoccKeepScale = 0.f;
        pilivr::TemporalDepthStabilizer cpu(W, H, cfg);
        std::vector<float> d0(W * H, 0.2f), d1(W * H, 0.2f);
        std::vector<uint8_t> rgba(W * H * 4, 128);
        for (int y = 0; y < H; ++y) {
            for (int x = Xc; x < W; ++x) d0[y * W + x] = 0.9f;
        }
        cpu.processRGBA(d0.data(), rgba.data(), false);
        const auto st = cpu.processRGBA(d1.data(), rgba.data(), false);
        // Only the step column Xc has a previous-frame neighbor gradient; Xc+1 must see
        // prevDepth_[Xc]==0.9 (not Xc's freshly written 0.2 output) and smooth normally.
        assert(st.disoccCount == H);
        for (int y = 0; y < H; ++y) {
            assert(std::abs(d1[y * W + Xc] - 0.2f) < 1e-5f);
            assert(d1[y * W + Xc + 1] > 0.3f && d1[y * W + Xc + 1] < 0.9f);
        }
        std::printf("[Test 19] CPU disocclusion uses immutable prevDepth (disoccCount=%d, expected %d)\n",
                    st.disoccCount, H);
    }

    // 20. P0-3 motion-edge local pixel-history release: moving silhouette midpoint lag
    // drops sharply on both advancing and retreating edges, while static regions are untouched.
    {
        const int W = 192, H = 64, T = 20;
        const size_t N = static_cast<size_t>(W * H);
        const int objW = 40, objH = 30, yTop = 17;
        const float dBg = 0.22f, dFg = 0.78f;

        // Midpoint of the edge transition profile via the first moment of its signed gradient.
        // Boundary positions (x + 0.5) are symmetric about (edgeX - 0.5).
        auto edgeMidpointX = [&](const std::vector<float>& out, int edgeX, bool rising) {
            double sumG = 0.0, sumXG = 0.0;
            const float sgn = rising ? 1.f : -1.f;
            const int K = 10;
            for (int y = 20; y <= 44; ++y) {
                for (int x = edgeX - K - 1; x <= edgeX + K - 1; ++x) {
                    const float g = sgn * (out[static_cast<size_t>(y * W + x + 1)] -
                                           out[static_cast<size_t>(y * W + x)]);
                    sumG += g;
                    sumXG += (static_cast<double>(x) + 0.5) * g;
                }
            }
            return static_cast<float>(sumXG / sumG);
        };

        auto runMotion = [&](int vel, float releaseMax, float& advLag, float& retLag) {
            auto cfg = preset;
            cfg.edgeReleaseMax = releaseMax;
            pilivr::TemporalDepthStabilizer stab(W, H, cfg);
            double advSum = 0.0, retSum = 0.0;
            int lagCount = 0;
            for (int t = 0; t < T; ++t) {
                const int shift = vel * t;
                const int lx = (vel > 0 ? 30 : 122) + shift;
                const int rx = lx + objW;
                std::vector<float> d(N, dBg);
                std::vector<uint8_t> rgba(N * 4, 255);
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        const size_t i = static_cast<size_t>(y * W + x);
                        const bool inObj = (x >= lx && x < rx && y >= yTop && y < yTop + objH);
                        // Medium-contrast foreground on 0.40 background (luma step ~0.07).
                        const uint8_t v = static_cast<uint8_t>((inObj ? 0.47f : 0.40f) * 255.f);
                        rgba[i * 4 + 0] = v;
                        rgba[i * 4 + 1] = v;
                        rgba[i * 4 + 2] = v;
                        d[i] = inObj ? dFg : dBg;
                    }
                }
                stab.processRGBA(d.data(), rgba.data(), false);
                if (t >= T - 8) {
                    const float dir = vel > 0 ? 1.f : -1.f;
                    // For vel=+3: advancing (delta>0) pixels sit just inside rightX (falling profile),
                    // retreating pixels at leftX (rising). Signs reverse for vel=-3.
                    const int advX = vel > 0 ? rx : lx;
                    const bool advRising = vel < 0;
                    const int retX = vel > 0 ? lx : rx;
                    const bool retRising = vel > 0;
                    advSum += dir * ((advX - 0.5f) - edgeMidpointX(d, advX, advRising));
                    retSum += dir * ((retX - 0.5f) - edgeMidpointX(d, retX, retRising));
                    ++lagCount;
                }
            }
            advLag = static_cast<float>(advSum / lagCount);
            retLag = static_cast<float>(retSum / lagCount);
        };

        for (int vel : {3, -3}) {
            float baseAdvLag = 0.f, baseRetLag = 0.f, relAdvLag = 0.f, relRetLag = 0.f;
            runMotion(vel, 0.f, baseAdvLag, baseRetLag);
            runMotion(vel, preset.edgeReleaseMax, relAdvLag, relRetLag);
            const float advReduction = 100.f * (1.f - relAdvLag / baseAdvLag);
            const float retReduction = 100.f * (1.f - relRetLag / baseRetLag);
            std::printf("[Test 20a] Motion-edge midpoint lag (%+d px/f): advancing=%.3f->%.3f px (-%.1f%%) retreating=%.3f->%.3f px (-%.1f%%)\n",
                        vel, baseAdvLag, relAdvLag, advReduction, baseRetLag, relRetLag, retReduction);
            assert(baseAdvLag > 0.3f);
            assert(advReduction > 50.f);
            assert(relRetLag < 0.15f);
            assert(retReduction > 30.f);
        }

        // Static textured (with strong static depth steps) + dark-scene W8A8 jitter/spikes.
        {
            const int SW = 128, SH = 72, ST = 40;
            const size_t SN = static_cast<size_t>(SW * SH);
            auto baseCfg = preset;
            auto offCfg = preset;
            offCfg.edgeReleaseMax = 0.f;
            pilivr::TemporalDepthStabilizer stabRel(SW, SH, baseCfg), stabOff(SW, SH, offCfg);
            std::mt19937 rng(777);
            std::normal_distribution<float> jitter(0.f, 0.032f);
            std::normal_distribution<float> lumaNoise(0.f, 0.0025f);
            std::uniform_real_distribution<float> prob(0.f, 1.f);
            std::uniform_real_distribution<float> spike(-0.18f, 0.18f);

            std::vector<std::vector<float>> seqRel, seqOff;
            for (int t = 0; t < ST; ++t) {
                std::vector<float> d0(SN), d1(SN);
                std::vector<uint8_t> rgba(SN * 4, 255);
                for (int y = 0; y < SH; ++y) {
                    for (int x = 0; x < SW; ++x) {
                        const size_t i = static_cast<size_t>(y * SW + x);
                        const bool darkHalf = (x < SW / 2);
                        float baseD, baseY;
                        if (darkHalf) {
                            baseD = 0.22f + 0.45f * (static_cast<float>(x) / SW);
                            baseY = 0.13f;
                        } else {
                            const bool block = ((x / 9 + y / 9) % 2) == 0;
                            baseD = block ? 0.72f : 0.28f;
                            baseY = (0.42f + 0.05f * std::sin(x * 0.3f)) + (block ? 0.03f : -0.03f);
                        }
                        float noise = jitter(rng);
                        if (prob(rng) < 0.04f) noise += spike(rng);
                        d0[i] = std::clamp(baseD + noise, 0.f, 1.f);
                        const uint8_t v = static_cast<uint8_t>(std::clamp((baseY + lumaNoise(rng)) * 255.f, 0.f, 255.f));
                        rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v;
                    }
                }
                d1 = d0;
                stabRel.processRGBA(d0.data(), rgba.data(), false);
                stabOff.processRGBA(d1.data(), rgba.data(), false);
                seqRel.push_back(std::move(d0));
                seqOff.push_back(std::move(d1));
            }
            const float fRel = computeFlicker(seqRel), fOff = computeFlicker(seqOff);
            const float relDiff = std::abs(fRel - fOff) / fOff;
            size_t changedPixels = 0, totalPixels = 0;
            for (size_t t = 1; t < seqRel.size(); ++t) {
                for (size_t i = 0; i < SN; ++i) {
                    if (std::abs(seqRel[t][i] - seqOff[t][i]) > 1e-4f) ++changedPixels;
                    ++totalPixels;
                }
            }
            const float changedFrac = static_cast<float>(changedPixels) / static_cast<float>(totalPixels);
            std::printf("[Test 20b] Static release invariance: flicker off=%.5f rel=%.5f (diff=%.3f%%, changedFrac=%.4f%%)\n",
                        fOff, fRel, 100.f * relDiff, 100.f * changedFrac);
            assert(relDiff < 0.02f);
        }
    }

    // 21. Static silhouette with H.264-like micro-noise (photoDiff ~ 0.009) and
    // alternating +/-0.06 raw depth jitter around the edge: edgeRelease stays suppressed,
    // so oscillation is strongly damped rather than re-injected from raw depth.
    {
        const int W = 128, H = 72, T = 48;
        const size_t N = static_cast<size_t>(W * H);
        std::vector<float> baseD(N), baseY(N);
        std::vector<float> lumaSign(N);
        std::mt19937 rng(2024);
        std::uniform_int_distribution<int> coin(0, 1);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                const bool inObj = (x >= 44 && x < 84 && y >= 16 && y < 56);
                baseD[i] = inObj ? 0.78f : 0.24f;
                baseY[i] = inObj ? 0.46f : 0.40f;
                lumaSign[i] = coin(rng) ? 1.f : -1.f;
            }
        }

        auto offCfg = preset;
        offCfg.edgeReleaseMax = 0.f;
        pilivr::TemporalDepthStabilizer stabRel(W, H, preset), stabOff(W, H, offCfg);
        std::vector<std::vector<float>> rawSeq, relSeq, offSeq;
        for (int t = 0; t < T; ++t) {
            const float phase = (t % 2 == 0) ? 1.f : -1.f;
            std::vector<float> dRaw(N), luma(N), dRel(N), dOff(N);
            for (size_t i = 0; i < N; ++i) {
                const int x = static_cast<int>(i % W);
                const int y = static_cast<int>(i / W);
                const bool nearEdge = (x >= 40 && x < 88 && y >= 12 && y < 60);
                dRaw[i] = std::clamp(baseD[i] + (nearEdge ? 0.06f * phase : 0.f), 0.f, 1.f);
                luma[i] = baseY[i] + 0.0045f * lumaSign[i] * phase; // |photoDiff| = 0.009
            }
            dRel = dRaw;
            dOff = dRaw;
            stabRel.process(dRel.data(), luma.data(), false);
            stabOff.process(dOff.data(), luma.data(), false);
            rawSeq.push_back(std::move(dRaw));
            relSeq.push_back(std::move(dRel));
            offSeq.push_back(std::move(dOff));
        }

        // Steady-state peak-to-peak oscillation on the silhouette boundary columns.
        auto edgePeakToPeak = [&](const std::vector<std::vector<float>>& seq) {
            double sumAmp = 0.0;
            size_t cnt = 0;
            for (int y = 18; y < 54; ++y) {
                for (int x : {43, 44, 45, 83, 84, 85}) {
                    float lo = 1.f, hi = 0.f;
                    for (int t = 16; t < T; ++t) {
                        const float v = seq[t][static_cast<size_t>(y * W + x)];
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                    sumAmp += hi - lo;
                    ++cnt;
                }
            }
            return static_cast<float>(sumAmp / static_cast<double>(cnt));
        };
        const float rawAmp = edgePeakToPeak(rawSeq);
        const float relAmp = edgePeakToPeak(relSeq);
        const float offAmp = edgePeakToPeak(offSeq);
        const float ampReduction = 100.f * (1.f - relAmp / rawAmp);
        std::printf("[Test 21] Static edge micro-noise jitter: p2p raw=%.4f off=%.4f rel=%.4f (vs raw -%.1f%%, vs off %+.1f%%)\n",
                    rawAmp, offAmp, relAmp, ampReduction, 100.f * (relAmp / offAmp - 1.f));
        assert(rawAmp > 0.10f);
        assert(ampReduction > 60.f);
        assert(relAmp < offAmp * 1.05f);
    }

    // 22. Optional overlayMask exclusion of flashing / depth-corrupted HUD strips in both
    // estimateParamsRGBA (GPU hybrid params) and processRGBA (CPU fallback).
    {
        constexpr int W = 160, H = 90, N = W * H;
        std::vector<uint8_t> mask(N, 0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (y >= H - 28 || (x < 36 && y < 18)) mask[y * W + x] = 255;
            }
        }

        std::vector<uint8_t> rClean(N * 4, 255), rFlash0(N * 4, 255), rFlash1(N * 4, 255),
                              rStill(N * 4, 255), rStillHud(N * 4, 255);
        std::vector<float> baseD(N), dScene(N), dClean(N), dHudBad(N);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                const bool inHud = mask[i] >= 128;
                const uint8_t v = static_cast<uint8_t>(50 + 150 * x / W + 30 * y / H);
                for (int c = 0; c < 3; ++c) {
                    rClean[i * 4 + c] = inHud ? 90 : v;
                    rFlash0[i * 4 + c] = inHud ? 20 : v;
                    rFlash1[i * 4 + c] = inHud ? 250 : v;
                    rStill[i * 4 + c] = inHud ? 110 : v;
                    rStillHud[i * 4 + c] = inHud ? 117 : v; // dY ~ 0.027 < alignLumaTol (0.045)
                }
                baseD[i] = 0.22f + 0.36f * (static_cast<float>(x) / W) + 0.04f * (static_cast<float>(y) / H);
                dScene[i] = std::clamp(baseD[i] * 1.07f - 0.02f, 0.f, 1.f);
                dHudBad[i] = std::clamp(baseD[i] * 1.15f + 0.06f, 0.f, 1.f);
            }
        }
        dClean = dScene; // clean reference has no HUD corruption
        for (size_t i = 0; i < N; ++i) {
            if (!mask[i]) dHudBad[i] = dScene[i];
        }
        std::vector<float> dCorruptClean = baseD; // scene unchanged, only HUD depth corrupted (Part B)
        std::vector<float> dHudOnlyBad = baseD;
        for (size_t i = 0; i < N; ++i) if (mask[i]) dHudOnlyBad[i] = dHudBad[i];

        // Part A: flashing bottom/corner HUD strip (luma 20 <-> 250 + random depth) -> false cut without mask.
        {
            pilivr::TemporalDepthStabilizer cpuRef(W, H, preset), cpuMask(W, H, preset), cpuNo(W, H, preset);
            pilivr::TemporalDepthStabilizer gpuRef(W, H, preset), gpuMask(W, H, preset), gpuNo(W, H, preset);
            std::vector<float> d0 = baseD, dRef0 = baseD, dNo0 = baseD;
            cpuRef.processRGBA(dRef0.data(), rClean.data(), false, 0, 0, 0, 0, nullptr);
            cpuMask.processRGBA(d0.data(), rFlash0.data(), false, 0, 0, 0, 0, mask.data());
            cpuNo.processRGBA(dNo0.data(), rFlash0.data(), false);
            gpuRef.estimateParamsRGBA(baseD.data(), rClean.data(), false, 0, 0, 0, 0, nullptr);
            gpuMask.estimateParamsRGBA(baseD.data(), rFlash0.data(), false, 0, 0, 0, 0, mask.data());
            gpuNo.estimateParamsRGBA(baseD.data(), rFlash0.data(), false);

            std::vector<float> dRef1 = dClean, dMask1 = dScene, dNo1 = dHudBad;
            for (size_t i = 0; i < N; ++i) if (!mask[i]) { dNo1[i] = dScene[i]; dMask1[i] = dScene[i]; }
            const auto sRef = cpuRef.processRGBA(dRef1.data(), rClean.data(), false, 0, 0, 0, 0, nullptr);
            const auto sMask = cpuMask.processRGBA(dMask1.data(), rFlash1.data(), false, 0, 0, 0, 0, mask.data());
            const auto sNo = cpuNo.processRGBA(dNo1.data(), rFlash1.data(), false);

            const auto pRef = gpuRef.estimateParamsRGBA(dClean.data(), rClean.data(), false, 0, 0, 0, 0, nullptr);
            auto dGpuMask = dScene;
            const auto pMask = gpuMask.estimateParamsRGBA(dGpuMask.data(), rFlash1.data(), false, 0, 0, 0, 0, mask.data());
            auto dGpuNo = dHudBad;
            const auto pNo = gpuNo.estimateParamsRGBA(dGpuNo.data(), rFlash1.data(), false);

            std::printf("[Test 22a] Flashing HUD: noMask cut=(%d,%d) vs mask cut=(%d,%d) refCut=(%d,%d); "
                        "mask affine a=(%.4f,%.4f) b=(%.4f,%.4f) vs clean (%.4f,%.4f) (%.4f,%.4f)\n",
                        sNo.sceneCut ? 1 : 0, pNo.sceneCut ? 1 : 0,
                        sMask.sceneCut ? 1 : 0, pMask.sceneCut ? 1 : 0,
                        sRef.sceneCut ? 1 : 0, pRef.sceneCut ? 1 : 0,
                        sMask.affineScale, pMask.affineScale, sMask.affineShift, pMask.affineShift,
                        sRef.affineScale, pRef.affineScale, sRef.affineShift, pRef.affineShift);
            assert(sNo.sceneCut && pNo.sceneCut && pNo.reset); // stimulus really fools unprotected stabilizer
            assert(!sMask.sceneCut && !pMask.sceneCut && !pMask.reset);
            assert(sMask.affineApplied && pMask.affineApplied);
            assert(std::abs(sMask.affineScale - sRef.affineScale) < 1e-5f);
            assert(std::abs(sMask.affineShift - sRef.affineShift) < 1e-5f);
            assert(std::abs(pMask.affineScale - pRef.affineScale) < 1e-5f);
            assert(std::abs(pMask.affineShift - pRef.affineShift) < 1e-5f);
            assert(std::abs(sMask.meanAbsLumaDiff - sRef.meanAbsLumaDiff) < 1e-5f);
            assert(std::abs(pMask.expShift - pRef.expShift) < 1e-5f);
            assert(std::abs(pMask.affineScale - (1.f / 1.07f)) < 0.03f && std::abs(pMask.affineShift - (0.02f / 1.07f)) < 0.03f);
        }

        // Part B: photometrically static HUD strip (luma unchanged) with corrupted depth skews IRLS without mask.
        {
            pilivr::TemporalDepthStabilizer cpuRef(W, H, preset), cpuMask(W, H, preset), cpuNo(W, H, preset);
            pilivr::TemporalDepthStabilizer gpuRef(W, H, preset), gpuMask(W, H, preset), gpuNo(W, H, preset);
            std::vector<float> d0 = baseD;
            cpuRef.processRGBA(d0.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            cpuMask.processRGBA(d0.data(), rStill.data(), false, 0, 0, 0, 0, mask.data());
            cpuNo.processRGBA(d0.data(), rStill.data(), false);
            gpuRef.estimateParamsRGBA(d0.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            gpuMask.estimateParamsRGBA(d0.data(), rStill.data(), false, 0, 0, 0, 0, mask.data());
            gpuNo.estimateParamsRGBA(d0.data(), rStill.data(), false);

            std::vector<float> dRef1 = d0, dMask1 = dHudOnlyBad, dNo1 = dHudOnlyBad;
            const auto sRef = cpuRef.processRGBA(dRef1.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            const auto sMask = cpuMask.processRGBA(dMask1.data(), rStillHud.data(), false, 0, 0, 0, 0, mask.data());
            const auto sNo = cpuNo.processRGBA(dNo1.data(), rStillHud.data(), false);
            const auto pRef = gpuRef.estimateParamsRGBA(baseD.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            auto dMaskGpu = dHudOnlyBad;
            const auto pMask = gpuMask.estimateParamsRGBA(dMaskGpu.data(), rStillHud.data(), false, 0, 0, 0, 0, mask.data());
            auto dNoGpu = dHudOnlyBad;
            const auto pNo = gpuNo.estimateParamsRGBA(dNoGpu.data(), rStillHud.data(), false);

            const float cpuSkew = std::abs(sNo.affineScale - sRef.affineScale) + std::abs(sNo.affineShift - sRef.affineShift);
            const float gpuSkew = std::abs(pNo.affineScale - pRef.affineScale) + std::abs(pNo.affineShift - pRef.affineShift);
            std::printf("[Test 22b] Static-luma HUD depth corruption: noMask skew cpu=%.4f gpu=%.4f; "
                        "mask a=(%.5f,%.5f) b=(%.5f,%.5f) vs clean (%.5f,%.5f) (%.5f,%.5f)\n",
                        cpuSkew, gpuSkew, sMask.affineScale, pMask.affineScale, sMask.affineShift, pMask.affineShift,
                        sRef.affineScale, pRef.affineScale, sRef.affineShift, pRef.affineShift);
            assert(!sMask.sceneCut && !pMask.sceneCut);
            assert(cpuSkew > 0.01f || gpuSkew > 0.01f); // corruption would have skewed unprotected fit
            assert(std::abs(sMask.affineScale - sRef.affineScale) < 1e-5f);
            assert(std::abs(sMask.affineShift - sRef.affineShift) < 1e-5f);
            assert(std::abs(pMask.affineScale - pRef.affineScale) < 1e-5f);
            assert(std::abs(pMask.affineShift - pRef.affineShift) < 1e-5f);

            // Bit-identical output parity with nullptr mask vs default argument on unmasked scene interior.
            pilivr::TemporalDepthStabilizer a(W, H, preset), b(W, H, preset);
            auto da = d0, db = d0;
            a.processRGBA(da.data(), rStill.data(), false);
            b.processRGBA(db.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            assert(maxAbsErr(da, db) == 0.f);
            auto ea = dHudOnlyBad, eb = dHudOnlyBad;
            a.estimateParamsRGBA(ea.data(), rStill.data(), false);
            b.estimateParamsRGBA(eb.data(), rStill.data(), false, 0, 0, 0, 0, nullptr);
            assert(maxAbsErr(ea, eb) == 0.f);
        }
    }

    // Throughput benchmark @ DA2 unified tiers (322x182, 448x252, 518x294, 644x364):
    //     full CPU processRGBA vs GPU-offloaded estimateParamsRGBA (< 0.10 ms CPU).
    for (auto res : {std::pair<int, int>{322, 182}, std::pair<int, int>{448, 252}, std::pair<int, int>{518, 294}, std::pair<int, int>{644, 364}}) {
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
        pilivr::TemporalDepthStabilizer stab(W, H, preset);
        stab.processRGBA(d.data(), rgba.data(), false);
        const int iters = 60;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < iters; ++k) {
            stab.processRGBA(d.data(), rgba.data(), false);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        pilivr::TemporalDepthStabilizer stabGpu(W, H, preset);
        stabGpu.estimateParamsRGBA(d.data(), rgba.data(), false);
        const auto g0 = std::chrono::steady_clock::now();
        for (int k = 0; k < iters * 5; ++k) {
            volatile auto p = stabGpu.estimateParamsRGBA(d.data(), rgba.data(), false);
            (void)p;
        }
        const auto g1 = std::chrono::steady_clock::now();
        const double estMs = std::chrono::duration<double, std::milli>(g1 - g0).count() / (iters * 5);
        std::printf("[Bench] DA2 %dx%d processRGBA=%.3f ms vs estimateParamsRGBA=%.4f ms (%.1fx CPU speedup)\n",
                    W, H, ms, estMs, ms / std::max(1e-6, estMs));
        assert(estMs < 0.10);
    }

    std::printf("ALL TEMPORAL DEPTH ANTI-FLICKER, HARDENING & GPU-HYBRID TESTS PASSED\n");
    return 0;
}
