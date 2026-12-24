#include "overlay_mask.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

static size_t g_allocCount = 0;

void* operator new(size_t sz) {
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    ++g_allocCount;
    return p;
}

void* operator new[](size_t sz) {
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    ++g_allocCount;
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }

namespace {

using pilivr::OverlayKind;
using pilivr::OverlayMaskBuilder;
using pilivr::OverlayMaskConfig;

void fillStripes(std::vector<uint8_t>& rgba, int w, int h, int x0, int y0, int x1, int y1) {
    for (int y = std::max(0, y0); y < std::min(h, y1); ++y) {
        for (int x = std::max(0, x0); x < std::min(w, x1); ++x) {
            const uint8_t v = ((x / 2) % 2 == 0) ? 245 : 18;
            uint8_t* p = rgba.data() + (static_cast<size_t>(y) * w + x) * 4;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }
}

bool isCenter(const OverlayMaskBuilder& b, int x, int y) {
    const int topBand = b.height() * 15 / 100;
    const int yBotStart = b.height() - b.height() * 18 / 100;
    const int leftBand = b.width() * 15 / 100;
    const int xRightStart = b.width() - b.width() * 15 / 100;
    return !(y < topBand || y >= yBotStart || x < leftBand || x >= xRightStart);
}

void makeHudScene(int t, int w, int h, std::vector<uint8_t>& rgba, bool hudStatic = true) {
    rgba.assign(static_cast<size_t>(w * h) * 4, 255);
    // Moving/oscillating scene background: changes enough per frame to fail the static tolerance.
    const int bg = 70 + static_cast<int>(14.0 * std::sin(t * 0.9));
    for (size_t i = 0; i < static_cast<size_t>(w * h); ++i) {
        rgba[i * 4 + 0] = static_cast<uint8_t>(bg);
        rgba[i * 4 + 1] = static_cast<uint8_t>(bg + 5);
        rgba[i * 4 + 2] = static_cast<uint8_t>(bg + 12);
        rgba[i * 4 + 3] = 255;
    }
    // Flat dark sky in top-center band (constant, zero contrast).
    for (int y = 0; y < 32; ++y) {
        for (int x = 190; x < 330; ++x) {
            uint8_t* p = rgba.data() + (static_cast<size_t>(y) * w + x) * 4;
            p[0] = p[1] = p[2] = 18;
        }
    }
    // Flat wall in bottom-center band (constant, static, zero contrast).
    for (int y = h - 36; y < h - 2; ++y) {
        for (int x = 200; x < 320; ++x) {
            uint8_t* p = rgba.data() + (static_cast<size_t>(y) * w + x) * 4;
            p[0] = p[1] = p[2] = 96;
        }
    }
    // High-contrast static center pattern (must NEVER be masked: center is not HUD-eligible).
    fillStripes(rgba, w, h, 210, 90, 310, 160);
    // Moving subject inside center (moves every frame).
    const int mx = 120 + (t % 20) * 6;
    fillStripes(rgba, w, h, mx, 180, mx + 50, 225);
    if (hudStatic) {
        // HP bar top-left, live badge top-right, bottom-left stream widget.
        fillStripes(rgba, w, h, 16, 12, 112, 36);
        fillStripes(rgba, w, h, w - 96, 14, w - 24, 46);
        fillStripes(rgba, w, h, 12, h - 44, 92, h - 10);
    } else {
        // Scramble HUD regions with 1px-period alternating phase so every pixel flips each frame.
        auto flipRect = [&](int x0, int y0, int x1, int y1) {
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    const uint8_t v = ((x / 2) % 2 == 0) ? 18 : 245;
                    uint8_t* p = rgba.data() + (static_cast<size_t>(y) * w + x) * 4;
                    p[0] = p[1] = p[2] = v;
                }
            }
        };
        flipRect(16, 12, 112, 36);
        flipRect(w - 96, 14, w - 24, 46);
        flipRect(12, h - 44, 92, h - 10);
    }
}

} // namespace

int main() {
    // 1. Hard caption stamping, linear feather, disappearance, and reset().
    {
        OverlayMaskBuilder b;
        const int W = 518, H = 294;
        b.resize(W, H);
        assert(b.width() == W && b.height() == H);
        assert(!b.hasOverlay() && b.maskPtrIfActive() == nullptr);

        CaptionBox cap{200, 240, 320, 270};
        b.update(nullptr, W, H, cap, false, false);
        assert(b.hasOverlay() && b.maskPtrIfActive() != nullptr);
        assert(b.data() == b.maskPtrIfActive());
        assert(b.boxes().size() == 1);
        assert(b.boxes()[0].kind == OverlayKind::HardCaption && b.boxes()[0].confidence == 1.0f);
        assert(b.boxes()[0].left == 200 && b.boxes()[0].top == 240 && b.boxes()[0].right == 320 && b.boxes()[0].bottom == 270);

        const uint8_t* m = b.data();
        for (int y = cap.top; y < cap.bottom; ++y)
            for (int x = cap.left; x < cap.right; ++x)
                assert(m[y * W + x] == 255 && OverlayMaskBuilder::isMasked(m, y * W + x));

        const int midY = (cap.top + cap.bottom) / 2;
        assert(m[midY * W + (cap.left - 1)] > 128);
        assert(m[midY * W + (cap.left - 2)] > 0 && m[midY * W + (cap.left - 2)] < 128);
        assert(m[midY * W + (cap.left - 3)] == 0);
        assert(m[midY * W + cap.right] > 128 && OverlayMaskBuilder::isMasked(m, midY * W + cap.right));
        assert(!OverlayMaskBuilder::isMasked(m, midY * W + (cap.right + 1)));
        assert(m[midY * W + (cap.right + 1)] > 0);
        assert(m[(cap.top - 1) * W + 260] > 128);
        assert(m[(cap.bottom) * W + 260] > 128);
        assert(m[(cap.top - 3) * W + 260] == 0);
        assert(m[(cap.bottom + 2) * W + 260] == 0);

        const float mf = b.maskedFraction();
        assert(mf > 0.02f && mf < 0.04f);

        // Caption disappears next frame: mask must be cleared immediately (fail open).
        b.update(nullptr, W, H, CaptionBox{}, false, false);
        assert(!b.hasOverlay() && b.maskPtrIfActive() == nullptr && b.boxes().empty());
        for (int i = 0; i < W * H; ++i) assert(b.data()[i] == 0);

        b.update(nullptr, W, H, cap, false, false);
        assert(b.hasOverlay());
        b.reset();
        assert(!b.hasOverlay() && b.boxes().empty());
        for (int i = 0; i < W * H; ++i) assert(b.data()[i] == 0);
        std::printf("[Test 1] Hard caption stamp/feather/disappear/reset OK (maskedFraction=%.4f)\n", mf);
    }

    // 2. Static HUD persistence, center & flat-area guards, sceneCut reset, HUD disappearance.
    {
        const int W = 518, H = 294;
        OverlayMaskBuilder b;
        OverlayMaskConfig cfg = b.config();
        std::vector<uint8_t> rgba;
        const int need = cfg.hudMinPersistFrames;

        for (int t = 0; t < need; ++t) {
            makeHudScene(t, W, H, rgba);
            b.update(rgba.data(), W, H, CaptionBox{}, true, false);
            assert(!b.hasOverlay());
            for (int i = 0; i < W * H; ++i) assert(b.data()[i] == 0);
        }

        makeHudScene(need, W, H, rgba);
        b.update(rgba.data(), W, H, CaptionBox{}, true, false);
        assert(b.hasOverlay() && b.maskPtrIfActive() != nullptr);
        bool hasHudBox = false;
        for (const auto& bx : b.boxes()) if (bx.kind == OverlayKind::StaticHud && bx.confidence > 0.f) hasHudBox = true;
        assert(hasHudBox);

        // Interior of HUD bars is masked at 255; sample away from 1px stripe edges is guaranteed by cell fill.
        assert(b.data()[20 * W + 40] == 255);
        assert(b.data()[20 * W + (W - 60)] == 255);
        assert(b.data()[(H - 24) * W + 40] == 255);
        assert(OverlayMaskBuilder::isMasked(b.data(), 20 * W + 40));

        // Flat dark sky and flat wall never masked.
        for (int y = 0; y < 30; ++y)
            for (int x = 192; x < 328; ++x)
                assert(b.data()[y * W + x] == 0);
        for (int y = H - 34; y < H - 3; ++y)
            for (int x = 202; x < 318; ++x)
                assert(b.data()[y * W + x] == 0);

        // Center region strictly zero (both moving subject and static high-contrast pattern).
        size_t centerChecked = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (isCenter(b, x, y)) {
                    assert(b.data()[y * W + x] == 0);
                    ++centerChecked;
                }
            }
        }
        assert(centerChecked > 50000);

        // Keep static HUD alive several more frames: persistence stable, center still zero.
        for (int t = need + 1; t < need + 6; ++t) {
            makeHudScene(t, W, H, rgba);
            b.update(rgba.data(), W, H, CaptionBox{}, true, false);
            assert(b.hasOverlay());
            assert(b.data()[20 * W + 40] == 255);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    if (isCenter(b, x, y)) assert(b.data()[y * W + x] == 0);
        }

        // Scene cut immediately drops the HUD mask and resets persistence history.
        makeHudScene(need + 6, W, H, rgba);
        b.update(rgba.data(), W, H, CaptionBox{}, true, true);
        assert(!b.hasOverlay() && b.maskPtrIfActive() == nullptr && b.boxes().empty());
        for (int i = 0; i < W * H; ++i) assert(b.data()[i] == 0);

        makeHudScene(need + 7, W, H, rgba);
        b.update(rgba.data(), W, H, CaptionBox{}, true, false);
        assert(!b.hasOverlay()); // must re-earn persistence from 0 after sceneCut

        // Restore static HUD until confirmed again.
        for (int t = need + 8; t <= 2 * need + 10; ++t) {
            makeHudScene(t, W, H, rgba);
            b.update(rgba.data(), W, H, CaptionBox{}, true, false);
        }
        assert(b.hasOverlay());

        // HUD content starts changing dynamically -> streaks reset -> HUD unmasked next frame.
        makeHudScene(2 * need + 11, W, H, rgba, false);
        b.update(rgba.data(), W, H, CaptionBox{}, true, false);
        assert(!OverlayMaskBuilder::isMasked(b.data(), 20 * W + 40));
        assert(!OverlayMaskBuilder::isMasked(b.data(), 20 * W + (W - 60)));
        assert(!OverlayMaskBuilder::isMasked(b.data(), (H - 24) * W + 40));

        // Combined caption + HUD co-exist with separate kinds.
        makeHudScene(2 * need + 30, W, H, rgba, true);
        for (int k = 0; k < need + 3; ++k) {
            makeHudScene(2 * need + 30 + k, W, H, rgba, true);
            b.update(rgba.data(), W, H, CaptionBox{180, 250, 340, 278}, true, false);
        }
        bool sawCap = false, sawHud = false;
        for (const auto& bx : b.boxes()) {
            if (bx.kind == OverlayKind::HardCaption) sawCap = true;
            if (bx.kind == OverlayKind::StaticHud) sawHud = true;
        }
        assert(sawCap && sawHud);
        assert(b.data()[260 * W + 260] == 255); // caption still stamped
        std::printf("[Test 2] Static HUD persistence, center/flat guards, sceneCut reset OK\n");
    }

    // 3. Null / empty / small buffers, out-of-bounds caption, resize, and zero heap churn.
    {
        OverlayMaskBuilder b;
        b.update(nullptr, 0, 0, {}, true, false);
        b.update(nullptr, -4, 12, {}, true, false);
        assert(b.width() == 0 && b.height() == 0 && !b.hasOverlay() && b.maskedFraction() == 0.f);

        b.update(nullptr, 64, 36, CaptionBox{}, true, false); // null rgba with HUD enabled
        assert(!b.hasOverlay() && b.width() == 64 && b.height() == 36);

        b.update(nullptr, 12, 8, CaptionBox{-50, -50, 40, 30}, true, false); // tiny buffer, OOB caption
        assert(b.width() == 12 && b.height() == 8 && b.hasOverlay());
        assert(b.data()[2 * 12 + 5] == 255);
        for (int i = 0; i < 12 * 8; ++i) {
            const int x = i % 12, y = i / 12;
            if (x >= 40 || y >= 30) assert(b.data()[i] != 255);
        }

        b.update(nullptr, 12, 8, CaptionBox{1000, 1000, 2000, 2000}, true, false);
        assert(!b.hasOverlay());

        b.resize(0, 0);
        assert(b.width() == 0 && b.height() == 0 && !b.hasOverlay());
        b.resize(64, 36);
        assert(b.width() == 64 && b.height() == 36 && !b.hasOverlay());

        // Warm up at 518x294 with both caption and persistent HUD active.
        const int W = 518, H = 294;
        b.resize(W, H);
        std::vector<uint8_t> rgba;
        for (int t = 0; t < 40; ++t) {
            makeHudScene(t, W, H, rgba);
            b.update(rgba.data(), W, H, CaptionBox{190, 250, 330, 278}, true, false);
        }
        assert(b.hasOverlay());
        const size_t allocBefore = g_allocCount;
        for (int t = 40; t < 340; ++t) {
            makeHudScene(t, W, H, rgba);
            b.update(rgba.data(), W, H, (t % 7 == 0) ? CaptionBox{} : CaptionBox{190, 250, 330, 278},
                     true, t == 200);
            assert(b.width() == W && b.height() == H);
        }
        const size_t allocsDuringUpdate = g_allocCount - allocBefore;
        assert(allocsDuringUpdate == 0);
        std::printf("[Test 3] Edge cases + zero heap churn OK (allocs in 300 updates=%zu)\n", allocsDuringUpdate);
    }

    std::printf("ALL OVERLAY MASK TESTS PASSED\n");
    return 0;
}
