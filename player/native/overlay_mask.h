#pragma once

#include "caption.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pilivr {

enum class OverlayKind : uint8_t { None = 0, HardCaption = 1, StaticHud = 2 };

struct OverlayBox {
    int left = 0, top = 0, right = 0, bottom = 0;
    OverlayKind kind = OverlayKind::None;
    float confidence = 0.f;
    explicit operator bool() const { return right > left && bottom > top; }
};

struct OverlayMaskConfig {
    int hudMinPersistFrames = 10;
    float hudStaticLumaTol = 0.024f;
    float hudMinEdgeGrad = 0.085f;
    int cellSize = 16;
    float cellMinEdgeDensity = 0.16f;
    int featherPx = 2;
};

class OverlayMaskBuilder {
public:
    OverlayMaskBuilder() = default;
    explicit OverlayMaskBuilder(OverlayMaskConfig cfg) : cfg_(cfg) {}

    void setConfig(const OverlayMaskConfig& cfg) { cfg_ = cfg; }
    const OverlayMaskConfig& config() const { return cfg_; }

    void resize(int w, int h) {
        if (w <= 0 || h <= 0) {
            w_ = h_ = 0;
            gridW_ = gridH_ = 0;
            mask_.clear();
            prevRgb_.clear();
            streak_.clear();
            cellState_.clear();
            cellCount_.clear();
            queue_.clear();
            boxes_.clear();
            hasOverlay_ = false;
            hasPrev_ = false;
            return;
        }
        if (w == w_ && h == h_ && mask_.size() == static_cast<size_t>(w) * static_cast<size_t>(h)) {
            return;
        }
        w_ = w;
        h_ = h;
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        mask_.assign(n, 0);
        prevRgb_.assign(n * 3, 0);
        streak_.assign(n, 0);
        const int cs = std::max(4, cfg_.cellSize);
        gridW_ = (w_ + cs - 1) / cs;
        gridH_ = (h_ + cs - 1) / cs;
        const size_t gn = static_cast<size_t>(gridW_) * static_cast<size_t>(gridH_);
        cellState_.assign(gn, 0);
        cellCount_.assign(gn, 0);
        queue_.resize(gn);
        if (boxes_.capacity() < 64) boxes_.reserve(64);
        boxes_.clear();
        hasOverlay_ = false;
        hasPrev_ = false;
    }

    void reset() {
        std::fill(mask_.begin(), mask_.end(), 0);
        std::fill(streak_.begin(), streak_.end(), 0);
        std::fill(cellState_.begin(), cellState_.end(), 0);
        boxes_.clear();
        hasOverlay_ = false;
        hasPrev_ = false;
    }

    void update(const uint8_t* rgba, int w, int h, const CaptionBox& captionBox,
                bool enableStaticHud, bool sceneCut) {
        if (w != w_ || h != h_) resize(w, h);
        if (w_ <= 0 || h_ <= 0) return;

        std::fill(mask_.begin(), mask_.end(), 0);
        boxes_.clear();
        hasOverlay_ = false;

        const int fp = std::max(0, cfg_.featherPx);
        if (captionBox) {
            const int cl = std::clamp(captionBox.left, 0, w_);
            const int ct = std::clamp(captionBox.top, 0, h_);
            const int cr = std::clamp(captionBox.right, 0, w_);
            const int cb = std::clamp(captionBox.bottom, 0, h_);
            if (cr > cl && cb > ct) {
                boxes_.push_back(OverlayBox{cl, ct, cr, cb, OverlayKind::HardCaption, 1.0f});
                const int x0 = std::max(0, cl - fp - 1);
                const int x1 = std::min(w_, cr + fp + 1);
                const int y0 = std::max(0, ct - fp - 1);
                const int y1 = std::min(h_, cb + fp + 1);
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        const int dx = std::max({cl - x, 0, x - (cr - 1)});
                        const int dy = std::max({ct - y, 0, y - (cb - 1)});
                        const int d = std::max(dx, dy);
                        uint8_t v = 0;
                        if (d == 0) v = 255;
                        else if (fp > 0 && d <= fp) v = static_cast<uint8_t>(255 * (fp - d + 1) / (fp + 1));
                        if (v > mask_[static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x)]) {
                            mask_[static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x)] = v;
                        }
                    }
                }
            }
        }

        if (!enableStaticHud || rgba == nullptr) {
            if (rgba != nullptr) copyPrevAll(rgba);
            if (!enableStaticHud) {
                std::fill(streak_.begin(), streak_.end(), 0);
            }
            hasOverlay_ = !boxes_.empty();
            return;
        }

        const int topBand = h_ * 15 / 100;
        const int botBand = h_ * 18 / 100;
        const int leftBand = w_ * 15 / 100;
        const int rightBand = w_ * 15 / 100;
        const int yBotStart = h_ - botBand;
        const int xRightStart = w_ - rightBand;
        const int persistNeed = std::max(1, cfg_.hudMinPersistFrames);
        constexpr float kInv255 = 1.f / 255.f;

        auto eligible = [&](int x, int y) {
            return y < topBand || y >= yBotStart || x < leftBand || x >= xRightStart;
        };

        if (sceneCut || !hasPrev_) {
            std::fill(streak_.begin(), streak_.end(), 0);
            copyPrevAll(rgba);
            hasPrev_ = true;
            hasOverlay_ = !boxes_.empty();
            return;
        }

        for (int y = 0; y < h_; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
            const int yu = (y > 0 ? y - 1 : 0) * w_;
            const int yd = (y + 1 < h_ ? y + 1 : h_ - 1) * w_;
            for (int x = 0; x < w_; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (!eligible(x, y)) {
                    streak_[i] = 0;
                    continue;
                }
                const uint8_t* cur = rgba + i * 4;
                const int r = cur[0], g = cur[1], b = cur[2];
                uint8_t* prv = prevRgb_.data() + i * 3;
                const int diffMax = std::max({std::abs(r - prv[0]), std::abs(g - prv[1]), std::abs(b - prv[2])});
                const int xl = (x > 0 ? x - 1 : 0);
                const int xr = (x + 1 < w_ ? x + 1 : w_ - 1);
                auto rgbDiffAt = [&](int idx) {
                    const uint8_t* q = rgba + static_cast<size_t>(idx) * 4;
                    return std::max({std::abs(r - int(q[0])), std::abs(g - int(q[1])), std::abs(b - int(q[2]))});
                };
                const int gradMax = std::max({rgbDiffAt(row + static_cast<size_t>(xl)),
                                              rgbDiffAt(row + static_cast<size_t>(xr)),
                                              rgbDiffAt(yu + x), rgbDiffAt(yd + x)});
                prv[0] = static_cast<uint8_t>(r);
                prv[1] = static_cast<uint8_t>(g);
                prv[2] = static_cast<uint8_t>(b);
                if (diffMax * kInv255 <= cfg_.hudStaticLumaTol && gradMax * kInv255 >= cfg_.hudMinEdgeGrad) {
                    const int next = std::min(65535, static_cast<int>(streak_[i]) + 1);
                    streak_[i] = static_cast<uint16_t>(std::min(next, persistNeed));
                } else {
                    streak_[i] = 0;
                }
            }
        }

        const int cs = std::max(4, cfg_.cellSize);
        const int gw = (w_ + cs - 1) / cs;
        const int gh = (h_ + cs - 1) / cs;
        if (gw != gridW_ || gh != gridH_ || cellState_.size() != static_cast<size_t>(gw * gh)) {
            gridW_ = gw;
            gridH_ = gh;
            cellState_.assign(static_cast<size_t>(gw * gh), 0);
            cellCount_.assign(static_cast<size_t>(gw * gh), 0);
            queue_.resize(static_cast<size_t>(gw * gh));
        } else {
            std::fill(cellState_.begin(), cellState_.end(), 0);
        }

        for (int gy = 0; gy < gh; ++gy) {
            const int cy0 = gy * cs, cy1 = std::min(h_, cy0 + cs);
            for (int gx = 0; gx < gw; ++gx) {
                const int cx0 = gx * cs, cx1 = std::min(w_, cx0 + cs);
                int cnt = 0;
                for (int y = cy0; y < cy1; ++y) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w_);
                    for (int x = cx0; x < cx1; ++x) {
                        if (streak_[row + static_cast<size_t>(x)] >= persistNeed) ++cnt;
                    }
                }
                const int ci = gy * gw + gx;
                cellCount_[ci] = cnt;
                const int area = (cx1 - cx0) * (cy1 - cy0);
                if (area > 0 && static_cast<float>(cnt) >= cfg_.cellMinEdgeDensity * static_cast<float>(area)) {
                    cellState_[ci] = 1;
                }
            }
        }

        // Stamp active HUD cells (with 1px dilation and linear border feather), clipped to outer bands.
        const int featherR = fp + 1;
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx) {
                if (cellState_[gy * gw + gx] != 1) continue;
                const int cl = gx * cs, cr = std::min(w_, cl + cs);
                const int ct = gy * cs, cb = std::min(h_, ct + cs);
                const int x0 = std::max(0, cl - featherR - 1);
                const int x1 = std::min(w_, cr + featherR + 1);
                const int y0 = std::max(0, ct - featherR - 1);
                const int y1 = std::min(h_, cb + featherR + 1);
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        if (!eligible(x, y)) continue;
                        const int dx = std::max({cl - 1 - x, 0, x - cr});
                        const int dy = std::max({ct - 1 - y, 0, y - cb});
                        const int d = std::max(dx, dy);
                        uint8_t v = 0;
                        if (d <= 0) v = 255;
                        else if (d <= featherR) v = static_cast<uint8_t>(255 * (featherR - d + 1) / (featherR + 1));
                        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x);
                        if (v > mask_[i]) mask_[i] = v;
                    }
                }
            }
        }

        // Merge 4-connected active cells into compact bounding boxes.
        for (int ci = 0; ci < gw * gh; ++ci) {
            if (cellState_[ci] != 1) continue;
            int head = 0, tail = 0;
            queue_[tail++] = ci;
            cellState_[ci] = 2;
            int minGx = ci % gw, maxGx = minGx;
            int minGy = ci / gw, maxGy = minGy;
            int sumCnt = 0, sumArea = 0;
            while (head < tail) {
                const int cur = queue_[head++];
                const int cx = cur % gw, cy = cur / gw;
                minGx = std::min(minGx, cx);
                maxGx = std::max(maxGx, cx);
                minGy = std::min(minGy, cy);
                maxGy = std::max(maxGy, cy);
                const int x0 = cx * cs, x1 = std::min(w_, x0 + cs);
                const int y0 = cy * cs, y1 = std::min(h_, y0 + cs);
                sumCnt += cellCount_[cur];
                sumArea += (x1 - x0) * (y1 - y0);
                const int nb[4] = {cy * gw + (cx > 0 ? cx - 1 : cx),
                                   cy * gw + (cx + 1 < gw ? cx + 1 : cx),
                                   (cy > 0 ? cy - 1 : cy) * gw + cx,
                                   (cy + 1 < gh ? cy + 1 : cy) * gw + cx};
                for (int k = 0; k < 4; ++k) {
                    const int nci = nb[k];
                    const int nx = nci % gw, ny = nci / gw;
                    if (nx == cx && ny == cy) continue;
                    if (cellState_[nci] == 1) {
                        cellState_[nci] = 2;
                        queue_[tail++] = nci;
                    }
                }
            }
            const float density = sumArea > 0 ? static_cast<float>(sumCnt) / static_cast<float>(sumArea) : 0.f;
            const float conf = std::clamp(density / std::max(0.05f, cfg_.cellMinEdgeDensity) * 0.6f, 0.3f, 1.0f);
            const int l = std::max(0, minGx * cs - 1);
            const int t = std::max(0, minGy * cs - 1);
            const int r = std::min(w_, (maxGx + 1) * cs + 1);
            const int b = std::min(h_, (maxGy + 1) * cs + 1);
            boxes_.push_back(OverlayBox{l, t, r, b, OverlayKind::StaticHud, conf});
        }

        hasOverlay_ = !boxes_.empty();
    }

    const uint8_t* data() const { return mask_.data(); }
    int width() const { return w_; }
    int height() const { return h_; }
    bool hasOverlay() const { return hasOverlay_; }

    float maskedFraction() const {
        if (w_ <= 0 || h_ <= 0) return 0.f;
        size_t cnt = 0;
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        for (size_t i = 0; i < n; ++i) if (mask_[i] >= 128) ++cnt;
        return static_cast<float>(cnt) / static_cast<float>(n);
    }

    const std::vector<OverlayBox>& boxes() const { return boxes_; }

    static bool isMasked(const uint8_t* mask, size_t idx) { return mask && mask[idx] >= 128; }
    const uint8_t* maskPtrIfActive() const { return hasOverlay_ ? mask_.data() : nullptr; }

private:
    void copyPrevAll(const uint8_t* rgba) {
        const size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
        for (size_t i = 0; i < n; ++i) {
            prevRgb_[i * 3 + 0] = rgba[i * 4 + 0];
            prevRgb_[i * 3 + 1] = rgba[i * 4 + 1];
            prevRgb_[i * 3 + 2] = rgba[i * 4 + 2];
        }
    }

    OverlayMaskConfig cfg_{};
    int w_ = 0, h_ = 0;
    int gridW_ = 0, gridH_ = 0;
    bool hasOverlay_ = false;
    bool hasPrev_ = false;
    std::vector<uint8_t> mask_;
    std::vector<uint8_t> prevRgb_;
    std::vector<uint16_t> streak_;
    std::vector<uint8_t> cellState_;
    std::vector<int> cellCount_;
    std::vector<int> queue_;
    std::vector<OverlayBox> boxes_;
};

} // namespace pilivr
