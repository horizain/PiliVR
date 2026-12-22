#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace pilivr_qnn {
enum class RgbLayout { Invalid, NHWC, NCHW };

inline RgbLayout rgbLayout(const std::vector<uint32_t>& dims, uint32_t w, uint32_t h) {
    if (dims == std::vector<uint32_t>{1, h, w, 3}) return RgbLayout::NHWC;
    if (dims == std::vector<uint32_t>{1, 3, h, w}) return RgbLayout::NCHW;
    return RgbLayout::Invalid;
}

// glReadPixels supplies tightly packed RGBA. Drop alpha without changing RGB.
inline void packRgb(const uint8_t* rgba, uint8_t* dst, size_t n, RgbLayout layout) {
    size_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        const auto p = vld4q_u8(rgba + 4*i);
        if (layout == RgbLayout::NHWC) {
            const uint8x16x3_t rgb = {{p.val[0], p.val[1], p.val[2]}};
            vst3q_u8(dst + 3*i, rgb);
        } else {
            for (size_t c=0; c<3; ++c) vst1q_u8(dst + c*n+i, p.val[c]);
        }
    }
#endif
    for (; i < n; ++i)
        for (size_t c=0; c<3; ++c)
            dst[layout == RgbLayout::NHWC ? 3*i+c : c*n+i] = rgba[4*i+c];
}
} // namespace pilivr_qnn
