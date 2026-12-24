#pragma once
#include <algorithm>

struct SourceTexSize {
    int w = 1920;
    int h = 1080;
};

inline SourceTexSize resolveSourceTexSize(int srcW, int srcH, int eyeW, int stereoMode, int maxTexSize = 4096) {
    (void)eyeW;
    (void)stereoMode;
    maxTexSize = std::clamp(maxTexSize > 0 ? maxTexSize : 4096, 512, 4096);
    const int capW = std::min(maxTexSize, 3840);
    const int capH = std::min(maxTexSize, 2160);
    if (srcW <= 0 || srcH <= 0) {
        srcW = 1920;
        srcH = 1080;
    }
    const float scale = (srcW > capW || srcH > capH)
        ? std::min(capW / float(srcW), capH / float(srcH))
        : 1.f;
    auto fit = [&](float v, int cap) {
        const int rounded = (static_cast<int>(v) + 1) & ~1;
        return std::clamp(rounded, 64, std::min(cap, maxTexSize));
    };
    return {fit(srcW * scale, capW), fit(srcH * scale, capH)};
}
