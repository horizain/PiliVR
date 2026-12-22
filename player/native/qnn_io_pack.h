#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pilivr_qnn {

// Standard ImageNet channel normalization constants (used by Depth-Anything V2).
inline constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float kImageNetStd[3]  = {0.229f, 0.224f, 0.225f};

enum class InputPackMode {
    Unsupported = 0,
    RawByteU8,      // Direct 0..255 RGB copy (UINT_8 or UFIXED_POINT_8 with scale≈1, offset=0)
    QuantizedU8,    // UFIXED_POINT_8 with scale/offset LUT (optional ImageNet norm)
    QuantizedU16,   // UFIXED_POINT_16 with scale/offset LUT (optional ImageNet norm)
    Float32,        // FLOAT_32 with [0,1] or ImageNet norm LUT
};

// Detects whether an 8-bit QNN input tensor expects raw 0..255 RGB bytes rather than
// normalized [0,1] / ImageNet-standardized floats. QAIRT 2.53 --custom_io models with
// ImageNet normalization folded into PatchEmbed conv1 expose either raw UINT_8 or
// UFIXED_POINT_8 with scale == 1.0 and offset == 0.
inline bool isRawByteU8Quant(bool isUint8Type, bool isUfixed8Type, float scale, int32_t offset) {
    if (isUint8Type) return true;
    if (isUfixed8Type && std::abs(scale - 1.0f) < 1e-4f && offset == 0) return true;
    return false;
}

inline void buildU8InputLut(uint8_t lut[3][256], bool rawByte, bool imageNetNorm,
                            float scale, int32_t offset) {
    if (rawByte) {
        for (int v = 0; v < 256; ++v) {
            lut[0][v] = lut[1][v] = lut[2][v] = static_cast<uint8_t>(v);
        }
        return;
    }
    const double invScale = (std::isfinite(scale) && scale > 0.f) ? (1.0 / double(scale)) : 255.0;
    const double bias = -double(offset) + 0.5;
    auto clampU8 = [](double x) -> uint8_t {
        if (!std::isfinite(x)) return 0;
        return static_cast<uint8_t>(std::clamp(std::floor(x), 0.0, 255.0));
    };
    if (imageNetNorm) {
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                const double f = (double(v) * (1.0 / 255.0) - double(kImageNetMean[c])) / double(kImageNetStd[c]);
                lut[c][v] = clampU8(f * invScale + bias);
            }
        }
    } else {
        for (int v = 0; v < 256; ++v) {
            const double f = double(v) * (1.0 / 255.0);
            const uint8_t q = clampU8(f * invScale + bias);
            lut[0][v] = lut[1][v] = lut[2][v] = q;
        }
    }
}

inline void buildU16InputLut(uint16_t lut[3][256], bool imageNetNorm,
                             float scale, int32_t offset) {
    const double invScale = (std::isfinite(scale) && scale > 0.f) ? (1.0 / double(scale)) : 65535.0;
    const double bias = -double(offset) + 0.5;
    auto clampU16 = [](double x) -> uint16_t {
        if (!std::isfinite(x)) return 0;
        return static_cast<uint16_t>(std::clamp(std::floor(x), 0.0, 65535.0));
    };
    if (imageNetNorm) {
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                const double f = (double(v) * (1.0 / 255.0) - double(kImageNetMean[c])) / double(kImageNetStd[c]);
                lut[c][v] = clampU16(f * invScale + bias);
            }
        }
    } else {
        for (int v = 0; v < 256; ++v) {
            const double f = double(v) * (1.0 / 255.0);
            const uint16_t q = clampU16(f * invScale + bias);
            lut[0][v] = lut[1][v] = lut[2][v] = q;
        }
    }
}

inline void buildF32InputLut(float lut[3][256], bool imageNetNorm) {
    if (imageNetNorm) {
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                lut[c][v] = (static_cast<float>(v) * (1.f / 255.f) - kImageNetMean[c]) / kImageNetStd[c];
            }
        }
    } else {
        for (int v = 0; v < 256; ++v) {
            const float f = static_cast<float>(v) * (1.f / 255.f);
            lut[0][v] = lut[1][v] = lut[2][v] = f;
        }
    }
}

inline void packRgbaToRawRgbU8(const uint8_t* rgba, uint8_t* dst, size_t pixelCount) {
    for (size_t i = 0; i < pixelCount; ++i) {
        const uint8_t* p = rgba + i * 4;
        dst[i * 3 + 0] = p[0];
        dst[i * 3 + 1] = p[1];
        dst[i * 3 + 2] = p[2];
    }
}

inline void packRgbaWithU8Lut(const uint8_t* rgba, uint8_t* dst, size_t pixelCount,
                              const uint8_t lut[3][256]) {
    for (size_t i = 0; i < pixelCount; ++i) {
        const uint8_t* p = rgba + i * 4;
        dst[i * 3 + 0] = lut[0][p[0]];
        dst[i * 3 + 1] = lut[1][p[1]];
        dst[i * 3 + 2] = lut[2][p[2]];
    }
}

inline void packRgbaWithU16Lut(const uint8_t* rgba, uint16_t* dst, size_t pixelCount,
                               const uint16_t lut[3][256]) {
    for (size_t i = 0; i < pixelCount; ++i) {
        const uint8_t* p = rgba + i * 4;
        dst[i * 3 + 0] = lut[0][p[0]];
        dst[i * 3 + 1] = lut[1][p[1]];
        dst[i * 3 + 2] = lut[2][p[2]];
    }
}

inline void packRgbaWithF32Lut(const uint8_t* rgba, float* dst, size_t pixelCount,
                               const float lut[3][256]) {
    for (size_t i = 0; i < pixelCount; ++i) {
        const uint8_t* p = rgba + i * 4;
        dst[i * 3 + 0] = lut[0][p[0]];
        dst[i * 3 + 1] = lut[1][p[1]];
        dst[i * 3 + 2] = lut[2][p[2]];
    }
}

inline void dequantizeU8(const uint8_t* src, float* dst, size_t count, float scale, int32_t offset) {
    const float off = static_cast<float>(offset);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<float>(src[i]) + off) * scale;
    }
}

inline void dequantizeU16(const uint16_t* src, float* dst, size_t count, float scale, int32_t offset) {
    const float off = static_cast<float>(offset);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<float>(src[i]) + off) * scale;
    }
}

inline bool validateIoElemCounts(int width, int height, size_t inElems, size_t outElems) {
    if (width <= 0 || height <= 0) return false;
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
    return (inElems == n * 3) && (outElems == n);
}

} // namespace pilivr_qnn
