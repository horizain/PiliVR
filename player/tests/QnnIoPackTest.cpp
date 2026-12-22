#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../native/qnn_io_pack.h"
#include "../native/qnn_rgb.h"

using namespace pilivr_qnn;

static int gFails = 0;
#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++gFails; \
    } \
} while (0)

static void testRawByteDetectionForStageADa2Mp() {
    // Case 1: QAIRT 2.53 --custom_io raw UINT_8
    CHECK(isRawByteU8Quant(true, false, 0.0f, 0), "UINT_8 must be detected as raw byte input");
    // Case 2: QAIRT 2.53 --custom_io UFIXED_POINT_8 with scale=1.0, offset=0 (ImageNet norm folded in conv1)
    CHECK(isRawByteU8Quant(false, true, 1.0f, 0), "UFIXED_POINT_8 scale=1 offset=0 must be detected as raw byte");
    CHECK(isRawByteU8Quant(false, true, 1.00001f, 0), "UFIXED_POINT_8 scale≈1 offset=0 must be detected as raw byte");
    // Case 3: Standard quantized UFIXED_POINT_8 (0..1 or ImageNet-normalized)
    CHECK(!isRawByteU8Quant(false, true, 1.0f / 255.0f, 0), "UFIXED_POINT_8 scale=1/255 is normalized, not raw byte");
    CHECK(!isRawByteU8Quant(false, true, 0.01865f, -114), "ImageNet-quantized UFIXED_POINT_8 is not raw byte");
    CHECK(!isRawByteU8Quant(false, true, 1.0f, -128), "Non-zero offset is not raw byte");
}

static void testRawBytePackingDoesNotCollapseTo012() {
    // Regression test for the critical bug where UFIXED_POINT_8 (scale=1, offset=0)
    // with imageNetNorm=true collapsed all 0..255 RGB values into {0, 1, 2}.
    uint8_t lut[3][256]{};
    const bool rawByte = isRawByteU8Quant(false, true, 1.0f, 0);
    buildU8InputLut(lut, rawByte, /*imageNetNorm=*/true, 1.0f, 0);

    const uint8_t rgba[12] = {
        0, 64, 128, 255,
        255, 192, 32, 255,
        17, 133, 244, 0,
    };
    uint8_t outDirect[9]{};
    uint8_t outLut[9]{};
    packRgbaToRawRgbU8(rgba, outDirect, 3);
    packRgbaWithU8Lut(rgba, outLut, 3, lut);

    const uint8_t expected[9] = {0, 64, 128, 255, 192, 32, 17, 133, 244};
    for (int i = 0; i < 9; ++i) {
        CHECK(outDirect[i] == expected[i], "direct raw byte mismatch at %d: %u vs %u", i, outDirect[i], expected[i]);
        CHECK(outLut[i] == expected[i], "LUT raw byte mismatch at %d: %u vs %u", i, outLut[i], expected[i]);
    }
}

static void testLegacyImageNetQuantizedU8Preserved() {
    // Standard DA2 UFIXED_POINT_8 with ImageNet range [-2.118, +2.640]
    const float scale = (2.640f - (-2.118f)) / 255.0f;
    const int32_t offset = -114;
    const bool rawByte = isRawByteU8Quant(false, true, scale, offset);
    CHECK(!rawByte, "legacy DA2 quantized input must not trigger rawByte");

    uint8_t lut[3][256]{};
    buildU8InputLut(lut, rawByte, /*imageNetNorm=*/true, scale, offset);
    // R=0 -> f=-0.485/0.229=-2.1179 -> q≈0; R=255 -> f=0.515/0.229=+2.2489 -> q≈234
    CHECK(lut[0][0] <= 2, "R=0 should quantize near 0, got %u", lut[0][0]);
    CHECK(lut[0][255] >= 225 && lut[0][255] <= 245, "R=255 should quantize near 234, got %u", lut[0][255]);
    CHECK(lut[0][128] > lut[0][0] && lut[0][128] < lut[0][255], "LUT must be strictly monotonic");
}

static void testU16AndF32ImageNetNormConsistency() {
    uint16_t lut16[3][256]{};
    float lut32[3][256]{};
    const float scale = 5.0f / 65535.0f;
    const int32_t offset = -30000;
    buildU16InputLut(lut16, /*imageNetNorm=*/true, scale, offset);
    buildF32InputLut(lut32, /*imageNetNorm=*/true);

    const uint8_t rgba[4] = {124, 116, 104, 255}; // near ImageNet mean (0.485, 0.456, 0.406)
    uint16_t out16[3]{};
    float out32[3]{};
    packRgbaWithU16Lut(rgba, out16, 1, lut16);
    packRgbaWithF32Lut(rgba, out32, 1, lut32);

    for (int c = 0; c < 3; ++c) {
        CHECK(std::abs(out32[c]) < 0.05f, "mean pixel F32 norm should be ~0, got %f", out32[c]);
        const float rec = (static_cast<float>(out16[c]) + static_cast<float>(offset)) * scale;
        CHECK(std::abs(rec - out32[c]) < 1e-3f, "U16 dequantized %f != F32 %f", rec, out32[c]);
    }
}

static void testElemCountValidationAndDequant() {
    // DA2-mp 448x252 and 518x294
    CHECK(validateIoElemCounts(448, 252, 448u * 252u * 3u, 448u * 252u), "448x252 dims should validate");
    CHECK(validateIoElemCounts(518, 294, 518u * 294u * 3u, 518u * 294u), "518x294 dims should validate");
    CHECK(!validateIoElemCounts(448, 252, 518u * 294u * 3u, 448u * 252u), "mismatched input dims must fail");
    CHECK(!validateIoElemCounts(448, 252, 448u * 252u * 3u, 518u * 294u), "mismatched output dims must fail");
    CHECK(!validateIoElemCounts(0, 252, 0, 0), "zero width must fail");

    const uint8_t u8[3] = {0, 128, 255};
    float out[3]{};
    dequantizeU8(u8, out, 3, 0.01f, -10);
    CHECK(std::abs(out[0] - (-0.10f)) < 1e-5f, "dequantU8[0] mismatch");
    CHECK(std::abs(out[1] - 1.18f) < 1e-5f, "dequantU8[1] mismatch");
    CHECK(std::abs(out[2] - 2.45f) < 1e-5f, "dequantU8[2] mismatch");
}

static void testFusedLayouts() {
    for (auto w : {448u, 518u, 17u}) {
        const unsigned h = w == 448 ? 252 : w == 518 ? 294 : 1;
        const size_t n = w * h;
        std::vector<uint8_t> rgba(4*n), expected(3*n), actual(3*n);
        for (size_t i=0; i<rgba.size(); ++i) rgba[i]=uint8_t(i*13+7);
        packRgbaToRawRgbU8(rgba.data(),expected.data(),n);
        packRgb(rgba.data(),actual.data(),n,rgbLayout({1,h,w,3},w,h));
        CHECK(actual == expected, "Fused NHWC mismatch at %u", w);
        packRgb(rgba.data(),actual.data(),n,rgbLayout({1,3,h,w},w,h));
        for (size_t i=0; i<n; ++i) for (size_t c=0; c<3; ++c)
            CHECK(actual[n*c+i]==expected[i*3+c],"Fused planar mismatch at %zu",i);
        CHECK(rgbLayout({1,w,h,3},w,h)==RgbLayout::Invalid,"Reject swapped axes");
    }
}

int main() {
    testFusedLayouts();
    testRawByteDetectionForStageADa2Mp();
    testRawBytePackingDoesNotCollapseTo012();
    testLegacyImageNetQuantizedU8Preserved();
    testU16AndF32ImageNetNormConsistency();
    testElemCountValidationAndDequant();
    if (gFails == 0) {
        std::printf("QnnIoPackTest: ALL 6 TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "QnnIoPackTest: %d failure(s)\n", gFails);
    return 1;
}
