#include "bg_motion_fit.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using pilivr::BgAffine2D;
using pilivr::BgMotionFitConfig;
using pilivr::applyBgAffine;
using pilivr::chainBgAffine;
using pilivr::fitBgAffineFromFlow;
using pilivr::invertBgAffine;

constexpr int FW = 120;
constexpr int FH = 67;
constexpr float REF_W = 960.f;
constexpr float REF_H = 536.f;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool near(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

BgAffine2D makePixelAffineUv(float r00, float r01, float r10, float r11, float panX, float panY) {
    BgAffine2D m;
    m.a00 = r00;
    m.a01 = r01 * REF_H / REF_W;
    m.a10 = r10 * REF_W / REF_H;
    m.a11 = r11;
    const float cx = 0.5f * REF_W, cy = 0.5f * REF_H;
    m.tx = (cx + panX - r00 * cx - r01 * cy) / REF_W;
    m.ty = (cy + panY - r10 * cx - r11 * cy) / REF_H;
    return m;
}

void synthAffineFlow(const BgAffine2D& gt, std::vector<float>& flow) {
    flow.assign(static_cast<size_t>(FW) * FH * 2, 0.f);
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < FW; ++x) {
            const float u = (x + 0.5f) / FW;
            const float v = (y + 0.5f) / FH;
            float ou = 0.f, ov = 0.f;
            applyBgAffine(gt, u, v, ou, ov);
            const size_t i = (static_cast<size_t>(y) * FW + x) * 2;
            flow[i] = (ou - u) * REF_W;
            flow[i + 1] = (ov - v) * REF_H;
        }
    }
}

void testStaticWithFastForeground() {
    std::vector<float> flow(static_cast<size_t>(FW) * FH * 2, 0.f);
    std::vector<float> depth(static_cast<size_t>(FW) * FH, 0.35f);
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < FW; ++x) {
            const size_t idx = static_cast<size_t>(y) * FW + x;
            if (x < 48) {  // 40% of area walking at +14 px/f, same depth as bg
                flow[idx * 2] = 14.f;
                flow[idx * 2 + 1] = 0.f;
            }
        }
    }
    const BgAffine2D m = fitBgAffineFromFlow(flow.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(m.valid, "test1: expected valid");
    require(m.tier == 0, "test1: expected tier 0 (Identity), got " + std::to_string(m.tier));
    float maxErr = 0.f;
    for (float u : {0.f, 0.25f, 0.5f, 1.f}) {
        for (float v : {0.f, 0.3f, 1.f}) {
            float ou = 0.f, ov = 0.f;
            applyBgAffine(m, u, v, ou, ov);
            maxErr = std::max(maxErr, std::hypot((ou - u) * REF_W, (ov - v) * REF_H));
        }
    }
    require(maxErr < 1e-4f, "test1: identity warp error too high: " + std::to_string(maxErr));

    // Also exercise depth-based foreground rejection with smooth depth jump.
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < 48; ++x) depth[static_cast<size_t>(y) * FW + x] = 0.50f;
    }
    const BgAffine2D md = fitBgAffineFromFlow(flow.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(md.valid && md.tier == 0, "test1: depth-filtered foreground still identity");
}

void testPanTranslation() {
    std::vector<float> flow(static_cast<size_t>(FW) * FH * 2, 0.f);
    std::vector<float> depth(static_cast<size_t>(FW) * FH, 0.30f);
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < FW; ++x) {
            const size_t idx = static_cast<size_t>(y) * FW + x;
            if (x >= 78) {  // 35% walking foreground
                flow[idx * 2] = 10.f;
                flow[idx * 2 + 1] = 0.f;
                depth[idx] = 0.50f;
            } else {
                flow[idx * 2] = -6.f;
                flow[idx * 2 + 1] = 2.f;
            }
        }
    }
    const BgAffine2D m = fitBgAffineFromFlow(flow.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(m.valid && m.tier == 1, "test2: expected tier 1, got " + std::to_string(m.tier));
    require(near(m.tx * REF_W, -6.f, 0.15f) && near(m.ty * REF_H, 2.f, 0.15f),
            "test2: recovered translation off: tx=" + std::to_string(m.tx * REF_W) +
            " ty=" + std::to_string(m.ty * REF_H));
    require(near(m.a00, 1.f, 1e-5f) && near(m.a11, 1.f, 1e-5f) &&
            near(m.a01, 0.f, 1e-5f) && near(m.a10, 0.f, 1e-5f),
            "test2: translation tier must have identity linear part");
}

void testZoomRotateWithHudAndForeground() {
    const float theta = 1.2f * 3.14159265358979323846f / 180.f;
    const float s = 1.03f, c = std::cos(theta) * s, sn = std::sin(theta) * s;
    const BgAffine2D gt = makePixelAffineUv(c, -sn, sn, c, -3.f, 1.5f);
    std::vector<float> flow;
    synthAffineFlow(gt, flow);

    const int dw = 240, dh = 134;  // exercise non-1:1 depth/mask resolution
    std::vector<float> depth(static_cast<size_t>(dw) * dh, 0.30f);
    std::vector<uint8_t> mask(static_cast<size_t>(dw) * dh, 0);

    // Walking foreground on left ~25% of frame, distinct depth and flow.
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < 60; ++x) {
            const size_t idx = static_cast<size_t>(y) * dw + x;
            depth[idx] = 0.55f;
        }
    }
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < 30; ++x) {
            const size_t fidx = (static_cast<size_t>(y) * FW + x) * 2;
            flow[fidx] += 11.f;
            flow[fidx + 1] -= 5.f;
        }
    }
    // Corrupted HUD overlay box (top-right).
    for (int y = 8; y < 34; ++y) {
        for (int x = 150; x < 228; ++x) {
            mask[static_cast<size_t>(y) * dw + x] = 255;
            depth[static_cast<size_t>(y) * dw + x] = 0.90f;
        }
    }
    for (int y = 4; y < 17; ++y) {
        for (int x = 75; x < 114; ++x) {
            const size_t fidx = (static_cast<size_t>(y) * FW + x) * 2;
            flow[fidx] = 80.f;
            flow[fidx + 1] = -70.f;
        }
    }

    const BgAffine2D m = fitBgAffineFromFlow(flow.data(), nullptr, FW, FH, depth.data(), dw, dh, mask.data());
    require(m.valid && m.tier == 2, "test3: expected tier 2 (Affine), got " + std::to_string(m.tier));

    const float corners[][2] = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}, {1.f, 1.f}, {0.5f, 0.5f}};
    float maxCornerErr = 0.f;
    for (const auto& pt : corners) {
        float ou = 0.f, ov = 0.f, gu = 0.f, gv = 0.f;
        applyBgAffine(m, pt[0], pt[1], ou, ov);
        applyBgAffine(gt, pt[0], pt[1], gu, gv);
        maxCornerErr = std::max(maxCornerErr, std::hypot((ou - gu) * REF_W, (ov - gv) * REF_H));
    }
    require(maxCornerErr < 0.25f, "test3: corner warp error too high: " + std::to_string(maxCornerErr));
}

void testCorruptInputs() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> depth(static_cast<size_t>(FW) * FH, 0.3f);

    // (a) All NaN flows.
    std::vector<float> flowNan(static_cast<size_t>(FW) * FH * 2, nan);
    BgAffine2D r = fitBgAffineFromFlow(flowNan.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(!r.valid && r.tier == 0 && near(r.a00, 1.f, 0.f) && near(r.tx, 0.f, 0.f),
            "test4a: all-NaN should return invalid identity");

    // (b) Sparse valid samples below minTransInliers.
    std::vector<float> flowSparse = flowNan;
    for (int i = 0; i < 12; ++i) {
        flowSparse[i * 2] = -6.f;
        flowSparse[i * 2 + 1] = 2.f;
    }
    r = fitBgAffineFromFlow(flowSparse.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(!r.valid && r.tier == 0, "test4b: sparse valid samples should be invalid");

    // (c) FB-inconsistent flow rejected everywhere.
    std::vector<float> flowP(static_cast<size_t>(FW) * FH * 2, 0.f);
    std::vector<float> flowO(static_cast<size_t>(FW) * FH * 2, 0.f);
    for (size_t i = 0; i < static_cast<size_t>(FW) * FH; ++i) {
        flowP[i * 2] = -6.f;
        flowP[i * 2 + 1] = 2.f;
        flowO[i * 2] = 45.f;
        flowO[i * 2 + 1] = -30.f;
    }
    r = fitBgAffineFromFlow(flowP.data(), flowO.data(), FW, FH, depth.data(), FW, FH);
    require(!r.valid && r.tier == 0, "test4c: FB-inconsistent flow should be invalid");

    // (d) Huge out-of-range flow above maxFlowPx.
    for (size_t i = 0; i < static_cast<size_t>(FW) * FH; ++i) {
        flowP[i * 2] = 400.f;
        flowP[i * 2 + 1] = -300.f;
    }
    r = fitBgAffineFromFlow(flowP.data(), nullptr, FW, FH, depth.data(), FW, FH);
    require(!r.valid && r.tier == 0, "test4d: huge flow should be invalid");

    // (e) Null flow pointer and degenerate dimensions.
    r = fitBgAffineFromFlow(nullptr, nullptr, FW, FH, depth.data(), FW, FH);
    require(!r.valid && r.tier == 0, "test4e: null flow should be invalid");
}

void testChainAndInvert() {
    const float t1 = 0.4f * 3.14159265358979323846f / 180.f;
    BgAffine2D m1 = makePixelAffineUv(1.f, 0.f, 0.f, 1.f, -5.5f, 3.25f);
    BgAffine2D m2 = makePixelAffineUv(std::cos(t1) * 1.012f, -std::sin(t1) * 1.012f,
                                            std::sin(t1) * 1.012f, std::cos(t1) * 1.012f, 2.0f, -1.75f);
    BgAffine2D m3 = makePixelAffineUv(0.985f, 0.006f, -0.004f, 1.018f, -1.2f, 4.1f);
    m1.tier = 1; m2.tier = 2; m3.tier = 1;
    m1.inliers = 900; m2.inliers = 700; m3.inliers = 500;

    const BgAffine2D fwd12 = chainBgAffine(m1, m2);
    const BgAffine2D fwd123 = chainBgAffine(fwd12, m3);
    require(fwd123.tier == 2 && fwd123.valid, "test5: chained metadata mismatch");

    const BgAffine2D inv1 = invertBgAffine(m1);
    const BgAffine2D inv2 = invertBgAffine(m2);
    const BgAffine2D inv3 = invertBgAffine(m3);
    const BgAffine2D invChain = chainBgAffine(chainBgAffine(inv3, inv2), inv1);

    float maxChainErr = 0.f, maxRoundTrip = 0.f;
    for (int iy = 0; iy <= 10; ++iy) {
        for (int ix = 0; ix <= 10; ++ix) {
            const float u = ix * 0.1f, v = iy * 0.1f;
            float u1 = 0.f, v1 = 0.f, u2 = 0.f, v2 = 0.f, u3 = 0.f, v3 = 0.f;
            float uc = 0.f, vc = 0.f;
            applyBgAffine(m1, u, v, u1, v1);
            applyBgAffine(m2, u1, v1, u2, v2);
            applyBgAffine(m3, u2, v2, u3, v3);
            applyBgAffine(fwd123, u, v, uc, vc);
            maxChainErr = std::max(maxChainErr, std::hypot(uc - u3, vc - v3));

            float ru = 0.f, rv = 0.f;
            applyBgAffine(invChain, u3, v3, ru, rv);
            maxRoundTrip = std::max(maxRoundTrip, std::hypot(ru - u, rv - v));

            // Single-matrix inverse round trip.
            const BgAffine2D invM2 = invertBgAffine(m2);
            float mu = 0.f, mv = 0.f, bu = 0.f, bv = 0.f;
            applyBgAffine(m2, u, v, mu, mv);
            applyBgAffine(invM2, mu, mv, bu, bv);
            maxRoundTrip = std::max(maxRoundTrip, std::hypot(bu - u, bv - v));
        }
    }
    require(maxChainErr < 1e-4f, "test5: 3-step chain mismatch: " + std::to_string(maxChainErr));
    require(maxRoundTrip < 1e-4f, "test5: invert round-trip mismatch: " + std::to_string(maxRoundTrip));

    BgAffine2D bad = m1;
    bad.valid = false;
    require(!chainBgAffine(bad, m2).valid, "test5: chain must propagate invalid flag");

    BgAffine2D singular = BgAffine2D::identity();
    singular.a00 = 0.5f; singular.a01 = 1.0f;
    singular.a10 = 1.0f; singular.a11 = 2.0f;  // det = 0
    const BgAffine2D invSing = invertBgAffine(singular);
    require(!invSing.valid && near(invSing.a00, 1.f, 1e-6f) && near(invSing.tx, 0.f, 1e-6f),
            "test5: singular inverse must return invalid identity");

    BgAffine2D tinyDet = BgAffine2D::identity();
    tinyDet.a00 = 1e-4f; tinyDet.a11 = 1e-4f;  // det = 1e-8 < 1e-6
    require(!invertBgAffine(tinyDet).valid, "test5: |det| < 1e-6 must return invalid");
}

void testPureRotationZoomZeroPanWithFb() {
    const float theta = 1.5f * 3.14159265358979323846f / 180.f;
    const float s = 1.025f, c = std::cos(theta) * s, sn = std::sin(theta) * s;
    BgAffine2D gt = BgAffine2D::identity();
    gt.a00 = c;
    gt.a01 = -sn * REF_H / REF_W;
    gt.a10 = sn * REF_W / REF_H;
    gt.a11 = c;
    const float cx = 0.5f * REF_W, cy = 0.5f * REF_H;
    gt.tx = (cx - gt.a00 * cx - gt.a01 * cy) / REF_W;
    gt.ty = (cy - gt.a10 * cx - gt.a11 * cy) / REF_H;

    std::vector<float> flow;
    synthAffineFlow(gt, flow);
    const BgAffine2D invGt = invertBgAffine(gt);
    std::vector<float> flowO(static_cast<size_t>(FW) * FH * 2, 0.f);
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < FW; ++x) {
            const float u = (x + 0.5f) / FW, v = (y + 0.5f) / FH;
            float su = 0.f, sv = 0.f;
            applyBgAffine(invGt, u, v, su, sv);
            const size_t i = (static_cast<size_t>(y) * FW + x) * 2;
            flowO[i] = (su - u) * REF_W;
            flowO[i + 1] = (sv - v) * REF_H;
        }
    }

    // 20% fast foreground (leftmost 24 of 120 columns).
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < 24; ++x) {
            const size_t i = (static_cast<size_t>(y) * FW + x) * 2;
            flow[i] += 18.f;
            flow[i + 1] -= 9.f;
        }
    }

    const BgAffine2D m = fitBgAffineFromFlow(flow.data(), flowO.data(), FW, FH, nullptr, 0, 0);
    require(m.valid && m.tier == 2,
            "test6: expected valid tier 2 for pure centered rot+zoom, got valid=" +
            std::to_string(m.valid) + " tier=" + std::to_string(m.tier));

    const float corners[][2] = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}, {1.f, 1.f}, {0.5f, 0.5f}};
    float maxCornerErr = 0.f;
    for (const auto& pt : corners) {
        float ou = 0.f, ov = 0.f, gu = 0.f, gv = 0.f;
        applyBgAffine(m, pt[0], pt[1], ou, ov);
        applyBgAffine(gt, pt[0], pt[1], gu, gv);
        maxCornerErr = std::max(maxCornerErr, std::hypot((ou - gu) * REF_W, (ov - gv) * REF_H));
    }
    require(maxCornerErr < 0.25f, "test6: corner warp error too high: " + std::to_string(maxCornerErr));
}

float rotZoomFlowX(float u, float v) {
    return 40.f + 2.f * std::sin(6.2831853f * v) + 0.5f * std::cos(6.2831853f * u);
}

float rotZoomFlowY(float u, float v) {
    return -6.f + 1.5f * std::cos(6.2831853f * u) + 0.5f * std::sin(6.2831853f * v);
}

void testSpatiallyVaryingFbConsistency() {
    std::vector<float> flowP(static_cast<size_t>(FW) * FH * 2, 0.f);
    std::vector<float> flowO(static_cast<size_t>(FW) * FH * 2, 0.f);
    for (int y = 0; y < FH; ++y) {
        for (int x = 0; x < FW; ++x) {
            const size_t i = (static_cast<size_t>(y) * FW + x) * 2;
            flowP[i] = rotZoomFlowX((x + 0.5f) / FW, (y + 0.5f) / FH);
            flowP[i + 1] = rotZoomFlowY((x + 0.5f) / FW, (y + 0.5f) / FH);
        }
    }
    // True dst->src flow in dst coords: invert src->dst mapping at each dst grid center.
    for (int j = 0; j < FH; ++j) {
        for (int i = 0; i < FW; ++i) {
            const float ud = (i + 0.5f) / FW, vd = (j + 0.5f) / FH;
            float us = ud, vs = vd;
            for (int it = 0; it < 20; ++it) {
                us = ud - rotZoomFlowX(us, vs) / REF_W;
                vs = vd - rotZoomFlowY(us, vs) / REF_H;
            }
            const size_t k = (static_cast<size_t>(j) * FW + i) * 2;
            flowO[k] = (us - ud) * REF_W;
            flowO[k + 1] = (vs - vd) * REF_H;
        }
    }

    const BgAffine2D mTrue = fitBgAffineFromFlow(flowP.data(), flowO.data(), FW, FH, nullptr, 0, 0);
    require(mTrue.valid && mTrue.inliers > (FW * FH) * 9 / 10,
            "test7a: true displaced opposite flow should pass FB, inliers=" + std::to_string(mTrue.inliers));

    // Corrupt opposite flow inside a dst-only box [25,35) x [0,FH). Source pixels x in [21,23]
    // have source taps in [21,24] (clean) but displaced target taps in [26,29] (corrupted).
    std::vector<float> flowOCorrupt = flowO;
    for (int j = 0; j < FH; ++j) {
        for (int i = 25; i < 35; ++i) {
            flowOCorrupt[(static_cast<size_t>(j) * FW + i) * 2] += 25.f;
        }
    }
    const BgAffine2D mCorrupt = fitBgAffineFromFlow(flowP.data(), flowOCorrupt.data(), FW, FH, nullptr, 0, 0);
    const int bandSamples = 3 * 48;  // x in [21,23], y in [10,57]
    require(mCorrupt.inliers <= mTrue.inliers - bandSamples,
            "test7b: corrupt flowOppositeXY at displaced target not rejected: inliers=" +
            std::to_string(mCorrupt.inliers) + " vs true=" + std::to_string(mTrue.inliers));

    // NaN in one tap (oy) at the displaced target footprint must reject dependent samples.
    std::vector<float> flowONan = flowO;
    const size_t nanIdx = (static_cast<size_t>(20) * FW + 26) * 2;
    flowONan[nanIdx + 1] = std::numeric_limits<float>::quiet_NaN();
    const BgAffine2D mNan = fitBgAffineFromFlow(flowP.data(), flowONan.data(), FW, FH, nullptr, 0, 0);
    require(mNan.inliers < mTrue.inliers && mNan.inliers >= mTrue.inliers - 40,
            "test7c: NaN opposite tap at displaced target not handled: inliers=" + std::to_string(mNan.inliers));

    // Sign-flipped (corrupt) opposite flow fails FB everywhere.
    std::vector<float> flowOSign(static_cast<size_t>(FW) * FH * 2, 0.f);
    for (size_t i = 0; i < static_cast<size_t>(FW) * FH; ++i) {
        flowOSign[i * 2] = flowP[i * 2];
        flowOSign[i * 2 + 1] = flowP[i * 2 + 1];
    }
    const BgAffine2D mSign = fitBgAffineFromFlow(flowP.data(), flowOSign.data(), FW, FH, nullptr, 0, 0);
    require(!mSign.valid && mSign.inliers == 0,
            "test7d: sign-flipped opposite flow must be rejected, inliers=" + std::to_string(mSign.inliers));

    std::vector<float> empty;
    require(pilivr::bgMedianComponent(empty) == 0.f, "test7e: bgMedianComponent(empty) must return 0");
}

}  // namespace

int main() {
    try {
        testStaticWithFastForeground();
        std::printf("[1] static camera + 40%% fast foreground -> PASS\n");
        testPanTranslation();
        std::printf("[2] pure camera pan + walking foreground -> PASS\n");
        testZoomRotateWithHudAndForeground();
        std::printf("[3] zoom + rotation + walking fg + HUD overlay -> PASS\n");
        testCorruptInputs();
        std::printf("[4] corrupt / NaN / FB-inconsistent flow -> PASS\n");
        testChainAndInvert();
        std::printf("[5] chainBgAffine + invertBgAffine round-trip -> PASS\n");
        testPureRotationZoomZeroPanWithFb();
        std::printf("[6] pure centered rotation +1.5 deg & zoom 1.025x (zero pan) + 20%% fg + FB -> PASS\n");
        testSpatiallyVaryingFbConsistency();
        std::printf("[7] spatially varying displaced FB consistency -> PASS\n");
        std::printf("All BgMotionFit tests passed.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
