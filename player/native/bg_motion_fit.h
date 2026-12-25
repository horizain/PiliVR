#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pilivr {

struct BgAffine2D {
    float a00 = 1.f, a01 = 0.f, tx = 0.f;
    float a10 = 0.f, a11 = 1.f, ty = 0.f;
    bool valid = true;
    int tier = 0;
    int inliers = 0;
    float rmsErrPx = 0.f;

    static BgAffine2D identity() { return BgAffine2D{}; }
};

inline void applyBgAffine(const BgAffine2D& m, float u, float v, float& ou, float& ov) {
    ou = m.a00 * u + m.a01 * v + m.tx;
    ov = m.a10 * u + m.a11 * v + m.ty;
}

inline BgAffine2D chainBgAffine(const BgAffine2D& first, const BgAffine2D& second) {
    BgAffine2D out;
    out.a00 = second.a00 * first.a00 + second.a01 * first.a10;
    out.a01 = second.a00 * first.a01 + second.a01 * first.a11;
    out.tx = second.a00 * first.tx + second.a01 * first.ty + second.tx;
    out.a10 = second.a10 * first.a00 + second.a11 * first.a10;
    out.a11 = second.a10 * first.a01 + second.a11 * first.a11;
    out.ty = second.a10 * first.tx + second.a11 * first.ty + second.ty;
    out.valid = first.valid && second.valid;
    out.tier = std::max(first.tier, second.tier);
    out.inliers = std::min(first.inliers, second.inliers);
    out.rmsErrPx = first.rmsErrPx + second.rmsErrPx;
    return out;
}

inline BgAffine2D invertBgAffine(const BgAffine2D& m) {
    const float det = m.a00 * m.a11 - m.a01 * m.a10;
    if (!std::isfinite(det) || std::fabs(det) < 1e-6f) {
        BgAffine2D bad = BgAffine2D::identity();
        bad.valid = false;
        return bad;
    }
    const float invDet = 1.f / det;
    BgAffine2D out;
    out.a00 = m.a11 * invDet;
    out.a01 = -m.a01 * invDet;
    out.a10 = -m.a10 * invDet;
    out.a11 = m.a00 * invDet;
    out.tx = -(out.a00 * m.tx + out.a01 * m.ty);
    out.ty = -(out.a10 * m.tx + out.a11 * m.ty);
    out.valid = m.valid;
    out.tier = m.tier;
    out.inliers = m.inliers;
    out.rmsErrPx = m.rmsErrPx;
    return out;
}

struct BgMotionFitConfig {
    float fbMaxBasePx = 2.2f, fbMaxSlope = 0.10f;
    float maxFlowPx = 96.f;
    float maxDepthGrad = 0.020f;
    float fgDepthMargin = 0.045f;
    float outlierTolPx = 3.5f;
    int minTransInliers = 40, minAffineInliers = 120;
    float transImproveRatio = 0.85f, transImproveMinPx = 0.12f;
    float affineImproveRatio = 0.85f, affineImproveMinPx = 0.08f;
};

inline float bgMedianComponent(std::vector<float>& vals) {
    if (vals.empty()) return 0.f;
    const size_t n = vals.size();
    const size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    if (n % 2 == 1) return vals[mid];
    const float hi = vals[mid];
    std::nth_element(vals.begin(), vals.begin() + (mid - 1), vals.begin() + mid);
    return 0.5f * (vals[mid - 1] + hi);
}

inline bool solveBg3x3(double a[3][4]) {
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
        }
        if (std::fabs(a[pivot][col]) < 1e-12) return false;
        if (pivot != col) {
            for (int c = col; c < 4; ++c) std::swap(a[pivot][c], a[col][c]);
        }
        const double invP = 1.0 / a[col][col];
        for (int c = col; c < 4; ++c) a[col][c] *= invP;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = col; c < 4; ++c) a[r][c] -= f * a[col][c];
        }
    }
    return true;
}

// flowPrimaryXY is src->dst flow in 960x536 px units, indexed at src pixel (x, y).
// flowOppositeXY is dst->src flow indexed in dst coords, bilinearly sampled at the displaced target.
inline BgAffine2D fitBgAffineFromFlow(const float* flowPrimaryXY,
                                     const float* flowOppositeXY,
                                     int fw, int fh,
                                     const float* depth, int dw, int dh,
                                     const uint8_t* overlayMask = nullptr,
                                     const BgMotionFitConfig& cfg = {}) {
    auto invalidIdentity = [](int inliers, float rms) {
        BgAffine2D r = BgAffine2D::identity();
        r.valid = false;
        r.inliers = inliers;
        r.rmsErrPx = rms;
        return r;
    };
    if (flowPrimaryXY == nullptr || fw <= 0 || fh <= 0) {
        return invalidIdentity(0, 0.f);
    }

    float p55 = 0.f;
    bool haveP55 = false;
    if (depth != nullptr && dw > 0 && dh > 0) {
        std::vector<float> depths;
        depths.reserve(static_cast<size_t>(dw) * static_cast<size_t>(dh));
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(dw) + static_cast<size_t>(x);
                if (overlayMask != nullptr && overlayMask[idx] >= 128) continue;
                const float d = depth[idx];
                if (std::isfinite(d)) depths.push_back(d);
            }
        }
        if (!depths.empty()) {
            const size_t k = static_cast<size_t>(0.55 * static_cast<double>(depths.size() - 1));
            std::nth_element(depths.begin(), depths.begin() + k, depths.end());
            p55 = depths[k];
            haveP55 = true;
        }
    }

    std::vector<float> bgX, bgY, posU, posV;
    const size_t maxSamples = static_cast<size_t>(fw) * static_cast<size_t>(fh);
    bgX.reserve(maxSamples);
    bgY.reserve(maxSamples);
    posU.reserve(maxSamples);
    posV.reserve(maxSamples);

    for (int y = 0; y < fh; ++y) {
        for (int x = 0; x < fw; ++x) {
            const size_t fidx = (static_cast<size_t>(y) * static_cast<size_t>(fw) + static_cast<size_t>(x)) * 2;
            const float fx = flowPrimaryXY[fidx];
            const float fy = flowPrimaryXY[fidx + 1];
            if (!std::isfinite(fx) || !std::isfinite(fy)) continue;
            const float fmag = std::hypot(fx, fy);
            if (fmag > cfg.maxFlowPx) continue;

            if (flowOppositeXY != nullptr) {
                const float bx = (static_cast<float>(x) + 0.5f) + fx * (static_cast<float>(fw) / 960.f) - 0.5f;
                const float by = (static_cast<float>(y) + 0.5f) + fy * (static_cast<float>(fh) / 536.f) - 0.5f;
                if (bx < 0.f || by < 0.f || bx > static_cast<float>(fw - 1) || by > static_cast<float>(fh - 1)) continue;
                const int x0 = static_cast<int>(std::floor(bx));
                const int y0 = static_cast<int>(std::floor(by));
                const int x1 = std::min(x0 + 1, fw - 1);
                const int y1 = std::min(y0 + 1, fh - 1);
                const float tx = bx - static_cast<float>(x0);
                const float ty = by - static_cast<float>(y0);
                const size_t i00 = (static_cast<size_t>(y0) * fw + x0) * 2;
                const size_t i10 = (static_cast<size_t>(y0) * fw + x1) * 2;
                const size_t i01 = (static_cast<size_t>(y1) * fw + x0) * 2;
                const size_t i11 = (static_cast<size_t>(y1) * fw + x1) * 2;
                const float ox00 = flowOppositeXY[i00], oy00 = flowOppositeXY[i00 + 1];
                const float ox10 = flowOppositeXY[i10], oy10 = flowOppositeXY[i10 + 1];
                const float ox01 = flowOppositeXY[i01], oy01 = flowOppositeXY[i01 + 1];
                const float ox11 = flowOppositeXY[i11], oy11 = flowOppositeXY[i11 + 1];
                if (!std::isfinite(ox00) || !std::isfinite(oy00) ||
                    !std::isfinite(ox10) || !std::isfinite(oy10) ||
                    !std::isfinite(ox01) || !std::isfinite(oy01) ||
                    !std::isfinite(ox11) || !std::isfinite(oy11)) continue;
                const float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty);
                const float w01 = (1.f - tx) * ty, w11 = tx * ty;
                const float ox = w00 * ox00 + w10 * ox10 + w01 * ox01 + w11 * ox11;
                const float oy = w00 * oy00 + w10 * oy10 + w01 * oy01 + w11 * oy11;
                const float fbErr = std::hypot(fx + ox, fy + oy);
                const float fbTol = cfg.fbMaxBasePx + cfg.fbMaxSlope * (fmag + std::hypot(ox, oy));
                if (fbErr > fbTol) continue;
            }

            if (depth != nullptr && dw > 0 && dh > 0) {
                const int dx = std::min(dw - 1, static_cast<int>((static_cast<float>(x) + 0.5f) * dw / fw));
                const int dy = std::min(dh - 1, static_cast<int>((static_cast<float>(y) + 0.5f) * dh / fh));
                const size_t didx = static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx);
                if (overlayMask != nullptr && overlayMask[didx] >= 128) continue;
                const float d = depth[didx];
                if (!std::isfinite(d)) continue;
                if (haveP55 && d > p55 + cfg.fgDepthMargin) continue;

                const int xl = std::max(0, dx - 1), xr = std::min(dw - 1, dx + 1);
                const int yu = std::max(0, dy - 1), yd = std::min(dh - 1, dy + 1);
                const float dl = depth[static_cast<size_t>(dy) * dw + xl];
                const float dr = depth[static_cast<size_t>(dy) * dw + xr];
                const float du = depth[static_cast<size_t>(yu) * dw + dx];
                const float dd = depth[static_cast<size_t>(yd) * dw + dx];
                float grad = 0.f;
                if (std::isfinite(dl)) grad = std::max(grad, std::fabs(d - dl));
                if (std::isfinite(dr)) grad = std::max(grad, std::fabs(d - dr));
                if (std::isfinite(du)) grad = std::max(grad, std::fabs(d - du));
                if (std::isfinite(dd)) grad = std::max(grad, std::fabs(d - dd));
                if (grad > cfg.maxDepthGrad) continue;
            }

            bgX.push_back(fx);
            bgY.push_back(fy);
            posU.push_back((static_cast<float>(x) + 0.5f) / static_cast<float>(fw));
            posV.push_back((static_cast<float>(y) + 0.5f) / static_cast<float>(fh));
        }
    }

    if (bgX.size() < static_cast<size_t>(cfg.minTransInliers)) {
        return invalidIdentity(static_cast<int>(bgX.size()), 0.f);
    }

    std::vector<float> mx = bgX, my = bgY;
    const float tx0 = bgMedianComponent(mx);
    const float ty0 = bgMedianComponent(my);

    std::vector<float> inFx, inFy, inU, inV;
    inFx.reserve(bgX.size());
    inFy.reserve(bgX.size());
    inU.reserve(bgX.size());
    inV.reserve(bgX.size());
    double sumFx = 0.0, sumFy = 0.0, sumSqId = 0.0;
    for (size_t i = 0; i < bgX.size(); ++i) {
        const float rx = bgX[i] - tx0, ry = bgY[i] - ty0;
        if (std::hypot(rx, ry) <= cfg.outlierTolPx) {
            inFx.push_back(bgX[i]);
            inFy.push_back(bgY[i]);
            inU.push_back(posU[i]);
            inV.push_back(posV[i]);
            sumFx += bgX[i];
            sumFy += bgY[i];
            sumSqId += static_cast<double>(bgX[i]) * bgX[i] + static_cast<double>(bgY[i]) * bgY[i];
        }
    }

    const int inliers = static_cast<int>(inFx.size());
    if (inliers < cfg.minTransInliers) {
        return invalidIdentity(inliers, 0.f);
    }

    const double invN = 1.0 / static_cast<double>(inliers);
    const float rmsId = std::sqrt(static_cast<float>(sumSqId * invN));
    const double meanFx = sumFx * invN, meanFy = sumFy * invN;
    double sumSqTrans = 0.0;
    for (int i = 0; i < inliers; ++i) {
        const double ex = static_cast<double>(inFx[i]) - meanFx;
        const double ey = static_cast<double>(inFy[i]) - meanFy;
        sumSqTrans += ex * ex + ey * ey;
    }
    const float rmsTrans = std::sqrt(static_cast<float>(sumSqTrans * invN));

    BgAffine2D result = BgAffine2D::identity();
    result.valid = true;
    result.inliers = inliers;
    result.tier = 0;
    result.rmsErrPx = rmsId;

    if (rmsTrans < rmsId * cfg.transImproveRatio - cfg.transImproveMinPx) {
        result.tier = 1;
        result.tx = static_cast<float>(meanFx) / 960.f;
        result.ty = static_cast<float>(meanFy) / 536.f;
        result.rmsErrPx = rmsTrans;
    }

    if (inliers >= cfg.minAffineInliers) {
        double ata00 = static_cast<double>(inliers), ata01 = 0.0, ata02 = 0.0;
        double ata11 = 0.0, ata12 = 0.0, ata22 = 0.0;
        double atb0x = sumFx, atb1x = 0.0, atb2x = 0.0;
        double atb0y = sumFy, atb1y = 0.0, atb2y = 0.0;
        for (int i = 0; i < inliers; ++i) {
            const double du = static_cast<double>(inU[i]) - 0.5;
            const double dv = static_cast<double>(inV[i]) - 0.5;
            ata01 += du;
            ata02 += dv;
            ata11 += du * du;
            ata12 += du * dv;
            ata22 += dv * dv;
            atb1x += du * inFx[i];
            atb2x += dv * inFx[i];
            atb1y += du * inFy[i];
            atb2y += dv * inFy[i];
        }
        double ax[3][4] = {{ata00, ata01, ata02, atb0x},
                           {ata01, ata11, ata12, atb1x},
                           {ata02, ata12, ata22, atb2x}};
        double ay[3][4] = {{ata00, ata01, ata02, atb0y},
                           {ata01, ata11, ata12, atb1y},
                           {ata02, ata12, ata22, atb2y}};
        if (solveBg3x3(ax) && solveBg3x3(ay)) {
            const double m0 = ax[0][3], m1 = ax[1][3], m2 = ax[2][3];
            const double m3 = ay[0][3], m4 = ay[1][3], m5 = ay[2][3];
            const double a00 = 1.0 + m1 / 960.0;
            const double a01 = m2 / 960.0;
            const double a10 = m4 / 536.0;
            const double a11 = 1.0 + m5 / 536.0;
            const double tx = m0 / 960.0 - 0.5 * (a00 - 1.0 + a01);
            const double ty = m3 / 536.0 - 0.5 * (a10 + a11 - 1.0);
            const bool sane = std::fabs(a00 - 1.0) < 0.15 && std::fabs(a11 - 1.0) < 0.15 &&
                              std::fabs(a01) < 0.10 && std::fabs(a10) < 0.10 &&
                              std::fabs(tx) < 0.25 && std::fabs(ty) < 0.25;
            if (sane) {
                double sumSqAff = 0.0;
                for (int i = 0; i < inliers; ++i) {
                    const double u = inU[i], v = inV[i];
                    const double pu = a00 * u + a01 * v + tx;
                    const double pv = a10 * u + a11 * v + ty;
                    const double ex = (pu - u) * 960.0 - inFx[i];
                    const double ey = (pv - v) * 536.0 - inFy[i];
                    sumSqAff += ex * ex + ey * ey;
                }
                const float rmsAff = std::sqrt(static_cast<float>(sumSqAff * invN));
                if (rmsAff < std::min(rmsId, rmsTrans) * cfg.affineImproveRatio - cfg.affineImproveMinPx) {
                    result.tier = 2;
                    result.a00 = static_cast<float>(a00);
                    result.a01 = static_cast<float>(a01);
                    result.tx = static_cast<float>(tx);
                    result.a10 = static_cast<float>(a10);
                    result.a11 = static_cast<float>(a11);
                    result.ty = static_cast<float>(ty);
                    result.rmsErrPx = rmsAff;
                }
            }
        }
    }
    return result;
}

}  // namespace pilivr
