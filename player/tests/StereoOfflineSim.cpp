// 1:1 CPU offline mirror of PiliVR's stereo2d shader + Disparity::prepare() pipeline.
// Supports both built-in stress-test scenes (--test / --dump <dir>) and external
// PPM RGB + PGM/F32 depth inputs (--rgb <in.ppm> --depth <in.pgm> --out <prefix>).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../native/disparity.h"

namespace {

struct Vec3 {
    float r = 0.f, g = 0.f, b = 0.f;
    Vec3 operator+(const Vec3& o) const { return {r + o.r, g + o.g, b + o.b}; }
    Vec3 operator-(const Vec3& o) const { return {r - o.r, g - o.g, b - o.b}; }
    Vec3 operator*(float s) const { return {r * s, g * s, b * s}; }
};

static inline float clampf(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
static inline float mixf(float a, float b, float t) { return a + (b - a) * t; }
static inline Vec3 mix3(const Vec3& a, const Vec3& b, float t) {
    return {mixf(a.r, b.r, t), mixf(a.g, b.g, t), mixf(a.b, b.b, t)};
}
static inline float smoothstep(float e0, float e1, float x) {
    const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static inline float colorDist2(const Vec3& a, const Vec3& b) {
    const Vec3 d = a - b;
    return (d.r * d.r * 0.2126f + d.g * d.g * 0.7152f + d.b * d.b * 0.0722f) * 3.0f;
}

struct ImageRGB {
    int w = 0, h = 0;
    std::vector<Vec3> px;
    Vec3 sample(float u, float v) const {
        const float fx = clampf(u, 0.f, 1.f) * float(w - 1);
        const float fy = clampf(v, 0.f, 1.f) * float(h - 1);
        const int x0 = std::clamp(int(std::floor(fx)), 0, w - 1);
        const int y0 = std::clamp(int(std::floor(fy)), 0, h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float tx = fx - float(x0);
        const float ty = fy - float(y0);
        const Vec3 c00 = px[size_t(y0) * w + x0];
        const Vec3 c10 = px[size_t(y0) * w + x1];
        const Vec3 c01 = px[size_t(y1) * w + x0];
        const Vec3 c11 = px[size_t(y1) * w + x1];
        return mix3(mix3(c00, c10, tx), mix3(c01, c11, tx), ty);
    }
};

struct ImageGray {
    int w = 0, h = 0;
    std::vector<float> px;
    float sample(float u, float v) const {
        const float fx = clampf(u, 0.f, 1.f) * float(w - 1);
        const float fy = clampf(v, 0.f, 1.f) * float(h - 1);
        const int x0 = std::clamp(int(std::floor(fx)), 0, w - 1);
        const int y0 = std::clamp(int(std::floor(fy)), 0, h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float tx = fx - float(x0);
        const float ty = fy - float(y0);
        const float d00 = px[size_t(y0) * w + x0];
        const float d10 = px[size_t(y0) * w + x1];
        const float d01 = px[size_t(y1) * w + x0];
        const float d11 = px[size_t(y1) * w + x1];
        return mixf(mixf(d00, d10, tx), mixf(d01, d11, tx), ty);
    }
};

static bool writePPM(const std::string& path, const ImageRGB& img) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << img.w << " " << img.h << "\n255\n";
    std::vector<uint8_t> buf(size_t(img.w) * img.h * 3);
    for (size_t i = 0; i < img.px.size(); ++i) {
        buf[i * 3 + 0] = uint8_t(clampf(img.px[i].r, 0.f, 1.f) * 255.f + 0.5f);
        buf[i * 3 + 1] = uint8_t(clampf(img.px[i].g, 0.f, 1.f) * 255.f + 0.5f);
        buf[i * 3 + 2] = uint8_t(clampf(img.px[i].b, 0.f, 1.f) * 255.f + 0.5f);
    }
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return f.good();
}

static void skipPnmComments(std::istream& in) {
    in >> std::ws;
    while (in.peek() == '#') {
        std::string dummy;
        std::getline(in, dummy);
        in >> std::ws;
    }
}

static bool readPPM(const std::string& path, ImageRGB& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P6") return false;
    int maxv = 255;
    skipPnmComments(f); f >> out.w;
    skipPnmComments(f); f >> out.h;
    skipPnmComments(f); f >> maxv;
    f.get();
    if (out.w <= 0 || out.h <= 0 || maxv <= 0) return false;
    std::vector<uint8_t> buf(size_t(out.w) * out.h * 3);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    if (!f) return false;
    out.px.resize(size_t(out.w) * out.h);
    const float inv = 1.f / float(maxv);
    for (size_t i = 0; i < out.px.size(); ++i) {
        out.px[i] = {buf[i * 3 + 0] * inv, buf[i * 3 + 1] * inv, buf[i * 3 + 2] * inv};
    }
    return true;
}

static bool readPGM(const std::string& path, ImageGray& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P5") return false;
    int maxv = 255;
    skipPnmComments(f); f >> out.w;
    skipPnmComments(f); f >> out.h;
    skipPnmComments(f); f >> maxv;
    f.get();
    if (out.w <= 0 || out.h <= 0 || maxv <= 0) return false;
    out.px.resize(size_t(out.w) * out.h);
    const float inv = 1.f / float(maxv);
    if (maxv <= 255) {
        std::vector<uint8_t> buf(size_t(out.w) * out.h);
        f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
        if (!f) return false;
        for (size_t i = 0; i < out.px.size(); ++i) out.px[i] = buf[i] * inv;
    } else {
        std::vector<uint8_t> buf(size_t(out.w) * out.h * 2);
        f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
        if (!f) return false;
        for (size_t i = 0; i < out.px.size(); ++i) {
            uint16_t v = (uint16_t(buf[i * 2]) << 8) | uint16_t(buf[i * 2 + 1]);
            out.px[i] = v * inv;
        }
    }
    return true;
}

static void sharpDepth(const ImageRGB& movie, const ImageGray& depth,
                       float qx, float qy, float dTexX, float dTexY,
                       float& outDepth, float& outEdgeConf) {
    const float cx = clampf(qx, 0.f, 1.f), cy = clampf(qy, 0.f, 1.f);
    const Vec3 c0 = movie.sample(cx, cy);
    const float d0 = depth.sample(cx, cy);
    const float qLx = clampf(cx - dTexX, 0.f, 1.f), qRx = clampf(cx + dTexX, 0.f, 1.f);
    const float qUy = clampf(cy - dTexY, 0.f, 1.f), qDy = clampf(cy + dTexY, 0.f, 1.f);
    const float wL = std::exp(-colorDist2(movie.sample(qLx, cy), c0) * 26.0f);
    const float wR = std::exp(-colorDist2(movie.sample(qRx, cy), c0) * 26.0f);
    const float wU = std::exp(-colorDist2(movie.sample(cx, qUy), c0) * 26.0f) * 0.7f;
    const float wD = std::exp(-colorDist2(movie.sample(cx, qDy), c0) * 26.0f) * 0.7f;
    const float dL = depth.sample(qLx, cy), dR = depth.sample(qRx, cy);
    const float dU = depth.sample(cx, qUy), dD = depth.sample(cx, qDy);
    outDepth = (d0 + wL * dL + wR * dR + wU * dU + wD * dD) / (1.f + wL + wR + wU + wD);
    outEdgeConf = std::abs(wL - wR);
}

static Vec3 sampleAdaptive(const ImageRGB& movie, float qx, float qy) {
    const float px = 1.f / float(movie.w), py = 1.f / float(movie.h);
    const Vec3 c = movie.sample(qx, qy);
    const Vec3 l = movie.sample(clampf(qx - px, 0.f, 1.f), qy);
    const Vec3 r = movie.sample(clampf(qx + px, 0.f, 1.f), qy);
    const Vec3 t = movie.sample(qx, clampf(qy - py, 0.f, 1.f));
    const Vec3 b = movie.sample(qx, clampf(qy + py, 0.f, 1.f));
    auto luma = [](const Vec3& v) { return 0.2126f * v.r + 0.7152f * v.g + 0.0722f * v.b; };
    const float lC = luma(c), lL = luma(l), lR = luma(r), lT = luma(t), lB = luma(b);
    const float mnL = std::min({lC, lL, lR, lT, lB});
    const float mxL = std::max({lC, lL, lR, lT, lB});
    const float mnR = std::min({c.r, l.r, r.r, t.r, b.r});
    const float mnG = std::min({c.g, l.g, r.g, t.g, b.g});
    const float mnB = std::min({c.b, l.b, r.b, t.b, b.b});
    const float mxR = std::max({c.r, l.r, r.r, t.r, b.r});
    const float mxG = std::max({c.g, l.g, r.g, t.g, b.g});
    const float mxB = std::max({c.b, l.b, r.b, t.b, b.b});
    const float hitMin = std::min({mnR / std::max(4.0f * mxR, 1e-4f),
                                   mnG / std::max(4.0f * mxG, 1e-4f),
                                   mnB / std::max(4.0f * mxB, 1e-4f)});
    const float hitMax = std::min({(1.0f - mxR) / std::max(4.0f * (1.0f - mnR), 1e-4f),
                                   (1.0f - mxG) / std::max(4.0f * (1.0f - mnG), 1e-4f),
                                   (1.0f - mxB) / std::max(4.0f * (1.0f - mnB), 1e-4f)});
    const float lobe = std::max(std::min(hitMin, hitMax), 0.0f);
    const float noiseGate = smoothstep(0.015f, 0.065f, mxL - mnL);
    const float darkGate = smoothstep(0.025f, 0.12f, mxL);
    const float w = -std::min(lobe, 0.10f) * noiseGate * darkGate;
    const float denom = std::max(1.0f + 4.0f * w, 0.5f);
    return {
        clampf((c.r + w * (l.r + r.r + t.r + b.r)) / denom, 0.0f, 1.0f),
        clampf((c.g + w * (l.g + r.g + t.g + b.g)) / denom, 0.0f, 1.0f),
        clampf((c.b + w * (l.b + r.b + t.b + b.b)) / denom, 0.0f, 1.0f),
    };
}

struct EyeRender {
    ImageRGB rgb;
    ImageGray fillHeat; // mixW applied per pixel
    ImageGray jacMap;   // GAPW Jacobian
    int nanCount = 0;
};

static EyeRender renderEyeStereo2D(const ImageRGB& movie, const ImageGray& depth,
                                   float offset, float convBase, int eye) {
    const int W = movie.w, H = movie.h;
    EyeRender out;
    out.rgb.w = W; out.rgb.h = H; out.rgb.px.resize(size_t(W) * H);
    out.fillHeat.w = W; out.fillHeat.h = H; out.fillHeat.px.assign(size_t(W) * H, 0.f);
    out.jacMap.w = W; out.jacMap.h = H; out.jacMap.px.assign(size_t(W) * H, 1.f);

    if (offset == 0.f) {
        out.rgb.px = movie.px;
        return out;
    }
    const float effOff = (eye == 0) ? -offset : offset;
    const float absOff = std::abs(effOff);
    const float dTexX = std::min(1.f / float(depth.w), 2.f / float(movie.w));
    const float dTexY = std::min(1.f / float(depth.h), 2.f / float(movie.h));
    const float duv = 1.f / float(std::max(1, W - 1));

    // Pass 1: compute unclamped finalX, finalD, finalDisp per pixel so dFdx(finalX)
    // matches GPU 2x2 quad derivative behavior exactly.
    std::vector<float> finalXBuf(size_t(W) * H);
    std::vector<float> finalDBuf(size_t(W) * H);
    std::vector<float> finalDispBuf(size_t(W) * H);

    for (int iy = 0; iy < H; ++iy) {
        const float y = float(iy) / float(std::max(1, H - 1));
        for (int ix = 0; ix < W; ++ix) {
            const float uvx = float(ix) / float(std::max(1, W - 1));
            float x = uvx;
            float d = 0.5f;
            for (int it = 0; it < 4; ++it) {
                d = depth.sample(clampf(x, 0.f, 1.f), y);
                x = uvx + effOff * comfortableDisparityOffset(d - 0.5f - convBase, absOff);
            }
            float sumX = 0.f, sumD = 0.f, sumW = 0.f, maxW = 0.f;
            const float win = absOff * 0.60f;
            const float errThresh = std::max(absOff * 0.22f, dTexX * 1.2f);
            for (int j = -2; j <= 2; ++j) {
                if (j == 0) continue;
                const float xsRaw = x + float(j) * 0.5f * win;
                if (xsRaw < 0.f || xsRaw > 1.f) continue;
                const float ds = depth.sample(xsRaw, y);
                const float proj = xsRaw - effOff * comfortableDisparityOffset(ds - 0.5f - convBase, absOff);
                const float err = std::abs(proj - uvx);
                const float wDepth = smoothstep(0.025f, 0.055f, ds - d);
                const float wErr = 1.0f - smoothstep(errThresh * 0.6f, errThresh, err);
                const float w = wDepth * wErr * 2.5f;
                sumX += xsRaw * w;
                sumD += ds * w;
                sumW += w;
                maxW = std::max(maxW, w);
            }
            const float wSeed = 1.f - smoothstep(0.15f, 0.85f, maxW);
            sumX += x * wSeed; sumD += d * wSeed; sumW += wSeed;
            const float bestX = sumX / std::max(sumW, 1e-4f), bestD = sumD / std::max(sumW, 1e-4f);
            float sDepth = bestD, sConf = 0.f;
            sharpDepth(movie, depth, clampf(bestX, 0.f, 1.f), y, dTexX, dTexY, sDepth, sConf);
            const float snapLimit = mixf(0.014f, 0.032f, sConf);
            const float finalD = bestD + clampf(sDepth - bestD, -snapLimit, snapLimit);
            const float finalDisp = comfortableDisparityOffset(finalD - 0.5f - convBase, absOff);
            const float finalX = uvx + effOff * finalDisp;
            const size_t idx = size_t(iy) * W + ix;
            finalXBuf[idx] = finalX;
            finalDBuf[idx] = finalD;
            finalDispBuf[idx] = finalDisp;
        }
    }

    // Pass 2: GAPW Jacobian + priority-cascade disocclusion fill + Floating Stereo Window.
    const float bgDir = (effOff < 0.0f) ? -1.0f : 1.0f;
    const float probeStep = std::max(dTexX * 2.0f, absOff * 0.16f);
    const float lipSpan = 2.0f * probeStep * 0.42f / std::max(absOff, 0.005f);
    const float bgStep = std::max(dTexX * 2.4f, absOff * 0.20f);

    for (int iy = 0; iy < H; ++iy) {
        const float y = float(iy) / float(std::max(1, H - 1));
        for (int ix = 0; ix < W; ++ix) {
            const float uvx = float(ix) / float(std::max(1, W - 1));
            const size_t idx = size_t(iy) * W + ix;
            const float finalX = finalXBuf[idx];
            const float finalD = finalDBuf[idx];
            const float finalDisp = finalDispBuf[idx];
            const float clampedX = clampf(finalX, 0.f, 1.f);

            const int ix0 = (ix & ~1);
            const int ix1 = std::min(ix0 + 1, W - 1);
            const float dFinalX = (ix1 > ix0) ? (finalXBuf[size_t(iy) * W + ix1] - finalXBuf[size_t(iy) * W + ix0]) : duv;
            const float jac = dFinalX / std::max(duv, 1e-6f);
            out.jacMap.px[idx] = jac;
            const float stretchW = smoothstep(0.84f, 0.42f, jac);

            Vec3 fg = sampleAdaptive(movie, clampedX, y);
            const float xFgProbe = clampf(clampedX - bgDir * probeStep, 0.f, 1.f);
            const float xBgProbe = clampf(clampedX + bgDir * probeStep, 0.f, 1.f);
            const float dFgSide = depth.sample(xFgProbe, y);
            const float dBgSide = depth.sample(xBgProbe, y);
            const float disoccSlope = dFgSide - dBgSide;
            const float normSlope = disoccSlope / std::max(lipSpan, 0.02f);
            const float slopeGate = smoothstep(0.055f, 0.125f, disoccSlope);
            const float disoccW = std::max(smoothstep(0.30f, 0.65f, normSlope),
                                           stretchW * smoothstep(0.14f, 0.36f, normSlope)) * slopeGate;
            const float rampPos = clampf((dFgSide - finalD) / std::max(disoccSlope, 0.001f), 0.f, 1.f);
            const float bgRoom = (bgDir < 0.0f) ? clampedX : (1.0f - clampedX);
            const float borderSafe = smoothstep(probeStep * 1.5f, probeStep * 3.5f, bgRoom);
            const float fillAlpha = disoccW * smoothstep(0.20f, 0.60f, rampPos) * borderSafe;

            float appliedMixW = 0.0f;
            if (fillAlpha > 0.002f) {
                Vec3 bgPatch{0.f, 0.f, 0.f};
                float remaining = 1.0f;
                float bestXDonor = clampedX;
                float bestConf = 0.0f;
                for (int k = 1; k <= 3; ++k) {
                    const float xkRaw = clampedX + bgDir * (probeStep * 0.90f + float(k) * bgStep);
                    if (xkRaw < 0.0f || xkRaw > 1.0f) continue;
                    const float dk = depth.sample(xkRaw, y);
                    const float wLayer = 1.0f - smoothstep(0.012f, 0.042f, dk - dBgSide);
                    const float dkNext = depth.sample(clampf(xkRaw + bgDir * dTexX * 1.5f, 0.f, 1.f), y);
                    const float wFlat = 1.0f - smoothstep(0.012f, 0.040f, std::abs(dkNext - dk));
                    const float support = wLayer * (0.30f + 0.70f * wFlat);
                    const float w = remaining * support;
                    if (w > 0.001f) {
                        bgPatch = bgPatch + movie.sample(xkRaw, y) * w;
                        remaining -= w;
                        if (w > bestConf) { bestConf = w; bestXDonor = xkRaw; }
                    }
                    if (remaining <= 0.02f) break;
                }
                const float filled = 1.0f - remaining;
                if (filled > 0.05f) {
                    Vec3 bgDonor = bgPatch * (1.f / filled);
                    if (bestConf > 0.20f) {
                        Vec3 vSum{0.f, 0.f, 0.f};
                        float vW = 0.0f;
                        for (int dv = -1; dv <= 1; dv += 2) {
                            const float yv = clampf(y + float(dv) * dTexY * 1.2f, 0.f, 1.f);
                            const float dvDepth = depth.sample(bestXDonor, yv);
                            const float wV = 1.0f - smoothstep(0.012f, 0.038f, std::abs(dvDepth - dBgSide));
                            if (wV > 0.001f) {
                                vSum = vSum + movie.sample(bestXDonor, yv) * wV;
                                vW += wV;
                            }
                        }
                        if (vW > 0.1f) bgDonor = mix3(bgDonor, vSum * (1.f / vW), 0.16f);
                    }
                    const Vec3 cFg = movie.sample(xFgProbe, y);
                    const float dToFg = colorDist2(fg, cFg);
                    const float dToBg = colorDist2(fg, bgDonor);
                    const float spill = smoothstep(0.0f, 0.06f, dToBg - dToFg);
                    appliedMixW = clampf(fillAlpha * (0.72f + 0.28f * spill), 0.0f, 0.92f);
                    fg = mix3(fg, bgDonor, appliedMixW);
                }
            }
            out.fillHeat.px[idx] = appliedMixW;

            const float outside = std::abs(finalX - clampedX);
            const float fwMargin = absOff * std::max(0.0f, finalDisp);
            const float borderDist = (eye == 0) ? uvx : (1.0f - uvx);
            const float fwExcess = std::max(0.0f, fwMargin - borderDist);
            const float edgeMask = 1.0f - smoothstep(0.0f, 0.008f, std::max(outside, fwExcess));
            const Vec3 res = fg * edgeMask;
            if (!std::isfinite(res.r) || !std::isfinite(res.g) || !std::isfinite(res.b)) ++out.nanCount;
            out.rgb.px[idx] = res;
        }
    }
    return out;
}

static ImageRGB makeFullSBS(const ImageRGB& L, const ImageRGB& R) {
    ImageRGB out;
    out.w = L.w * 2; out.h = L.h; out.px.resize(size_t(out.w) * out.h);
    for (int y = 0; y < L.h; ++y) {
        for (int x = 0; x < L.w; ++x) {
            out.px[size_t(y) * out.w + x] = L.px[size_t(y) * L.w + x];
            out.px[size_t(y) * out.w + (L.w + x)] = R.px[size_t(y) * R.w + x];
        }
    }
    return out;
}

static ImageRGB makeAnaglyph(const ImageRGB& L, const ImageRGB& R) {
    ImageRGB out;
    out.w = L.w; out.h = L.h; out.px.resize(size_t(out.w) * out.h);
    for (size_t i = 0; i < out.px.size(); ++i) {
        out.px[i] = {L.px[i].r, R.px[i].g, R.px[i].b};
    }
    return out;
}

static ImageRGB makeHeatRGB(const ImageGray& h) {
    ImageRGB out;
    out.w = h.w; out.h = h.h; out.px.resize(h.px.size());
    for (size_t i = 0; i < h.px.size(); ++i) {
        const float v = clampf(h.px[i], 0.f, 1.f);
        out.px[i] = {clampf(v * 2.0f, 0.f, 1.f),
                     clampf((v - 0.35f) * 1.8f, 0.f, 1.f),
                     clampf((0.25f - v) * 2.0f, 0.f, 0.25f)};
    }
    return out;
}

static void runStressSuite(const std::string& dumpDir, int& fails) {
    const int W = 320, H = 180;
    const float offset = 0.045f;

    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // Scene 1: Dual foreground legs with narrow textured gap
    {
        ImageRGB rgb{W, H, std::vector<Vec3>(size_t(W) * H)};
        ImageGray rawD{W, H, std::vector<float>(size_t(W) * H)};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float u = float(x) / float(W - 1);
                const bool legL = (u >= 0.36f && u <= 0.45f);
                const bool legR = (u >= 0.55f && u <= 0.64f);
                const size_t i = size_t(y) * W + x;
                if (legL || legR) {
                    rgb.px[i] = {0.88f, 0.22f, 0.18f};
                    rawD.px[i] = 0.85f;
                } else {
                    const float grid = ((x / 6 + y / 6) % 2 == 0) ? 0.20f : 0.32f;
                    rgb.px[i] = {grid * 0.4f, grid * 0.9f, grid * 1.3f};
                    rawD.px[i] = 0.18f;
                }
            }
        }
        auto L = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 0);
        auto R = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 1);
        check(L.nanCount == 0 && R.nanCount == 0, "dual_legs_gap produced NaN");

        // Measure foreground red pixel width on middle scanline (no leg thinning!)
        int origRed = 0, leftRed = 0, rightRed = 0;
        const int midY = H / 2;
        for (int x = 0; x < W; ++x) {
            auto isRed = [](const Vec3& c) { return c.r > 0.65f && c.b < 0.35f; };
            if (isRed(rgb.px[size_t(midY) * W + x])) ++origRed;
            if (isRed(L.rgb.px[size_t(midY) * W + x])) ++leftRed;
            if (isRed(R.rgb.px[size_t(midY) * W + x])) ++rightRed;
        }
        const float ratioL = float(leftRed) / float(origRed);
        const float ratioR = float(rightRed) / float(origRed);
        std::printf("[dual_legs_gap] fgWidthRatio L=%.3f R=%.3f (orig=%dpx)\n", ratioL, ratioR, origRed);
        check(ratioL >= 0.95f && ratioL <= 1.06f, "dual_legs_gap left leg width drifted");
        check(ratioR >= 0.95f && ratioR <= 1.06f, "dual_legs_gap right leg width drifted");
        check(std::abs(ratioL - ratioR) < 0.03f, "dual_legs_gap L/R asymmetry");

        if (!dumpDir.empty()) {
            writePPM(dumpDir + "/dual_legs_sbs.ppm", makeFullSBS(L.rgb, R.rgb));
            writePPM(dumpDir + "/dual_legs_anaglyph.ppm", makeAnaglyph(L.rgb, R.rgb));
            writePPM(dumpDir + "/dual_legs_heat_L.ppm", makeHeatRGB(L.fillHeat));
        }
    }

    // Scene 2: High-frequency vertical stripes behind foreground pillar
    {
        ImageRGB rgb{W, H, std::vector<Vec3>(size_t(W) * H)};
        ImageGray rawD{W, H, std::vector<float>(size_t(W) * H)};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float u = float(x) / float(W - 1);
                const size_t i = size_t(y) * W + x;
                if (u >= 0.40f && u <= 0.60f) {
                    rgb.px[i] = {0.90f, 0.85f, 0.20f};
                    rawD.px[i] = 0.88f;
                } else {
                    const float stripe = ((x / 3) % 2 == 0) ? 0.12f : 0.86f;
                    rgb.px[i] = {stripe, stripe, stripe};
                    rawD.px[i] = 0.15f;
                }
            }
        }
        auto L = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 0);
        auto R = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 1);
        check(L.nanCount == 0 && R.nanCount == 0, "stripe_bg_pillar produced NaN");
        // Verify crisp stripe contrast survives in disocclusion band
        float minBg = 1.f, maxBg = 0.f;
        int heatPx = 0;
        const int midY = H / 2;
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(midY) * W + x;
            if (L.fillHeat.px[i] > 0.25f) {
                ++heatPx;
                minBg = std::min(minBg, L.rgb.px[i].g);
                maxBg = std::max(maxBg, L.rgb.px[i].g);
            }
        }
        std::printf("[stripe_bg_pillar] disoccPx=%d stripeRange=[%.2f, %.2f]\n", heatPx, minBg, maxBg);
        check(heatPx >= 3, "stripe_bg_pillar disocclusion band not triggered");
        check((maxBg - minBg) >= 0.35f, "stripe_bg_pillar lost background stripe contrast");

        if (!dumpDir.empty()) {
            writePPM(dumpDir + "/stripe_pillar_sbs.ppm", makeFullSBS(L.rgb, R.rgb));
            writePPM(dumpDir + "/stripe_pillar_anaglyph.ppm", makeAnaglyph(L.rgb, R.rgb));
            writePPM(dumpDir + "/stripe_pillar_heat_L.ppm", makeHeatRGB(L.fillHeat));
        }
    }

    // Scene 3: 2.39:1 Cinemascope letterbox dark scene through full Disparity::prepare()
    {
        ImageRGB rgb{W, H, std::vector<Vec3>(size_t(W) * H)};
        std::vector<uint8_t> rgba(size_t(W) * H * 4, 255);
        std::vector<float> rawD(size_t(W) * H, 0.0f);
        const int bar = 28;
        for (int y = 0; y < H; ++y) {
            const bool isBar = (y < bar || y >= H - bar);
            for (int x = 0; x < W; ++x) {
                const size_t i = size_t(y) * W + x;
                if (isBar) {
                    rgb.px[i] = {0.f, 0.f, 0.f};
                    rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = 0;
                    rawD[i] = 9.5f; // bogus high depth on black bars
                } else {
                    const float u = float(x) / float(W - 1);
                    const bool fg = (u >= 0.35f && u <= 0.65f);
                    rgb.px[i] = fg ? Vec3{0.25f, 0.30f, 0.38f} : Vec3{0.65f, 0.72f, 0.80f};
                    rgba[i * 4 + 0] = uint8_t(rgb.px[i].r * 255.f);
                    rgba[i * 4 + 1] = uint8_t(rgb.px[i].g * 255.f);
                    rgba[i * 4 + 2] = uint8_t(rgb.px[i].b * 255.f);
                    rawD[i] = fg ? 5.0f : 1.0f;
                }
            }
        }
        const ActiveFrameRect af = detectActiveFrameRGBA(rgba.data(), W, H);
        check(af.hasLetterbox && af.y0 >= bar - 2 && af.y1 <= H - bar + 2, "letterbox active bounds mismatch");

        // Mirror Zip::infer(): normalize depth using active-frame bounds only, then edge-clamp bars.
        float lo = 1e9f, hi = -1e9f;
        for (int y = af.y0; y < af.y1; ++y) {
            for (int x = af.x0; x < af.x1; ++x) {
                const float v = rawD[size_t(y) * W + x];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        const float span = std::max(hi - lo, 1e-4f);
        std::vector<float> normD(size_t(W) * H, 0.5f);
        for (int y = 0; y < H; ++y) {
            const int cy = std::clamp(y, af.y0, af.y1 - 1);
            for (int x = 0; x < W; ++x) {
                const int cx = std::clamp(x, af.x0, af.x1 - 1);
                normD[size_t(y) * W + x] = clampf((rawD[size_t(cy) * W + cx] - lo) / span, 0.f, 1.f);
            }
        }
        Disparity disp;
        const float* prepped = disp.prepare(normD.data(), W, H, offset, float(W) / float(H), 1.0f, rgba.data());
        ImageGray dImg{W, H, std::vector<float>(prepped, prepped + size_t(W) * H)};
        auto L = renderEyeStereo2D(rgb, dImg, offset, 0.0f, 0);
        auto R = renderEyeStereo2D(rgb, dImg, offset, 0.0f, 1);
        float maxBarLuma = 0.f;
        for (int y = 0; y < bar - 2; ++y) {
            for (int x = 0; x < W; ++x) {
                const Vec3& c = L.rgb.px[size_t(y) * W + x];
                maxBarLuma = std::max(maxBarLuma, std::max({c.r, c.g, c.b}));
            }
        }
        std::printf("[letterbox_cinema] activeY=[%d,%d] maxTopBarLuma=%.4f\n", af.y0, af.y1, maxBarLuma);
        check(maxBarLuma < 0.01f, "letterbox top bar leaked brightness");
    }

    // Scene 4: Near-protruding border pillar (Floating Stereo Window check)
    {
        ImageRGB rgb{W, H, std::vector<Vec3>(size_t(W) * H)};
        ImageGray rawD{W, H, std::vector<float>(size_t(W) * H)};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float u = float(x) / float(W - 1);
                const size_t i = size_t(y) * W + x;
                if (u < 0.12f) {
                    rgb.px[i] = {0.95f, 0.45f, 0.15f};
                    rawD.px[i] = 0.96f;
                } else {
                    rgb.px[i] = {0.18f, 0.35f, 0.55f};
                    rawD.px[i] = 0.18f;
                }
            }
        }
        auto L = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 0);
        auto R = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 1);
        check(L.nanCount == 0 && R.nanCount == 0, "border_popout produced NaN");
        // Left eye outer border (x=0) must be cleanly masked by Floating Stereo Window
        const Vec3 leftEdge = L.rgb.px[size_t(H / 2) * W + 0];
        const float edgeLuma = std::max({leftEdge.r, leftEdge.g, leftEdge.b});
        std::printf("[border_popout] leftOuterEdgeLuma=%.4f\n", edgeLuma);
        check(edgeLuma < 0.05f, "Floating Stereo Window failed to mask protruding left edge");

        if (!dumpDir.empty()) {
            writePPM(dumpDir + "/border_popout_sbs.ppm", makeFullSBS(L.rgb, R.rgb));
            writePPM(dumpDir + "/border_popout_anaglyph.ppm", makeAnaglyph(L.rgb, R.rgb));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string rgbPath, depthPath, outPrefix, dumpDir;
    float offset = 0.045f;
    float convBase = 0.06f;
    bool runTests = (argc == 1);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--test") runTests = true;
        else if (a == "--dump" && i + 1 < argc) { dumpDir = argv[++i]; runTests = true; }
        else if (a == "--rgb" && i + 1 < argc) rgbPath = argv[++i];
        else if (a == "--depth" && i + 1 < argc) depthPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPrefix = argv[++i];
        else if (a == "--offset" && i + 1 < argc) offset = std::strtof(argv[++i], nullptr);
        else if (a == "--conv" && i + 1 < argc) convBase = std::strtof(argv[++i], nullptr);
        else {
            std::fprintf(stderr,
                "Usage:\n"
                "  %s --test [--dump <dir>]\n"
                "  %s --rgb <in.ppm> --depth <in.pgm> --out <prefix> [--offset 0.045] [--conv 0.06]\n",
                argv[0], argv[0]);
            return 2;
        }
    }

    if (runTests) {
        int fails = 0;
        runStressSuite(dumpDir, fails);
        if (fails == 0) {
            std::printf("StereoOfflineSim: ALL 4 STRESS SCENES PASSED\n");
            return 0;
        }
        std::fprintf(stderr, "StereoOfflineSim: %d failure(s)\n", fails);
        return 1;
    }

    if (rgbPath.empty() || depthPath.empty() || outPrefix.empty()) {
        std::fprintf(stderr, "ERROR: --rgb, --depth, and --out are all required\n");
        return 2;
    }
    ImageRGB rgb;
    ImageGray depth;
    if (!readPPM(rgbPath, rgb)) { std::fprintf(stderr, "ERROR: failed to read PPM %s\n", rgbPath.c_str()); return 1; }
    if (!readPGM(depthPath, depth)) { std::fprintf(stderr, "ERROR: failed to read PGM %s\n", depthPath.c_str()); return 1; }
    auto L = renderEyeStereo2D(rgb, depth, offset, convBase, 0);
    auto R = renderEyeStereo2D(rgb, depth, offset, convBase, 1);
    writePPM(outPrefix + "_sbs.ppm", makeFullSBS(L.rgb, R.rgb));
    writePPM(outPrefix + "_anaglyph.ppm", makeAnaglyph(L.rgb, R.rgb));
    writePPM(outPrefix + "_heat_L.ppm", makeHeatRGB(L.fillHeat));
    writePPM(outPrefix + "_heat_R.ppm", makeHeatRGB(R.fillHeat));
    std::printf("Rendered %dx%d stereo outputs to %s_{sbs,anaglyph,heat_L,heat_R}.ppm (NaNs=%d)\n",
                rgb.w, rgb.h, outPrefix.c_str(), L.nanCount + R.nanCount);
    return (L.nanCount + R.nanCount == 0) ? 0 : 1;
}
