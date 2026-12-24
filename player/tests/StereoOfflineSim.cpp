// CPU approximation of PiliVR's stereo2d shader (noise-gated RCAS + eye-symmetric IGN dither)
// + Disparity::prepare() pipeline.
// Supports both built-in stress-test scenes (--test / --dump <dir>) and external
// PPM RGB + PGM prepared disparity inputs (--rgb <in.ppm> --depth <in.pgm> --out <prefix>).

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
static inline float fractf(float x) { return x - std::floor(x); }
static inline float ignDither(float fx, float fy) {
    return (fractf(52.9829189f * fractf(fx * 0.06711056f + fy * 0.00583715f)) - 0.5f) * (1.0f / 255.0f);
}
struct ImageRGB {
    int w = 0, h = 0;
    std::vector<Vec3> px;
    Vec3 sample(float u, float v) const {
        const float fx = clampf(u * w - .5f, 0.f, float(w - 1));
        const float fy = clampf(v * h - .5f, 0.f, float(h - 1));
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
        const float fx = clampf(u * w - .5f, 0.f, float(w - 1));
        const float fy = clampf(v * h - .5f, 0.f, float(h - 1));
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
    ImageGray strain; // horizontal magnification error
    ImageGray jacMap;   // adjacent sample spacing
    int nanCount = 0;
};

static EyeRender renderEyeStereo2D(const ImageRGB& movie, const ImageGray& depth,
                                   float offset, float convBase, int eye) {
    const int W = movie.w, H = movie.h;
    EyeRender out;
    out.rgb.w = W; out.rgb.h = H; out.rgb.px.resize(size_t(W) * H);
    out.strain.w = W; out.strain.h = H; out.strain.px.assign(size_t(W) * H, 0.f);
    out.jacMap.w = W; out.jacMap.h = H; out.jacMap.px.assign(size_t(W) * H, 1.f);

    if (offset == 0.f) {
        out.rgb.px = movie.px;
        return out;
    }
    const float effOff = (eye == 0) ? -offset : offset;
    const float absOff = std::abs(effOff);
    for (int iy = 0; iy < H; ++iy) {
        const float y = (iy + .5f) / H;
        float previous = 0.f;
        for (int ix = 0; ix < W; ++ix) {
            const float uvx = (ix + .5f) / W;
            const size_t idx = size_t(iy) * W + ix;
            float finalX = uvx, finalDisp = 0.f;
            for (int it = 0; it < 5; ++it) {
                const float d = depth.sample(finalX, y);
                finalDisp = comfortableDisparityOffset(d - .5f - convBase, absOff);
                finalX = uvx + effOff * finalDisp;
            }
            const float clampedX = clampf(finalX, 0.f, 1.f);
            const float jac = ix ? (finalX - previous) * W : 1.f;
            previous = finalX;
            out.jacMap.px[idx] = jac;
            out.strain.px[idx] = std::abs(1.f - jac);
            const Vec3 fg = sampleAdaptive(movie, clampedX, y);
            const float outside = std::abs(finalX - clampedX);
            const float fwMargin = absOff * std::max(0.0f, finalDisp);
            const float borderDist = (eye == 0) ? uvx : (1.0f - uvx);
            const float fwExcess = std::max(0.0f, fwMargin - borderDist);
            const float edgeMask = 1.0f - smoothstep(0.0f, 0.008f, std::max(outside, fwExcess));
            Vec3 res = fg * edgeMask;
            if (edgeMask > 0.01f) {
                // Eye-local GL fragment coordinates keep the dither pattern symmetric across L/R eyes.
                const float d = ignDither(float(ix), float(H - 1 - iy)) * edgeMask;
                res = {clampf(res.r + d, 0.0f, 1.0f),
                       clampf(res.g + d, 0.0f, 1.0f),
                       clampf(res.b + d, 0.0f, 1.0f)};
            }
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

    auto prepare = [&](ImageGray& depth) {
        Disparity d;
        const float* data = d.prepare(depth.px.data(), W, H, offset);
        depth.px.assign(data, data + W * H);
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
        prepare(rawD);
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
            writePPM(dumpDir + "/dual_legs_heat_L.ppm", makeHeatRGB(L.strain));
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
        prepare(rawD);
        auto L = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 0);
        auto R = renderEyeStereo2D(rgb, rawD, offset, 0.0f, 1);
        check(L.nanCount == 0 && R.nanCount == 0, "stripe_bg_pillar produced NaN");
        // Follow the actual textured side of the edge in both eyes.
        for (const auto* eye : {&L, &R}) {
            float low = 1.f, high = 0.f;
            const int mid = (H / 2) * W;
            for (int x = 1; x < W; ++x)
                check(eye->jacMap.px[mid+x] > 0.f, "reversed stripe sampling");
            for (int x = W*2/5-18; x < W*2/5-5; ++x) {
                const Vec3 c = eye->rgb.px[mid+x];
                check(std::abs(c.r-c.b) < .01f, "foreground colour leaked into stripes");
                low = std::min(low,c.g);
                high = std::max(high,c.g);
            }
            std::printf("[stripe_bg_pillar] stripeRange=[%.2f, %.2f]\n", low, high);
            check(high-low >= .50f, "stripe_bg_pillar lost background contrast");
        }

        if (!dumpDir.empty()) {
            writePPM(dumpDir + "/stripe_pillar_sbs.ppm", makeFullSBS(L.rgb, R.rgb));
            writePPM(dumpDir + "/stripe_pillar_anaglyph.ppm", makeAnaglyph(L.rgb, R.rgb));
            writePPM(dumpDir + "/stripe_pillar_heat_L.ppm", makeHeatRGB(L.strain));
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
    writePPM(outPrefix + "_heat_L.ppm", makeHeatRGB(L.strain));
    writePPM(outPrefix + "_heat_R.ppm", makeHeatRGB(R.strain));
    std::printf("Rendered %dx%d stereo outputs to %s_{sbs,anaglyph,heat_L,heat_R}.ppm (NaNs=%d)\n",
                rgb.w, rgb.h, outPrefix.c_str(), L.nanCount + R.nanCount);
    return (L.nanCount + R.nanCount == 0) ? 0 : 1;
}
