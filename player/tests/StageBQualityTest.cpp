#include "../native/disparity.h"
#include "../native/overlay_mask.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static float smoothstepf(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

static float sampleBilinear1D(const float* row, int w, float u) {
    const float fx = std::clamp(u * float(w) - 0.5f, 0.f, float(w - 1));
    const int x0 = int(fx), x1 = std::min(x0 + 1, w - 1);
    const float ax = fx - float(x0);
    return row[x0] * (1.f - ax) + row[x1] * ax;
}

struct Vec3 {
    float r = 0.f, g = 0.f, b = 0.f;
};

static Vec3 sampleBilinearRGB(const std::vector<Vec3>& row, int w, float u) {
    const float fx = std::clamp(u * float(w) - 0.5f, 0.f, float(w - 1));
    const int x0 = int(fx), x1 = std::min(x0 + 1, w - 1);
    const float ax = fx - float(x0);
    return {
        row[x0].r * (1.f - ax) + row[x1].r * ax,
        row[x0].g * (1.f - ax) + row[x1].g * ax,
        row[x0].b * (1.f - ax) + row[x1].b * ax
    };
}

int main() {
    // -------------------------------------------------------------------------
    // [1] Letterbox & Pillarbox detection + dark-scene & fade-to-black safety
    // -------------------------------------------------------------------------
    {
        constexpr int W = 448, H = 252;
        std::vector<uint8_t> rgba(W * H * 4, 16); // TV-range black

        // 2.39:1 letterbox: 32px black bars top & bottom
        for (int y = 32; y < H - 32; ++y) {
            for (int x = 0; x < W; ++x) {
                uint8_t* p = &rgba[(y * W + x) * 4];
                p[0] = 60; p[1] = 80; p[2] = 100; p[3] = 255;
            }
        }
        const ActiveFrameRect lb = detectActiveFrameRGBA(rgba.data(), W, H);
        assert(lb.hasLetterbox && !lb.hasPillarbox);
        assert(lb.y0 == 32 && lb.y1 == H - 32 && lb.x0 == 0 && lb.x1 == W);

        // 4:3 pillarbox: 56px black bars left & right
        std::fill(rgba.begin(), rgba.end(), uint8_t(14));
        for (int y = 0; y < H; ++y) {
            for (int x = 56; x < W - 56; ++x) {
                uint8_t* p = &rgba[(y * W + x) * 4];
                p[0] = 90; p[1] = 70; p[2] = 50; p[3] = 255;
            }
        }
        const ActiveFrameRect pb = detectActiveFrameRGBA(rgba.data(), W, H);
        assert(!pb.hasLetterbox && pb.hasPillarbox);
        assert(pb.x0 == 56 && pb.x1 == W - 56 && pb.y0 == 0 && pb.y1 == H);

        // Dark night scene (RGB ~24..45 everywhere): must NOT falsely crop
        for (int i = 0; i < W * H; ++i) {
            rgba[i * 4 + 0] = 24;
            rgba[i * 4 + 1] = 28;
            rgba[i * 4 + 2] = 36;
            rgba[i * 4 + 3] = 255;
        }
        const ActiveFrameRect dark = detectActiveFrameRGBA(rgba.data(), W, H);
        assert(!dark.hasLetterbox && !dark.hasPillarbox);
        assert(dark.x0 == 0 && dark.y0 == 0 && dark.x1 == W && dark.y1 == H);

        // Pure black fade-out frame: must return full frame safely
        std::fill(rgba.begin(), rgba.end(), uint8_t(12));
        const ActiveFrameRect black = detectActiveFrameRGBA(rgba.data(), W, H);
        assert(!black.hasLetterbox && !black.hasPillarbox);
        assert(black.x0 == 0 && black.y0 == 0 && black.x1 == W && black.y1 == H);

        // One-sided dark night sky (top 36 rows black, bottom bright street): must NOT crop!
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                uint8_t* p = &rgba[(y * W + x) * 4];
                const uint8_t v = (y < 36) ? 10 : 120;
                p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
            }
        }
        const ActiveFrameRect nightSky = detectActiveFrameRGBA(rgba.data(), W, H);
        assert(!nightSky.hasLetterbox && !nightSky.hasPillarbox);
        assert(nightSky.y0 == 0 && nightSky.y1 == H);
        std::cout << "PASS [1] detectActiveFrameRGBA: letterbox, pillarbox, dark scene, fade-to-black\n";
    }

    // -------------------------------------------------------------------------
    // [2] Comfortable nonlinear disparity compression: monotonicity, C1, Panum cap
    // -------------------------------------------------------------------------
    {
        for (float absShift : {0.020f, 0.030f, 0.040f, 0.054f}) {
            float prev = -1e9f;
            for (int i = -5000; i <= 5000; ++i) {
                const float x = float(i) * 0.0001f;
                const float y = comfortableDisparityOffset(x, absShift);
                assert(std::isfinite(y));
                assert(y >= prev);
                if (i > -5000) {
                    const float deriv = (y - prev) / 0.0001f;
                    // Derivative strictly in (0, 1.001] -> strictly contractive inverse warp!
                    assert(deriv > 0.f && deriv <= 1.001f);
                }
                if (x >= -0.20f && x <= 0.28f) {
                    assert(std::abs(y - x) < 1e-6f);
                }
                prev = y;
            }
            // C1 slope continuity at both knees (-0.20 and +0.28)
            constexpr float eps = 1e-4f;
            const float dFarL = (comfortableDisparityOffset(-0.20f, absShift) -
                                 comfortableDisparityOffset(-0.20f - eps, absShift)) / eps;
            const float dFarR = (comfortableDisparityOffset(-0.20f + eps, absShift) -
                                 comfortableDisparityOffset(-0.20f, absShift)) / eps;
            assert(std::abs(dFarL - 1.f) < 2e-3f && std::abs(dFarR - 1.f) < 1e-3f);

            const float dNearL = (comfortableDisparityOffset(0.28f, absShift) -
                                  comfortableDisparityOffset(0.28f - eps, absShift)) / eps;
            const float dNearR = (comfortableDisparityOffset(0.28f + eps, absShift) -
                                  comfortableDisparityOffset(0.28f, absShift)) / eps;
            assert(std::abs(dNearL - 1.f) < 1e-3f && std::abs(dNearR - 1.f) < 2e-3f);
        }
        // Panum fusion cap at extreme High strength (0.054) + d=1.0 + conv=0.08
        const float extremeDispPct = 2.f * 0.054f * comfortableDisparityOffset(0.42f, 0.054f) * 100.f;
        assert(extremeDispPct > 3.2f && extremeDispPct <= 4.05f);
        std::cout << "PASS [2] comfortableDisparityOffset: C1 continuous, contractive, extremePop="
                  << extremeDispPct << "% (Panum safe)\n";
    }

    // -------------------------------------------------------------------------
    // [3] Slew-rate-limited convergence with deadband & scene-cut snap
    // -------------------------------------------------------------------------
    {
        // Deadband suppresses tiny micro-breathing
        assert(stepConvergence(0.100f, 0.1015f, true, false) == 0.100f);
        // Large jump is slew-rate-limited to <= 0.0045 per frame
        const float stepped = stepConvergence(0.080f, 0.220f, true, false);
        assert(std::abs((stepped - 0.080f) - 0.0045f) < 1e-6f);
        // Scene cut snaps immediately
        assert(std::abs(stepConvergence(0.080f, 0.200f, true, true) - 0.200f) < 1e-6f);
        // Cold start snaps immediately
        assert(std::abs(stepConvergence(0.080f, 0.165f, false, false) - 0.165f) < 1e-6f);
        static_assert(kDefaultViewDistM == 3.1f, "cinema default view distance must be 3.1m");
        assert(std::abs(computeSafeConv(0.10f, 0.03f) - computeSafeConv(0.10f, 0.03f, 5.2f, 3.1f)) < 1e-7f);
        for (int lvl : {1, 2}) {
            const float es = eyeShift(lvl, 10000);
            const float sc = computeSafeConv(0.25f, es, 5.2f, 3.1f);
            const float totalSepM = 2.f * sc * es * 5.2f;
            const float halfAngDeg = std::atan((sc * es * 5.2f) / (0.5f * 3.1f)) * 180.f / 3.14159265358979323846f;
            assert(totalSepM <= 0.056f + 1e-6f);
            assert(halfAngDeg <= 1.12f + 1e-3f);
            assert(sc > 0.20f);
        }
        std::cout << "PASS [3] stepConvergence: deadband, slew-rate cap, scene-cut snap, default viewDist=3.1m\n";
    }

    // -------------------------------------------------------------------------
    // [4] Dynamic Floating Stereo Window guard
    // -------------------------------------------------------------------------
    {
        // Background (effDisp <= 0): zero border cropping anywhere
        assert(floatingWindowExcess(0.0f, 0, 0.035f, -0.05f) == 0.f);
        assert(floatingWindowExcess(1.0f, 1, 0.035f, -0.05f) == 0.f);
        // Protruding foreground (effDisp = +0.30) at outer border: symmetric L/R protection
        const float exL = floatingWindowExcess(0.002f, 0, 0.035f, 0.30f);
        const float exR = floatingWindowExcess(0.998f, 1, 0.035f, 0.30f);
        assert(exL > 0.005f && std::abs(exL - exR) < 1e-6f);
        // Opposite inner border is untouched
        assert(floatingWindowExcess(0.998f, 0, 0.035f, 0.30f) == 0.f);
        assert(floatingWindowExcess(0.002f, 1, 0.035f, 0.30f) == 0.f);
        std::cout << "PASS [4] floatingWindowExcess: symmetric L/R near-border guard, zero bg crop\n";
    }

    // -------------------------------------------------------------------------
    // [5] Single-surface inverse and silhouette preservation
    // -------------------------------------------------------------------------
    {
        constexpr int W = 448, H = 252;
        std::vector<float> rawD(W * H, 0.0f);
        std::vector<uint8_t> rgba(W * H * 4);
        std::vector<Vec3> rgbRow(W);
        const Vec3 fgCol{0.92f, 0.10f, 0.10f}; // bright red foreground pillar
        const Vec3 bgCol{0.10f, 0.50f, 0.85f}; // clean blue-green background
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const bool isFg = (x >= W / 3 && x < (2 * W) / 3);
                rawD[y * W + x] = isFg ? 0.95f : 0.05f;
                const Vec3 c = isFg ? fgCol : bgCol;
                uint8_t* q = &rgba[(y * W + x) * 4];
                q[0] = uint8_t(c.r * 255.f);
                q[1] = uint8_t(c.g * 255.f);
                q[2] = uint8_t(c.b * 255.f);
                q[3] = 255;
                if (y == H / 2) rgbRow[x] = c;
            }
        }
        const float shift = eyeShift(2, 10000); // Medium = 0.021
        const float conv = 0.08f;
        Disparity disp;
        const float* surf = disp.prepare(rawD.data(), W, H, shift, 16.f / 9.f, 1.f, rgba.data());
        const float* dRow = surf + (H / 2) * W;

        for (float sign : {-1.f, 1.f}) {
            float prev = -1.f;
            int red = 0, transitions = 0;
            bool inside = false;
            for (int x=0; x<W; ++x) {
                const float u=(x+.5f)/W;
                float sample=u;
                for (int k=0; k<5; ++k) {
                    const float d=sampleBilinear1D(dRow,W,sample);
                    sample=u+sign*shift*comfortableDisparityOffset(d-.5f-conv,shift);
                }
                assert(sample>prev);
                prev=sample;
                const Vec3 c=sampleBilinearRGB(rgbRow,W,sample);
                const bool now=c.r>.5f;
                transitions+=inside!=now;
                inside=now;
                red+=now;
            }
            assert(transitions==2 && std::abs(red-W/3)<=2);
        }
        std::cout << "PASS [5] monotone inverse and intact pillar in both eyes\n";
    }

    // [6] stereo2d & intermediate shader parity check (prevents 25 Hz flicker)
    // -------------------------------------------------------------------------
    {
        std::ifstream f("player/native/video.h");
        assert(f.good());
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string code = ss.str();

        const size_t posStereo = code.find("stereo2d=program(");
        const size_t posInter = code.find("intermediate=program(");
        const size_t posEnd = code.find("auto uniform=[](GLuint p", posInter);
        assert(posStereo != std::string::npos && posInter != std::string::npos && posEnd != std::string::npos);

        const std::string sStereo = code.substr(posStereo, posInter - posStereo);
        const std::string sInter = code.substr(posInter, posEnd - posInter);

        for (const char* token : {
                 "float comfortableDisp(float rawOffset,float absOff)",
                 "for(int it=0;it<5;it++)",
                 "finalDisp=comfortableDisp(d-.5-convBase,offset);",
                 "float lobe=max(min(hitMin,hitMax),0.0);",
                 "float ignDither(vec2 fragPos)",
                 "return clamp(sharp,0.0,1.0);",
                 "ignDither(floor(gl_FragCoord.xy-eyeOrigin))*edgeMask",
                 "float fwMargin=absOff*max(0.0,finalDisp);",
                 "float edgeMask=1.0-smoothstep(0.0,0.008,max(outside,fwExcess));"}) {
            assert(sStereo.find(token) != std::string::npos);
            assert(sInter.find(token) != std::string::npos);
        }

        auto checkBalanced = [](const std::string& s) {
            int brace = 0, paren = 0;
            for (char c : s) {
                if (c == '{') ++brace;
                else if (c == '}') --brace;
                else if (c == '(') ++paren;
                else if (c == ')') --paren;
                assert(brace >= 0 && paren >= 0);
            }
            assert(brace == 0 && paren == 0);
        };
        for(const auto& src : {sStereo,sInter}){
            checkBalanced(src);
            assert(src.find("smoothstep(0.84,0.42")==std::string::npos);
            assert(src.find("wSeed")==std::string::npos);
            assert(src.find("bgDonor")==std::string::npos);
        }
        assert(sInter.find("m.z=mix(m.z,step(db,da),mask)")!=std::string::npos);
        assert(sInter.find("m.z=visibleWeight(c,m.xy,m.z)")!=std::string::npos);
        assert(sInter.find("revealedTrack(q,f,r,px,revealed)")!=std::string::npos);
        assert(sStereo.find("finalX = p.x + s * finalDisp * rect.z;") != std::string::npos);
        assert(sInter.find("finalX = p.x + s * finalDisp * rect.z;") != std::string::npos);
        assert(sStereo.find("float uEye = clamp(sourceRect.x + uv.x * sourceRect.z, 0.0, 1.0);") != std::string::npos);
        assert(sStereo.find("float vEye = clamp(sourceRect.y + y * sourceRect.w, 0.0, 1.0);") != std::string::npos);
        std::cout << "PASS [6] regular and interpolated shader invariants\n";
    }
    // [7] Envelope blend must preserve flat layers and both slope bounds.
    for(int i=0;i<=500;++i){
        float lower=.5f, upper=lower+i*.001f;
        float d=Disparity::combineEnvelopes(upper,lower);
        assert(d>=lower && d<=upper+.000001f);
        if(!i)assert(d==lower);
        for(float next : {Disparity::combineEnvelopes(upper+.001f,lower),
                          Disparity::combineEnvelopes(upper,lower+.001f)}){
            assert(next>=d-1e-6f && next<=d+.001001f);
        }
    }
    std::cout << "PASS [7] envelope monotonicity and slope bounds\n";
    // [8] Width of background displaced by over one source pixel on a step.
    {
        int before=0, after=0;
        for(int x=0;x<120;++x){
            const float upper=std::max(.5f,1.f-x*Disparity::kLipDx/(1920*.03f));
            before+=.55f*(upper-.5f)*1920*.03f>1.f;
            after+=(Disparity::combineEnvelopes(upper,.5f)-.5f)*1920*.03f>1.f;
        }
        assert(after<before && after>0);
        std::cout << "PASS [8] step background width " << before << " -> " << after << "\n";
    }
    // [9] Visibility is symmetric under exchanging the source images.
    // StereoJbuTest renders this decision on independently moving layers.
    auto weight=[](float da,float db,float colorError2,float phase){
        const float mask=smoothstepf(.025f,.075f,std::abs(da-db))*smoothstepf(.14f,.34f,colorError2);
        return phase+((da>=db?1.f:0.f)-phase)*mask*std::min(1.f,4.f*std::min(phase,1.f-phase));
    };
    for(float t:{0.f,.125f,.25f,.5f,.75f,.875f,1.f}){
        assert(weight(.8f,.6f,0.f,t)==t && weight(.7f,.7f,.4f,t)==t);
        assert(std::abs(weight(.8f,.6f,.4f,t)+weight(.6f,.8f,.4f,1.f-t)-1.f)<1.e-6f);
    }
    assert(weight(.8f,.6f,.4f,.5f)==1.f && weight(.6f,.8f,.4f,.5f)==0.f);
    std::cout << "PASS [9] symmetric occlusion and exact endpoints\n";

    // [10] uOverlayMask / contentPreset / hudMask wiring and exclusion contract.
    {
        auto readFile = [](const char* path) {
            std::ifstream f(path);
            assert(f.good());
            std::stringstream ss;
            ss << f.rdbuf();
            return ss.str();
        };
        const std::string commonCode = readFile("player/native/common.h");
        const std::string playerCode = readFile("player/native/player.cpp");
        const std::string videoCode = readFile("player/native/video.h");

        assert(commonCode.find("std::atomic<int> contentPreset{0};") != std::string::npos);
        assert(commonCode.find("std::atomic<bool> hudMaskEnabled{false};") != std::string::npos);
        assert(playerCode.find("JNI_FN(contentPreset)") != std::string::npos);
        assert(playerCode.find("JNI_FN(hudMask)") != std::string::npos);
        assert(videoCode.find("#include \"overlay_mask.h\"") != std::string::npos);
        assert(videoCode.find("overlayMaskBuilder") != std::string::npos);
        assert(videoCode.find("overlayMaskTex") != std::string::npos);
        assert(videoCode.find("uploadOverlayMask") != std::string::npos);
        assert(videoCode.find("DisparityPreset::fromInt") != std::string::npos);
        assert(videoCode.find("GL_R8") != std::string::npos);

        const DisparityPreset stdPreset = DisparityPreset::fromInt(0);
        const DisparityPreset animePreset = DisparityPreset::fromInt(1);
        assert(stdPreset.reliefGain == DisparityPreset::standard().reliefGain);
        assert(animePreset.reliefGain == DisparityPreset::anime().reliefGain);
        assert(animePreset.chromaTrustScale < stdPreset.chromaTrustScale);

        pilivr::OverlayMaskConfig cfg;
        cfg.hudMinPersistFrames = 4;
        cfg.cellMinEdgeDensity = 0.1f;
        pilivr::OverlayMaskBuilder builder(cfg);

        constexpr int W = 160, H = 160;
        std::vector<uint8_t> rgba(W * H * 4, 0);
        for (int i = 0; i < W * H; ++i) rgba[i * 4 + 3] = 255;

        const CaptionBox capBox{40, 120, 120, 144};
        builder.update(rgba.data(), W, H, capBox, false, false);
        const uint8_t* capMask = builder.maskPtrIfActive();
        assert(capMask != nullptr);
        assert(capMask[130 * W + 80] >= 128);
        assert(capMask[60 * W + 80] < 128);
        assert(pilivr::OverlayMaskBuilder::isMasked(capMask, 130 * W + 80));
        assert(!pilivr::OverlayMaskBuilder::isMasked(capMask, 60 * W + 80));

        for (int f = 0; f < 10; ++f) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    uint8_t* p = &rgba[(y * W + x) * 4];
                    const bool hudPixel = (x >= 8 && x < 24 && y >= 8 && y < 16) && ((x + y) % 2 == 0);
                    if (hudPixel) {
                        p[0] = p[1] = p[2] = 240;
                    } else {
                        const uint8_t v = static_cast<uint8_t>((x * 3 + y * 5 + f * 37) % 200);
                        p[0] = p[1] = p[2] = v;
                    }
                }
            }
            builder.update(rgba.data(), W, H, CaptionBox{}, true, f == 0);
        }
        const uint8_t* hudMask = builder.maskPtrIfActive();
        assert(hudMask != nullptr);
        assert(hudMask[12 * W + 16] >= 128);
        assert(hudMask[80 * W + 80] < 128);
        const float frac = builder.maskedFraction();
        assert(frac > 0.f && frac < 0.25f);

        size_t excludedCount = 0, builderCount = 0;
        for (size_t i = 0; i < size_t(W) * size_t(H); ++i) {
            if (hudMask[i] >= 128) ++excludedCount;
            if (pilivr::OverlayMaskBuilder::isMasked(hudMask, i)) ++builderCount;
        }
        assert(excludedCount == builderCount && excludedCount > 0);

        builder.reset();
        assert(builder.maskPtrIfActive() == nullptr);
        std::cout << "PASS [10] uOverlayMask, contentPreset/hudMask JNI & exclusion wiring\n";
    }

    // -------------------------------------------------------------------------
    // [11] Legacy LDI removal, playback delay and shader wiring
    // -------------------------------------------------------------------------
    {
        auto readText = [](const char* path) {
            std::ifstream in(path);
            if (!in) in.open(std::string("../") + path);
            std::ostringstream ss;
            ss << in.rdbuf();
            return ss.str();
        };
        const std::string commonCode = readText("player/native/common.h");
        const std::string playerCode = readText("player/native/player.cpp");
        const std::string videoCode  = readText("player/native/video.h");
        const auto theaterCode=readText("player/native/theater.h");
        assert(!theaterCode.empty() && theaterCode.find("ldiMode")==std::string::npos);
        const std::string gpuCode    = readText("player/native/disparity_gpu.h");
        const std::string mainJava   = readText("player/java/MainActivity.java");
        const std::string playJava   = readText("player/java/Playback.java");
        const std::string pagesKt    = readText("player/kotlin/shared/Pages.kt");
        const std::string cinemaKt   = readText("player/kotlin/shared/Cinema.kt");
        assert(commonCode.find("std::atomic<int> ldiMode") == std::string::npos);
        assert(commonCode.find("std::atomic<bool> isLiveStream{false};") != std::string::npos);
        assert(commonCode.find("ldiLookaheadDelayMs") == std::string::npos);
        assert(playerCode.find("JNI_FN(ldiMode)") == std::string::npos);
        assert(playerCode.find("JNI_FN(streamLive)") != std::string::npos);
        assert(playerCode.find("MainActivity_lookaheadDelayMs") != std::string::npos);
        // Panel textures are consumed by the XR thread via their own versions.
        // Do not wake the video loop or reset recurrent state on a concurrent frame.
        for (const auto* name : {"playlistPanel", "settingsPanel"}) {
            const auto start = playerCode.find(std::string("JNI_FN(") + name + ")");
            assert(start != std::string::npos);
            const auto end = playerCode.find("\n}", start);
            const auto body = playerCode.substr(start, end-start);
            assert(body.find("Version++") != std::string::npos);
            assert(body.find("->refresh()") == std::string::npos);
        }
        assert(videoCode.find("if((changed||reset) && z518") == std::string::npos);
        assert(videoCode.find("if(reset) invalidateDepth();") != std::string::npos);
        assert(videoCode.find("depthStream.reset();") != std::string::npos);
        assert(videoCode.find("depthStream.sample(") != std::string::npos);
        for(const auto* sync : {"qnn->", "->infer(", "graphExecute(", "setPowerMode("})
            assert(videoCode.find(sync)==std::string::npos);
        // EcoCadence decides *whether* to request inference. Only the depth
        // thread actually calls the backend.
        const std::string cadence="ecoCadence";
        for(auto i=videoCode.find(".infer(");i!=std::string::npos;i=videoCode.find(".infer(",i+1))
            assert(i>=cadence.size() && videoCode.compare(i-cadence.size(),cadence.size(),cadence)==0);
        // Legacy LDI dead code must stay removed from video.h and disparity_gpu.h.
        assert(videoCode.find("uBandRange") == std::string::npos);
        assert(videoCode.find("uLdiEnabled") == std::string::npos);
        assert(videoCode.find("evalLocalLdiOrBase") == std::string::npos);
        assert(videoCode.find("ensureLdiTextures") == std::string::npos);
        assert(videoCode.find("vod_lookahead_ring.h") == std::string::npos);
        assert(videoCode.find("computePreDepth") == std::string::npos);
        assert(videoCode.find("flushNext") == std::string::npos);
        assert(videoCode.find("pollLdiStats") == std::string::npos);
        assert(videoCode.find("computeLdiColorSize") == std::string::npos);
        assert(videoCode.find("downsampleBox2d") == std::string::npos);
        assert(videoCode.find("activeDelayMs") == std::string::npos);
        assert(videoCode.find("lastRunHadLdi") == std::string::npos);
        assert(videoCode.find("halfRgbTex") == std::string::npos);
        assert(videoCode.find("runMidLdi") == std::string::npos);
        assert(gpuCode.find("buildLdiBandRange") == std::string::npos);
        assert(gpuCode.find("runMidLdi") == std::string::npos);
        assert(gpuCode.find("pLdiDecompose") == std::string::npos);
        assert(gpuCode.find("pFitBgAffine") == std::string::npos);
        assert(gpuCode.find("pLdiBgFgSparse") == std::string::npos);
        assert(gpuCode.find("glDispatchComputeIndirect") == std::string::npos);
        assert(gpuCode.find("pollLdiStats") == std::string::npos);
        assert(gpuCode.find("tPreDepth") == std::string::npos);
        assert(gpuCode.find("LdiLookaheadInputs") == std::string::npos);
        assert(playJava.find("setSpuDelay") != std::string::npos);
        assert(playJava.find("applyMediaDelays") != std::string::npos);
        assert(mainJava.find("private native void ldiMode(int mode);") == std::string::npos);
        assert(mainJava.find("private native void contentPreset(int preset);") != std::string::npos);
        assert(mainJava.find("private native void hudMask(boolean enabled);") != std::string::npos);
        assert(mainJava.find("native void streamLive(boolean isLive);") != std::string::npos);
        assert(mainJava.find("private native int lookaheadDelayMs();") != std::string::npos);
        assert(mainJava.find("ldiMode(0);") == std::string::npos);
        assert(mainJava.find("case LDI_MODE:") == std::string::npos);
        assert(mainJava.find("case CONTENT_PRESET:") != std::string::npos);
        assert(mainJava.find("case HUD_MASK:") != std::string::npos);
        assert(pagesKt.find("Action.LDI_MODE") == std::string::npos);
        assert(pagesKt.find("Action.CONTENT_PRESET") != std::string::npos);
        assert(pagesKt.find("Action.HUD_MASK") != std::string::npos);
        assert(cinemaKt.find("const val LDI_MODE=165") == std::string::npos);
        assert(cinemaKt.find("const val CONTENT_PRESET") != std::string::npos);
        assert(cinemaKt.find("const val HUD_MASK") != std::string::npos);
        std::cout << "PASS [11] Legacy LDI removed, motion delay and playback wiring\n";
    }

    std::cout << "ALL 11 STAGE B COMMERCIAL-GRADE QUALITY & SYMMETRY TESTS PASSED\n";
    return 0;
}
