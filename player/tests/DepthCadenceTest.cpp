#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "depth_cadence.h"
#include "disparity_gpu.h"

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void checkNoGlError(const char* where) {
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        throw std::runtime_error(std::string("GL error ") + std::to_string(err) + " at " + where);
    }
}

DepthCadenceInput baseInput() {
    DepthCadenceInput in;
    in.ptsNs = 1'000'000'000LL;
    in.lastInferPtsNs = 983'333'333LL;  // 16.667ms earlier
    in.sourcePeriodNs = 16'666'667LL;
    in.trackFps = 60.f;
    in.lastInferMs = 12.0;
    in.consecutivePropagated = 0;
    in.motionReady = true;
    in.hasAnchorDepth = true;
    return in;
}

void testCadence() {
    const DepthCadenceConfig cfg;

    // 1. Normal 24/25/30fps streams with NPU inside budget: 100% InferFull.
    for (float fps : {24.f, 25.f, 30.f}) {
        const int64_t period = int64_t(1e9 / fps + 0.5);
        for (int64_t delta : {period / 2, period, period * 3 / 2}) {
            DepthCadenceInput in = baseInput();
            in.trackFps = fps;
            in.sourcePeriodNs = period;
            in.lastInferMs = 14.0;
            in.ptsNs = in.lastInferPtsNs + delta;
            require(decideDepthAction(in, cfg) == DepthAction::InferFull,
                    "normal low-fps stream must always InferFull");
        }
    }

    // 2. 60fps high-FPS cadence simulation: real PTS advances 1 frame at a time,
    //    NPU runs ~30Hz (InferFull/PropagateFlow alternating) with 60fps real output.
    {
        DepthCadenceInput in = baseInput();
        int64_t lastInferPts = in.lastInferPtsNs;
        int propStreak = 0, inferred = 0, propagated = 0;
        const int64_t period = 16'666'667LL;
        const int frames = 600;  // ~10s at 60fps
        for (int f = 0; f < frames; ++f) {
            const int64_t pts = in.ptsNs + int64_t(f) * period;
            DepthCadenceInput step = in;
            step.ptsNs = pts;
            step.lastInferPtsNs = lastInferPts;
            step.consecutivePropagated = propStreak;
            const DepthAction a = decideDepthAction(step, cfg);
            if (a == DepthAction::InferFull) {
                ++inferred;
                lastInferPts = pts;
                propStreak = 0;
                require(propStreak <= cfg.maxConsecutivePropagated, "cap sanity");
            } else {
                ++propagated;
                ++propStreak;
            }
            require(propStreak <= cfg.maxConsecutivePropagated,
                    "never exceed maxConsecutivePropagated at 60fps");
        }
        const double elapsedS = double(int64_t(frames - 1) * period) * 1e-9;
        const double npuHz = inferred / elapsedS;
        const double outFps = frames / elapsedS;
        require(npuHz > 27.0 && npuHz < 33.0, "60fps NPU cadence should be ~30Hz, got " + std::to_string(npuHz));
        require(outFps > 59.0 && outFps < 60.5, "output stays at real 60fps");
        require(propagated > 250, "expected roughly half the frames GPU-propagated");

        // Alternation pattern check on clean steady state.
        in.lastInferPtsNs = in.ptsNs - period;
        in.consecutivePropagated = 0;
        require(decideDepthAction(in, cfg) == DepthAction::PropagateFlow, "frame +1 should propagate at 60fps");
        in.ptsNs += period;
        in.consecutivePropagated = 1;
        require(decideDepthAction(in, cfg) == DepthAction::InferFull, "frame +2 should run NPU at 60fps");

        // PTS period alone (trackFps unknown) also detects high-FPS.
        in.trackFps = 0.f;
        in.ptsNs = in.lastInferPtsNs + period;
        in.consecutivePropagated = 0;
        require(decideDepthAction(in, cfg) == DepthAction::PropagateFlow, "sourcePeriodNs detects 60fps");
    }

    // 3. Hard cap on consecutive propagated frames.
    {
        DepthCadenceInput in = baseInput();
        in.ptsNs = in.lastInferPtsNs + 1'000'000LL;  // only 1ms since last infer
        in.consecutivePropagated = cfg.maxConsecutivePropagated;
        require(decideDepthAction(in, cfg) == DepthAction::InferFull, "maxConsecutivePropagated cap");
    }

    // 4. Guard conditions force InferFull.
    {
        auto expectInfer = [](DepthCadenceInput in, const char* why) {
            require(decideDepthAction(in) == DepthAction::InferFull, std::string("expected InferFull: ") + why);
        };
        DepthCadenceInput in = baseInput();
        in.enabled = false; expectInfer(in, "!enabled");
        in = baseInput(); in.motionReady = false; expectInfer(in, "!motionReady");
        in = baseInput(); in.interpolating = true; expectInfer(in, "interpolating");
        in = baseInput(); in.hasAnchorDepth = false; expectInfer(in, "!hasAnchorDepth");
        in = baseInput(); in.sceneCut = true; expectInfer(in, "sceneCut");
        in = baseInput(); in.settingsChanged = true; expectInfer(in, "settingsChanged");
        in = baseInput(); in.pausedOrPreview = true; expectInfer(in, "pausedOrPreview");
        in = baseInput(); in.lastInferPtsNs = 0; expectInfer(in, "lastInferPtsNs<=0");
        in = baseInput(); in.ptsNs = in.lastInferPtsNs; expectInfer(in, "ptsDelta<=0");
        in = baseInput(); in.ptsNs = in.lastInferPtsNs - 16'666'667LL; expectInfer(in, "non-monotonic PTS");
        in = baseInput(); in.ptsNs = in.lastInferPtsNs + 80'000'001LL; expectInfer(in, "large PTS gap > maxGapNs");
        in = baseInput(); in.trackFps = NAN; in.sourcePeriodNs = 0; expectInfer(in, "NaN fps & unknown period");
    }

    // 5. 30fps thermal overload: lastInferMs=40ms on 33.3ms period -> propagate between NPU refreshes.
    {
        DepthCadenceInput in = baseInput();
        in.trackFps = 30.f;
        in.sourcePeriodNs = 33'333'333LL;
        in.lastInferMs = 40.0;
        in.ptsNs = in.lastInferPtsNs + 33'333'333LL;  // 1 source frame after last infer
        in.consecutivePropagated = 0;
        require(decideDepthAction(in, cfg) == DepthAction::PropagateFlow, "30fps overload propagates frame 1");
        in.ptsNs += 33'333'333LL;  // ~66.7ms since last infer -> over intervalMs*0.92
        in.consecutivePropagated = 1;
        require(decideDepthAction(in, cfg) == DepthAction::InferFull, "overload refresh once interval elapsed");
        in.ptsNs = in.lastInferPtsNs + 33'333'333LL;
        in.consecutivePropagated = cfg.maxConsecutivePropagated;
        require(decideDepthAction(in, cfg) == DepthAction::InferFull, "overload still bounded by maxConsecutivePropagated");

        // 24fps slow NPU (45ms) overloads too, but healthy 20ms NPU does not.
        in.trackFps = 24.f; in.sourcePeriodNs = 41'666'667LL; in.lastInferMs = 45.0;
        in.consecutivePropagated = 0;
        require(decideDepthAction(in, cfg) == DepthAction::PropagateFlow, "24fps thermal overload propagates");
        in.lastInferMs = 20.0;
        require(decideDepthAction(in, cfg) == DepthAction::InferFull, "24fps within budget stays 1:1");
    }

    std::printf("[PASS] depth_cadence unit tests\n");
}

EGLDisplay gDisplay = EGL_NO_DISPLAY;
EGLContext gContext = EGL_NO_CONTEXT;

void setupEgl() {
    if (gContext != EGL_NO_CONTEXT) return;
    gDisplay = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    if (gDisplay == EGL_NO_DISPLAY) gDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    require(gDisplay != EGL_NO_DISPLAY, "eglGetPlatformDisplay failed");
    require(eglInitialize(gDisplay, nullptr, nullptr) == EGL_TRUE, "eglInitialize failed");
    require(eglBindAPI(EGL_OPENGL_ES_API) == EGL_TRUE, "eglBindAPI failed");

    const EGLint cfgAttribs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_NONE
    };
    EGLConfig config = nullptr;
    EGLint count = 0;
    require(eglChooseConfig(gDisplay, cfgAttribs, &config, 1, &count) == EGL_TRUE && count >= 1,
            "eglChooseConfig failed");
    const EGLint ctxAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 1,
        EGL_NONE
    };
    gContext = eglCreateContext(gDisplay, config, EGL_NO_CONTEXT, ctxAttribs);
    require(gContext != EGL_NO_CONTEXT, "eglCreateContext (GLES 3.1) failed");
    require(eglMakeCurrent(gDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, gContext) == EGL_TRUE,
            "eglMakeCurrent surfaceless failed");
    std::printf("[INFO] GL_RENDERER=%s GL_VERSION=%s\n",
                reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                reinterpret_cast<const char*>(glGetString(GL_VERSION)));
}

GLuint makeTex(int w, int h, GLint internalFmt, GLenum format, GLenum type, const void* data, GLint filter) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, internalFmt, w, h);
    if (data) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, format, type, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    checkNoGlError("makeTex");
    return tex;
}

std::vector<float> readTexRgba(GLuint tex, int w, int h) {
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
            "FBO incomplete for texture readback");
    std::vector<float> out(size_t(w) * size_t(h) * 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_FLOAT, out.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    checkNoGlError("readTexRgba");
    return out;
}

std::vector<float> checkLipschitz(const std::vector<float>& d, int w, int h, float dx, float dy,
                                  const char* label, float tol = 1e-4f) {
    float worstH = 0.f, worstV = 0.f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float v = d[size_t(y) * w + x];
            require(std::isfinite(v), std::string(label) + ": non-finite depth");
            if (x + 1 < w) worstH = std::max(worstH, std::fabs(d[size_t(y) * w + x + 1] - v));
            if (y + 1 < h) worstV = std::max(worstV, std::fabs(d[size_t(y + 1) * w + x] - v));
        }
    }
    require(worstH <= dx + tol && worstV <= dy + tol,
            std::string(label) + " Lipschitz violation: dxErr=" + std::to_string(worstH)
            + " (limit " + std::to_string(dx + tol) + ") dyErr=" + std::to_string(worstV)
            + " (limit " + std::to_string(dy + tol) + ")");
    return d;
}

double meanRect(const std::vector<float>& d, int w, int x0, int x1, int y0, int y1) {
    double sum = 0.0;
    int n = 0;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) { sum += d[size_t(y) * w + x]; ++n; }
    return sum / std::max(1, n);
}

std::vector<float> readSsbo(GLuint buf, size_t bytes) {
    std::vector<float> out(bytes / sizeof(float), 0.f);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    void* p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, GLsizeiptr(bytes), GL_MAP_READ_BIT);
    require(p != nullptr, "glMapBufferRange failed for SSBO snapshot");
    std::memcpy(out.data(), p, bytes);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    return out;
}

void testGpuPropagation() {
    setupEgl();

    const int w = 320, h = 176;
    const float shift = 0.03f;
    const float aspect = float(w) / float(h);
    const float dx = std::min(Disparity::kLipDx, Disparity::kLipDxShift * shift) / (shift * w);
    const float dy = std::min(Disparity::kLipDy, Disparity::kLipDyShift * shift) / (shift * h * aspect);
    const int barPrevL = 80, barPrevR = 120;
    const int shiftPx = 8;
    const int barCurL = barPrevL + shiftPx, barCurR = barPrevR + shiftPx;  // [88,128)
    const int barTop = 16, barBot = h - 16;

    // Previous depth surface: bg 0.35, fg bar 0.72 (already smooth/Lipschitz).
    std::vector<float> prevD(size_t(w) * h, 0.35f);
    for (int y = barTop; y < barBot; ++y)
        for (int x = barPrevL; x < barPrevR; ++x)
            prevD[size_t(y) * w + x] = 0.72f;

    // Guides: bg dark blue, fg bright orange.
    const auto packRgba = [](float r, float g, float b) {
        uint32_t u = 0;
        const uint8_t c[4] = {uint8_t(r * 255.f + 0.5f), uint8_t(g * 255.f + 0.5f),
                              uint8_t(b * 255.f + 0.5f), 255};
        std::memcpy(&u, c, 4);
        return u;
    };
    const uint32_t cBg = packRgba(0.20f, 0.30f, 0.50f);
    const uint32_t cFg = packRgba(0.90f, 0.60f, 0.20f);
    std::vector<uint32_t> prevGuide(size_t(w) * h, cBg), curGuide(size_t(w) * h, cBg);
    for (int y = barTop; y < barBot; ++y) {
        for (int x = barPrevL; x < barPrevR; ++x) prevGuide[size_t(y) * w + x] = cFg;
        for (int x = barCurL; x < barCurR; ++x) curGuide[size_t(y) * w + x] = cFg;
    }

    // Flow textures: refSize = textureSize*8 = (320,176) so vectors are in guide pixels.
    const int fw = w / 8, fh = h / 8;
    std::vector<float> revFlow(size_t(fw) * fh * 4, 0.f), fwdFlow(size_t(fw) * fh * 4, 0.f);
    for (int i = 0; i < fw * fh; ++i) {
        revFlow[size_t(i) * 4 + 0] = -float(shiftPx);  // cur -> prev
        revFlow[size_t(i) * 4 + 1] = 0.f;
        fwdFlow[size_t(i) * 4 + 0] = float(shiftPx);   // prev -> cur
        fwdFlow[size_t(i) * 4 + 1] = 0.f;
        revFlow[size_t(i) * 4 + 3] = 1.f;
        fwdFlow[size_t(i) * 4 + 3] = 1.f;
    }

    std::vector<float> prevDepthRgba(size_t(w) * h * 4, 1.f);
    for (size_t i = 0; i < prevD.size(); ++i) prevDepthRgba[i * 4] = prevD[i];
    GLuint prevDepthTex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, prevDepthRgba.data(), GL_LINEAR);
    std::vector<float> zeros(size_t(w) * h * 4, 0.f);
    GLuint outDepthTex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, zeros.data(), GL_NEAREST);
    GLuint outR16Tex = makeTex(w, h, GL_R16F, GL_RED, GL_FLOAT, prevD.data(), GL_NEAREST);
    GLuint curGuideTex = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, curGuide.data(), GL_NEAREST);
    GLuint prevGuideTex = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, prevGuide.data(), GL_LINEAR);
    GLuint fwdTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, fwdFlow.data(), GL_NEAREST);
    GLuint revTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, revFlow.data(), GL_NEAREST);

    {
        DisparityGpu gpu;
        require(gpu.init(), "DisparityGpu init failed");

        // Anchor motion uses a 960x536 reference independent of the model.
        require(gpu.pAlignDepth && gpu.ensureSize(w,h), "async alignment unavailable");
        const GLuint anchorRaw=gpu.bRawRing[0];
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,anchorRaw);
        glBufferData(GL_SHADER_STORAGE_BUFFER,prevD.size()*sizeof(float),prevD.data(),GL_STREAM_DRAW);
        auto anchorFlow=[&](float dx){
            std::vector<float> field(120*67*4);
            for(size_t i=0;i<field.size();i+=4) field[i]=dx;
            return makeTex(120,67,GL_RGBA16F,GL_RGBA,GL_FLOAT,field.data(),GL_LINEAR);
        };
        GLuint af=anchorFlow(shiftPx*960.f/w), ar=anchorFlow(-shiftPx*960.f/w);
        auto aligned=[&](GLuint f,GLuint r,GLuint guide=0,GLuint mask=0){
            const GLuint buf=gpu.alignDepth(anchorRaw,w,h,f,r,guide,mask);
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            return readSsbo(buf,prevD.size()*sizeof(float));
        };
        auto moved=aligned(af,ar);
        for(int x=0;x<w;++x){
            const float expected=x>=barCurL && x<barCurR?.72f:.35f;
            require(std::abs(moved[(h/2)*w+x]-expected)<1e-4f,"anchor depth did not follow moving bar");
        }
        require(aligned(af,af)==prevD && aligned(0,0)==prevD,"invalid anchor pair must use unwarped depth");
        // Only the bar moves. Back-projecting the newly visible blue strip
        // hits the previous orange bar. Its background is visible to the left.
        auto barFlow=[&](int first,int last,int sign){
            std::vector<float> field(120*67*4);
            for(int k=0;k<120*67;++k){
                float x=(8*(k%120)+4)*w/960.f;
                if(x>=first && x<last)field[4*k]=sign*shiftPx*960.f/w;
            }
            return makeTex(120,67,GL_RGBA16F,GL_RGBA,GL_FLOAT,field.data(),GL_NEAREST);
        };
        GLuint bf=barFlow(barPrevL,barPrevR,1),br=barFlow(barCurL,barCurR,-1);
        const auto recovered=aligned(bf,br,curGuideTex);
        const auto wrongColor=aligned(bf,br,prevGuideTex);
        const auto rejected=aligned(bf,bf,curGuideTex);
        const auto masked=aligned(bf,br,curGuideTex,prevGuideTex);
        for(int x=barPrevL;x<barCurL;++x){
            const int i=(h/2)*w+x;
            require(std::abs(recovered[i]-.35f)<1e-4f,"revealed strip kept old foreground depth");
            require(wrongColor[i]==prevD[i] && rejected[i]==prevD[i] && masked[i]==prevD[i],
                    "unverified reveal or overlay borrowed background depth");
        }
        require(recovered[(h/2)*w+barCurL+1]==.72f,"reveal overwrote the moving bar");
        glDeleteTextures(1,&bf);glDeleteTextures(1,&br);
        std::puts("[PASS] anchor reveal with motion, color and mask rejection");
        glDeleteTextures(1,&af);glDeleteTextures(1,&ar);
        std::printf("[PASS] GPU asynchronous anchor alignment\n");

        // Fresh standalone propagation into RGBA16F via pLipVImg imageStore.
        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   fwdTex, revTex, w, h, shift, aspect, true),
                "propagateDepth (RGBA16F) failed");
        std::vector<float> surf;
        require(gpu.readback(surf, w, h), "readback of propagated SSBO failed");
        checkLipschitz(surf, w, h, dx, dy, "propagated SSBO");

        std::vector<float> texRgba = readTexRgba(outDepthTex, w, h);
        std::vector<float> texDepth(size_t(w) * h);
        for (size_t i = 0; i < texDepth.size(); ++i) texDepth[i] = texRgba[i * 4];
        checkLipschitz(texDepth, w, h, dx, dy, "propagated RGBA16F texture", 0.0012f);
        for (size_t i = 0; i < surf.size(); ++i) {
            require(std::fabs(surf[i] - texDepth[i]) < 0.002f,
                    "imageStore output differs from SSBO surf");
        }

        // Verify bar shifted to [88,128) and vacated left strip became background.
        const double newInterior = meanRect(surf, w, barCurL + 6, barCurR - 9, 40, h - 40);
        const double vacatedLeft = meanRect(surf, w, barPrevL, barPrevL + 5, 40, h - 40);
        const double rightAdded = meanRect(surf, w, barPrevR, barPrevR + 3, 40, h - 40);
        std::printf("[INFO] shifted interior=%.4f vacatedLeft=%.4f rightAdded=%.4f\n",
                    newInterior, vacatedLeft, rightAdded);
        require(newInterior > 0.68 && newInterior < 0.76, "foreground bar interior did not shift accurately");
        require(vacatedLeft < 0.45, "vacated left strip should fall back to background depth");
        require(rightAdded > 0.62, "new right strip of bar should acquire foreground depth");

        // Snapshot temporal state & buffers after a temporal run(), then verify propagateDepth leaves it untouched.
        std::vector<float> raw(size_t(w) * h, 0.5f);
        pilivr::TemporalFrameParams tp{};
        tp.enabled = true;
        tp.reset = true;
        require(gpu.run(raw.data(), curGuideTex, outR16Tex, w, h, shift, aspect, &tp), "temporal run() failed");
        tp.reset = false;
        require(gpu.run(raw.data(), curGuideTex, outR16Tex, w, h, shift, aspect, &tp), "temporal run() #2 failed");
        require(gpu.tempHasHistory, "temporal history should exist before isolation check");

        const int savedTempSlot = gpu.tempSlot;
        const int savedRawSlot = gpu.rawSlot;
        const size_t stateBytes = size_t(w) * size_t(h) * 4 * sizeof(float);
        const auto snapT0 = readSsbo(gpu.bTempState[0], stateBytes);
        const auto snapT1 = readSsbo(gpu.bTempState[1], stateBytes);
        const auto snapPersist = readSsbo(gpu.bTempPersist, size_t(w) * h * sizeof(float));

        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   fwdTex, revTex, w, h, shift, aspect, true),
                "propagateDepth after run() failed");
        require(gpu.tempSlot == savedTempSlot && gpu.tempHasHistory
                && gpu.rawSlot == savedRawSlot,
                "propagateDepth mutated temporal scalar state");
        require(readSsbo(gpu.bTempState[0], stateBytes) == snapT0
                && readSsbo(gpu.bTempState[1], stateBytes) == snapT1
                && readSsbo(gpu.bTempPersist, size_t(w) * h * sizeof(float)) == snapPersist,
                "propagateDepth mutated temporal history SSBOs");
        std::printf("[PASS] temporal state & history zero-pollution check\n");

        // Corrupt FB consistency (fbConf == 0): flow weights are rejected, and
        // multi-hypothesis + local color-matched disocclusion recovery replaces
        // the stale unwarped foreground on the vacated trailing strip.
        std::vector<float> badFwd(size_t(fw) * fh * 4, 0.f);
        for (int i = 0; i < fw * fh; ++i) {
            badFwd[size_t(i) * 4 + 0] = 55.0f;
            badFwd[size_t(i) * 4 + 1] = 40.0f;
            badFwd[size_t(i) * 4 + 3] = 1.f;
        }
        GLuint badFwdTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, badFwd.data(), GL_NEAREST);
        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   badFwdTex, revTex, w, h, shift, aspect, true),
                "propagateDepth with inconsistent flow failed");
        std::vector<float> badSurf;
        require(gpu.readback(badSurf, w, h), "readback after corrupt flow failed");
        checkLipschitz(badSurf, w, h, dx, dy, "corrupt-flow propagated SSBO");
        const double staticBar = meanRect(badSurf, w, barPrevL + 2, barPrevL + 6, 40, h - 40);
        const double staticRight = meanRect(badSurf, w, barPrevR, barCurR - 3, 40, h - 40);
        std::printf("[INFO] corrupt flow vacatedBar=%.4f rightStrip=%.4f\n", staticBar, staticRight);
        require(staticBar < 0.45,
                "FB-rejected flow must not leave stale foreground depth on vacated background");

        // Zero reverse flow with inconsistent forward flow (fbConf == 0 everywhere).
        std::vector<float> zeroRevFlow(size_t(fw) * fh * 4, 0.f);
        for (int i = 0; i < fw * fh; ++i) zeroRevFlow[size_t(i) * 4 + 3] = 1.f;
        GLuint zfTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, zeroRevFlow.data(), GL_NEAREST);
        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   badFwdTex, zfTex, w, h, shift, aspect, true),
                "broken-flow (rev=0, fbConf=0) propagateDepth failed");
        std::vector<float> zeroSurf;
        require(gpu.readback(zeroSurf, w, h), "broken-flow reference readback failed");
        checkLipschitz(zeroSurf, w, h, dx, dy, "broken-flow propagated SSBO");
        const double zeroVacated = meanRect(zeroSurf, w, barPrevL + 1, barPrevL + 7, 40, h - 40);
        std::printf("[INFO] rev=0 fbConf=0 vacated=%.4f\n", zeroVacated);
        require(zeroVacated < 0.45, "broken flow with zero rev must recover vacated background");
        glDeleteTextures(1, &zfTex);
        glDeleteTextures(1, &badFwdTex);

        // NaN / Inf / absurd flow magnitudes must be sanitized without NaN output.
        std::vector<float> nanRev(size_t(fw) * fh * 4, 0.f), nanFwd(size_t(fw) * fh * 4, 0.f);
        for (int i = 0; i < fw * fh; ++i) {
            nanRev[size_t(i) * 4 + 0] = (i % 3 == 0) ? NAN : (i % 3 == 1 ? 1e6f : -8.f);
            nanFwd[size_t(i) * 4 + 0] = (i % 3 == 0) ? INFINITY : 8.f;
            nanRev[size_t(i) * 4 + 3] = 1.f;
            nanFwd[size_t(i) * 4 + 3] = 1.f;
        }
        GLuint nanRevTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, nanRev.data(), GL_NEAREST);
        GLuint nanFwdTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, nanFwd.data(), GL_NEAREST);
        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   nanFwdTex, nanRevTex, w, h, shift, aspect, true),
                "propagateDepth with NaN flow failed");
        std::vector<float> nanSurf;
        require(gpu.readback(nanSurf, w, h), "readback after NaN flow failed");
        checkLipschitz(nanSurf, w, h, dx, dy, "NaN-flow propagated SSBO");
        glDeleteTextures(1, &nanRevTex);
        glDeleteTextures(1, &nanFwdTex);

        // Fallback path: outRgba16f=false -> pLipV + PBO into GL_R16F texture.
        require(gpu.propagateDepth(prevDepthTex, outR16Tex, curGuideTex, prevGuideTex,
                                   fwdTex, revTex, w, h, shift, aspect, false),
                "propagateDepth (R16F PBO fallback) failed");
        std::vector<float> r16Rgba = readTexRgba(outR16Tex, w, h);
        std::vector<float> r16Depth(size_t(w) * h);
        for (size_t i = 0; i < r16Depth.size(); ++i) r16Depth[i] = r16Rgba[i * 4];
        checkLipschitz(r16Depth, w, h, dx, dy, "R16F PBO fallback texture", 0.0012f);
        const double r16Interior = meanRect(r16Depth, w, barCurL + 6, barCurR - 9, 40, h - 40);
        require(r16Interior > 0.68 && r16Interior < 0.76, "PBO fallback bar shift mismatch");
    }

    glDeleteTextures(1, &prevDepthTex);
    glDeleteTextures(1, &outDepthTex);
    glDeleteTextures(1, &outR16Tex);
    glDeleteTextures(1, &curGuideTex);
    glDeleteTextures(1, &prevGuideTex);
    glDeleteTextures(1, &fwdTex);
    glDeleteTextures(1, &revTex);

    std::printf("[PASS] GPU optical-flow depth propagation tests\n");
}

void testGpuTrailingDisocclusion() {
    setupEgl();

    const int w = 320, h = 176;
    const float shift = 0.03f;
    const float aspect = float(w) / float(h);
    const float dx = std::min(Disparity::kLipDx, Disparity::kLipDxShift * shift) / (shift * w);
    const float dy = std::min(Disparity::kLipDy, Disparity::kLipDyShift * shift) / (shift * h * aspect);
    const int barPrevL = 80, barPrevR = 120;
    const int barCurL = 96, barCurR = 136;
    const int barTop = 16, barBot = h - 16;
    const int revealL = barPrevL, revealR = 88;  // [80,88): every pixel has prevGuide bg at x-9.

    std::vector<float> prevD(size_t(w) * h, 0.35f);
    for (int y = barTop; y < barBot; ++y)
        for (int x = barPrevL; x < barPrevR; ++x)
            prevD[size_t(y) * w + x] = 0.72f;

    const auto packRgba = [](float r, float g, float b) {
        uint32_t u = 0;
        const uint8_t c[4] = {uint8_t(r * 255.f + 0.5f), uint8_t(g * 255.f + 0.5f),
                              uint8_t(b * 255.f + 0.5f), 255};
        std::memcpy(&u, c, 4);
        return u;
    };
    const uint32_t cBg = packRgba(0.20f, 0.30f, 0.50f);
    const uint32_t cFg = packRgba(0.90f, 0.60f, 0.20f);
    std::vector<uint32_t> prevGuide(size_t(w) * h, cBg), curGuide(size_t(w) * h, cBg);
    for (int y = barTop; y < barBot; ++y) {
        for (int x = barPrevL; x < barPrevR; ++x) prevGuide[size_t(y) * w + x] = cFg;
        for (int x = barCurL; x < barCurR; ++x) curGuide[size_t(y) * w + x] = cFg;
    }

    // rev == 0 while fwd is large -> fbConf == 0, primaryTrust == 0 in the revealed strip,
    // and prevGuide(uv) still shows stale foreground color there.
    const int fw = w / 8, fh = h / 8;
    std::vector<float> revFlow(size_t(fw) * fh * 4, 0.f), fwdFlow(size_t(fw) * fh * 4, 0.f);
    for (int i = 0; i < fw * fh; ++i) {
        fwdFlow[size_t(i) * 4 + 0] = 55.0f;
        fwdFlow[size_t(i) * 4 + 1] = 40.0f;
        revFlow[size_t(i) * 4 + 3] = 1.f;
        fwdFlow[size_t(i) * 4 + 3] = 1.f;
    }

    std::vector<float> prevDepthRgba(size_t(w) * h * 4, 1.f);
    for (size_t i = 0; i < prevD.size(); ++i) prevDepthRgba[i * 4] = prevD[i];
    std::vector<float> zeros(size_t(w) * h * 4, 0.f);
    GLuint prevDepthTex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, prevDepthRgba.data(), GL_LINEAR);
    GLuint outDepthTex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, zeros.data(), GL_NEAREST);
    GLuint outR16Tex = makeTex(w, h, GL_R16F, GL_RED, GL_FLOAT, prevD.data(), GL_NEAREST);
    GLuint curGuideTex = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, curGuide.data(), GL_NEAREST);
    GLuint prevGuideTex = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, prevGuide.data(), GL_LINEAR);
    GLuint fwdTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, fwdFlow.data(), GL_NEAREST);
    GLuint revTex = makeTex(fw, fh, GL_RGBA16F, GL_RGBA, GL_FLOAT, revFlow.data(), GL_NEAREST);

    {
        DisparityGpu gpu;
        require(gpu.init(), "DisparityGpu init failed (disocclusion test)");

        std::vector<float> raw(size_t(w) * h, 0.5f);
        pilivr::TemporalFrameParams tp{};
        tp.enabled = true;
        tp.reset = true;
        require(gpu.run(raw.data(), curGuideTex, outR16Tex, w, h, shift, aspect, &tp),
                "temporal warmup run() failed");
        tp.reset = false;
        require(gpu.run(raw.data(), curGuideTex, outR16Tex, w, h, shift, aspect, &tp),
                "temporal warmup run() #2 failed");
        require(gpu.tempHasHistory, "temporal history expected before disocclusion propagation");

        const int savedTempSlot = gpu.tempSlot;
        const int savedRawSlot = gpu.rawSlot;
        const size_t stateBytes = size_t(w) * size_t(h) * 4 * sizeof(float);
        const auto snapT0 = readSsbo(gpu.bTempState[0], stateBytes);
        const auto snapT1 = readSsbo(gpu.bTempState[1], stateBytes);
        const auto snapPersist = readSsbo(gpu.bTempPersist, size_t(w) * h * sizeof(float));

        require(gpu.propagateDepth(prevDepthTex, outDepthTex, curGuideTex, prevGuideTex,
                                   fwdTex, revTex, w, h, shift, aspect, true),
                "trailing-disocclusion propagateDepth failed");
        std::vector<float> surf;
        require(gpu.readback(surf, w, h), "trailing-disocclusion readback failed");
        checkLipschitz(surf, w, h, dx, dy, "disocclusion SSBO");

        std::vector<float> texRgba = readTexRgba(outDepthTex, w, h);
        std::vector<float> texDepth(size_t(w) * h);
        for (size_t i = 0; i < texDepth.size(); ++i) texDepth[i] = texRgba[i * 4];
        checkLipschitz(texDepth, w, h, dx, dy, "disocclusion RGBA16F texture", 0.0012f);

        const double recMean = meanRect(surf, w, revealL, revealR, 40, h - 40);
        float recMax = 0.f;
        for (int y = 40; y < h - 40; ++y)
            for (int x = revealL + 1; x < revealR - 1; ++x)
                recMax = std::max(recMax, surf[size_t(y) * w + x]);
        std::printf("[INFO] trailing disocclusion recovered mean=%.4f interiorMax=%.4f (stale fg=0.72, bg=0.35)\n",
                    recMean, recMax);
        require(recMean > 0.31 && recMean < 0.42, "revealed strip did not recover background depth ~0.35");
        require(recMax < 0.50, "revealed strip still retains stale foreground depth peaks");

        require(gpu.tempSlot == savedTempSlot && gpu.tempHasHistory
                && gpu.rawSlot == savedRawSlot,
                "disocclusion propagateDepth mutated temporal scalar state");
        require(readSsbo(gpu.bTempState[0], stateBytes) == snapT0
                && readSsbo(gpu.bTempState[1], stateBytes) == snapT1
                && readSsbo(gpu.bTempPersist, size_t(w) * h * sizeof(float)) == snapPersist,
                "disocclusion propagateDepth mutated temporal history SSBOs");
    }

    glDeleteTextures(1, &prevDepthTex);
    glDeleteTextures(1, &outDepthTex);
    glDeleteTextures(1, &outR16Tex);
    glDeleteTextures(1, &curGuideTex);
    glDeleteTextures(1, &prevGuideTex);
    glDeleteTextures(1, &fwdTex);
    glDeleteTextures(1, &revTex);
    std::printf("[PASS] GPU trailing-edge disocclusion recovery test\n");
}

float interiorVariance(const std::vector<float>& s, const std::vector<uint8_t>& mask) {
    double sum = 0.0, sq = 0.0;
    int n = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!mask[i]) continue;
        sum += s[i];
        sq += double(s[i]) * double(s[i]);
        ++n;
    }
    const double mean = sum / std::max(1, n);
    return float(sq / std::max(1, n) - mean * mean);
}

// Round to binary16 and widen back to float without relying on a compiler
// half type or the host rounding mode. Subnormals share the 2^-24 spacing.
float toHalfFloat(float value) {
    if (!std::isfinite(value) || value == 0.f) return value;
    const float magnitude = std::fabs(value);
    if (magnitude >= 65520.f)
        return std::copysign(std::numeric_limits<float>::infinity(), value);
    int exponent;
    std::frexp(magnitude, &exponent);
    const int step = std::max(-24, exponent - 11);
    const float scaled = std::ldexp(magnitude, -step);
    int units = int(scaled);
    const float fraction = scaled - units;
    if (fraction > .5f || (fraction == .5f && (units & 1))) ++units;
    return std::copysign(std::ldexp(float(units), step), value);
}

void testGpuPresetParity() {
    setupEgl();

    const int w = 518, h = 294;
    const float shift = 0.021f, aspect = 16.f / 9.f;
    const size_t nPix = size_t(w) * size_t(h);

    std::vector<float> raw(nPix, 0.20f);
    std::vector<uint8_t> rgba(nPix * 4, 255), faceMask(nPix, 0);
    std::mt19937 rng(20261225);
    std::normal_distribution<float> noise(0.f, 0.004f);
    auto setPx = [&](int x, int y, int r, int g, int b) {
        const size_t i = (size_t(y) * w + size_t(x)) * 4;
        rgba[i] = uint8_t(r); rgba[i + 1] = uint8_t(g); rgba[i + 2] = uint8_t(b); rgba[i + 3] = 255;
    };
    const float cx = 250.f, cy = 148.f, rx = 96.f, ry = 106.f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            // Background cliff: far plain at 0.16, nearer rock shelf at 0.44 with a sharp step.
            float d = 0.16f + 0.015f * std::sin(float(x) * 0.05f) * std::cos(float(y) * 0.04f);
            int r = 42, g = 70, b = 120;
            if (x > 430 && y > 70) { d = 0.44f; r = 96; g = 110; b = 78; }
            if (x < 48 && y > 180) { d = 0.38f; r = 80; g = 62; b = 52; }

            const float nx = (x - cx) / rx, ny = (y - cy) / ry;
            const float rn2 = nx * nx + ny * ny;
            if (rn2 <= 1.f) {
                // Cel-shaded face with multi-scale interior bulges/texture.
                d = 0.80f + 0.030f * std::cos((x - (cx - 12.f)) / 26.f) * std::cos((y - cy) / 24.f)
                    + 0.014f * std::sin(float(x) * 0.21f + float(y) * 0.17f) + noise(rng);
                r = 250; g = 222; b = 198;
                if (rn2 <= 0.55f * 0.55f) faceMask[i] = 1;
            }
            raw[i] = std::clamp(d, 0.f, 1.f);
            setPx(x, y, r, g, b);
        }
    }
    // Sharp cel shadow boundary cutting across the face, plus a narrow nose/limb ridge.
    for (int y = 58; y < 242; ++y) {
        const int xs = int(std::lround(272.0 + 0.12 * (y - 150.0)));
        for (int x = xs; x < w; ++x) {
            const float nx = (float(x) - cx) / rx, ny = (float(y) - cy) / ry;
            if (nx * nx + ny * ny <= 1.f) setPx(x, y, 214, 152, 146);
        }
    }
    for (int y = 118; y < 186; ++y) {
        for (int x = 238; x < 254; ++x) {
            raw[size_t(y) * w + x] = 0.90f + 0.01f * std::sin(float(y) * 0.4f);
            setPx(x, y, 255, 236, 214);
        }
    }

    Disparity cpuStdDefault, cpuStdExplicit, cpuAnime;
    const float* pStd0 = cpuStdDefault.prepare(raw.data(), w, h, shift, aspect, 1.f, rgba.data());
    const std::vector<float> cpuStdDef(pStd0, pStd0 + nPix);
    const float* pStd1 = cpuStdExplicit.prepare(raw.data(), w, h, shift, aspect, 1.f, rgba.data(),
                                                DisparityPreset::standard());
    const std::vector<float> cpuStd(pStd1, pStd1 + nPix);
    const float* pAni = cpuAnime.prepare(raw.data(), w, h, shift, aspect, 1.f, rgba.data(),
                                         DisparityPreset::anime());
    const std::vector<float> cpuAni(pAni, pAni + nPix);

    GLuint guideTex = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data(), GL_NEAREST);
    std::vector<float> outZero(nPix, 0.f);
    GLuint outTex = makeTex(w, h, GL_R32F, GL_RED, GL_FLOAT, outZero.data(), GL_NEAREST);

    auto runGpu = [&](const DisparityPreset* preset) {
        DisparityGpu gpu;
        require(gpu.init(), "DisparityGpu init failed (preset parity)");
        const bool ok = preset
            ? gpu.run(raw.data(), guideTex, outTex, w, h, shift, aspect, nullptr, 0, 0, false, *preset)
            : gpu.run(raw.data(), guideTex, outTex, w, h, shift, aspect, nullptr);
        require(ok, "DisparityGpu::run failed (preset parity)");
        std::vector<float> out;
        require(gpu.readback(out, w, h), "readback failed (preset parity)");
        return out;
    };

    const DisparityPreset stdPreset = DisparityPreset::standard();
    const DisparityPreset aniPreset = DisparityPreset::anime();
    const std::vector<float> gpuDefault = runGpu(nullptr);
    const std::vector<float> gpuStd = runGpu(&stdPreset);
    const std::vector<float> gpuAni = runGpu(&aniPreset);

    float defVsExplicit = 0.f, maxStd = 0.f, maxAni = 0.f;
    for (size_t i = 0; i < nPix; ++i) {
        defVsExplicit = std::max(defVsExplicit, std::fabs(gpuDefault[i] - gpuStd[i]));
        maxStd = std::max(maxStd, std::fabs(gpuStd[i] - cpuStd[i]));
        maxAni = std::max(maxAni, std::fabs(gpuAni[i] - cpuAni[i]));
    }
    const float varStd = interiorVariance(gpuStd, faceMask);
    const float varAni = interiorVariance(gpuAni, faceMask);
    std::printf("[INFO] Preset parity: standard default-vs-explicit=%.9g, std maxErr=%.9g, anime maxErr=%.9g; "
                "GPU face interior variance std=%.9g anime=%.9g\n",
                defVsExplicit, maxStd, maxAni, varStd, varAni);

    require(defVsExplicit < 1e-6f, "Standard default-arg GPU output must be identical to explicit standard()");
    require(maxStd < 5e-4f, "Standard CPU-vs-GPU maxErr=" + std::to_string(maxStd));
    require(maxAni < 5e-4f, "Anime CPU-vs-GPU maxErr=" + std::to_string(maxAni));
    require(varAni < 0.80f * varStd,
            "Anime GPU output should noticeably reduce interior face-bulge variance vs Standard");

    auto checkRgba = [&](const char* name, const DisparityPreset& preset, const std::vector<float>& cpu) {
        const std::string label = std::string(name) + " RGBA16F";
        DisparityGpu gpu;
        require(gpu.init() && gpu.hasImgStore, label + " image store unavailable");
        const GLuint tex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, nullptr, GL_NEAREST);
        require(gpu.run(raw.data(), guideTex, tex, w, h, shift, aspect, nullptr, 0, 0, true, preset),
                label + " disparity dispatch failed");
        std::vector<float> out;
        require(gpu.readback(out, w, h), label + " readback failed");
        const auto texRgba = readTexRgba(tex, w, h);
        glDeleteTextures(1, &tex);

        float maxCpuErr = 0.f, maxPackErr = 0.f;
        for (size_t i = 0; i < nPix; ++i) {
            const float cpuErr = std::fabs(out[i] - cpu[i]);
            const float packed = texRgba[i * 4], expected = toHalfFloat(out[i]);
            const float packErr = std::fabs(packed - out[i]);
            const float g = texRgba[i * 4 + 1], b = texRgba[i * 4 + 2];
            if (!std::isfinite(cpuErr) || !std::isfinite(packErr) || texRgba[i * 4 + 3] != 2.f ||
                !std::isfinite(g) || g < 0.f || g > 1.f || !std::isfinite(b) || b < 0.f || b > 1.f)
                throw std::runtime_error(label + " invalid camera pixel " + std::to_string(i));
            if (packed != expected)
                throw std::runtime_error(label + " packed R at " + std::to_string(i) + " expected " +
                                         std::to_string(expected) + ", got " + std::to_string(packed));
            maxCpuErr = std::max(maxCpuErr, cpuErr);
            maxPackErr = std::max(maxPackErr, packErr);
        }
        std::printf("[INFO] %s max CPU error %.9g, max packed R error %.9g\n",
                    label.c_str(), maxCpuErr, maxPackErr);
        require(maxCpuErr < 5e-4f, label + " CPU-vs-GPU maxErr=" + std::to_string(maxCpuErr));
        const float dx = std::min(Disparity::kLipDx, Disparity::kLipDxShift * shift) / (shift * w);
        const float halfLimit = std::min(.5f, .068f / shift);
        for (int x : {0, 1, 20, 470, 517}) {
            const size_t i = 4 * (240 * w + x);
            const float v = x < 48 ? .38f : .44f;
            const float c = v - .5f;
            const float r = std::clamp(v + preset.sCurveGain * c * (.25f - c*c), 0.f, 1.f);
            const float depth = std::clamp(.5f + .5f * preset.depthScale * std::pow(r, 1.08f),
                                           .5f - halfLimit, .5f + halfLimit);
            const float bounded = std::min(depth, .5f + dx * std::min(x, w - 1 - x));
            const float g = texRgba[i + 1], b = texRgba[i + 2];
            const auto where = label + " at (" + std::to_string(x) + ",240)";
            require(std::abs(b - depth) <= .0005f, where + " wrong physical B");
            require(std::abs(g - bounded) <= .0005f, where + " wrong bounded G");
            if (x == 0 || x == w - 1)
                require(g == .5f && b - g > .10f, where + " missing edge separation");
        }
    };
    checkRgba("Standard", stdPreset, cpuStd);
    checkRgba("Anime", aniPreset, cpuAni);

    // The S-curve lifts this band above 0.60. Both paths must measure its
    // coverage before that curve, otherwise the fallback pops out abruptly.
    std::fill(raw.begin(),raw.end(),.596f);
    const auto nearThreshold=runGpu(&stdPreset);
    const auto* reference=cpuStdExplicit.prepare(raw.data(),w,h,shift,aspect,1.f,rgba.data());
    const auto center=(h/2)*w+w/2;
    require(std::abs(nearThreshold[center]-reference[center])<5.e-4f,"foreground threshold mismatch");

    glDeleteTextures(1, &guideTex);
    glDeleteTextures(1, &outTex);
    std::printf("[PASS] GPU DisparityPreset parity tests (Standard + Anime)\n");
}

// The scalar path must suppress relief on a broad edge. Applying that
// suppression to the camera guide as well moved the R55 limb silhouette.
// Exercise both outputs without relying on a private movie or scratch SSBOs.
void testCameraRelief() {
    constexpr int w = 64, h = 32;
    DisparityGpu gpu;
    std::vector<float> depth(w*h);
    std::vector<uint8_t> rgba(w*h*4, 255);
    const GLuint tex = makeTex(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, nullptr, GL_NEAREST);
    auto run = [&](GLuint guide, DisparityPreset preset) {
        require(gpu.run(depth.data(), guide, tex, w, h, .023f, float(w)/h, nullptr, 0, 0, true, preset),
                "camera relief dispatch");
        return readTexRgba(tex, w, h);
    };

    // R55 positive control. The step remains unambiguous even on two
    // sloping surfaces. A second flatness penalty used to blur it away.
    const auto standard = DisparityPreset::standard();
    const GLuint plain = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data(), GL_NEAREST);
    for (bool mirror : {false, true}) for (float slope : {.01f, .02f, .03f}) {
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            const int u = (mirror ? w-1-x : x) - w/2;
            depth[y*w+x] = (u < 0 ? .16f : .74f) + slope*std::clamp(u, -5, 5);
        }
        const auto camera = run(plain, standard);
        for (int x = w/2-2; x < w/2+2; ++x) {
            const int i = (h/2)*w + x;
            const float d = depth[i], c = d-.5f;
            const float point = Disparity::remap(d + standard.sCurveGain*c*(.25f-c*c));
            require(std::abs(camera[4*i+2] - point) <= .0005f, "B blurred a step between sloping surfaces");
        }
    }
    glDeleteTextures(1, &plain);
    std::puts("[PASS] Physical step on sloping surfaces, both orientations");

    for (bool horizontal : {false, true}) {
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            const int i = y*w + x;
            const int distance = horizontal ? x - w/2 : y - h/2;
            depth[i] = std::clamp(.55f + .105f*distance, .10f, .90f);
            std::fill_n(&rgba[4*i], 3, uint8_t(depth[i]*255));
        }
        const GLuint guide = makeTex(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data(), GL_NEAREST);
        auto preset = standard;
        const auto active = run(guide, preset);
        preset.reliefGain = 0.f;
        const auto neutral = run(guide, preset);
        for (int side : {-1, 1}) {
            const int offset = side < 0 ? (horizontal ? -1 : -w) : 0;
            const int i = 4*(w*(h/2) + w/2 + offset);
            require(std::abs(active[i] - neutral[i]) <= .0005f, "R amplified a wide edge halo");
            const float delta = side * (active[i+2] - neutral[i+2]);
            require(delta > .001f && delta < .006f, "B lost or exaggerated camera relief");
        }
        glDeleteTextures(1, &guide);
    }
    glDeleteTextures(1, &tex);
    std::puts("[PASS] Wide ramp halo suppression and independent camera relief in both axes");
}

}  // namespace

int main() {
    try {
        testCadence();
        testGpuPropagation();
        testGpuTrailingDisocclusion();
        testGpuPresetParity();
        testCameraRelief();
        if (gContext != EGL_NO_CONTEXT) {
            eglMakeCurrent(gDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(gDisplay, gContext);
        }
        if (gDisplay != EGL_NO_DISPLAY) eglTerminate(gDisplay);
        std::printf("ALL DepthCadenceTest PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
