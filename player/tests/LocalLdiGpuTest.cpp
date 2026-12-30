// Standalone Mesa EGL + GLES 3.1 end-to-end verification of the Source-Space Local
// Two-Layer LDI pipeline (disparity_gpu.h uLdiCtrl/uBgFilled/uFgClean/uBandRange +
// video.h stereo2d Fragment Shader).
#include "../native/disparity_gpu.h"
#include "../native/projected_layers.h"
#include "../native/overlay_mask.h"
#include "../native/vod_lookahead_ring.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

const char* kVsSrc = R"glsl(#version 300 es
out highp vec2 uv;
void main(){
    uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
)glsl";

#ifndef __ANDROID__ // common.h already provides require on Android.
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
#endif

void checkGl(const char* where) {
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "GL error 0x%x at %s", unsigned(err), where);
        throw std::runtime_error(buf);
    }
}

std::string loadFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string extractShader(const std::string& text, const std::string& name) {
    const std::string begin = name + "=program(R\"glsl(";
    const std::string end = ")glsl\"";
    size_t b = text.find(begin);
    require(b != std::string::npos, "Missing shader marker for " + name);
    b += begin.size();
    size_t e = text.find(end, b);
    require(e != std::string::npos, "Missing shader end marker for " + name);
    return pilivr::projectedShader(text.substr(b, e - b));
}

GLuint buildProgram(const std::string& fsSrc) {
    auto compile = [](GLenum type, const std::string& src) {
        GLuint sh = glCreateShader(type);
        const char* p = src.c_str();
        glShaderSource(sh, 1, &p, nullptr);
        glCompileShader(sh);
        GLint ok = 0;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096]{};
            glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
            glDeleteShader(sh);
            throw std::runtime_error(std::string("Shader compile failed: ") + log);
        }
        return sh;
    };
    GLuint v = compile(GL_VERTEX_SHADER, kVsSrc);
    GLuint f = compile(GL_FRAGMENT_SHADER, fsSrc);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096]{};
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        glDeleteProgram(prog);
        throw std::runtime_error(std::string("Program link failed: ") + log);
    }
    return prog;
}

void initEgl() {
    EGLDisplay dpy = EGL_NO_DISPLAY;
    auto getPlatformDisplay = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYPROC>(
        eglGetProcAddress("eglGetPlatformDisplay"));
    if (getPlatformDisplay) {
        dpy = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    }
    if (dpy == EGL_NO_DISPLAY) dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    require(dpy != EGL_NO_DISPLAY, "eglGetDisplay failed");
    EGLint major = 0, minor = 0;
    require(eglInitialize(dpy, &major, &minor) == EGL_TRUE, "eglInitialize failed");
    require(eglBindAPI(EGL_OPENGL_ES_API) == EGL_TRUE, "eglBindAPI failed");
    EGLint cfgAttrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE,
                         EGL_OPENGL_ES3_BIT_KHR, EGL_NONE};
    EGLConfig cfg = nullptr;
    EGLint count = 0;
    require(eglChooseConfig(dpy, cfgAttrs, &cfg, 1, &count) == EGL_TRUE && count == 1,
            "eglChooseConfig failed");
    EGLint ctxAttrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttrs);
    require(ctx != EGL_NO_CONTEXT, "eglCreateContext failed");
    require(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) == EGL_TRUE,
            "eglMakeCurrent failed");
    GLint glesMaj = 0, glesMin = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &glesMaj);
    glGetIntegerv(GL_MINOR_VERSION, &glesMin);
    require(glesMaj > 3 || (glesMaj == 3 && glesMin >= 1), "GLES 3.1 required");
    std::printf("GL_RENDERER=%s GL_VERSION=%s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
}

GLuint makeStorageTex(int w, int h, GLenum internalFmt, GLenum filter = GL_LINEAR) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexStorage2D(GL_TEXTURE_2D, 1, internalFmt, w, h);
    checkGl("glTexStorage2D");
    return tex;
}

void uploadRgba8(GLuint tex, int w, int h, const std::vector<uint8_t>& rgba) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    checkGl("uploadRgba8");
}

void uploadR8(GLuint tex, int w, int h, const std::vector<uint8_t>& r8) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_BYTE, r8.data());
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    checkGl("uploadR8");
}

void uploadRgba16f(GLuint tex, int w, int h, const std::vector<float>& rgba) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, rgba.data());
    checkGl("uploadRgba16f");
}

std::vector<float> readPoolB(const DisparityGpu& gpu) {
    GLuint tex = gpu.tBgPoolGeom[gpu.bgPoolSlot ^ 1]; // pool slot read as "prev" by the last dispatch
    const int w = gpu.colorAllocW, h = gpu.colorAllocH;
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "readPoolB fbo");
    std::vector<float> rgba(size_t(w) * size_t(h) * 4, 0.f);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_FLOAT, rgba.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    checkGl("readPoolB");
    std::vector<float> out(size_t(w) * size_t(h) * 2, 0.f);
    for (int i = 0; i < w * h; ++i) {
        out[size_t(i) * 2 + 0] = rgba[size_t(i) * 4 + 1]; // G = age
        out[size_t(i) * 2 + 1] = rgba[size_t(i) * 4 + 2]; // B = photoVar
    }
    return out;
}

std::vector<uint8_t> readTexRgba8(GLuint tex, int w, int h) {
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "readTexRgba8 fbo");
    std::vector<uint8_t> out(size_t(w) * size_t(h) * 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    checkGl("readTexRgba8");
    return out;
}

std::vector<float> readTexRgba16f(GLuint tex, int w, int h) {
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "readTexRgba16f fbo");
    std::vector<float> out(size_t(w) * size_t(h) * 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_FLOAT, out.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    checkGl("readTexRgba16f");
    return out;
}

struct Stereo2dRunner {
    GLuint prog = 0, vao = 0, fbo = 0, outTex = 0;
    int outW = 0, outH = 0;
    GLint uMovie, uDepth, uBandRange, uBgFilled, uFgClean, uLdiEnabled;
    GLint uOffset, uConv, uSbs, uEye, uRect, uEyeOrigin, uInvMovie, uEdgeMode, uFade, uHp;

    Stereo2dRunner(const std::string& fsSrc, int w, int h) : outW(w), outH(h) {
        prog = buildProgram(fsSrc);
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "edgeRef"), 6);
        glGenVertexArrays(1, &vao);
        outTex = makeStorageTex(w, h, GL_RGBA8, GL_LINEAR);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, outTex, 0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "Stereo2d fbo");
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        auto loc = [&](const char* n) { return glGetUniformLocation(prog, n); };
        uMovie = loc("movie");
        uDepth = loc("depthMap");
        uBandRange = loc("uBandRange");
        uBgFilled = loc("uBgFilled");
        uFgClean = loc("uFgClean");
        uLdiEnabled = loc("uLdiEnabled");
        uOffset = loc("offset");
        uConv = loc("convBase");
        uSbs = loc("sbs");
        uEye = loc("eye");
        uRect = loc("sourceRect");
        uEyeOrigin = loc("eyeOrigin");
        uInvMovie = loc("invMovieSize");
        uEdgeMode = loc("edgeMode");
        uFade = loc("fadeStrength");
        uHp = loc("headParallax");
        require(uBandRange >= 0 && uBgFilled >= 0 && uFgClean >= 0 && uLdiEnabled >= 0,
                "Missing LDI uniforms in stereo2d shader");
    }

    ~Stereo2dRunner() {
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &outTex);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(prog);
    }

    // Returns top-down RGB (y=0 is top of video, matching movie texture coordinates!).
    std::vector<uint8_t> renderEye(GLuint movieTex, int movieW, int movieH,
                                   GLuint depthTex, int eye, float offset, float convBase,
                                   bool ldiOn, GLuint rangeTex, GLuint bgTex, GLuint fgTex,
                                   bool bindLdiEvenWhenOff = false) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, outW, outH);
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);
        glBindVertexArray(vao);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, movieTex);
        glUniform1i(uMovie, 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, depthTex);
        glUniform1i(uDepth, 1);

        if (ldiOn || bindLdiEvenWhenOff) {
            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D, rangeTex);
            glUniform1i(uBandRange, 2);
            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_2D, bgTex);
            glUniform1i(uBgFilled, 3);
            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_2D, fgTex);
            glUniform1i(uFgClean, 4);
        }
        glUniform1i(uLdiEnabled, ldiOn ? 1 : 0);
        glUniform1f(uOffset, offset);
        glUniform1f(uConv, convBase);
        glUniform1i(uSbs, 0);
        glUniform1i(uEye, eye);
        glUniform4f(uRect, 0.f, 0.f, 1.f, 1.f);
        glUniform2f(uEyeOrigin, 0.f, 0.f);
        glUniform2f(uInvMovie, 1.f / float(movieW), 1.f / float(movieH));
        glUniform1i(uEdgeMode, 0);
        glUniform1f(uFade, 0.f);
        glUniform2f(uHp, 0.f, 0.f);

        glDrawArrays(GL_TRIANGLES, 0, 3);
        checkGl("stereo2d draw");

        std::vector<uint8_t> raw(size_t(outW) * size_t(outH) * 4);
        glReadPixels(0, 0, outW, outH, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        checkGl("stereo2d read");

        // stereo2d uses y = 1.0 - uv.y, so GL row (outH - 1 - r) corresponds to video row r!
        std::vector<uint8_t> topDown(size_t(outW) * size_t(outH) * 3);
        for (int r = 0; r < outH; ++r) {
            const int glRow = outH - 1 - r;
            const uint8_t* src = &raw[size_t(glRow) * size_t(outW) * 4];
            uint8_t* dst = &topDown[size_t(r) * size_t(outW) * 3];
            for (int c = 0; c < outW; ++c) {
                dst[c * 3 + 0] = src[c * 4 + 0];
                dst[c * 3 + 1] = src[c * 4 + 1];
                dst[c * 3 + 2] = src[c * 4 + 2];
            }
        }
        return topDown;
    }
};

// High-frequency textured background (distinctive colorful vertical stripes + subtle checker)
// so background stretching/dragging vs crisp un-dragged projection is unmistakably measurable.
void bgColorAt(float u, float v, uint8_t out[3]) {
    const float sx = std::sin(u * 62.83185f);
    const float cx = std::cos(u * 40.84070f + v * 12.56637f);
    const float sy = std::sin(v * 31.41592f);
    out[0] = uint8_t(std::clamp(int(std::lround(115.f + 70.f * sx + 20.f * sy)), 25, 235));
    out[1] = uint8_t(std::clamp(int(std::lround(125.f + 65.f * cx)), 25, 235));
    out[2] = uint8_t(std::clamp(int(std::lround(140.f - 65.f * sx + 25.f * sy)), 25, 235));
}

void buildSynthScene(int w, int h, float fgX0, float fgX1, float fgY0, float fgY1,
                     std::vector<uint8_t>& rgba, std::vector<float>& depth,
                     bool solidBg = false, const uint8_t solidRgb[3] = nullptr) {
    rgba.resize(size_t(w) * size_t(h) * 4);
    depth.resize(size_t(w) * size_t(h));
    for (int y = 0; y < h; ++y) {
        const float v = (float(y) + 0.5f) / float(h);
        for (int x = 0; x < w; ++x) {
            const float u = (float(x) + 0.5f) / float(w);
            const bool inFg = (u >= fgX0 && u <= fgX1 && v >= fgY0 && v <= fgY1);
            uint8_t rgb[3];
            if (inFg) {
                // Distinct warm foreground object
                rgb[0] = uint8_t(std::clamp(int(215 + 15 * std::sin(u * 40.f)), 180, 240));
                rgb[1] = uint8_t(std::clamp(int(95 + 15 * std::cos(v * 30.f)), 70, 125));
                rgb[2] = 65;
                depth[size_t(y) * size_t(w) + size_t(x)] = 0.88f;
            } else {
                if (solidBg && solidRgb) {
                    rgb[0] = solidRgb[0]; rgb[1] = solidRgb[1]; rgb[2] = solidRgb[2];
                } else {
                    bgColorAt(u, v, rgb);
                }
                depth[size_t(y) * size_t(w) + size_t(x)] = 0.14f;
            }
            uint8_t* p = &rgba[(size_t(y) * size_t(w) + size_t(x)) * 4];
            p[0] = rgb[0]; p[1] = rgb[1]; p[2] = rgb[2]; p[3] = 255;
        }
    }
}

void writePpm(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out), "Failed to open " + path);
    out << "P6\n" << w << " " << h << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

void runRealDump(const std::string& clipDir, int targetFrame, const std::string& outDir,
                 Stereo2dRunner& runner, DisparityGpu& gpu) {
    constexpr int DW = 518, DH = 294;
    constexpr int CW = 960, CH = 540;
    constexpr int MW = 1920, MH = 1080;
    const float shift = 0.024f;
    const float convBase = 0.15f;

    GLuint guideTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint movieTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
    GLuint depthBaseTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint depthLdiTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint bgTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
    GLuint fgTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
    GLuint rangeTex = makeStorageTex(DW, DH, GL_RGBA8, GL_NEAREST);

    pilivr::TemporalDepthStabilizer stab(DW, DH, pilivr::TemporalDepthConfig::forViTW8A8());
    std::vector<uint8_t> smallRgb(size_t(DW) * size_t(DH) * 3);
    std::vector<uint8_t> smallRgba(size_t(DW) * size_t(DH) * 4);
    std::vector<uint8_t> fullRgba(size_t(MW) * size_t(MH) * 4);
    std::vector<float> rawDepth(size_t(DW) * size_t(DH));
    std::vector<float> normDepth(size_t(DW) * size_t(DH));

    gpu.resetTemporal();
    for (int f = 0; f <= targetFrame; ++f) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s/%05d.raw", clipDir.c_str(), f);
        std::ifstream fRgb(buf, std::ios::binary);
        require(bool(fRgb), std::string("Missing ") + buf);
        fRgb.read(reinterpret_cast<char*>(smallRgb.data()), std::streamsize(smallRgb.size()));

        std::snprintf(buf, sizeof(buf), "%s/qnn/Result_%d/depth_map.raw", clipDir.c_str(), f);
        std::ifstream fDep(buf, std::ios::binary);
        require(bool(fDep), std::string("Missing ") + buf);
        fDep.read(reinterpret_cast<char*>(rawDepth.data()), std::streamsize(rawDepth.size() * sizeof(float)));

        for (size_t i = 0; i < size_t(DW) * size_t(DH); ++i) {
            smallRgba[i * 4 + 0] = smallRgb[i * 3 + 0];
            smallRgba[i * 4 + 1] = smallRgb[i * 3 + 1];
            smallRgba[i * 4 + 2] = smallRgb[i * 3 + 2];
            smallRgba[i * 4 + 3] = 255;
        }
        // Percentile normalize raw E4 depth [p3, p97] -> [0, 1]
        std::vector<float> sorted = rawDepth;
        std::sort(sorted.begin(), sorted.end());
        float lo = sorted[size_t(sorted.size() * 0.03)];
        float hi = sorted[size_t(sorted.size() * 0.97)];
        float inv = 1.f / std::max(hi - lo, 1e-5f);
        for (size_t i = 0; i < rawDepth.size(); ++i) {
            normDepth[i] = std::clamp((rawDepth[i] - lo) * inv, 0.f, 1.f);
        }
        auto tp = stab.estimateParamsRGBA(normDepth.data(), smallRgba.data(), f == 0, 0, 0, DW, DH);
        uploadRgba8(guideTex, DW, DH, smallRgba);

        // Upsample smallRgba -> movieTex (1920x1080 bilinear) for 960x540 LDI + stereo2d rendering
        for (int y = 0; y < MH; ++y) {
            float sy = std::clamp((float(y) + 0.5f) * float(DH) / float(MH) - 0.5f, 0.f, float(DH - 1));
            int y0 = int(sy), y1 = std::min(y0 + 1, DH - 1);
            float fy = sy - float(y0);
            for (int x = 0; x < MW; ++x) {
                float sx = std::clamp((float(x) + 0.5f) * float(DW) / float(MW) - 0.5f, 0.f, float(DW - 1));
                int x0 = int(sx), x1 = std::min(x0 + 1, DW - 1);
                float fx = sx - float(x0);
                uint8_t* dst = &fullRgba[(size_t(y) * size_t(MW) + size_t(x)) * 4];
                for (int c = 0; c < 3; ++c) {
                    float a = smallRgba[(y0 * DW + x0) * 4 + c] * (1.f - fx) + smallRgba[(y0 * DW + x1) * 4 + c] * fx;
                    float b = smallRgba[(y1 * DW + x0) * 4 + c] * (1.f - fx) + smallRgba[(y1 * DW + x1) * 4 + c] * fx;
                    dst[c] = uint8_t(std::clamp(int(std::lround(a * (1.f - fy) + b * fy)), 0, 255));
                }
                dst[3] = 255;
            }
        }
        uploadRgba8(movieTex, MW, MH, fullRgba);

        if (f == targetFrame) {
            require(gpu.run(normDepth.data(), guideTex, depthBaseTex, DW, DH, shift, 16.f / 9.f,
                            &tp, 0, 0, true, DisparityPreset::standard(), false), "base run failed");
        }
        require(gpu.run(normDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        &tp, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex,
                        nullptr, movieTex, CW, CH),
                "ldi run failed");
    }

    LdiStats st{};
    gpu.readLdiStats(st);
    std::printf("REAL_LDI_STATS tiles=%u/%u (%.1f%%) band=%u fb=%u occ=%u l1a=%u l1b=%u l2=%u aff=%u\n",
                st.activeTiles, st.totalTiles, 100.0 * st.activeTiles / std::max(1u, st.totalTiles),
                st.activeBandPx, st.conflictFallbackPx, st.occPx, st.l1aHits, st.l1bHits, st.l2Hits, st.bgAffineTier);

    require(gpu.buildLdiBandRange(rangeTex, fgTex, DW, DH, shift, convBase, 0.f), "buildLdiBandRange real");

    auto rangeData = readTexRgba8(rangeTex, DW, DH);
    int activeL = 0, maxSpanL = 0;
    double sumSpanL = 0.0;
    for (int i = 0; i < DW * DH; ++i) {
        int rMin = rangeData[i * 4 + 0], rMax = rangeData[i * 4 + 1];
        if (rMin > 0) {
            ++activeL;
            int sp = rMax - rMin;
            maxSpanL = std::max(maxSpanL, sp);
            sumSpanL += sp;
        }
    }

    auto baseL = runner.renderEye(movieTex, MW, MH, depthLdiTex, 0, shift, convBase, false, rangeTex, bgTex, fgTex);
    auto ldiL  = runner.renderEye(movieTex, MW, MH, depthLdiTex, 0, shift, convBase, true,  rangeTex, bgTex, fgTex);
    auto baseR = runner.renderEye(movieTex, MW, MH, depthLdiTex, 1, shift, convBase, false, rangeTex, bgTex, fgTex);
    auto ldiR  = runner.renderEye(movieTex, MW, MH, depthLdiTex, 1, shift, convBase, true,  rangeTex, bgTex, fgTex);

    // Check OOB bit-exactness on real clip (matches stereo2d's 2-row bracket union)!
    int oobTotal = 0, oobExact = 0;
    for (int y = 0; y < runner.outH; ++y) {
        float py = (float(y) + 0.5f) / float(runner.outH);
        float fyFull = std::clamp(py * float(DH) - 0.5f, 0.f, float(DH) - 1.001f);
        int dy0 = int(std::floor(fyFull));
        int dy1 = std::min(dy0 + 1, DH - 1);
        for (int x = 0; x < runner.outW; ++x) {
            int dx = std::clamp(int((float(x) + 0.5f) * float(DW) / float(runner.outW)), 0, DW - 1);
            if (rangeData[(dy0 * DW + dx) * 4 + 0] == 0 && rangeData[(dy1 * DW + dx) * 4 + 0] == 0) {
                ++oobTotal;
                size_t idx = (size_t(y) * size_t(runner.outW) + size_t(x)) * 3;
                if (baseL[idx] == ldiL[idx] && baseL[idx + 1] == ldiL[idx + 1] && baseL[idx + 2] == ldiL[idx + 2]) {
                    ++oobExact;
                }
            }
        }
    }
    std::printf("REAL_DUMP clip=%s frame=%d activeBand=%.1f%% meanSpan=%.2f maxSpan=%d oobExact=%d/%d\n",
                clipDir.c_str(), targetFrame, 100.0 * activeL / double(DW * DH),
                activeL > 0 ? sumSpanL / activeL : 0.0, maxSpanL, oobExact, oobTotal);
    require(oobExact == oobTotal, "Real clip OOB bit-exactness violated");

    writePpm(outDir + "/base_L.ppm", runner.outW, runner.outH, baseL);
    writePpm(outDir + "/ldi_L.ppm",  runner.outW, runner.outH, ldiL);
    writePpm(outDir + "/base_R.ppm", runner.outW, runner.outH, baseR);
    writePpm(outDir + "/ldi_R.ppm",  runner.outW, runner.outH, ldiR);

    glDeleteTextures(1, &guideTex);
    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthBaseTex);
    glDeleteTextures(1, &depthLdiTex);
    glDeleteTextures(1, &bgTex);
    glDeleteTextures(1, &fgTex);
    glDeleteTextures(1, &rangeTex);
}

} // namespace

int main(int argc, char** argv) {
    initEgl();

    std::string videoSrc = loadFile("player/native/video.h");
    if (videoSrc.empty()) videoSrc = loadFile("../native/video.h");
    require(!videoSrc.empty(), "Could not read player/native/video.h");
    const std::string stereo2dSrc = extractShader(videoSrc, "stereo2d");

    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore && gpu.hasLdi, "DisparityGpu LDI init failed");

    if (argc >= 5 && std::string(argv[1]) == "--dump-real") {
        Stereo2dRunner realRunner(stereo2dSrc, 960, 540);
        runRealDump(argv[2], std::atoi(argv[3]), argv[4], realRunner, gpu);
        return 0;
    }

    constexpr int DW = 518, DH = 294;
    constexpr int MW = 960, MH = 540;
    const float shift = 0.025f;
    const float convBase = 0.14f;

    Stereo2dRunner runner(stereo2dSrc, MW, MH);

    GLuint guideTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint movieTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
    GLuint depthBaseTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint depthLdiTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint bgTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint fgTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint rangeTex = makeStorageTex(DW, DH, GL_RGBA8, GL_NEAREST);
    GLuint overlayTex = makeStorageTex(DW, DH, GL_R8, GL_NEAREST);

    // -------------------------------------------------------------------------
    // [1] & [2] & [3]: Baseline bit-exactness, OOB 100% identity, pruned search
    //                  window, visible-BG MAE reduction, and zero black cracks.
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> smallRgba, fullRgba;
        std::vector<float> smallDepth, fullDepth;
        buildSynthScene(DW, DH, 0.36f, 0.64f, 0.15f, 0.85f, smallRgba, smallDepth);
        buildSynthScene(MW, MH, 0.36f, 0.64f, 0.15f, 0.85f, fullRgba, fullDepth);
        uploadRgba8(guideTex, DW, DH, smallRgba);
        uploadRgba8(movieTex, MW, MH, fullRgba);

        gpu.resetTemporal();
        require(gpu.run(smallDepth.data(), guideTex, depthBaseTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), false), "base run");

        // [1] uLdiEnabled=0 bit-exact identity (unbound vs bound LDI uniforms)
        auto baseUnboundL = runner.renderEye(movieTex, MW, MH, depthBaseTex, 0, shift, convBase,
                                             false, 0, 0, 0, false);
        auto baseBoundL   = runner.renderEye(movieTex, MW, MH, depthBaseTex, 0, shift, convBase,
                                             false, rangeTex, bgTex, fgTex, true);
        int maxOffDiff = 0;
        for (size_t i = 0; i < baseUnboundL.size(); ++i) {
            maxOffDiff = std::max(maxOffDiff, std::abs(int(baseUnboundL[i]) - int(baseBoundL[i])));
        }
        require(maxOffDiff == 0, "uLdiEnabled=0 bit-exact identity failed");
        std::printf("PASS [1] uLdiEnabled=0 bit-exact baseline identity (maxDiff=0)\n");

        // Run LDI compute pipeline + buildLdiBandRange
        gpu.resetTemporal();
        require(gpu.run(smallDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "ldi run");
        require(gpu.buildLdiBandRange(rangeTex, fgTex, DW, DH, shift, convBase, 0.f), "bandRange");

        // Verify d_base (R channel) in packed uLdiCtrl: LDI skips single-layer width-cap,
        // so it matches baseline on pure background and never undercuts baseline on foreground.
        auto ctrlData = readTexRgba16f(depthLdiTex, DW, DH);
        auto baseDData = readTexRgba16f(depthBaseTex, DW, DH);
        float maxBgDiff = 0.f, minCtrlMinusBase = 1e9f;
        int activeCtrl = 0, bgDiffX = -1, bgDiffY = -1;
        float bgDiffC = 0.f, bgDiffB = 0.f;
        for (int i = 0; i < DW * DH; ++i) {
            const int px = i % DW, py = i / DW;
            const float u = (float(px) + 0.5f) / float(DW);
            const float v = (float(py) + 0.5f) / float(DH);
            const float c = ctrlData[i * 4 + 0];
            const float b = baseDData[i * 4 + 0];
            require(std::isfinite(c) && c >= 0.f && c <= 1.f, "Non-finite or out-of-range uLdiCtrl.r");
            // Outside the foreground + Lipschitz skirt footprint, LDI d_base must match baseline exactly.
            if (u < 0.30f || u > 0.70f || v < 0.10f || v > 0.90f) {
                float d = std::abs(c - b);
                if (d > maxBgDiff) { maxBgDiff = d; bgDiffX = px; bgDiffY = py; bgDiffC = c; bgDiffB = b; }
            }
            minCtrlMinusBase = std::min(minCtrlMinusBase, c - b);
            if (ctrlData[i * 4 + 3] >= 0.03f) ++activeCtrl;
        }
        if (maxBgDiff >= 1e-3f) {
            std::printf("DEBUG [2] maxBgDiff=%.5f at (%d,%d) ctrl=%.5f base=%.5f minCtrlMinusBase=%.5f\n",
                        maxBgDiff, bgDiffX, bgDiffY, bgDiffC, bgDiffB, minCtrlMinusBase);
        }
        require(maxBgDiff < 1e-3f, "Packed uLdiCtrl.r diverged from baseline on pure background");
        require(minCtrlMinusBase >= -1e-3f, "Packed uLdiCtrl.r undercut single-layer baseline");
        require(activeCtrl > 2000 && activeCtrl < DW * DH / 3, "Unexpected uLdiCtrl active pixel count");

        // [2] Out-of-band 100.0% byte-for-byte identity & compact pruned search span
        auto rangeData = readTexRgba8(rangeTex, DW, DH);
        auto baseL = runner.renderEye(movieTex, MW, MH, depthLdiTex, 0, shift, convBase, false, rangeTex, bgTex, fgTex);
        auto ldiL  = runner.renderEye(movieTex, MW, MH, depthLdiTex, 0, shift, convBase, true,  rangeTex, bgTex, fgTex);
        auto baseR = runner.renderEye(movieTex, MW, MH, depthLdiTex, 1, shift, convBase, false, rangeTex, bgTex, fgTex);
        auto ldiR  = runner.renderEye(movieTex, MW, MH, depthLdiTex, 1, shift, convBase, true,  rangeTex, bgTex, fgTex);

        int activeRangeL = 0, maxSpanL = 0;
        double sumSpanL = 0.0;
        for (int i = 0; i < DW * DH; ++i) {
            int rMin = rangeData[i * 4 + 0], rMax = rangeData[i * 4 + 1];
            if (rMin > 0) {
                ++activeRangeL;
                int sp = rMax - rMin;
                maxSpanL = std::max(maxSpanL, sp);
                sumSpanL += sp;
            }
        }
        require(activeRangeL > 2000 && activeRangeL < DW * DH / 3, "uBandRange not sparse");
        require(maxSpanL <= 24, "uBandRange pruned search span too wide");

        int oobCount = 0, oobDiff = 0;
        for (int eye = 0; eye < 2; ++eye) {
            const auto& bImg = (eye == 0) ? baseL : baseR;
            const auto& lImg = (eye == 0) ? ldiL : ldiR;
            for (int y = 0; y < MH; ++y) {
                float py = (float(y) + 0.5f) / float(MH);
                float fyFull = std::clamp(py * float(DH) - 0.5f, 0.f, float(DH) - 1.001f);
                int dy0 = int(std::floor(fyFull));
                int dy1 = std::min(dy0 + 1, DH - 1);
                for (int x = 0; x < MW; ++x) {
                    int dx = std::clamp(int((float(x) + 0.5f) * float(DW) / float(MW)), 0, DW - 1);
                    int ch = (eye == 0) ? 0 : 2;
                    if (rangeData[(dy0 * DW + dx) * 4 + ch] == 0 && rangeData[(dy1 * DW + dx) * 4 + ch] == 0) {
                        ++oobCount;
                        size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                        if (bImg[idx] != lImg[idx] || bImg[idx + 1] != lImg[idx + 1] || bImg[idx + 2] != lImg[idx + 2]) {
                            ++oobDiff;
                        }
                    }
                }
            }
        }
        require(oobCount > MW * MH && oobDiff == 0, "Out-of-band bit-exactness failed");
        std::printf("PASS [2] OOB 100.0%% byte-exact (%d/%d), band=%.1f%%, meanSpan=%.2f maxSpan=%d, bgErr=%.1e\n",
                    oobCount - oobDiff, oobCount, 100.0 * activeRangeL / double(DW * DH),
                    sumSpanL / std::max(1, activeRangeL), maxSpanL, maxBgDiff);

        // [3] Analytical visible-background MAE near right cliff (in left eye, FG shifts right
        //     over visible BG -> single-layer Lipschitz drags BG, while LDI keeps un-dragged BG!)
        // Compute true background depth after remap: r = 0.14 -> d_bg ≈ 0.5 + 0.5*pow(0.14, 1.30) ≈ 0.5388
        // Check actual d_bg from ctrlData in pure BG region (x=50, y=DH/2).
        const float dBgTrue = baseDData[(DH / 2 * DW + 50) * 4 + 0];
        const float dFgTrue = baseDData[(DH / 2 * DW + DW / 2) * 4 + 0];
        const float bgDisp = comfortableDisparityOffset(dBgTrue - 0.5f - convBase, shift);
        const float fgDisp = comfortableDisparityOffset(dFgTrue - 0.5f - convBase, shift);
        // Left eye: s = -shift, x_eye = u - s * disp = u + shift * disp.
        // Right FG edge u=0.64 projects to xFgR = 0.64 + shift * fgDisp.
        // Visible BG just outside right FG edge is x_eye in [xFgR + 0.004, xFgR + 0.022].
        // Its analytical source uBg = x_eye - shift * bgDisp!
        const float xFgR = 0.64f + shift * fgDisp;
        double baseMaeSum = 0.0, ldiMaeSum = 0.0;
        int visCnt = 0;
        for (int y = MH * 25 / 100; y < MH * 75 / 100; ++y) {
            const float v = (float(y) + 0.5f) / float(MH);
            int x0 = int(std::ceil((xFgR + 0.004f) * MW));
            int x1 = int(std::floor((xFgR + 0.022f) * MW));
            for (int x = x0; x <= x1; ++x) {
                const float xEye = (float(x) + 0.5f) / float(MW);
                const float uBg = std::clamp(xEye - shift * bgDisp, 0.f, 1.f);
                uint8_t gt[3];
                bgColorAt(uBg, v, gt);
                size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                double eBase = (std::abs(int(baseL[idx]) - int(gt[0])) +
                                std::abs(int(baseL[idx + 1]) - int(gt[1])) +
                                std::abs(int(baseL[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                double eLdi  = (std::abs(int(ldiL[idx]) - int(gt[0])) +
                                std::abs(int(ldiL[idx + 1]) - int(gt[1])) +
                                std::abs(int(ldiL[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                baseMaeSum += eBase;
                ldiMaeSum += eLdi;
                ++visCnt;
            }
        }
        const double baseMae = baseMaeSum / std::max(1, visCnt);
        const double ldiMae = ldiMaeSum / std::max(1, visCnt);
        const double pctDrop = 100.0 * (baseMae - ldiMae) / std::max(baseMae, 1e-6);

        // Also check disocclusion gap (left cliff in left eye: x_eye in [0.36 + shift*bgDisp, 0.36 + shift*fgDisp])
        // for ZERO black/crack pixels!
        const float xDisLo = 0.36f + shift * bgDisp;
        const float xDisHi = 0.36f + shift * fgDisp;
        int minDisRgbSum = 999999;
        int disCnt = 0;
        for (int y = MH * 25 / 100; y < MH * 75 / 100; ++y) {
            int x0 = int(std::ceil(xDisLo * MW));
            int x1 = int(std::floor(xDisHi * MW));
            for (int x = x0; x <= x1; ++x) {
                size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                int sRgb = int(ldiL[idx]) + int(ldiL[idx + 1]) + int(ldiL[idx + 2]);
                minDisRgbSum = std::min(minDisRgbSum, sRgb);
                ++disCnt;
            }
        }
        std::printf("PASS [3] Visible-BG MAE: base=%.4f -> LDI=%.4f (-%.1f%%), disoccMinRgbSum=%d (n=%d)\n",
                    baseMae, ldiMae, pctDrop, minDisRgbSum, disCnt);
        require(ldiMae < baseMae && (pctDrop >= 35.0 || (pctDrop >= 20.0 && ldiMae < 0.0020)),
                "LDI did not significantly reduce visible-BG drag MAE");
        require(disCnt > 200 && minDisRgbSum >= 120, "Black/crack artifact detected in disocclusion gap");
    }

    // -------------------------------------------------------------------------
    // [4] Causal L1b real-pixel pool recovery + dynamic flashing-BG rejection
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> f0Rgba, f1Rgba;
        std::vector<float> f0Depth, f1Depth;
        // Frame 0: FG at [0.25, 0.43], so x in [0.43, 0.48] is VISIBLE striped BG!
        buildSynthScene(DW, DH, 0.25f, 0.43f, 0.15f, 0.85f, f0Rgba, f0Depth);
        // Frame 1: FG moves right to [0.28, 0.46], occluding x in [0.43, 0.46] right inside the FG rim!
        buildSynthScene(DW, DH, 0.28f, 0.46f, 0.15f, 0.85f, f1Rgba, f1Depth);

        gpu.resetTemporal();
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "pool f0");
        uploadRgba8(guideTex, DW, DH, f1Rgba);
        require(gpu.run(f1Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "pool f1");

        auto bgFilled = readTexRgba8(bgTex, DW, DH);
        // Check newly occluded strip x in [0.435*DW, 0.455*DW], y in [0.3*DH, 0.7*DH]:
        // Causal L1b pool must recover true Frame-0 striped BG!
        double poolMae = 0.0;
        int poolCnt = 0;
        for (int y = DH * 30 / 100; y < DH * 70 / 100; ++y) {
            for (int x = int(0.435f * DW); x <= int(0.455f * DW); ++x) {
                size_t idx = (size_t(y) * size_t(DW) + size_t(x)) * 4;
                if (bgFilled[idx + 3] > 200) {
                    double err = (std::abs(int(bgFilled[idx + 0]) - int(f0Rgba[idx + 0])) +
                                  std::abs(int(bgFilled[idx + 1]) - int(f0Rgba[idx + 1])) +
                                  std::abs(int(bgFilled[idx + 2]) - int(f0Rgba[idx + 2]))) / (3.0 * 255.0);
                    poolMae += err;
                    ++poolCnt;
                }
            }
        }
        poolMae /= std::max(1, poolCnt);
        require(poolCnt > 200 && poolMae < 0.03, "Causal L1b pool failed to recover true Frame-0 BG");

        // Dynamic flashing-background guard:
        // Frame 0: dark green BG (30, 150, 30); Frame 1: flashes bright magenta (220, 35, 220)!
        // Frame 2: FG moves slightly over a region -> dynamic guard MUST NOT borrow stale Frame-0 green!
        const uint8_t greenRgb[3] = {30, 150, 30};
        const uint8_t magRgb[3]   = {220, 35, 220};
        std::vector<uint8_t> d0Rgba, d1Rgba, d2Rgba;
        std::vector<float> d0Depth, d1Depth, d2Depth;
        buildSynthScene(DW, DH, 0.25f, 0.43f, 0.15f, 0.85f, d0Rgba, d0Depth, true, greenRgb);
        buildSynthScene(DW, DH, 0.25f, 0.43f, 0.15f, 0.85f, d1Rgba, d1Depth, true, magRgb);
        buildSynthScene(DW, DH, 0.28f, 0.46f, 0.15f, 0.85f, d2Rgba, d2Depth, true, magRgb);

        gpu.resetTemporal();
        uploadRgba8(guideTex, DW, DH, d0Rgba);
        require(gpu.run(d0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "dyn f0");
        uploadRgba8(guideTex, DW, DH, d1Rgba);
        require(gpu.run(d1Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "dyn f1");
        uploadRgba8(guideTex, DW, DH, d2Rgba);
        require(gpu.run(d2Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "dyn f2");

        auto dynBg = readTexRgba8(bgTex, DW, DH);
        double magErr = 0.0, staleGreenErr = 0.0;
        int dynCnt = 0;
        for (int y = DH * 30 / 100; y < DH * 70 / 100; ++y) {
            for (int x = int(0.435f * DW); x <= int(0.455f * DW); ++x) {
                size_t idx = (size_t(y) * size_t(DW) + size_t(x)) * 4;
                if (dynBg[idx + 3] > 200) {
                    magErr += (std::abs(int(dynBg[idx]) - 220) + std::abs(int(dynBg[idx + 1]) - 35) +
                               std::abs(int(dynBg[idx + 2]) - 220)) / (3.0 * 255.0);
                    staleGreenErr += (std::abs(int(dynBg[idx]) - 30) + std::abs(int(dynBg[idx + 1]) - 150) +
                                      std::abs(int(dynBg[idx + 2]) - 30)) / (3.0 * 255.0);
                    ++dynCnt;
                }
            }
        }
        magErr /= std::max(1, dynCnt);
        staleGreenErr /= std::max(1, dynCnt);
        require(dynCnt > 200 && magErr < 0.08 && staleGreenErr > 0.35,
                "Dynamic-BG guard failed to reject stale flashing background");
        std::printf("PASS [4] Causal L1b pool MAE=%.4f (n=%d), dynamic-BG guard magErr=%.4f vs staleErr=%.4f\n",
                    poolMae, poolCnt, magErr, staleGreenErr);
    }

    // -------------------------------------------------------------------------
    // [5] Source-space 3-layer crossing conflict -> symmetric paired fallback
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> cRgba(size_t(DW) * size_t(DH) * 4, 128);
        std::vector<float> cDepth(size_t(DW) * size_t(DH), 0.10f);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                float d = 0.10f;
                uint8_t r = 50, g = 90, b = 160;
                if (x >= 250 && x < 260) { // Intermediate mid-layer plateau (10 cols wide)
                    d = 0.52f; r = 70; g = 180; b = 80;
                } else if (x >= 260 && x < 340) { // Near foreground layer
                    d = 0.92f; r = 210; g = 80; b = 60;
                }
                cDepth[size_t(y) * size_t(DW) + size_t(x)] = d;
                uint8_t* p = &cRgba[(size_t(y) * size_t(DW) + size_t(x)) * 4];
                p[0] = r; p[1] = g; p[2] = b; p[3] = 255;
            }
        }
        gpu.resetTemporal();
        uploadRgba8(guideTex, DW, DH, cRgba);
        require(gpu.run(cDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "conflict run");
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);
        // Check mid-layer crossing band (x=254..256): conflict gate MUST force band_conf == 0.0!
        float maxConfMid = 0.f;
        for (int y = DH / 4; y < DH * 3 / 4; ++y) {
            for (int x = 254; x <= 256; ++x) {
                maxConfMid = std::max(maxConfMid, ctrl[(size_t(y) * size_t(DW) + size_t(x)) * 4 + 3]);
            }
        }
        // Meanwhile the clean single cliff at x=340 MUST still activate LDI!
        float maxConfClean = 0.f;
        for (int y = DH / 4; y < DH * 3 / 4; ++y) {
            maxConfClean = std::max(maxConfClean, ctrl[(size_t(y) * size_t(DW) + 340) * 4 + 3]);
        }
        require(maxConfMid == 0.f, "3-layer crossing conflict did not force symmetric band_conf=0");
        require(maxConfClean > 0.5f, "Clean cliff failed to activate LDI in conflict test");
        std::printf("PASS [5] Source-space 3-layer conflict fallback: midConf=%.3f, cleanCliffConf=%.3f\n",
                    maxConfMid, maxConfClean);
    }

    // -------------------------------------------------------------------------
    // [6] uOverlayMask isolation -> band_conf == 0.0 on masked HUD/caption pixels
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> smallRgba;
        std::vector<float> smallDepth;
        buildSynthScene(DW, DH, 0.36f, 0.64f, 0.15f, 0.85f, smallRgba, smallDepth);
        std::vector<uint8_t> ovMask(size_t(DW) * size_t(DH), 0);
        // Place HUD/caption overlay directly across the left depth cliff (x=170..210, y=100..180)
        for (int y = 100; y < 180; ++y) {
            for (int x = 170; x < 210; ++x) {
                ovMask[size_t(y) * size_t(DW) + size_t(x)] = 255;
            }
        }
        gpu.resetTemporal();
        uploadRgba8(guideTex, DW, DH, smallRgba);
        uploadR8(overlayTex, DW, DH, ovMask);
        require(gpu.run(smallDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, overlayTex, bgTex, fgTex),
                "overlay run");
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);
        float maxConfMasked = 0.f;
        for (int y = 100; y < 180; ++y) {
            for (int x = 170; x < 210; ++x) {
                maxConfMasked = std::max(maxConfMasked, ctrl[(size_t(y) * size_t(DW) + size_t(x)) * 4 + 3]);
            }
        }
        // Unmasked section of the same cliff (y=60..80) must still activate!
        float maxConfUnmasked = 0.f;
        for (int y = 60; y < 80; ++y) {
            maxConfUnmasked = std::max(maxConfUnmasked, ctrl[(size_t(y) * size_t(DW) + int(0.36f * DW)) * 4 + 3]);
        }
        require(maxConfMasked == 0.f, "uOverlayMask pixels were not isolated from LDI band");
        require(maxConfUnmasked > 0.5f, "Unmasked cliff pixels lost LDI activation");
        std::printf("PASS [6] uOverlayMask strict isolation: maskedConf=%.3f, unmaskedConf=%.3f\n",
                    maxConfMasked, maxConfUnmasked);
    }

    // -------------------------------------------------------------------------
    // [7] QCOM bidirectional flow-aligned L1b pool: aged pool entries (age > 4)
    //     recover true panned BG under +2 px/frame pan; corrupt FB flow rejected.
    // -------------------------------------------------------------------------
    {
        const float dx518 = 2.0f; // +2 px/frame scene pan in 518-space
        const float rv960 = -dx518 * (960.0f / float(DW));
        const float fv960 = +dx518 * (960.0f / float(DW));
        const int fgL = 200, fgR = 340;
        const int yTop = DH * 15 / 100, yBot = DH * 85 / 100;

        auto panBgRgb = [](float wx, float y) -> std::array<float, 3> {
            float r = 128.f + 70.f * std::sin(wx * 0.23f) + 25.f * std::cos(y * 0.11f);
            float g = 128.f + 65.f * std::sin(wx * 0.37f + 1.2f) + 20.f * std::cos(wx * 0.13f + y * 0.07f);
            float b = 128.f + 70.f * std::cos(wx * 0.29f + 0.5f) + 20.f * std::sin(wx * 0.53f);
            return {std::clamp(r, 0.f, 255.f), std::clamp(g, 0.f, 255.f), std::clamp(b, 0.f, 255.f)};
        };
        auto buildPanFrame = [&](int t, std::vector<uint8_t>& rgba, std::vector<float>& dep) {
            rgba.assign(size_t(DW) * size_t(DH) * 4, 255);
            dep.assign(size_t(DW) * size_t(DH), 0.14f);
            for (int y = 0; y < DH; ++y) {
                for (int x = 0; x < DW; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    bool fg = (x >= fgL && x <= fgR && y >= yTop && y <= yBot);
                    if (fg) {
                        rgba[i * 4 + 0] = 218; rgba[i * 4 + 1] = 92; rgba[i * 4 + 2] = 58;
                        dep[i] = 0.88f;
                    } else {
                        auto c = panBgRgb(float(x) - float(t) * dx518, float(y));
                        rgba[i * 4 + 0] = uint8_t(std::lround(c[0]));
                        rgba[i * 4 + 1] = uint8_t(std::lround(c[1]));
                        rgba[i * 4 + 2] = uint8_t(std::lround(c[2]));
                    }
                }
            }
        };
        auto makeFlowData = [](float fx, float fy) {
            std::vector<float> v(size_t(120) * 67 * 4, 0.f);
            for (int i = 0; i < 120 * 67; ++i) { v[i * 4 + 0] = fx; v[i * 4 + 1] = fy; v[i * 4 + 3] = 1.f; }
            return v;
        };
        GLuint revFlowTex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        GLuint fwdFlowTex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        GLuint fwdBadTex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        auto revData = makeFlowData(rv960, 0.f);
        auto fwdData = makeFlowData(fv960, 0.f);
        auto fwdBadData = makeFlowData(rv960, 0.f); // FB-inconsistent: fv == rv -> rv + fv = 2*rv
        uploadRgba16f(revFlowTex, 120, 67, revData);
        uploadRgba16f(fwdFlowTex, 120, 67, fwdData);
        uploadRgba16f(fwdBadTex, 120, 67, fwdBadData);

        std::vector<uint8_t> rgba;
        std::vector<float> dep;

        // Clean FB-consistent flow run across 9 frames (0..8).
        gpu.resetTemporal();
        for (int t = 0; t <= 8; ++t) {
            buildPanFrame(t, rgba, dep);
            uploadRgba8(guideTex, DW, DH, rgba);
            require(gpu.run(dep.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                            nullptr, fwdFlowTex, revFlowTex, true, DisparityPreset::standard(),
                            true, 0, bgTex, fgTex), "test7 clean run");
        }
        auto cleanBg = readTexRgba8(bgTex, DW, DH);
        auto cleanCtrl = readTexRgba16f(depthLdiTex, DW, DH);
        auto prevPoolB = readPoolB(gpu);

        double cleanMae = 0.0, ageSum = 0.0;
        int cleanCnt = 0, agedCnt = 0;
        for (int y = yTop + 20; y < yBot - 20; ++y) {
            for (int x = fgL + 9; x <= fgL + 11; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                if (cleanCtrl[i * 4 + 3] < 0.03f || cleanBg[i * 4 + 3] < 100) continue;
                auto gt = panBgRgb(float(x) - 8.f * dx518, float(y));
                double err = (std::abs(int(cleanBg[i * 4 + 0]) - int(std::lround(gt[0]))) +
                              std::abs(int(cleanBg[i * 4 + 1]) - int(std::lround(gt[1]))) +
                              std::abs(int(cleanBg[i * 4 + 2]) - int(std::lround(gt[2])))) / (3.0 * 255.0);
                cleanMae += err;
                ++cleanCnt;
                // L1b samples prevPool at flow-warped pCoord = x + rv*(W/960) = x - 2 px.
                int wx = std::clamp(x - 2, 0, DW - 1);
                float poolAge = prevPoolB[(size_t(y) * size_t(DW) + size_t(wx)) * 2 + 0];
                ageSum += poolAge;
                if (poolAge > 4.0f && poolAge < 50.0f) ++agedCnt;
            }
        }
        cleanMae /= std::max(1, cleanCnt);
        double meanAge = ageSum / std::max(1, cleanCnt);

        // Corrupt FB-inconsistent flow run: flowOk must be false -> L1b disabled -> L2 fallback.
        gpu.resetTemporal();
        for (int t = 0; t <= 8; ++t) {
            buildPanFrame(t, rgba, dep);
            uploadRgba8(guideTex, DW, DH, rgba);
            require(gpu.run(dep.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                            nullptr, fwdBadTex, revFlowTex, true, DisparityPreset::standard(),
                            true, 0, bgTex, fgTex), "test7 corrupt flow run");
        }
        auto badBg = readTexRgba8(bgTex, DW, DH);
        auto badCtrl = readTexRgba16f(depthLdiTex, DW, DH);
        double badMae = 0.0;
        int badCnt = 0;
        for (int y = yTop + 20; y < yBot - 20; ++y) {
            for (int x = fgL + 9; x <= fgL + 11; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                if (badCtrl[i * 4 + 3] < 0.03f || badBg[i * 4 + 3] < 100) continue;
                auto gt = panBgRgb(float(x) - 8.f * dx518, float(y));
                badMae += (std::abs(int(badBg[i * 4 + 0]) - int(std::lround(gt[0]))) +
                           std::abs(int(badBg[i * 4 + 1]) - int(std::lround(gt[1]))) +
                           std::abs(int(badBg[i * 4 + 2]) - int(std::lround(gt[2])))) / (3.0 * 255.0);
                ++badCnt;
            }
        }
        badMae /= std::max(1, badCnt);
        std::printf("INFO [7] cleanMAE=%.4f (n=%d, meanPoolAge=%.2f agedFrac=%.2f), badFB-MAE=%.4f (n=%d)\n",
                    cleanMae, cleanCnt, meanAge, double(agedCnt) / std::max(1, cleanCnt), badMae, badCnt);
        require(cleanCnt > 100 && cleanMae < 0.04, "L1b flow-aligned pool failed MAE < 0.04");
        require(meanAge > 4.0 && double(agedCnt) / std::max(1, cleanCnt) > 0.5,
                "L1b pool entries were not aged > 4 frames");
        require(badCnt > 100 && badMae > 0.08 && badMae > 3.0 * cleanMae,
                "Corrupt FB-inconsistent flow was not rejected");
        std::printf("PASS [7] QCOM flow-aligned L1b: aged-pool MAE=%.4f (meanAge=%.2f > 4), corrupt FB MAE=%.4f (rejected)\n",
                    cleanMae, meanAge, badMae);
        glDeleteTextures(1, &revFlowTex);
        glDeleteTextures(1, &fwdFlowTex);
        glDeleteTextures(1, &fwdBadTex);
    }

    // -------------------------------------------------------------------------
    // [8] VOD L1a future lookahead recovery of a Frame-0 hidden stripe (zero L1b
    //     history) + dynamic-BG photometric guard rejecting future BG flash.
    // -------------------------------------------------------------------------
    {
        const int stripeX0 = 190, stripeX1 = 214;
        const int fgX0 = 188, fgX1 = 278, fgY0 = 30, fgY1 = DH - 30;
        const int stepX = 20; // future FG shifts right by 20 px per future frame
        auto stripeRgb = [](int x, int y, uint8_t out[3]) {
            (void)x;
            out[0] = 232;
            out[1] = uint8_t(std::clamp(int(60.f + 25.f * std::sin(float(y) * 0.08f)), 0, 255));
            out[2] = 210;
        };
        const uint8_t cVis[3] = {36, 64, 168};
        auto buildFuture = [&](int j, bool flash, std::vector<uint8_t>& rgba, std::vector<float>& dep) {
            rgba.assign(size_t(DW) * size_t(DH) * 4, 255);
            dep.assign(size_t(DW) * size_t(DH), 0.14f);
            const int fL = fgX0 + stepX * (j + 1), fR = fgX1 + stepX * (j + 1);
            for (int y = 0; y < DH; ++y) {
                for (int x = 0; x < DW; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    uint8_t rgb[3];
                    if (x >= fL && x <= fR && y >= fgY0 && y <= fgY1) {
                        rgb[0] = 215; rgb[1] = 95; rgb[2] = 65;
                        dep[i] = 0.88f;
                    } else if (flash) {
                        rgb[0] = 235; rgb[1] = 225; rgb[2] = 40; // strong global BG flash (>0.18 change)
                    } else if (x >= stripeX0 && x <= stripeX1) {
                        stripeRgb(x, y, rgb);
                    } else {
                        rgb[0] = cVis[0]; rgb[1] = cVis[1]; rgb[2] = cVis[2];
                    }
                    rgba[i * 4 + 0] = rgb[0]; rgba[i * 4 + 1] = rgb[1]; rgba[i * 4 + 2] = rgb[2];
                }
            }
        };

        GLuint futGuideTex[3], futPreDepthTex[3];
        for (int j = 0; j < 3; ++j) {
            futGuideTex[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futPreDepthTex[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        }

        std::vector<uint8_t> f0Rgba;
        std::vector<float> f0Depth;
        // Frame 0: FG covers the entire colorful stripe [190..214] inside [188..278].
        f0Rgba.assign(size_t(DW) * size_t(DH) * 4, 255);
        f0Depth.assign(size_t(DW) * size_t(DH), 0.14f);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                uint8_t rgb[3];
                if (x >= fgX0 && x <= fgX1 && y >= fgY0 && y <= fgY1) {
                    rgb[0] = 215; rgb[1] = 95; rgb[2] = 65;
                    f0Depth[i] = 0.88f;
                } else if (x >= stripeX0 && x <= stripeX1) {
                    stripeRgb(x, y, rgb);
                } else {
                    rgb[0] = cVis[0]; rgb[1] = cVis[1]; rgb[2] = cVis[2];
                }
                f0Rgba[i * 4 + 0] = rgb[0]; f0Rgba[i * 4 + 1] = rgb[1]; f0Rgba[i * 4 + 2] = rgb[2];
            }
        }

        LdiLookaheadInputs look;
        look.count = 3;
        for (int j = 0; j < 3; ++j) {
            std::vector<uint8_t> fRgba;
            std::vector<float> fDep;
            buildFuture(j, false, fRgba, fDep);
            uploadRgba8(futGuideTex[j], DW, DH, fRgba);
            require(gpu.computePreDepth(fDep.data(), futGuideTex[j], futPreDepthTex[j],
                                        DW, DH, shift, 16.f / 9.f), "computePreDepth L1a future failed");
            look.guideTex[j] = futGuideTex[j];
            look.preDepthTex[j] = futPreDepthTex[j];
            look.fwdFlowTex[j] = 0; // static flow -> chain stays at (x, y)
        }

        // Baseline without lookahead: Frame 0 L1b has zero history -> L2 fill only.
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "test8 baseline run");
        auto baseBg = readTexRgba8(bgTex, DW, DH);
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);

        auto measureStripe = [&](const std::vector<uint8_t>& bgImg, const uint8_t* targetRgb, bool useGtStripe) {
            double mae = 0.0;
            int cnt = 0;
            for (int y = fgY0 + 25; y < fgY1 - 25; ++y) {
                for (int x = stripeX0 + 1; x <= stripeX0 + 6; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    if (ctrl[i * 4 + 3] < 0.03f || bgImg[i * 4 + 3] < 120) continue;
                    uint8_t gt[3];
                    if (useGtStripe) stripeRgb(x, y, gt);
                    else { gt[0] = targetRgb[0]; gt[1] = targetRgb[1]; gt[2] = targetRgb[2]; }
                    mae += (std::abs(int(bgImg[i * 4 + 0]) - int(gt[0])) +
                            std::abs(int(bgImg[i * 4 + 1]) - int(gt[1])) +
                            std::abs(int(bgImg[i * 4 + 2]) - int(gt[2]))) / (3.0 * 255.0);
                    ++cnt;
                }
            }
            return std::make_pair(mae / std::max(1, cnt), cnt);
        };
        auto baseStat = measureStripe(baseBg, nullptr, true);

        // Run Frame 0 WITH L1a lookahead (L1b still has zero history after resetTemporal).
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex, &look),
                "test8 L1a run");
        auto l1aBg = readTexRgba8(bgTex, DW, DH);
        ctrl = readTexRgba16f(depthLdiTex, DW, DH);
        auto l1aStat = measureStripe(l1aBg, nullptr, true);
        require(l1aStat.second > 60 && l1aStat.first < 0.03, "L1a failed to recover hidden Frame-0 stripe (MAE < 0.03)");
        require(baseStat.second > 60 && baseStat.first > 0.15, "Test8 baseline L2 unexpectedly matched hidden stripe");

        // Flashing dynamic BG in future guides: depth criteria unchanged, photometric guard must reject L1a.
        for (int j = 0; j < 3; ++j) {
            std::vector<uint8_t> fRgba;
            std::vector<float> fDep;
            buildFuture(j, true, fRgba, fDep);
            uploadRgba8(futGuideTex[j], DW, DH, fRgba);
        }
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex, &look),
                "test8 flash run");
        auto flashBg = readTexRgba8(bgTex, DW, DH);
        ctrl = readTexRgba16f(depthLdiTex, DW, DH);
        const uint8_t cFlash[3] = {235, 225, 40};
        auto flashToCurVis = measureStripe(flashBg, cVis, false);
        auto flashToFlashCol = measureStripe(flashBg, cFlash, false);
        require(flashToCurVis.second > 60 && flashToCurVis.first < 0.06 && flashToFlashCol.first > 0.35,
                "Dynamic-BG guard failed to reject flashed L1a color");

        std::printf("PASS [8] VOD L1a lookahead: stripe MAE=%.4f (vs L2-only %.4f), flash guard curVisMAE=%.4f vs flashMAE=%.4f\n",
                    l1aStat.first, baseStat.first, flashToCurVis.first, flashToFlashCol.first);
        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuideTex[j]);
            glDeleteTextures(1, &futPreDepthTex[j]);
        }
    }

    // -------------------------------------------------------------------------
    // [9] computePreDepth() stateless isolation: no change to temporal/
    //     LDI/pool state, bOutLast, or subsequent run() output.
    // -------------------------------------------------------------------------
    {
        DisparityGpu refGpu, testGpu;
        require(refGpu.init() && testGpu.init(), "test9 init failed");
        GLuint outA = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint outB = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint bgA = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
        GLuint bgB = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
        GLuint fgA = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
        GLuint fgB = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
        GLuint preOut = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        pilivr::TemporalDepthStabilizer stabA(DW, DH, pilivr::TemporalDepthConfig::forViTW8A8());
        std::vector<uint8_t> rgba, rgbaB;
        std::vector<float> dep, depB;

        for (int f = 0; f < 3; ++f) {
            buildSynthScene(DW, DH, 0.32f + 0.02f * f, 0.58f + 0.02f * f, 0.15f, 0.85f, rgba, dep);
            uploadRgba8(guideTex, DW, DH, rgba);
            auto tpA = stabA.estimateParamsRGBA(dep.data(), rgba.data(), f == 0, 0, 0, DW, DH);
            require(refGpu.run(dep.data(), guideTex, outA, DW, DH, shift, 16.f / 9.f,
                               &tpA, 0, 0, true, DisparityPreset::standard(), true, 0, bgA, fgA), "test9 ref warmup");
            require(testGpu.run(dep.data(), guideTex, outB, DW, DH, shift, 16.f / 9.f,
                                &tpA, 0, 0, true, DisparityPreset::standard(), true, 0, bgB, fgB), "test9 test warmup");
        }
        require(testGpu.tempHasHistory && testGpu.ldiHasHistory, "test9 expected warm temporal & LDI history");

        const bool sTempHas = testGpu.tempHasHistory;
        const int sTempSlot = testGpu.tempSlot;
        const bool sLdiHas = testGpu.ldiHasHistory;
        const int sLdiSlot = testGpu.ldiSlot;
        const int sPoolSlot = testGpu.bgPoolSlot;
        const GLuint sBOutLast = testGpu.bOutLast;
        std::vector<float> bOutBefore;
        require(testGpu.readback(bOutBefore, DW, DH), "test9 readback before");

        // Multiple stateless pre-depth computations (different frames and preset).
        for (int k = 0; k < 3; ++k) {
            buildSynthScene(DW, DH, 0.40f + 0.03f * k, 0.66f + 0.03f * k, 0.15f, 0.85f, rgbaB, depB);
            uploadRgba8(guideTex, DW, DH, rgbaB);
            require(testGpu.computePreDepth(depB.data(), guideTex, preOut, DW, DH, shift, 16.f / 9.f,
                                            k == 1 ? DisparityPreset::anime() : DisparityPreset::standard()),
                    "test9 computePreDepth failed");
        }
        auto preCheck = readTexRgba16f(preOut, DW, DH);
        double meanR = 0.0;
        for (int i = 0; i < DW * DH; ++i) meanR += preCheck[i * 4];
        meanR /= double(DW * DH);
        require(meanR > 0.45 && meanR < 0.65, "computePreDepth output looks invalid");

        std::vector<float> bOutAfter;
        require(testGpu.readback(bOutAfter, DW, DH), "test9 readback after");
        require(testGpu.tempHasHistory == sTempHas && testGpu.tempSlot == sTempSlot &&
                testGpu.ldiHasHistory == sLdiHas && testGpu.ldiSlot == sLdiSlot &&
                testGpu.bgPoolSlot == sPoolSlot && testGpu.bOutLast == sBOutLast,
                "computePreDepth mutated protected state members");
        require(bOutBefore == bOutAfter, "computePreDepth mutated bOutLast contents");

        // Next real run on both GPUs must produce identical outputs.
        buildSynthScene(DW, DH, 0.38f, 0.64f, 0.15f, 0.85f, rgba, dep);
        auto tpNext = stabA.estimateParamsRGBA(dep.data(), rgba.data(), false, 0, 0, DW, DH);
        uploadRgba8(guideTex, DW, DH, rgba);
        require(refGpu.run(dep.data(), guideTex, outA, DW, DH, shift, 16.f / 9.f,
                           &tpNext, 0, 0, true, DisparityPreset::standard(), true, 0, bgA, fgA), "test9 ref run");
        require(testGpu.run(dep.data(), guideTex, outB, DW, DH, shift, 16.f / 9.f,
                            &tpNext, 0, 0, true, DisparityPreset::standard(), true, 0, bgB, fgB), "test9 test run");
        auto dA = readTexRgba16f(outA, DW, DH), dB = readTexRgba16f(outB, DW, DH);
        auto bA = readTexRgba8(bgA, DW, DH), bB = readTexRgba8(bgB, DW, DH);
        float maxCtrlDiff = 0.f;
        for (size_t i = 0; i < dA.size(); ++i) maxCtrlDiff = std::max(maxCtrlDiff, std::abs(dA[i] - dB[i]));
        int maxBgByteDiff = 0;
        for (size_t i = 0; i < bA.size(); ++i) maxBgByteDiff = std::max(maxBgByteDiff, std::abs(int(bA[i]) - int(bB[i])));
        require(maxCtrlDiff < 1e-4f && maxBgByteDiff == 0,
                "computePreDepth altered subsequent run() output");
        std::printf("PASS [9] computePreDepth stateless isolation: state & bOutLast untouched, next run maxCtrlDiff=%.2e bgByteDiff=%d\n",
                    maxCtrlDiff, maxBgByteDiff);

        glDeleteTextures(1, &outA);
        glDeleteTextures(1, &outB);
        glDeleteTextures(1, &bgA);
        glDeleteTextures(1, &bgB);
        glDeleteTextures(1, &fgA);
        glDeleteTextures(1, &fgB);
        glDeleteTextures(1, &preOut);
    }

    // -------------------------------------------------------------------------
    // [10] Half-res 960x540 LDI color layers + sparse glDispatchComputeIndirect + telemetry
    // -------------------------------------------------------------------------
    {
        const int CW = 960, CH = 540;
        GLuint bgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
        GLuint fgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
        std::vector<uint8_t> smallRgba, fullRgba;
        std::vector<float> smallDepth, fullDepth;
        buildSynthScene(DW, DH, 0.36f, 0.64f, 0.15f, 0.85f, smallRgba, smallDepth);
        buildSynthScene(CW, CH, 0.36f, 0.64f, 0.15f, 0.85f, fullRgba, fullDepth);
        uploadRgba8(guideTex, DW, DH, smallRgba);
        uploadRgba8(movieTex, CW, CH, fullRgba);

        gpu.resetTemporal();
        require(gpu.run(smallDepth.data(), guideTex, depthBaseTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), false), "test10 base run");
        gpu.resetTemporal();
        require(gpu.run(smallDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgHalfTex, fgHalfTex, nullptr, movieTex, CW, CH), "test10 half-res LDI run");
        require(gpu.buildLdiBandRange(rangeTex, fgHalfTex, DW, DH, shift, convBase, 0.f), "test10 bandRange");

        LdiStats st{};
        require(gpu.readLdiStats(st), "test10 readLdiStats failed");
        const uint32_t expectedTiles = uint32_t(((CW + 31) / 32) * ((CH + 31) / 32));
        require(st.totalTiles == expectedTiles, "test10 totalTiles mismatch");
        require(st.activeTiles > 0 && st.activeTiles * 3 < st.totalTiles, "test10 activeTiles not sparse");
        require(st.activeBandPx > 0 && st.activeBandPx < uint32_t(DW * DH), "test10 activeBandPx invalid");

        auto rangeData = readTexRgba8(rangeTex, DW, DH);
        auto baseL = runner.renderEye(movieTex, CW, CH, depthLdiTex, 0, shift, convBase, false, rangeTex, bgHalfTex, fgHalfTex);
        auto ldiL  = runner.renderEye(movieTex, CW, CH, depthLdiTex, 0, shift, convBase, true,  rangeTex, bgHalfTex, fgHalfTex);
        auto baseR = runner.renderEye(movieTex, CW, CH, depthLdiTex, 1, shift, convBase, false, rangeTex, bgHalfTex, fgHalfTex);
        auto ldiR  = runner.renderEye(movieTex, CW, CH, depthLdiTex, 1, shift, convBase, true,  rangeTex, bgHalfTex, fgHalfTex);

        int oobCount = 0, oobDiff = 0;
        for (int eye = 0; eye < 2; ++eye) {
            const auto& bImg = (eye == 0) ? baseL : baseR;
            const auto& lImg = (eye == 0) ? ldiL : ldiR;
            for (int y = 0; y < CH; ++y) {
                float py = (float(y) + 0.5f) / float(CH);
                float fyFull = std::clamp(py * float(DH) - 0.5f, 0.f, float(DH) - 1.001f);
                int dy0 = int(std::floor(fyFull));
                int dy1 = std::min(dy0 + 1, DH - 1);
                for (int x = 0; x < CW; ++x) {
                    int dx = std::clamp(int((float(x) + 0.5f) * float(DW) / float(CW)), 0, DW - 1);
                    int ch = (eye == 0) ? 0 : 2;
                    if (rangeData[(dy0 * DW + dx) * 4 + ch] == 0 && rangeData[(dy1 * DW + dx) * 4 + ch] == 0) {
                        ++oobCount;
                        size_t idx = (size_t(y) * size_t(CW) + size_t(x)) * 3;
                        if (bImg[idx] != lImg[idx] || bImg[idx + 1] != lImg[idx + 1] || bImg[idx + 2] != lImg[idx + 2]) {
                            ++oobDiff;
                        }
                    }
                }
            }
        }
        require(oobCount > CW * CH && oobDiff == 0, "test10 OOB 100% byte-exactness failed");

        auto baseDData = readTexRgba16f(depthBaseTex, DW, DH);
        const float dBgTrue = baseDData[(DH / 2 * DW + 50) * 4 + 0];
        const float dFgTrue = baseDData[(DH / 2 * DW + DW / 2) * 4 + 0];
        const float bgDisp = comfortableDisparityOffset(dBgTrue - 0.5f - convBase, shift);
        const float fgDisp = comfortableDisparityOffset(dFgTrue - 0.5f - convBase, shift);
        const float xFgR = 0.64f + shift * fgDisp;
        double baseMaeSum = 0.0, ldiMaeSum = 0.0;
        int visCnt = 0;
        for (int y = CH * 25 / 100; y < CH * 75 / 100; ++y) {
            const float v = (float(y) + 0.5f) / float(CH);
            int x0 = int(std::ceil((xFgR + 0.002f) * CW));
            int x1 = int(std::floor((xFgR + 0.026f) * CW));
            for (int x = x0; x <= x1; ++x) {
                const float xEye = (float(x) + 0.5f) / float(CW);
                const float uBg = std::clamp(xEye - shift * bgDisp, 0.f, 1.f);
                uint8_t gt[3];
                bgColorAt(uBg, v, gt);
                size_t idx = (size_t(y) * size_t(CW) + size_t(x)) * 3;
                double eBase = (std::abs(int(baseL[idx]) - int(gt[0])) +
                                std::abs(int(baseL[idx + 1]) - int(gt[1])) +
                                std::abs(int(baseL[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                double eLdi  = (std::abs(int(ldiL[idx]) - int(gt[0])) +
                                std::abs(int(ldiL[idx + 1]) - int(gt[1])) +
                                std::abs(int(ldiL[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                baseMaeSum += eBase;
                ldiMaeSum += eLdi;
                ++visCnt;
            }
        }
        const double baseMae = baseMaeSum / std::max(1, visCnt);
        const double ldiMae = ldiMaeSum / std::max(1, visCnt);
        const double pctDrop = 100.0 * (baseMae - ldiMae) / std::max(baseMae, 1e-6);
        require(pctDrop >= 40.0, "test10 visible-BG MAE reduction < 40%");

        std::printf("PASS [10] Half-res 960x540 sparse LDI: activeTiles=%u/%u (%.1f%%), activeBandPx=%u, OOB 100%% (%d/%d), visBG MAE %.4f->%.4f (-%.1f%%), occ=%u l1b=%u l2=%u\n",
                    st.activeTiles, st.totalTiles, 100.0 * st.activeTiles / st.totalTiles,
                    st.activeBandPx, oobCount - oobDiff, oobCount, baseMae, ldiMae, pctDrop,
                    st.occPx, st.l1bHits, st.l2Hits);

        glDeleteTextures(1, &bgHalfTex);
        glDeleteTextures(1, &fgHalfTex);
    }

    // -------------------------------------------------------------------------
    // [11] BG-Locked Affine beats FG-Flow Pollution: static BG (flow=0) + FG walking
    //      RIGHT at +12 px/f occluding a stripe; Frame 1 uncovers stripe -> L1a recovers.
    // -------------------------------------------------------------------------
    {
        const int CW = 960, CH = 540;
        // Stripe defined in normalized UV so 518 depth & 960 color/future guides align exactly.
        const float stripeU0 = 192.f / 518.f, stripeU1 = 214.f / 518.f;
        const uint8_t cVis[3] = {36, 64, 168};
        auto stripeRgbUv = [](float u, float v, uint8_t out[3]) {
            (void)u;
            out[0] = 232;
            out[1] = uint8_t(std::clamp(int(60.f + 25.f * std::sin(v * 25.0f)), 0, 255));
            out[2] = 210;
        };
        // FG left/right edges in UV for step s (s=0 current frame, s=1..3 futures).
        auto fgBoxUv = [](int s, float& uL, float& uR, float& vT, float& vB) {
            const float shiftU = (55.f * float(s)) / 518.f;
            uL = 188.f / 518.f + shiftU;
            uR = 278.f / 518.f + shiftU;
            vT = 30.f / 294.f;
            vB = 264.f / 294.f;
        };
        auto buildFrame = [&](int s, int w, int h, std::vector<uint8_t>& rgba, std::vector<float>* dep) {
            rgba.resize(size_t(w) * size_t(h) * 4);
            if (dep) dep->assign(size_t(w) * size_t(h), 0.14f);
            float uL, uR, vT, vB;
            fgBoxUv(s, uL, uR, vT, vB);
            for (int y = 0; y < h; ++y) {
                float v = (float(y) + 0.5f) / float(h);
                for (int x = 0; x < w; ++x) {
                    float u = (float(x) + 0.5f) / float(w);
                    size_t i = size_t(y) * size_t(w) + size_t(x);
                    uint8_t rgb[3];
                    if (u >= uL && u <= uR && v >= vT && v <= vB) {
                        rgb[0] = 215; rgb[1] = 95; rgb[2] = 65;
                        if (dep) (*dep)[i] = 0.88f;
                    } else if (u >= stripeU0 && u <= stripeU1) {
                        stripeRgbUv(u, v, rgb);
                        if (dep) (*dep)[i] = 0.14f;
                    } else {
                        rgb[0] = cVis[0]; rgb[1] = cVis[1]; rgb[2] = cVis[2];
                        if (dep) (*dep)[i] = 0.14f;
                    }
                    rgba[i * 4 + 0] = rgb[0]; rgba[i * 4 + 1] = rgb[1]; rgba[i * 4 + 2] = rgb[2];
                    rgba[i * 4 + 3] = 255;
                }
            }
        };
        // QCOM 120x67 flow: FG blocks move +12 px/f (960-space), BG blocks 0.
        auto makeMixedFlow = [&](int s, bool forwardDir) {
            std::vector<float> v(size_t(120) * 67 * 4, 0.f);
            float uL, uR, vT, vB;
            fgBoxUv(s, uL, uR, vT, vB);
            for (int by = 0; by < 67; ++by) {
                float vN = (float(by) + 0.5f) / 67.f;
                for (int bx = 0; bx < 120; ++bx) {
                    float uN = (float(bx) + 0.5f) / 120.f;
                    if (uN >= uL && uN <= uR && vN >= vT && vN <= vB) {
                        v[(by * 120 + bx) * 4 + 0] = forwardDir ? 12.0f : -12.0f;
                        v[(by * 120 + bx) * 4 + 3] = 1.f;
                    } else {
                        v[(by * 120 + bx) * 4 + 3] = 1.f;
                    }
                }
            }
            return v;
        };

        GLuint curRevFlow = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        auto curRev = makeMixedFlow(0, false);
        uploadRgba16f(curRevFlow, 120, 67, curRev);

        GLuint futGuides[3], futDepths[3], futFwds[3];
        LdiLookaheadInputs look{};
        look.count = 3;
        for (int j = 0; j < 3; ++j) {
            futGuides[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futDepths[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
            futFwds[j] = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
            std::vector<uint8_t> fRgba;
            std::vector<float> fDep;
            buildFrame(j + 1, DW, DH, fRgba, &fDep);
            uploadRgba8(futGuides[j], DW, DH, fRgba);
            require(gpu.computePreDepth(fDep.data(), futGuides[j], futDepths[j], DW, DH, shift, 16.f / 9.f),
                    "test11 future computePreDepth");
            auto ff = makeMixedFlow(j + 1, true);
            uploadRgba16f(futFwds[j], 120, 67, ff);
            look.guideTex[j] = futGuides[j];
            look.preDepthTex[j] = futDepths[j];
            look.fwdFlowTex[j] = futFwds[j];
        }

        GLuint bgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
        GLuint fgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
        std::vector<uint8_t> f0Small, f0Color;
        std::vector<float> f0Depth, f0ColorDep;
        buildFrame(0, DW, DH, f0Small, &f0Depth);
        buildFrame(0, CW, CH, f0Color, &f0ColorDep);
        uploadRgba8(guideTex, DW, DH, f0Small);
        uploadRgba8(movieTex, CW, CH, f0Color);

        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, curRevFlow, true, DisparityPreset::standard(), true, 0,
                        bgHalfTex, fgHalfTex, &look, movieTex, CW, CH), "test11 half-res LDI run");
        checkGl("test11 run");

        LdiStats st{};
        require(gpu.readLdiStats(st), "test11 readLdiStats");
        auto bgImg = readTexRgba8(bgHalfTex, CW, CH);
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);

        double mae = 0.0;
        int cnt = 0;
        for (int y = int(CH * 0.25f); y < int(CH * 0.75f); ++y) {
            float v = (float(y) + 0.5f) / float(CH);
            int dv = std::clamp(int(v * DH), 0, DH - 1);
            for (int x = int((stripeU0 + 1.f / 518.f) * CW); x <= int((stripeU1 - 1.f / 518.f) * CW); ++x) {
                float u = (float(x) + 0.5f) / float(CW);
                int du = std::clamp(int(u * DW), 0, DW - 1);
                size_t i = size_t(y) * size_t(CW) + size_t(x);
                if (ctrl[(size_t(dv) * DW + du) * 4 + 3] < 0.03f || bgImg[i * 4 + 3] < 120) continue;
                uint8_t gt[3];
                stripeRgbUv(u, v, gt);
                mae += (std::abs(int(bgImg[i * 4 + 0]) - int(gt[0])) +
                        std::abs(int(bgImg[i * 4 + 1]) - int(gt[1])) +
                        std::abs(int(bgImg[i * 4 + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ++cnt;
            }
        }
        mae /= std::max(1, cnt);
        require(st.bgAffineTier == 0, "test11 pFitBgAffine failed to lock Identity under FG +12px pollution");
        require(st.l1aHits > 200, "test11 L1a hits not > 200");
        require(cnt > 200 && mae < 0.04, "test11 L1a stripe recovery MAE >= 0.04 at 960x540");
        std::printf("PASS [11] BG-locked affine vs FG +12px pollution: tier=%u l1aHits=%u l1bHits=%u l2Hits=%u stripeMAE=%.4f (n=%d)\n",
                    st.bgAffineTier, st.l1aHits, st.l1bHits, st.l2Hits, mae, cnt);

        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuides[j]);
            glDeleteTextures(1, &futDepths[j]);
            glDeleteTextures(1, &futFwds[j]);
        }
        glDeleteTextures(1, &curRevFlow);
        glDeleteTextures(1, &bgHalfTex);
        glDeleteTextures(1, &fgHalfTex);
    }

    // -------------------------------------------------------------------------
    // [12] Panning Camera (-4, +1) px/f + Walking FG (+8, 0): BG-locked affine locks
    //      onto BG pan (tier >= 1) and L1a/L1b recover panned occluded BG (MAE < 0.06).
    // -------------------------------------------------------------------------
    {
        const int CW = 960, CH = 540;
        // BG screen motion per frame in 960x536 px units: (-4, +1). FG motion: (+8, 0).
        const float panUx = -4.0f / 960.0f, panVy = 1.0f / 536.0f;
        const float fgStepU = 8.0f / 960.0f;
        const float fgHalfW = 0.11f; // half-width in UV (~105 px at 960)

        auto fgCenterU = [&](float tf) { return 0.40f + tf * fgStepU; };
        auto bgWorldRgb = [](float wu, float wv) -> std::array<float, 3> {
            float px = wu * 960.0f, py = wv * 536.0f;
            float r = 128.f + 70.f * std::sin(px * 0.23f) + 25.f * std::cos(py * 0.11f);
            float g = 128.f + 65.f * std::sin(px * 0.37f + 1.2f) + 20.f * std::cos(px * 0.13f + py * 0.07f);
            float b = 128.f + 70.f * std::cos(px * 0.29f + 0.5f) + 20.f * std::sin(px * 0.53f);
            return {std::clamp(r, 0.f, 255.f), std::clamp(g, 0.f, 255.f), std::clamp(b, 0.f, 255.f)};
        };
        auto buildScene = [&](float tf, int w, int h, std::vector<uint8_t>& rgba, std::vector<float>* dep) {
            rgba.assign(size_t(w) * size_t(h) * 4, 255);
            if (dep) dep->assign(size_t(w) * size_t(h), 0.14f);
            float fc = fgCenterU(tf);
            for (int y = 0; y < h; ++y) {
                float v = (float(y) + 0.5f) / float(h);
                for (int x = 0; x < w; ++x) {
                    float u = (float(x) + 0.5f) / float(w);
                    size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (u >= fc - fgHalfW && u <= fc + fgHalfW && v >= 0.12f && v <= 0.88f) {
                        rgba[i * 4 + 0] = 218; rgba[i * 4 + 1] = 92; rgba[i * 4 + 2] = 58;
                        if (dep) (*dep)[i] = 0.88f;
                    } else {
                        auto c = bgWorldRgb(u - tf * panUx, v - tf * panVy);
                        rgba[i * 4 + 0] = uint8_t(std::lround(c[0]));
                        rgba[i * 4 + 1] = uint8_t(std::lround(c[1]));
                        rgba[i * 4 + 2] = uint8_t(std::lround(c[2]));
                    }
                }
            }
        };
        // QCOM 120x67 flow textures for BG (-4,+1) forward / (+4,-1) reverse and FG (+8,0) forward.
        auto makeFlow = [&](float tf, bool forwardDir) {
            std::vector<float> v(size_t(120) * 67 * 4, 0.f);
            float fc = fgCenterU(tf + (forwardDir ? 0.5f : -0.5f));
            for (int by = 0; by < 67; ++by) {
                float vN = (float(by) + 0.5f) / 67.f;
                for (int bx = 0; bx < 120; ++bx) {
                    float uN = (float(bx) + 0.5f) / 120.f;
                    float fx = forwardDir ? -4.0f : 4.0f;
                    float fy = forwardDir ? 1.0f : -1.0f;
                    if (uN >= fc - fgHalfW && uN <= fc + fgHalfW && vN >= 0.12f && vN <= 0.88f) {
                        fx = forwardDir ? 8.0f : -8.0f;
                        fy = 0.0f;
                    }
                    size_t k = size_t(by * 120 + bx) * 4;
                    v[k + 0] = fx; v[k + 1] = fy; v[k + 3] = 1.f;
                }
            }
            return v;
        };

        GLuint revFlowT = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        GLuint fwdFlowT = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        GLuint futGuides[3], futDepths[3], futFwds[3];
        for (int j = 0; j < 3; ++j) {
            futGuides[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futDepths[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
            futFwds[j] = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        }
        GLuint bgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);
        GLuint fgHalfTex = makeStorageTex(CW, CH, GL_RGBA8, GL_LINEAR);

        gpu.resetTemporal();
        LdiStats st{};
        const int T_END = 8;
        for (int t = 0; t <= T_END; ++t) {
            std::vector<uint8_t> rgbaS, rgbaC;
            std::vector<float> depS;
            buildScene(float(t), DW, DH, rgbaS, &depS);
            buildScene(float(t), CW, CH, rgbaC, nullptr);
            uploadRgba8(guideTex, DW, DH, rgbaS);
            uploadRgba8(movieTex, CW, CH, rgbaC);
            auto rv = makeFlow(float(t), false), fv = makeFlow(float(t), true);
            uploadRgba16f(revFlowT, 120, 67, rv);
            uploadRgba16f(fwdFlowT, 120, 67, fv);

            LdiLookaheadInputs look{};
            look.count = 3;
            for (int j = 0; j < 3; ++j) {
                std::vector<uint8_t> fRgba;
                std::vector<float> fDep;
                buildScene(float(t + j + 1), DW, DH, fRgba, &fDep);
                uploadRgba8(futGuides[j], DW, DH, fRgba);
                require(gpu.computePreDepth(fDep.data(), futGuides[j], futDepths[j], DW, DH, shift, 16.f / 9.f),
                        "test12 future computePreDepth");
                auto ff = makeFlow(float(t + j), true);
                uploadRgba16f(futFwds[j], 120, 67, ff);
                look.guideTex[j] = futGuides[j];
                look.preDepthTex[j] = futDepths[j];
                look.fwdFlowTex[j] = futFwds[j];
            }

            require(gpu.run(depS.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                            nullptr, fwdFlowT, revFlowT, true, DisparityPreset::standard(), true, 0,
                            bgHalfTex, fgHalfTex, &look, movieTex, CW, CH), "test12 LDI run");
        }
        require(gpu.readLdiStats(st), "test12 readLdiStats");
        auto bgImg = readTexRgba8(bgHalfTex, CW, CH);
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);

        // Measure inside FG left-edge band strip (within 24 color px inside FG left edge):
        // these BG points were visible BG just a few frames ago and are tracked by the BG-locked pool/L1a.
        const float fcT = fgCenterU(float(T_END));
        double mae = 0.0;
        int cnt = 0, nonL2Cnt = 0;
        for (int y = int(CH * 0.25f); y < int(CH * 0.75f); ++y) {
            float v = (float(y) + 0.5f) / float(CH);
            for (int x = int((fcT - fgHalfW + 3.0f / 960.0f) * CW);
                 x <= int((fcT - fgHalfW + 24.0f / 960.0f) * CW); ++x) {
                float u = (float(x) + 0.5f) / float(CW);
                // Require pixel inside active band on depth grid and strongly filled.
                size_t i = size_t(y) * size_t(CW) + size_t(x);
                int du = std::clamp(int(u * DW), 0, DW - 1);
                int dv = std::clamp(int(v * DH), 0, DH - 1);
                if (ctrl[(size_t(dv) * DW + du) * 4 + 3] < 0.03f || bgImg[i * 4 + 3] < 200) continue;
                auto gt = bgWorldRgb(u - float(T_END) * panUx, v - float(T_END) * panVy);
                mae += (std::abs(int(bgImg[i * 4 + 0]) - int(std::lround(gt[0]))) +
                        std::abs(int(bgImg[i * 4 + 1]) - int(std::lround(gt[1]))) +
                        std::abs(int(bgImg[i * 4 + 2]) - int(std::lround(gt[2])))) / (3.0 * 255.0);
                ++cnt;
            }
        }
        mae /= std::max(1, cnt);
        nonL2Cnt = int(st.l1aHits + st.l1bHits);
        require(st.bgAffineTier >= 1, "test12 pFitBgAffine failed to lock BG pan motion (tier >= 1)");
        require(nonL2Cnt > 200, "test12 expected L1a/L1b hits on panning scene");
        require(cnt > 200 && mae < 0.06, "test12 panning BG recovery MAE >= 0.06");
        std::printf("PASS [12] Panning BG (-4,+1) + Walking FG (+8,0) BG-locked affine: tier=%u mae=%.4f (n=%d) l1a=%u l1b=%u l2=%u\n",
                    st.bgAffineTier, mae, cnt, st.l1aHits, st.l1bHits, st.l2Hits);

        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuides[j]);
            glDeleteTextures(1, &futDepths[j]);
            glDeleteTextures(1, &futFwds[j]);
        }
        glDeleteTextures(1, &revFlowT);
        glDeleteTextures(1, &fwdFlowT);
        glDeleteTextures(1, &bgHalfTex);
        glDeleteTextures(1, &fgHalfTex);
    }

    // -------------------------------------------------------------------------
    // [13] Same-depth 35% fast foreground (+32 px/f, depth 0.14 == BG depth):
    //      histogram-median seed resists pollution -> Identity (tier 0) + L1a stripe.
    // -------------------------------------------------------------------------
    {
        const float occU0 = 0.06f, occW = 0.08f;       // 8% main depth-cliff occluder (depth 0.88)
        const float sdU0 = 0.60f, sdW = 0.35f;         // 35% same-depth FG (depth 0.14, +32 px/f)
        const float flowFgPx = 32.0f;
        const float occStepU = 0.025f;                 // visual future shift of main occluder per frame
        const uint8_t cVis[3] = {36, 64, 168};
        auto stripeRgb = [](int x, int y, uint8_t out[3]) {
            (void)x; out[0] = 232; out[1] = uint8_t(std::clamp(int(60.f + 25.f * std::sin(float(y) * 0.08f)), 0, 255)); out[2] = 210;
        };
        // Hidden stripe UV band behind the left edge of the main occluder.
        const float stripeU0 = 0.062f, stripeU1 = 0.080f;
        auto inStripeUv = [&](float u) { return u >= stripeU0 && u <= stripeU1; };
        auto inOccUv = [&](float u, int s) {
            float l = occU0 + float(s) * occStepU, r = l + occW;
            return u >= l && u <= r;
        };
        auto inSameDepthFgUv = [&](float u, int s) {
            // Moves right with the same +32/960 UV rate as its QCOM flow; wraps nowhere (stays inside frame for s<=3).
            float l = sdU0 + float(s) * (flowFgPx / 960.0f), r = l + sdW;
            return u >= l && u <= r;
        };
        auto buildFrame = [&](int s, std::vector<uint8_t>& rgba, std::vector<float>& dep) {
            rgba.assign(size_t(DW) * size_t(DH) * 4, 255);
            dep.assign(size_t(DW) * size_t(DH), 0.14f);
            for (int y = 0; y < DH; ++y) {
                float v = (float(y) + 0.5f) / float(DH);
                for (int x = 0; x < DW; ++x) {
                    float u = (float(x) + 0.5f) / float(DW);
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    uint8_t r = cVis[0], g = cVis[1], b = cVis[2];
                    float d = 0.14f;
                    if (inOccUv(u, s) && v >= 0.08f && v <= 0.92f) {
                        r = 215; g = 95; b = 65; d = 0.88f;
                    } else if (inSameDepthFgUv(u, s)) {
                        r = 120; g = 220; b = 40; // vivid greenish same-depth FG, raw depth == BG 0.14
                    } else if (inStripeUv(u)) {
                        uint8_t rgb[3]; stripeRgb(x, y, rgb); r = rgb[0]; g = rgb[1]; b = rgb[2];
                    }
                    rgba[i * 4 + 0] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255;
                    dep[i] = d;
                }
            }
        };

        // Slot-0 reverse flow: BG 0 (57%), main occluder -12 (8%), same-depth FG -32 (35%).
        auto makeFlow = [&](int s, bool fwd) {
            std::vector<float> v(size_t(120) * 67 * 4, 0.f);
            float occL = occU0 + float(s) * occStepU, occR = occL + occW;
            float sdL = sdU0 + float(s) * (flowFgPx / 960.0f), sdR = sdL + sdW;
            for (int by = 0; by < 67; ++by) {
                float vN = (float(by) + 0.5f) / 67.f;
                bool inBandV = (vN >= 0.08f && vN <= 0.92f);
                for (int bx = 0; bx < 120; ++bx) {
                    float uN = (float(bx) + 0.5f) / 120.f;
                    size_t k = size_t(by * 120 + bx) * 4;
                    v[k + 3] = 1.f;
                    if (inBandV && uN >= occL && uN <= occR) v[k + 0] = fwd ? 12.0f : -12.0f;
                    else if (uN >= sdL && uN <= sdR) v[k + 0] = fwd ? flowFgPx : -flowFgPx;
                }
            }
            return v;
        };

        GLuint curRevT = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        auto rev0 = makeFlow(0, false);
        uploadRgba16f(curRevT, 120, 67, rev0);

        GLuint futGuides[3], futDepths[3], futFwds[3];
        LdiLookaheadInputs look{};
        look.count = 3;
        for (int j = 0; j < 3; ++j) {
            futGuides[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futDepths[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
            futFwds[j] = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
            std::vector<uint8_t> fRgba;
            std::vector<float> fDep;
            buildFrame(j + 1, fRgba, fDep);
            uploadRgba8(futGuides[j], DW, DH, fRgba);
            require(gpu.computePreDepth(fDep.data(), futGuides[j], futDepths[j], DW, DH, shift, 16.f / 9.f),
                    "test13 future computePreDepth");
            auto ff = makeFlow(j, true); // t+j -> t+j+1 flow field
            uploadRgba16f(futFwds[j], 120, 67, ff);
            look.guideTex[j] = futGuides[j];
            look.preDepthTex[j] = futDepths[j];
            look.fwdFlowTex[j] = futFwds[j];
        }

        std::vector<uint8_t> f0Small;
        std::vector<float> f0Depth;
        buildFrame(0, f0Small, f0Depth);
        uploadRgba8(guideTex, DW, DH, f0Small);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, curRevT, true, DisparityPreset::standard(), true, 0,
                        bgTex, fgTex, &look), "test13 L1a run");
        checkGl("test13 run");

        LdiStats st{};
        require(gpu.readLdiStats(st), "test13 readLdiStats");
        auto bgImg = readTexRgba8(bgTex, DW, DH);
        auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);

        double mae = 0.0;
        int cnt = 0;
        for (int y = DH * 25 / 100; y < DH * 75 / 100; ++y) {
            for (int x = int((stripeU0 + 0.001f) * DW); x <= int((stripeU1 - 0.004f) * DW); ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                if (ctrl[i * 4 + 3] < 0.03f || bgImg[i * 4 + 3] < 120) continue;
                uint8_t gt[3]; stripeRgb(x, y, gt);
                mae += (std::abs(int(bgImg[i * 4 + 0]) - int(gt[0])) +
                        std::abs(int(bgImg[i * 4 + 1]) - int(gt[1])) +
                        std::abs(int(bgImg[i * 4 + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ++cnt;
            }
        }
        mae /= std::max(1, cnt);
        require(st.bgAffineTier == 0, "test13 pFitBgAffine failed Identity (tier != 0) under same-depth 35% +32px FG");
        require(st.l1aHits > 100, "test13 L1a did not hit on hidden stripe");
        require(cnt > 60 && mae < 0.04, "test13 L1a stripe MAE >= 0.04 under same-depth FG pollution");
        std::printf("PASS [13] Same-depth 35%% FG (+32 px/f): tier=%u l1aHits=%u l2Hits=%u stripeMAE=%.4f (n=%d)\n",
                    st.bgAffineTier, st.l1aHits, st.l2Hits, mae, cnt);

        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuides[j]);
            glDeleteTextures(1, &futDepths[j]);
            glDeleteTextures(1, &futFwds[j]);
        }
        glDeleteTextures(1, &curRevT);
    }

    // -------------------------------------------------------------------------
    // [14] Pure centered rotation (1.5 deg) + zoom (1.03x) -> tier 2;
    //      requireFlow missing fwdFlow stop + corrupt revFlowTex FB chain-break.
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> rgba(size_t(DW) * size_t(DH) * 4, 255);
        std::vector<float> dep(size_t(DW) * size_t(DH), 0.14f);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                bool fg = (x >= 200 && x <= 280 && y >= 40 && y <= DH - 40);
                rgba[i * 4 + 0] = fg ? 215 : 40;
                rgba[i * 4 + 1] = fg ? 95 : 80;
                rgba[i * 4 + 2] = fg ? 65 : 170;
                if (fg) dep[i] = 0.88f;
            }
        }
        uploadRgba8(guideTex, DW, DH, rgba);
        std::vector<float> rotFlow(size_t(120) * 67 * 4, 0.f);
        const float theta = 1.5f * 3.14159265358979323846f / 180.0f;
        const float zoom = 1.03f;
        for (int by = 0; by < 67; ++by) {
            float v = (float(by) + 0.5f) / 67.f;
            for (int bx = 0; bx < 120; ++bx) {
                float u = (float(bx) + 0.5f) / 120.f;
                float du = u - 0.5f, dv = v - 0.5f;
                float fx = (zoom * std::cos(theta) - 1.0f) * 960.0f * du - zoom * std::sin(theta) * 536.0f * dv;
                float fy = zoom * std::sin(theta) * 960.0f * du + (zoom * std::cos(theta) - 1.0f) * 536.0f * dv;
                size_t k = size_t(by * 120 + bx) * 4;
                rotFlow[k + 0] = fx; rotFlow[k + 1] = fy; rotFlow[k + 3] = 1.f;
            }
        }
        GLuint rotRevTex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        uploadRgba16f(rotRevTex, 120, 67, rotFlow);
        gpu.resetTemporal();
        require(gpu.run(dep.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, rotRevTex, true, DisparityPreset::standard(), true, 0,
                        bgTex, fgTex), "test14 rot+zoom run");
        LdiStats stRot{};
        require(gpu.readLdiStats(stRot), "test14 rot readLdiStats");
        require(stRot.bgAffineTier == 2, "test14 expected tier == 2 for pure centered rotation + zoom");
        std::printf("INFO [14] Pure centered rot(1.5deg)+zoom(1.03) tier=%u activeBand=%u\n",
                    stRot.bgAffineTier, stRot.activeBandPx);

        const int stripeX0 = 190, stripeX1 = 214;
        const int fgX0 = 188, fgX1 = 278, fgY0 = 30, fgY1 = DH - 30;
        const int stepX = 20;
        auto stripeRgb = [](int x, int y, uint8_t out[3]) {
            (void)x; out[0] = 232; out[1] = uint8_t(std::clamp(int(60.f + 25.f * std::sin(float(y) * 0.08f)), 0, 255)); out[2] = 210;
        };
        const uint8_t cVis[3] = {36, 64, 168};
        std::vector<uint8_t> f0Rgba(size_t(DW) * size_t(DH) * 4, 255);
        std::vector<float> f0Depth(size_t(DW) * size_t(DH), 0.14f);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                if (x >= fgX0 && x <= fgX1 && y >= fgY0 && y <= fgY1) {
                    f0Rgba[i * 4 + 0] = 215; f0Rgba[i * 4 + 1] = 95; f0Rgba[i * 4 + 2] = 65; f0Depth[i] = 0.88f;
                } else {
                    uint8_t rgb[3];
                    if (x >= stripeX0 && x <= stripeX1) stripeRgb(x, y, rgb);
                    else { rgb[0] = cVis[0]; rgb[1] = cVis[1]; rgb[2] = cVis[2]; }
                    f0Rgba[i * 4 + 0] = rgb[0]; f0Rgba[i * 4 + 1] = rgb[1]; f0Rgba[i * 4 + 2] = rgb[2];
                }
            }
        }

        GLuint futGuides[3], futDepths[3], futFwds[3];
        for (int j = 0; j < 3; ++j) {
            futGuides[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futDepths[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
            futFwds[j] = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
            std::vector<uint8_t> fRgba(size_t(DW) * size_t(DH) * 4, 255);
            std::vector<float> fDep(size_t(DW) * size_t(DH), 0.14f);
            const int fL = fgX0 + stepX * (j + 1), fR = fgX1 + stepX * (j + 1);
            for (int y = 0; y < DH; ++y) {
                for (int x = 0; x < DW; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    if (x >= fL && x <= fR && y >= fgY0 && y <= fgY1) {
                        fRgba[i * 4 + 0] = 215; fRgba[i * 4 + 1] = 95; fRgba[i * 4 + 2] = 65; fDep[i] = 0.88f;
                    } else if (x >= stripeX0 && x <= stripeX1) {
                        uint8_t rgb[3]; stripeRgb(x, y, rgb);
                        fRgba[i * 4 + 0] = rgb[0]; fRgba[i * 4 + 1] = rgb[1]; fRgba[i * 4 + 2] = rgb[2];
                    } else {
                        fRgba[i * 4 + 0] = cVis[0]; fRgba[i * 4 + 1] = cVis[1]; fRgba[i * 4 + 2] = cVis[2];
                    }
                }
            }
            uploadRgba8(futGuides[j], DW, DH, fRgba);
            require(gpu.computePreDepth(fDep.data(), futGuides[j], futDepths[j], DW, DH, shift, 16.f / 9.f),
                    "test14 future computePreDepth");
        }

        LdiLookaheadInputs look{};
        look.count = 3;
        for (int j = 0; j < 3; ++j) {
            look.guideTex[j] = futGuides[j];
            look.preDepthTex[j] = futDepths[j];
            look.fwdFlowTex[j] = 0;
        }
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgTex, fgTex, &look), "test14 static L1a sanity run");
        LdiStats stBase{};
        require(gpu.readLdiStats(stBase), "test14 base readLdiStats");
        require(stBase.l1aHits > 200, "test14 baseline static L1a failed to hit on hidden stripe");

        LdiLookaheadInputs lookMiss = look;
        lookMiss.requireFlow = true;
        lookMiss.fwdFlowTex[0] = 0;
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgTex, fgTex, &lookMiss), "test14 requireFlow missing run");
        LdiStats stMiss{};
        require(gpu.readLdiStats(stMiss), "test14 miss readLdiStats");
        require(stMiss.l1aHits == 0, "test14 requireFlow missing fwdFlow did not stop L1a");

        GLuint fwd6Tex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        GLuint revCorruptTex = makeStorageTex(120, 67, GL_RGBA16F, GL_LINEAR);
        std::vector<float> ff6(size_t(120) * 67 * 4, 0.f);
        for (int i = 0; i < 120 * 67; ++i) { ff6[i * 4 + 0] = 6.f; ff6[i * 4 + 3] = 1.f; }
        uploadRgba16f(fwd6Tex, 120, 67, ff6);
        uploadRgba16f(revCorruptTex, 120, 67, ff6);
        LdiLookaheadInputs lookFb = look;
        lookFb.fwdFlowTex[0] = fwd6Tex;
        lookFb.revFlowTex[0] = revCorruptTex;
        uploadRgba8(guideTex, DW, DH, f0Rgba);
        gpu.resetTemporal();
        require(gpu.run(f0Depth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgTex, fgTex, &lookFb), "test14 corrupt revFlow run");
        LdiStats stFb{};
        require(gpu.readLdiStats(stFb), "test14 fb readLdiStats");
        require(stFb.l1aHits == 0, "test14 corrupt revFlowTex FB mismatch did not break L1a chain");

        std::printf("PASS [14] tier2 rot+zoom=%u; L1a baseline=%u, requireFlow-stop=%u, corrupt-FB chain-break=%u\n",
                    stRot.bgAffineTier, stBase.l1aHits, stMiss.l1aHits, stFb.l1aHits);

        glDeleteTextures(1, &rotRevTex);
        glDeleteTextures(1, &fwd6Tex);
        glDeleteTextures(1, &revCorruptTex);
        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuides[j]);
            glDeleteTextures(1, &futDepths[j]);
            glDeleteTextures(1, &futFwds[j]);
        }
    }

    // -------------------------------------------------------------------------
    // [15] uOverlayMask L2 isolation (green HUD) + future overlayMaskTex L1a
    //      isolation (yellow future subtitle).
    // -------------------------------------------------------------------------
    {
        const int stripeX0 = 190, stripeX1 = 214;
        const int fgX0 = 188, fgX1 = 278, fgY0 = 30, fgY1 = DH - 30;
        auto stripeRgb = [](int x, int y, uint8_t out[3]) {
            (void)x; out[0] = 232; out[1] = uint8_t(std::clamp(int(60.f + 25.f * std::sin(float(y) * 0.08f)), 0, 255)); out[2] = 210;
        };
        const uint8_t cVis[3] = {36, 64, 168};
        std::vector<uint8_t> baseRgba(size_t(DW) * size_t(DH) * 4, 255), baseWithHud(size_t(DW) * size_t(DH) * 4, 255);
        std::vector<float> baseDepth(size_t(DW) * size_t(DH), 0.14f);
        std::vector<uint8_t> ovHud(size_t(DW) * size_t(DH), 0);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                uint8_t r, g, b;
                if (x >= fgX0 && x <= fgX1 && y >= fgY0 && y <= fgY1) {
                    r = 215; g = 95; b = 65; baseDepth[i] = 0.88f;
                } else if (x >= stripeX0 && x <= stripeX1) {
                    uint8_t rgb[3]; stripeRgb(x, y, rgb); r = rgb[0]; g = rgb[1]; b = rgb[2];
                } else {
                    r = cVis[0]; g = cVis[1]; b = cVis[2];
                }
                baseRgba[i * 4 + 0] = r; baseRgba[i * 4 + 1] = g; baseRgba[i * 4 + 2] = b; baseRgba[i * 4 + 3] = 255;
                if (x >= 172 && x <= 185 && y >= 40 && y <= DH - 41) {
                    baseWithHud[i * 4 + 0] = 0; baseWithHud[i * 4 + 1] = 255; baseWithHud[i * 4 + 2] = 0;
                    ovHud[i] = 255;
                } else {
                    baseWithHud[i * 4 + 0] = r; baseWithHud[i * 4 + 1] = g; baseWithHud[i * 4 + 2] = b; baseWithHud[i * 4 + 3] = 255;
                }
            }
        }
        uploadR8(overlayTex, DW, DH, ovHud);

        uploadRgba8(guideTex, DW, DH, baseWithHud);
        gpu.resetTemporal();
        require(gpu.run(baseDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "test15 unmasked control");
        auto ctrlBg = readTexRgba8(bgTex, DW, DH);
        auto ctrlCtrl = readTexRgba16f(depthLdiTex, DW, DH);
        auto measureGreen = [&](const std::vector<uint8_t>& bg, int& n) {
            double sumExc = 0.0; int cnt = 0, greenPx = 0;
            for (int y = 70; y < DH - 70; ++y) {
                for (int x = 189; x <= 194; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    if (ctrlCtrl[i * 4 + 3] < 0.03f || bg[i * 4 + 3] < 120) continue;
                    int r = bg[i * 4 + 0], g = bg[i * 4 + 1], b = bg[i * 4 + 2];
                    sumExc += std::max(0, g - std::max(r, b)) / 255.0;
                    if (g > r + 40 && g > b + 40) ++greenPx;
                    ++cnt;
                }
            }
            n = cnt;
            return std::make_pair(sumExc / std::max(1, cnt), cnt > 0 ? double(greenPx) / double(cnt) : 0.0);
        };
        int nCtrl = 0, nMask = 0;
        auto ctrlLeak = measureGreen(ctrlBg, nCtrl);

        gpu.resetTemporal();
        require(gpu.run(baseDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, overlayTex, bgTex, fgTex), "test15 masked run");
        auto maskBg = readTexRgba8(bgTex, DW, DH);
        ctrlCtrl = readTexRgba16f(depthLdiTex, DW, DH);
        auto maskLeak = measureGreen(maskBg, nMask);
        require(nMask > 60 && maskLeak.first < 0.05 && maskLeak.second < 0.05,
                "test15 L2 leaked green HUD despite uOverlayMask");
        std::printf("INFO [15A] greenLeak control=%.4f (frac %.3f, n=%d) vs masked=%.4f (frac %.3f, n=%d)\n",
                    ctrlLeak.first, ctrlLeak.second, nCtrl, maskLeak.first, maskLeak.second, nMask);

        const int stepX = 20;
        GLuint futGuides[3], futDepths[3], futOv0 = makeStorageTex(DW, DH, GL_R8, GL_NEAREST);
        std::vector<uint8_t> futMask0(size_t(DW) * size_t(DH), 0);
        LdiLookaheadInputs look{};
        look.count = 3;
        for (int j = 0; j < 3; ++j) {
            futGuides[j] = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
            futDepths[j] = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
            std::vector<uint8_t> fRgba(size_t(DW) * size_t(DH) * 4, 255);
            std::vector<float> fDep(size_t(DW) * size_t(DH), 0.14f);
            const int fL = fgX0 + stepX * (j + 1), fR = fgX1 + stepX * (j + 1);
            for (int y = 0; y < DH; ++y) {
                for (int x = 0; x < DW; ++x) {
                    size_t i = size_t(y) * size_t(DW) + size_t(x);
                    if (x >= fL && x <= fR && y >= fgY0 && y <= fgY1) {
                        fRgba[i * 4 + 0] = 215; fRgba[i * 4 + 1] = 95; fRgba[i * 4 + 2] = 65; fDep[i] = 0.88f;
                    } else if (j == 0 && x >= 176 && x <= 232 && y >= 36 && y <= DH - 37) {
                        fRgba[i * 4 + 0] = 255; fRgba[i * 4 + 1] = 255; fRgba[i * 4 + 2] = 0; // yellow subtitle
                        futMask0[i] = 255;
                    } else if (x >= stripeX0 && x <= stripeX1) {
                        uint8_t rgb[3]; stripeRgb(x, y, rgb);
                        fRgba[i * 4 + 0] = rgb[0]; fRgba[i * 4 + 1] = rgb[1]; fRgba[i * 4 + 2] = rgb[2];
                    } else {
                        fRgba[i * 4 + 0] = cVis[0]; fRgba[i * 4 + 1] = cVis[1]; fRgba[i * 4 + 2] = cVis[2];
                    }
                }
            }
            uploadRgba8(futGuides[j], DW, DH, fRgba);
            require(gpu.computePreDepth(fDep.data(), futGuides[j], futDepths[j], DW, DH, shift, 16.f / 9.f),
                    "test15 future computePreDepth");
            look.guideTex[j] = futGuides[j];
            look.preDepthTex[j] = futDepths[j];
        }
        uploadR8(futOv0, DW, DH, futMask0);
        look.overlayMaskTex[0] = futOv0;

        uploadRgba8(guideTex, DW, DH, baseRgba);
        gpu.resetTemporal();
        require(gpu.run(baseDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex, &look), "test15 future ov run");
        auto l1aBg = readTexRgba8(bgTex, DW, DH);
        auto l1aCtrl = readTexRgba16f(depthLdiTex, DW, DH);
        double yellowLeakSum = 0.0, stripeMae = 0.0;
        int yCnt = 0, mCnt = 0;
        for (int y = fgY0 + 25; y < fgY1 - 25; ++y) {
            for (int x = stripeX0 + 1; x <= stripeX0 + 6; ++x) {
                size_t i = size_t(y) * size_t(DW) + size_t(x);
                if (l1aCtrl[i * 4 + 3] < 0.03f || l1aBg[i * 4 + 3] < 120) continue;
                int r = l1aBg[i * 4 + 0], g = l1aBg[i * 4 + 1], b = l1aBg[i * 4 + 2];
                yellowLeakSum += std::max(0, std::min(r, g) - b) / 255.0;
                ++yCnt;
                uint8_t gt[3]; stripeRgb(x, y, gt);
                stripeMae += (std::abs(r - int(gt[0])) + std::abs(g - int(gt[1])) + std::abs(b - int(gt[2]))) / (3.0 * 255.0);
                ++mCnt;
            }
        }
        yellowLeakSum /= std::max(1, yCnt);
        stripeMae /= std::max(1, mCnt);
        require(yCnt > 60 && yellowLeakSum < 0.05, "test15 L1a sampled masked yellow future subtitle");
        std::printf("PASS [15] uOverlayMask L2 greenLeak=%.4f (ctrl %.4f); future ov L1a yellowLeak=%.4f stripeMAE=%.4f (n=%d)\n",
                    maskLeak.first, ctrlLeak.first, yellowLeakSum, stripeMae, mCnt);

        for (int j = 0; j < 3; ++j) {
            glDeleteTextures(1, &futGuides[j]);
            glDeleteTextures(1, &futDepths[j]);
        }
        glDeleteTextures(1, &futOv0);
    }

    // -------------------------------------------------------------------------
    // [16] activeTiles == 0 indirect dispatch + async pollLdiStats + portrait 540x960.
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> flatSmall(size_t(DW) * size_t(DH) * 4, 0);
        std::vector<uint8_t> flatMovie(size_t(MW) * size_t(MH) * 4, 0);
        for (size_t i = 0; i < size_t(DW) * DH; ++i) {
            flatSmall[i * 4 + 0] = 120; flatSmall[i * 4 + 1] = 140; flatSmall[i * 4 + 2] = 180; flatSmall[i * 4 + 3] = 255;
        }
        for (size_t i = 0; i < size_t(MW) * MH; ++i) {
            flatMovie[i * 4 + 0] = 120; flatMovie[i * 4 + 1] = 140; flatMovie[i * 4 + 2] = 180; flatMovie[i * 4 + 3] = 255;
        }
        std::vector<float> flatDepth(size_t(DW) * DH, 0.5f);
        uploadRgba8(guideTex, DW, DH, flatSmall);
        uploadRgba8(movieTex, MW, MH, flatMovie);
        gpu.resetTemporal();
        while (glGetError() != GL_NO_ERROR) {}
        require(gpu.run(flatDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "test16 flat LDI run");
        checkGl("test16 flat run GL");
        LdiStats stFlat{};
        require(gpu.readLdiStats(stFlat), "test16 flat readLdiStats");
        require(stFlat.activeTiles == 0, "test16 flat scene expected activeTiles == 0");
        require(gpu.lastRunHadLdi, "test16 expected lastRunHadLdi == true after LDI run");

        int pollTrueCount = 0;
        LdiStats lastPoll{};
        for (int f = 0; f < 14; ++f) {
            if ((f & 1) == 0) {
                buildSynthScene(DW, DH, 0.36f, 0.64f, 0.15f, 0.85f, flatSmall, flatDepth);
                uploadRgba8(guideTex, DW, DH, flatSmall);
                require(gpu.run(flatDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                                nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex), "test16 poll LDI run");
            } else {
                require(gpu.run(flatDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                                nullptr, 0, 0, true, DisparityPreset::standard(), false), "test16 non-LDI run");
            }
            LdiStats p{};
            if (gpu.pollLdiStats(p)) {
                ++pollTrueCount;
                lastPoll = p;
            }
        }
        // A software GPU can still be executing the first dispatch after the
        // CPU has enqueued all 14 frames. Drain the outstanding async request
        // without introducing a blocking readback in the renderer.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!pollTrueCount && std::chrono::steady_clock::now() < deadline) {
            if (gpu.pollLdiStats(lastPoll)) ++pollTrueCount;
            else std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        checkGl("test16 pollLdiStats GL");
        require(pollTrueCount > 0 && lastPoll.totalTiles > 0, "test16 pollLdiStats never produced a valid async result");

        const int PW = 540, PH = 960;
        GLuint bgP = makeStorageTex(PW, PH, GL_RGBA8, GL_LINEAR);
        GLuint fgP = makeStorageTex(PW, PH, GL_RGBA8, GL_LINEAR);
        GLuint movieP = makeStorageTex(PW, PH, GL_RGBA8, GL_LINEAR);
        std::vector<uint8_t> smallRgba, portRgba;
        std::vector<float> smallDepth, portDepth;
        buildSynthScene(DW, DH, 0.36f, 0.64f, 0.15f, 0.85f, smallRgba, smallDepth);
        buildSynthScene(PW, PH, 0.36f, 0.64f, 0.15f, 0.85f, portRgba, portDepth);
        uploadRgba8(guideTex, DW, DH, smallRgba);
        uploadRgba8(movieP, PW, PH, portRgba);
        gpu.resetTemporal();
        require(gpu.run(smallDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgP, fgP, nullptr, movieP, PW, PH), "test16 portrait LDI run");
        require(gpu.buildLdiBandRange(rangeTex, fgP, DW, DH, shift, convBase, 0.f), "test16 portrait bandRange");
        checkGl("test16 portrait run GL");

        LdiStats stP{};
        require(gpu.readLdiStats(stP), "test16 portrait readLdiStats");
        const uint32_t expTiles = uint32_t(((PW + 31) / 32) * ((PH + 31) / 32));
        require(stP.totalTiles == expTiles, "test16 portrait totalTiles mismatch");
        require(stP.activeTiles > 0 && stP.activeTiles <= stP.totalTiles, "test16 portrait activeTiles invalid");

        Stereo2dRunner portRunner(stereo2dSrc, PW, PH);
        auto rangeData = readTexRgba8(rangeTex, DW, DH);
        auto baseL = portRunner.renderEye(movieP, PW, PH, depthLdiTex, 0, shift, convBase, false, rangeTex, bgP, fgP);
        auto ldiL  = portRunner.renderEye(movieP, PW, PH, depthLdiTex, 0, shift, convBase, true,  rangeTex, bgP, fgP);
        auto baseR = portRunner.renderEye(movieP, PW, PH, depthLdiTex, 1, shift, convBase, false, rangeTex, bgP, fgP);
        auto ldiR  = portRunner.renderEye(movieP, PW, PH, depthLdiTex, 1, shift, convBase, true,  rangeTex, bgP, fgP);
        int oobCount = 0, oobDiff = 0;
        for (int eye = 0; eye < 2; ++eye) {
            const auto& bImg = (eye == 0) ? baseL : baseR;
            const auto& lImg = (eye == 0) ? ldiL : ldiR;
            for (int y = 0; y < PH; ++y) {
                float py = (float(y) + 0.5f) / float(PH);
                float fyFull = std::clamp(py * float(DH) - 0.5f, 0.f, float(DH) - 1.001f);
                int dy0 = int(std::floor(fyFull));
                int dy1 = std::min(dy0 + 1, DH - 1);
                for (int x = 0; x < PW; ++x) {
                    int dx = std::clamp(int((float(x) + 0.5f) * float(DW) / float(PW)), 0, DW - 1);
                    int ch = (eye == 0) ? 0 : 2;
                    if (rangeData[(dy0 * DW + dx) * 4 + ch] == 0 && rangeData[(dy1 * DW + dx) * 4 + ch] == 0) {
                        ++oobCount;
                        size_t idx = (size_t(y) * size_t(PW) + size_t(x)) * 3;
                        if (bImg[idx] != lImg[idx] || bImg[idx + 1] != lImg[idx + 1] || bImg[idx + 2] != lImg[idx + 2]) {
                            ++oobDiff;
                        }
                    }
                }
            }
        }
        require(oobCount > 0 && oobDiff == 0, "test16 portrait OOB byte-exactness failed");
        std::printf("PASS [16] Flat activeTiles=%u (0 GL err); pollLdiStats true=%d/14; portrait 540x960 tiles=%u/%u OOB 100%% (%d/%d)\n",
                    stFlat.activeTiles, pollTrueCount, stP.activeTiles, stP.totalTiles, oobCount - oobDiff, oobCount);

        glDeleteTextures(1, &bgP);
        glDeleteTextures(1, &fgP);
        glDeleteTextures(1, &movieP);
    }

    // [17] A GL error in the delayed dispatch must not publish stale RGB or history.
    {
        std::vector<float> depth(size_t(DW)*DH, 0.42f);
        LdiLookaheadInputs la{};
        auto dispatch = [&](GLuint output) {
            return gpu.run(depth.data(), guideTex, output, DW, DH, shift, 16.f/9.f,
                           nullptr, 0, 0, true, DisparityPreset::standard(), true,
                           0, bgTex, fgTex, &la, movieTex, MW, MH);
        };
        require(dispatch(depthLdiTex) && gpu.lastRunHadLdi, "LDI before injected GL failure");
        const auto serial = gpu.ldiSerial;
        pilivr::VodLookaheadRing ring;
        ring.configure(3, false);
        pilivr::VodEmitDecision decision;
        for (int i=1; i<=5; ++i) {
            const int slot = ring.acquireWriteSlot();
            ring.slot(slot).rgbTex = 100+i;
            decision = ring.commitPush(slot, i*40000000LL, false, true);
        }
        require(decision.emitReady && ring.activeDelayMs()>0, "pending delayed target");
        pilivr::CaptureRenderTarget current{true, 105, 200000000, .5f, .7f, {1,2,3,4}};
        GLuint invalid = 0;
        glGenTextures(1, &invalid);
        glBindTexture(GL_TEXTURE_2D, invalid); // no immutable storage, glBindImageTexture fails
        checkGl("before fault injection");
        const bool gpuOk = dispatch(invalid);
        require(!gpuOk && !gpu.lastRunHadLdi && !gpu.ldiHasHistory && !gpu.poolColorFresh &&
                gpu.ldiSerial == serial, "failed dispatch must not advance history");
        checkGl("failed dispatch consumed its GL error");
        require(!ring.finishRender(decision.renderSlot, gpuOk, &current) &&
                current.rgbTex==105 && current.ptsNs==200000000 && current.capBox.left==1 &&
                !ring.pendingCount() && !ring.activeDelayMs(), "fallback must keep current target");
        std::vector<float> cpu(size_t(DW)*DH*4, 0.f);
        for (size_t i=0; i<cpu.size(); i+=4) {
            cpu[i] = (i & 4) ? .25f : .75f;
            cpu[i+3] = 1.f;
        }
        require(gpu.uploadFallbackDepth(invalid, DW, DH, cpu.data()), "repair output during CPU fallback");
        require(readTexRgba16f(invalid, DW, DH) == cpu, "current CPU depth reaches repaired texture");
        require(dispatch(invalid) && gpu.lastRunHadLdi && gpu.ldiHasHistory,
                "LDI recovery on the same texture");
        // A dispatch can fail after writing the output. Overwrite it without an intervening readback.
        require(gpu.uploadFallbackDepth(invalid, DW, DH, cpu.data()) &&
                readTexRgba16f(invalid, DW, DH) == cpu, "CPU fallback replaces compute-written depth");
        require(!gpu.uploadFallbackDepth(0, DW, DH, cpu.data()), "reject missing fallback output");
        glDeleteTextures(1, &invalid);
        checkGl("recovered dispatch");
        std::puts("PASS [17] failed GL dispatch keeps current frame and recovers");

        glGenTextures(1, &invalid);
        glBindTexture(GL_TEXTURE_2D, invalid);
        require(!gpu.buildLdiBandRange(invalid, fgTex, DW, DH, shift, convBase, 0.f),
                "bad band range dispatch must fail");
        require(!gpu.lastRangeSerial && gpu.buildLdiBandRange(rangeTex, fgTex, DW, DH, shift, convBase, 0.f),
                "failed band range is not cached");
        glDeleteTextures(1, &invalid);
        checkGl("recovered range dispatch");
        std::puts("PASS [18] bad band range cannot poison the next draw");
    }

    // -------------------------------------------------------------------------
    // [19] Static Vertical Striped Wall Disocclusion Recovery @ Enhanced 0.036
    //      (Zero temporal history, zero lookahead — pure L2 structure continuation)
    // -------------------------------------------------------------------------
    {
        const float enhShift = eyeShift(3, 10000);
        const float enhConv = computeSafeConv(0.20f, enhShift);
        auto vertWallAt = [](float u, uint8_t out[3]) {
            const float s = 0.5f + 0.5f * std::sin(u * 2.f * 3.14159265f * 40.f); // 24px period in 960w
            out[0] = uint8_t(std::lround(35.f + 190.f * s));
            out[1] = uint8_t(std::lround(60.f + 150.f * s));
            out[2] = uint8_t(std::lround(175.f - 130.f * s));
        };
        auto buildVertScene = [&](int w, int h, std::vector<uint8_t>& rgba, std::vector<float>* dep) {
            rgba.resize(size_t(w) * size_t(h) * 4);
            if (dep) dep->resize(size_t(w) * size_t(h));
            for (int y = 0; y < h; ++y) {
                const float v = (float(y) + 0.5f) / float(h);
                for (int x = 0; x < w; ++x) {
                    const float u = (float(x) + 0.5f) / float(w);
                    const bool inFg = (u >= 0.38f && u <= 0.62f && v >= 0.24f && v <= 0.76f);
                    uint8_t rgb[3];
                    if (inFg) {
                        rgb[0] = 210; rgb[1] = 85; rgb[2] = 70;
                        if (dep) (*dep)[size_t(y) * size_t(w) + size_t(x)] = 0.90f;
                    } else {
                        vertWallAt(u, rgb);
                        if (dep) (*dep)[size_t(y) * size_t(w) + size_t(x)] = 0.14f;
                    }
                    uint8_t* p = &rgba[(size_t(y) * size_t(w) + size_t(x)) * 4];
                    p[0] = rgb[0]; p[1] = rgb[1]; p[2] = rgb[2]; p[3] = 255;
                }
            }
        };
        std::vector<uint8_t> smRgba, mvRgba;
        std::vector<float> smDep;
        buildVertScene(DW, DH, smRgba, &smDep);
        buildVertScene(MW, MH, mvRgba, nullptr);
        uploadRgba8(guideTex, DW, DH, smRgba);
        uploadRgba8(movieTex, MW, MH, mvRgba);

        GLuint bg19 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint fg19 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);

        gpu.resetTemporal();
        require(gpu.run(smDep.data(), guideTex, depthBaseTex, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), false), "test19 base run");
        gpu.resetTemporal();
        require(gpu.run(smDep.data(), guideTex, depthLdiTex, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bg19, fg19, nullptr, movieTex, MW, MH), "test19 ldi run");
        require(gpu.buildLdiBandRange(rangeTex, fg19, DW, DH, enhShift, enhConv, 0.f), "test19 bandRange");
        checkGl("test19 compute");

        auto ctrl19 = readTexRgba16f(depthLdiTex, DW, DH);
        const float dBg19 = ctrl19[(size_t(DH / 2) * DW + 40) * 4 + 0];
        const float dFg19 = ctrl19[(size_t(DH / 2) * DW + DW / 2) * 4 + 0];
        const float bgDisp19 = comfortableDisparityOffset(dBg19 - 0.5f - enhConv, enhShift);
        const float fgDisp19 = comfortableDisparityOffset(dFg19 - 0.5f - enhConv, enhShift);

        auto baseL19 = runner.renderEye(movieTex, MW, MH, depthBaseTex, 0, enhShift, enhConv, false, rangeTex, bg19, fg19);
        auto ldiL19  = runner.renderEye(movieTex, MW, MH, depthLdiTex,  0, enhShift, enhConv, true,  rangeTex, bg19, fg19);

        // Revealed static disocclusion gap on left side of person (vertical stripes continue above/below within 88 px)
        const float xDisLo = 0.38f + enhShift * bgDisp19 + 0.002f;
        const float xDisHi = 0.38f + enhShift * fgDisp19 - 0.002f;
        double baseRevealSum = 0.0, ldiRevealSum = 0.0;
        int disCnt = 0, minRgbSum = 999999;
        for (int y = 0; y < MH; ++y) {
            const float v = (float(y) + 0.5f) / float(MH);
            if (!((v >= 0.27f && v <= 0.37f) || (v >= 0.63f && v <= 0.73f))) continue;
            const int x0 = int(std::ceil(xDisLo * MW));
            const int x1 = int(std::floor(xDisHi * MW));
            for (int x = x0; x <= x1; ++x) {
                const float xEye = (float(x) + 0.5f) / float(MW);
                const float uBg = std::clamp(xEye - enhShift * bgDisp19, 0.f, 1.f);
                uint8_t gt[3];
                vertWallAt(uBg, gt);
                const size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                baseRevealSum += (std::abs(int(baseL19[idx]) - int(gt[0])) +
                                  std::abs(int(baseL19[idx + 1]) - int(gt[1])) +
                                  std::abs(int(baseL19[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ldiRevealSum  += (std::abs(int(ldiL19[idx]) - int(gt[0])) +
                                  std::abs(int(ldiL19[idx + 1]) - int(gt[1])) +
                                  std::abs(int(ldiL19[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                minRgbSum = std::min(minRgbSum, int(ldiL19[idx]) + int(ldiL19[idx + 1]) + int(ldiL19[idx + 2]));
                ++disCnt;
            }
        }
        const double baseRevealMae = baseRevealSum / std::max(1, disCnt);
        const double ldiRevealMae  = ldiRevealSum  / std::max(1, disCnt);

        // Visible striped wall just outside right cliff
        const float xFgR19 = 0.62f + enhShift * fgDisp19;
        double baseVisSum = 0.0, ldiVisSum = 0.0;
        int visCnt = 0;
        for (int y = int(MH * 0.30f); y < int(MH * 0.70f); ++y) {
            const int x0 = int(std::ceil((xFgR19 + 0.004f) * MW));
            const int x1 = int(std::floor((xFgR19 + 0.022f) * MW));
            for (int x = x0; x <= x1; ++x) {
                const float xEye = (float(x) + 0.5f) / float(MW);
                const float uBg = std::clamp(xEye - enhShift * bgDisp19, 0.f, 1.f);
                uint8_t gt[3];
                vertWallAt(uBg, gt);
                const size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                baseVisSum += (std::abs(int(baseL19[idx]) - int(gt[0])) +
                               std::abs(int(baseL19[idx + 1]) - int(gt[1])) +
                               std::abs(int(baseL19[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ldiVisSum  += (std::abs(int(ldiL19[idx]) - int(gt[0])) +
                               std::abs(int(ldiL19[idx + 1]) - int(gt[1])) +
                               std::abs(int(ldiL19[idx + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ++visCnt;
            }
        }
        const double baseVisMae = baseVisSum / std::max(1, visCnt);
        const double ldiVisMae  = ldiVisSum  / std::max(1, visCnt);
        std::printf("PASS [19] Static vertical-stripe wall @ Enhanced 0.036: revealMAE base=%.4f -> LDI=%.4f (n=%d, minRgb=%d), visMAE base=%.4f -> LDI=%.4f\n",
                    baseRevealMae, ldiRevealMae, disCnt, minRgbSum, baseVisMae, ldiVisMae);
        require(disCnt > 200 && minRgbSum >= 120, "test19 disocclusion crack or empty sample region");
        require(ldiRevealMae < 0.10 && ldiRevealMae < baseRevealMae * 0.55,
                "test19 static vertical-stripe L2 recovery failed");
        require(visCnt > 200 && ldiVisMae < 0.010 && ldiVisMae < baseVisMae * 0.80,
                "test19 visible striped wall drag reduction failed");

        glDeleteTextures(1, &bg19);
        glDeleteTextures(1, &fg19);
    }

    // -------------------------------------------------------------------------
    // [20] 2x Interpolation Midpoint LDI (runMidLdi) End-to-End & Statelessness
    // -------------------------------------------------------------------------
    {
        const float enhShift = eyeShift(3, 10000);
        const float enhConv = computeSafeConv(0.20f, enhShift);

        GLuint preDepthA = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint preDepthB = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint ctrlA = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint ctrlB = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint rgbA = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint rgbB = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint bgTmp = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint fgTmp = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint midColorTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint midGuideTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint midCtrlTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
        GLuint midBgTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint midFgTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint midRangeTex = makeStorageTex(DW, DH, GL_RGBA8, GL_NEAREST);

        std::vector<uint8_t> smA, smB, colA, colB, colM;
        std::vector<float> depA, depB, depM;
        buildSynthScene(DW, DH, 0.36f, 0.52f, 0.15f, 0.85f, smA, depA);
        buildSynthScene(MW, MH, 0.36f, 0.52f, 0.15f, 0.85f, colA, depM);
        buildSynthScene(DW, DH, 0.40f, 0.56f, 0.15f, 0.85f, smB, depB);
        buildSynthScene(MW, MH, 0.40f, 0.56f, 0.15f, 0.85f, colB, depM);
        buildSynthScene(MW, MH, 0.38f, 0.54f, 0.15f, 0.85f, colM, depM);

        uploadRgba8(rgbA, MW, MH, colA);
        uploadRgba8(rgbB, MW, MH, colB);
        uploadRgba8(midColorTex, MW, MH, colM);

        // Build synthetic midpoint guide (travel = +0.02 on FG, 0 on BG; wb selects unoccluded BG side)
        std::vector<float> midGuide(size_t(DW) * size_t(DH) * 4, 0.f);
        for (int y = 0; y < DH; ++y) {
            const float v = (float(y) + 0.5f) / float(DH);
            for (int x = 0; x < DW; ++x) {
                const float u = (float(x) + 0.5f) / float(DW);
                const size_t k = (size_t(y) * size_t(DW) + size_t(x)) * 4;
                const bool inFgM = (u >= 0.38f && u <= 0.54f && v >= 0.15f && v <= 0.85f);
                if (inFgM) {
                    midGuide[k + 0] = 0.02f;
                    midGuide[k + 1] = 0.f;
                    midGuide[k + 2] = 0.5f;
                    midGuide[k + 3] = 1.f;
                } else {
                    float wb = 0.5f;
                    if (v >= 0.15f && v <= 0.85f) {
                        if (u >= 0.54f && u <= 0.565f) wb = 0.f;      // visible in A, occluded in B
                        else if (u >= 0.355f && u <= 0.38f) wb = 1.f; // occluded in A, visible in B
                    }
                    midGuide[k + 0] = 0.f;
                    midGuide[k + 1] = 0.f;
                    midGuide[k + 2] = wb;
                    midGuide[k + 3] = 1.f;
                }
            }
        }
        uploadRgba16f(midGuideTex, DW, DH, midGuide);

        gpu.resetTemporal();
        uploadRgba8(guideTex, DW, DH, smA);
        require(gpu.run(depA.data(), guideTex, ctrlA, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgTmp, fgTmp, nullptr, rgbA, MW, MH, 0, 0, preDepthA), "test20 run A");
        uploadRgba8(guideTex, DW, DH, smB);
        require(gpu.run(depB.data(), guideTex, ctrlB, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bgTmp, fgTmp, nullptr, rgbB, MW, MH, 0, 0, preDepthB), "test20 run B");

        const uint64_t serialBefore = gpu.ldiSerial;
        const uint64_t rangeSerialBefore = gpu.lastRangeSerial;
        const GLuint outLastBefore = gpu.bOutLast;

        require(gpu.runMidLdi(preDepthA, preDepthB, ctrlA, ctrlB, rgbA, rgbB,
                              midGuideTex, midColorTex, midCtrlTex, midBgTex, midFgTex, midRangeTex,
                              DW, DH, MW, MH, enhShift, enhConv, 0.f, 0.5f), "test20 runMidLdi");
        checkGl("test20 runMidLdi");

        require(gpu.ldiSerial == serialBefore, "test20 runMidLdi mutated ldiSerial");
        require(gpu.lastRangeSerial == rangeSerialBefore, "test20 runMidLdi mutated lastRangeSerial");
        require(gpu.bOutLast == outLastBefore, "test20 runMidLdi mutated bOutLast");

        auto midBg = readTexRgba8(midBgTex, MW, MH);
        auto midCtrl = readTexRgba16f(midCtrlTex, DW, DH);
        double maeSum = 0.0;
        int midCnt = 0;
        for (int y = int(MH * 0.25f); y < int(MH * 0.75f); ++y) {
            const float v = (float(y) + 0.5f) / float(MH);
            const int dv = std::clamp(int(v * DH), 0, DH - 1);
            for (int x = 0; x < MW; ++x) {
                const float u = (float(x) + 0.5f) / float(MW);
                const bool inRightStrip = (u >= 0.525f && u <= 0.537f); // visible at A
                const bool inLeftStrip  = (u >= 0.383f && u <= 0.395f); // visible at B
                if (!inRightStrip && !inLeftStrip) continue;
                const int du = std::clamp(int(u * DW), 0, DW - 1);
                if (midCtrl[(size_t(dv) * DW + du) * 4 + 3] < 0.03f) continue;
                const size_t i = size_t(y) * size_t(MW) + size_t(x);
                if (midBg[i * 4 + 3] < 160) continue;
                uint8_t gt[3];
                bgColorAt(u, v, gt);
                maeSum += (std::abs(int(midBg[i * 4 + 0]) - int(gt[0])) +
                           std::abs(int(midBg[i * 4 + 1]) - int(gt[1])) +
                           std::abs(int(midBg[i * 4 + 2]) - int(gt[2]))) / (3.0 * 255.0);
                ++midCnt;
            }
        }
        const double midStripeMae = maeSum / std::max(1, midCnt);

        auto midL = runner.renderEye(midColorTex, MW, MH, midCtrlTex, 0, enhShift, enhConv,
                                     true, midRangeTex, midBgTex, midFgTex);
        const float dBgM = midCtrl[(size_t(DH / 2) * DW + 40) * 4 + 0];
        const float dFgM = midCtrl[(size_t(DH / 2) * DW + int(0.46f * DW)) * 4 + 0];
        const float xMLo = 0.38f + enhShift * comfortableDisparityOffset(dBgM - 0.5f - enhConv, enhShift);
        const float xMHi = 0.38f + enhShift * comfortableDisparityOffset(dFgM - 0.5f - enhConv, enhShift);
        int minMidRgb = 999999, midDisCnt = 0;
        for (int y = int(MH * 0.25f); y < int(MH * 0.75f); ++y) {
            for (int x = int(std::ceil(xMLo * MW)); x <= int(std::floor(xMHi * MW)); ++x) {
                const size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 3;
                minMidRgb = std::min(minMidRgb, int(midL[idx]) + int(midL[idx + 1]) + int(midL[idx + 2]));
                ++midDisCnt;
            }
        }
        std::printf("PASS [20] 2x Midpoint LDI (runMidLdi): stateless OK, revealed stripe MAE=%.4f (n=%d), disoccMinRgb=%d (n=%d)\n",
                    midStripeMae, midCnt, minMidRgb, midDisCnt);
        require(midCnt > 200 && midStripeMae < 0.05, "test20 runMidLdi failed to recover A/B occluded stripes");
        require(midDisCnt > 200 && minMidRgb >= 120, "test20 runMidLdi produced dark cracks in disocclusion gap");

        GLuint tmp20[] = {preDepthA, preDepthB, ctrlA, ctrlB, rgbA, rgbB, bgTmp, fgTmp,
                          midColorTex, midGuideTex, midCtrlTex, midBgTex, midFgTex, midRangeTex};
        glDeleteTextures(14, tmp20);
    }

    // -------------------------------------------------------------------------
    // [21] Standard (0.023) vs Enhanced (0.036) Narrow 6% Dancer Disparity
    //      Separation & Internal 3D Body Curvature Preservation
    // -------------------------------------------------------------------------
    {
        std::vector<uint8_t> dRgba(size_t(DW) * size_t(DH) * 4, 255);
        std::vector<float> dDep(size_t(DW) * size_t(DH), 0.12f);
        const int cx = DW / 2, hw = 16; // 6.2% width dancer on 518w
        const int y0 = int(DH * 0.18f), y1 = int(DH * 0.83f);
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                const size_t i = size_t(y) * size_t(DW) + size_t(x);
                const bool inDancer = (y >= y0 && y < y1 && std::abs(x - cx) <= hw);
                if (inDancer) {
                    const float t = float(std::abs(x - cx)) / float(hw);
                    dDep[i] = 0.94f - 0.12f * t * t; // curved 3D body: center 0.94 -> shoulder 0.82
                    dRgba[i * 4 + 0] = 220; dRgba[i * 4 + 1] = 100; dRgba[i * 4 + 2] = 75;
                } else {
                    dDep[i] = 0.12f;
                    dRgba[i * 4 + 0] = 40; dRgba[i * 4 + 1] = 70; dRgba[i * 4 + 2] = 140;
                }
            }
        }
        uploadRgba8(guideTex, DW, DH, dRgba);
        const float shiftStd = eyeShift(2, 10000);
        const float shiftEnh = eyeShift(3, 10000);
        const float convStd = computeSafeConv(0.20f, shiftStd);
        const float convEnh = computeSafeConv(0.20f, shiftEnh);

        auto evalDancer = [&](float sh, float cv, float& outCenterD, float& outShoulderD, float& outWallD) {
            gpu.resetTemporal();
            require(gpu.run(dDep.data(), guideTex, depthLdiTex, DW, DH, sh, 16.f / 9.f,
                            nullptr, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                    "test21 dancer LDI run");
            auto ctrl = readTexRgba16f(depthLdiTex, DW, DH);
            const size_t row = size_t(DH / 2) * size_t(DW);
            outCenterD   = ctrl[(row + size_t(cx)) * 4 + 0];
            outShoulderD = ctrl[(row + size_t(cx + 12)) * 4 + 0];
            outWallD     = ctrl[(row + 50) * 4 + 0];
            return 2.f * sh * (comfortableDisparityOffset(outCenterD - 0.5f - cv, sh) -
                               comfortableDisparityOffset(outWallD - 0.5f - cv, sh)) * 100.f;
        };
        float cStd, sStd, wStd, cEnh, sEnh, wEnh;
        const float stdDispPct = evalDancer(shiftStd, convStd, cStd, sStd, wStd);
        const float enhDispPct = evalDancer(shiftEnh, convEnh, cEnh, sEnh, wEnh);
        const float ratio = enhDispPct / std::max(stdDispPct, 1e-5f);
        const float reliefEnh = cEnh - sEnh;
        std::printf("PASS [21] Narrow 6%% dancer LDI disparity: std=%.2f%% enh=%.2f%% (ratio=%.2fx), internal relief=%.4f (center=%.3f shoulder=%.3f)\n",
                    stdDispPct, enhDispPct, ratio, reliefEnh, cEnh, sEnh);
        require(enhDispPct >= stdDispPct * 1.45f, "test21 Enhanced vs Standard step too small on narrow dancer");
        require(enhDispPct >= 2.60f && stdDispPct >= 1.55f, "test21 dancer stereo depth below target");
        require(reliefEnh >= 0.03f, "test21 dancer internal 3D body curvature flattened");
    }

    // -------------------------------------------------------------------------
    // [22] Crisp Color-Snapped Alpha Matte (No Wide Transparent Halo)
    // -------------------------------------------------------------------------
    {
        const float enhShift = eyeShift(3, 10000);
        std::vector<uint8_t> smRgba(size_t(DW) * size_t(DH) * 4, 255);
        std::vector<uint8_t> mvRgba(size_t(MW) * size_t(MH) * 4, 255);
        std::vector<float> blurryDep(size_t(DW) * size_t(DH), 0.14f);

        for (int y = 0; y < MH; ++y) {
            const float v = (float(y) + 0.5f) / float(MH);
            for (int x = 0; x < MW; ++x) {
                const float u = (float(x) + 0.5f) / float(MW);
                const bool inFg = (u >= 0.35f && u <= 0.65f && v >= 0.15f && v <= 0.85f);
                const size_t k = (size_t(y) * size_t(MW) + size_t(x)) * 4;
                mvRgba[k + 0] = inFg ? 230 : 28;
                mvRgba[k + 1] = inFg ? 140 : 42;
                mvRgba[k + 2] = inFg ? 80  : 72;
            }
        }
        const float edgeL = 0.35f * float(DW), edgeR = 0.65f * float(DW);
        for (int y = 0; y < DH; ++y) {
            const float v = (float(y) + 0.5f) / float(DH);
            for (int x = 0; x < DW; ++x) {
                const float u = (float(x) + 0.5f) / float(DW);
                const bool inFg = (u >= 0.35f && u <= 0.65f && v >= 0.15f && v <= 0.85f);
                const size_t i = size_t(y) * size_t(DW) + size_t(x);
                smRgba[i * 4 + 0] = inFg ? 230 : 28;
                smRgba[i * 4 + 1] = inFg ? 140 : 42;
                smRgba[i * 4 + 2] = inFg ? 80  : 72;
                if (v >= 0.15f && v <= 0.85f) {
                    const float tL = std::clamp((float(x) + 0.5f - (edgeL - 2.0f)) / 4.0f, 0.f, 1.f);
                    const float tR = std::clamp(((edgeR + 2.0f) - (float(x) + 0.5f)) / 4.0f, 0.f, 1.f);
                    blurryDep[i] = 0.14f + 0.76f * std::min(tL, tR);
                }
            }
        }
        uploadRgba8(guideTex, DW, DH, smRgba);
        uploadRgba8(movieTex, MW, MH, mvRgba);
        GLuint bg22 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint fg22 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);

        gpu.resetTemporal();
        require(gpu.run(blurryDep.data(), guideTex, depthLdiTex, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bg22, fg22, nullptr, movieTex, MW, MH), "test22 crisp alpha run");
        auto fgData = readTexRgba8(fg22, MW, MH);
        const int yMid = MH / 2;
        const int xEdge = int(0.35f * MW);
        int x10 = -1, x90 = -1;
        for (int x = xEdge - 20; x <= xEdge + 20; ++x) {
            const int a = fgData[(size_t(yMid) * size_t(MW) + size_t(x)) * 4 + 3];
            if (x10 < 0 && a >= 26) x10 = x;
            if (x90 < 0 && a >= 230) x90 = x;
        }
        const int transWidth = (x10 >= 0 && x90 >= 0) ? (x90 - x10) : 999;
        const int extAlpha = fgData[(size_t(yMid) * size_t(MW) + size_t(xEdge - 3)) * 4 + 3];

        // Stale-tile regression: move the foreground completely to the right [0.68, 0.88] on the
        // next frame (no reset) and verify the vacated left tiles [0.32, 0.42] are cleared to alpha=0!
        std::vector<uint8_t> smMove, mvMove;
        std::vector<float> depMove, depMoveFull;
        buildSynthScene(DW, DH, 0.68f, 0.88f, 0.15f, 0.85f, smMove, depMove);
        buildSynthScene(MW, MH, 0.68f, 0.88f, 0.15f, 0.85f, mvMove, depMoveFull);
        uploadRgba8(guideTex, DW, DH, smMove);
        uploadRgba8(movieTex, MW, MH, mvMove);
        require(gpu.run(depMove.data(), guideTex, depthLdiTex, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bg22, fg22, nullptr, movieTex, MW, MH), "test22 moved frame run");
        auto fgMoved = readTexRgba8(fg22, MW, MH);
        int maxVacatedAlpha = 0;
        for (int y = int(MH * 0.25f); y < int(MH * 0.75f); ++y) {
            for (int x = int(MW * 0.32f); x <= int(MW * 0.42f); ++x) {
                maxVacatedAlpha = std::max(maxVacatedAlpha, int(fgMoved[(size_t(y) * size_t(MW) + size_t(x)) * 4 + 3]));
            }
        }
        std::printf("PASS [22] Crisp RGB-snapped alpha: 10-90%% width=%dpx (x10=%d x90=%d), exterior(-3px) alpha=%d/255, vacatedTileMaxAlpha=%d\n",
                    transWidth, x10, x90, extAlpha, maxVacatedAlpha);
        require(transWidth <= 5, "test22 alpha edge too wide (blurry halo)");
        require(extAlpha <= 20, "test22 transparent halo outside RGB edge");
        require(maxVacatedAlpha == 0, "test22 stale foreground alpha left in vacated 32x32 tiles");

        glDeleteTextures(1, &bg22);
        glDeleteTextures(1, &fg22);
    }

    // -------------------------------------------------------------------------
    // [23] Multi-Layer Arm-Over-Torso-Over-Wall Z-Ordering (No fgConflict Abort)
    // -------------------------------------------------------------------------
    {
        const float enhShift = eyeShift(3, 10000);
        const float enhConv = computeSafeConv(0.20f, enhShift);
        auto build3Layer = [](int w, int h, std::vector<uint8_t>& rgba, std::vector<float>* dep) {
            rgba.resize(size_t(w) * size_t(h) * 4);
            if (dep) dep->resize(size_t(w) * size_t(h));
            for (int y = 0; y < h; ++y) {
                const float v = (float(y) + 0.5f) / float(h);
                for (int x = 0; x < w; ++x) {
                    const float u = (float(x) + 0.5f) / float(w);
                    const bool inArm = (u >= 0.46f && u <= 0.52f && v >= 0.22f && v <= 0.78f);
                    const bool inTorso = (u >= 0.38f && u <= 0.60f && v >= 0.15f && v <= 0.85f);
                    uint8_t r = 40, g = 75, b = 185;
                    float d = 0.12f;
                    if (inTorso) { r = 55; g = 185; b = 75; d = 0.62f; }
                    if (inArm)   { r = 230; g = 50; b = 50; d = 0.94f; }
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    rgba[i * 4 + 0] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255;
                    if (dep) (*dep)[i] = d;
                }
            }
        };
        std::vector<uint8_t> smRgba, mvRgba;
        std::vector<float> smDep;
        build3Layer(DW, DH, smRgba, &smDep);
        build3Layer(MW, MH, mvRgba, nullptr);
        uploadRgba8(guideTex, DW, DH, smRgba);
        uploadRgba8(movieTex, MW, MH, mvRgba);
        GLuint bg23 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
        GLuint fg23 = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);

        gpu.resetTemporal();
        require(gpu.run(smDep.data(), guideTex, depthLdiTex, DW, DH, enhShift, 16.f / 9.f,
                        nullptr, 0, 0, true, DisparityPreset::standard(), true, 0,
                        bg23, fg23, nullptr, movieTex, MW, MH), "test23 3-layer LDI run");
        require(gpu.buildLdiBandRange(rangeTex, fg23, DW, DH, enhShift, enhConv, 0.f), "test23 bandRange");

        auto ctrl23 = readTexRgba16f(depthLdiTex, DW, DH);
        const size_t armIdx = (size_t(DH / 2) * size_t(DW) + size_t(0.49f * DW)) * 4;
        const float dArm = (ctrl23[armIdx + 3] >= 0.03f) ? ctrl23[armIdx + 1] : ctrl23[armIdx + 0];
        const float uArmL = 0.49f + enhShift * comfortableDisparityOffset(dArm - 0.5f - enhConv, enhShift);

        auto ldiL23 = runner.renderEye(movieTex, MW, MH, depthLdiTex, 0, enhShift, enhConv,
                                       true, rangeTex, bg23, fg23);
        const int px = std::clamp(int(std::lround(uArmL * MW)), 0, MW - 1);
        const size_t oIdx = (size_t(MH / 2) * size_t(MW) + size_t(px)) * 3;
        const int r = ldiL23[oIdx + 0], g = ldiL23[oIdx + 1], b = ldiL23[oIdx + 2];
        std::printf("PASS [23] Multi-layer arm-over-torso Z-ordering: armRGB=(%d,%d,%d) @ x=%d clean\n",
                    r, g, b, px);
        require(r > 170 && g < 110 && b < 110, "test23 near red arm lost or bled over green torso");

        glDeleteTextures(1, &bg23);
        glDeleteTextures(1, &fg23);
    }

    glDeleteTextures(1, &guideTex);
    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthBaseTex);
    glDeleteTextures(1, &depthLdiTex);
    glDeleteTextures(1, &bgTex);
    glDeleteTextures(1, &fgTex);
    glDeleteTextures(1, &rangeTex);
    glDeleteTextures(1, &overlayTex);

    std::printf("ALL 23 LOCAL LDI GLES 3.1 GPU TESTS PASSED\n");
    return 0;
}
