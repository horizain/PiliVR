// Standalone Mesa EGL + GLES 3.1 end-to-end verification of the Source-Space Local
// Two-Layer LDI pipeline (disparity_gpu.h uLdiCtrl/uBgFilled/uFgClean/uBandRange +
// video.h stereo2d Fragment Shader).
#include "../native/disparity_gpu.h"
#include "../native/overlay_mask.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* kVsSrc = R"glsl(#version 300 es
out highp vec2 uv;
void main(){
    uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
)glsl";

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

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
    const std::string end = ")glsl\");";
    size_t b = text.find(begin);
    require(b != std::string::npos, "Missing shader marker for " + name);
    b += begin.size();
    size_t e = text.find(end, b);
    require(e != std::string::npos, "Missing shader end marker for " + name);
    return text.substr(b, e - b);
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

std::vector<uint8_t> readTexRgba8(GLuint tex, int w, int h) {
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
    constexpr int MW = 1920, MH = 1080;
    const float shift = 0.024f;
    const float convBase = 0.15f;

    GLuint guideTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint movieTex = makeStorageTex(MW, MH, GL_RGBA8, GL_LINEAR);
    GLuint depthBaseTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint depthLdiTex = makeStorageTex(DW, DH, GL_RGBA16F, GL_LINEAR);
    GLuint bgTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
    GLuint fgTex = makeStorageTex(DW, DH, GL_RGBA8, GL_LINEAR);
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

        if (f == targetFrame) {
            // Also produce base single-layer depth for exact comparison
            require(gpu.run(normDepth.data(), guideTex, depthBaseTex, DW, DH, shift, 16.f / 9.f,
                            &tp, 0, 0, true, DisparityPreset::standard(), false), "base run failed");
            // Restore temporal slot? Re-run LDI right after on same frame with ldiReset=false
        }
        require(gpu.run(normDepth.data(), guideTex, depthLdiTex, DW, DH, shift, 16.f / 9.f,
                        &tp, 0, 0, true, DisparityPreset::standard(), true, 0, bgTex, fgTex),
                "ldi run failed");
    }

    // Upsample smallRgba -> movieTex (1920x1080 bilinear) for stereo2d rendering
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

        // Verify d_base (R channel) in packed uLdiCtrl equals baseline depthBaseTex R channel!
        auto ctrlData = readTexRgba16f(depthLdiTex, DW, DH);
        auto baseDData = readTexRgba16f(depthBaseTex, DW, DH);
        float maxDBaseDiff = 0.f;
        int activeCtrl = 0;
        for (int i = 0; i < DW * DH; ++i) {
            maxDBaseDiff = std::max(maxDBaseDiff, std::abs(ctrlData[i * 4 + 0] - baseDData[i * 4 + 0]));
            if (ctrlData[i * 4 + 3] >= 0.03f) ++activeCtrl;
        }
        require(maxDBaseDiff < 1e-4f, "Packed uLdiCtrl.r diverged from baseline d_base");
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
        require(maxSpanL <= 14, "uBandRange pruned search span too wide");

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
        std::printf("PASS [2] OOB 100.0%% byte-exact (%d/%d), band=%.1f%%, meanSpan=%.2f maxSpan=%d, dBaseErr=%.1e\n",
                    oobCount - oobDiff, oobCount, 100.0 * activeRangeL / double(DW * DH),
                    sumSpanL / std::max(1, activeRangeL), maxSpanL, maxDBaseDiff);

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
        require(pctDrop >= 35.0, "LDI did not significantly reduce visible-BG drag MAE");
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

    glDeleteTextures(1, &guideTex);
    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthBaseTex);
    glDeleteTextures(1, &depthLdiTex);
    glDeleteTextures(1, &bgTex);
    glDeleteTextures(1, &fgTex);
    glDeleteTextures(1, &rangeTex);
    glDeleteTextures(1, &overlayTex);

    std::printf("ALL 6 LOCAL LDI GLES 3.1 GPU TESTS PASSED\n");
    return 0;
}
