// Standalone Mesa EGL + GLES 3.1 verification of the stereo2d JBU depth upsampler.
// Extracts the actual stereo2d shader from player/native/video.h at runtime and
// compares it against the same pipeline using plain bilinear depth sampling.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
        char buf[128];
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
    return text.substr(b, e - b);
}

void replaceOnce(std::string& text, const std::string& from, const std::string& to) {
    size_t pos = text.find(from);
    require(pos != std::string::npos, "Expected shader token missing: " + from);
    text.replace(pos, from.size(), to);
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
#ifndef __ANDROID__
    auto getPlatformDisplay = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYPROC>(
        eglGetProcAddress("eglGetPlatformDisplay"));
    if (getPlatformDisplay) {
        dpy = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    }
#endif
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
    GLint glesMajor = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &glesMajor);
    require(glesMajor >= 3, "GLES 3 context required");
    std::printf("GL_RENDERER=%s GL_VERSION=%s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
}

GLuint createTexture2D(int w, int h, GLenum internalFmt, GLenum format, GLenum type,
                       const void* data) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, internalFmt, w, h, 0, format, type, data);
    checkGl("glTexImage2D");
    return tex;
}

GLuint createDepthTex(int w, int h, const std::vector<float>& depth) {
    std::vector<float> rgba(size_t(w) * size_t(h) * 4, 1.0f);
    for (size_t i = 0; i < depth.size(); ++i) rgba[i * 4] = depth[i];
    return createTexture2D(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, rgba.data());
}

struct Target {
    GLuint fbo = 0, tex = 0;
    Target(int w, int h) {
        tex = createTexture2D(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
                "Incomplete render target FBO");
    }
    ~Target() {
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
    }
};

GLuint guidedProgram(std::string fs) {
    fs.insert(fs.find('\n')+1,"#define PILI_GUIDED_EYES 1\n");
    return buildProgram(fs);
}

std::vector<uint8_t> renderStereo(GLuint prog, int eyeW, int eyeH, int eyes, GLuint movie,
                                  GLuint depth, float offset, float convBase = 0.f,
                                  float hpX = 0.f, float hpY = 0.f, bool cached=false, GLuint guided=0) {
    const int outW = eyeW * eyes, outH = eyeH;
    Target target(outW, outH);
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, movie);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, depth);
    glUniform1i(glGetUniformLocation(prog, "movie"), 0);
    glUniform1i(glGetUniformLocation(prog, "depthMap"), 1);
    glUniform1f(glGetUniformLocation(prog, "offset"), offset);
    glUniform1f(glGetUniformLocation(prog, "convBase"), convBase);
    glUniform1i(glGetUniformLocation(prog, "sbs"), 0);
    glUniform4f(glGetUniformLocation(prog, "sourceRect"), 0.f, 0.f, 1.f, 1.f);
    glUniform1i(glGetUniformLocation(prog, "edgeMode"), 0);
    glUniform1f(glGetUniformLocation(prog, "fadeStrength"), 0.16f);
    glUniform2f(glGetUniformLocation(prog, "headParallax"), hpX, hpY);

    std::vector<uint8_t> raw(size_t(outW) * size_t(outH) * 4);
    GLuint guide=0;
    if(cached){
        glActiveTexture(GL_TEXTURE6);
        guide=createTexture2D(960,536,GL_RGBA16F,GL_RGBA,GL_FLOAT,nullptr);
        glBindTexture(GL_TEXTURE_2D,0);
        glUniform1i(glGetUniformLocation(prog,"guide"),6);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,guide,0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"stereo guide framebuffer");
        glUniform1i(glGetUniformLocation(prog,"guideMode"),1);
        glViewport(0,0,960,536);
        glDrawArrays(GL_TRIANGLES,0,3);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,target.tex,0);
        glBindTexture(GL_TEXTURE_2D,guide);
        glActiveTexture(GL_TEXTURE0);
    }
    if(guided){
        prog=guided;
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog,"movie"),0);
        glUniform1i(glGetUniformLocation(prog,"guide"),6);
        glUniform1f(glGetUniformLocation(prog,"offset"),offset);
        glUniform1f(glGetUniformLocation(prog,"convBase"),convBase);
        glUniform4f(glGetUniformLocation(prog,"sourceRect"),0.f,0.f,1.f,1.f);
        glUniform2f(glGetUniformLocation(prog,"headParallax"),hpX,hpY);
    }else glUniform1i(glGetUniformLocation(prog,"guideMode"),cached?2:0);
    for (int eye = 0; eye < eyes; ++eye) {
        glViewport(eye * eyeW, 0, eyeW, eyeH);
        glUniform1i(glGetUniformLocation(prog, "eye"), eye);
        glUniform2f(glGetUniformLocation(prog, "eyeOrigin"), float(eye * eyeW), 0.f);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glReadPixels(0, 0, outW, outH, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
    glDeleteTextures(1,&guide);
    checkGl("renderStereo readPixels");

    std::vector<uint8_t> flipped(raw.size());
    const size_t stride = size_t(outW) * 4;
    for (int y = 0; y < outH; ++y) {
        std::copy_n(raw.data() + size_t(outH - 1 - y) * stride, stride, flipped.data() + size_t(y) * stride);
    }
    return flipped;
}

struct DxStats {
    int foldPairs = 0;
    int extremePairs = 0;
    double minDx = 1.0;
    double maxDx = 1.0;
};

DxStats measureDx(const std::vector<uint8_t>& audit, int eyeW, int eyeH) {
    DxStats s;
    s.minDx = 1e9;
    s.maxDx = -1e9;
    const int fullW = eyeW * 2;
    for (int eye = 0; eye < 2; ++eye) {
        const int xBase = eye * eyeW;
        for (int y = 0; y < eyeH; ++y) {
            for (int x = 0; x < eyeW - 1; ++x) {
                const size_t i0 = (size_t(y) * fullW + size_t(xBase + x)) * 4;
                const size_t i1 = i0 + 4;
                const int code0 = int(audit[i0 + 1]) * 256 + int(audit[i0 + 2]);
                const int code1 = int(audit[i1 + 1]) * 256 + int(audit[i1 + 2]);
                const double dx = double(code1 - code0) * (double(eyeW) / 655350.0) + 1.0;
                if (audit[i0 + 3] != 255 || audit[i1 + 3] != 255) continue;
                s.minDx = std::min(s.minDx, dx);
                s.maxDx = std::max(s.maxDx, dx);
                if (dx < -0.005) ++s.foldPairs;
                if (dx < 0.5 || dx > 2.0) ++s.extremePairs;
            }
        }
    }
    return s;
}

double meanTransitionWidth20to80(const std::vector<double>& disp, int eyeW, int eyeH,
                                 double vCenter, double halfWindowV, int marginX) {
    const int yc = int(std::lround(vCenter * eyeH));
    const int halfWin = int(std::lround(halfWindowV * eyeH));
    const int y0 = std::max(2, yc - halfWin), y1 = std::min(eyeH - 3, yc + halfWin);
    double sumWidth = 0.0;
    int used = 0;
    for (int x = marginX; x < eyeW - marginX; x += 3) {
        double lo = 1e9, hi = -1e9;
        for (int y = y0; y <= y1; ++y) {
            const double v = disp[size_t(y) * size_t(eyeW) + size_t(x)];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const double span = hi - lo;
        if (span < 1e-6) continue;
        const double t20 = lo + 0.2 * span, t80 = lo + 0.8 * span;
        double cross20 = -1.0, cross80 = -1.0;
        for (int y = y0; y < y1; ++y) {
            const double a = disp[size_t(y) * size_t(eyeW) + size_t(x)];
            const double b = disp[size_t(y + 1) * size_t(eyeW) + size_t(x)];
            if (cross20 < 0.0 && ((a - t20) * (b - t20) <= 0.0) && a != b) {
                cross20 = double(y) + (t20 - a) / (b - a);
            }
            if (cross80 < 0.0 && ((a - t80) * (b - t80) <= 0.0) && a != b) {
                cross80 = double(y) + (t80 - a) / (b - a);
            }
        }
        if (cross20 >= 0.0 && cross80 >= 0.0) {
            sumWidth += std::abs(cross80 - cross20);
            ++used;
        }
    }
    require(used > 50, "Too few valid transition columns measured");
    return sumWidth / double(used);
}

std::vector<double> disparityField(const std::vector<uint8_t>& audit, int eyeW, int eyeH) {
    std::vector<double> disp(size_t(eyeW) * size_t(eyeH), 0.0);
    for (int y = 0; y < eyeH; ++y) {
        for (int x = 0; x < eyeW; ++x) {
            const size_t i = (size_t(y) * size_t(2 * eyeW) + size_t(x)) * 4;
            const int code = int(audit[i + 1]) * 256 + int(audit[i + 2]);
            const double uvX = (double(x) + 0.5) / double(eyeW);
            const double finalX = uvX + (double(code) / 65535.0 - 0.5) / 10.0;
            disp[size_t(y) * size_t(eyeW) + size_t(x)] = finalX - uvX;
        }
    }
    return disp;
}

std::string makeAuditSource(std::string fs) {
    replaceOnce(fs, "color=vec4(outRgb,1.);",
                "float code=floor(clamp(.5+10.*(finalX-uv.x),0.,1.)*65535.+.5);"
                "color=vec4(0.,floor(code/256.)/255.,mod(code,256.)/255.,edgeMask);");
    return fs;
}

void testHighResEdges(const std::string& jbuFs) {
    constexpr int kMovieW = 1920, kMovieH = 1080;
    constexpr int kDepthW = 518, kDepthH = 294;
    constexpr int kW = 1920, kH = 1080;

    const std::string jbuCall = "sampleDepthJbu(vec2(clamp(finalX, rect.x, rect.x + rect.z), clamp(finalY, rect.y, rect.y + rect.w)), absOff)";
    require(jbuFs.find(jbuCall) != std::string::npos, "JBU call missing from stereo2d loop");
    std::string bilinearFs = jbuFs;
    replaceOnce(bilinearFs, jbuCall, "texture(depthMap,vec2(clamp(finalX,rect.x,rect.x + rect.z),p.y)).r");

    GLuint jbuProg = buildProgram(jbuFs);
    GLuint bilinProg = buildProgram(bilinearFs);
    GLuint jbuAudit = buildProgram(makeAuditSource(jbuFs));
    GLuint bilinAudit = buildProgram(makeAuditSource(bilinearFs));

    struct Case {
        const char* name;
        double slopeUv;
        float offset;
        double dLo, dHi;
        double minReduction;
    };
    // Vertical-only slope-safe JBU narrows horizontal edges strongly; diagonal narrowing is milder.
    const Case cases[] = {
        {"Horizontal high-res edge", 0.0, 0.040f, 0.42, 0.64, 0.25},
        {"Diagonal high-res edge (26 deg)", 0.5, 0.001f, 0.42, 0.64, 0.25},
        {"Diagonal high-res edge (45 deg)", 1.0, 0.0008f, 0.42, 0.64, 0.15},
    };

    for (const Case& c : cases) {
        std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
        for (int y = 0; y < kMovieH; ++y) {
            const double v = (double(y) + 0.5) / double(kMovieH);
            for (int x = 0; x < kMovieW; ++x) {
                const double u = (double(x) + 0.5) / double(kMovieW);
                const double edgeV = 0.5 + c.slopeUv * (u - 0.5);
                const bool fg = v < edgeV;
                const size_t idx = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                movie[idx] = fg ? 218 : 28;
                movie[idx + 1] = fg ? 62 : 142;
                movie[idx + 2] = fg ? 44 : 198;
                movie[idx + 3] = 255;
            }
        }
        // Sharp depth silhouette on the 518x294 grid: one depth texel spans ~3.71 movie pixels.
        std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);
        for (int j = 0; j < kDepthH; ++j) {
            const double v = (double(j) + 0.5) / double(kDepthH);
            for (int i = 0; i < kDepthW; ++i) {
                const double u = (double(i) + 0.5) / double(kDepthW);
                const double edgeV = 0.5 + c.slopeUv * (u - 0.5);
                depth[size_t(j) * size_t(kDepthW) + size_t(i)] = (v < edgeV) ? float(c.dHi) : float(c.dLo);
            }
        }

        GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
        GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);

        auto jbuAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, c.offset);
        auto baseAud = renderStereo(bilinAudit, kW, kH, 2, movieTex, depthTex, c.offset);

        auto jbuDisp = disparityField(jbuAud, kW, kH);
        auto baseDisp = disparityField(baseAud, kW, kH);
        const double jbuW = meanTransitionWidth20to80(jbuDisp, kW, kH, 0.5, 0.06, kW / 8);
        const double baseW = meanTransitionWidth20to80(baseDisp, kW, kH, 0.5, 0.06, kW / 8);
        const double reduction = (baseW - jbuW) / baseW;
        DxStats jbuDx = measureDx(jbuAud, kW, kH);

        std::printf("[Test1 %s] 20-80%% disp transition: bilinear=%.3fpx JBU=%.3fpx narrower=%.1f%%\n",
                    c.name, baseW, jbuW, 100.0 * reduction);
        std::printf("           JBU dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    jbuDx.minDx, jbuDx.maxDx, jbuDx.foldPairs, jbuDx.extremePairs);

        require(reduction >= c.minReduction, std::string(c.name) + ": JBU disparity transition narrowing below threshold");
        require(jbuDx.foldPairs == 0, std::string(c.name) + ": horizontal foldovers detected");
        require(jbuDx.extremePairs == 0, std::string(c.name) + ": extreme step pairs detected");

        glDeleteTextures(1, &movieTex);
        glDeleteTextures(1, &depthTex);
    }

    // Steep max-Lipschitz horizontal cliff: offset = 0.030, dx = 0.42.
    {
        constexpr float kOffset = 0.030f;
        const float dxDepth = 0.42f / (kOffset * float(kDepthW));
        std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
        for (int y = 0; y < kMovieH; ++y) {
            for (int x = 0; x < kMovieW; ++x) {
                const double u = (double(x) + 0.5) / double(kMovieW);
                const bool fg = (u > 0.33 && u < 0.66);
                const size_t idx = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                movie[idx] = fg ? 225 : 40;
                movie[idx + 1] = fg ? 120 : 90;
                movie[idx + 2] = fg ? 50 : 170;
                movie[idx + 3] = 255;
            }
        }
        std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);
        for (int j = 0; j < kDepthH; ++j) {
            for (int i = 0; i < kDepthW; ++i) {
                const float u = (float(i) + 0.5f) / float(kDepthW);
                float distTexels = 0.f;
                if (u < 0.33f) distTexels = (0.33f - u) * float(kDepthW);
                else if (u > 0.66f) distTexels = (u - 0.66f) * float(kDepthW);
                const float falloff = std::min(distTexels, 26.0f) * dxDepth;
                depth[size_t(j) * size_t(kDepthW) + size_t(i)] = 0.80f - falloff;
            }
        }
        GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
        GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);
        auto jbuAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, kOffset);
        DxStats jbuDx = measureDx(jbuAud, kW, kH);
        std::printf("[Test2 Max-Lipschitz cliff offset=0.030 dx=0.42] JBU dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    jbuDx.minDx, jbuDx.maxDx, jbuDx.foldPairs, jbuDx.extremePairs);
        require(jbuDx.foldPairs == 0, "Test2: horizontal foldovers on max-Lipschitz cliff");
        require(jbuDx.extremePairs == 0, "Test2: extreme pairs on max-Lipschitz cliff");
        glDeleteTextures(1, &movieTex);
        glDeleteTextures(1, &depthTex);
    }

    glDeleteProgram(jbuProg);
    glDeleteProgram(bilinProg);
    glDeleteProgram(jbuAudit);
    glDeleteProgram(bilinAudit);
}

std::vector<uint8_t> renderMid(GLuint prog, int eyeW, int eyeH, GLuint A, GLuint B,
                               GLuint DA, GLuint DB, GLuint F, GLuint R, float offset, bool cached=false, GLuint prediction=0, GLuint guided=0, float phase=.5f);

void testRealisticDiagonalStress(const std::string& jbuFs, const std::string& midFs) {
    constexpr int kMovieW = 1920, kMovieH = 1080;
    constexpr int kDepthW = 518, kDepthH = 294;
    constexpr int kW = 1920, kH = 1080;
    constexpr int kFlowW = 120, kFlowH = 67;
    const double kPi = 3.14159265358979323846;

    std::string midAuditFs = makeAuditSource(midFs);
    GLuint jbuAudit = buildProgram(makeAuditSource(jbuFs));
    GLuint midAudit = buildProgram(midAuditFs);

    struct StressCase {
        const char* name;
        double angleDeg;
        float offset;
        double baseSlope;
        bool noisyChecker;
        bool testPair;
    };
    const StressCase cases[] = {
        {"Diagonal 15deg off=0.035", 15.0, 0.035f, 0.35, false, false},
        {"Diagonal 15deg off=0.040", 15.0, 0.040f, 0.35, false, false},
        {"Diagonal 26deg off=0.035", 26.0, 0.035f, 0.35, false, true},
        {"Diagonal 26deg off=0.040", 26.0, 0.040f, 0.35, false, true},
        {"Diagonal 45deg off=0.035", 45.0, 0.035f, 0.35, false, false},
        {"Diagonal 45deg off=0.040", 45.0, 0.040f, 0.35, false, true},
        {"Steep noisy checker/diag 32deg off=0.040", 32.0, 0.040f, 0.42, true, true},
        {"Steep noisy checker/diag 58deg off=0.035", 58.0, 0.035f, 0.42, true, false},
    };

    for (const StressCase& c : cases) {
        const double slopeUv = std::tan(c.angleDeg * kPi / 180.0);
        const double dLo = 0.42, dHi = 0.64;
        const double halfW = double(c.offset) * (dHi - dLo) * slopeUv / (2.0 * c.baseSlope);

        std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
        for (int y = 0; y < kMovieH; ++y) {
            const double v = (double(y) + 0.5) / double(kMovieH);
            for (int x = 0; x < kMovieW; ++x) {
                const double u = (double(x) + 0.5) / double(kMovieW);
                const double edgeV = 0.5 + slopeUv * (u - 0.5);
                const bool fg = v < edgeV;
                size_t idx = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                if (c.noisyChecker) {
                    const uint32_t h = uint32_t(x) * 1664525u + uint32_t(y) * 1013904223u;
                    const int noise = int((h >> 24) & 63u) - 31;
                    const int check = ((x / 3 + y / 5) % 2 == 0) ? 28 : -28;
                    const int diag = (((x + 2 * y) / 7) % 2 == 0) ? 18 : -18;
                    movie[idx] = uint8_t(std::clamp((fg ? 214 : 34) + check + noise, 0, 255));
                    movie[idx + 1] = uint8_t(std::clamp((fg ? 58 : 148) + diag - noise / 2, 0, 255));
                    movie[idx + 2] = uint8_t(std::clamp((fg ? 46 : 202) - check + diag, 0, 255));
                } else {
                    movie[idx] = fg ? 218 : 28;
                    movie[idx + 1] = fg ? 62 : 142;
                    movie[idx + 2] = fg ? 44 : 198;
                }
                movie[idx + 3] = 255;
            }
        }

        std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);
        for (int j = 0; j < kDepthH; ++j) {
            const double v = (double(j) + 0.5) / double(kDepthH);
            for (int i = 0; i < kDepthW; ++i) {
                const double u = (double(i) + 0.5) / double(kDepthW);
                const double edgeV = 0.5 + slopeUv * (u - 0.5);
                const double t = std::clamp(0.5 + (edgeV - v) / (2.0 * halfW), 0.0, 1.0);
                depth[size_t(j) * size_t(kDepthW) + size_t(i)] = float(dLo + (dHi - dLo) * t);
            }
        }
        GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
        GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);
        auto jbuAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, c.offset);
        DxStats jbuDx = measureDx(jbuAud, kW, kH);
        const double jbuW = meanTransitionWidth20to80(disparityField(jbuAud, kW, kH), kW, kH, 0.5, 0.08, kW / 8);
        std::printf("[Stress %s] disp20-80=%.3fpx dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    c.name, jbuW, jbuDx.minDx, jbuDx.maxDx, jbuDx.foldPairs, jbuDx.extremePairs);
        require(jbuDx.foldPairs == 0, std::string("Stress ") + c.name + ": foldovers");
        require(jbuDx.extremePairs == 0, std::string("Stress ") + c.name + ": extreme step pairs");
        auto cachedAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, c.offset, 0.f, 0.f, 0.f, true);
        const auto cachedDx = measureDx(cachedAud, kW, kH);
        require(cachedDx.foldPairs == 0 && cachedDx.extremePairs == 0, std::string("Shared guide stress ") + c.name);
        if (c.testPair) {
            std::vector<float> flowF(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
            std::vector<float> flowR(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
            for (size_t i = 0; i < size_t(kFlowW) * size_t(kFlowH); ++i) {
                flowF[i * 4] = 1.5f; flowF[i * 4 + 1] = -0.75f;
                flowR[i * 4] = -1.5f; flowR[i * 4 + 1] = 0.75f;
            }
            std::vector<uint8_t> imgB(movie.begin(), movie.end());
            GLuint texB = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, imgB.data());
            GLuint dTexB = createDepthTex(kDepthW, kDepthH, depth);
            GLuint fTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowF.data());
            GLuint rTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowR.data());
            auto midAud = renderMid(midAudit, kW, kH, movieTex, texB, depthTex, dTexB, fTex, rTex, c.offset);
            DxStats midDx = measureDx(midAud, kW, kH);
            std::printf("           intermediate pair dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                        midDx.minDx, midDx.maxDx, midDx.foldPairs, midDx.extremePairs);
            require(midDx.foldPairs == 0, std::string("Stress pair ") + c.name + ": foldovers");
            require(midDx.extremePairs == 0, std::string("Stress pair ") + c.name + ": extreme step pairs");
            auto cachedMid = renderMid(midAudit, kW, kH, movieTex, texB, depthTex, dTexB, fTex, rTex, c.offset, true);
            const auto cachedMidDx = measureDx(cachedMid, kW, kH);
            require(cachedMidDx.foldPairs == 0 && cachedMidDx.extremePairs == 0, std::string("Shared midpoint stress ") + c.name);
            glDeleteTextures(1, &texB);
            glDeleteTextures(1, &dTexB);
            glDeleteTextures(1, &fTex);
            glDeleteTextures(1, &rTex);
        }
        glDeleteTextures(1, &depthTex);
        glDeleteTextures(1, &movieTex);
    }

    // Steep Lipschitz horizontal-slope ramps (dy=0.40 and 0.44 before JBU) at real offsets.
    for (float off : {0.035f, 0.040f}) {
        for (double dy : {0.40, 0.44}) {
            const double slopeUv = 0.5;
            const double halfW = double(off) * 0.22 * slopeUv / (2.0 * dy);
            std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
            for (int y = 0; y < kMovieH; ++y) {
                const double v = (double(y) + 0.5) / double(kMovieH);
                for (int x = 0; x < kMovieW; ++x) {
                    const double u = (double(x) + 0.5) / double(kMovieW);
                    const bool fg = v < 0.5 + slopeUv * (u - 0.5);
                    size_t i = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                    movie[i] = fg ? 218 : 28; movie[i + 1] = fg ? 62 : 142;
                    movie[i + 2] = fg ? 44 : 198; movie[i + 3] = 255;
                }
            }
            std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);
            for (int j = 0; j < kDepthH; ++j) {
                const double v = (double(j) + 0.5) / double(kDepthH);
                for (int i = 0; i < kDepthW; ++i) {
                    const double u = (double(i) + 0.5) / double(kDepthW);
                    const double edgeV = 0.5 + slopeUv * (u - 0.5);
                    const double t = std::clamp(0.5 + (edgeV - v) / (2.0 * halfW), 0.0, 1.0);
                    depth[size_t(j) * size_t(kDepthW) + size_t(i)] = float(0.42 + 0.22 * t);
                }
            }
            GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
            GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);
            auto aud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, off);
            DxStats dx = measureDx(aud, kW, kH);
            std::printf("[Stress Lipschitz dy=%.2f off=%.3f] dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                        dy, double(off), dx.minDx, dx.maxDx, dx.foldPairs, dx.extremePairs);
            require(dx.foldPairs == 0 && dx.extremePairs == 0, "Worst-case Lipschitz ramp produced fold/extreme pairs");
            glDeleteTextures(1, &movieTex);
            glDeleteTextures(1, &depthTex);
        }
    }

    glDeleteProgram(jbuAudit);
    glDeleteProgram(midAudit);
}

void testSilhouetteNoMicroWarp(const std::string& jbuFs, const std::string& midFs) {
    constexpr int kMovieW = 1920, kMovieH = 1080;
    constexpr int kDepthW = 518, kDepthH = 294;
    constexpr int kW = 1920, kH = 1080;
    constexpr int kFlowW = 120, kFlowH = 67;
    constexpr float kOffset = 0.035f;
    const double kPi = 3.14159265358979323846;

    GLuint jbuAudit = buildProgram(makeAuditSource(jbuFs));
    GLuint midAudit = buildProgram(makeAuditSource(midFs));

    struct SilCase {
        const char* name;
        double angleDeg;
        double baseSlope;  // max horizontal Lipschitz slope of depth ramp before JBU
    };
    const SilCase cases[] = {
        {"Steep diagonal 60deg high-contrast silhouette", 60.0, 0.40},
        {"High-contrast vertical RGB silhouette", 0.0, 0.35},
    };

    for (const SilCase& c : cases) {
        const double slopeUv = c.angleDeg == 0.0 ? 0.0 : std::tan(c.angleDeg * kPi / 180.0);
        const double halfW = c.angleDeg == 0.0
            ? double(kOffset) * (0.64 - 0.42) / (2.0 * c.baseSlope)
            : double(kOffset) * (0.64 - 0.42) * slopeUv / (2.0 * c.baseSlope);
        std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
        for (int y = 0; y < kMovieH; ++y) {
            const double v = (double(y) + 0.5) / double(kMovieH);
            for (int x = 0; x < kMovieW; ++x) {
                const double u = (double(x) + 0.5) / double(kMovieW);
                const bool fg = c.angleDeg == 0.0 ? (u < 0.5)
                                                  : (v < 0.5 + slopeUv * (u - 0.5));
                const size_t i = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                movie[i] = fg ? 230 : 18;
                movie[i + 1] = fg ? 200 : 24;
                movie[i + 2] = fg ? 60 : 210;
                movie[i + 3] = 255;
            }
        }
        std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.42f);
        for (int j = 0; j < kDepthH; ++j) {
            const double v = (double(j) + 0.5) / double(kDepthH);
            for (int i = 0; i < kDepthW; ++i) {
                const double u = (double(i) + 0.5) / double(kDepthW);
                float d = 0.42f;
                if (c.angleDeg == 0.0) {
                    const double t = std::clamp(0.5 + (0.5 - u) / (2.0 * halfW), 0.0, 1.0);
                    d = float(0.42 + 0.22 * t);
                } else {
                    const double edgeV = 0.5 + slopeUv * (u - 0.5);
                    const double t = std::clamp(0.5 + (edgeV - v) / (2.0 * halfW), 0.0, 1.0);
                    d = float(0.42 + 0.22 * t);
                }
                depth[size_t(j) * size_t(kDepthW) + size_t(i)] = d;
            }
        }
        GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
        GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);

        auto jbuAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, kOffset);
        DxStats jbuDx = measureDx(jbuAud, kW, kH);
        std::printf("[Test-Silhouette %s stereo2d off=0.035] dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    c.name, jbuDx.minDx, jbuDx.maxDx, jbuDx.foldPairs, jbuDx.extremePairs);
        require(jbuDx.foldPairs == 0, std::string(c.name) + ": stereo2d foldovers");
        require(jbuDx.extremePairs == 0, std::string(c.name) + ": stereo2d extreme pairs");
        require(jbuDx.minDx >= 0.58, std::string(c.name) + ": stereo2d min_dx < 0.58 (micro-warping)");

        std::vector<float> flowF(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
        std::vector<float> flowR(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
        GLuint texB = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
        GLuint dTexB = createDepthTex(kDepthW, kDepthH, depth);
        GLuint fTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowF.data());
        GLuint rTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowR.data());
        auto midAud = renderMid(midAudit, kW, kH, movieTex, texB, depthTex, dTexB, fTex, rTex, kOffset);
        DxStats midDx = measureDx(midAud, kW, kH);
        std::printf("           intermediate pair dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    midDx.minDx, midDx.maxDx, midDx.foldPairs, midDx.extremePairs);
        require(midDx.foldPairs == 0, std::string(c.name) + ": intermediate foldovers");
        require(midDx.extremePairs == 0, std::string(c.name) + ": intermediate extreme pairs");
        require(midDx.minDx >= 0.58, std::string(c.name) + ": intermediate min_dx < 0.58 (micro-warping)");

        glDeleteTextures(1, &movieTex);
        glDeleteTextures(1, &depthTex);
        glDeleteTextures(1, &texB);
        glDeleteTextures(1, &dTexB);
        glDeleteTextures(1, &fTex);
        glDeleteTextures(1, &rTex);
    }

    glDeleteProgram(jbuAudit);
    glDeleteProgram(midAudit);
}

void test4kSource(const std::string& jbuFs) {
    GLint maxTex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
    require(maxTex >= 3840, "Device GL_MAX_TEXTURE_SIZE < 3840");

    std::string bilinearFs = jbuFs;
    replaceOnce(bilinearFs,
                "sampleDepthJbu(vec2(clamp(finalX, rect.x, rect.x + rect.z), clamp(finalY, rect.y, rect.y + rect.w)), absOff)",
                "texture(depthMap,vec2(clamp(finalX,rect.x,rect.x + rect.z),p.y)).r");

    constexpr int kW4 = 3840, kH4 = 2160;
    std::vector<uint8_t> movie(size_t(kW4) * size_t(kH4) * 4);
    for (int y = 0; y < kH4; ++y) {
        for (int x = 0; x < kW4; ++x) {
            const size_t i = (size_t(y) * size_t(kW4) + size_t(x)) * 4;
            const bool stripe = ((x / 2 + y / 4) % 2) == 0;
            const int base = stripe ? 205 : 48;
            movie[i] = uint8_t(base);
            movie[i + 1] = uint8_t(std::min(255, base + ((x % 8 < 4) ? 12 : -12)));
            movie[i + 2] = uint8_t(255 - base / 2);
            movie[i + 3] = 255;
        }
    }
    constexpr int kDW = 518, kDH = 294;
    std::vector<float> depth(size_t(kDW) * size_t(kDH), 0.5f);
    for (int j = 0; j < kDH; ++j) {
        for (int i = 0; i < kDW; ++i) {
            const double u = double(i) / double(kDW);
            // Mix of flat regions (fast path) and a sharp depth feature (full JBU path).
            depth[size_t(j) * size_t(kDW) + size_t(i)] = (u < 0.45 || u > 0.55) ? 0.62f : 0.38f;
        }
    }

    GLuint movieTex = createTexture2D(kW4, kH4, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
    GLint internalFmt = 0;
    glBindTexture(GL_TEXTURE_2D, movieTex);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &internalFmt);
    require(internalFmt == GL_RGBA8, "4K movie texture internal format must be GL_RGBA8");
    GLuint depthTex = createDepthTex(kDW, kDH, depth);

    GLuint jbuProg = buildProgram(jbuFs);
    GLuint baseProg = buildProgram(bilinearFs);

    auto render4k = [&](GLuint prog) {
        Target target(kW4, kH4);
        glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
        glClearColor(0.f, 0.f, 0.f, 0.f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, movieTex);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, depthTex);
        glUniform1i(glGetUniformLocation(prog, "movie"), 0);
        glUniform1i(glGetUniformLocation(prog, "depthMap"), 1);
        glUniform1f(glGetUniformLocation(prog, "offset"), 0.025f);
        glUniform1f(glGetUniformLocation(prog, "convBase"), 0.f);
        glUniform1i(glGetUniformLocation(prog, "sbs"), 0);
        glUniform4f(glGetUniformLocation(prog, "sourceRect"), 0.f, 0.f, 1.f, 1.f);
        glUniform1i(glGetUniformLocation(prog, "edgeMode"), 0);
        glUniform1f(glGetUniformLocation(prog, "fadeStrength"), 0.16f);
        glUniform1i(glGetUniformLocation(prog, "eye"), 0);
        glUniform2f(glGetUniformLocation(prog, "eyeOrigin"), 0.f, 0.f);
        glViewport(0, 0, kW4, kH4);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        std::vector<uint8_t> out(size_t(kW4) * size_t(kH4) * 4);
        glReadPixels(0, 0, kW4, kH4, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        checkGl("4K readPixels");
        return out;
    };

    auto hfEnergy = [&](const std::vector<uint8_t>& img) {
        double sum = 0.0;
        long long n = 0;
        for (int y = kH4 / 4; y < 3 * kH4 / 4; y += 2) {
            for (int x = kW4 / 4; x < 3 * kW4 / 4; x += 2) {
                const size_t i = (size_t(y) * size_t(kW4) + size_t(x)) * 4;
                const size_t l = i - 4, r = i + 4, u = i - size_t(kW4) * 4, d = i + size_t(kW4) * 4;
                const double c = double(img[i]) + double(img[i + 1]);
                sum += std::abs(4.0 * c - double(img[l]) - double(img[l + 1])
                                - double(img[r]) - double(img[r + 1])
                                - double(img[u]) - double(img[u + 1])
                                - double(img[d]) - double(img[d + 1]));
                ++n;
            }
        }
        return sum / double(n);
    };

    auto jbuOut = render4k(jbuProg);
    auto baseOut = render4k(baseProg);
    const double jbuHf = hfEnergy(jbuOut);
    const double baseHf = hfEnergy(baseOut);
    const double ratio = jbuHf / std::max(baseHf, 1e-6);
    std::printf("[Test3 4K GL_RGBA8] HF detail energy: bilinear=%.3f JBU=%.3f ratio=%.3f\n", baseHf, jbuHf, ratio);
    require(jbuHf > 20.0, "4K render lost high-frequency detail (flat/black output?)");
    require(ratio >= 0.85, "4K JBU output does not preserve crisp high-frequency detail");
    checkGl("4K stereo2d");

    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthTex);
    glDeleteProgram(jbuProg);
    glDeleteProgram(baseProg);
}

void testFlatNoiseStripes(const std::string& jbuFs) {
    constexpr int kMovieW = 1920, kMovieH = 1080;
    constexpr int kDepthW = 518, kDepthH = 294;
    constexpr int kW = 1920, kH = 1080;

    std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
    for (int y = 0; y < kMovieH; ++y) {
        for (int x = 0; x < kMovieW; ++x) {
            const size_t i = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
            movie[i] = 85;
            movie[i + 1] = uint8_t(90 + ((x % 8 == 0) ? 12 : 0));  // +12/255 subtle stripes
            movie[i + 2] = 120;
            movie[i + 3] = 255;
        }
    }
    std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);  // perfectly flat depth

    std::string bilinearFs = jbuFs;
    replaceOnce(bilinearFs,
                "sampleDepthJbu(vec2(clamp(finalX, rect.x, rect.x + rect.z), clamp(finalY, rect.y, rect.y + rect.w)), absOff)",
                "texture(depthMap,vec2(clamp(finalX,rect.x,rect.x + rect.z),p.y)).r");

    GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
    GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);
    GLuint jbuProg = buildProgram(jbuFs);
    GLuint baseProg = buildProgram(bilinearFs);
    GLuint jbuAudit = buildProgram(makeAuditSource(jbuFs));

    auto jbuImg = renderStereo(jbuProg, kW, kH, 2, movieTex, depthTex, 0.04f);
    auto baseImg = renderStereo(baseProg, kW, kH, 2, movieTex, depthTex, 0.04f);
    auto jbuAud = renderStereo(jbuAudit, kW, kH, 2, movieTex, depthTex, 0.04f);

    int maxDiff = 0;
    double sumDiff = 0.0;
    long long n = 0;
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < 2 * kW; ++x) {
            const size_t i = (size_t(y) * size_t(2 * kW) + size_t(x)) * 4;
            if (jbuAud[i + 3] != 255) continue;
            for (int k = 0; k < 3; ++k) {
                const int d = std::abs(int(jbuImg[i + k]) - int(baseImg[i + k]));
                maxDiff = std::max(maxDiff, d);
                sumDiff += double(d);
            }
            ++n;
        }
    }
    const double meanDiff = sumDiff / double(std::max<long long>(1, n * 3));
    DxStats dx = measureDx(jbuAud, kW, kH);
    std::printf("[Test4 Flat +12/255 stripes] max RGB diff vs bilinear=%d mean=%.4f gray levels, dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                maxDiff, meanDiff, dx.minDx, dx.maxDx, dx.foldPairs, dx.extremePairs);
    require(n > 1000000, "Too few interior pixels checked in flat noise test");
    require(maxDiff <= 1, "Flat background distortion exceeds 1 gray level");
    require(meanDiff <= 1.0, "Flat background mean distortion exceeds 1 gray level");
    require(dx.foldPairs == 0 && dx.extremePairs == 0, "Flat noise stripes introduced disparity distortion");

    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthTex);
    glDeleteProgram(jbuProg);
    glDeleteProgram(baseProg);
    glDeleteProgram(jbuAudit);
}

std::vector<uint8_t> renderMid(GLuint prog, int eyeW, int eyeH, GLuint A, GLuint B,
                               GLuint DA, GLuint DB, GLuint F, GLuint R, float offset, bool cached, GLuint prediction, GLuint guided, float phase) {
    const int outW = eyeW * 2, outH = eyeH;
    Target target(outW, outH);
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    const GLuint texes[6] = {A, B, DA, DB, F, R};
    const char* names[6] = {"A", "B", "DA", "DB", "F", "R"};
    for (int k = 0; k < 6; ++k) {
        glActiveTexture(GL_TEXTURE0 + k);
        glBindTexture(GL_TEXTURE_2D, texes[k]);
        glUniform1i(glGetUniformLocation(prog, names[k]), k);
    }
    glUniform1i(glGetUniformLocation(prog, "mid"), 1);
    glUniform1f(glGetUniformLocation(prog, "phaseBias"), 1.f-2.f*phase);
    glUniform1f(glGetUniformLocation(prog, "offset"), offset);
    glUniform1f(glGetUniformLocation(prog, "convBase"), 0.f);
    glUniform2f(glGetUniformLocation(prog, "invMovieSize"), 1.f / 1920.f, 1.f / 1080.f);
    glUniform2f(glGetUniformLocation(prog, "invFlowSize"), 1.f / 120.f, 1.f / 67.f);
    glUniform4f(glGetUniformLocation(prog, "sourceRect"), 0.f, 0.f, 1.f, 1.f);
    glUniform1i(glGetUniformLocation(prog, "edgeMode"), 0);
    glUniform1f(glGetUniformLocation(prog, "fadeStrength"), 0.16f);
    glUniform2f(glGetUniformLocation(prog, "headParallax"), 0.f, 0.f);

    std::vector<uint8_t> raw(size_t(outW) * size_t(outH) * 4);
    GLuint guide = 0;
    if (cached) {
        glActiveTexture(GL_TEXTURE6);
        guide = createTexture2D(960, 536, GL_RGBA16F, GL_RGBA, GL_FLOAT, nullptr);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUniform1i(glGetUniformLocation(prog, "guide"), 6);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, guide, 0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE, "guide framebuffer");
        glViewport(0, 0, 960, 536);
        if(prediction){
            glUseProgram(prediction);
            glUniform1f(glGetUniformLocation(prediction,"phaseBias"),1.f-2.f*phase);
            glUniform1i(glGetUniformLocation(prediction,"DA"),2);
            glUniform1i(glGetUniformLocation(prediction,"F"),4);
            glUniform1i(glGetUniformLocation(prediction,"R"),5);
        }else glUniform1i(glGetUniformLocation(prog, "mid"), 2);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUseProgram(prog);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target.tex, 0);
        glBindTexture(GL_TEXTURE_2D, guide);
        if(guided){
            prog=guided;
            glUseProgram(prog);
            glUniform1f(glGetUniformLocation(prog,"phaseBias"),1.f-2.f*phase);
            for(int k=0;k<4;++k)glUniform1i(glGetUniformLocation(prog,names[k]),k);
            glUniform1i(glGetUniformLocation(prog,"guide"),6);
            glUniform1f(glGetUniformLocation(prog,"offset"),offset);
            glUniform2f(glGetUniformLocation(prog,"invMovieSize"),1.f/1920.f,1.f/1080.f);
            glUniform4f(glGetUniformLocation(prog,"sourceRect"),0.f,0.f,1.f,1.f);
        }else glUniform1i(glGetUniformLocation(prog, "mid"), 3);
    }
    for (int eye = 0; eye < 2; ++eye) {
        glViewport(eye * eyeW, 0, eyeW, eyeH);
        glUniform1i(glGetUniformLocation(prog, "eye"), eye);
        glUniform2f(glGetUniformLocation(prog, "eyeOrigin"), float(eye * eyeW), 0.f);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glReadPixels(0, 0, outW, outH, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
    glDeleteTextures(1, &guide);
    checkGl("renderMid readPixels");

    std::vector<uint8_t> flipped(raw.size());
    const size_t stride = size_t(outW) * 4;
    for (int y = 0; y < outH; ++y) {
        std::copy_n(raw.data() + size_t(outH - 1 - y) * stride, stride, flipped.data() + size_t(y) * stride);
    }
    return flipped;
}

void testMotionInput(const std::string& fs){
    // Equal-luma red and green regions are indistinguishable in a plain
    // luma image. Only the motion input should acquire a visible edge.
    constexpr int w=960,h=8;
    std::vector<uint8_t> pixels(w*h*4,0);
    for(int i=0;i<w*h;++i){
        if(i%w<w/2)pixels[i*4]=200;
        else pixels[i*4+1]=59;
        pixels[i*4+3]=255;
    }
    const GLuint prog=buildProgram(fs);
    Target target(w,h);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    const GLuint movie=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    glUniform1i(glGetUniformLocation(prog,"src"),0);
    glViewport(0,0,w,h);
    for(int detail:{0,1,0}){
        glUniform1i(glGetUniformLocation(prog,"detail"),detail);
        glDrawArrays(GL_TRIANGLES,0,3);
        glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        checkGl("motion input");
        const int center=(h/2*w+w/2)*4;
        for(int dx:{-8,-1,0,8}){
            const int v=pixels[center+4*dx];
            const bool edge=detail && (dx==-1 || dx==0);
            require(edge?v>80:std::abs(v-42)<=2,"motion color edge or plain luma changed");
        }
    }
    glDeleteTextures(1,&movie);
    glDeleteProgram(prog);
}

void testShotBoundary(const std::string& midFs,const std::string& predictionFs) {
    constexpr int w=960, h=64, fw=120, fh=67;
    std::vector<uint8_t> oldShot(w*h*4), nextShot(w*h*4);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const int i=(y*w+x)*4;
        oldShot[i]=(x>=430&&x<494)?255:0;
        nextShot[i+1]=255; // Green must never leak backwards across a cut.
        oldShot[i+3]=nextShot[i+3]=255;
    }
    const GLuint a=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,oldShot.data());
    const GLuint b=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,nextShot.data());
    const GLuint depth=createDepthTex(64,32,std::vector<float>(64*32,.5f));
    std::vector<float> flow(fw*fh*4,0.f);
    for(int i=0;i<fw*fh;++i)flow[4*i]=8.f;
    const GLuint f=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,flow.data());
    for(int i=0;i<fw*fh;++i)flow[4*i]=-8.f;
    const GLuint r=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,flow.data());
    const GLuint prog=buildProgram(midFs);
    const GLuint prediction=buildProgram(predictionFs);
    const auto guided=guidedProgram(midFs);
    for(float phase:{.25f,.5f,.75f})for(bool consistent:{false,true}){
        const auto out=renderMid(prog,w,h,a,b,depth,depth,f,consistent?r:f,.02f,true,prediction,guided,phase);
        for(int eye=0;eye<2;++eye){
            double sum=0,weighted=0;
            for(int x=0;x<w;++x){
                const int i=((h/2)*2*w+eye*w+x)*4;
                require(out[i+1]<=1,"next shot leaked into the predicted frame");
                if(out[i]>128){++sum;weighted+=x;}
            }
            const double expected=461.5+(consistent?8.*phase:0.);
            require(sum==64&&std::abs(weighted/sum-expected)<.1,
                    "variable-step prediction or inconsistent-flow rejection failed");
        }
    }
    // A is translated by eight pixels. A constant green channel added in B
    // independently checks the temporal color weight, including fallback GL.
    for(int i=0;i<w*h;++i){
        nextShot[4*i]=(i%w>=438&&i%w<502)?255:0;
        nextShot[4*i+1]=200;
    }
    GLuint shifted=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,nextShot.data());
    for(float phase:{.25f,.5f,.75f})for(int variant=0;variant<3;++variant){
        auto out=renderMid(prog,w,h,a,shifted,depth,depth,f,r,.02f,variant!=0,0,variant==2?guided:0,phase);
        for(int eye=0;eye<2;++eye){
            const int row=((h/2)*2*w+eye*w)*4;
            for(int x=400;x<530;++x){
                const int expected=x>=430+8*phase&&x<494+8*phase?255:0;
                require(std::abs(int(out[row+x*4])-expected)<=2,"wrong interpolated edge position");
                require(std::abs(out[row+x*4+1]-200*phase)<=2,"incorrect frame weight");
            }
        }
    }
    // At the frame boundary only the in-bounds sample is visible.
    const auto flat=renderMid(prog,w,h,a,shifted,depth,depth,f,r,0.f);
    for(int eye=0;eye<2;++eye){
        const int row=((h/2)*2*w+eye*w)*4;
        require(flat[row+1]==200 && flat[row+(w-1)*4+1]==0,"clamped screen edge leaked into motion");
    }
    // A three-pixel stroke is narrower than an eight-pixel flow block.
    // It can stay fixed over a pan or be part of the moving background.
    // Keep both cases so holding all unchanged centers cannot pass.
    for(int speed:{0,8}){
        auto stroke=[&](int t){
            std::vector<uint8_t> pixels(w*h*4,255);
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const int u=x-8*t,dx=x-420-speed*t;
                const int pattern=(u/5*19+y/4*23+(u/7-y)*3619u)%59;
                const int tone=dx>=0 && dx<3?234:dx>=-2 && dx<5?15:62+pattern;
                std::fill_n(&pixels[4*(y*w+x)],3,uint8_t(tone));
            }
            return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        };
        const GLuint frames[]={stroke(0),stroke(1)};
        for(float phase:{.25f,.5f,.75f}){
            const auto out=renderMid(prog,w,h,frames[0],frames[1],depth,depth,f,r,.02f,true,0,guided,phase);
            const int start=420+int(phase*speed);
            for(int eye=0;eye<2;++eye){
                int missing=0,ghost=0;
                for(int y=0;y<h;++y)for(int x=400;x<450;++x){
                    const int value=out[4*(y*2*w+eye*w+x)];
                    if(x>=start && x<start+3)missing+=value<185;
                    else ghost+=value>160;
                }
                require(missing<h/4 && ghost<h/2,"fixed or moving thin stroke was lost or doubled");
            }
        }
        glDeleteTextures(2,frames);
    }
    glDeleteTextures(1,&shifted);
    glDeleteProgram(guided);
    const GLuint textures[]={a,b,depth,f,r};
    glDeleteTextures(5,textures);
    glDeleteProgram(prediction);
    glDeleteProgram(prog);
    std::puts("PASS both eyes, fractional motion/weights, no cross-shot blend, flow rejection");
}

// A vertical silhouette between motion blocks can still own its last
// pixel even when both block centres already see the background.
void testVerticalReveal(GLuint prog,GLuint guided){
    constexpr int w=96,h=536,fw=120,fh=h/8;
    for(int direction:{1,-1}){
        const int fg=24*direction,bg=-8*direction;
        auto front=[&](int y,float t){return y>=182+fg*t && y<354+fg*t;};
        GLuint frames[2],depths[2],flows[2];
        for(int t:{0,1}){
            std::vector<uint8_t> rgba(4*w*h,255);
            std::vector<float> depth(w*h),flow(4*fw*fh);
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const int i=y*w+x;
                const bool near=front(y,t);
                rgba[i*4]=near?206:36;
                rgba[i*4+1]=near?79:82+((x+3*(y-t*bg)+1000)*3)%47;
                rgba[i*4+2]=near?52:198;
                depth[i]=.71f+std::clamp(.013f*(86.f-std::abs(y+.5f-268.f-t*fg)),-.14f,.14f);
            }
            for(int i=0;i<fw*fh;++i)flow[i*4+1]=(front(i/fw*8+4,t)?fg:bg)*(t?-1:1);
            frames[t]=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
            depths[t]=createDepthTex(w,h,depth);
            flows[t]=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,flow.data());
        }
        for(float t:{.25f,.5f,.75f}){
            const auto out=renderMid(prog,w,h,frames[0],frames[1],depths[0],depths[1],
                                     flows[0],flows[1],.02f,true,0,guided,t);
            for(int eye:{0,1})for(int y=100;y<440;++y)for(int x=8;x<w-8;++x){
                const auto i=4*((2*y+eye)*w+x);
                const int expected=front(y,t)?206:36;
                require(std::abs(int(out[i])-expected)<=24,"vertical motion mixed the foreground and background");
            }
        }
        glDeleteTextures(2,frames);glDeleteTextures(2,depths);glDeleteTextures(2,flows);
    }
    std::puts("PASS vertical reveal preserves the last foreground row in both eyes");
}

// Render the true intermediate scene independently. The two ends of a
// moving bar expose different parts of a counter-moving, textured backdrop.
void testMovingLayers(const std::string& midFs,const std::string& stereoFs){
    constexpr int w=960,h=48,fw=w/8,fh=67;
    const auto prog=buildProgram(midFs),guided=guidedProgram(midFs),real=buildProgram(stereoFs);
    testVerticalReveal(prog,guided);
    const auto audit=buildProgram(makeAuditSource(midFs));
    for(bool textured:{false,true})for(int direction:{1,-1}){
        const int fg=direction*24,bg=-direction*8;
        double textureError=0.;
        int bandPixels=0,wrongLayer=0;
        auto bar=[&](int x,float t){return x>=352+t*fg && x<552+t*fg;};
        auto picture=[&](float t){
            std::vector<uint8_t> pixels(w*h*4);
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                int i=4*(y*w+x);
                const bool front=bar(x,t);
                const int u=x-int(t*(front?fg:bg));
                const int pattern=((u+3*y)&16)?20:0;
                pixels[i]=front?206:36;
                // A non-repeating background makes a wrong track visible
                // even if it happens to have the correct foreground color.
                pixels[i+1]=textured?(front?79:82+((u+3*y+1000)*3)%47):94+pattern;
                pixels[i+2]=front?52:198;
                pixels[i+3]=255;
            }
            return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        };
        auto depth=[&](float t){
            std::vector<float> z(w*h);
            for(int i=0;i<w*h;++i){
                // A continuous input ramp within the stereo slope limit.
                const float u=float(i%w)+.5f-t*fg;
                const float dist=std::min(u-352.f,552.f-u);
                z[i]=textured?.71f+std::clamp(dist*.015f,-.14f,.14f):
                     direction<0?.5f:.5f+std::clamp(dist*.016f,-.08f,.08f);
            }
            return createDepthTex(w,h,z);
        };
        auto flow=[&](bool reverse){
            std::vector<float> field(fw*fh*4,0.f);
            for(int i=0;i<fw*fh;++i){
                const int u=(i%fw)*8+4;
                field[i*4]=(bar(u,reverse?1.f:0.f)?fg:bg)*(reverse?-1.f:1.f);
            }
            return createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,field.data());
        };
        const GLuint a=picture(0),b=picture(1),da=depth(0),db=depth(1),f=flow(false),r=flow(true);
        for(float phase:{0.f,.25f,.5f,.75f,1.f}){
            const GLuint truth=picture(phase),z=depth(phase);
            const auto ref=renderStereo(real,w,h,2,truth,z,.02f,0,0,0,true);
            const auto out=renderMid(prog,w,h,a,b,da,db,f,r,.02f,true,0,guided,phase);
            const auto reverse=renderMid(prog,w,h,b,a,db,da,r,f,.02f,true,0,guided,1.f-phase);
            const auto warp=renderMid(audit,w,h,a,b,da,db,f,r,.02f,true,0,0,phase);
            require(measureDx(warp,w,h).foldPairs==0,"motion introduced a stereo foldover");
            for(int eye=0;eye<2;++eye){
                int bad=0,different=0;
                for(int y=0;y<h;++y)for(int x=300;x<604;++x){
                    const int i=(y*2*w+eye*w+x)*4;
                    const int error=std::max(std::abs(out[i]-ref[i]),std::abs(out[i+2]-ref[i+2]));
                    bad+=error>=48;
                    if(textured && phase>0 && phase<1 &&
                       std::min(std::abs(x-352-phase*fg),std::abs(x-552-phase*fg))<=35){
                        ++bandPixels;
                        wrongLayer+=error>24;
                        textureError+=std::abs(out[i+1]-ref[i+1]);
                    }
                    different+=std::max(std::abs(out[i]-reverse[i]),std::abs(out[i+2]-reverse[i+2]))>=48;
                }
                const bool endpoint=phase==0.f || phase==1.f;
                require(bad<=(endpoint?0:6*h),"moving silhouette left a double edge: "+std::to_string(bad/h)+" px");
                require(different<=h,"reversing motion changed the visible layer");
            }
            glDeleteTextures(1,&truth);glDeleteTextures(1,&z);
        }
        if(textured){
            std::printf("[Reveal %d] texture MAE %.3f, cross-layer %.3f%%\n",direction,
                        textureError/bandPixels,100.*wrongLayer/bandPixels);
            require(textureError/bandPixels<4.8,"revealed background sampled the wrong texture");
            require(wrongLayer*100<bandPixels,"motion mixing sampled the occluder");
        }
        const GLuint textures[]={a,b,da,db,f,r};
        glDeleteTextures(6,textures);
    }
    glDeleteProgram(prog);glDeleteProgram(guided);glDeleteProgram(real);glDeleteProgram(audit);
    std::puts("PASS moving occlusion in both directions and eyes, with and without depth contrast");
}

void testIntermediateJbuParity(const std::string& midFs, const std::string& stereoFs) {
    GLuint realProg = buildProgram(stereoFs);
    GLuint guidedReal=guidedProgram(stereoFs), guidedMid=guidedProgram(midFs);
    constexpr int kMovieW = 1920, kMovieH = 1080;
    constexpr int kDepthW = 518, kDepthH = 294;
    constexpr int kW = 1920, kH = 1080;
    constexpr int kFlowW = 120, kFlowH = 67;

    std::string bilinearFs = midFs;
    replaceOnce(bilinearFs,
                "float dA = safeDepth(sampleDepthJbuPair(DA, A, clamp(q - delta, 0., 1.), absOff));",
                "float dA = safeDepth(texture(DA, clamp(q - delta, 0., 1.)).r);");
    replaceOnce(bilinearFs,
                "float dB = safeDepth(sampleDepthJbuPair(DB, B, clamp(q + delta, 0., 1.), absOff));",
                "float dB = safeDepth(texture(DB, clamp(q + delta, 0., 1.)).r);");

    GLuint jbuProg = buildProgram(midFs);
    GLuint bilinProg = buildProgram(bilinearFs);
    GLuint jbuAudit = buildProgram(makeAuditSource(midFs));
    GLuint bilinAudit = buildProgram(makeAuditSource(bilinearFs));

    struct MidCase {
        const char* name;
        double slopeUv;
        float offset;
        float flowX, flowY;  // flow texel units for F; R is -F
        double minReduction;
    };
    // Vertical-only slope-safe JBU: strong horizontal narrowing, milder diagonal narrowing.
    const MidCase cases[] = {
        {"Horizontal zero flow", 0.0, 0.040f, 0.f, 0.f, 0.50},
        {"Diagonal 26deg zero flow", 0.5, 0.001f, 0.f, 0.f, 0.25},
        {"Horizontal translating flow", 0.0, 0.040f, 2.f, 1.f, 0.40},
        {"Diagonal 26deg translating flow", 0.5, 0.001f, 2.f, 1.f, 0.20},
    };

    for (const MidCase& c : cases) {
        // Opposite, uniform vectors yield the same translation at every sample.
        const double shiftU = double(c.flowX) / double(kFlowW * 8);
        const double shiftV = double(c.flowY) / double(kFlowH * 8);
        std::vector<uint8_t> imgA(size_t(kMovieW) * size_t(kMovieH) * 4);
        std::vector<uint8_t> imgB(size_t(kMovieW) * size_t(kMovieH) * 4);
        for (int y = 0; y < kMovieH; ++y) {
            const double v = (double(y) + 0.5) / double(kMovieH);
            for (int x = 0; x < kMovieW; ++x) {
                const double u = (double(x) + 0.5) / double(kMovieW);
                const size_t idx = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
                const bool fgA = v < 0.5 + c.slopeUv * (u - 0.5);
                const bool fgB = (v - shiftV) < 0.5 + c.slopeUv * ((u - shiftU) - 0.5);
                imgA[idx] = fgA ? 218 : 28;  imgA[idx + 1] = fgA ? 62 : 142;
                imgA[idx + 2] = fgA ? 44 : 198;  imgA[idx + 3] = 255;
                imgB[idx] = fgB ? 218 : 28;  imgB[idx + 1] = fgB ? 62 : 142;
                imgB[idx + 2] = fgB ? 44 : 198;  imgB[idx + 3] = 255;
            }
        }
        std::vector<float> depthA(size_t(kDepthW) * size_t(kDepthH), 0.5f);
        std::vector<float> depthB(size_t(kDepthW) * size_t(kDepthH), 0.5f);
        for (int j = 0; j < kDepthH; ++j) {
            const double v = (double(j) + 0.5) / double(kDepthH);
            for (int i = 0; i < kDepthW; ++i) {
                const double u = (double(i) + 0.5) / double(kDepthW);
                depthA[size_t(j) * size_t(kDepthW) + size_t(i)] =
                    (v < 0.5 + c.slopeUv * (u - 0.5)) ? 0.64f : 0.42f;
                depthB[size_t(j) * size_t(kDepthW) + size_t(i)] =
                    ((v - shiftV) < 0.5 + c.slopeUv * ((u - shiftU) - 0.5)) ? 0.64f : 0.42f;
            }
        }
        std::vector<float> flowF(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
        std::vector<float> flowR(size_t(kFlowW) * size_t(kFlowH) * 4, 0.f);
        for (size_t i = 0; i < size_t(kFlowW) * size_t(kFlowH); ++i) {
            flowF[i * 4] = c.flowX;  flowF[i * 4 + 1] = c.flowY;
            flowR[i * 4] = -c.flowX; flowR[i * 4 + 1] = -c.flowY;
        }

        GLuint texA = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, imgA.data());
        GLuint texB = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, imgB.data());
        GLuint dTexA = createDepthTex(kDepthW, kDepthH, depthA);
        GLuint dTexB = createDepthTex(kDepthW, kDepthH, depthB);
        GLuint fTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowF.data());
        GLuint rTex = createTexture2D(kFlowW, kFlowH, GL_RGBA16F, GL_RGBA, GL_FLOAT, flowR.data());

        auto jbuAud = renderMid(jbuAudit, kW, kH, texA, texB, dTexA, dTexB, fTex, rTex, c.offset);
        auto baseAud = renderMid(bilinAudit, kW, kH, texA, texB, dTexA, dTexB, fTex, rTex, c.offset);
        // Also exercise the non-audit RGB midpoint path for GL validity.
        auto rgbOut = renderMid(jbuProg, kW, kH, texA, texB, dTexA, dTexB, fTex, rTex, c.offset);
        (void)bilinProg;
        require(!rgbOut.empty(), "Intermediate RGB output empty");
        auto directReal = renderStereo(realProg, kW, kH, 2, texA, dTexA, c.offset);
        auto cachedReal = renderStereo(realProg, kW, kH, 2, texA, dTexA, c.offset, 0.f, 0.f, 0.f, true);
        auto optimizedReal=renderStereo(realProg,kW,kH,2,texA,dTexA,c.offset,0.f,0.f,0.f,true,guidedReal);
        require(optimizedReal==cachedReal,"specialized stereo pixel mismatch");
        double realError=0.;
        for(size_t i=0;i<cachedReal.size();++i)realError+=std::abs(int(cachedReal[i])-int(directReal[i]));
        realError/=cachedReal.size();
        std::printf("[Real guide %s] mean RGBA error %.4f/255\n",c.name,realError);
        require(realError<1.0,"Real guide differs from direct rendering");
        auto cached = renderMid(jbuProg, kW, kH, texA, texB, dTexA, dTexB, fTex, rTex, c.offset, true);
        auto optimizedMid=renderMid(jbuProg,kW,kH,texA,texB,dTexA,dTexB,fTex,rTex,c.offset,true,0,guidedMid);
        require(optimizedMid==cached,"specialized interpolation pixel mismatch");
        std::printf("[Specialized %s] identical stereo and midpoint outputs, %zu RGBA pixels\n",c.name,cached.size()/2);
        double error = 0.0;
        for (size_t i = 0; i < cached.size(); ++i) error += std::abs(int(cached[i])-int(rgbOut[i]));
        error /= cached.size();
        std::printf("[Shared guide %s] mean RGBA error %.4f/255\n", c.name, error);
        require(error < 1.0, "Intermediate guide differs from direct rendering");

        const double jbuW = meanTransitionWidth20to80(disparityField(jbuAud, kW, kH), kW, kH, 0.5, 0.06, kW / 8);
        const double baseW = meanTransitionWidth20to80(disparityField(baseAud, kW, kH), kW, kH, 0.5, 0.06, kW / 8);
        const double reduction = (baseW - jbuW) / baseW;
        const DxStats jbuDx = measureDx(jbuAud, kW, kH);

        std::printf("[Test5 intermediate %s] 20-80%% disp transition: bilinear=%.3fpx JBU=%.3fpx narrower=%.1f%%\n",
                    c.name, baseW, jbuW, 100.0 * reduction);
        std::printf("           intermediate JBU dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                    jbuDx.minDx, jbuDx.maxDx, jbuDx.foldPairs, jbuDx.extremePairs);

        require(reduction >= c.minReduction, std::string("Test5 ") + c.name + ": JBU narrowing below threshold");
        require(jbuDx.foldPairs == 0, std::string("Test5 ") + c.name + ": horizontal foldovers");
        require(jbuDx.extremePairs == 0, std::string("Test5 ") + c.name + ": extreme step pairs");

        glDeleteTextures(1, &texA);
        glDeleteTextures(1, &texB);
        glDeleteTextures(1, &dTexA);
        glDeleteTextures(1, &dTexB);
        glDeleteTextures(1, &fTex);
        glDeleteTextures(1, &rTex);
    }

    glDeleteProgram(guidedReal);glDeleteProgram(guidedMid);
    glDeleteProgram(realProg);
    glDeleteProgram(jbuProg);
    glDeleteProgram(bilinProg);
    glDeleteProgram(jbuAudit);
    glDeleteProgram(bilinAudit);
}

void testHeadParallax(const std::string& stereoFs) {
    constexpr int kMovieW = 1024, kMovieH = 1024;
    constexpr int kDepthW = 256, kDepthH = 256;
    constexpr int kW = 1024, kH = 1024;
    constexpr float kOffset = 0.025f;

    std::vector<uint8_t> movie(size_t(kMovieW) * size_t(kMovieH) * 4);
    std::vector<float> depth(size_t(kDepthW) * size_t(kDepthH), 0.5f);
    for (int y = 0; y < kMovieH; ++y) {
        const double v = (double(y) + 0.5) / double(kMovieH);
        for (int x = 0; x < kMovieW; ++x) {
            const double u = (double(x) + 0.5) / double(kMovieW);
            const bool bar = (u > 0.40 && u < 0.60 && v > 0.35 && v < 0.65);
            const size_t i = (size_t(y) * size_t(kMovieW) + size_t(x)) * 4;
            movie[i] = bar ? 230 : 20;
            movie[i + 1] = bar ? 220 : 30;
            movie[i + 2] = bar ? 210 : 40;
            movie[i + 3] = 255;
        }
    }
    for (int j = 0; j < kDepthH; ++j) {
        for (int i = 0; i < kDepthW; ++i) {
            const double u = (double(i) + 0.5) / double(kDepthW);
            // Slope-safe plateau: ramps span 0.08 UV (20 depth texels), well below the 0.42 Lipschitz cap.
            double d = 0.50;
            if (u > 0.36 && u <= 0.44) d = 0.50 + 0.22 * (u - 0.36) / 0.08;
            else if (u > 0.44 && u < 0.56) d = 0.72;
            else if (u >= 0.56 && u < 0.64) d = 0.72 - 0.22 * (u - 0.56) / 0.08;
            depth[size_t(j) * size_t(kDepthW) + size_t(i)] = float(d);
        }
    }

    GLuint movieTex = createTexture2D(kMovieW, kMovieH, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, movie.data());
    GLuint depthTex = createDepthTex(kDepthW, kDepthH, depth);
    std::string xyAuditFs = stereoFs;
    replaceOnce(xyAuditFs, "color=vec4(outRgb,1.);",
                "float fx16=floor(clamp(finalX,0.,1.)*65535.+.5);"
                "float fy16=floor(clamp(finalY,0.,1.)*65535.+.5);"
                "color=vec4(floor(fx16/256.)/255.,mod(fx16,256.)/255.,floor(fy16/256.)/255.,mod(fy16,256.)/255.);");
    GLuint xyAuditProg = buildProgram(xyAuditFs);
    GLuint auditProg = buildProgram(makeAuditSource(stereoFs));

    // Track where the source point (0.50, 0.50) lands in eye 1 screen space (top-first rows).
    auto barCenterEye1 = [](const std::vector<uint8_t>& img, double& cx, double& cy) {
        auto decX = [](const std::vector<uint8_t>& im, size_t i) {
            return (double(int(im[i]) * 256 + int(im[i + 1])) / 65535.0);
        };
        auto decY = [](const std::vector<uint8_t>& im, size_t i) {
            return (double(int(im[i + 2]) * 256 + int(im[i + 3])) / 65535.0);
        };
        std::vector<double> fxProfile(size_t(2 * kW), 0.0);
        for (int y = int(0.42 * kH); y < int(0.58 * kH); ++y) {
            for (int x = kW; x < 2 * kW; ++x) {
                const size_t i = (size_t(y) * size_t(2 * kW) + size_t(x)) * 4;
                fxProfile[size_t(x)] += decX(img, i) / double(int(0.16 * kH));
            }
        }
        bool foundX = false;
        for (int x = kW + 1; x < 2 * kW - 2; ++x) {
            const double a = fxProfile[size_t(x)] - 0.5, b = fxProfile[size_t(x + 1)] - 0.5;
            if (a <= 0.0 && b > 0.0) {
                cx = double(x - kW) + a / (a - b) + 0.5;
                foundX = true;
                break;
            }
        }
        std::vector<double> fyProfile(size_t(kH), 0.0);
        for (int y = 0; y < kH; ++y) {
            for (int x = kW + int(0.42 * kW); x < kW + int(0.58 * kW); ++x) {
                const size_t i = (size_t(y) * size_t(2 * kW) + size_t(x)) * 4;
                fyProfile[size_t(y)] += decY(img, i) / double(int(0.16 * kW));
            }
        }
        bool foundY = false;
        for (int y = 1; y < kH - 2; ++y) {
            const double a = fyProfile[size_t(y)] - 0.5, b = fyProfile[size_t(y + 1)] - 0.5;
            if (a <= 0.0 && b > 0.0) {
                cy = double(y) + a / (a - b) + 0.5;
                foundY = true;
                break;
            }
        }
        require(foundX && foundY, "Test6 foreground reference crossing not found");
    };

    const auto imgZero = renderStereo(xyAuditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, 0.f, 0.f);
    const auto imgPlus = renderStereo(xyAuditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, 0.010f, 0.005f);
    const auto imgMinus = renderStereo(xyAuditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, -0.010f, -0.005f);

    double zx = 0, zy = 0, px = 0, py = 0, mx = 0, my = 0;
    barCenterEye1(imgZero, zx, zy);
    barCenterEye1(imgPlus, px, py);
    barCenterEye1(imgMinus, mx, my);
    const double dxPlus = px - zx, dxMinus = mx - zx;
    const double dyPlus = py - zy, dyMinus = my - zy;

    std::printf("[Test6 headParallax] zero=(%.3f,%.3f) +hp shift=(%.3f,%.3f) -hp shift=(%.3f,%.3f) px\n",
                zx, zy, dxPlus, dyPlus, dxMinus, dyMinus);
    require(dxPlus < -1.0, "Test6: positive headParallax.x did not shift near foreground LEFT");
    require(dyPlus > 0.3, "Test6: positive headParallax.y did not shift near foreground DOWN on screen");
    require(dxMinus > 1.0, "Test6: negative headParallax.x did not shift near foreground RIGHT");
    require(dyMinus < -0.3, "Test6: negative headParallax.y did not shift near foreground UP on screen");
    require(std::abs(dxPlus + dxMinus) < 0.05, "Test6: horizontal parallax shift not symmetric");
    require(std::abs(dyPlus + dyMinus) < 0.05, "Test6: vertical parallax shift not symmetric");

    // Extreme (+1, +1) must clamp to maxHpX = min(offset*0.32, 0.036-offset), maxHpY = offset*0.25.
    const float maxHpX = std::min(kOffset * 0.32f, std::max(0.f, 0.036f - kOffset));
    const float maxHpY = kOffset * 0.25f;
    const auto xyExtreme = renderStereo(xyAuditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, 1.f, 1.f);
    const auto xyClamped = renderStereo(xyAuditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, maxHpX, maxHpY);
    double exX = 0, exY = 0, clX = 0, clY = 0;
    barCenterEye1(xyExtreme, exX, exY);
    barCenterEye1(xyClamped, clX, clY);
    const double clampErr = std::abs(exX - clX) + std::abs(exY - clY);
    std::printf("           extreme (+1,+1) vs clamped center error=%.6f px\n", clampErr);
    require(clampErr < 0.01, "Test6: extreme headParallax is not clamped to safe bounds");
    auto extremeAud = renderStereo(auditProg, kW, kH, 2, movieTex, depthTex, kOffset, 0.f, 1.f, 1.f);
    const DxStats dx = measureDx(extremeAud, kW, kH);
    std::printf("           extreme (+1,+1) dx=[%.4f, %.4f] fold_pairs=%d extreme_pairs=%d\n",
                dx.minDx, dx.maxDx, dx.foldPairs, dx.extremePairs);
    require(dx.foldPairs == 0 && dx.extremePairs == 0, "Test6: extreme headParallax caused foldovers");

    checkGl("headParallax test");
    glDeleteTextures(1, &movieTex);
    glDeleteTextures(1, &depthTex);
    glDeleteProgram(xyAuditProg);
    glDeleteProgram(auditProg);
}

void testRgb10A2Source(const std::string& stereoFs) {
    constexpr int kW = 1024, kH = 1024;
    GLuint tex10 = 0;
    glGenTextures(1, &tex10);
    glBindTexture(GL_TEXTURE_2D, tex10);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGB10_A2, kW, kH);
    checkGl("GL_RGB10_A2 texStorage2D");

    GLuint fbo10 = 0;
    glGenFramebuffers(1, &fbo10);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo10);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex10, 0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
            "GL_RGB10_A2 FBO incomplete in Test7");
    checkGl("GL_RGB10_A2 FBO attach");

    const std::string gradFs = R"glsl(#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
void main(){ color=vec4(uv.x, 0.15 + 0.7 * uv.x, 0.3 + 0.4 * uv.y, 1.0); }
)glsl";
    GLuint gradProg = buildProgram(gradFs);
    glUseProgram(gradProg);
    glViewport(0, 0, kW, kH);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    checkGl("GL_RGB10_A2 gradient render");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    GLint internalFmt = 0;
    glBindTexture(GL_TEXTURE_2D, tex10);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &internalFmt);
    require(internalFmt == GL_RGB10_A2, "Test7 source texture internal format is not GL_RGB10_A2");

    constexpr int kDW = 518, kDH = 294;
    std::vector<float> depth(size_t(kDW) * size_t(kDH), 0.5f);
    for (int j = 0; j < kDH; ++j) {
        for (int i = 0; i < kDW; ++i) {
            const double u = (double(i) + 0.5) / double(kDW);
            depth[size_t(j) * size_t(kDW) + size_t(i)] = (u < 0.45 || u > 0.55) ? 0.62f : 0.40f;
        }
    }
    GLuint depthTex = createDepthTex(kDW, kDH, depth);
    GLuint prog = buildProgram(stereoFs);
    auto out = renderStereo(prog, kW, kH, 2, tex10, depthTex, 0.03f, 0.f, 0.f, 0.f);
    checkGl("stereo2d on GL_RGB10_A2 source");

    double leftMean = 0.0, rightMean = 0.0;
    long long n = 0;
    for (int y = kH / 4; y < 3 * kH / 4; ++y) {
        for (int x = kW / 8; x < kW / 4; ++x) {
            leftMean += double(out[(size_t(y) * size_t(2 * kW) + size_t(x)) * 4]);
            ++n;
        }
    }
    leftMean /= double(n);
    n = 0;
    for (int y = kH / 4; y < 3 * kH / 4; ++y) {
        for (int x = kW / 4; x < 3 * kW / 8; ++x) {
            rightMean += double(out[(size_t(y) * size_t(2 * kW) + size_t(x)) * 4]);
            ++n;
        }
    }
    rightMean /= double(n);
    std::printf("[Test7 GL_RGB10_A2] FBO complete, stereo2d clean; gradient left mean=%.2f right mean=%.2f\n",
                leftMean, rightMean);
    require(rightMean - leftMean > 25.0 && rightMean - leftMean < 40.0,
            "Test7: smooth gradient not preserved through GL_RGB10_A2");

    glDeleteProgram(prog);
    glDeleteProgram(gradProg);
    glDeleteTextures(1, &depthTex);
    glDeleteFramebuffers(1, &fbo10);
    glDeleteTextures(1, &tex10);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        initEgl();
        std::vector<std::string> candidates;
        if (argc > 1) candidates.emplace_back(argv[1]);
        const std::string fileArg = __FILE__;
        const size_t pos = fileArg.rfind("/tests/");
        if (pos != std::string::npos) candidates.push_back(fileArg.substr(0, pos) + "/native/video.h");
        candidates.emplace_back("player/native/video.h");
        std::string videoText;
        for (const auto& p : candidates) {
            videoText = loadFile(p);
            if (!videoText.empty()) break;
        }
        require(!videoText.empty(), "Could not locate player/native/video.h");
        const std::string jbuFs = extractShader(videoText, "stereo2d");
        const std::string midFs = extractShader(videoText, "intermediate");
        testMotionInput(extractShader(videoText,"luma"));
        testShotBoundary(midFs,extractShader(videoText,"predictionGuide"));
        testMovingLayers(midFs,jbuFs);
        if (argc > 2 && std::string(argv[2]) == "--motion") return 0;
        if (argc > 2 && std::string(argv[2]) == "--mid") {
            testIntermediateJbuParity(midFs, jbuFs);
            return 0;
        }
        testHighResEdges(jbuFs);
        testRealisticDiagonalStress(jbuFs, midFs);
        testSilhouetteNoMicroWarp(jbuFs, midFs);
        test4kSource(jbuFs);
        testFlatNoiseStripes(jbuFs);
        testIntermediateJbuParity(midFs, jbuFs);
        testHeadParallax(jbuFs);
        testRgb10A2Source(jbuFs);
        std::printf("ALL STEREO JBU TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
