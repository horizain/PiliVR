// Standalone Mesa EGL + GLES 3.1 verification of the stereo2d JBU depth upsampler.
// Extracts the actual stereo2d shader from player/native/video.h at runtime and
// compares it against the same pipeline using plain bilinear depth sampling.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include "../native/async_depth.h"
#include "../native/depth_normalization.h"
#include "../native/disparity_gpu.h"
#include "../native/projected_layers.h"

// Remember the private SSBOs for test readback before these passes unbind them.
namespace {
GLuint lastStorage0=0,lastStorage3=0;
void trackStorageBinding(GLenum target,GLuint index,GLuint buffer){
    glBindBufferBase(target,index,buffer);
    if(target==GL_SHADER_STORAGE_BUFFER && buffer){
        if(index==0)lastStorage0=buffer;
        if(index==3)lastStorage3=buffer;
    }
}
}
#define glBindBufferBase trackStorageBinding
#include "../native/projected_bg_cache.h"
#include "../native/stereo_projector.h"
#include "../native/camera_layers.h"
#undef glBindBufferBase
#include "../native/motion_surface.h"
#include "../native/motion_pacer.h"
#if defined(__ANDROID__) && defined(PILI_DA2_VARIANT)
#include "../native/video.h"
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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
    std::string begin = name + "=program(R\"glsl(";
    const std::string end = ")glsl\"";
    size_t b = text.find(begin);
    if (b == std::string::npos) {
        begin = name + "=compileCompute(R\"glsl(";
        b = text.find(begin);
    }
    if (b == std::string::npos) {
        begin = name + "=R\"glsl(";
        b = text.find(begin);
    }
    require(b != std::string::npos, "Missing shader marker for " + name);
    b += begin.size();
    size_t e = text.find(end, b);
    require(e != std::string::npos, "Missing shader end marker for " + name);
    auto shader=pilivr::projectedShader(text.substr(b, e - b));
    if(shader.find("// PILI_GUIDE_TRACK")!=std::string::npos)
        shader=pilivr::withGuideTrack(shader);
    return shader;
}

void replaceOnce(std::string& text, const std::string& from, const std::string& to) {
    size_t pos = text.find(from);
    require(pos != std::string::npos, "Expected shader token missing: " + from);
    text.replace(pos, from.size(), to);
}

GLuint buildProgram(const std::string& fsSrc,const char* vertex=kVsSrc) {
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
    GLuint v = compile(GL_VERTEX_SHADER, vertex);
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
    glUseProgram(prog);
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

struct StereoPrograms {
    GLuint base,reveal;
    StereoPrograms(GLuint baseId=0,GLuint revealId=0)
        :base(baseId),reveal(revealId){}
};

GLuint revealProgram(std::string fs){
    fs.insert(fs.find('\n')+1,"#define PILI_PROJECTED_REVEAL 1\n");
    return buildProgram(fs);
}

GLuint projectedBaseProgram(std::string fs,bool sharpened=false){
    const auto start=fs.find("float eyeReachAt(");
    const auto end=fs.find("// BEGIN HORIZONTAL CLIFF",start);
    require(start!=std::string::npos && end!=std::string::npos,"projected reveal helper boundaries");
    fs.erase(start,end-start);
    if(sharpened)fs.insert(fs.find('\n')+1,"#define PILI_SHARPENED_BASE 1\n");
    fs.insert(fs.find('\n')+1,"#define PILI_PROJECTED_EYES 1\n");
    const GLuint base=buildProgram(fs);
    for(const char* name:{"reachMap","hasReachMap","bgCacheCol","bgCacheGeom","hasBgCache","donorL","donorR","hasDonorMap"})
        require(glGetUniformLocation(base,name)<0,"reveal uniform linked into projected base shader");
    return base;
}

StereoPrograms projectedProgram(const std::string& fs){
    return {projectedBaseProgram(fs),revealProgram(fs)};
}

void deleteProjectedProgram(StereoPrograms programs){
    glDeleteProgram(programs.base);
    glDeleteProgram(programs.reveal);
}

std::vector<uint8_t> renderStereo(StereoPrograms programs, int eyeW, int eyeH, int eyes, GLuint movie,
                                  GLuint depth, float offset, float convBase = 0.f,
                                  float hpX = 0.f, float hpY = 0.f, bool cached=false, GLuint guided=0,
                                  GLuint reach=0, float cropW=1.f, GLuint bgColor=0, GLuint bgGeom=0,
                                  float cropH=1.f, int edgeMode=0,
                                  GLuint donorL=0, GLuint donorR=0,
                                  const pilivr::StereoProjector* sparseProjector=nullptr, GLuint sharpMovie=0) {
    const int outW = eyeW * eyes, outH = eyeH;
    Target target(outW, outH);
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    const auto setup=[&](GLuint prog,float cw,float ch,int guideMode){
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog,"movie"),0);
        glUniform1i(glGetUniformLocation(prog,"sharpMovie"),10);
        glUniform1i(glGetUniformLocation(prog,"uSharpenedSource"),sharpMovie!=0);
        glUniform1i(glGetUniformLocation(prog,"depthMap"),1);
        glUniform1i(glGetUniformLocation(prog,"bgCacheCol"),2);
        glUniform1i(glGetUniformLocation(prog,"bgCacheGeom"),3);
        glUniform1i(glGetUniformLocation(prog,"hasBgCache"),bgColor && bgGeom);
        glUniform1i(glGetUniformLocation(prog,"reachMap"),5);
        glUniform1i(glGetUniformLocation(prog,"hasReachMap"),reach!=0);
        glUniform1i(glGetUniformLocation(prog,"guide"),prog==guided?6:9);
        glUniform1i(glGetUniformLocation(prog,"donorL"),7);
        glUniform1i(glGetUniformLocation(prog,"donorR"),8);
        glUniform1i(glGetUniformLocation(prog,"hasDonorMap"),donorL && donorR);
        glUniform1i(glGetUniformLocation(prog,"guideMode"),guideMode);
        float viewportWidth=reach && guideMode==0?float(eyeW):0.f;
        glUniform2f(glGetUniformLocation(prog,"eyeViewport"),viewportWidth,viewportWidth>0.f?float(eyeH):0.f);
        glUniform1i(glGetUniformLocation(prog,"sbs"),0);
        glUniform1f(glGetUniformLocation(prog,"offset"),offset);
        glUniform1f(glGetUniformLocation(prog,"convBase"),convBase);
        glUniform4f(glGetUniformLocation(prog,"sourceRect"),(1.f-cw)*.5f,(1.f-ch)*.5f,cw,ch);
        glUniform1i(glGetUniformLocation(prog,"edgeMode"),edgeMode);
        glUniform1f(glGetUniformLocation(prog,"fadeStrength"),.16f);
        glUniform2f(glGetUniformLocation(prog,"headParallax"),hpX,hpY);
    };
    const GLuint textures[]={movie,depth,bgColor,bgGeom,0,reach,0,donorL,donorR,0,sharpMovie};
    for(int unit=0;unit<11;++unit){
        glActiveTexture(GL_TEXTURE0+unit);
        glBindTexture(GL_TEXTURE_2D,textures[unit]);
    }

    std::vector<uint8_t> raw(size_t(outW) * size_t(outH) * 4);
    GLuint guide=0;
    if(cached){
        setup(programs.base,cropW,cropH,1);
        glActiveTexture(GL_TEXTURE9);
        guide=createTexture2D(960,536,GL_RGBA16F,GL_RGBA,GL_FLOAT,nullptr);
        glBindTexture(GL_TEXTURE_2D,0);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,guide,0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"stereo guide framebuffer");
        glViewport(0,0,960,536);
        glDrawArrays(GL_TRIANGLES,0,3);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,target.tex,0);
        glBindTexture(GL_TEXTURE_2D,guide);
    }
    const auto draw=[&](GLuint prog,float cw,float ch,int guideMode,bool sparse=false){
        setup(prog,cw,ch,guideMode);
        if(sparse){
            require(sparseProjector->revealTilesBuffer() && sparseProjector->revealIndirectBuffer(),"missing indirect reveal buffers");
            sparseProjector->bindRevealTiles();
            checkGl("sparse bindings");
        }
        for(int eye=0;eye<eyes;++eye){
            glViewport(eye*eyeW,0,eyeW,eyeH);
            glUniform1i(glGetUniformLocation(prog,"eye"),eye);
            glUniform2f(glGetUniformLocation(prog,"eyeOrigin"),float(eye*eyeW),0.f);
            if(sparse){
                checkGl("sparse program setup");
                sparseProjector->drawRevealTiles(eye,glGetUniformLocation(prog,"revealGrid"),
                                                 glGetUniformLocation(prog,"revealEyeStride"),
                                                 glGetUniformLocation(prog,"revealStream"));
                checkGl("sparse indirect draw");
            }else glDrawArrays(GL_TRIANGLES,0,3);
        }
        if(sparse)sparseProjector->unbindRevealTiles();
    };
    if(guided){
        glActiveTexture(GL_TEXTURE6);
        glBindTexture(GL_TEXTURE_2D,guide);
        draw(guided,1.f,1.f,2);
    }
    else if(programs.base)draw(programs.base,cropW,cropH,cached?2:0);
    if(programs.reveal)draw(programs.reveal,cropW,cropH,0,sparseProjector!=nullptr);
    glReadPixels(0, 0, outW, outH, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
    for(int unit:{10,9,8,7,6,5,4,3,2}){
        glActiveTexture(GL_TEXTURE0+unit);
        glBindTexture(GL_TEXTURE_2D,0);
    }
    glActiveTexture(GL_TEXTURE0);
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
                               GLuint DA, GLuint DB, GLuint F, GLuint R, float offset, bool cached=false, GLuint prediction=0, GLuint guided=0, float phase=.5f, float conv=0.f,
                               pilivr::StereoProjector* projector=nullptr, StereoPrograms sourceProgram=0, GLuint sourceEyes=0,
                               GLuint reach=0, float cropW=1.f, float hpX=0.f, float hpY=0.f, GLuint bgColor=0, GLuint bgGeom=0,
                               bool sparseReveal=false,float cropH=1.f,int edgeMode=0);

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

void setGuideEncoding(GLuint program,pilivr::GuideEncoding encoding){
    const GLint location=glGetUniformLocation(program,"guideEncoding");
    if(location>=0)glUniform1i(location,encoding);
}

std::vector<uint8_t> renderMid(GLuint prog, int eyeW, int eyeH, GLuint A, GLuint B,
                               GLuint DA, GLuint DB, GLuint F, GLuint R, float offset, bool cached, GLuint prediction, GLuint guided, float phase, float conv,
                               pilivr::StereoProjector* projector, StereoPrograms sourceProgram, GLuint sourceEyes,
                               GLuint reach, float cropW, float hpX, float hpY, GLuint bgColor, GLuint bgGeom,
                               bool sparseReveal,float cropH,int edgeMode) {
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
    glUniform1f(glGetUniformLocation(prog, "convBase"), conv);
    // Match renderStereo: synthetic movies also have non-1080p dimensions.
    // Let the shader derive the pixel footprint from the bound movie.
    glUniform2f(glGetUniformLocation(prog, "invMovieSize"), 0.f, 0.f);
    glUniform2f(glGetUniformLocation(prog, "invFlowSize"), 1.f / 120.f, 1.f / 67.f);
    glUniform4f(glGetUniformLocation(prog, "sourceRect"), (1.f-cropW)*.5f, 0.f, cropW, 1.f);
    glUniform1i(glGetUniformLocation(prog, "edgeMode"), 0);
    glUniform1f(glGetUniformLocation(prog, "fadeStrength"), 0.16f);
    glUniform2f(glGetUniformLocation(prog, "headParallax"), hpX, hpY);

    std::vector<uint8_t> raw(size_t(outW) * size_t(outH) * 4);
    GLuint guide = 0;
    if (cached || projector) {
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
        }else glUniform1i(glGetUniformLocation(prog, "mid"), 4);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUseProgram(prog);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target.tex, 0);
        glBindTexture(GL_TEXTURE_2D, guide);
        if(projector){
            const auto view=projector->resolve(DA,offset,conv,DB,guide,phase,cropW,A,B,hpX);
            require(view!=0,"projection at midpoint");
            require(sourceProgram.base,"missing stereo eye shader");
            static const GLuint centre=buildProgram(pilivr::kMotionSurface);
            glUseProgram(centre);
            setGuideEncoding(centre,prediction?pilivr::PredictionGuide:pilivr::EncodedGuide);
            for(int i=0;i<2;++i)glUniform1i(glGetUniformLocation(centre,names[i]),i);
            glUniform1i(glGetUniformLocation(centre,"guide"),6);
            glUniform1f(glGetUniformLocation(centre,"phase"),phase);
            glActiveTexture(GL_TEXTURE7);
            const auto image=createTexture2D(eyeW,eyeH,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
            glBindTexture(GL_TEXTURE_2D,0);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,image,0);
            glViewport(0,0,eyeW,eyeH);
            glDrawArrays(GL_TRIANGLES,0,3);
            projector->resolveDonors(image);
            glDeleteTextures(1,&guide);
            auto result=renderStereo(sourceProgram,eyeW,eyeH,2,image,view,offset,conv,hpX,hpY,
                                     false,sourceEyes,reach?reach:projector->reachTexture(),cropW,bgColor,bgGeom,cropH,edgeMode,
                                     projector->donorTexture(0),projector->donorTexture(1),sparseReveal?projector:nullptr);
            glDeleteTextures(1,&image);
            return result;
        }
        if(guided){
            prog=guided;
            glUseProgram(prog);
            glUniform1f(glGetUniformLocation(prog,"phaseBias"),1.f-2.f*phase);
            for(int k=0;k<4;++k)glUniform1i(glGetUniformLocation(prog,names[k]),k);
            glUniform1i(glGetUniformLocation(prog,"guide"),6);
            glUniform1f(glGetUniformLocation(prog,"offset"),offset);
            glUniform1f(glGetUniformLocation(prog,"convBase"),conv);
            glUniform2f(glGetUniformLocation(prog,"invMovieSize"),0.f,0.f);
            glUniform4f(glGetUniformLocation(prog,"sourceRect"),0.f,0.f,1.f,1.f);
        }else glUniform1i(glGetUniformLocation(prog, "mid"), 3);
        setGuideEncoding(prog,prediction?pilivr::PredictionGuide:pilivr::EncodedGuide);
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

// Immutable storage is required for imageStore on GLES.
GLuint cameraMap(int w,int h){
    GLuint tex=0;
    glGenTextures(1,&tex);
    glBindTexture(GL_TEXTURE_2D,tex);
    glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,w,h);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    return tex;
}

using SurfacePixel=std::array<float,4>;

template<class Depth>
GLuint layeredDepth(int w,int h,Depth depth){
    std::vector<SurfacePixel> pixels(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const float d=depth(x,y);
        pixels[y*w+x]={.35f+.4f*d,d,d,2.f};
    }
    return createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,pixels.data());
}

std::vector<SurfacePixel> readSurface(GLuint tex,int w,int h){
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo=0;
    glGenFramebuffers(1,&fbo);
    glBindFramebuffer(GL_FRAMEBUFFER,fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"projected map readback");
    std::vector<SurfacePixel> pixels(w*h);
    glReadPixels(0,0,w,h,GL_RGBA,GL_FLOAT,pixels.data());
    checkGl("projected map readback");
    glDeleteFramebuffers(1,&fbo);
    return pixels;
}

std::vector<std::array<uint8_t,4>> readCacheColor(GLuint tex,int w,int h){
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    GLuint fbo=0;
    glGenFramebuffers(1,&fbo);
    glBindFramebuffer(GL_FRAMEBUFFER,fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"cache color framebuffer");
    std::vector<std::array<uint8_t,4>> pixels(w*h);
    glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    checkGl("cache color readback");
    glDeleteFramebuffers(1,&fbo);
    return pixels;
}

void requireRgbParity(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const char* label,int tolerance=1){
    require(a.size()==b.size(),label);
    for(size_t i=0;i<a.size();++i)
        if(std::abs(int(a[i])-int(b[i]))>tolerance)
            throw std::runtime_error(std::string(label)+", pixel "+std::to_string(i/4)+
                                     ", channel "+std::to_string(i%4)+": "+
                                     std::to_string(a[i])+" vs "+std::to_string(b[i]));
}

void testProjectedOwnership(const std::string& fs){
    constexpr int w=448,h=32,W=w*4,H=h*8;
    constexpr float shift=.048f,dFar=.34f,dNear=.77f;
    const auto generic=buildProgram(fs),guided=guidedProgram(fs);
    const auto specialized=projectedProgram(fs);
    pilivr::StereoProjector projector;
    for(int eye:{0,1})for(bool coded:{false,true}){
        const float d0=dFar-.5f,d1=dNear-.5f;
        const int side=eye==0?-1:1;
        const int xProbe=W/2;
        const int xSentinel=xProbe+std::lround(float(side)*shift*W*.5f*(d0+d1));
        const auto depth=layeredDepth(w,h,[](int,int y){return y<h/2?dFar:dNear;});
        std::vector<uint8_t> rgb(W*H*4,255);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            auto i=4*(y*W+x);
            rgb[i]=y<H/2?38:218;
            rgb[i+1]=y<H/2?186:59;
            rgb[i+2]=coded && std::abs(x-xSentinel)<=3?250:42;
        }
        const auto movie=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgb.data());
        const auto view=projector.resolve(depth,shift,0);
        const auto reaches=projector.reachTexture();
        require(view && reaches,"R02 projection");
        const auto rendered=renderStereo(generic,W,H,2,movie,view,shift,0,0,0,false,0,reaches);
        const auto fixed=renderStereo(specialized,W,H,2,movie,view,shift,0,0,0,false,0,reaches);
        requireRgbParity(rendered,fixed,"R18 split parity");
        // Repeat a comparison through the guide shader using zero head movement.
        if(!coded)
            requireRgbParity(rendered,renderStereo(generic,W,H,2,movie,view,shift,0,0,0,true,guided,reaches),
                             "GUIDED_COMPARISON horizontal step");
        for(int y=H/2-4;y<=H/2+4;++y){
            const bool near=y>=H/2;
            for(int x=xProbe-2;x<=xProbe+2;++x){
                const size_t i=4*((y*2+eye)*W+x);
                for(const auto* out:{&rendered,&fixed}){
                    const int redTolerance=std::abs(y+.5f-H/2)<1.f?18:3;
                    require(std::abs(int((*out)[i])-(near?218:38))<=redTolerance,
                            "R02 ownership at horizontal step, row "+std::to_string(y)+
                            ", red "+std::to_string((*out)[i]));
                    require(std::abs(int((*out)[i+2])-42)<=3,"R03 intermediate coordinate sampled sentinel");
                }
            }
        }
        glDeleteTextures(1,&depth);
        glDeleteTextures(1,&movie);
    }
    glDeleteProgram(generic);
    deleteProjectedProgram(specialized);
    glDeleteProgram(guided);
    std::puts("PASS R02/R03 projected horizontal step and coded RGB sentinel");
}

void testProjectedReach(const std::string& fs){
    const auto generic=buildProgram(fs);
    const auto specialized=projectedProgram(fs);
    constexpr int w=518,h=13,edge=w/2;
    constexpr float shift=.048f,far=.30f,near=.77f,scale=shift*w;
    pilivr::StereoProjector projector;
    auto resolve=[&](GLuint tex,float crop=1.f,float amount=.048f){
        GLuint view=projector.resolve(tex,amount,0,0,0,0,crop);
        require(view && projector.reachTexture(),"projected disparity and reach map");
        return readSurface(view,w,h);
    };
    auto depth=layeredDepth(w,h,[](int x,int){return x>=edge?near:far;});
    const auto audit=buildProgram(makeAuditSource(fs));
    const auto movieSize=2*w;
    const uint8_t gray[]={128,128,128,255};
    const auto rgb=createTexture2D(1,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,gray);
    for(float crop:{1.f,.85f,.75f,.60f}){
        const auto view=resolve(depth,crop);
        const auto reach=readSurface(projector.reachTexture(),w,h);
        float donorMin=float(w),donorMax=0;
        int count=0,first=-1,last=-1;
        for(int x=edge-24;x<edge+24;++x){
            const auto i=(h/2)*w+x;
            if(reach[i][0]*crop*scale<1.25f || view[i][1]<far-.5f+2.f/(crop*scale) ||
               view[i][1]>near-.5f-2.f/(crop*scale))continue;
            require(std::abs((view[i][1]-reach[i][0]-(far-.5f))*crop*scale)<=.05f,"R08 held background disparity");
            float donor=x-view[i][1]*crop*scale;
            donorMin=std::min(donorMin,donor);
            donorMax=std::max(donorMax,donor);
            if(first<0)first=x;
            last=x;
            ++count;
        }
        require(count>=2 && donorMax-donorMin<=.05f,"R08 crop changed held donor");
        const auto viewTex=projector.resolve(depth,shift,0,0,0,0,crop);
        const auto rendered=renderStereo(audit,movieSize,h,2,rgb,viewTex,shift,0,0,0,false,0,
                                         projector.reachTexture(),crop);
        int audited=0;
        for(int x=0;x<movieSize;++x){
            const double uv=(x+.5)/movieSize;
            const double p=((1.-crop)*.5+uv*crop)*w-.5;
            if(p<first || p>last)continue;
            const size_t i=4*((h/2)*2*movieSize+x);
            const double donor=(uv+((256*rendered[i+1]+rendered[i+2])/65535.-.5)*.1)*w-.5;
            require(std::abs(donor-.5*(donorMin+donorMax))<=.05,"R08 crop eye shader changed held donor");
            ++audited;
        }
        require(audited>0,"R08 cropped bounds did not cover the reveal");
    }
    glDeleteProgram(audit);
    glDeleteTextures(1,&rgb);
    glDeleteTextures(1,&depth);

    // These slopes are exactly representable in the source FP16 grid.
    // Inverse compression can otherwise amplify quantization of the fixture.
    constexpr float rampScale=51.2f;
    constexpr int rampW=4*w,stripeStart=4*edge-2,stripeEnd=4*edge+6;
    std::vector<uint8_t> stripe(rampW*4,0);
    for(int x=0;x<rampW;++x){
        if(x>=stripeStart && x<stripeEnd)std::fill_n(&stripe[x*4],3,255);
        stripe[x*4+3]=255;
    }
    const auto stripeTex=createTexture2D(rampW,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,stripe.data());
    for(float slope:{-.75f,-.70f,-.60f,-.40f,.40f,.60f,.70f,.75f}){
        const auto ramp=layeredDepth(w,h,[&](int x,int){
            const float tx=std::clamp(slope*(x-edge),-.19f*rampScale,.26f*rampScale);
            return .5f+tx/rampScale;
        });
        const auto view=resolve(ramp,1.f,rampScale/w);
        const auto reach=readSurface(projector.reachTexture(),w,h);
        const auto viewTex=projector.resolve(ramp,rampScale/w,0);
        auto output=renderStereo(generic,rampW,1,2,stripeTex,viewTex,rampScale/w,0,0,0,false,0,projector.reachTexture());
        auto specializedOutput=renderStereo(specialized,rampW,1,2,stripeTex,viewTex,rampScale/w,0,0,0,false,0,projector.reachTexture());
        requireRgbParity(output,specializedOutput,"R09 ramp eye profile parity");
        for(int eye:{0,1}){
            const float direction=eye==0?1.f:-1.f;
            const float first=-.19f*rampScale/slope,last=.26f*rampScale/slope;
            const float span=1.f+direction*slope;
            const int lo=edge+int(std::ceil(span*std::min(first,last)))+2;
            const int hi=edge+int(std::floor(span*std::max(first,last)))-2;
            require(hi-lo>=3,"R09 insufficient interior ramp samples");
            for(int x=lo;x<hi;++x){
                const int i=(h/2)*w+x;
                require(reach[i][eye]==0.f && reach[i+1][eye]==0.f,"R09 smooth ramp generated reach");
                const float deriv=1.f-direction*(view[i+1][eye+1]-view[i][eye+1])*rampScale;
                require(std::abs(deriv-1.f/span)<=.02f,"R09 analytic inverse derivative");
            }
            int white=0;
            for(int px=4*lo+2;px<=4*hi+1;++px){
                const float dst=(px+.5f)/4.f-.5f;
                const float camera=edge+(dst-edge)/span;
                const float texel=(camera+.5f)*4.f-.5f;
                const int left=int(std::floor(texel));
                const float expected=stripe[4*left]+(texel-left)*(stripe[4*(left+1)]-stripe[4*left]);
                const int actual=output[4*(eye*rampW+px)];
                require(std::abs(actual-expected)<=9.f,"R09 white stripe disagrees with the analytic sampler");
                white+=actual>220;
            }
            require(white>0,"R09 white stripe disappeared");
        }
        if(slope==-.60f || slope==-.70f){
            constexpr int outW=2*rampW;
            for(int phase=0;phase<4;++phase){
                const int start=4*edge-1+phase;
                std::vector<uint8_t> narrow(rampW*4,255);
                for(int x=0;x<rampW;++x)std::fill_n(&narrow[4*x],3,x>=start && x<start+2?255:0);
                const auto narrowTex=createTexture2D(rampW,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,narrow.data());
                std::vector<uint8_t> reference;
                for(auto program:{StereoPrograms{generic},specialized}){
                    const auto profile=renderStereo(program,outW,1,1,narrowTex,viewTex,rampScale/w,
                                                    0,0,0,false,0,projector.reachTexture());
                    if(program.reveal)requireRgbParity(reference,profile,"R18 narrow subpixel stripe parity");
                    else reference=profile;
                    int peak=0;
                    for(int px=8*edge-12;px<=8*edge+16;++px){
                        const float dst=(px+.5f)/8.f-.5f;
                        const float camera=edge+(dst-edge)/(1.f+slope);
                        const float texel=(camera+.5f)*4.f-.5f;
                        const int left=int(std::floor(texel));
                        const float a=narrow[4*left],b=narrow[4*(left+1)];
                        const float expected=a+(texel-left)*(b-a);
                        const int actual=profile[4*px];
                        require(std::abs(actual-expected)<=9.f,
                                "R09 two-pixel stripe missed analytic sample at phase "+std::to_string(phase));
                        peak=std::max(peak,actual);
                    }
                    require(peak>=150,"R09 two-pixel stripe disappeared");
                }
                glDeleteTextures(1,&narrowTex);
            }
        }
        glDeleteTextures(1,&ramp);
    }
    glDeleteTextures(1,&stripeTex);

    // Sweep the crossing through each of the blurred-cliff segments by
    // translating its projected position relative to the output lattice.
    for(int eye:{0,1})for(int n:{1,2,3}){
        const int side=eye==0?1:-1;
        const float step=n==1?.95f:.45f;
        for(int k=1;k<=n;++k){
            const float base=.70f-float(k)-step*(k-.5f);
            const auto cliff=layeredDepth(w,h,[&](int x,int){
                return .5f+(base+step*std::clamp(side*(x-edge),0,n))/scale;
            });
            const auto view=resolve(cliff);
            const auto reach=readSurface(projector.reachTexture(),w,h);
            const int i=(h/2)*w+edge;
            require(reach[i][eye]*scale>.1f,"R10 missed concentrated cliff segment");
            require(std::abs((view[i][eye+1]-reach[i][eye])*scale-base)<=.05f,"R10 run used different background");
            glDeleteTextures(1,&cliff);
        }
    }

    for(const auto& jumps:std::vector<std::vector<float>>{{2,2},{2,2,2},{.45f,.45f,.45f},{.45f,2,2,.45f}}){
        const bool overlap=jumps.front()==.45f && jumps.size()==4;
        std::vector<float> shifts{0.0f};
        for(float jump:jumps)shifts.push_back(shifts.back()+jump);
        const int n=int(jumps.size());
        const float end=shifts.back();
        for(int eye:{0,1}){
            const int side=eye==0?1:-1;
            constexpr float phaseOffset=0.f;
            const auto cliff=layeredDepth(w,h,[&](int x,int){
                return .5f+(phaseOffset+shifts[std::clamp(side*(x-edge),0,n)])/scale;
            });
            const auto viewTex=projector.resolve(cliff,shift,0);
            const auto view=readSurface(viewTex,w,h);
            const auto reachTex=projector.reachTexture();
            const auto reach=readSurface(reachTex,w,h);
            std::vector<uint8_t> pixels(w*4,255);
            for(int x=0;x<w;++x){
                int q=side*(x-edge);
                pixels[4*x]=q>0 && q<n?255:0;
                pixels[4*x+1]=q>0 && q<n?0:176;
                pixels[4*x+2]=pixels[4*x];
            }
            const auto movie=createTexture2D(w,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
            const auto out=renderStereo(generic,w,1,2,movie,viewTex,shift,0,0,0,false,0,reachTex);
            const auto outFixed=renderStereo(specialized,w,1,2,movie,viewTex,shift,0,0,0,false,0,reachTex);
            requireRgbParity(out,outFixed,"R10 run color parity");
            float prevQ=-100.f;
            int held=0;
            for(int k=-3;k<=n+int(std::ceil(end))+3;++k){
                const int x=edge+side*k,i=(h/2)*w+x;
                const float disp=view[i][eye+1]*scale,q=k-disp;
                require(disp<=phaseOffset+end+.02f,"R10 run overshot end disparity");
                require(q>=prevQ-.02f,"R10 source coordinate folded");
                prevQ=q;
                if(overlap){
                    require(reach[i][eye]==0.f,"R10 crossing chose overlapping runs");
                }else if(k>=.25f+phaseOffset && k<=end+phaseOffset-.25f){
                    require(std::abs(q)<=.02f,"R10 interior leaked into the physical gap");
                    require(std::abs(disp-reach[i][eye]*scale-phaseOffset)<=.02f,"R10 inconsistent exterior disparity");
                    const auto idx=4*(eye*w+x);
                    require(out[idx]<=3 && out[idx+2]<=3 && out[idx+1]>=172,"R10 magenta interior leaked into the gap");
                    ++held;
                }
            }
            if(!overlap)require(held>0,"R10 fixture missed physical gap");
            glDeleteTextures(1,&movie);
            glDeleteTextures(1,&cliff);
        }
    }

    const auto strips=layeredDepth(w,h,[](int x,int){
        return (x>=edge-5 && x<edge-2) || (x>=edge+3 && x<edge+6)?near:far;
    });
    auto view=resolve(strips);
    auto reach=readSurface(projector.reachTexture(),w,h);
    bool overlap=false;
    for(int x=edge-2;x<edge+3;++x){
        const auto& r=reach[(h/2)*w+x];
        overlap|=r[0]>.008f && r[1]>.008f && r[3]==1.f;
    }
    require(overlap,"R06 opposite-eye reaches canceled");
    glDeleteTextures(1,&strips);

    const auto walls=layeredDepth(w,h,[](int x,int){return std::abs(x-edge)>=20?near:far;});
    const auto original=resolve(walls);
    reach=readSurface(projector.reachTexture(),w,h);
    std::vector<SurfacePixel> guide(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const float travel=x==edge?0.f:(x<edge?32.f:-32.f)/w;
        guide[y*w+x]={travel,0,0,0}; // R07 intentionally follows A only.
    }
    const auto tracks=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,guide.data());
    const auto limited=projector.resolve(walls,shift,0,walls,tracks,.5f);
    require(limited && projector.reachTexture(),"R07 resolve");
    view=readSurface(limited,w,h);
    const auto extended=readSurface(projector.reachTexture(),w,h);
    const int center=(h/2)*w+edge;
    for(int eye:{0,1}){
        const float increase=view[center][eye+1]-original[center][eye+1];
        require(increase*scale>2.f && std::abs(extended[center][eye]-reach[center][eye]-increase)*scale<.03f,
                "R07 monotonicity lost an independent reach update");
    }
    glDeleteTextures(1,&tracks);
    glDeleteTextures(1,&walls);

    const auto reveal=layeredDepth(w,h,[](int x,int y){
        return x>=edge && x<edge+30 && std::abs(y-h/2)<=2?near:far;
    });
    constexpr int W=w*2,H=h*3;
    std::vector<uint8_t> pixels(W*H*4,255);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        bool subject=x>=edge*2 && x<(edge+30)*2 && std::abs(y/3-h/2)<=2;
        auto value=uint8_t(subject?46:x<edge*2+4?180:104);
        std::fill_n(&pixels[4*(y*W+x)],3,value);
    }
    const auto movie=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    const auto flat=layeredDepth(w,h,[](int,int){return near;});
    const auto flatView=projector.resolve(flat,shift,0);
    const auto flatReach=projector.reachTexture();
    requireRgbParity(renderStereo(generic,W,H,2,movie,flatView,shift,0,0,0,false,0,flatReach),
                     renderStereo(specialized,W,H,2,movie,flatView,shift,0,0,0,false,0,flatReach),
                     "R18 static parity");
    glDeleteTextures(1,&flat);
    const auto projected=projector.resolve(reveal,shift,0);
    const auto reachTex=projector.reachTexture();
    requireRgbParity(renderStereo(generic,W,H,2,movie,projected,shift,0,0,0,false,0,reachTex),
                     renderStereo(specialized,W,H,2,movie,projected,shift,0,0,0,false,0,reachTex),
                     "R18 reveal parity");
    glDeleteTextures(1,&movie);
    glDeleteTextures(1,&reveal);
    glDeleteProgram(generic);
    deleteProjectedProgram(specialized);
    std::puts("PASS R06/R07 independent reach, R08 cover crop, R09 ramps, R10 blurred cliffs, R18 reveal parity");
}

void testIntervalOwnership(const std::string& fs,const std::string& midFs){
    constexpr float far=.33f,near=.76f,shift=.048f;
    const auto stereo=buildProgram(fs),mid=buildProgram(midFs);
    pilivr::StereoProjector projector;
    for(int w:{448,518,448}){
        const int h=w==518?294:252;
        const float scale=shift*w;
        auto straight=layeredDepth(w,h,[](int,int){return near;});
        const auto view=projector.resolve(straight,shift,0);
        require(view && projector.reachTexture(),"R19 resize/R20 maximum calibrated shift");
        auto samples=readSurface(projector.reachTexture(),w,h);
        for(int i:{0,w-1,(h-1)*w,w*h-1})
            require(samples[i][3]==1.f && std::abs(samples[i][2]-near)<.001f,"R20 partial tile was not written");
        for(float crop:{0.f,-.5f,1.01f,std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}){
            require(!projector.resolve(straight,shift,0,0,0,0,crop) && !projector.reachTexture(),"R19 invalid crop");
            require(projector.resolve(straight,shift,0)!=0,"R19 recovery from invalid crop");
        }
        require(!projector.resolve(straight,.3f,0) && !projector.reachTexture(),"R19 oversized halo fallback");
        require(projector.resolve(straight,37.95f/(.6f*w),0)!=0,"R20 radius 40 halo");
        checkGl("R19 fallback");
        glDeleteTextures(1,&straight);

        for(int flip:{1,-1,0}){
            if(flip==0 && w!=518)continue;
            const int edge=w/2,limit=h/2;
            const int dx=flip==0?0:4;
            auto layer=[&](int x,int y,int dx,int dy){
                return flip*(x-edge)-dx>=0 && y-limit-dy>=0?near:far;
            };
            const auto a=layeredDepth(w,h,[&](int x,int y){return layer(x,y,0,0);});
            const auto b=layeredDepth(w,h,[&](int x,int y){return layer(x,y,dx,-2);});
            std::vector<SurfacePixel> guide(w*h,{float(flip)*2.f/w,-1.f/h,-1.f,0.f});
            const auto tracks=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,guide.data());
            auto rendered=projector.resolve(a,shift,0,b,tracks,.5f);
            require(rendered && projector.reachTexture(),"R04 moving interval");
            auto interval=readSurface(rendered,w,h);
            auto material=readSurface(projector.reachTexture(),w,h);
            // The occlusion side has only two visible disparities. The other
            // eye's reveal can contain a legitimate held-donor ramp.
            const int occEye=flip==1?1:0;
            for(int x=edge-18;x<=edge+18;++x){
                float d=interval[(limit+8)*w+x][occEye+1];
                require(std::min(std::abs(d-(far-.5f)),std::abs(d-(near-.5f)))*scale<=.05f,
                        "R04 moving cliff contains a third disparity");
            }
            for(int x:{edge-16,edge+16}){
                const float expected=layer(x,limit+8,dx/2,-1);
                const auto sample=interval[(limit+8)*w+x];
                require(std::abs(sample[0]-(.35f+.4f*expected))<.001f &&
                        std::abs(material[(limit+8)*w+x][2]-expected)<.001f,
                        "R04 camera material did not follow the shared track");
            }
            // Render the actual moving source pair, including vertical movement.
            if(w==518){
                auto movie=[&](int dx,int dy){
                    std::vector<uint8_t> rgb(w*h*4,255);
                    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                        const bool front=layer(x,y,dx,dy)==near;
                        rgb[4*(y*w+x)]=front?225:37;
                        rgb[4*(y*w+x)+1]=front?49:182;
                        rgb[4*(y*w+x)+2]=68;
                    }
                    return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgb.data());
                };
                const auto rgbA=movie(0,0),rgbB=movie(dx,-2),truth=movie(dx/2,-1);
                constexpr int fw=120,fh=67;
                std::vector<SurfacePixel> vectors(fw*fh,{float(flip)*4.f*8.f*fw/w,-2.f*8.f*fh/h,0,0});
                const auto f=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,vectors.data());
                for(auto& v:vectors){v[0]=-v[0];v[1]=-v[1];}
                const auto r=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,vectors.data());
                const auto out=renderMid(mid,w,h,rgbA,rgbB,a,b,f,r,shift,false,0,0,.5f,0,&projector,stereo);
                const auto truthDepth=layeredDepth(w,h,[&](int x,int y){return layer(x,y,dx/2,-1);});
                const auto truthView=projector.resolve(truthDepth,shift,0);
                const auto ref=renderStereo(stereo,w,h,2,truth,truthView,shift,0,0,0,false,0,projector.reachTexture());
                auto boundary=[](const auto& pixels,int w,int y,int eye,int x0,int side){
                    for(int step=0;step<40;++step){
                        int x=x0+side*step;
                        if(pixels[4*((2*y+eye)*w+x)]>130)return x;
                    }
                    return -1;
                };
                if(flip==0){
                    for(int eye:{0,1})for(int x=edge-8;x<=edge+8;++x){
                        auto vertical=[&](const auto& pixels){
                            for(int y=limit-8;y<=limit+8;++y)
                                if(pixels[4*((2*y+eye)*w+x)]>130)return y;
                            return -1;
                        };
                        const int expected=vertical(ref),observed=vertical(out);
                        require(expected>=0 && observed>=0 && std::abs(expected-observed)<=3,
                                "R11 vertical motion moved a projected boundary");
                    }
                }else{
                    for(int y=limit+5;y<limit+18;++y){
                        const int start=edge-20*flip;
                        int expected=boundary(ref,w,y,occEye,start,flip);
                        int observed=boundary(out,w,y,occEye,start,flip);
                        require(expected>=0 && observed>=0 && std::abs(expected-observed)<=1,
                                "R04 rendered midpoint moved a projected boundary");
                    }
                }
                GLuint images[]={rgbA,rgbB,truth,truthDepth,f,r};
                glDeleteTextures(6,images);
            }
            if(flip==0){
                GLuint images[]={a,b,tracks};
                glDeleteTextures(3,images);
                continue;
            }
            // Put both endpoint footprints within FP16 rounding of half
            // a texel and verify the occlusion eye chooses the foreground.
            const auto tieB=layeredDepth(w,h,[&](int x,int y){return layer(x,y,1,0);});
            const auto endpointA=readSurface(projector.resolve(a,shift,0),w,h);
            const auto endpointB=readSurface(projector.resolve(tieB,shift,0),w,h);
            std::fill(guide.begin(),guide.end(),SurfacePixel{float(flip)*.5f/w,0,-1.f,0});
            glBindTexture(GL_TEXTURE_2D,tracks);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_FLOAT,guide.data());
            rendered=projector.resolve(a,shift,0,tieB,tracks,.5f);
            interval=readSurface(rendered,w,h);
            int ties=0;
            for(int x=edge-16;x<edge+16;++x){
                const int i=(limit+8)*w+x;
                const float da=endpointA[i][occEye+1],dna=endpointA[i-flip][occEye+1];
                const float db=endpointB[i][occEye+1],dnb=endpointB[i+flip][occEye+1];
                if(std::max(std::abs(da-dna),std::abs(db-dnb))*scale<1.2f)continue;
                const float expected=std::max({da,dna,db,dnb});
                require(std::abs(interval[i][occEye+1]-expected)*scale<=.05f,"R05 FP16 half-texel tie lost foreground");
                ++ties;
            }
            require(ties>0,"R05 missing cliff tie");
            GLuint images[]={a,b,tieB,tracks};
            glDeleteTextures(4,images);
        }
    }
    projector.release();
    require(!projector.reachTexture(),"R19 released reach handle");
    checkGl("R20 projection and interval");
    glDeleteProgram(stereo);
    glDeleteProgram(mid);
    std::puts("PASS R04 moving midpoint RGB and geometry, R05 mirrored ties, R11 vertical motion, R19 resize/fallback, R20 partial tiles");
}

// Two narrow silhouettes touch and then one leaves. Their apparent width
// jumps, but the material at the centre of the first one hasn't moved.
void testTrackOwnership(const std::string& midFs){
    constexpr int w=65,h=8;
    const uint8_t aColor[]={39,167,84,255},bColor[]={207,73,123,255};
    const GLuint a=createTexture2D(1,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,aColor);
    const GLuint b=createTexture2D(1,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,bColor);
    const SurfacePixel tracks[]={{0,0,0,0},{0,0,1,0}}; // Opposite one-sided owners.
    const GLuint guide=createTexture2D(2,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,tracks);
    const auto program=buildProgram(pilivr::kMotionSurface);
    Target target(w,h);
    glUseProgram(program);
    for(int unit=0;unit<3;++unit){
        const GLuint tex[]={a,b,guide};
        const char* name[]={"A","B","guide"};
        glActiveTexture(GL_TEXTURE0+unit);
        glBindTexture(GL_TEXTURE_2D,tex[unit]);
        glUniform1i(glGetUniformLocation(program,name[unit]),unit);
    }
    glUniform1f(glGetUniformLocation(program,"phase"),.5f);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    std::vector<uint8_t> pixels(w*h*4);
    glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());

    constexpr float near=.74f,far=.33f,shift=.08f;
    const GLuint da=layeredDepth(w,h,[](int,int){return near;});
    const GLuint db=layeredDepth(w,h,[](int,int){return far;});
    // The camera renderer evaluates the same guide a second time on
    // physical depths. A mixed footprint must pick the same source as RGB.
    const GLuint material=cameraMap(w,h);
    glBindFramebuffer(GL_FRAMEBUFFER,target.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,material,0);
    glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,da);
    glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,db);
    glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,guide);
    glDrawArrays(GL_TRIANGLES,0,3);
    const auto midDepth=readSurface(material,w,h);
    pilivr::StereoProjector projector;
    const auto view=projector.resolve(da,shift,0,db,guide,.5f);
    require(view,"R21 interval ownership projection");
    const auto geom=readSurface(projector.reachTexture(),w,h);
    for(int x=w/2-3;x<=w/2+2;++x){
        const auto* expected=x<w/2?aColor:bColor;
        for(int c=0;c<3;++c)require(pixels[4*(4*w+x)+c]==expected[c],"R21 midpoint RGB blended opposite ownership");
        require(std::abs(midDepth[4*w+x][2]-(x<w/2?near:far))<.001f,"R21 camera material and RGB diverged");
        require(std::abs(geom[4*w+x][2]-(x<w/2?near:far))<.001f,"R21 midpoint camera geometry ownership");
    }
    glDeleteProgram(program);
    const GLuint textures[]={a,b,guide,da,db,material};
    glDeleteTextures(6,textures);
    std::puts("PASS R21 shared guide color and geometry ownership");

    // Supply deterministic tracks to the real visibleMotion function. The
    // right neighbor's displacement matches this pixel, but its weight does not.
    std::string probe=midFs;
    replaceOnce(probe,"vec3 motionAt(vec2 q){","vec3 estimateMotionAt(vec2 q){");
    replaceOnce(probe,"vec3 visibleMotion(vec2 q){",R"glsl(
vec3 motionAt(vec2 q){return q.x>0.6?vec3(0.125,0.0,1.0):vec3(0.0,0.0,phase());}
vec3 visibleMotion(vec2 q){
)glsl");
    probe.replace(probe.rfind("void main(){"),std::string::npos,
                  "void main(){color=vec4(visibleMotion(vec2(0.5)+uv*1e-6),1.0);}");
    const auto neighborProgram=buildProgram(probe);
    std::vector<uint8_t> left(w*4,255),right(w*4,255);
    for(int x=0;x<w;++x){
        std::fill_n(&left[4*x],3,x<w/2-3?88:20);
        std::fill_n(&right[4*x],3,x>w/2+3?98:200);
    }
    const GLuint leftTex=createTexture2D(w,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,left.data());
    const GLuint rightTex=createTexture2D(w,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,right.data());
    const GLuint depth=createDepthTex(1,1,{.45f});
    const GLuint flow=createTexture2D(4,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
    const auto result= cameraMap(1,1);
    glBindFramebuffer(GL_FRAMEBUFFER,target.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,result,0);
    glUseProgram(neighborProgram);
    const GLuint ids[]={leftTex,rightTex,depth,depth,flow};
    const char* names[]={"A","B","DA","DB","F"};
    for(int unit=0;unit<5;++unit){
        glActiveTexture(GL_TEXTURE0+unit);
        glBindTexture(GL_TEXTURE_2D,ids[unit]);
        glUniform1i(glGetUniformLocation(neighborProgram,names[unit]),unit);
    }
    glUniform1f(glGetUniformLocation(neighborProgram,"phaseBias"),.20f);
    glViewport(0,0,1,1);
    // This probe returns visibleMotion before packing. All guide producers
    // must score the neighboring track using this pixel's own weight.
    for(int mode:{2,4,5}){
        glBindFramebuffer(GL_FRAMEBUFFER,target.fbo);
        glUniform1i(glGetUniformLocation(neighborProgram,"mid"),mode);
        glDrawArrays(GL_TRIANGLES,0,3);
        const auto m=readSurface(result,1,1).front();
        require(std::abs(m[0]-.125f)<.001f && std::abs(m[2]-.40f)<.001f,
                "R22 winning neighbor retained another pixel's temporal ownership, mid="+std::to_string(mode));
    }
    const GLuint cleanup[]={leftTex,rightTex,depth,flow,result};
    glDeleteTextures(5,cleanup);
    glDeleteProgram(neighborProgram);
    std::puts("PASS R22 neighbor displacement with local temporal ownership");
}

struct CacheScene {
    static constexpr int w=256,h=192,left=106,right=150,doorL=109,doorR=147,cy=h/2;
    static constexpr float far=.34f,near=.89f,shift=.052f;
    enum Image {Clear,Occluded,PanStart,Panned,Flicker};
    static bool body(int x,int y){return x>=left && x<right && y>=10 && y<h-10;}
    static int wall(int x){
        if(x<76 || x>=180)return ((x+12)/16)%2?182:147;
        return x>=doorL && x<doorR?106:190;
    }
    static int panWall(int x){return x<20 || (x>=100 && x<204)?143:187;}
    static GLuint rgb(Image image){
        std::vector<uint8_t> p(w*h*4,255);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int value=wall(x);
            if(image==PanStart || image==Panned)value=panWall(x-(image==Panned?1:0));
            if(image==Occluded && body(x,y))value=43;
            if(image==Flicker && x>=80 && x<96 && y>=64 && y<112)value=44;
            std::fill_n(&p[4*(y*w+x)],3,value);
        }
        return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,p.data());
    }
};

void testProjectedBgHistory(const std::string& fs,const std::string& midFs){
    using S=CacheScene;
    constexpr int w=S::w,h=S::h;
    const auto clear=S::rgb(S::Clear),covered=S::rgb(S::Occluded);
    const auto flat=layeredDepth(w,h,[](int,int){return S::far;});
    const auto body=layeredDepth(w,h,[](int x,int y){return S::body(x,y)?S::near:S::far;});
    const auto panStart=S::rgb(S::PanStart),pan=S::rgb(S::Panned),flicker=S::rgb(S::Flicker);
    const SurfacePixel zero{};
    const auto flow=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&zero);
    const auto generic=buildProgram(fs),motion=buildProgram(midFs);
    const auto fixed=projectedProgram(fs);
    pilivr::ProjectedBgCache cache(true);
    pilivr::StereoProjector projector;
    pilivr::ProjectedBgInputs in;
    in.rgbW=in.depthW=w;
    in.rgbH=in.depthH=h;
    in.pts=0;
    auto publish=[&](GLuint rgb,GLuint depth){
        in.rgb=rgb;in.layeredDepth=depth;
        require(cache.update(in) && cache.valid(),"cache frame update");
        in.pts+=33333333;
    };
    auto seed=[&](GLuint rgb,GLuint depth){
        for(int f=0;f<4;++f)publish(rgb,depth);
    };
    auto eyes=[&](StereoPrograms prog,GLuint rgb,GLuint depth,bool useCache,float hx=0.f,float hy=0.f){
        auto view=projector.resolve(depth,S::shift,0,0,0,0,1.f,rgb,0,hx);
        const auto reach=projector.reachTexture();
        const GLuint col=useCache?cache.colorTex():0,geom=useCache?cache.geomTex():0;
        const auto result=renderStereo(prog,w,h,2,rgb,view,S::shift,0,hx,hy,false,0,reach,1.f,col,geom,1.f,0);
        if(prog.reveal)
            requireRgbParity(result,renderStereo(generic,w,h,2,rgb,view,S::shift,0,hx,hy,false,0,reach,1.f,col,geom,1.f,0),
                             "R18 two-draw temporal cache parity");
        return result;
    };
    auto pixel=[](int eye,int x,int y){return 4*((y*2+eye)*w+x);};

    seed(clear,flat);
    auto geom=readSurface(cache.geomTex(),w,h);
    require(geom[S::cy*w+S::doorL+1][3]>=.95f,"R23 clean doorway did not mature");
    const auto ref=eyes(generic,clear,flat,false);
    publish(covered,body);
    geom=readSurface(cache.geomTex(),w,h);
    require(geom[S::cy*w+S::doorL+1][3]>=.95f && geom[S::cy*w+S::doorL+1][1]>.02f,
            "R23 foreground replaced older background");
    const auto occludedCol=readCacheColor(cache.colorTex(),w,h);
    const int witness=S::cy*w+S::doorL+1;
    const int uncertain=S::cy*w+S::left-1;
    require(geom[witness][1]>.032f && geom[witness][1]<.034f && occludedCol[witness][3]==0,
            "R30 newly occluded geometry kept stale exterior trust after 33.3 ms");
    require(geom[uncertain][3]>=.95f && geom[uncertain][1]>.032f && occludedCol[uncertain][3]==0,
            "R30 contaminated observation kept stale exterior trust");
    auto doorEdge=[&](const std::vector<uint8_t>& data,int eye,int y){
        const int side=eye==0?1:-1;
        const int start=eye==0?S::left-6:S::right+6;
        for(int offset=0;offset<15;++offset){
            int x=start+side*offset;
            int value=data[pixel(eye,x,y)];
            if(value<148)return x;
        }
        throw std::runtime_error("R23 doorway transition missing");
    };
    for(auto program:{StereoPrograms{generic},fixed}){
        const auto filled=eyes(program,covered,body,true);
        for(int eye:{0,1}){
            const int expected=doorEdge(ref,eye,2);
            for(int y:{S::cy-28,S::cy,S::cy+28}){
                const int actual=doorEdge(filled,eye,y);
                require(std::abs(actual-expected)<=2,"R23 doorway shifted by more than 2 pixels, eye "+
                        std::to_string(eye)+", expected "+std::to_string(expected)+", got "+std::to_string(actual));
                const int inside=expected+(eye==0?1:-1);
                require(std::abs(int(filled[pixel(eye,inside,y)])-int(ref[pixel(eye,inside,y)]))<=6,
                        "R23 restored doorway color");
                require(std::abs(int(filled[pixel(eye,w/2,y)])-43)<=2,"R23 cache painted opaque foreground");
            }
        }
    }
    for(float cropH:{.76f,1.f}){
        constexpr float cropW=.86f,hpX=.0015f,hpY=-.004f;
        const auto view=projector.resolve(body,S::shift,0,0,0,0,cropW,covered,0,hpX);
        const auto reaches=projector.reachTexture();
        auto cropped=[&](StereoPrograms programs,GLuint reach){
            return renderStereo(programs,w,h,2,covered,view,S::shift,0,hpX,hpY,false,0,
                                reach,cropW,cache.colorTex(),cache.geomTex(),cropH,1);
        };
        const auto twoDraws=cropped(fixed,reaches);
        requireRgbParity(cropped(generic,reaches),twoDraws,"R18 cropped reveal and edge fade parity");
        require(twoDraws!=cropped(fixed.base,reaches),"R18 cropped reveal draw had no effect");
        requireRgbParity(cropped(generic,0),cropped(fixed,0),"R18 missing reach retains the base pass");
    }
    std::puts("PASS R23 mature cache restores both vertical doorway edges");

    // Static A and B, with an occluder and a published history behind it.
    std::vector<uint8_t> genericMid;
    for(auto program:{StereoPrograms{generic},fixed}){
        constexpr float hpX=.0015f,hpY=-.004f;
        const auto source=eyes(program,covered,body,true,hpX,hpY);
        const auto generation=cache.gen();
        const auto mid=renderMid(motion,w,h,covered,covered,body,body,flow,flow,S::shift,
                                 false,0,0,.5f,0,&projector,program,0,0,1.f,hpX,hpY,
                                 cache.colorTex(),cache.geomTex());
        if(program.reveal)requireRgbParity(mid,genericMid,"R18 two-draw midpoint parity");
        else genericMid=mid;
        require(cache.gen()==generation,"R31 midpoint advanced cache");
        int diff=0;
        for(size_t i=0;i<source.size();++i)diff=std::max(diff,std::abs(int(source[i])-int(mid[i])));
        require(diff<=2,"R31 cached real/midpoint alternation with head parallax");
    }
    std::puts("PASS R31 same-generation real and midpoint with head parallax");

    cache.reset();
    seed(covered,body);
    geom=readSurface(cache.geomTex(),w,h);
    require(geom[S::cy*w+S::doorL+1][3]==0.f,"R24 an unseen background acquired history");
    for(auto program:{StereoPrograms{generic},fixed}){
        const auto uncached=eyes(program,covered,body,false);
        const auto filled=eyes(program,covered,body,true);
        for(int eye:{0,1}){
            const int x=doorEdge(ref,eye,2)+(eye==0?1:-1);
            for(int y=S::cy-16;y<=S::cy+16;++y){
                require(filled[pixel(eye,x,y)]>=175,"R24 fabricated doorway or black cache bleed");
                for(int dx=-4;dx<=4;++dx){
                    const int i=pixel(eye,x+dx,y);
                    for(int c=0;c<3;++c)
                        require(std::abs(int(filled[i+c])-int(uncached[i+c]))<=1,
                                "R24 nonexistent doorway history changed the rendered gap");
                }
            }
        }
    }
    std::puts("PASS R24 permanently hidden doorway stays unreconstructed");

    cache.reset();
    seed(panStart,flat);
    // Only 3 of the 32 sample columns change. Both aggregate RGB
    // percentiles pass, so the informative-edge shift must reject the pan.
    geom=readSurface(cache.geomTex(),w,h);
    require(geom[S::cy*w+20][3]>=.95f,"R26 static pan fixture failed to mature");
    publish(pan,flat);
    geom=readSurface(cache.geomTex(),w,h);
    require(geom[S::cy*w+10][3]<.5f && geom[S::cy*w+10][3]>.32f,
            "R26 no-flow pan accepted registration");
    const auto panColor=readCacheColor(cache.colorTex(),w,h);
    require(std::abs(int(panColor[S::cy*w+20][0])-S::panWall(19))<=1 &&
            panColor[S::cy*w+20][3]==0,"R26 panning walls retained stale color or trust");
    // Move the doorway seven pixels right behind a tall occluder. The
    // old dark door at the reveal must not replace the current wall.
    const auto doorwayPan=[&](bool moved){
        std::vector<uint8_t> pixels(w*h*4,255);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int src=x-(moved?7:0);
            int gray=src>=S::doorL && src<S::doorR?77:194;
            // Grid centers are x=4 mod 8. Both before and after the pan
            // those centers stay white, but their immediate neighbors swap.
            if(src<76 || src>=180){
                const int phase=(src+8)%8;
                gray=phase==3 || phase==6?145:194;
            }
            if(moved && S::body(x,y))gray=x<S::left+3 || x>=S::right-3?194:43;
            std::fill_n(&pixels[4*(y*w+x)],3,gray);
        }
        return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    };
    const auto doorBefore=doorwayPan(false),doorAfter=doorwayPan(true);
    constexpr int flowW=w/8,flowH=h/8;
    const std::vector<SurfacePixel> motionLeft(flowW*flowH,SurfacePixel{-7.f,0.f,0.f,0.f});
    const auto reversePan=createTexture2D(flowW,flowH,GL_RGBA16F,GL_RGBA,GL_FLOAT,motionLeft.data());
    constexpr int wallProbe=S::cy*w+92;
    for(bool withFlow:{false,true}){
        cache.reset();
        in.flowMatchesPair=false;
        seed(doorBefore,flat);
        const auto beforePan=readSurface(cache.geomTex(),w,h);
        require(readCacheColor(cache.colorTex(),w,h)[witness][0]==77 &&
                beforePan[witness][3]>=.95f && beforePan[wallProbe][3]>=.95f,
                "R26 missing mature doorway and wall history before the pan");
        in.flowMatchesPair=withFlow;
        in.reverseFlow=reversePan;
        publish(doorAfter,body);
        geom=readSurface(cache.geomTex(),w,h);
        const auto colors=readCacheColor(cache.colorTex(),w,h);
        // This wall sample is unchanged and clean. Reseeding it proves
        // global registration failed rather than rejecting only the door.
        require(geom[wallProbe][3]>.32f && geom[wallProbe][3]<.35f && colors[wallProbe][3]==0 &&
                geom[witness][3]==0.f,"R26 seven-pixel pan retained registered history");
        for(auto program:{StereoPrograms{generic},fixed}){
            const auto output=eyes(program,doorAfter,body,true);
            const int i=pixel(0,108,S::cy);
            require(output[i]==194 && output[i+1]==194 && output[i+2]==194,
                    "R26 panned doorway ghosted into the uncovered wall");
        }
    }
    // Isolate the veto from photometric rejection using identical edges.
    cache.reset();
    in.flowMatchesPair=false;
    seed(doorBefore,flat);
    in.flowMatchesPair=true;
    publish(doorBefore,flat);
    require(readSurface(cache.geomTex(),w,h)[wallProbe][3]<.35f,
            "R26 moving reverse flow could not veto static edges");
    in.flowMatchesPair=false;
    in.reverseFlow=0;
    const GLuint panTextures[]={doorBefore,doorAfter,reversePan};
    glDeleteTextures(3,panTextures);
    std::puts("PASS R26 one- and seven-pixel pans, reverse-flow veto and uncovered wall color");

    cache.reset();
    seed(clear,flat);
    publish(flicker,flat);
    geom=readSurface(cache.geomTex(),w,h);
    constexpr int tv=85*w+84;
    const auto quarantine=geom[tv];
    require(quarantine[3]==0.f && quarantine[1]==0.f && quarantine[2]>=.019f,
            "R29 high-variance TV sample was not quarantined");
    require(geom[85*w+60][3]>=.95f,"R29 local TV flicker discarded static scene");
    for(int i=0;i<4;++i){
        if(i!=0)in.pts+=500000000-33333333;
        publish(i==1?flicker:clear,flat);
        const auto held=readSurface(cache.geomTex(),w,h)[tv];
        const auto color=readCacheColor(cache.colorTex(),w,h)[tv];
        require(held[3]==0.f && held[2]==quarantine[2] && held[1]>.03f && color[0]==0 && color[3]==0,
                "R29 quarantine released before 1.5 seconds");
        if(i==3)require(held[1]>1.5f,"R29 expected quarantine to reach the expiry boundary");
    }
    publish(clear,flat);
    const auto recovered=readSurface(cache.geomTex(),w,h)[tv];
    require(recovered[3]>.32f && recovered[3]<.35f && recovered[1]==0.f && recovered[2]==0.f,
            "R29 stable observation failed to reseed after quarantine expired");
    std::puts("PASS R29 dynamic background quarantine and timed reseed");

    cache.reset();
    seed(clear,flat);
    publish(covered,body);
    const auto repeatedPts=in.pts-33333333;
    const auto before=readSurface(cache.geomTex(),w,h);
    const auto generation=cache.gen();
    auto repeat=in;
    repeat.pts=repeatedPts;
    require(cache.update(repeat) && cache.gen()==generation &&
            readSurface(cache.geomTex(),w,h)==before,"R28 repeat PTS aged or rewrote history");
    auto predicted=in;
    predicted.realDepth=false;
    require(!cache.update(predicted) && cache.valid() && cache.gen()==generation,
            "R28 predicted depth changed continuous history");

    // A was emitted while B was staged. Pausing with C pending skips B.
    // B's completed depth can be used for C, but cannot preserve A's history.
#if defined(__ANDROID__) && defined(PILI_DA2_VARIANT)
    static_assert([]{
        Movie::HeldInput b;
        b.index=1;
        b.motion=true;
        if(b.mergeBoundary({}).cut)return false;
        b.cut=b.gap=true;
        const auto gap=b.mergeBoundary({});
        b.gap=false;
        b.visualCut=true;
        const auto visual=b.mergeBoundary({});
        return gap.cut && gap.gap && visual.cut && visual.visualCut;
    }(),"R28 immediate C lost the staged boundary from B");
#endif
    predicted.cut=true;
    require(!cache.update(predicted) && !cache.valid() && !cache.colorTex() && !cache.geomTex(),
            "R28 paused C retained pre-boundary history with B's depth");
    seed(clear,flat);
    auto assertTentative=[&](){
        auto samples=readSurface(cache.geomTex(),in.rgbW,in.rgbH);
        for(const auto& g:samples)require(g[3]<.5f,"R28 history survived a reset");
    };
    in.cut=true;
    publish(clear,flat);
    assertTentative();
    in.cut=false;
    seed(clear,flat);
    in.reset=true;
    publish(clear,flat);
    assertTentative();
    in.reset=false;
    seed(clear,flat);
    in.pts+=600000000;
    publish(clear,flat);
    assertTentative();
    seed(clear,flat);
    in.pts-=100000000;
    publish(clear,flat);
    assertTentative();
    in.rgb=clear;in.layeredDepth=0;
    require(!cache.update(in) && !cache.valid() && !cache.colorTex() && !cache.geomTex(),"R28 missing depth map");
    publish(clear,flat);
    assertTentative();
    seed(clear,flat);
    const int resizedW=w/2,resizedH=h/2;
    const auto resized=layeredDepth(resizedW,resizedH,[](int,int){return S::far;});
    in.rgbW=in.depthW=resizedW;in.rgbH=in.depthH=resizedH;
    publish(resized,resized);
    assertTentative();
    require(cache.matchesPts(in.pts-33333333),"R28 cached PTS");
    auto invalid=in;
    invalid.layeredDepth=0;
    require(!cache.update(invalid) && !cache.valid(),"R28 invalid input retained history");
    cache.release();
    require(!cache.valid(),"R28 release retained a published texture");

    // The default cap and exact opt-in depth-grid allocation.
    const auto full=createTexture2D(1920,1080,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
    const auto oddDepth=layeredDepth(518,294,[](int,int){return S::far;});
    in.rgbW=1920;in.rgbH=1080;in.depthW=518;in.depthH=294;in.rgb=full;in.layeredDepth=oddDepth;
    const auto sizeIs=[](GLuint tex,int width,int height){
        GLint tw=0,th=0;
        glBindTexture(GL_TEXTURE_2D,tex);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&tw);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_HEIGHT,&th);
        return tw==width && th==height;
    };
    pilivr::ProjectedBgCache fullCache;
    require(fullCache.update(in) && sizeIs(fullCache.geomTex(),960,540),"R28 full-HD cache exceeded 518400 pixels");
    require(cache.update(in) && sizeIs(cache.geomTex(),518,294),"R28 cache did not match the enhanced depth grid");
    const auto bottomRight=readSurface(cache.geomTex(),518,294).back();
    require(bottomRight[3]>.32f && bottomRight[3]<.35f,"R28 partial depth-tile workgroup did not seed");
    fullCache.release();
    cache.release();
    checkGl("R28 cache lifecycle");
    std::puts("PASS R28 cache PTS, cut, resize, missing depth and allocation lifecycle");

    const GLuint textures[]={clear,covered,flat,body,panStart,pan,flicker,flow,resized,full,oddDepth};
    glDeleteTextures(11,textures);
    deleteProjectedProgram(fixed);
    for(auto id:{generic,motion})glDeleteProgram(id);
}

void testLateNormalizationCut(const std::string& fs){
#if defined(__ANDROID__) && defined(PILI_DA2_VARIANT)
    constexpr Movie::HeldInput::Boundary boundary{false,false,false};
    static_assert(!boundary.cacheCut(false) && boundary.cacheCut(true),
                  "R28 exact depth lost the late normalization cut");
#endif
    constexpr int w=448,h=252,cy=h/2,left=134,right=left+176;
    constexpr int64_t step=40000000;
    constexpr float shift=.036f,conv=.14f;
    pilivr::DepthNormalization zip(w,h);
    pilivr::DepthScene scene;
    std::vector<float> raw(w*h);
    const auto frame=[&](bool covered){
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int i=y*w+x;
            auto* rgb=&zip.rgba[4*i];
            const bool foreground=covered && x>=left && x<right;
            // Textured walls provide registration evidence outside the edit.
            const int gray=(x<100 || x>=340) && (x/3+y/11)%2?155:110;
            std::fill_n(rgb,3,gray);
            // Red covers 39.29% of the frame but changes luma by at most 0.017.
            if(foreground){rgb[0]=250;rgb[1]=rgb[2]=67;}
            else if(x>=left+2 && x<left+8){rgb[0]=5;rgb[1]=138;rgb[2]=145;}
            rgb[3]=255;
            raw[i]=foreground?.89f:(x<64?.30f:.34f);
        }
        return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.data());
    };
    const auto depth=[&](){return layeredDepth(w,h,[&](int x,int y){return raw[y*w+x];});};
    const auto clear=frame(false),flat=depth();
    for(int i=0;i<4;++i){
        require(!scene.update(zip.rgba.data(),w,h,0,0,w,h,true),"R28 unexpected warmup boundary");
        const bool reset=zip.normalize(raw.data(),false,!zip.history,true,false);
        require(zip.history && reset==(i==0),"R28 invalid normalization history");
    }
    const auto covered=frame(true),body=depth();
    pilivr::DepthTimeline timeline;
    timeline.lastPts=4*step;
    const bool gap=timeline.discontinuity(5*step);
    const bool visualCut=scene.update(zip.rgba.data(),w,h,0,0,w,h,true);
    const bool cut=zip.normalize(raw.data(),false,visualCut || gap,true,false);
    require(!visualCut && !gap && cut && zip.history,"R28 expected a late chroma cut with valid depth");

    // RegOut.state and DonorDispatch.donorCount are both the fourth SSBO word.
    const auto readWord=[](GLuint buffer,int index){
        require(buffer!=0,"R28 missing compute buffer");
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
        const void* p=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,index*sizeof(GLuint),sizeof(GLuint),GL_MAP_READ_BIT);
        require(p!=nullptr,"R28 compute buffer readback");
        GLuint value;
        std::memcpy(&value,p,sizeof(value));
        require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER),"R28 corrupt compute buffer");
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        return value;
    };
    pilivr::StereoProjector projector;
    lastStorage3=0;
    const auto view=projector.resolve(body,shift,conv,0,0,0,1.f,covered);
    require(view && projector.donorTexture(0) && projector.donorTexture(1) && readWord(lastStorage3,3)>0,
            "R28 missing compact donor search");
    const auto full=projectedProgram(fs);
    const auto donor=buildProgram(pilivr::donorRevealShader(fs),pilivr::kSparseRevealVertex);
    const auto reference=renderStereo(full,w,h,2,covered,view,shift,conv,0,0,false,0,projector.reachTexture());
    // Withhold the cut as a control. Both paths must actually expose the old stripe.
    for(bool sparse:{false,true})for(bool propagate:{false,true}){
        pilivr::ProjectedBgCache cache(true);
        pilivr::ProjectedBgInputs in{clear,flat,0,0,w,h,w,h,0};
        for(int f=0;f<4;++f){
            in.pts+=step;
            require(cache.update(in),"R28 stripe warmup");
        }
        constexpr int hidden=cy*w+left+5;
        require(readSurface(cache.geomTex(),w,h)[hidden][3]==1.f,"R28 stripe did not mature");
        in.pts+=step;
        in.rgb=covered;
        in.layeredDepth=body;
        in.realDepth=true;
        in.cut=(propagate && cut) || visualCut || gap;
        lastStorage0=0;
        require(cache.update(in) && cache.matchesPts(in.pts),"R28 exact-depth update");
        constexpr GLuint registered=1,cutOrReset=4;
        require(readWord(lastStorage0,3)==(propagate?cutOrReset:registered),"R28 wrong cache registration state");
        require(readSurface(cache.geomTex(),w,h)[hidden][3]==(propagate?0.f:1.f),
                "R28 wrong hidden background maturity");
        const auto eyes=renderStereo(sparse?StereoPrograms{full.base,donor}:full,w,h,2,covered,view,
            shift,conv,0,0,false,0,projector.reachTexture(),1.f,cache.colorTex(),cache.geomTex(),1.f,0,
            sparse?projector.donorTexture(0):0,sparse?projector.donorTexture(1):0,sparse?&projector:nullptr);
        if(propagate)requireRgbParity(reference,eyes,sparse?"R28 sparse reveal after cut":"R28 full reveal after cut");
        for(int x=132;x<=136;++x){
            const auto* rgb=&eyes[4*(cy*2*w+x)];
            const std::array<int,3> expected=propagate?std::array<int,3>{110,110,110}:std::array<int,3>{5,138,145};
            for(int c=0;c<3;++c)require(std::abs(rgb[c]-expected[c])<=1,
                propagate?"R28 previous shot leaked into reveal":"R28 control missed previous-shot cyan");
        }
    }
    glDeleteProgram(donor);
    deleteProjectedProgram(full);
    const GLuint textures[]={clear,flat,covered,body};
    glDeleteTextures(4,textures);
    checkGl("R28 late normalization cut");
    std::puts("PASS R28 late chroma cut clears exact-depth background in full and compact sparse reveals");
}

void testProjectedFillGuards(const std::string& fs){
    constexpr int w=256,h=96,sx=w/2,sy=h/2;
    constexpr float shift=.05f,bgDepth=.34f,reach=3.f/(w*shift),layer=bgDepth-.5f+reach;
    std::string probe=fs;
    probe.replace(probe.rfind("void main(){"),std::string::npos,R"glsl(
uniform vec2 probeSource;
uniform float probeReach,probeLayer;
void main(){
    vec2 source=probeSource+uv*1e-7;
    float s=eye==0?1.0:-1.0;
    vec2 dst=source+vec2(s*offset*probeLayer,0.0);
    vec3 original=textureLod(movie,source,0.0).rgb;
    vec3 view=vec3(probeLayer,probeLayer,-1.0);
    color=vec4(extendBackground(movie,depthMap,dst,source,original,view,offset,
                               reachMap,hasReachMap,probeReach,sourceRect),1.0);
}
)glsl");
    const auto generic=buildProgram(probe),fixed=revealProgram(probe);
    enum Case {RejectedFirst,DonorsDisagree,ExteriorDisagrees,InvalidFront,PinkOne,PinkTwo,
               ArchitecturalEdge,ShortEdge,GrayMark,PartialTemporal};
    const SurfacePixel temporalGeom{bgDepth,0,0,1};
    const uint8_t temporalCol[]={94,94,94,108};
    const auto temporalG=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&temporalGeom);
    const auto temporalC=createTexture2D(1,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,temporalCol);
    for(int eye:{0,1})for(Case scenario:{RejectedFirst,DonorsDisagree,ExteriorDisagrees,InvalidFront,PinkOne,
                                         PinkTwo,ArchitecturalEdge,ShortEdge,GrayMark,PartialTemporal}){
        const int side=eye==0?1:-1;
        const bool pink=scenario==PinkOne || scenario==PinkTwo;
        const bool fringe=pink || scenario==ArchitecturalEdge || scenario==ShortEdge || scenario==GrayMark;
        const bool temporal=scenario==PartialTemporal;
        const int frontStart=scenario==PinkOne?1:scenario==PinkTwo?2:3;
        const int want=sx+3*side;
        const int wall=scenario==InvalidFront?165:190;
        std::vector<uint8_t> pixels(w*h*4,255);
        std::vector<SurfacePixel> view(w*h),raw(w*h);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int q=side*(x-sx);
            float d=bgDepth-.5f;
            if(temporal || fringe || std::abs(y-sy)<2){
                d=layer;
                if(q>=1 && scenario!=InvalidFront)d+=1.f/(shift*w);
            }
            view[y*w+x]={bgDepth,d,d,-1.f};
            raw[y*w+x]={0,0,bgDepth,1.f};
            if(fringe && q>=frontStart)raw[y*w+x][2]=.72f;
            if(scenario==ShortEdge && x==sx && y==sy)raw[y*w+x][2]+=.018f;
            auto* rgb=&pixels[4*(y*w+x)];
            std::fill_n(rgb,3,wall);
            if(fringe){
                if(pink){
                    const uint8_t wallRgb[]={186,189,199},pink[]={177,171,184},front[]={143,103,127};
                    const uint8_t* c=x==want?front:x==sx && y==sy?pink:wallRgb;
                    std::copy_n(c,3,rgb);
                }else if(x==want){
                    std::fill_n(rgb,3,45);
                }else if(x==sx && (scenario==ArchitecturalEdge ||
                          (scenario==ShortEdge && y>=sy-1 && y<=sy+2) || y==sy)){
                    std::fill_n(rgb,3,100);
                }
            }else if(!temporal && x==want && std::abs(y-sy)>2){
                int donor=106;
                if(scenario==RejectedFirst && std::abs(y-sy)==4)donor=40;
                if(scenario==RejectedFirst && std::abs(y-sy)==6)donor=160;
                if(scenario==DonorsDisagree && y>sy)donor=172;
                std::fill_n(rgb,3,donor);
            }else if(scenario==ExteriorDisagrees && x==sx-side && std::abs(y-sy)>2){
                std::fill_n(rgb,3,45);
            }
        }
        const GLuint rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        const GLuint map=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,view.data());
        const GLuint reachMap=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,raw.data());
        std::vector<uint8_t> reference;
        for(GLuint program:{generic,fixed}){
            glUseProgram(program);
            glUniform2f(glGetUniformLocation(program,"probeSource"),(sx+.5f)/w,(sy+.5f)/h);
            glUniform1f(glGetUniformLocation(program,"probeReach"),reach);
            glUniform1f(glGetUniformLocation(program,"probeLayer"),layer);
            const auto out=renderStereo(program,1,1,2,rgb,map,shift,0,0,0,false,0,reachMap,1.f,
                                        temporal?temporalC:0,temporal?temporalG:0);
            if(program==fixed)requireRgbParity(reference,out,"R18 reveal fill guard parity");
            else reference=out;
            const auto i=4*eye;
            switch(scenario){
            case RejectedFirst:
                require(std::abs(int(out[i])-106)<=2,"R14 rejected first donor prevented later valid probes");
                break;
            case DonorsDisagree:
                require(std::abs(int(out[i])-190)<=2,"R14 conflicting spatial donors repainted gap");
                break;
            case ExteriorDisagrees:
                require(std::abs(int(out[i])-190)<=2,"R16 exterior disagreement approved spatial donors");
                break;
            case InvalidFront:
                require(std::abs(int(out[i])-165)<=2,"R15 invalid reference repainted foreground rim");
                break;
            case PinkOne:
            case PinkTwo:
                require(out[i]>=182 && out[i+1]>=182 && out[i+2]>=193,"R25 faint pink streak survived correction");
                break;
            case ArchitecturalEdge:
            case ShortEdge:
            case GrayMark:
                require(out[i]==100,"R25 fringe correction repainted a dark architectural feature");
                break;
            case PartialTemporal:
                require(std::abs(int(out[i])-142)<=1,"partial temporal confidence was applied twice");
                break;
            }
        }
        const GLuint tex[]={rgb,map,reachMap};
        glDeleteTextures(3,tex);
    }
    glDeleteProgram(generic);
    glDeleteProgram(fixed);
    glDeleteTextures(1,&temporalC);
    glDeleteTextures(1,&temporalG);
    std::puts("PASS R14–R17 donor rejection, R25 short edges and chromatic fringe, and linear temporal blending");
}

void testBgCacheFilter(const std::string& fs){
    std::string probe=fs;
    probe.replace(probe.rfind("void main(){"),std::string::npos,R"glsl(
uniform vec2 filterWant,filterExt;
void main(){
    vec3 rgb;
    float w;
    bool ok=sampleBgCache(bgCacheCol,bgCacheGeom,filterWant+uv*1e-7,filterExt,
                          -0.16,sourceRect,rgb,w);
    color=ok?vec4(rgb,w):vec4(1.0,0.0,1.0,0.0);
}
)glsl");
    const auto generic=buildProgram(probe),fixed=revealProgram(probe);
    auto sample=[&](GLuint program,GLuint col,GLuint geo,float x,float y,float ex,float ey){
        glUseProgram(program);
        glUniform2f(glGetUniformLocation(program,"filterWant"),x,y);
        glUniform2f(glGetUniformLocation(program,"filterExt"),ex,ey);
        return renderStereo(program,1,1,1,col,geo,.05f,0,0,0,false,0,0,1,col,geo);
    };
    for(int scenario=0;scenario<6;++scenario){
        SurfacePixel geom[16]{};
        uint8_t pixels[64]{};
        auto valid=[&](int x,int y,float age,float depth,int trust){
            const int i=4*y+x;
            geom[i]={depth,age,0,1};
            auto* p=&pixels[4*i];
            p[0]=186;p[1]=189;p[2]=199;p[3]=uint8_t(trust);
        };
        valid(0,0,scenario==2?.3f:scenario==5?.0333f:0.f,.34f,scenario==3?46:255);
        valid(2,1,0.f,.34f,0);
        if(scenario!=1)valid(2,2,0.f,scenario==4?.66f:.34f,0);
        const auto col=createTexture2D(4,4,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
        const auto geo=createTexture2D(4,4,GL_RGBA16F,GL_RGBA,GL_FLOAT,geom);
        const auto expected=sample(generic,col,geo,.5f,.5f,.125f,.125f);
        {
            const auto out=sample(fixed,col,geo,.5f,.5f,.125f,.125f);
            requireRgbParity(expected,out,"R18 validated cache filter parity");
            if(scenario==0){
                require(out[0]==186 && out[1]==189 && out[2]==199 && out[3]>=254,
                        "R30 invalid black corners darkened validated filtering");
            }else{
                require(out[3]==0 && out[0]==255 && out[2]==255,
                        "R30 insufficient corners or exterior trust approved cache");
            }
        }
        glDeleteTextures(1,&col);
        glDeleteTextures(1,&geo);
    }
    using S=CacheScene;
    const auto clear=S::rgb(S::Clear),covered=S::rgb(S::Occluded);
    const auto flat=layeredDepth(S::w,S::h,[](int,int){return S::far;});
    const auto body=layeredDepth(S::w,S::h,[](int x,int y){return S::body(x,y)?S::near:S::far;});
    pilivr::ProjectedBgCache cache(true);
    pilivr::ProjectedBgInputs in{clear,flat,0,0,S::w,S::h,S::w,S::h,0};
    for(int i=0;i<4;++i){
        require(cache.update(in),"R30 cache seed");
        in.pts+=33300000;
    }
    constexpr float y=(S::cy+.5f)/S::h;
    constexpr float want=(S::doorL+6.5f)/S::w,ex=(S::doorL+2.5f)/S::w;
    for(auto program:{generic,fixed})
        require(sample(program,cache.colorTex(),cache.geomTex(),want,y,ex,y)[3]>=254,
                "R30 fresh witness fixture did not approve the sample");
    in.rgb=covered;
    in.layeredDepth=body;
    require(cache.update(in),"R30 exterior occlusion update");
    for(auto program:{generic,fixed})
        require(sample(program,cache.colorTex(),cache.geomTex(),want,y,ex,y)[3]==0,
                "R30 exterior witness still approved the cache after 33.3 ms of occlusion");
    const GLuint textures[]={clear,covered,flat,body};
    glDeleteTextures(4,textures);
    glDeleteProgram(generic);
    glDeleteProgram(fixed);
    std::puts("PASS R30 invalid cache corners, depth mismatch and stale exterior");
}

void testSurfaceHistory(){
    constexpr int w=518,h=85,centre=210;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"surface history compute");
    const GLuint map=cameraMap(w,h);
    GLuint fbo=0;
    glGenFramebuffers(1,&fbo);
    pilivr::TemporalFrameParams t;
    t.enabled=true;
    std::vector<float> depth(w*h);
    std::vector<uint8_t> img(w*h*4,255);
    enum State { Apart, Touch, Gone };
    auto run=[&](State state,bool reset=false,bool cut=false,float perturbation=0.f){
        for(int i=0;i<w*h;i++){
            const int x=i%w-centre;
            const bool near=(std::abs(x)<=6 && state!=Gone) || (x<27 && x>=(state==Touch?7:14));
            depth[i]=near?.92f+perturbation:.1f;
            img[i*4]=near?223:43;
            img[i*4+1]=near?101:54;
            img[i*4+2]=near?74:126;
        }
        const auto rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,img.data());
        t.reset=reset;
        t.sceneCut=cut;
        require(gpu.run(depth.data(),rgb,map,w,h,.032f,16.f/9,&t,0,0,true),"history dispatch");
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,map,0);
        float pixel[4]{};
        glReadPixels(centre,h/2,1,1,GL_RGBA,GL_FLOAT,pixel);
        checkGl("history readback");
        glDeleteTextures(1,&rgb);
        require(pixel[3]==2.f,"missing camera surface tag");
        return pixel[2];
    };
    const float initial=run(Apart,true);
    for(int i=0;i<5;i++)require(std::abs(run(Apart)-initial)<.002f,"static surface drift");
    const float tracked=run(Touch);
    const float fresh=run(Touch,true);
    const float revealed=run(Gone);
    const float background=run(Gone,true);
    require(std::abs(fresh-initial)<=.020f,"physical depth changed with silhouette contact");
    require(std::abs(tracked-initial)<=.020f,"tracked physical depth changed with contact");
    require(std::abs(revealed-background)<=.002f,"old foreground left on exposed background");
    require(initial-background>.20f,"physical foreground was flattened");
    run(Apart,true);
    require(std::abs(run(Touch,false,true)-fresh)<.002f,"surface leaked across cut");
    run(Apart,true);
    gpu.resetTemporal();
    require(std::abs(run(Touch)-fresh)<.002f,"surface leaked across seek");
    constexpr float perturbation=.03f;
    // Isolate camera history from the upstream scalar depth stabilizer.
    t.panScale=0.f;
    t.cfg.staticMaxStep=0.f;
    run(Apart,true);
    for(int i=0;i<5;++i)run(Apart);
    const float trackedDelta=std::abs(run(Apart,false,false,perturbation)-initial);
    const float perturbed=run(Apart,true,false,perturbation);
    const float freshDelta=std::abs(perturbed-initial);
    require(freshDelta>.002f && trackedDelta<.50f*freshDelta,"physical depth history did not attenuate a raw perturbation");
    run(Apart,true);
    require(std::abs(run(Apart,false,true,perturbation)-perturbed)<.002f,"perturbation leaked across cut");
    run(Apart,true);
    gpu.resetTemporal();
    require(std::abs(run(Apart,false,false,perturbation)-perturbed)<.002f,"perturbation leaked across seek");
    std::printf("[Surface] contact jump %.4f -> %.4f, reveal error %.4f, perturbation %.4f -> %.4f\n",
                fresh-initial,tracked-initial,std::abs(revealed-background),freshDelta,trackedDelta);
    glDeleteFramebuffers(1,&fbo);
    glDeleteTextures(1,&map);
}

void testConnectedRidges(){
    constexpr int w=518,h=48,cx=252,cy=h/2;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"branch compute");
    const GLuint map=cameraMap(w,h);
    GLuint fbo=0;
    glGenFramebuffers(1,&fbo);
    std::vector<float> depth(w*h);
    std::vector<uint8_t> img(w*h*4,255);
    // Keep the same visible tip. Connect it to a wider foreground only
    // when both the appearance and the depth support the full path.
    enum Case { Joined, Gap, Paint, MissingColour, MissingDepth, Detached, Tip };
    float leastLift=1.f,leak=0.f;
    for(int slope:{-1,0,1})for(int dir:{-1,1})for(int tone:{0,1}){
        auto run=[&](Case scene){
            for(int i=0;i<w*h;i++){
                int t=(i/w-cy)*dir,x=i%w-cx-slope*t;
                bool core=t>=5 && t<=16 && std::abs(x)<=28 && scene!=Detached;
                bool narrow=t>=(scene==Tip?0:-3) && t<5 && std::abs(x)<=1;
                bool gap=t==2 && scene==Gap;
                bool valley=(t==2 || t==3) && scene==MissingDepth;
                bool near=core||(narrow && !gap && scene!=Paint);
                bool ink=core||(narrow && !gap && !(t==2 && scene==MissingColour));
                depth[i]=valley?.07f:core?.94f:near?.52f:.43f;
                for(int k=0;k<3;k++)img[4*i+k]=(ink!=bool(tone))?61:196;
            }
            GLuint rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,img.data());
            require(gpu.run(depth.data(),rgb,map,w,h,.027f,16.f/9,nullptr,0,0,true),"branch dispatch");
            glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,map,0);
            float pixel[4]{};
            glReadPixels(cx,cy,1,1,GL_RGBA,GL_FLOAT,pixel);
            checkGl("branch");
            if(scene==Tip){
                // The inverse uses three rows plus bilinear filtering.
                // Extend visibility (G) only, never material depth (B).
                float row[4]{};
                for(int j=1;j<=3;j++){
                    glReadPixels(cx,cy-j*dir,1,1,GL_RGBA,GL_FLOAT,row);
                    require(row[2]<pixel[2]-.16f,"ridge overwrote the far surface");
                    if(j<=2)require(row[1]>pixel[2]-.02f,"tip fell into the background");
                    else require(std::abs(row[1]-row[2])<.02f,"oversized tip footprint");
                }
                checkGl("ridge tip");
            }
            glDeleteTextures(1,&rgb);
            return pixel[2];
        };
        run(Tip);
        const float alone=run(Detached);
        leastLift=std::min(leastLift,run(Joined)-alone);
        for(Case other:{Gap,Paint,MissingColour,MissingDepth})
            leak=std::max(leak,run(other)-alone);
    }
    std::printf("[Surface] connected lift %.4f, false lift %.4f\n",leastLift,leak);
    require(leastLift>.16f && leak<.02f,"thin ridge detached or crossed a gap");
    glDeleteFramebuffers(1,&fbo);
    glDeleteTextures(1,&map);
}

// Render endpoints + the true half-time scene independently. The
// synthesized frame is given only the endpoints and block motion. A
// stable centre alone would miss splits and opposing width changes.
// Two neighbouring silhouettes in front of a stationary vertical pattern.
// R identifies foreground independently of the G texture behind it. A
// geometry-only audit misses pixels overwritten by background extension.
void testSilhouetteOwnership(const std::string& fs){
    constexpr int w=518,h=59,W=1920,H=216;
    constexpr float shift=.027f,conv=.168f;
    auto color=buildProgram(fs);
    auto audit=buildProgram(makeAuditSource(fs));
    pilivr::StereoProjector projector;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"silhouette compute");
    GLuint map=cameraMap(w,h);
    std::vector<float> z(w*h);
    std::vector<uint8_t> pixels(W*H*4,255),guide(w*h*4,255);
    std::vector<uint8_t> previous;
    double drift=0.,minStep=1.,maxStep=1.;
    int samples=0,maxOutsideDrift=0;
    for(int frame=0;frame<8;++frame){
        auto paint=[&](std::vector<uint8_t>& image,int cols,int rows){
            for(int y=0;y<rows;++y)for(int x=0;x<cols;++x){
                float u=(x+.5f)*W/cols, v=(y+.5f)*H/rows-H*.5f;
                float a=903.25f+.19f*v+frame*1.35f,b=1029.f-.12f*v-frame*.75f;
                float edge=std::max(std::min(u-a,a+76-u),std::min(u-b,b+56-u));
                float alpha=std::clamp(.5f+edge/(1.2f*W/cols),0.f,1.f);
                float wall=144+53*std::cos(.24f*u)+19*std::sin(.48f*u);
                int i=y*cols+x;
                if(cols==w)z[i]=.12f+.78f*std::clamp(.5f+edge/4,0.f,1.f);
                image[4*i]=uint8_t(std::lround(42+172*alpha));
                image[4*i+1]=uint8_t(std::lround(wall+alpha*(91-wall)));
                image[4*i+2]=uint8_t(std::lround(173-106*alpha));
            }
        };
        paint(guide,w,h);
        paint(pixels,W,H);
        GLuint g=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,guide.data());
        GLuint rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        require(gpu.run(z.data(),g,map,w,h,shift,float(W)/H,nullptr,0,0,true),"silhouette reconstruction");
        GLuint view=projector.resolve(map,shift,conv,0,0,0,1.f,rgb);
        require(view!=0,"silhouette projection");
        auto img=renderStereo(color,W,H,2,rgb,view,shift,conv,0.f,0.f,false,0,projector.reachTexture(),1.f,0,0,1.f,0);
        auto dx=measureDx(renderStereo(audit,W,H,2,rgb,view,shift,conv,0.f,0.f,false,0,projector.reachTexture()),W,H);
        minStep=std::min(minStep,dx.minDx);
        maxStep=std::max(maxStep,dx.maxDx);
        for(int y=4;y<H-4;++y)for(int eye=0;eye<2;++eye){
            int base=(2*y+eye)*W,edges=0,last=0;
            auto near=[&](int x){return img[4*(base+x)]>128;};
            if(frame)for(int x=750;x<1230;++x){
                if(x>=810 && x<1170)continue;
                const int i=4*(base+x)+1;
                maxOutsideDrift=std::max(maxOutsideDrift,std::abs(img[i]-previous[i]));
            }
            for(int x=810;x<1170;++x)if(near(x)!=near(x-1)){
                if(near(x))last=x;
                else require(x-last>=40,"foreground pixels erased");
                ++edges;
                if(!frame)continue;
                int side=near(x)?-1:1;
                for(int i=3;i<=23;++i){
                    int at=4*(base+x+side*i);
                    if(img[at]>50 || previous[at]>50)continue;
                    drift+=std::abs(int(img[at+1])-int(previous[at+1]));
                    ++samples;
                }
            }
            require(edges==4,"split or merged neighbouring silhouettes");
        }
        previous.swap(img);
        glDeleteTextures(1,&rgb);
        glDeleteTextures(1,&g);
    }
    require(samples>100000,"insufficient visible background");
    std::printf("[Surface] inverse step %.4f..%.4f, wall change %.3f over %d samples\n",
                minStep,maxStep,drift/samples,samples);
    // Physical occlusion jumps cleanly over hidden background (maxStep > 2) while
    // keeping inverse sampling strictly monotonically non-decreasing (no folds).
    require(minStep>=-.04,"reversed projection in silhouette ownership");
    const double wallDrift=drift/(255.*samples);
    require(wallDrift<=6.0/255,"R13 wall color drift");
    require(maxOutsideDrift<=1,"R13 clean background outside reveal drifted");
    for(auto id:{color,audit})glDeleteProgram(id);
    glDeleteTextures(1,&map);
}

namespace reversal {
struct Endpoint {
    pilivr::CanonicalFrameKey key;
    GLuint rgb,depth,flow;
    GLuint preDepth=0,pointBorder=0;
    pilivr::StereoSample stereo{};
};
struct Pair {
    Endpoint a,b;
    float phase;
    pilivr::Pan pan;
    pilivr::MotionStep step=pilivr::MotionStep::Blend;

    Pair(const Endpoint& first,const Endpoint& second,const pilivr::CanonicalMidpoint& sample,float motion)
        :a(first),b(second),phase(sample.phase),pan{motion,0}{
        pilivr::orientMidpoint(sample,a,b,pan,step);
    }
};

// Compile both production kernels explicitly. A driver's preferred group
// size must not prevent the other interval implementation from being tested.
struct Intervals {
    GLuint programs[2]{};
    explicit Intervals(std::string shader){
        shader=pilivr::withHorizontalCliff(shader);
        programs[0]=DisparityGpu::compileCompute(shader.c_str(),"interval64",
                                                "#version 310 es\n#define PILI_INTERVAL_64 1\n");
        programs[1]=DisparityGpu::compileCompute(shader.c_str(),"interval256");
        require(programs[0] && programs[1],"P1-1 interval programs");
    }
    ~Intervals(){for(auto p:programs)glDeleteProgram(p);}
    void run(int group,int w,int h,float shift,float conv,float phase,GLuint guide,
             GLuint a,GLuint b,GLuint ra,GLuint rb,GLuint view,GLuint reach) const {
        const GLuint inputs[]={a,b,guide,ra,rb};
        for(int i=0;i<5;++i){
            glActiveTexture(GL_TEXTURE7+i);
            glBindTexture(GL_TEXTURE_2D,inputs[i]);
        }
        glUseProgram(programs[group==256]);
        glUniform4f(0,shift,conv,shift,0.f);
        glUniform1f(1,phase);
        glUniform2i(2,w,h);
        glBindImageTexture(0,view,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindImageTexture(1,reach,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glDispatchCompute((w+group-1)/group,h,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        for(int i:{0,1})glBindImageTexture(i,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        for(int i=7;i<=11;++i){
            glActiveTexture(GL_TEXTURE0+i);
            glBindTexture(GL_TEXTURE_2D,0);
        }
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(0);
        checkGl("P1-1 interval");
    }
};

void drawGuide(GLuint mid,const Pair& pair,int w,int h,GLuint output,float shift,GLuint raw=0,int mode=4){
    GLuint fbo=0;
    glGenFramebuffers(1,&fbo);
    glBindFramebuffer(GL_FRAMEBUFFER,fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,output,0);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"motion guide framebuffer");
    glUseProgram(mid);
    const GLuint textures[]={pair.a.rgb,pair.b.rgb,pair.a.depth,pair.b.depth,pair.a.flow,pair.b.flow,raw};
    const char* names[]={"A","B","DA","DB","F","R","guide"};
    for(int i=0;i<7;++i){
        glActiveTexture(GL_TEXTURE0+i);
        glBindTexture(GL_TEXTURE_2D,textures[i]);
        glUniform1i(glGetUniformLocation(mid,names[i]),i);
    }
    glUniform1i(glGetUniformLocation(mid,"mid"),mode);
    glUniform1f(glGetUniformLocation(mid,"offset"),shift);
    glUniform1f(glGetUniformLocation(mid,"phaseBias"),1.f-2.f*pair.phase);
    glUniform2f(glGetUniformLocation(mid,"cameraFlow"),pair.pan.x,pair.pan.y);
    glUniform2f(glGetUniformLocation(mid,"invFlowSize"),1.f/120,1.f/67);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    glDeleteFramebuffers(1,&fbo);
    glActiveTexture(GL_TEXTURE0);
    checkGl("motion guide");
}

void drawCamera(GLuint program,const Pair& pair,int w,int h,GLuint guide,const Target& image,
                pilivr::GuideEncoding encoding=pilivr::EncodedGuide){
    glBindFramebuffer(GL_FRAMEBUFFER,image.fbo);
    glUseProgram(program);
    setGuideEncoding(program,encoding);
    const GLuint textures[]={pair.a.rgb,pair.b.rgb,guide};
    const char* names[]={"A","B","guide"};
    for(int i=0;i<3;++i){
        glActiveTexture(GL_TEXTURE0+i);
        glBindTexture(GL_TEXTURE_2D,textures[i]);
        glUniform1i(glGetUniformLocation(program,names[i]),i);
    }
    glUniform1f(glGetUniformLocation(program,"phase"),pair.phase);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    glActiveTexture(GL_TEXTURE0);
    checkGl("motion camera RGB");
}

struct Snapshot {
    std::vector<SurfacePixel> guide,view,reach;
    std::vector<std::array<uint8_t,4>> camera;
    std::vector<uint8_t> rgba;
    void compare(const Snapshot& other,const std::string& label) const {
        const auto identical=[](const std::vector<SurfacePixel>& a,const std::vector<SurfacePixel>& b){
            return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(SurfacePixel))==0;
        };
        require(identical(guide,other.guide),label+" guide");
        require(identical(view,other.view),label+" view");
        require(identical(reach,other.reach),label+" reach");
        require(camera==other.camera,label+" camera RGB");
        require(rgba==other.rgba,label+" rendered RGBA");
    }
};

void testIntervals(const std::string& stereoFs,const std::string& midFs,const std::string& interval){
    constexpr int w=518,h=32,W=960,H=64,fw=120,fh=67;
    constexpr float shift=.03708f,conv=.14f;
    const Intervals kernels(interval);
    const auto mid=buildProgram(midFs),stereo=buildProgram(stereoFs),camera=buildProgram(pilivr::kMotionSurface);
    const auto guide=cameraMap(W,H),view=cameraMap(w,h),reach=cameraMap(w,h);
    Target image(W,H);
    Endpoint frames[2]{};
    pilivr::StereoProjector projectors[2];
    for(int k:{0,1}){
        const auto inside=[&](float x,float y){return x>=420+26*k+12*y && x<488+26*k+12*y;};
        auto& frame=frames[k];
        frame.key={3,7,100000000+42000000*k,uint64_t(17-k)};
        // Distinct sentinels for the drawMid fields the interval shaders don't sample.
        frame.preDepth=101+k;
        frame.pointBorder=201+k;
        frame.stereo=k?pilivr::StereoSample{.18f,.9f}:pilivr::StereoSample{.12f,.7f};
        frame.depth=layeredDepth(w,h,[&](int x,int y){
            return inside((x+.5f)*W/w,(y+.5f)/h)?.88f:.28f;
        });
        std::vector<SurfacePixel> flow(fw*fh);
        for(int y=0;y<fh;++y)for(int x=0;x<fw;++x)
            flow[y*fw+x][0]=(inside(x*8+4,(y+.5f)/fh)?26.f:-6.f)*(k?-1:1);
        frame.flow=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,flow.data());
        std::vector<uint8_t> pixels(W*H*4,255);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            const bool fg=inside(x+.5f,(y+.5f)/H);
            const int i=4*(y*W+x);
            pixels[i]=fg?206:36;
            pixels[i+1]=70+((x-(fg?26:-6)*k+3*y+W)%47);
            pixels[i+2]=fg?52:198;
        }
        frame.rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    }
    const auto replay=[&](const Pair& pair,int group,bool independent){
        if(independent){
            // Author in canonical source order, independently of visibleMotion.
            // Include one-sided occlusions adjacent to valid moving tracks.
            std::vector<SurfacePixel> tracks(W*H);
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const float u=x-420-12*(y+.5f)/H-26*pair.phase;
                const bool fg=u>=0 && u<68;
                const bool onlyB=(u>=-8 && u<0) || x+.5f+6*pair.phase>W;
                const bool onlyA=(u>=68 && u<76) || x+.5f-6*(1-pair.phase)<0;
                const float code=onlyB?1.f:onlyA?0.f:-1.f;
                tracks[y*W+x]={(fg?13.f:-3.f)/W,0,code,fg?.88f:.28f};
            }
            glBindTexture(GL_TEXTURE_2D,guide);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,W,H,GL_RGBA,GL_FLOAT,tracks.data());
        }else drawGuide(mid,pair,W,H,guide,shift);
        const auto endpoint=[&](int slot,const Endpoint& frame){
            const auto map=projectors[slot].resolve(frame.depth,shift,conv,0,0,0,1,frame.rgb,0,0,frame.key.version);
            require(map && projectors[slot].reachTexture(),"P1-1 endpoint projection");
            return map;
        };
        const auto a=endpoint(0,pair.a),b=endpoint(1,pair.b);
        kernels.run(group,w,h,shift,conv,pair.phase,guide,a,b,projectors[0].reachTexture(),
                    projectors[1].reachTexture(),view,reach);
        drawCamera(camera,pair,W,H,guide,image);
        return Snapshot{readSurface(guide,W,H),readSurface(view,w,h),readSurface(reach,w,h),
                        readCacheColor(image.tex,W,H),renderStereo(stereo,W,H,2,image.tex,view,shift,conv,0,0,false,0,reach)};
    };
    const auto check=[&](int64_t forwardNs,int64_t reverseNs,float pan,bool halfTick){
        const auto& a=frames[0].key;
        const auto& b=frames[1].key;
        const double duration=double(b.pts-a.pts);
        const auto forward=pilivr::canonicalizeMidpointTimestamps(a,b,a.pts+forwardNs);
        const auto reverse=pilivr::canonicalizeMidpointTimestamps(b,a,b.pts-reverseNs);
        const auto fPhase=pilivr::canonicalizeMidpointPhase(a,b,forwardNs/duration);
        const auto rPhase=pilivr::canonicalizeMidpointPhase(b,a,reverseNs/duration);
        const auto name="P1-1 offset "+std::to_string(forwardNs);
        require(!forward.swapped && reverse.swapped && !fPhase.swapped && rPhase.swapped,
                name+" endpoint order");
        for(const auto& sample:{forward,reverse,fPhase,rPhase})
            require(sample.tick==forward.tick && sample.phase==forward.phase &&
                    sample.phase==pilivr::canonicalPhaseFloat(sample.tick) &&
                    std::abs(sample.phase-forwardNs/duration)<=.5/pilivr::kCanonicalPhaseTicks,
                    name+" timestamp/phase mismatch at tick "+std::to_string(sample.tick));
        if(halfTick)require(forward.tick==526386 && forward.phase>.502f,name+" half-tick ownership");
        const Pair f(frames[0],frames[1],forward,pan),r(frames[1],frames[0],reverse,-pan);
        const auto matches=[](const Endpoint& actual,const Endpoint& expected){
            return actual.key==expected.key && actual.rgb==expected.rgb &&
                   actual.depth==expected.depth && actual.flow==expected.flow &&
                   actual.preDepth==expected.preDepth && actual.pointBorder==expected.pointBorder &&
                   actual.stereo.conv==expected.stereo.conv &&
                   actual.stereo.scale==expected.stereo.scale;
        };
        for(const auto* pair:{&f,&r})
            require(pair->pan.x==pan && (pan!=0 || !std::signbit(pair->pan.x)) &&
                    pair->pan.y==0 && !std::signbit(pair->pan.y) &&
                    pair->step==pilivr::MotionStep::Blend &&
                    matches(pair->a,frames[0]) && matches(pair->b,frames[1]),name+" canonical pair mismatch");
        using pilivr::MotionStep;
        for(const auto& sample:{forward,reverse})for(auto fade:{MotionStep::FadeIn,MotionStep::FadeOut}){
            auto left=frames[sample.swapped],right=frames[!sample.swapped];
            pilivr::Pan stationary{-0.0f,-0.0f};
            auto step=fade;
            pilivr::orientMidpoint(sample,left,right,stationary,step);
            const auto opposite=fade==MotionStep::FadeIn?MotionStep::FadeOut:MotionStep::FadeIn;
            require(step==(sample.swapped?opposite:fade) && matches(left,frames[0]) && matches(right,frames[1]),
                    name+" fade endpoint mismatch");
            require(stationary.x==0 && !std::signbit(stationary.x) &&
                    stationary.y==0 && !std::signbit(stationary.y),name+" negative zero pan");
        }
        for(bool independent:{false,true}){
            if(halfTick && independent)continue; // The authored guide models the moving scene only.
            const auto label=name+(independent?" direct":" generated");
            const auto reference=replay(f,64,independent);
            bool one=false,two=false;
            for(const auto& p:reference.guide){
                one|=p[2]>=0 && p[2]<=1;
                two|=p[2]==-1;
            }
            if(halfTick){
                const auto& track=reference.guide[H/2*W+W/2];
                const auto& inverse=reference.view[h/2*w+w/2];
                require(track[0]==0 && track[1]==0 && track[2]==-1 &&
                        std::abs(inverse[1]-.06f)<.001f && std::abs(inverse[2]-.06f)<.001f,
                        label+" stationary track lost second endpoint");
            }else require(one && two,label+" missing track class");
            reference.compare(replay(r,64,independent),label+" reverse 64");
            reference.compare(replay(f,256,independent),label+" forward 256");
            reference.compare(replay(r,256,independent),label+" reverse 256");
        }
    };
    check(10500000,31500000,-6,false);
    check(14000000,28000000,-6,false);
    check(21000000,21000000,-6,false);
    check(28000000,14000000,-6,false);
    check(31500000,10500000,-6,false);
    const auto releaseFrames=[&](){
        for(const auto& frame:frames){
            const GLuint ids[]={frame.rgb,frame.depth,frame.flow};
            glDeleteTextures(3,ids);
        }
    };
    releaseFrames();

    // A 40 ns tick puts both requests exactly halfway between ticks.
    // Rounding before ordering selects opposite sides of the .502 cutoff.
    const std::vector<SurfacePixel> stationary(fw*fh);
    std::vector<uint8_t> stripes(W*H*4,255);
    for(int i=0;i<W*H;++i)stripes[4*i]=(i%W/4)%2?255:0;
    for(int k:{0,1}){
        auto& frame=frames[k];
        frame.key={3,7,100000000+41943040*k,uint64_t(21+k)};
        frame.rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,stripes.data());
        frame.depth=layeredDepth(w,h,[&](int,int){return k?.56f:.86f;});
        frame.flow=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,stationary.data());
    }
    check(21055420,20887620,0,true);
    releaseFrames();
    const GLuint ids[]={guide,view,reach};
    glDeleteTextures(3,ids);
    for(auto p:{mid,stereo,camera})glDeleteProgram(p);
    std::puts("PASS P1-1 canonical guide, view, reach, camera and eyes, 64/256 intervals");
}

void testRetryThresholds(std::string midFs,std::string interval){
    // Inject the *unrounded* motion just before the real mid=4 encoder.
    // At the interval output record the actual left-eye branch and its
    // displacement in two channels unused by inverse/reach limiting.
    replaceOnce(midFs,"vec3 visibleMotion(vec2 q){",R"glsl(
vec3 visibleMotion(vec2 q){
    vec4 m=texelFetch(guide,ivec2(gl_FragCoord.xy),0);
    // Return the weight on a stationary track so that the encoder cannot
    // hide an incorrect both-invalid result from visibleWeight itself.
    if(m.w>0.)return vec3(0.,0.,visibleWeight(sampleCenter(q,m.xy),m.xy,m.z));
    return m.xyz;
}
vec3 estimatedVisibleMotion(vec2 q){
)glsl");
    replaceOnce(interval,"vec2 transportEye(","float retried,trackX;\nvec2 transportEye(");
    replaceOnce(interval,"vec4 tr=sampleGuideTrack(tracks,q,time);",
                "vec4 tr=sampleGuideTrack(tracks,q,time); if(eye==0)trackX=tr.x;");
    replaceOnce(interval,"vec2 aa=sampleEye(","if(eye==0)retried=1.; vec2 aa=sampleEye(");
    replaceOnce(interval,"transport(uv,scaleLR,view,reach);",R"glsl(
        retried=0.;trackX=0.;
        transport(uv,scaleLR,view,reach);
        view.r=retried;
        reach.w=trackX;
)glsl");
    const Intervals kernels(interval);
    const auto mid=buildProgram(midFs),camera=buildProgram(pilivr::kMotionSurface);
    constexpr float offsets[]={0,15.f/16384,16.f/16384,.000999f,.001f,.001001f,17.f/16384,19.f/16384};
    constexpr int w=512,h=32*int(sizeof(offsets)/sizeof(offsets[0])),x=256,q=x-4,invalid=64;
    // A .25 disparity puts the retry at q + .25 in guide texel coordinates.
    // The nearest velocity is four texels and the left tap contributes 25%.
    constexpr float shift=17.f/w;
    const auto texture=[](const std::vector<SurfacePixel>& data){
        return createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,data.data());
    };
    const auto guide=cameraMap(w,h),view=cameraMap(w,h),reach=cameraMap(w,h);
    Target image(w,h);
    const SurfacePixel zero{};
    const auto flow=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&zero);
    std::vector<SurfacePixel> ra(w*h),rb(w*h);
    std::vector<uint8_t> pixels(w*4,255);
    Endpoint frames[2]{};
    for(int k:{0,1}){
        for(int i=0;i<w;++i){
            pixels[4*i]=k?255:0;
            pixels[4*i+1]=std::abs(i-invalid)<8?180:0;
            for(int j=0;j<h;++j)
                (k?rb:ra)[j*w+i]={0,0,(std::abs(i-invalid)<8?.5f:.25f)+.05f*k,1};
        }
        frames[k]={{1,0,k,uint64_t(k+1)},createTexture2D(w,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data()),
                   flow,flow};
    }
    const auto reachA=texture(ra),reachB=texture(rb);
    const auto quantized=[](float weight){return std::nearbyint(weight*2048.f)/2048.f;};
    for(double phase:{.25,1./3,.5,2./3,.75}){
        const auto forward=pilivr::canonicalizeMidpointPhase(frames[0].key,frames[1].key,phase);
        const auto backward=pilivr::canonicalizeMidpointPhase(frames[1].key,frames[0].key,1.-phase);
        require(!forward.swapped && backward.swapped && forward.tick==backward.tick &&
                forward.phase==backward.phase,"P1-1 retry phase reversal");
        const float t=forward.phase;
        std::vector<SurfacePixel> a(w*h),b(w*h);
        // The original eye ray selects .25. After translation the two
        // endpoints either agree at zero or disagree by .125 (chooseSecond).
        for(int y=0;y<h;++y)for(int i=0;i<w;++i){
            const float other=(y&2)?.125f:0.f;
            const float da=t<=.5f?(i>=x?.25f:0.f):(i<x?other:0.f);
            const float db=t<=.5f?(i>x?other:0.f):(i<=x?.25f:0.f);
            a[y*w+i]={.5f,da,da,-1};
            b[y*w+i]={.5f,db,db,-1};
        }
        const auto va=texture(a),vb=texture(b);
        std::vector<SurfacePixel> baseline,baseReach;
        for(bool reverse:{false,true}){
            const auto pair=reverse?Pair(frames[1],frames[0],backward,0):Pair(frames[0],frames[1],forward,0);
            std::vector<SurfacePixel> raw(w*h,{0,0,pair.phase,0});
            std::vector<SurfacePixel> direct(w*h,{0,0,-1,.5f});
            for(int y=0;y<h;++y){
                // Duplicate each row for the decoder's lower bilinear tap.
                const int row=y/2;
                const float deviation=offsets[row/16]*((row&8)?-1.f:1.f);
                const float weight=pair.phase+deviation;
                const bool eligible=std::abs(weight-pair.phase)<=.001f;
                const int i=y*w+q,pattern=(row/2)%4;
                raw[i]={4.f/w,0,weight,0};
                direct[i]={4.f/w,0,eligible?-1.f:quantized(weight),.5f};
                // Coherent, mixed validity, conflicting velocity, and both.
                const float velocity=(pattern&2)?-4.f/w:4.25f/w;
                const bool neighbor=(pattern&1)?!eligible:eligible;
                raw[i-1]={velocity,0,neighbor?pair.phase:1.f,0};
                direct[i-1]={velocity,0,neighbor?-1.f:1.f,.5f};
                raw[y*w+invalid]={3,0,1,0};
                raw[y*w+invalid+1]={3,0,1,1};
                // Exercise invalid-coordinate recovery at the consumers
                // even though the real encoder already zeroes this vector.
                direct[y*w+invalid]={3,0,(row&1)?-1.f:1.f,.5f};
            }
            const auto input=createTexture2D(w,h,GL_RGBA32F,GL_RGBA,GL_FLOAT,raw.data());
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            drawGuide(mid,pair,w,h,guide,shift,input);
            const auto encoded=readSurface(guide,w,h);
            drawGuide(mid,pair,w,h,guide,shift,input,5);
            glDeleteTextures(1,&input);
            const auto materialGuide=readSurface(guide,w,h);
            for(int i=0;i<w*h;++i){
                require(std::equal(encoded[i].begin(),encoded[i].begin()+3,materialGuide[i].begin()) &&
                        materialGuide[i][3]==0.f,"camera guide changed visibility or retained scalar depth");
            }
            for(int y=0;y<h;++y){
                for(int i:{y*w+q-1,y*w+q})
                    require(encoded[i][0]==direct[i][0] && encoded[i][2]==direct[i][2],
                            "P1-1 pre-FP16 eligibility/quantization row "+std::to_string(y));
                const auto& bad=encoded[y*w+invalid];
                require(bad[0]==0 && bad[1]==0 && bad[2]==quantized(t),"P1-1 both-invalid guide fallback");
                require(encoded[y*w+invalid+1][2]==-1.f,"P1-1 both-invalid visibleWeight lost phase");
            }
            const auto supplied=texture(direct);
            for(int y=0;y<h;++y){
                const int i=y*w+q;
                direct[i][2]=direct[i][2]<0?quantized(raw[i][2]):-1.f;
            }
            const auto flipped=texture(direct);
            drawCamera(camera,pair,w,h,supplied,image);
            const auto rgb=readCacheColor(image.tex,w,h);
            for(int y=0;y<h;++y){
                const auto& c=rgb[y*w+invalid];
                require(std::abs(c[0]-255*t)<=1 && c[1]==180,"P1-1 camera failed both-invalid recovery");
            }
            for(int group:{64,256}){
                const auto run=[&](GLuint tracks){
                    kernels.run(group,w,h,shift,0,pair.phase,tracks,va,vb,reachA,reachB,view,reach);
                    return readSurface(view,w,h);
                };
                const auto generated=run(guide);
                const auto actual=run(supplied),material=readSurface(reach,w,h);
                const auto opposite=run(flipped);
                if(baseline.empty()){
                    baseline=actual;
                    baseReach=material;
                }
                require(actual==baseline && material==baseReach,"P1-1 reversal changed retry decisions or transport");
                for(int y=0;y<h;y+=2){
                    const int i=y*w+x;
                    const bool retry=encoded[y*w+q][2]<0;
                    const float expectedX=retry && (y/4)%4==0?4.0625f:4.f;
                    const auto label="P1-1 phase "+std::to_string(t)+" group "+std::to_string(group)+
                                     " row "+std::to_string(y);
                    require(actual[i]==generated[i] && actual[i][0]==float(retry) &&
                            opposite[i][0]==float(!retry),label+" wrong retry");
                    require(std::abs(w*material[i][3]-expectedX)<.01f,label+" wrong track filtering");
                    require(std::abs(actual[i][1]-opposite[i][1])*w*shift>.5f,label+" insensitive retry fixture");
                    require(std::abs(material[y*w+invalid][2]-(.5f+.05f*t))<=.0005f,
                            label+" interval failed both-invalid recovery");
                }
            }
            glDeleteTextures(1,&supplied);
            glDeleteTextures(1,&flipped);
        }
        glDeleteTextures(1,&va);
        glDeleteTextures(1,&vb);
    }
    const GLuint ids[]={guide,view,reach,flow,frames[0].rgb,frames[1].rgb,reachA,reachB};
    glDeleteTextures(8,ids);
    glDeleteProgram(mid);
    glDeleteProgram(camera);
    std::puts("PASS P1-1 signed retry thresholds, mixed tracks, velocity conflicts and invalid coordinates");
}

void testGuideConsumers(GLuint mid,GLuint guided,GLuint prediction){
    constexpr int w=1920,h=8,gw=960,gh=536,fw=120,fh=67;
    constexpr float shift=.02f;
    const auto camera=buildProgram(pilivr::kMotionSurface);
    const auto guide=cameraMap(gw,gh),depth=createDepthTex(1,1,{.5f});
    Target image(w,h);
    // A zero blue channel disables adaptive sharpening, so the red channel
    // measures displacement and green measures the second endpoint's weight.
    std::vector<uint8_t> stripes(w*4);
    for(int x=0;x<w;++x){
        stripes[4*x]=(x&1)?255:0;
        stripes[4*x+3]=255;
    }
    const auto rgb=[](const uint8_t* values,int width){
        return createTexture2D(width,1,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,values);
    };
    const uint8_t green[]={0,255,0,255},black[]={0,0,0,255},white[]={255,255,255,255};
    const auto flow=[](float speed,bool alternating){
        std::vector<SurfacePixel> v(fw*fh);
        for(int i=0;i<fw*fh;++i)v[i][0]=alternating && (i%fw&1)?-speed:speed;
        return createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,v.data());
    };
    Endpoint a{{1,0,0,1},rgb(stripes.data(),w),depth,flow(3.5f,true)};
    Endpoint b{{1,0,1,2},rgb(green,1),depth,flow(-3.5f,true)};
    const auto render=[&](GLuint variant,GLuint predict,float phase){
        return renderMid(mid,w,h,a.rgb,b.rgb,depth,depth,a.flow,b.flow,shift,true,predict,variant,phase);
    };
    // Freeze the wave0 eye decoder independently of sampleGuideTrack and
    // guideEndpoints. Flat depth (.5) gives q=p and edgeMask=1. The zero
    // blue stripe channel makes the adaptive sharpening weight exactly zero.
    const auto originalEye=buildProgram(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,guide;
uniform float phaseBias;
uniform vec2 eyeOrigin;
in vec2 uv;out vec4 color;
void main(){
    vec2 q=vec2(uv.x,1.-uv.y);
    vec3 motion=textureLod(guide,q,0.).rgb;
    if(abs(motion.z-(.5-.5*phaseBias))>.001){
        ivec2 size=textureSize(guide,0);
        ivec2 ij=min(ivec2(q*vec2(size)),size-1);
        vec3 local=texelFetch(guide,ij,0).rgb;
        vec2 err=(motion.xy-local.xy)*vec2(960.,536.);
        if(dot(err,err)>.25)motion=local;
    }
    q=q+phaseBias*motion.xy;
    vec3 a=textureLod(A,clamp(q-motion.xy,0.,1.),0.).rgb;
    vec3 b=textureLod(B,clamp(q+motion.xy,0.,1.),0.).rgb;
    vec2 frag=floor(gl_FragCoord.xy-eyeOrigin);
    float noise=(fract(52.9829189*fract(dot(frag,vec2(.06711056,.00583715))))-.5)*(1./255.);
    color=vec4(clamp(mix(a,b,motion.z)+noise,0.,1.),1.);
}
)glsl");
    for(float t:{.25f,.5f,.75f}){
        const auto exact=[&](const auto& actual,const auto& expected,const char* name){
            require(actual.size()==expected.size(),std::string(name)+" output size");
            const auto* a=reinterpret_cast<const uint8_t*>(actual.data());
            const auto* b=reinterpret_cast<const uint8_t*>(expected.data());
            const size_t bytes=actual.size()*sizeof(actual[0]);
            int peak=0;
            size_t worst=0;
            size_t mixed=0;
            for(size_t i=0;i<bytes;++i){
                const int diff=std::abs(a[i]-b[i]);
                if(diff>peak){peak=diff;worst=i;}
                // Unmoved red stripes have either zero red or full red
                // after allowing for the green endpoint's blend weight.
                if(i%4==0 && b[i]>4 && b[i]+b[i+1]<251)++mixed;
            }
            std::printf("[P1-4 %s %.2f] %zu pixels, max difference %d/255\n",name,t,bytes/4,peak);
            require(mixed>bytes/16,std::string(name)+" insensitive stripe fixture");
            require(peak==0,std::string(name)+" phase "+std::to_string(t)+" x "+
                    std::to_string(worst/4%w)+" channel "+std::to_string(worst%4)+
                    " expected "+std::to_string(b[worst])+" got "+std::to_string(a[worst]));
        };
        const auto expected=render(originalEye,prediction,t);
        for(GLuint variant:{0u,guided})
            exact(render(variant,prediction,t),expected,variant?"prediction guidedMid":"prediction mid=3");
    }
    glDeleteProgram(originalEye);
    const auto release=[&](){
        const GLuint ids[]={a.rgb,b.rgb,a.flow,b.flow};
        glDeleteTextures(4,ids);
    };
    release();

    // The guide centers admit both endpoints, but the half-sized movie
    // inset can clip one. Reverse the flow to exchange the frame edges.
    for(float t:{.25f,.5f,.75f})for(int sign:{-1,1}){
        const float delta=sign*(t==.5f?8.f:5.f)/16384.f;
        a.rgb=rgb(black,1);
        b.rgb=rgb(white,1);
        a.flow=flow(2*gw*delta,false);
        b.flow=flow(-2*gw*delta,false);
        const Pair pair(a,b,pilivr::canonicalizeMidpointPhase(a.key,b.key,t),0);
        drawGuide(mid,pair,gw,gh,guide,shift);
        const auto tracks=readSurface(guide,gw,gh);
        for(int x:{0,gw-1})
            require(tracks[x][0]==delta && tracks[x][2]==-1,"P1-4 edge guide must be two-sided");
        drawCamera(camera,pair,w,h,guide,image);
        const auto reference=readCacheColor(image.tex,w,h);
        for(GLuint variant:{0u,guided}){
            const auto pixels=render(variant,0,t);
            for(int eye:{0,1})for(int y=0;y<h;++y)for(int x:{0,w-1})for(int c=0;c<3;++c){
                const bool leading=(x==0)==(sign>0);
                const float weight=leading && t>=.5f?1.f:!leading && t<=.5f?0.f:t;
                const int expected=reference[y*w+x][c];
                const int actual=pixels[4*((2*y+eye)*w+x)+c];
                // Only the eye shader adds a sub-byte dither.
                require(expected==std::lround(255*weight) && std::abs(actual-expected)<=1,
                        std::string(variant?"P1-4 guidedMid":"P1-4 mid=3")+" invalid endpoint at x "+
                        std::to_string(x)+" phase "+std::to_string(t)+" flow "+std::to_string(sign));
            }
        }
        release();
    }
    glDeleteTextures(1,&guide);
    glDeleteTextures(1,&depth);
    glDeleteProgram(camera);
    std::puts("PASS P1-4 prediction filtering, camera and guided eye endpoint validity");
}
} // namespace reversal

void testMovingCamera(const std::string& stereoFs,const std::string& midFs){
    constexpr int w=518,h=294,W=1920,H=112,fw=120,fh=67;
    constexpr float shift=.027f,conv=.168f;
    const auto real=buildProgram(stereoFs);
    const auto mid=buildProgram(midFs);
    const auto audit=buildProgram(makeAuditSource(stereoFs));
    pilivr::StereoProjector projector;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"moving camera compute");
    GLuint maps[]={cameraMap(w,h),cameraMap(w,h),cameraMap(w,h)};
    struct Span { int first=-1,last=-1,parts=0; int width() const {return last-first+1;} };
    auto span=[](const std::vector<uint8_t>& pixels,int y,int eye){
        Span r;
        for(int x=610;x<1260;++x){
            if(pixels[4*((y*2+eye)*W+x)]<=120)continue;
            if(r.first<0)r.first=x;
            if(x>r.last+1)++r.parts;
            r.last=x;
        }
        return r;
    };
    int total=0,worst=0;
    // Full horizontal sampling, fewer scanlines. Depth and flow stay on
    // their native grids, including partial groups at the right edge.
    for(float tilt:{.16f,0.f})for(int width:{42,68,108})for(int speed:{12,26,-42}){
        GLuint rgb[3],flow[2];
        std::vector<uint8_t> reference[3];
        for(int k=0;k<3;k++){
            auto inside=[&](int i,int cols,int rows){
                const float y=(i/cols+.5f)/rows;
                const float left=911.6f+(y-.5f)*1080*tilt+.5f*k*speed;
                const float x=(i%cols+.5f)*W/cols;
                return x>=left && x<left+width;
            };
            auto texture=[&](int cols,int rows){
                std::vector<uint8_t> img(cols*rows*4,255);
                for(int i=0;i<cols*rows;++i){
                    const bool front=inside(i,cols,rows);
                    img[4*i]=front?199:40;
                    img[4*i+1]=front?82:101;
                    img[4*i+2]=front?79:165;
                }
                return createTexture2D(cols,rows,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,img.data());
            };
            std::vector<float> z(w*h);
            for(int i=0;i<w*h;++i)z[i]=inside(i,w,h)?.90f:.13f;
            const auto guide=texture(w,h);
            rgb[k]=texture(W,H);
            if(k!=1){
                std::vector<float> v(fw*fh*4,0);
                for(int i=0;i<fw*fh;++i)if(inside(i,fw,fh))v[4*i]=speed*(k==0?.5f:-.5f);
                flow[k/2]=createTexture2D(fw,fh,GL_RGBA16F,GL_RGBA,GL_FLOAT,v.data());
            }
            require(gpu.run(z.data(),guide,maps[k],w,h,shift,16.f/9,nullptr,0,0,true),"moving surface");
            const auto view=projector.resolve(maps[k],shift,conv,0,0,0.f,1.f,rgb[k]);
            require(view!=0,"moving projection");
            reference[k]=renderStereo(real,W,H,2,rgb[k],view,shift,conv,0.f,0.f,false,0,
                                      projector.reachTexture(),1.f,0,0,1.f,0);
            glDeleteTextures(1,&guide);
        }
        auto render=[&](GLuint program,float phase=.5f){
            return renderMid(mid,W,H,rgb[0],rgb[2],maps[0],maps[2],flow[0],flow[1],
                             shift,false,0,0,phase,conv,&projector,program);
        };
        const auto out=render(real);
        const auto dx=measureDx(render(audit),W,H);
        require(dx.minDx>=-.04,"reversed midpoint projection");
        for(int y=1;y<H-1;++y)for(int eye:{0,1}){
            const auto start=span(reference[0],y,eye),end=span(reference[2],y,eye);
            const auto truth=span(reference[1],y,eye),result=span(out,y,eye);
            require(start.parts==1 && end.parts==1 && truth.parts==1,"broken reference outline");
            require(result.parts==1,"split moving silhouette");
            require(std::abs(result.width()-.5*(start.width()+end.width()))<=3.,"pulsing silhouette width");
            worst=std::max({worst,std::abs(result.first-truth.first),std::abs(result.last-truth.last)});
            ++total;
        }
        require(worst<=3,"moving silhouette misses independently rendered midpoint");
        if(width==42 && speed==-42){
            for(int k:{0,2}){
                const auto endpoint=render(real,.5f*k);
                for(int y=1;y<H-1;++y)for(int e:{0,1}){
                    auto a=span(reference[k],y,e),b=span(endpoint,y,e);
                    require(a.first==b.first && a.last==b.last && b.parts==1,"motion phase lost endpoint");
                }
            }
        }
        // Order the inputs both ways at quarter phase. Motion can swap
        // endpoints, never eyes. This also covers the non-half eco grid.
        if(width==68 && speed==26){
            const reversal::Endpoint first{{1,0,0,1},rgb[0],maps[0],flow[0]};
            const reversal::Endpoint last{{1,0,40000,2},rgb[2],maps[2],flow[1]};
            const auto ordered=[&](const reversal::Pair& pair){
                return renderMid(mid,W,H,pair.a.rgb,pair.b.rgb,pair.a.depth,pair.b.depth,
                                 pair.a.flow,pair.b.flow,shift,false,0,0,pair.phase,conv,&projector,real);
            };
            const auto front=ordered({first,last,pilivr::canonicalizeMidpointPhase(first.key,last.key,.25),0});
            const auto back=ordered({last,first,pilivr::canonicalizeMidpointPhase(last.key,first.key,.75),0});
            int mismatch=0;
            for(int y=1;y<H-1;++y)for(int eye:{0,1}){
                const auto a=span(front,y,eye),b=span(back,y,eye);
                require(a.parts==1 && b.parts==1,"split at quarter phase");
                mismatch=std::max({mismatch,std::abs(a.first-b.first),std::abs(a.last-b.last)});
            }
            std::printf("[Surface] quarter reversal error %d px\n",mismatch);
            require(mismatch==0,"endpoint ordering changed visible shape");
        }
        glDeleteTextures(3,rgb);
        glDeleteTextures(2,flow);
    }
    std::printf("[Surface] 18 motions, %d eye scanlines, worst edge error %d px\n",total,worst);
    for(auto id:{real,mid,audit})glDeleteProgram(id);
    glDeleteTextures(3,maps);
}

// Measure corresponding source features after the production compute,
// shared guide and full-resolution eye shaders. A slope bound on R alone
// cannot detect a face that is wide in one eye and narrow in the other.
void testProjectedLayers(const std::string& stereoFs,const std::string& midFs){
    constexpr int w=518,h=294,ew=1920,cy=135;
    const auto real=buildProgram(makeAuditSource(stereoFs));
    const auto mid=buildProgram(makeAuditSource(midFs));
    DisparityGpu gpu;
    pilivr::StereoProjector projector;
    require(gpu.init() && gpu.hasImgStore,"projected disparity compute");
    const GLuint map=cameraMap(w,h);
    std::vector<float> zero(120*67*4);
    const auto flow=createTexture2D(120,67,GL_RGBA16F,GL_RGBA,GL_FLOAT,zero.data());
    // Hold each one-column change for 60 depth frames. A global running
    // gain used to turn these changes into a two-second drift.
    for(int scene=0;scene<4;++scene){
        gpu.resetTemporal();
        pilivr::DepthNormalization norm(w,h);
        double initial=0.;
        for(int frame=0;frame<=(scene>=2?0:60);++frame){
            const int cx=scene==1 && !frame?262:263,rx=scene>=2?9:12;
            const int wall=scene==0?(frame?101:100):0;
            std::vector<float> z(w*h);
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                float d=x<248?.68f-.22f*x/248:(x<352?0.f:.46f+.24f*(x-352)/166);
                if(y>223)d=1.f;
                if(x<wall)d=.90f;
                if(scene==1){
                    if(x>=cx-13 && x<cx+13 && y>=100 && y<175)d=.90f;
                }else{
                    const int ry=rx==9?14:16;
                    const float r=std::hypot(float(x-cx)/rx,float(y-cy)/ry);
                    if(r<=1.f)d=.90f-.055f*r*r;
                    else if(y>cy+ry*.75f && y<225 && std::abs(x-cx)<20)d=.91f;
                }
                z[y*w+x]=d;
                for(int k=0;k<3;++k)norm.rgba[(y*w+x)*4+k]=uint8_t(50+140*d);
                norm.rgba[(y*w+x)*4+3]=255;
            }
            const bool cut=norm.normalize(z.data(),false,!frame,true,false);
            require(!frame || !cut,"unexpected synthetic cut");
            auto p=stereoProjection(scene==3?3:2,10000,100,norm.framing.scale,norm.framing.conv,0,5.2f,3.7f,true);
            const auto rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,norm.rgba.data());
            require(gpu.run(norm.smooth.data(),rgb,map,w,h,p.shift,16.f/9,&norm.lastTempParams,
                            0,0,true,DisparityPreset::standard()),
                    "projected test run");
            if(frame==0 || frame==1 || frame==10 || frame==30 || frame==60){
                auto audit=[&](const std::vector<uint8_t>& data,const char* variant){
                    std::vector<double> q[2];
                    for(int eye=0;eye<2;++eye){
                        for(int x=0;x<ew;++x){
                            size_t i=4*((cy*2+eye)*ew+x);
                            q[eye].push_back(x+.5+((data[i+1]*256+data[i+2])/65535.-.5)*.1*ew);
                        }
                        // A reveal may repeat its background donor. Reversing
                        // the texture, even for just one pixel, is a fold.
                        for(int x=1;x<ew;++x)
                            if(q[eye][x]<q[eye][x-1]-.04)
                                throw std::runtime_error(std::string("reversed projection on ")+variant+
                                    " eye="+std::to_string(eye)+" x="+std::to_string(x)+
                                    " dx="+std::to_string(q[eye][x]-q[eye][x-1]));
                    }
                    auto dest=[&](int eye,double x){
                        const auto& row=q[eye];
                        double src=(x+.5)*ew/w;
                        int j=std::lower_bound(row.begin(),row.end(),src)-row.begin();
                        require(j>0 && j<ew && row[j]>row[j-1],"missing feature");
                        return j-.5+(src-row[j-1])/(row[j]-row[j-1]);
                    };
                    auto disparity=[&](double x){return dest(0,x)-dest(1,x);};
                    double gap=disparity(cx)-disparity(317);
                    const double maxComfortGap=2.*ew*(p.leftOffset(1.f)-p.leftOffset(.5f));
                    require(gap>10. && gap<=maxComfortGap+1.5,"lost foreground separation or excessive parallax");
                    const double dC=disparity(cx),dL=disparity(cx-.8*rx),dR=disparity(cx+.8*rx);
                    require(std::abs(dL-dR)<1.,"left/right half-width mismatch");
                    require(dC-dL>=-.5 && dC-dL<=4.5 && dC-dR>=-.5 && dC-dR<=4.5,"excessive oval dome shear");
                    return scene==1?disparity(100):gap;
                };
                auto render=[&](float hpX,float hpY=0.f){
                    const auto view=projector.resolve(map,p.shift,p.conv,0,0,0.f,1.f,rgb,0,hpX);
                    return renderStereo(real,ew,h,2,rgb,view,p.shift,p.conv,hpX,hpY,false,0,projector.reachTexture(),
                                        1.f,0,0,1.f,0);
                };
                auto source=render(0.f);
                const double ref=audit(source,"source");
                if(!frame)initial=ref;
                else require(std::abs(ref-initial)<.15,"one texel changed unrelated depth");
                if(!frame){
                    auto half=renderMid(mid,ew,h,rgb,rgb,map,map,flow,flow,p.shift,false,0,0,.5f,p.conv,&projector,real);
                    require(std::abs(audit(half,"midpoint")-ref)<.2,"static midpoint disparity alternates");
                    int error=0;
                    for(size_t i=0;i<half.size();i+=4){
                        int difference=256*(int(half[i+1])-int(source[i+1]))+int(half[i+2])-int(source[i+2]);
                        error=std::max(error,std::abs(difference));
                    }
                    const double px=error*.1*ew/65535.;
                    std::printf("static source/mid max displacement difference %.4fpx\n",px);
                    require(px<.1,"static silhouette flickers between source and midpoint");
                    for(float hp:{-.005f,.005f}){
                        const float hpY=std::copysign(.003f,hp);
                        const auto sourceHead=render(hp,hpY);
                        const auto midHead=renderMid(mid,ew,h,rgb,rgb,map,map,flow,flow,p.shift,false,0,0,.5f,p.conv,
                                                     &projector,real,0,0,1.f,hp,hpY);
                        audit(sourceHead,"head motion");
                        int maxDiff=0;
                        for(size_t i=0;i<midHead.size();i+=4){
                            int diff=256*(int(midHead[i+1])-int(sourceHead[i+1]))+int(midHead[i+2])-int(sourceHead[i+2]);
                            maxDiff=std::max(maxDiff,std::abs(diff));
                        }
                        require(maxDiff*.1*ew/65535.<=.1,"R12 head movement source/midpoint geometry");
                    }
                }
                std::printf("PASS projected scene=%d frame=%d reference=%.3fpx\n",scene,frame,ref);
            }
            glDeleteTextures(1,&rgb);
        }
    }
    // A vertical background feature hidden by the foreground in the
    // central camera is visible to one eye. Check the actual colours, too.
    const auto color=buildProgram(stereoFs);
    const auto colorMid=buildProgram(midFs);
    const auto specialized=projectedProgram(stereoFs);
    const auto matched=[&](int width,int height,GLuint rgb,GLuint view,float shift,float conv){
        const auto reach=projector.reachTexture();
        const auto leftDonor=projector.donorTexture(0),rightDonor=projector.donorTexture(1);
        require(leftDonor && rightDonor,"missing projected seam donors");
        const auto draw=[&](StereoPrograms programs){
            return renderStereo(programs,width,height,2,rgb,view,shift,conv,0,0,false,0,reach,
                                1.f,0,0,1.f,0,leftDonor,rightDonor);
        };
        auto data=draw(color);
        requireRgbParity(data,draw(specialized),"R18 two-draw seam and rim parity");
        return data;
    };
    constexpr int scale=4,width=w*scale;
    constexpr float amount=.027f,plane=.168f;
    for(int eye:{0,1})for(int halfHeight:{9,18,29})for(int post:{265,266,267,268}){
        std::vector<float> z(w*h);
        std::vector<uint8_t> guide(w*h*4,255),pixels(width*h*4,255);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int u=eye?w-1-x:x;
            const bool front=u>=265 && u<295 && std::abs(y-cy)<=halfHeight;
            z[y*w+x]=front?.90f:0.f;
            uint8_t value=front?45:u<post?190:106;
            for(int k=0;k<3;++k){
                guide[(y*w+x)*4+k]=value;
                for(int j=0;j<scale;++j)pixels[(y*width+x*scale+j)*4+k]=value;
            }
        }
        auto g=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,guide.data());
        auto rgb=createTexture2D(width,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        require(gpu.run(z.data(),g,map,w,h,amount,16.f/9,nullptr,0,0,true,
                        DisparityPreset::standard()),"occlusion map");
        const auto view=projector.resolve(map,amount,plane,0,0,0.f,1.f,rgb);
        auto data=matched(width,h,rgb,view,amount,plane);
        auto half=renderMid(colorMid,width,h,rgb,rgb,map,map,flow,flow,amount,false,0,0,.5f,plane,&projector,color);
        auto addr=[&](int x,int y){ return 4*((y*2+eye)*width+(eye?width-1-x:x)); };
        int edge=int(std::lround(post*scale+width*amount*comfortableDisparityOffset(-plane,amount)));
        int error=0,alternation=0;
        const int clearY=cy-halfHeight-21;
        for(int x=edge-4;x<=edge;++x)error+=std::abs(data[addr(x,cy)]-data[addr(x,clearY)]);
        for(int x=edge-4;x<280*scale;++x)
            alternation=std::max(alternation,std::abs(data[addr(x,cy)]-half[addr(x,cy)]));
        std::printf("projected edge %d, half-height %d, eye %d, error %d, alternation %d\n",
                    post,halfHeight,eye,error,alternation);
        require(error<=28 && std::abs(data[addr(280*scale,cy)]-45)<3,"background seam or foreground contamination");
        require(alternation<=2,"static reveal changes colour between source and midpoint");
        if(post==266 && halfHeight==18){
            // Terminate the door edge behind the foreground. The upper
            // and lower rows now disagree. A one-sided donor would paint
            // a dark notch into an otherwise plain background.
            for(int y=cy+halfHeight+1;y<h;++y)
                for(int x=0;x<width;++x)std::fill_n(&pixels[4*(y*width+x)],3,190);
            const auto clipped=createTexture2D(width,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
            const auto clippedView=projector.resolve(map,amount,plane,0,0,0.f,1.f,clipped);
            auto check=matched(width,h,clipped,clippedView,amount,plane);
            for(int x=edge-2;x<=edge+1;++x)
                require(std::abs(check[addr(x,cy)]-190)<4,"one-sided donor crossed a silhouette");
            glDeleteTextures(1,&clipped);

            // Extend the silhouette past the longest downward probe. Only
            // the upper donor has the dark feature, which terminates behind it.
            const auto tall=layeredDepth(w,h,[&](int x,int y){
                const int u=eye?w-1-x:x;
                return u>=265 && u<295 && y>=cy-halfHeight && y<=cy+85?.90f:0.f;
            });
            for(int y=0;y<h;++y)for(int x=0;x<width;++x){
                const int u=eye?width-1-x:x;
                const bool front=u>=265*scale && u<295*scale && y>=cy-halfHeight && y<=cy+85;
                const int value=front?45:y<cy-halfHeight && u>=post*scale?106:190;
                std::fill_n(&pixels[4*(y*width+x)],3,uint8_t(value));
            }
            const auto tallRgb=createTexture2D(width,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
            const auto tallView=projector.resolve(tall,amount,plane,0,0,0.f,1.f,tallRgb);
            require(tallView && projector.reachTexture(),"R17 tall foreground projection");
            const auto tallOut=matched(width,h,tallRgb,tallView,amount,plane);
            for(int x=edge-2;x<=edge+1;++x){
                require(std::abs(tallOut[addr(x,cy)]-190)<4,"R17 one-sided donor invented a hidden edge");
                if(x==edge+1)require(tallOut[addr(x,clearY)]<160,"R17 upper donor feature missing");
            }
            glDeleteTextures(1,&tall);
            glDeleteTextures(1,&tallRgb);
        }
        glDeleteTextures(1,&rgb);
        glDeleteTextures(1,&g);
    }
    // A camera pixel on the foreground boundary contains a mixture of
    // subject and *old* background. Reveal a different background behind
    // the edge. Test both polarities so darkening cannot pass as matting.
    int maxRim=0;
    for(int eye:{0,1})for(bool dark:{false,true})for(int delta:{-2,0,2}){
        constexpr int post=266;
        std::vector<float> z(w*h);
        std::vector<uint8_t> guide(w*h*4,255),pixels(width*h*4,255);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int u=eye?w-1-x:x;
            const bool band=u<295 && std::abs(y-cy)<=18;
            z[y*w+x]=band && u>=265?.90f:0.f;
            int sum=0;
            for(int k=0;k<scale;++k){
                const int px=x*scale+k;
                const int sample=eye?width-1-px:px;
                const float alpha=band?std::clamp((sample-265*scale-delta+.5f)/2.f+.5f,0.f,1.f):0.f;
                const int mixed=int(std::lround(43*alpha+(1-alpha)*(u<post?190:106)));
                const int value=dark?255-mixed:mixed;
                std::fill_n(&pixels[4*(y*width+px)],3,uint8_t(value));
                sum+=value;
            }
            std::fill_n(&guide[4*(y*w+x)],3,uint8_t(sum/scale));
        }
        const auto g=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,guide.data());
        const auto rgb=createTexture2D(width,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        require(gpu.run(z.data(),g,map,w,h,amount,16.f/9,nullptr,0,0,true),"mixed silhouette map");
        const auto view=projector.resolve(map,amount,plane,0,0,0.f,1.f,rgb);
        const auto data=matched(width,h,rgb,view,amount,plane);
        auto value=[&](int x){
            int v=data[4*((cy*2+eye)*width+(eye?width-1-x:x))];
            return dark?255-v:v;
        };
        const int edge=int(std::lround(post*scale+width*amount*comfortableDisparityOffset(-plane,amount)));
        require(std::abs(value(edge-4)-190)<=4 && std::abs(value(280*scale)-43)<=4,
                "opaque surface repainted eye="+std::to_string(eye)+" dark="+std::to_string(dark)+
                " delta="+std::to_string(delta)+" vEdgeM4="+std::to_string(value(edge-4))+
                " vFg="+std::to_string(value(280*scale)));
        for(int x=edge+2;x<280*scale;++x)maxRim=std::max(maxRim,value(x)-106);
        require(value(edge+2)>88,"foreground painted over the reveal");
        glDeleteTextures(1,&rgb);
        glDeleteTextures(1,&g);
    }
    std::printf("[Surface] maximum bright/dark rim %d levels\n",maxRim);
    require(maxRim<=12,"old background retained in the edge mixture");
    deleteProjectedProgram(specialized);
    // A near wall reaching the edge must respect the same zero-depth
    // window as the scalar map instead of projecting out of the frame.
    std::vector<float> wall(w*h,1.f);
    std::vector<uint8_t> gray(w*h*4,160);
    auto full=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,gray.data());
    // A smooth tilted plane has no uncovered strip. Accumulating the
    // offsets of several adjacent samples once made it borrow colours
    // from unrelated rows. Check the independent reach channels.
    GLuint readback=0;
    glGenFramebuffers(1,&readback);
    for(int sign:{-1,1}){
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)
            wall[y*w+x]=std::clamp(.5f+sign*(x-w/2)*.02f,.15f,.85f);
        require(gpu.run(wall.data(),full,map,w,h,amount,16.f/9,nullptr,0,0,true,
                        DisparityPreset::standard()),"ramp map");
        const auto rampView=projector.resolve(map,amount,plane);
        require(rampView,"ramp projection");
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT); // Both view and reach come from this resolve.
        glBindFramebuffer(GL_FRAMEBUFFER,readback);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,rampView,0);
        float ramp[12][4]{};
        glReadPixels(w/2-6,cy,12,1,GL_RGBA,GL_FLOAT,ramp);
        checkGl("exposure readback");
        require(std::abs(ramp[0][1]-ramp[11][1])>.05f,"ramp lost 3D relief");
        for(const auto& px:ramp)require(px[3]==-1.f,"visible slope must be projected");
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,projector.reachTexture(),0);
        glReadPixels(w/2-6,cy,12,1,GL_RGBA,GL_FLOAT,ramp);
        checkGl("reach readback");
        for(const auto& px:ramp)require(px[0]==0.f && px[1]==0.f,"visible slope marked as an occlusion");
    }
    glDeleteFramebuffers(1,&readback);
    std::fill(wall.begin(),wall.end(),1.f);
    require(gpu.run(wall.data(),full,map,w,h,amount,16.f/9,nullptr,0,0,true,
                    DisparityPreset::standard()),"border map");
    const auto borderView=projector.resolve(map,amount,plane);
    auto output=renderStereo(real,ew,h,2,full,borderView,amount,plane,0.f,0.f,false,0,projector.reachTexture());
    for(int eye:{0,1}){
        const int x=eye?ew-1:0;
        size_t i=4*((cy*2+eye)*ew+x);
        double inward=((output[i+1]*256+output[i+2])/65535.-.5)*.1*ew*(eye?-1.:1.);
        require(inward>=0. && inward<=ew*amount*plane+.1,"projection exceeds screen border");
    }
    glDeleteTextures(1,&full);
    for(auto id:{real,mid,color,colorMid})glDeleteProgram(id);
    glDeleteTextures(1,&map);glDeleteTextures(1,&flow);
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
    reversal::testGuideConsumers(prog,guided,prediction);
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

template<class Shade>
GLuint silhouetteRgb(int w,int h,Shade shade){
    std::vector<uint8_t> rgba(w*h*4,255);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const auto color=shade(x,y);
        std::copy(color.begin(),color.end(),&rgba[4*(y*w+x)]);
    }
    return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
}

std::array<uint8_t,3> gray(uint8_t u){return {u,u,u};}

void checkXrayReach(pilivr::StereoProjector& projector,GLuint view,int w,int h,int x0,int x1,
                       const std::vector<int>& rows,int eye,float scale){
    const auto reach=readSurface(projector.reachTexture(),w,h);
    const auto views=readSurface(view,w,h);
    float prev=0.f,maxDelta=0.f,minReach=10.f;
    for(int y:rows){
        int found=-1;
        for(int x=x0;x<=x1;++x){
            const int i=y*w+x;
            if(reach[i][eye]<.008f)continue;
            if(found<0 || reach[i][eye]>reach[found][eye])found=i;
        }
        require(found>=0,"R32 capture missed coherent reach at row "+std::to_string(y));
        const float exterior=views[found][eye+1]-reach[found][eye];
        minReach=std::min(minReach,reach[found][eye]*scale);
        if(y!=rows.front())maxDelta=std::max(maxDelta,std::abs(exterior-prev));
        prev=exterior;
    }
    std::printf("[R32] eye %d exterior delta %.5f, minimum reveal %.3f depth texels\n",eye,maxDelta,minReach);
    require(maxDelta<=.015f && minReach>2.f,"R32 scanline coherence collapsed");
}

void testXrayScanlines(const std::string& fs){
    constexpr int w=518;
    constexpr float shift=.037033f,conv=.145399f;
    // Exact G values from xray_real_raw.bin, expressed as multiples of 2^-11.
    // Include the surrounding captured rows for diffuse-run support.
    const uint16_t right[8][15]={
        {1847,1845,1841,1838,1830,1825,1838,1838,1208,1182,1148,1117,1103,1098,1099},
        {1849,1847,1843,1839,1835,1835,1823,1822,1179,1155,1133,1114,1101,1098,1099},
        {1851,1848,1844,1840,1840,1458,1447,1420,1224,1142,1122,1111,1100,1098,1099},
        {1851,1848,1845,1841,1841,1448,1448,1189,1157,1133,1119,1109,1099,1098,1099},
        {1852,1849,1845,1841,1770,1675,1675,1174,1149,1134,1115,1109,1099,1098,1098},
        {1853,1849,1845,1841,1841,1520,1520,1162,1146,1132,1120,1110,1100,1098,1099},
        {1853,1850,1846,1842,1838,1838,1442,1156,1145,1135,1122,1111,1100,1099,1099},
        {1854,1851,1847,1843,1839,1839,1483,1154,1148,1138,1124,1112,1102,1099,1099},
    };
    const uint16_t left[6][14]={
        {1073,1083,1109,1130,1157,1181,1208,1817,1820,1825,1831,1837,1844,1850},
        {1071,1080,1095,1106,1122,1140,1434,1820,1820,1824,1831,1837,1844,1850},
        {1070,1082,1102,1123,1165,1230,1302,1820,1820,1825,1831,1838,1844,1850},
        {1071,1087,1097,1103,1119,1142,1387,1820,1820,1825,1832,1838,1845,1850},
        {1070,1089,1100,1101,1113,1130,1822,1822,1822,1827,1833,1840,1846,1841},
        {1072,1086,1097,1105,1119,1145,1822,1822,1824,1829,1835,1842,1847,1842},
    };
    pilivr::StereoProjector projector;
    const auto check=[&](const auto& profile,int start,int h,int count,const std::vector<int>& rows,int eye){
        const GLuint raw=layeredDepth(w,h,[&](int x,int y){
            return std::ldexp(float(profile[y][std::clamp(x-start,0,count-1)]),-11);
        });
        const auto view=projector.resolve(raw,shift,conv);
        require(view!=0,"R32 captured depth projection");
        checkXrayReach(projector,view,w,h,start-7,start+count+7,rows,eye,shift*w);
        glDeleteTextures(1,&raw);
    };
    check(right,308,8,15,{2,5,6},1);
    check(left,266,6,14,{2,3},0);

    // Replay the full source and camera surface when the X-ray directory is
    // available. The reduced byte-exact scanlines above also run in CI.
    const char* directory=std::getenv("PILIVR_XRAY_DIR");
    if(!directory)return;
    constexpr int h=294,W=1920,H=1080;
    const std::string path=std::string(directory)+"/xray_real_";
    const auto load=[&](const char* name,void* bytes,size_t size){
        std::ifstream in(path+name,std::ios::binary);
        require(in.read(static_cast<char*>(bytes),size).good() && in.peek()==EOF,
                std::string("R32 malformed capture ")+name);
    };
    std::vector<SurfacePixel> raw(w*h);
    std::vector<uint8_t> rgb(W*H*4);
    std::vector<SurfacePixel> bgGeom(w*h);
    std::vector<uint8_t> bgColor(w*h*4);
    load("bggeom.bin",bgGeom.data(),bgGeom.size()*sizeof(bgGeom.front()));
    load("bgcol.rgba",bgColor.data(),bgColor.size());
    load("raw.bin",raw.data(),raw.size()*sizeof(raw.front()));
    load("src.rgba",rgb.data(),rgb.size());
    const GLuint camera=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,raw.data());
    const GLuint movie=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgb.data());
    const GLuint col=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,bgColor.data());
    const GLuint geom=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,bgGeom.data());
    const GLuint view=projector.resolve(camera,shift,conv,0,0,0.f,1.f,movie);
    require(view!=0,"R32 full captured frame projection");
    checkXrayReach(projector,view,w,h,300,329,{142,145,146},1,shift*w);
    checkXrayReach(projector,view,w,h,260,280,{158,159},0,shift*w);
    const auto generic=buildProgram(fs);
    const auto fixed=projectedProgram(fs);
    const auto draw=[&](StereoPrograms programs){
        return renderStereo(programs,2400,1350,2,movie,view,shift,conv,0,0,false,0,projector.reachTexture(),
                            1.f,col,geom,1.f,0);
    };
    requireRgbParity(draw(generic),draw(fixed),"R32 full capture renderer parity");
    const auto sparse=draw(fixed.reveal);
    int drawn=0;
    for(size_t i=3;i<sparse.size();i+=4)drawn+=sparse[i]!=0;
    std::printf("[R32] full capture 2400×1350 eye parity, sparse draw discarded %.2f%% of fragments\n",
                100.0*(1.0-4.0*drawn/sparse.size()));
    glDeleteProgram(generic);
    deleteProjectedProgram(fixed);
    glDeleteTextures(1,&camera);
    glDeleteTextures(1,&movie);
    glDeleteTextures(1,&col);
    glDeleteTextures(1,&geom);
}

void testRunProjection(){
    constexpr int w=518,h=13,edge=259;
    constexpr float shift=.048f,K=shift*w;
    pilivr::StereoProjector projector;
    const std::vector<std::vector<float>> cliffs={
        {2.2f},{1.8f,1.9f},{.65f,3.4f,.55f},{.41f,.61f,.67f,4.85f},
        {.4f,.65f,3.4f,.58f,.44f},{3.01f,0.f,3.35f},{.45f,2.f,2.f,.45f}};
    int samples=0;
    float maxOvershoot=0.f,maxExterior=0.f;
    for(int eye:{0,1})for(const auto& cliff:cliffs){
        const bool overlap=&cliff==&cliffs.back();
        const int dir=eye==0?1:-1;
        std::vector<float> s{0.f};
        for(float step:cliff)s.push_back(s.back()+step);
        const auto tex=layeredDepth(w,h,[&](int x,int){return .5f+s[std::clamp(dir*(x-edge),0,int(cliff.size()))]/K;});
        const auto view=projector.resolve(tex,shift,0.f);
        require(view!=0,"R33 projected cliff");
        const auto reaches=readSurface(projector.reachTexture(),w,h);
        const auto views=readSurface(view,w,h);
        int first=-1,last=-1,count=0;
        for(int k=-5;k<13;++k){
            const int i=(h/2)*w+edge+dir*k;
            if(reaches[i][eye]==0.f)continue;
            require(!overlap,"R33 bilateral overlap produced reach");
            if(count==0)first=k;
            last=k;
            ++count;
            maxOvershoot=std::max(maxOvershoot,views[i][eye+1]*K-s.back());
            maxExterior=std::max(maxExterior,std::abs(views[i][eye+1]-reaches[i][eye]));
        }
        if(!overlap)require(count>=2 && count==last-first+1,"R33 confirmed reveal gap fragmented");
        else{
            // A crisp RGB witness at one of two equally strong steps
            // cannot turn an ambiguous overlap into a valid reveal.
            const auto movie=silhouetteRgb(w,h,[&](int x,int){return gray(dir*(x-edge)<2?185:24);});
            require(projector.resolve(tex,shift,0,0,0,0,1.f,movie)!=0,"R33 RGB overlap projection");
            const auto joint=readSurface(projector.reachTexture(),w,h);
            for(int k=-5;k<13;++k)
                require(joint[(h/2)*w+edge+dir*k][eye]==0.f,"R33 RGB overrode competing depth steps");
            glDeleteTextures(1,&movie);
        }
        samples+=count;
        glDeleteTextures(1,&tex);
    }
    require(maxOvershoot<=.02f && maxExterior<=.001f,"R33 reveal overshoot or disparity mismatch");
    std::printf("[R33] %d connected reveal samples, overshoot %.5f texels, exterior error %.6f\n",samples,maxOvershoot,maxExterior);

    double maxDerivative=0.0;
    int reachCount=0;
    for(int curve:{0,1}){
        const auto tex=layeredDepth(w,h,[&](int x,int){
            const float t=std::clamp(float(x-edge)/8.f+.5f,0.f,1.f);
            const float v=curve==0?t*t*(2.f-t):t*t*(3.f-2.f*t);
            return .5f+2.70f*v/K;
        });
        const auto raw=readSurface(tex,w,h);
        const auto view=projector.resolve(tex,shift,0.f);
        require(view!=0,"R34 projected curve");
        const auto reaches=readSurface(projector.reachTexture(),w,h);
        const auto views=readSurface(view,w,h);
        for(int eye:{0,1}){
            const int dir=eye==0?1:-1;
            const auto inverse=[&](double p){
                int x=edge-15;
                for(;x<edge+15;++x){
                    const double cur=x+dir*K*(raw[x][1]-.5);
                    if(cur>=p){
                        const double prev=x-1+dir*K*(raw[x-1][1]-.5);
                        return x-1+(p-prev)/(cur-prev);
                    }
                }
                throw std::runtime_error("R34 reference curve left its domain");
            };
            const auto q=[&](int x){return .5*(inverse(x-.25)+inverse(x+.25));};
            for(int x=edge-8;x<edge+8;++x){
                const int i=(h/2)*w+x;
                reachCount+=reaches[i][eye]!=0.f;
                const double deriv=1.0-dir*(views[i+1][eye+1]-views[i][eye+1])*K;
                maxDerivative=std::max(maxDerivative,std::abs(deriv-(q(x+1)-q(x))));
            }
        }
        glDeleteTextures(1,&tex);
    }
    require(reachCount==0 && maxDerivative<=.02,"R34 smooth curves acquired reveal or changed analytic derivative");
    std::printf("[R34] %d false reveal samples, max analytic derivative error %.5f\n",reachCount,maxDerivative);
}

struct ForegroundRun {
    float left=0.f,right=0.f;
    int count=0;
};

ForegroundRun measureSilhouette(const std::vector<uint8_t>& pixels,int w,int y,int eye,
                                 int start,int end,float threshold,bool dark){
    ForegroundRun run;
    const auto color=[&](int x){return float(pixels[4*((2*y+eye)*w+x)]);};
    for(int x=start;x<end;++x){
        float a=color(x-1),b=color(x);
        if((a<threshold)==(b<threshold))continue;
        float edge=float(x)-.5f+(threshold-a)/(b-a);
        bool enter=(b<threshold)==dark;
        if(enter){
            if(run.count++==0)run.left=edge;
        }else run.right=edge;
    }
    return run;
}

void testSilhouetteCoverage(const std::string& fs){
    static constexpr int w=518,h=96,W=1920,H=360;
    constexpr float shift=.037f,far=.52f,near=.75f;
    const auto generic=buildProgram(fs);
    const auto specialized=projectedProgram(fs);
    pilivr::StereoProjector projector;
    const auto draw=[&](StereoPrograms program,GLuint rgb,GLuint view,int height=360,float crop=1.f,float hpX=0.f,float hpY=0.f,float conv=0.f){
        return renderStereo(program,W,height,2,rgb,view,shift,conv,hpX,hpY,false,0,projector.reachTexture(),
                            crop,0,0,.94f,crop<1.f?1:0);
    };
    float stairError=0.f;
    for(float slope:{.25f,.50f}){
        auto edge=[&](float y){return 238.2f+slope*(y-h*.5f);};
        const auto raw=layeredDepth(w,h,[&](int x,int y){return x>=edge(y)&&x<edge(y)+30.f?near:far;});
        const auto rgb=silhouetteRgb(W,H,[&](int x,int y){
            const float u=(x+.5f)*w/W-.5f,v=(y+.5f)*h/H-.5f;
            const bool fg=u>=edge(v)&&u<edge(v)+30.f;
            const bool mullion=u>=235.5f && u<=238.5f;
            return fg?std::array<uint8_t,3>{59,92,132}:mullion?std::array<uint8_t,3>{152,129,92}:gray(184);
        });
        const auto view=projector.resolve(raw,shift,0,0,0,0,1.f,rgb);
        require(view!=0,"R35 slanted silhouette projection");
        const auto image=draw(generic,rgb,view);
        for(int eye:{0,1}){
            auto prev=measureSilhouette(image,W,25,eye,770,1150,120.f,true);
            for(int y=26;y<H-25;++y){
                auto run=measureSilhouette(image,W,y,eye,770,1150,120.f,true);
                require(run.count==1 && run.right>run.left,"R35 slanted leg split or lost");
                stairError=std::max(stairError,std::abs(run.left-prev.left-slope*h*.94f/H*W/w));
                stairError=std::max(stairError,std::abs(run.right-prev.right-slope*h*.94f/H*W/w));
                prev=run;
            }
        }
        glDeleteTextures(1,&rgb);
        glDeleteTextures(1,&raw);
    }
    std::printf("[R35] max slope-compensated rendered boundary error %.3f px\n",stairError);
    require(stairError<=1.2f,"R35 depth-grid staircase");

    const auto hair=layeredDepth(w,h,[&](int x,int y){
        if(x>=278)return far;
        if(y>=73 && y<=77)return far+(near-far)*std::clamp((x-236.f)/8.f,0.f,1.f);
        return x>=240?near:far;
    });
    const auto hairRgb=silhouetteRgb(W,H,[&](int x,int){
        const float u=(x+.5f)*w/W-.5f;
        return gray(u>=239.5f && u<=277.5f?38:51);
    });
    auto view=projector.resolve(hair,shift,0,0,0,0,1.f,hairRgb);
    require(view!=0,"R36 dark hair projection");
    const auto hairImage=draw(generic,hairRgb,view);
    float asymmetry=0.f;
    for(int row=73;row<=77;++row){
        float widths[2]{};
        const int y=int((row+.5f)*H/h);
        for(int eye:{0,1}){
            const auto run=measureSilhouette(hairImage,W,y,eye,810,1120,44.5f,true);
            require(run.count==1 && run.right>run.left,"R36 dark hair split or lost");
            widths[eye]=run.right-run.left;
        }
        asymmetry=std::max(asymmetry,std::abs(widths[0]-widths[1]));
    }
    std::printf("[R36] max L/R hair width difference %.3f px\n",asymmetry);
    require(asymmetry<=3.f,"R36 left and right eyes disagree on hair width");
    glDeleteTextures(1,&hairRgb);
    glDeleteTextures(1,&hair);

    // The two dark materials differ by less than the color trust floor.
    // Across a subpixel translation, native AA must therefore follow the
    // geometric smoothstep in both eyes. The lean base is its reference.
    const auto dim=layeredDepth(w,h,[&](int x,int){return x>=240 && x<278?near:far;});
    for(int delta:{-1,0,1}){
        const auto movie=silhouetteRgb(W,H,[&](int x,int){
            const float u=(x-delta+.5f)*w/W;
            return gray(u>=240 && u<278?19:28);
        });
        view=projector.resolve(dim,shift,0,0,0,0,1.f,movie);
        require(view!=0,"R36 dark-on-dark coverage");
        const auto base=draw(specialized.base,movie,view);
        const auto resolved=draw(specialized,movie,view);
        for(int eye:{0,1}){
            const float x0=((eye?240:278)+(eye?-1:1)*shift*w*(near-.5f))*W/w;
            for(int x=int(x0)-5;x<=int(x0)+5;++x){
                const int i=4*((H+eye)*W+x);
                require(std::abs(int(base[i])-resolved[i])<=1 && resolved[i]>=18 && resolved[i]<=29,
                        "R36 low-contrast edge diverged from geometric coverage");
            }
        }
        glDeleteTextures(1,&movie);
    }
    glDeleteTextures(1,&dim);
    std::puts("PASS R36 low-contrast geometric coverage under native pixel motion");

    const auto leg=layeredDepth(w,h,[&](int x,int){
        if(x>=273)return far;
        return x>=242?near:far+(near-far)*std::clamp((x-238.f)/5.f,0.f,.75f);
    });
    const auto legRgb=silhouetteRgb(W,H,[&](int x,int){
        const float u=(x+.5f)*w/W-.5f;
        return gray(u>=241.5f && u<=272.5f?60:184);
    });
    view=projector.resolve(leg,shift,0,0,0,0,1.f,legRgb);
    require(view!=0,"R37 leg projection");
    const auto legImage=draw(generic,legRgb,view);
    int halo=0;
    for(int eye:{0,1}){
        const int side=eye==0?1:-1;
        const auto run=measureSilhouette(legImage,W,H/2,eye,815,1130,122.f,true);
        require(run.count==1,"R37 split foreground leg");
        const float expected=(242.f/w+side*shift*(near-.5f))*W;
        int bright=0;
        for(int x=int(std::ceil(expected+.5f));x<std::floor(run.right-1.f);++x){
            const int i=4*((H+eye)*W+x);
            bright=legImage[i]>112?bright+1:0;
            halo=std::max(halo,bright);
        }
    }
    std::printf("[R37] longest foreign bright rim %d source px\n",halo);
    require(halo<=1,"R37 bright wall was dragged along the leg");
    glDeleteTextures(1,&legRgb);
    glDeleteTextures(1,&leg);

    const auto pole=layeredDepth(w,h,[&](int x,int){return x==250||x==251?near:far;});
    const auto poleRgb=silhouetteRgb(W,H,[&](int x,int){
        const float gx=(x+.5f)*w/W-.5f;
        return gray(gx>=249.5f && gx<=251.5f?60:184);
    });
    view=projector.resolve(pole,shift,0,0,0,0,1.f,poleRgb);
    require(view!=0,"R40 thin pole projection");
    const auto poleImage=draw(generic,poleRgb,view);
    for(int eye:{0,1}){
        const auto run=measureSilhouette(poleImage,W,H/2,eye,870,990,122.f,true);
        require(run.count==1 && std::abs(run.right-run.left-2.f*W/w)<=2.f,"R40 pole disappeared or doubled");
    }
    std::puts("PASS R40 one thin pole per eye");
    glDeleteTextures(1,&poleRgb);
    glDeleteTextures(1,&pole);

    // A narrow slot between two foregrounds offers simultaneous opposite-eye reveals.
    const auto a=layeredDepth(w,h,[&](int x,int y){return (x<257+y/24 || x>=260+y/24) && y>10 && y<85?near:far;});
    const auto b=layeredDepth(w,h,[&](int x,int y){return (x<261+y/24 || x>=264+y/24) && y>10 && y<85?near:far;});
    const auto rgbA=silhouetteRgb(W,H,[&](int x,int y){return gray(y>42&&y<306&&(x<958+y/26||x>969+y/26)?64:187);});
    const auto rgbB=silhouetteRgb(W,H,[&](int x,int y){return gray(y>42&&y<306&&(x<973+y/26||x>984+y/26)?64:187);});
    const auto rgbMid=silhouetteRgb(W,H,[&](int x,int y){return gray(y>42&&y<306&&(x<965+y/26||x>976+y/26)?64:187);});
    constexpr int tw=960,th=536;
    const SurfacePixel mv{2.f/w,0.f,-1.f,1.f};
    const std::vector<SurfacePixel> track(tw*th,mv);
    const auto tracks=createTexture2D(tw,th,GL_RGBA16F,GL_RGBA,GL_FLOAT,track.data());
    int counts[4]{},dual=0,maxByte=0;
    for(float crop:{1.f,.82f}){
        view=projector.resolve(a,shift,.16f,b,tracks,.5f,crop,rgbA,rgbB);
        require(view!=0,"R41 midpoint projection");
        const auto reaches=readSurface(projector.reachTexture(),w,h);
        const auto views=readSurface(view,w,h);
        for(int y=12;y<84;++y)for(int x=240;x<280;++x){
            const int i=y*w+x;
            bool covered[2]{};
            for(int eye:{0,1}){
                const int next=i+(eye==0?1:-1);
                float drop=(views[i][eye+1]-views[next][eye+1])*w*shift*crop;
                bool gap=reaches[i][eye]>.008f;
                bool occ=drop>1.2f && !gap;
                counts[1]+=occ;
                counts[2]+=gap;
                counts[3]+=gap && reaches[next][eye]<=.008f;
                covered[eye]=gap || occ;
            }
            dual+=covered[0] && covered[1];
        }
        for(float hp:{-.008f,.008f}){
            const auto hpView=projector.resolve(a,shift,.16f,b,tracks,.5f,crop,rgbA,rgbB,hp);
            require(hpView!=0,"R41 head-parallax midpoint projection");
            const auto g=draw(generic,rgbMid,hpView,H,crop,hp,.004f,.16f);
            const auto s=draw(specialized,rgbMid,hpView,H,crop,hp,.004f,.16f);
            requireRgbParity(g,s,"R41 midpoint/crop/head-parallax parity");
            for(size_t j=0;j<g.size();++j)maxByte=std::max(maxByte,std::abs(int(g[j])-int(s[j])));
        }
    }
    std::printf("[R41] %d zero-reach occlusion, %d reveal, %d rim, %d dual-eye cells, max RGBA byte difference %d\n",
                counts[1],counts[2],counts[3],dual,maxByte);
    require(counts[1]>0 && counts[2]>0 && counts[3]>0 && dual>0,"R41 missing midpoint coverage case");
    glDeleteProgram(generic);
    deleteProjectedProgram(specialized);
    for(auto tex:{a,b,rgbA,rgbB,rgbMid,tracks})glDeleteTextures(1,&tex);
}

void testPhysicalMaterial(const std::string& fs){
    constexpr int w=518,h=64,W=1920;
    constexpr float shift=.037f;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R38/R39 physical material compute");
    const auto map=cameraMap(w,h);
    const auto near=[&](int x,int y){
        return y>=28?std::abs(x-252)<=25:
                     (y>=10 && (x==251 || x==252))||(y>=10 && std::abs(x-268)<=5);
    };
    std::vector<float> depth(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)depth[y*w+x]=near(x,y)?.94f:.43f;
    const auto guide=silhouetteRgb(w,h,[&](int x,int y){return gray(near(x,y)?60:184);});
    require(gpu.run(depth.data(),guide,map,w,h,shift,16.f/9,nullptr,0,0,true),"R38/R39 depth dispatch");
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    const auto cam=readSurface(map,w,h);
    pilivr::StereoProjector projector;
    const auto view=projector.resolve(map,shift,0,0,0,0,1.f,guide);
    require(view!=0,"R38 heel projection");
    const auto shader=buildProgram(fs);
    const auto image=renderStereo(shader,W,h,2,guide,view,shift,0,0,0,false,0,projector.reachTexture(),
                                  1.f,0,0,1.f,0,projector.donorTexture(0),projector.donorTexture(1));
    glDeleteProgram(shader);
    float bend=0.f;
    for(int y=14;y<24;++y){
        const float z=cam[y*w+252][2];
        for(int eye:{0,1}){
            const float expected=(252.f/w+(eye==0?1.f:-1.f)*shift*comfortableDisparityOffset(z-.5f,shift))*W;
            const auto run=measureSilhouette(image,W,y,eye,int(expected)-18,int(expected)+18,122.f,true);
            require(run.count==1 && run.right>run.left,"R38 connected heel lost a silhouette");
            bend=std::max(bend,std::abs(.5f*(run.left+run.right)-expected));
        }
    }
    std::printf("[R38] max heel centerline bend %.3f px\n",bend);
    require(bend<=1.f,"R38 connected heel centerline bent");
    const float difference=std::abs(cam[19*w+268][2]-cam[40*w+268][2]);
    std::printf("[R39] max touching/separated material difference %.5f\n",difference);
    require(difference<=.02f,"R39 horizontal physical-depth shelf");
    glDeleteTextures(1,&guide);
    glDeleteTextures(1,&map);
}

void testWaveOne(const std::string& fs){
    testXrayScanlines(fs);
    testRunProjection();
    testSilhouetteCoverage(fs);
    testPhysicalMaterial(fs);
    std::puts("PASS R32–R41");
}

template<class Color>
GLuint waveRgb(int w,int h,Color color){
    std::vector<std::array<uint8_t,4>> rgba(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)rgba[y*w+x]=color(x,y);
    return createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
}

std::array<uint8_t,4> waveGray(uint8_t value){return {value,value,value,255};}

struct XrayFrame {
    static constexpr int w=518,h=294,rgbW=1920,rgbH=1080;
    static constexpr float shift=.037033f,conv=.145399f;
    std::vector<SurfacePixel> raw;
    std::vector<uint8_t> rgb;

    static void read(const std::string& path,void* bytes,size_t size){
        std::ifstream in(path,std::ios::binary);
        require(in.read(static_cast<char*>(bytes),size).good() && in.peek()==EOF,"malformed X-ray capture "+path);
    }
    explicit XrayFrame(const std::string& prefix):raw(w*h),rgb(rgbW*rgbH*4){
        read(prefix+"raw.bin",raw.data(),raw.size()*sizeof(SurfacePixel));
        read(prefix+"src.rgba",rgb.data(),rgb.size());
    }
    GLuint depth() const {return createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,raw.data());}
    GLuint movie() const {return createTexture2D(rgbW,rgbH,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgb.data());}
};

void testWaveTwoExclusion(){
    using X=XrayFrame;
    constexpr int w=X::w,h=X::h;
    const auto check=[&](GLuint movie,GLuint depth,int rgbW,int rgbH,int frames,
                         int x0,int x1,int y0,int y1,const char* label){
        pilivr::ProjectedBgCache cache(true);
        pilivr::ProjectedBgInputs in{movie,depth,0,0,rgbW,rgbH,w,h,0};
        for(int i=0;i<frames;++i){
            in.pts=i*33333333LL;
            require(cache.update(in),label);
        }
        const auto geom=readSurface(cache.geomTex(),w,h);
        int poisoned=0;
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)
            poisoned+=geom[y*w+x][3]>=.95f;
        std::printf("[%s] %d/%d mature foreground samples\n",label,poisoned,(x1-x0+1)*(y1-y0+1));
        require(poisoned==0,label);
        return geom;
    };
    const auto rgb=waveRgb(w,h,[](int x,int y){return waveGray(uint8_t(105+45*((x/3+y/11)%2)));});
    const auto leg=layeredDepth(w,h,[](int x,int y){
        int center=299+(y-215)/12;
        return y>=185 && y<251 && std::abs(x-center)<15?.72f:.45f;
    });
    check(rgb,leg,w,h,5,296,303,191,240,"R42 synthetic leg");
    glDeleteTextures(1,&leg);
    if(const char* dir=std::getenv("PILIVR_XRAY_DIR")){
        X shot(std::string(dir)+"/xray_real_");
        const auto movie=shot.movie(),depth=shot.depth();
        const auto geom=check(movie,depth,X::rgbW,X::rgbH,5,296,303,191,240,"R42 captured leg");
        int torso=0;
        for(int y=107;y<=145;++y)for(int x=290;x<=300;++x)torso+=geom[y*w+x][3]>=.95f;
        const int forehead=geom[65*w+295][3]>=.95f;
        std::printf("[R42] captured torso %d/429, forehead %d/1 mature foreground samples\n",torso,forehead);
        require(torso==0 && forehead==0,"R42 captured torso or forehead entered the cache");
        const GLuint textures[]={movie,depth};
        glDeleteTextures(2,textures);
    }

    for(int shape=0;shape<3;++shape){
        const auto wide=layeredDepth(w,h,[&](int x,int y){
            return y>=72 && y<235 && (shape==1 || (x>=149 && x<369))?
                   (shape==2?.50f:.85f):.40f;
        });
        const char* labels[]={"R43 220-texel close-up","R43 edge-to-edge close-up","R43 connected below the unknown threshold"};
        check(rgb,wide,w,h,6,200,318,100,194,labels[shape]);
        glDeleteTextures(1,&wide);
    }
    glDeleteTextures(1,&rgb);
}

struct WaveCacheScene {
    static constexpr int w=64,h=24,left=23,right=41,cy=12;
    static constexpr float far=.34f,near=.85f;
    static constexpr int hidden=cy*w+30,j1=cy*w+left-1,j2=cy*w+left-2;
    static bool body(int x,int y){return x>=left && x<right && y>=3 && y<h-3;}
    static int wall(int x){return x>=left && x<right?102:((x/3)%2?177:215);}

    GLuint clean,covered,flat,depth;
    pilivr::ProjectedBgCache cache{true};
    pilivr::ProjectedBgInputs in;
    WaveCacheScene():
        clean(waveRgb(w,h,[](int x,int){return waveGray(wall(x));})),
        covered(waveRgb(w,h,[](int x,int y){return waveGray(body(x,y)?43:wall(x));})),
        flat(layeredDepth(w,h,[](int,int){return far;})),
        depth(layeredDepth(w,h,[](int x,int y){return body(x,y)?near:far;})),
        in{clean,flat,0,0,w,h,w,h,0}{}
    ~WaveCacheScene(){
        const GLuint textures[]={clean,covered,flat,depth};
        glDeleteTextures(4,textures);
    }
    void publish(int64_t pts,GLuint rgb,GLuint z){
        in.pts=pts;in.rgb=rgb;in.layeredDepth=z;
        require(cache.update(in),"Wave 2 cache update");
    }
    void seed(int64_t last){
        for(int i=0;i<4;++i)publish(last+(i-3)*33333333LL,clean,flat);
    }
};

GLuint cacheWalkProgram(std::string fs){
    fs.replace(fs.rfind("void main(){"),std::string::npos,R"glsl(
uniform vec2 testWant,testSource,testStep;
uniform float testDepth;
void main(){
    vec3 rgb;
    float weight;
    bool ok=sampleBgCache(bgCacheCol,bgCacheGeom,testWant+uv*1e-7,testSource,testStep,
                          depthMap,reachMap,hasReachMap,testDepth,sourceRect,rgb,weight);
    color=ok?vec4(rgb,weight):vec4(1.0,0.0,1.0,0.0);
}
)glsl");
    return buildProgram(fs);
}

std::vector<uint8_t> probeCache(GLuint program,int w,int h,GLuint rgb,GLuint physical,
                                GLuint col,GLuint geom,int wantX,int sourceX,int y,float disparity,float direction=1.f,
                                GLuint reach=0,float conv=0.f,float shift=.04f){
    glUseProgram(program);
    glUniform2f(glGetUniformLocation(program,"testWant"),(wantX+.5f)/w,(y+.5f)/h);
    glUniform2f(glGetUniformLocation(program,"testSource"),(sourceX+.5f)/w,(y+.5f)/h);
    glUniform2f(glGetUniformLocation(program,"testStep"),direction/w,0.f);
    glUniform1f(glGetUniformLocation(program,"testDepth"),disparity);
    return renderStereo(program,1,1,1,rgb,physical,shift,conv,0,0,false,0,reach,1.f,col,geom);
}

void testWaveTwoCache(const std::string& fs){
    using S=WaveCacheScene;
    constexpr int w=S::w,h=S::h;
    constexpr int64_t base=100000000LL,ns=1000000000LL;
    const GLuint probe=cacheWalkProgram(fs);
    // The fragment probe reads R (physical depth) when no reach texture exists.
    const GLuint physical=waveRgb(w,h,[](int x,int y){return waveGray(S::body(x,y)?217:87);});
    const auto sample=[&](const S& scene,GLuint phys,int want,int y,int source=S::left){
        return probeCache(probe,w,h,scene.covered,phys,scene.cache.colorTex(),scene.cache.geomTex(),
                          want,source,y,S::far-.5f);
    };
    for(bool wrap:{false,true}){
        float minAge=100.f,maxAge=0.f;
        for(int rate:{24,30,60,72}){
            if(wrap && rate!=72)continue;
            S scene;
            int64_t clearEnd=base;
            scene.seed(clearEnd);
            if(wrap){
                // The 15 s hold crosses the 512 s timestamp boundary.
                for(int i=1;i<=1023;++i)
                    scene.publish(base+i*(ns/2),scene.clean,scene.flat);
                clearEnd+=1023*(ns/2);
            }
            const int end=int(30.5*rate);
            for(int f=1;f<=end;++f){
                const int64_t t=clearEnd+std::llround(double(f)*ns/rate);
                scene.publish(t,scene.covered,scene.depth);
                if(f==15*rate || f==22*rate || f==30*rate || f==end){
                    const auto g=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
                    if(f==15*rate){
                        require(g[3]>=.95f && std::abs(g[1]-15.f)<=.15f,"R44 15 s timestamp hold");
                        const auto rgb=sample(scene,physical,30,S::cy);
                        require(rgb[0]==102 && rgb[3]>=254,"R44 15 s cache color and full weight");
                    }else if(f==22*rate){
                        const auto rgb=sample(scene,physical,30,S::cy);
                        require(rgb[0]==102 && rgb[3]>120 && rgb[3]<160,"R45 smooth cache fade");
                    }else if(f==30*rate){
                        require(g[3]>=.95f && std::abs(g[1]-30.f)<=.15f,"R45 30 s tick accuracy");
                        minAge=std::min(minAge,g[1]);maxAge=std::max(maxAge,g[1]);
                    }else{
                        require(g[3]<.1f && sample(scene,physical,30,S::cy)[3]==0,"R45 expired history");
                    }
                }
            }
        }
        require(maxAge-minAge<.15f,"R45 cross-cadence timestamp drift");
        std::printf("[R44/R45] 15 s full weight, 30.5 s expired, drift %.4f s%s\n",
                    maxAge-minAge,wrap?" across the 16-bit tick wrap":" at 24/30/60/72 fps");
    }

    {
        S scene;
        std::vector<uint8_t> masked(w*h,255);
        std::fill_n(masked.begin(),w,0);
        const GLuint mask=createTexture2D(w,h,GL_R8,GL_RED,GL_UNSIGNED_BYTE,masked.data());
        const SurfacePixel moving{32.f,0.f,0.f,0.f};
        const GLuint flow=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&moving);
        const int64_t step=ns/32;
        const auto cover=[&](int f){scene.publish(base+f*step,scene.covered,scene.depth);};
        scene.seed(base);
        cover(1);
        const auto before=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
        const auto oldColor=readCacheColor(scene.cache.colorTex(),w,h)[S::hidden];
        scene.in.overlayMask=mask;
        for(int i=2;i<=3;++i){
            cover(i);
            const auto g=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
            const auto c=readCacheColor(scene.cache.colorTex(),w,h)[S::hidden];
            require(g[3]==before[3] && g[0]==before[0] && g[2]==before[2] &&
                    c==oldColor && std::abs(g[1]-float(i)*.03125f)<.008f &&
                    sample(scene,physical,30,S::cy)[3]==0,"R46 suspense retained stale trust or lost history");
            require(readCacheColor(scene.cache.colorTex(),w,h)[S::j2][3]==0,"R46 suspended witness still trusted");
        }
        scene.in.overlayMask=0;
        cover(4);
        const auto recovered=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
        require(recovered[3]>=.95f && std::abs(recovered[1]-.125f)<.008f &&
                sample(scene,physical,30,S::cy)[3]>=254,"R46 registration did not recover retained history");

        scene.in.overlayMask=mask;
        for(int i=5;i<=8;++i)cover(i);
        require(readSurface(scene.cache.geomTex(),w,h)[S::hidden][3]==0.f,"R46 fourth suspension retained history");

        scene.cache.reset();
        scene.in.overlayMask=0;
        scene.seed(base);
        scene.in.overlayMask=mask;
        cover(1);
        scene.in.overlayMask=0;
        scene.in.reverseFlow=flow;
        scene.in.flowMatchesPair=true;
        cover(2);
        require(readSurface(scene.cache.geomTex(),w,h)[S::hidden][3]==0.f,"R46 panning during suspension retained history");
        const GLuint textures[]={mask,flow};
        glDeleteTextures(2,textures);
        std::puts("PASS R46 suspended trust clears, recovery retains ticks, fourth frame and motion invalidate");
    }

    {
        S scene;
        const auto jamb=layeredDepth(w,h,[](int x,int){
            return x<30?.34f:.40f;
        });
        const auto blocked=layeredDepth(w,h,[](int x,int y){
            return S::body(x,y)?.85f:x<30?.34f:.40f;
        });
        for(int i=0;i<16;++i){
            scene.publish(base+i*33333333LL,scene.clean,jamb);
            if(i==2 || i==12){
                const auto g=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
                const auto c=readCacheColor(scene.cache.colorTex(),w,h)[S::hidden];
                require(g[3]>0.f && g[3]<.95f && c[3]==0,"R47 jamb promoted early or failed to seed");
            }
        }
        const auto before=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
        require(before[3]>=.95f && std::abs(before[0]-.40f)<.001f &&
                readCacheColor(scene.cache.colorTex(),w,h)[S::hidden][3]>200,"R47 confirmed doorway jamb did not mature");
        scene.publish(base+16*33333333LL,scene.covered,blocked);
        const auto g=readSurface(scene.cache.geomTex(),w,h)[S::hidden];
        require(g[0]==before[0] && g[3]==before[3] && g[1]>.03f &&
                readCacheColor(scene.cache.colorTex(),w,h)[S::hidden]==std::array<uint8_t,4>{102,102,102,0},
                "R47 near foreground overwrote the confirmed farther jamb");
        const auto newPhysical=waveRgb(w,h,[](int x,int y){return waveGray(S::body(x,y)?217:x<30?87:102);});
        const auto seen=probeCache(probe,w,h,scene.covered,newPhysical,scene.cache.colorTex(),scene.cache.geomTex(),
                                  30,S::right-1,S::cy,-.10f,-1.f);
        require(seen[0]==102 && seen[3]>=254,"R47 cached doorway jamb was not restored");
        const GLuint textures[]={jamb,blocked,newPhysical};
        glDeleteTextures(3,textures);
        std::puts("PASS R47 slow architectural edge promotion and occlusion preservation");
    }

    {
        S scene;
        scene.seed(base);
        const auto before=readCacheColor(scene.cache.colorTex(),w,h);
        const auto tinted=waveRgb(w,h,[](int x,int y){
            return waveGray(S::body(x,y)?43:S::wall(x)+(x==S::left-2?8:0));
        });
        scene.publish(base+ns/30,tinted,scene.depth);
        auto after=readCacheColor(scene.cache.colorTex(),w,h);
        const auto mask=readCacheColor(scene.cache.foregroundMaskTex(),w,h);
        auto geom=readSurface(scene.cache.geomTex(),w,h);
        require(mask[S::j1][2]==255 && after[S::j1][3]==0 && geom[S::j1][1]>.03f &&
                mask[S::j2][1]==255 && mask[S::j2][2]==0 && after[S::j2][3]>51 &&
                std::equal(after[S::j2].begin(),after[S::j2].begin()+3,before[S::j2].begin()) &&
                geom[S::j2][1]==0.f,"R48 write exclusion and witness trust overlap");
        require(sample(scene,physical,30,S::cy)[3]>0,"R48 failed to walk from mixed j=1 to trusted j=2");
        after[S::j2][3]=0;
        geom[S::j2][1]=.033f;
        require(after[S::j2-2][3]>51 && geom[S::j2-2][1]==0.f,"R48 missing clean witness at j=4");
        const auto col=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,after.data());
        const auto geo=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,geom.data());
        require(probeCache(probe,w,h,tinted,physical,col,geo,30,S::left,S::cy,-.16f)[3]==0,
                "R48 walked past contradicted j=2");
        const GLuint textures[]={tinted,col,geo};
        glDeleteTextures(3,textures);
        std::puts("PASS R48 mixed-footprint skip, write-excluded witness, and contradiction stops the walk");
    }

    {
        S scene;
        for(int f=0;f<20;++f)scene.publish(base+f*33333333LL,scene.covered,scene.depth);
        const auto geom=readSurface(scene.cache.geomTex(),w,h);
        for(int y=5;y<h-5;++y)for(int x=S::left+2;x<S::right-2;++x)
            require(geom[y*w+x][3]==0.f,"R52 permanently occluded material acquired background history");
        std::puts("PASS R52 never-observed background stays unreconstructed after 20 frames");
    }
    glDeleteTextures(1,&physical);
    glDeleteProgram(probe);
}

std::vector<uint8_t> drawWaveProjection(StereoPrograms programs,int w,int h,GLuint rgb,GLuint view,
                                        float shift,float conv,const pilivr::StereoProjector& projector,
                                        GLuint col=0,GLuint geom=0,float hpX=0.f,float hpY=0.f){
    require(projector.donorTexture(0) && projector.donorTexture(1),"missing per-eye spatial donor textures");
    return renderStereo(programs,w,h,2,rgb,view,shift,conv,hpX,hpY,false,0,projector.reachTexture(),
                        1.f,col,geom,1.f,0,projector.donorTexture(0),projector.donorTexture(1));
}

// The render helper flips framebuffer rows into camera texture order.
std::array<int,3> wavePixel(const std::vector<uint8_t>& image,int w,int eye,int x,int y){
    const int i=4*(y*2*w+eye*w+x);
    return {image[i],image[i+1],image[i+2]};
}

void testWaveTwoDonors(const std::string& fs){
    constexpr int w=518,h=294,edge=259,cy=147;
    constexpr float shift=.05f,bg=.40f,near=.84f,K=shift*w;
    const auto body=[](int x,int y){return x>=edge && x<edge+22 && std::abs(y-cy)<=5;};
    const auto bar=[](int x,int y){return x>=edge-13 && x<edge-3 && y>=cy-11 && y<=cy-6;};
    const GLuint clear=layeredDepth(w,h,[&](int x,int y){return body(x,y)?near:bg;});
    const GLuint occluded=layeredDepth(w,h,[&](int x,int y){return body(x,y)||bar(x,y)?near:bg;});
    const GLuint movie=waveRgb(w,h,[&](int x,int y){
        return body(x,y)?std::array<uint8_t,4>{180,35,30,255}:waveGray(150);
    });
    pilivr::StereoProjector projector;
    const auto clearView=projector.resolve(clear,shift,0,0,0,0,1.f,movie);
    require(clearView && projector.donorTexture(0),"R49 unobstructed donor baseline");
    const auto baseline=readSurface(projector.donorTexture(0),w,h);
    const auto donorProgram=buildProgram(fs);
    const auto before=drawWaveProjection(donorProgram,w,h,movie,clearView,shift,0,projector);
    const auto blockedView=projector.resolve(occluded,shift,0,0,0,0,1.f,movie);
    require(blockedView && projector.donorTexture(0),"R49 obstructed donor projection");
    const auto after=drawWaveProjection(donorProgram,w,h,movie,blockedView,shift,0,projector);
    glDeleteProgram(donorProgram);
    const auto blocked=readSurface(projector.donorTexture(0),w,h);
    const auto view=readSurface(blockedView,w,h);
    const auto reach=readSurface(projector.reachTexture(),w,h);
    int intercepted=0;
    for(int x=edge;x<edge+8;++x){
        const int target=cy*w+x;
        if(baseline[target][0]!=-6.f || baseline[target][2]<=.20f)continue;
        const int first= (cy-6)*w+x;
        const float visible=view[first][1];
        const float physical=reach[first][2];
        require(std::abs(physical-bg)<.002f,"R49 candidate in the camera image is not background");
        if(visible>bg-.5f+.030f && K*std::abs(visible-(bg-.5f))>.55f){
            require(blocked[target][0]<=-12.f && blocked[target][2]>.20f,
                    "R49 donor behind the projected occluder was accepted");
            // Switching the valid donor row must leave the same uniform wall.
            require(std::abs(blocked[target][3]-(bg-.5f))<.002f,"R49 donor background plane changed");
            for(int c=0;c<3;++c){
                const int a=wavePixel(before,w,0,x,cy)[c],b=wavePixel(after,w,0,x,cy)[c];
                require(std::abs(a-b)<=1 && std::abs(b-150)<=1,"R49 donor switch left a stripe");
            }
            ++intercepted;
        }
    }
    require(intercepted>0,"R49 fixture failed to occlude any baseline eye-space donor");
    std::printf("[R49] %d obstructed camera-space donors rejected in favor of visible rows\n",intercepted);

    const auto shelf=waveRgb(w,h,[&](int x,int y){
        if(body(x,y))return std::array<uint8_t,4>{180,35,30,255};
        if(y==cy-6 || y==cy-7)return waveGray(35);
        return waveGray(150);
    });
    require(projector.resolve(clear,shift,0,0,0,0,1.f,shelf)!=0 && projector.donorTexture(0),"R50 crossbar projection");
    const auto shelfMap=readSurface(projector.donorTexture(0),w,h);
    int prevented=0;
    for(int x=edge;x<edge+8;++x){
        int i=cy*w+x;
        if(baseline[i][0]>=0.f || baseline[i][2]<=.20f)continue;
        require(shelfMap[i][0]==0.f && shelfMap[i][2]==0.f,"R50 chose a donor across the horizontal crossbar");
        ++prevented;
    }
    require(prevented>0,"R50 shelf did not intercept any otherwise-valid donor");
    std::printf("[R50] %d crossbar-interrupted continuations blocked\n",prevented);

    // The exterior barrier also has to survive the two-row stride past j=12.
    const auto tallBody=[](int x,int y){return x>=edge && x<edge+22 && std::abs(y-cy)<=15;};
    const auto tall=layeredDepth(w,h,[&](int x,int y){return tallBody(x,y)?near:bg;});
    const auto tallMovie=waveRgb(w,h,[&](int x,int y){
        return tallBody(x,y)?std::array<uint8_t,4>{180,35,30,255}:waveGray(150);
    });
    const auto lateShelf=waveRgb(w,h,[&](int x,int y){
        if(tallBody(x,y))return std::array<uint8_t,4>{180,35,30,255};
        return waveGray(y==cy-16 || y==cy-17?35:150);
    });
    require(projector.resolve(tall,shift,0,0,0,0,1.f,tallMovie)!=0 && projector.donorTexture(0),
            "R50 late-path unobstructed donor projection");
    const auto tallDonors=readSurface(projector.donorTexture(0),w,h);
    require(projector.resolve(tall,shift,0,0,0,0,1.f,lateShelf)!=0 && projector.donorTexture(0),
            "R50 late crossbar projection");
    const auto lateDonors=readSurface(projector.donorTexture(0),w,h);
    int lateBlocks=0;
    for(int x=edge;x<edge+8;++x){
        int i=cy*w+x;
        if(tallDonors[i][0]>-16.f || tallDonors[i][2]<=.20f)continue;
        require(lateDonors[i][0]==0.f && lateDonors[i][2]==0.f,"R50 two-row donor stride skipped a crossbar");
        ++lateBlocks;
    }
    require(lateBlocks>0,"R50 late shelf did not intercept any otherwise-valid donor");
    std::printf("[R50] %d late crossbar continuations blocked after j=12\n",lateBlocks);
    const GLuint lateTextures[]={tall,tallMovie,lateShelf};
    glDeleteTextures(3,lateTextures);

    constexpr float slotConv=.20f;
    const auto slotBars=[](int x,int y){
        return std::abs(y-cy)<=6 && ((x>=edge-23 && x<edge-6) || (x>=edge+6 && x<edge+23));
    };
    const auto slotDepth=layeredDepth(w,h,[&](int x,int y){return slotBars(x,y)?.87f:.30f;});
    const auto slot=waveRgb(w,h,[&](int x,int y){
        if(slotBars(x,y))return std::array<uint8_t,4>{205,38,32,255};
        return x<edge?std::array<uint8_t,4>{70,161,205,255}:std::array<uint8_t,4>{205,182,76,255};
    });
    const auto slotView=projector.resolve(slotDepth,shift,slotConv,0,0,0,1.f,slot);
    require(slotView && projector.donorTexture(0) && projector.donorTexture(1),"R51 bilateral projection");
    const auto left=readSurface(projector.donorTexture(0),w,h),right=readSurface(projector.donorTexture(1),w,h);
    const auto slotReach=readSurface(projector.reachTexture(),w,h);
    const auto slotViews=readSurface(slotView,w,h);
    const auto generic=buildProgram(fs);
    const auto split=projectedProgram(fs);
    const auto output=drawWaveProjection(generic,w,h,slot,slotView,shift,slotConv,projector);
    requireRgbParity(output,drawWaveProjection(split,w,h,slot,slotView,shift,slotConv,projector),"R51 donor R18 parity");
    int overlap=0;
    for(int x=edge-5;x<edge+5;++x){
        const int i=cy*w+x;
        if(slotReach[i][0]<=.008f || slotReach[i][1]<=.008f)continue;
        if(left[i][2]<=.20f || right[i][2]<=.20f)continue;
        const float extL=x-K*(slotViews[i][1]-slotConv),extR=x+K*(slotViews[i][2]-slotConv);
        require(extL>extR &&
                std::abs(left[i][3]+.2824f)<.002f && std::abs(right[i][3]+.2824f)<.002f &&
                left[i][0]<0.f && left[i][1]>0.f && right[i][0]<0.f && right[i][1]>0.f,
                "R51 overlapping donors lost independent coordinates");
        const auto l=wavePixel(output,w,0,x,cy),r=wavePixel(output,w,1,x,cy);
        require(l[0]>155 && l[2]<120 && r[0]<120 && r[2]>155,"R51 opposite-eye background identities mixed");
        ++overlap;
    }
    require(overlap>0,"R51 no simultaneous independent donors in the slot");
    std::printf("[R51] %d dual-eye donor cells, R18 parity <= 1/255\n",overlap);
    glDeleteProgram(generic);
    deleteProjectedProgram(split);
    const GLuint textures[]={clear,occluded,movie,shelf,slotDepth,slot};
    glDeleteTextures(6,textures);
}

std::array<GLuint,2> revealCounts(const pilivr::StereoProjector& projector){
    std::array<GLuint,8> commands{};
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER,projector.revealIndirectBuffer());
    const void* read=glMapBufferRange(GL_DRAW_INDIRECT_BUFFER,0,sizeof(commands),GL_MAP_READ_BIT);
    require(read,"cannot read the test indirect commands");
    std::memcpy(commands.data(),read,sizeof(commands));
    glUnmapBuffer(GL_DRAW_INDIRECT_BUFFER);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER,0);
    std::array<GLuint,2> active{};
    for(unsigned s=0;s<active.size();++s){
        require(commands[4*s]==6 && commands[4*s+2]==0 && commands[4*s+3]==0,
                "unexpected indirect draw command");
        active[s]=commands[4*s+1];
    }
    return active;
}

// Reproject real camera gradients through the near endpoint. The camera
// search is for the independent measurement only, never part of rendering.
void auditXrayProjection(const XrayFrame& frame,const std::vector<SurfacePixel>& views,
                         const std::vector<SurfacePixel>& reaches,const std::vector<uint8_t>& cold,
                         const std::vector<uint8_t>& warm){
    constexpr int w=XrayFrame::w,h=XrayFrame::h,W=2400,H=1350;
    constexpr int sw=XrayFrame::rgbW,sh=XrayFrame::rgbH;
    constexpr float K=w*XrayFrame::shift;
    for(int eye:{0,1}){
        int folds=0;
        float minimum=1.f;
        for(int y=0;y<h;++y)for(int x=1;x<w;++x){
            const int i=y*w+x;
            float dq=1-(eye?-K:K)*(views[i][eye+1]-views[i-1][eye+1]);
            require(std::isfinite(dq),"non-finite captured inverse coordinate");
            minimum=std::min(minimum,dq);
            folds+=dq<-.02f;
        }
        std::printf("[Xray] eye %d minimum inverse step %.5f, %d backward folds\n",eye,minimum,folds);
        require(folds==0,"captured endpoint has a backward fold");
    }
    auto cliff=[&](int eye,int y,int lo,int hi){
        int at=lo;
        float peak=0;
        for(int x=lo;x<hi;++x){
            const int i=y*w+x;
            float jump=(eye?-K:K)*(views[i][eye+1]-views[i+1][eye+1]);
            if(jump>peak){peak=jump;at=x;}
        }
        return peak>1.2f?at:-1;
    };
    int bracketed=0;
    const auto check=[&](int eye,int y0,int y1,int lo,int hi){
        for(int y=y0;y<y1;++y){
            int cell=cliff(eye,y,lo,hi);
            if(cell<0)continue;
            int link=lo;
            float peak=0;
            for(int x=lo-7;x<hi+7;++x){
                float step=(eye?-1:1)*(frame.raw[y*w+x][2]-frame.raw[y*w+x+1][2]);
                if(step>peak){peak=step;link=x;}
            }
            int mid=std::lround((link+1.)*sw/w),edge=mid,contrast=-1;
            const int row=int((y+.5)*sh/h)*sw;
            for(int x=mid-5;x<=mid+5;++x){
                int energy=0;
                for(int c=0;c<3;++c){
                    int i=4*(row+x)+c;
                    int delta=int(frame.rgb[i])-frame.rgb[i-4];
                    energy+=delta*delta;
                }
                if(energy>contrast){contrast=energy;edge=x;}
            }
            const int i=y*w+cell;
            float near=std::max(views[i][1+eye],views[i+1][1+eye])-XrayFrame::conv;
            float projected=float(edge)*w/sw-.5f+(eye?-K:K)*near;
            bracketed+=projected>=cell && projected<=cell+1;
        }
    };
    check(0,61,81,298,318);   // right hair
    check(1,145,166,250,275); // shorts
    check(1,171,204,225,270); // thigh and knee
    check(1,204,239,225,270); // calf
    std::printf("[Xray] native camera gradients inside projected cells %d/109\n",bracketed);
    require(bracketed>=100,"projected cells missed native RGB silhouettes");

    for(const auto* image:{&cold,&warm}){
        auto red=[&](int eye,int x,int y){return int((*image)[4*((2*y+eye)*W+x)]);};
        // A pasted white edge is a sustained band, not an isolated
        // one-pixel camera highlight. Compare to the same row of wall.
        for(bool sleeve:{false,true}){
            float overshoot=0;
            int rows=0;
            for(int y=sleeve?100:175;y<=(sleeve?122:200);++y){
                int cell=cliff(1,y,sleeve?234:229,sleeve?265:269);
                if(cell<0)continue;
                int x0=std::lround((cell+1.)*W/w);
                for(int j=y*H/h;j<(y+1)*H/h;++j){
                    int wall=0;
                    for(int x=x0-17;x<x0-9;++x)wall+=red(1,x,j);
                    for(int x=x0-9;x<=x0;++x){
                        int band=0;
                        for(int k=0;k<5;++k)band+=red(1,x+k,j);
                        overshoot=std::max(overshoot,band/5.f-wall/8.f);
                    }
                    ++rows;
                }
            }
            require(rows>=95 && overshoot<=(sleeve?20.f:26.f),"Eye 1 white sleeve or thigh band");
        }
        // At the hem the original bright wall must end where the
        // darker thigh starts. The sleeve is subtler, so compare its
        // outer fringe to the adjacent wall on the same scanline.
        for(int j=769;j<=774;++j)for(int x=1215;x<1221;++x)
            require(red(1,x,j)<135,"Eye 1 white extension below shorts");
        for(int j=534;j<=539;++j){
            int excess=0;
            for(int x=1167;x<=1170;++x)excess+=red(1,x,j)-red(1,x-7,j);
            require(excess<=4*10,"Eye 1 bright sleeve fringe");
        }
        int hairRows=0;
        for(int y=65;y<=85;++y){
            int cell=cliff(1,y,265,293);
            if(cell<0)continue;
            int x0=std::lround((cell+1.)*W/w);
            for(int j=y*H/h;j<(y+1)*H/h;++j){
                int runs=0;
                for(int x=x0-19;x<x0+14;++x)
                    runs+=red(1,x-1,j)>55 && red(1,x,j)<=55 && red(1,x+1,j)<=55;
                require(runs<=1,"Eye 1 detached dark hair outline");
                // Catch even a single isolated dark pixel when the
                // background reappears between it and the true edge.
                bool entered=false;
                for(int x=x0-19;x<x0+10;++x){
                    entered|=red(1,x,j)<40;
                    require(!entered || red(1,x,j)<75,"Eye 1 dark speck outside the hair");
                }
                hairRows+=runs;
            }
        }
        require(hairRows>=80,"Eye 1 lost the hair silhouette");
        auto mean=[&](int x,int y,int width){
            float sum=0;
            for(int k=0;k<width;++k)sum+=red(0,x+k,y);
            return sum/width;
        };
        // Sample the gap itself between the wall seam and the black shorts.
        for(int y=683;y<693;++y){
            float level=mean(1262,y,10);
            require(level>78 && level<122 && std::abs(level-mean(1262,y-1,10))<16,
                    "Eye 0 dark stripe at the upper shorts seam");
        }
        for(int y=693;y<747;++y){
            float level=mean(1260,y,12);
            require(level>78 && level<122 && std::abs(level-mean(1260,y-1,12))<12,
                    "Eye 0 alternating stripes beside shorts");
        }
        // Follow the slanted wall immediately behind the calf, stopping
        // above the physical baseboard.
        for(int y=210;y<=236;++y){
            int first=-1,last=-1;
            for(int x=240;x<270;++x){
                if(reaches[y*w+x][0]<=.02f)continue;
                if(first<0)first=x;
                last=x;
            }
            require(first>=0 && last>first,"Eye 0 missing calf gap");
            int x0=int((first+.5f)*W/w);
            for(int j=y*H/h+1;j<(y+1)*H/h;++j)
                require(mean(x0,j,6)>90,"Eye 0 dark patch behind calf");
        }
        for(int y=315;y<349;++y){
            float door=mean(1282,y,8);
            require(image==&cold?door>72:door<30,"Eye 0 shoulder/doorframe discontinuity");
        }
    }
    std::puts("PASS Xray cold/warm sleeve, thigh, hair, shorts, calf and doorframe");
}

constexpr float r55Shifts[]={.023f,.03708f};

void testR55Surface(){
    constexpr int w=518,h=48,x0=272;
    // Center-nearest samples at x=272..287 on the two sides of the
    // y=66/67 transition. The dark hair at 279 overshoots the wall-to-core
    // colour line on one row. The next row has a lighter core at 286.
    constexpr std::array<uint8_t,3> hair[2][16]={
        {{105,109,106},{102,107,104},{102,105,102},{99,102,99},{97,100,97},
         {102,105,102},{9,12,9},{20,22,19},{25,25,22},{34,31,32},
         {28,26,26},{21,21,19},{24,22,21},{34,28,26},{47,32,28},{89,66,57}},
        {{103,108,106},{102,106,104},{102,104,102},{99,102,100},{97,100,98},
         {104,107,105},{10,13,10},{21,23,21},{27,28,25},{33,31,31},
         {26,24,24},{23,22,20},{31,26,25},{44,31,30},{69,48,44},{134,106,96}}
    };
    // A monotone step at 277 followed by nine interior links. Keep
    // depth identical on both rows to isolate the change in RGB evidence.
    constexpr float profile[]={.020f,.022f,.026f,.028f,.033f,.054f,.230f,.448f,
                               .550f,.619f,.673f,.711f,.750f,.778f,.796f,.817f};
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R55 synthetic surface compute");
    const GLuint map=cameraMap(w,h);
    std::vector<float> depth(w*h);
    const auto guide=silhouetteRgb(w,h,[&](int x,int y){
        const int i=std::clamp(x-x0,0,15);
        depth[y*w+x]=profile[i];
        return hair[y>=h/2][i];
    });
    for(float shift:r55Shifts){
        gpu.resetTemporal();
        require(gpu.run(depth.data(),guide,map,w,h,shift,16.f/9,nullptr,0,0,true),
                "R55 synthetic surface dispatch");
        const auto camera=readSurface(map,w,h);
        int maxima=0,reversals=0;
        for(int y:{h/2-1,h/2}){
            const auto B=[&](int x){return camera[y*w+x][2];};
            require(B(286)-B(277)>.30f && B(286)-B(280)>.08f,"R55 flattened interior gradient");
            for(int x=276;x<=286;++x){
                require(std::isfinite(B(x)) && camera[y*w+x][3]==2.f,"R55 invalid physical material");
                maxima+=B(x)>B(x-1) && B(x)>B(x+1);
                reversals+=B(x)>B(x+1);
            }
        }
        std::printf("[R55 surface %.5f] physical B maxima %d, reversals %d\n",shift,maxima,reversals);
        require(!maxima && !reversals,"R55 colour overshoot corrupted the physical ramp");
    }
    glDeleteTextures(1,&guide);
    glDeleteTextures(1,&map);
}

// The flat-material transfer function, independent of either GPU path.
float materialDepth(float v,const DisparityPreset& preset,float shift){
    const float c=v-.5f,H=std::min(.5f,.068f/shift);
    const float r=std::clamp(v+preset.sCurveGain*c*(.25f-c*c),0.f,1.f);
    return std::clamp(.5f+.5f*preset.depthScale*std::pow(r,1.08f),.5f-H,.5f+H);
}

void testR55LimbDome(){
    constexpr int width=16;
    constexpr float shift=r55Shifts[1],pi=3.14159265f;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R55 limb surface compute");
    for(const auto dims:{std::array{518,294},std::array{448,252}}){
        const int w=dims[0],h=dims[1];
        const auto map=cameraMap(w,h);
        std::vector<float> depth(w*h);
        float worstRange=0,worstRim=0,worstFg=0,worstBg=0;
        const auto check=[&](float slope,float intercept,int margin){
            // Parallel copies enter and exit at opposite frame edges while
            // the middle limb stays fully visible through rows 0 and h-1.
            std::vector<std::array<int,3>> left(h);
            std::fill(depth.begin(),depth.end(),.10f);
            for(int y=0;y<h;++y){
                const int dx=int(std::floor(intercept+slope*(y-h/2)));
                const int center=w/2+20+dx;
                require(center>0 && center+width<w,"R55 central limb clipped");
                left[y]=margin>=0 ? std::array{margin,center,w-width-margin}
                                  : std::array{dx-width/2,center,w+dx-width/2};
                for(int x0:left[y]){
                    const int lo=std::max(0,x0),hi=std::min(w,x0+width);
                    if(lo<hi)std::fill(depth.begin()+y*w+lo,depth.begin()+y*w+hi,.68f);
                }
            }
            for(bool white:{false,true}){
                const auto guide=silhouetteRgb(w,h,[&](int x,int y){
                    if(white)return gray(182);
                    for(int x0:left[y]){
                        const int t=x-x0;
                        if(t>=0 && t<width)return gray(uint8_t(std::lround(34.f+43.f*std::sin(pi*t/15.f))));
                    }
                    return gray(94);
                });
                for(bool anime:{false,true}){
                    const auto preset=anime?DisparityPreset::anime():DisparityPreset::standard();
                    const float fg=materialDepth(.68f,preset,shift),bg=materialDepth(.10f,preset,shift);
                    const auto label=std::to_string(w)+(anime?" Anime":" Standard")+(white?" white":" shaded")+
                        " slope "+std::to_string(slope)+" intercept "+std::to_string(intercept)+
                        " margin "+std::to_string(margin);
                    gpu.resetTemporal();
                    require(gpu.run(depth.data(),guide,map,w,h,shift,16.f/9,nullptr,0,0,true,preset),
                            "R55 limb dispatch "+label);
                    const auto camera=readSurface(map,w,h);
                    for(int y=0;y<h;++y)for(int limb=0;limb<3;++limb){
                        const int x0=left[y][limb],x1=x0+width-1;
                        const int lo=std::max(0,x0),hi=std::min(w-1,x1);
                        const auto fail=[&](const char* what,int x,float value){
                            throw std::runtime_error("R55 limb "+label+" ("+std::to_string(x)+","+
                                std::to_string(y)+") "+what+" "+std::to_string(value));
                        };
                        const auto sample=[&](int x){
                            const auto& p=camera[y*w+x];
                            if(!std::isfinite(p[2]) || p[3]!=2.f)fail("invalid B/tag",x,p[2]);
                            return p[2];
                        };
                        float minB=1,maxB=0,maxBack=-1;
                        for(int x=lo;x<=hi;++x){
                            const float b=sample(x),error=std::abs(b-fg);
                            if(error>.008f)fail("FG error",x,error);
                            worstFg=std::max(worstFg,error);
                            minB=std::min(minB,b);
                            maxB=std::max(maxB,b);
                        }
                        // Check the last visible background texel even on the
                        // first row where the entire foreground has left.
                        for(int x:{x0-1,x1+1})if(x>=0 && x<w){
                            const float b=sample(x),error=std::abs(b-bg);
                            if(error>.002f)fail("BG error",x,error);
                            worstBg=std::max(worstBg,error);
                            maxBack=std::max(maxBack,b);
                        }
                        if(lo>hi)continue;
                        if(maxBack>=0 && minB-maxBack<fg-bg-.010f)fail("separation",lo,minB-maxBack);
                        if(maxB-minB>.008f)fail("range",lo,maxB-minB);
                        worstRange=std::max(worstRange,maxB-minB);
                        if(!y)continue;
                        const int prev=left[y-1][limb];
                        if(prev>=w || prev+width<=0)continue;
                        for(int side:{0,1}){
                            const int x=side?hi:lo;
                            const int px=side?std::min(w-1,prev+width-1):std::max(0,prev);
                            const float delta=std::abs(sample(x)-camera[(y-1)*w+px][2]);
                            if(delta>.008f)fail("adjacent rim",x,delta);
                            worstRim=std::max(worstRim,delta);
                        }
                    }
                }
                glDeleteTextures(1,&guide);
            }
        };
        for(float slope:{0.f,-.5f,.5f,-.75f,.75f,-.875f,.875f,-1.f,1.f,-1.125f,1.125f,-1.25f,1.25f})
            for(float intercept:{0.f,.5f})check(slope,intercept,-1);
        for(int margin=0;margin<=12;++margin)check(0,0,margin);
        std::printf("[R55 limb %dx%d] FG/BG error %.6f/%.6f, range %.6f, rim %.6f\n",
                    w,h,worstFg,worstBg,worstRange,worstRim);
        glDeleteTextures(1,&map);
    }
}

void testR55Projection(){
    constexpr int w=518,h=8,edge=256;
    // Symmetric shoulders with one dominant peak. For even link counts
    // sample slightly off centre so the two central increments do not tie.
    // Row 4 is a cliff + six links. Rows 5..7 retain R33/R34's camera
    // depths (their reference K is independent of the replay strength).
    constexpr float refK=.048f*w;
    const std::vector<std::vector<float>> steps={
        {.026f,.046f,.090f,.046f,.026f},
        {.024f,.036f,.079f,.061f,.036f,.024f},
        {.022f,.029f,.047f,.078f,.047f,.029f,.022f},
        {.020f,.025f,.039f,.068f,.052f,.039f,.025f,.020f},
        {.094f,.030f,.030f,.030f,.030f,.030f,.030f},
        {.45f/refK,2.f/refK,2.f/refK,.45f/refK}
    };
    constexpr int cut[]={2,2,3,3,0,1,3,3};
    pilivr::StereoProjector projector;
    for(float shift:r55Shifts){
        const float K=w*shift;
        float maxSnap=0,maxRamp=0,maxCurve=0;
        int dropouts=0,falseReach=0;
        for(int eye:{0,1}){
            const int dir=eye?-1:1;
            const auto index=[&](int k,int y){return y*w+edge+dir*k;};
            const auto depth=layeredDepth(w,h,[&](int x,int y){
                const int k=dir*(x-edge);
                if(y>=6){
                    const float t=std::clamp(k/8.f,0.f,1.f);
                    return .5f+2.70f*t*t*(y==6?2.f-t:3.f-2.f*t)/refK;
                }
                float z=.5f;
                for(int i=0;i<k && i<int(steps[y].size());++i)z+=steps[y][i];
                return z;
            });
            const auto rgb=silhouetteRgb(w,h,[&](int x,int y){return gray(dir*(x-edge)>cut[y]?24:185);});
            const auto raw=readSurface(depth,w,h);
            const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
            require(view && projector.reachTexture(),"R55 guided projection");
            const auto views=readSurface(view,w,h),reach=readSurface(projector.reachTexture(),w,h);
            for(int y=0;y<h;++y){
                const auto z=[&](int k){return comfortableDisparityOffset(raw[index(k,y)][2]-.5f,shift);};
                for(int k=-10;k<=20;++k){
                    const auto& r=reach[index(k,y)];
                    const auto& v=views[index(k,y)];
                    require(std::isfinite(v[1]) && std::isfinite(v[2]) &&
                            std::isfinite(r[0]) && std::isfinite(r[1]),"R55 non-finite synthetic projection");
                    falseReach+=r[1-eye]!=0.f || (y>=5 && r[eye]!=0.f);
                }
                if(y==5)continue; // Competing peaks must not acquire a reveal, even with sharp RGB.
                if(y<5){
                    const float front=z(y==4?3:8);
                    int first=-1,last=-1,count=0;
                    // Flat exterior at zero. Measure the complete reveal
                    // against a sharp step, including subpixel coverage.
                    auto gap=[&](float p){
                        return p>1+K*front?0.f:std::clamp(p,0.f,K*front);
                    };
                    for(int k=-10;k<=20;++k){
                        const int i=index(k,y);
                        const float p=k-cut[y],a=gap(p-.25f),b=gap(p+.25f);
                        const float expected=std::abs(a-b)>.55f?gap(p):.5f*(a+b);
                        maxSnap=std::max(maxSnap,std::abs(K*reach[i][eye]-expected));
                        if(reach[i][eye]==0.f)continue;
                        if(!count)first=k;
                        ++count;
                        last=k;
                        maxSnap=std::max(maxSnap,K*std::abs(views[i][eye+1]-reach[i][eye]));
                    }
                    dropouts+=count<2 || count!=last-first+1 || first!=cut[y];
                    // The opposite eye must occlude in a single step of the same height.
                    float occlusion=0;
                    for(int k=-10;k<10;++k)
                        occlusion=std::max(occlusion,views[index(k+1,y)][2-eye]-views[index(k,y)][2-eye]);
                    maxSnap=std::max(maxSnap,K*std::abs(occlusion-front));
                    if(y!=4)continue;
                }
                // Invert the expected piecewise-linear camera profile at both
                // sample phases. For the asymmetric cliff only z[1],z[2]
                // may move to z[3]. Check the remaining ramp in both eyes.
                for(int sign:{1,-1}){
                    const int channel=sign>0?1+eye:2-eye;
                    auto expected=[&](float p){
                        float a=z(y==4?3:-12);
                        for(int k=y==4?2:-11;k<=24;++k){
                            float b=z(y==4?std::max(k,3):k);
                            float l=k-1+sign*K*a,r=k+sign*K*b;
                            if(p<=r)return a+(b-a)*(p-l)/(r-l);
                            a=b;
                        }
                        throw std::runtime_error("R55 inverse outside reference");
                    };
                    const int start=y==4?int(std::ceil(1.25f+sign*K*z(3))):-6;
                    for(int k=start;k<=16;++k){
                        const float ref=.5f*(expected(k-.25f)+expected(k+.25f));
                        float& error=y==4?maxRamp:maxCurve;
                        error=std::max(error,K*std::abs(views[index(k,y)][channel]-ref));
                    }
                }
            }
            glDeleteTextures(1,&rgb);
            glDeleteTextures(1,&depth);
        }
        std::printf("[R55 guided %.5f] dropouts %d, false reaches %d, max snap/ramp/curve error %.5f/%.5f/%.5f texels\n",
                    shift,dropouts,falseReach,maxSnap,maxRamp,maxCurve);
        require(!dropouts && maxSnap<=.02f,"R55 sigmoid or local shoulder failed to snap coherently");
        require(maxRamp<=.02f,"R55 interior ramp moved beyond the two-sample shoulder");
        require(!falseReach && maxCurve<=.01f,"R55 guided R33 overlap or R34 continuous curve");
    }
}

namespace r55 {
template<class Record=SurfacePixel>
std::vector<Record> readRecords(GLuint buffer,int count){
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
    const auto records=static_cast<const Record*>(glMapBufferRange(
        GL_SHADER_STORAGE_BUFFER,0,count*sizeof(Record),GL_MAP_READ_BIT));
    require(records!=nullptr,"R55 compute readback");
    std::vector<Record> result(records,records+count);
    require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER),"R55 corrupt compute buffer");
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
    return result;
}

// Read the walk endpoints, ownership and full-precision disparities before
// inverse sampling and RGBA16F rounding can hide an interior change.
struct RunSample { float raw,d; int back,front,span; };
static_assert(sizeof(RunSample)==20,"R55 std430 run sample layout");
GLuint classificationProbe(const std::string& header){
    std::string src=extractShader(header,"kernel");
    replaceOnce(src,"// PILI PROJECTION MATH",extractShader(header,"projectionMath"));
    replaceOnce(src,"shared int spanAt[2*pitch];",R"glsl(
shared int spanAt[2*pitch];
shared ivec2 ends[2*pitch];
struct RunSample { float raw,d; int back,front,span; };
layout(std430,binding=0) writeonly buffer Probe { RunSample samples[]; };
)glsl");
    replaceOnce(src,"float d=raw[j];","float d=raw[j]; ends[j]=ivec2(0);");
    replaceOnce(src,"int n=abs(front-back);","ends[j]=ivec2(back-j,front-j); int n=abs(front-back);");
    const auto tail=src.find("vec4 v=texelFetch(first,pos,0);");
    require(tail!=std::string::npos,"R55 missing projection readback point");
    src.replace(tail,std::string::npos,R"glsl(
    samples[pos.y*dims.x+pos.x]=RunSample(raw[cx],sDisp[cx],ends[cx].x,ends[cx].y,spanAt[cx]);
}
)glsl");
    const GLuint program=DisparityGpu::compileCompute(src.c_str(),"R55 classified runs");
    require(program,"R55 classification probe compile");
    return program;
}

std::vector<RunSample> probeRuns(GLuint program,int w,int h,GLuint depth,GLuint rgb,float shift,GLuint points=0){
    GLuint buffer=0;
    DisparityGpu::allocBuf(buffer,w*h*sizeof(RunSample));
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffer);
    glActiveTexture(GL_TEXTURE7);glBindTexture(GL_TEXTURE_2D,depth);
    glActiveTexture(GL_TEXTURE8);glBindTexture(GL_TEXTURE_2D,rgb);
    glActiveTexture(GL_TEXTURE9);glBindTexture(GL_TEXTURE_2D,points);
    glUseProgram(program);
    glUniform4f(0,shift,0,shift,0);
    glUniform2i(2,w,h);
    glUniform1i(3,rgb!=0);
    glUniform1i(4,points!=0);
    glDispatchCompute((w+63)/64,(h+1)/2,1);
    checkGl("R55 classification dispatch");
    const auto result=readRecords<RunSample>(buffer,w*h);
    glBindTexture(GL_TEXTURE_2D,0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
    glActiveTexture(GL_TEXTURE0);
    glUseProgram(0);
    glDeleteBuffers(1,&buffer);
    return result;
}

void testClassifiedRuns(GLuint program){
    // Each pair of rows mirrors a run. Sweep the first sample through all
    // 64 lanes, including runs straddling the edge of a workgroup.
    constexpr int w=256,lanes=64;
    constexpr float referenceK=20.f;
    // Specify the two expected shoulder samples (first, first+1) and
    // donor independently of the shader. A power-of-two row count keeps
    // the mirrored RGB lookups exactly on their texel centres.
    struct Run { int links,cut=-1,first=0,donor=0,background=185,foreground=24; };
    constexpr Run cases[]={
        {4},{12},{13},{7,0,1,3,64,112},{7,0,1,3,64,122},
        {7,1,2,4},{7,5,4,3},{7,6,5,4}
    };
    constexpr int h=2*lanes*std::size(cases);
    const auto sample=[](int x,int y){return (y%2?w-1-x:x)-64-(y/2)%lanes;};
    const auto depth=layeredDepth(w,h,[&](int x,int y){
        const Run run=cases[y/(2*lanes)];
        const int n=std::clamp(sample(x,y),0,run.links);
        float sum=0;
        for(int i=0;i<n;++i){
            // Pad [.8, .32, .32, .4] with strong links up to and past
            // the 12-link limit. Move the asymmetric peak one link in
            // for [.5, 1, .5, .5, .5, .5, .5] and its reverse.
            if(run.cut>=0)sum+=i==run.cut?1.f:.5f;
            else sum+=i==0?.8f:i<=2?.32f:.4f;
        }
        return .5f+sum/referenceK;
    });
    const auto rgb=silhouetteRgb(w,h,[&](int x,int y){
        const Run run=cases[y/(2*lanes)];
        const int k=sample(x,y);
        return gray(k>(run.cut>=0?run.cut:3)?run.foreground:run.background);
    });
    const auto result=probeRuns(program,w,h,depth,rgb,r55Shifts[1]);
    // Reuse just the four-link fixture without RGB, at K=20. Legacy
    // lookahead can cross the weak pair towards .8 but not towards .4.
    // These are absolute sample indices within the run, before reflection.
    const auto legacy=probeRuns(program,w,2*lanes,depth,0,referenceK/w);
    constexpr int front[]={1,1,2,4,4},span[]={0,0,2,4,4},donor[]={0,1,2,4,4};
    for(int y=0;y<2*lanes;++y){
        const int dir=y%2?-1:1,start=64+y/2;
        const auto at=[&](int u){return legacy[y*w+(dir>0?start+u:w-1-start-u)];};
        for(int u=0;u<=4;++u){
            const auto p=at(u);
            require(p.back==-dir*u && p.front==dir*(front[u]-u) && p.span==span[u] && p.d==at(donor[u]).raw,
                    "R55 legacy depth-only walk row "+std::to_string(y)+" u "+std::to_string(u));
        }
    }
    std::puts("[R55 depth-only] exact legacy walk, span and disparity, mirrored x 64 lanes");
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);

    float minKeep=1,maxKeep=0;
    for(int y=0;y<h;y+=2){
        const Run run=cases[y/(2*lanes)];
        const int lane=y/2%lanes,start=64+lane;
        const auto where=std::to_string(run.links)+" links, cut "+std::to_string(run.cut)+", lane "+std::to_string(lane);
        const auto at=[&](int k){return result[y*w+start+k];};
        for(int k=0;k<=run.links;++k){
            const auto p=at(k),mirror=result[(y+1)*w+w-1-start-k];
            const float raw=p.raw,d=p.d;
            require(p.back==-k && p.front==run.links-k && mirror.back==-p.back && mirror.front==-p.front,
                    "R55 inconsistent walk endpoints "+where);
            require(raw==mirror.raw && d==mirror.d && (!k || d>=at(k-1).d),
                    "R55 mirrored disparity mismatch or reversal "+where);
            if(run.cut>=0){
                const int left=k==run.cut,right=k==run.cut+1;
                require(p.span==left+2*right && mirror.span==2*left+right,"R55 misplaced RGB cut "+where);
            }
            // Cut 1 protects u=1 and moves only 2,3. Cut 5 protects u=6
            // and moves only 4,5. Cut 0 retains the original 1,2 check.
            if(run.cut>=0 && (k==run.first || k==run.first+1)){
                // Measure effective keep from the shoulder and its raw donor.
                const float keep=(d-raw)/(at(run.donor).raw-raw);
                require(keep>=.25f && keep<=.75f,"R55 missing fractional shoulder "+where);
                minKeep=std::min(minKeep,keep);
                maxKeep=std::max(maxKeep,keep);
            }else if(run.cut>=0 || run.links>12 || k==0 || k==run.links){
                require(d==raw,"R55 moved raw interior, endpoint or over-limit sample "+where);
            }else{
                require(d==at(0).raw || d==at(run.links).raw,"R55 incomplete weak bridge "+where);
            }
        }
    }
    std::printf("[R55 walk] mirrored 4/12/13 links, cuts 0/1/5/6 x 64 lanes, fractional keep %.3f..%.3f, exact interior\n",
                minKeep,maxKeep);
}

void testBorderSlope(GLuint program){
    // Both sides of the binary16 trailing-link transition. At this size
    // false ownership can disappear in projection, so inspect the walk.
    constexpr int w=64,h=6,packed=DisparityGpu::pointBorderWidth;
    std::vector<SurfacePixel> camera(w*h);
    std::vector<SurfacePixel> points(packed*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const float d=std::min(x,14);
        const float b=y<2?.61f+d*(.022f-.0003f*d):
            (.61518f+(y<4?-1.e-5f:1.e-5f))+d*(.025f-.00074f*d);
        const float g=std::min(b,.5f+.035f*d);
        const int u=y%2?w-1-x:x;
        camera[y*w+u]={g,g,b,2.f};
        if(x<16)points[y*packed+(y%2)*4+x/4][x%4]=b;
    }
    const auto map=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,camera.data());
    const auto pointMap=createTexture2D(packed,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,points.data());
    const auto rgb=silhouetteRgb(w,h,[](int,int){return gray(128);});
    for(float shift:r55Shifts)for(GLuint signal:{0u,pointMap}){
        const auto runs=probeRuns(program,w,h,map,rgb,shift,signal);
        for(int y=0;y<h;++y)for(int x=0;x<=8;++x){
            const int dir=y%2?-1:1;
            const auto& p=runs[y*w+(dir==1?x:w-1-x)];
            require(p.back==-dir*x && p.front==dir*(8-x),"R55 missing eight-link border ramp");
            require(p.span==0 && p.d==p.raw,"R55 snapped continuous border slope at "+std::to_string(x));
        }
    }
    glDeleteTextures(1,&pointMap);
    glDeleteTextures(1,&map);
    glDeleteTextures(1,&rgb);
    std::puts("[R55 border slope] strong physical links, no ownership or snapped samples");
}

void testGuidedCliffs(){
    constexpr int w=518,h=4,edge=256;
    constexpr float shift=r55Shifts[1],K=w*shift,referenceK=20.f;
    constexpr float steps[]={.12f,.4f,1.6f,1.6f,.4f};
    constexpr float extrema[]={.72f,.50f,.70f,.48f};
    const auto sample=[](int x,int y){return (y%2?w-1-x:x)-edge;};
    const auto depth=layeredDepth(w,h,[&](int x,int y){
        const int k=sample(x,y);
        if(y>=2)return extrema[std::clamp(k,0,3)];
        float z=.5f;
        for(int i=0;i<k && i<5;++i)z+=steps[i]/referenceK;
        return z;
    });
    const auto rgb=silhouetteRgb(w,h,[&](int x,int y){
        const int k=sample(x,y);
        const bool foreground=y<2?k>=3:std::clamp(k,0,3)%2==0;
        return gray(foreground?24:185);
    });
    pilivr::StereoProjector projector;
    const GLuint view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
    require(view && projector.reachTexture(),"R55 guided cliffs");
    const auto reach=readSurface(projector.reachTexture(),w,h);
    for(int eye:{0,1}){
        for(int x=0;x<w;++x){
            const auto& r=reach[eye*w+x];
            require(r[0]==0 && r[1]==0,"R55 sloped competing peaks created a false reveal");
        }
        // Only the middle link rises in this direction. Probe the projected
        // .50 -> .70 gap just before its foreground sample, past the .72 tip.
        const int x=edge+1+std::lround(.20f*K);
        const float gap=K*reach[(eye+2)*w+(eye?w-1-x:x)][eye];
        std::printf("[R55 cliffs] eye %d sloped tie zero, central reveal %.3f texels\n",eye,gap);
        require(gap>2.5f,"R55 adjacent extrema lost their shared cliff");
    }
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);
}

void testShiftedTies(){
    // Each triplet has two identical rows followed by a broader tie one
    // sample farther along. Averaging the three can invent a unique peak.
    constexpr int w=518,lanes=64,h=3*2*lanes;
    const auto sample=[](int x,int y){
        const int triplet=y/3;
        return (triplet%2?w-1-x:x)-192-triplet/2-(y%3==2);
    };
    const auto depth=layeredDepth(w,h,[&](int x,int y){
        const float outer=y%3==2?.9f:.4f;
        const float steps[]={.12f,outer,1.6f,1.6f,outer};
        float z=.5f;
        for(int i=0;i<sample(x,y) && i<5;++i)z+=steps[i]/20.f;
        return z;
    });
    const auto rgb=silhouetteRgb(w,h,[&](int x,int y){return gray(sample(x,y)>2?24:185);});
    pilivr::StereoProjector projector;
    const auto view=projector.resolve(depth,r55Shifts[1],0,0,0,0,1.f,rgb);
    require(view && projector.reachTexture(),"R55 shifted tie projection");
    const auto reach=readSurface(projector.reachTexture(),w,h);
    for(int y=1;y<h;y+=3)for(int x=0;x<w;++x){
        const auto& r=reach[y*w+x];
        require(r[0]==0 && r[1]==0,"R55 false reveal on tied middle row "+std::to_string(y)+
                " x "+std::to_string(x));
    }
    std::puts("[R55 shifted ties] zero middle-row reach in both eyes, mirrored x 64 lanes");
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);
}

void testUnconfirmedTies(){
    constexpr int w=518,lanes=64,h=3*2*lanes;
    constexpr float referenceK=20.f;
    using Steps=std::array<float,6>;
    // Keep each group of rows aligned, then mirror the entire group.
    const auto sample=[](int x,int y,int rows=3){
        const int group=y/rows;
        return (group%2?w-1-x:x)-192-group/2;
    };
    const auto rgb=silhouetteRgb(w,h,[&](int x,int y){return gray(sample(x,y)>=3?24:185);});
    pilivr::StereoProjector projector;
    const auto check=[&](const std::string& name,const Steps& center,const Steps& above,const Steps& below,
                         float shift=r55Shifts[1],float neighborBase=.5f){
        const auto depth=layeredDepth(w,h,[&](int x,int y){
            const auto& steps=y%3==1?center:y%3==0?above:below;
            float z=y%3==1?.5f:neighborBase;
            const int k=sample(x,y);
            for(int i=0;i<k && i<int(steps.size());++i)z+=steps[i]/referenceK;
            return z;
        });
        const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
        require(view && projector.reachTexture(),"R55 tie projection "+name);
        const auto reach=readSurface(projector.reachTexture(),w,h);
        for(int y=1;y<h;y+=3){
            const auto first=reach.begin()+y*w;
            require(std::all_of(first,first+w,[](const SurfacePixel& r){return r[0]==0.f && r[1]==0.f;}),
                    "R55 false reveal on "+name+" center row "+std::to_string(y));
        }
        glDeleteTextures(1,&depth);
        std::printf("[R55 %s] zero center-row reach in both eyes, mirrored x 64 lanes\n",name.c_str());
    };

    // v8 P1 #1. Neither weak votes nor opposing strong votes resolve a tie.
    // Include the wider, two-sided taper that previously bypassed voting.
    constexpr Steps tied={.12f,.4f,1.6f,1.6f,.4f};
    constexpr Steps taper={.12f,.76f,1.6f,1.6f,.76f,.12f};
    constexpr Steps weak={.12f,.11f,.33f,.24f,.11f,.12f};
    constexpr Steps early={.12f,.7f,1.6f,1.f,.7f,.12f};
    constexpr Steps late={.12f,.7f,1.f,1.6f,.7f,.12f};
    check("weak votes",tied,weak,weak);
    check("opposing votes",tied,early,late);
    check("weak taper",taper,weak,weak);
    check("opposing taper",taper,early,late);

    // v8 P1 #3. Both neighbors prefer the first of the two center links,
    // but each has an equally strong rival two or three links farther on.
    constexpr Steps center={.5f,2.f,2.f,.5f};
    constexpr Steps two={.4f,1.6f,1.125f,1.6f,.4f};
    constexpr Steps three={.4f,1.6f,1.125f,.4f,1.6f,.4f};
    check("peaks 2 links apart",center,two,two,16.f/w,.375f);
    check("peaks 3 links apart",center,three,three,16.f/w,.375f);
    glDeleteTextures(1,&rgb);

    // v9 P1 #1. In units of 1/2048 the four-link run rises by
    // 80,164,164,80. Its exterior rises (18+29 and 20+7) select
    // extendedSlope, and both tied links share the RGB transition.
    const auto extended=[&](const std::string& name,const std::vector<int>& offsets,bool confirmed){
        const int rows=int(offsets.size()),height=2*lanes*rows;
        const auto guide=silhouetteRgb(w,height,[&](int x,int y){
            const int k=sample(x,y,rows);
            return gray(k<4?20:k==4?100:180);
        });
        const auto depth=layeredDepth(w,height,[&](int x,int y){
            constexpr int profile[]={0,18,47,127,291,455,535,555,562};
            const int k=std::clamp(sample(x,y,rows),0,8);
            return .5f+(profile[k]+(k==4?offsets[y%rows]:0))/2048.f;
        });
        constexpr float shift=r55Shifts[1],K=w*shift;
        const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,guide);
        require(view && projector.reachTexture(),"R55 extended tie projection "+name);
        const auto reach=readSurface(projector.reachTexture(),w,height);
        for(int y=0;y<height;++y){
            const bool resolved=std::abs(offsets[y%rows])>1;
            const int eye=(y/rows)%2;
            float peak=0;
            bool clear=true;
            for(int x=0;x<w;++x){
                const auto& r=reach[y*w+x];
                clear=clear && r[0]==0.f && r[1]==0.f;
                peak=std::max(peak,K*r[eye]);
            }
            require((resolved || confirmed)?peak>4.f:clear,"R55 "+name+" row "+std::to_string(y)+
                    " reveal "+std::to_string(peak));
        }
        glDeleteTextures(1,&depth);
        glDeleteTextures(1,&guide);
        std::printf("[R55 %s] all %d rows, mirrored x 64 lanes\n",name.c_str(),rows);
    };
    // Moving just the middle sample by one half-float step changes the
    // difference of the two rises by 2*20/2048 = 0.01953125 texels.
    extended("opposing in-band ties",{1,0,-1},false);
    extended("exact contour ties",{0,0,0},false);
    extended("confirmed contour",{16,0,16},true);
    // Two tied rows need both outer votes. Neither side of a longer
    // plateau can use an intervening tie to confirm the contour.
    extended("confirmed two-row contour",{16,0,1,16},true);
    extended("unconfirmed three-row contour",{16,1,0,-1,16},false);
}

void testForegroundValleys(){
    // v8 P1 #2. A .65 plateau across the valley must not suppress the
    // .50 -> .63 -> .70 cliff. Probe its projected end in the revealing eye.
    constexpr int w=518,lanes=64,h=2*lanes;
    constexpr float shift=r55Shifts[1],K=w*shift;
    const auto sample=[](int x,int y){return (y%2?w-1-x:x)-192-y/2;};
    pilivr::StereoProjector projector;
    std::array<float,h> twoSampleGap{};
    const auto check=[&](int width,bool rejectedTip=false){
        const std::string name=std::to_string(width)+"-sample valley"+(rejectedTip?" with RGB-rejected tip":"");
        std::vector<SurfacePixel> pixels(w*h);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const int k=sample(x,y);
            const float d=k<=0?.65f:k<=width?.50f:k==width+1?.63f:.70f;
            // Only G changes. The matching RGB of the second .50 sample
            // rejects the tip, so its effective depth falls back to .65.
            pixels[y*w+x]={.35f+.4f*d,rejectedTip && k==1?.75f:d,d,2.f};
        }
        const auto depth=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,pixels.data());
        const auto rgb=silhouetteRgb(w,h,[&](int x,int y){
            const int k=sample(x,y);
            return gray(k<=0 || k>width?24:185);
        });
        const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
        require(view && projector.reachTexture(),"R55 foreground valley projection");
        const auto reach=readSurface(projector.reachTexture(),w,h);
        float minimum=K;
        for(int y=0;y<h;++y){
            const int eye=y%2,x=192+y/2+width+std::lround(.20f*K);
            const float gap=K*reach[y*w+(eye?w-1-x:x)][eye];
            require(gap>2.5f,"R55 lost reveal across "+name+" row "+
                    std::to_string(y)+" gap "+std::to_string(gap));
            if(rejectedTip)require(std::abs(gap-twoSampleGap[y])<.001f,
                                   "R55 RGB rejection changed valley reach at row "+std::to_string(y));
            else if(width==2)twoSampleGap[y]=gap;
            minimum=std::min(minimum,gap);
        }
        std::printf("[R55 %s] min reveal %.3f texels, mirrored x 64 lanes\n",name.c_str(),minimum);
        glDeleteTextures(1,&depth);
        glDeleteTextures(1,&rgb);
    };
    for(int width:{1,2,3})check(width);
    check(2,true);
}

void testAdjacentExtrema(GLuint program){
    constexpr int w=518,lanes=64,h=2*lanes;
    constexpr float shift=r55Shifts[1],K=w*shift;
    constexpr float profile[]={.30f,.72f,.50f,.70f,.48f};
    const auto sample=[](int x,int y){return std::clamp((y%2?w-1-x:x)-192-y/2,0,4);};
    const auto depth=layeredDepth(w,h,[&](int x,int y){return profile[sample(x,y)];});
    const auto rgb=silhouetteRgb(w,h,[&](int x,int y){return gray(sample(x,y)%2?24:185);});
    const auto runs=probeRuns(program,w,h,depth,rgb,shift);
    pilivr::StereoProjector projector;
    const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
    require(view && projector.reachTexture(),"R55 alternating extrema projection");
    const auto reach=readSurface(projector.reachTexture(),w,h);
    float minimum=K;
    for(int y=0;y<h;++y){
        const int eye=y%2,start=192+y/2;
        // Ownership bits are always in increasing camera x order.
        const int left=eye?w-1-start-4:start;
        constexpr int ownership[]={1,3,3,3,2};
        for(int k=0;k<5;++k){
            const auto& p=runs[y*w+left+k];
            require(p.span==ownership[k] && p.d==p.raw,"R55 lost cliff ownership row "+
                    std::to_string(y)+" x "+std::to_string(left+k));
        }
        // Probe the .50 -> .70 link specifically, beyond the .72 tip.
        const int x=start+2+std::lround(.20f*K);
        const float gap=K*reach[y*w+(eye?w-1-x:x)][eye];
        require(gap>2.5f,"R55 alternating extrema lost central reveal row "+std::to_string(y));
        minimum=std::min(minimum,gap);
    }
    std::printf("[R55 extrema] ownership 1/3/3/3/2, min central reveal %.3f texels, mirrored x 64 lanes\n",minimum);
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);
}

std::vector<SurfacePixel> checkEqualGradients(int w,int edge,float nearDepth,const std::vector<int>& boundaries,
                                              float tolerance,float shift=r55Shifts[1]){
    constexpr int h=2,W=1920;
    const float K=shift*w;
    const auto depth=layeredDepth(w,h,[&](int x,int y){
        return (y?w-1-x:x)<=edge?nearDepth:.50f;
    });
    // Reflect native RGB pixels as well as depth samples. Each boundary
    // contributes exactly one equal-strength gradient at its integer x.
    const auto rgb=silhouetteRgb(W,h,[&](int x,int y){
        int value=0;
        for(int b:boundaries)if((y?W-1-x:x)>=b)value+=64;
        return gray(value);
    });
    pilivr::StereoProjector projector;
    const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
    require(view && projector.reachTexture(),"R55 native gradient projection");
    const auto views=readSurface(view,w,h),reach=readSurface(projector.reachTexture(),w,h);
    float maxError=0,maxStep=0;
    for(int x=0;x<w;++x)for(int eye:{0,1}){
        const int mirror=2*w-1-x;
        const float dv=K*std::abs(views[x][1+eye]-views[mirror][2-eye]);
        const float dr=K*std::abs(reach[x][eye]-reach[mirror][1-eye]);
        require(dv<=tolerance && dr<=tolerance,"R55 equal native gradients biased eye "+std::to_string(eye)+
                " at x "+std::to_string(x));
        maxError=std::max({maxError,dv,dr});
        if(x>0)maxStep=std::max(maxStep,K*(views[x-1][1]-views[x][1]));
    }
    require(maxStep>3.f,"R55 missing native RGB occlusion");
    std::printf("[R55 equal gradients] 1920/%d, %zu ties, shift %.5f, step %.3f, max mirror error %.5f texels\n",
                w,boundaries.size(),shift,maxStep,maxError);
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);
    return views;
}

void testEqualGradients(){
    checkEqualGradients(480,240,.70f,{963,964},.01f);
    // Boundary 255 lies exactly on the next camera centre at 1920/448.
    checkEqualGradients(448,58,.69f,{254,255},0.f);
    checkEqualGradients(448,58,.69f,{252,253,255},0.f);
    // At x=62 this shift puts the ray between the three-edge centroid
    // and the midpoint of the outer edges. Enhanced alone misses that bias.
    const auto views=checkEqualGradients(448,58,.69f,{252,253,255},0.f,.0396f);
    require(std::abs(views[62][1])<=1e-4f,"R55 centroid missed background at left x=62");
    require(std::abs(views[448+(447-62)][2])<=1e-4f,"R55 centroid missed background at right x=385");
}

void testMaterialHistory(){
    // Feed the history pass its physical inputs directly, before any
    // filtering of the fixture or half-float rounding of the camera map.
    // Lay out independent profiles horizontally. The history pass can match
    // the next row, so keep the same two mirrored rows for every alignment.
    constexpr int stride=128,lanes=64,w=stride*lanes,h=2;
    constexpr float profile[]={.20f,.48f,.49f,.51f,.53f,.55f,.57f,.59f,.60f,.70f};
    const auto program=DisparityGpu::compileCompute(pilivr::kSurfaceHistory,"R55 history");
    require(program,"R55 history compile");
    const auto edge=[](int lane){return lane*stride+24+lane;};
    const auto sample=[&](int x){return x-edge(x/stride);};
    const auto guideFor=[&](int second){
        return silhouetteRgb(w,h,[&](int x,int y){
            const int k=sample(y?w-1-x:x);
            return gray(k<=0?185:k==2?second:24);
        });
    };
    const auto rgb=guideFor(24);
    const auto flat=silhouetteRgb(w,h,[](int,int){return gray(24);});
    std::vector<float> depth(w*h);
    for(int x=0;x<w;++x)depth[x]=depth[2*w-1-x]=profile[std::clamp(sample(x),0,9)];
    GLuint input=0,prior=0,current=0;
    DisparityGpu::allocBuf(input,w*h*sizeof(float));
    DisparityGpu::allocBuf(prior,w*h*sizeof(SurfacePixel));
    DisparityGpu::allocBuf(current,w*h*sizeof(SurfacePixel));
    glUseProgram(program);
    glUniform2i(0,w,h);
    glUniform1i(2,0); // stationary, no flow
    std::vector<SurfacePixel> surface;
    const auto run=[&](GLuint guide,bool track){
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,input);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,w*h*sizeof(float),depth.data());
        // Match DisparityGpu's raw and shaped bindings for the projected path.
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,input);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,input);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,prior);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,current);
        for(int unit=2;unit>=0;--unit){
            glActiveTexture(GL_TEXTURE0+unit);
            glBindTexture(GL_TEXTURE_2D,guide);
        }
        glUniform1i(1,track);
        glDispatchCompute(w/64,h,1);
        checkGl("R55 history dispatch");
        std::swap(prior,current);
        surface=readRecords(prior,w*h);
        for(int x=0;x<w;++x){
            const float z=surface[x][0];
            require(z>=(guide==flat?.48f:depth[x]) && z<=.70f && (x%stride==0 || z>=surface[x-1][0]),
                    "R55 history reversed monotone depth at "+std::to_string(x));
            require(z==surface[2*w-1-x][0],"R55 asymmetric history at "+std::to_string(x));
        }
        return surface[edge(0)+1][0];
    };
    const auto accumulate=[&](){
        const float reset=run(rgb,false);
        require(reset>.49f,"R55 missing foreground lift on reset");
        for(int i=0;i<5;++i)
            require(std::abs(run(rgb,true)-reset)<1e-6f,"R55 tracked material drift");
        // Guard against a vacuous pass if the shader always resets. Age
        // occupies the upper half of the packed record (6.0 in binary16).
        for(int lane=0;lane<lanes;++lane)for(int k:{1,2}){
            const int x=edge(lane)+k;
            for(int i:{x,2*w-1-x}){
                uint32_t info;
                std::memcpy(&info,&surface[i][3],sizeof(info));
                require((info>>16)==0x4600 && surface[i][0]==reset,"R55 failed to accumulate six frames");
            }
        }
        return reset;
    };
    // Frame seven changes only the second foreground colour. Even the
    // tiny lift loss at gray 57 must reset the first sample immediately.
    for(int second:{128,57}){
        const auto changed=guideFor(second);
        const float lifted=accumulate();
        const float tracked=run(changed,true);
        const auto seventh=surface;
        const float fresh=run(changed,false);
        for(int lane=0;lane<lanes;++lane){
            const int i=edge(lane)+1;
            const float expected=surface[i][0];
            require(expected==surface[i+1][0] && (second==128?expected==.49f:
                    expected<lifted && lifted-expected<1e-4f),"R55 incorrect partial-loss reset");
            require(seventh[i][0]==expected && seventh[i+1][0]==expected,
                    "R55 stale lift at gray "+std::to_string(second)+" alignment "+std::to_string(lane));
        }
        std::printf("[R55 history] 24 -> %d, frame 7 %.8f, reset %.8f, zero reversals, mirrored x 64 lanes\n",
                    second,tracked,fresh);
        glDeleteTextures(1,&changed);
    }

    // Keep the observation and colour of the first foreground pixel fixed.
    // Only its supporting edge disappears. No old lift may survive one frame.
    const float reset=accumulate();
    std::fill(depth.begin(),depth.end(),.48f);
    const float gone=run(flat,true);
    require(gone==.48f,"R55 stale uplift after edge disappeared");
    for(int i=0;i<5;++i)run(flat,true);
    std::fill(depth.begin(),depth.end(),.51f);
    const float tracked=run(flat,true),fresh=run(flat,false);
    require(fresh==.51f && tracked>gone && tracked-gone<.5f*(fresh-gone),
            "R55 flat-surface history did not attenuate perturbation");
    std::printf("[R55 history] mirrored reset/tracked %.6f, edge gone %.6f, flat delta %.6f -> %.6f\n",
                reset,gone,fresh-gone,tracked-gone);

    // Seven vs eight .48 samples put the .58 donor just inside vs outside
    // the rim's support. Keep both snapshots so every alignment and mirror
    // has its own ceiling, even if the difference eventually disappears.
    const auto rimDepth=[&](int width){
        for(int x=0;x<w;++x){
            const int k=sample(x);
            depth[x]=depth[2*w-1-x]=k<=0?.20f:k<=width?.48f:.58f;
        }
        run(rgb,false);
        return surface;
    };
    const auto seven=rimDepth(7),eight=rimDepth(8);
    float maxParity=0;
    for(int lane=0;lane<lanes;++lane){
        const int x=edge(lane)+1;
        for(int i:{x,2*w-1-x}){
            const float odd=seven[i][0],even=eight[i][0];
            require(std::isfinite(odd) && std::isfinite(even) && std::abs(odd-even)<=.100001f,
                    "R55 history odd/even rim at "+std::to_string(i));
            maxParity=std::max(maxParity,std::abs(odd-even));
        }
    }
    std::printf("[R55 history] max mirrored odd/even rim delta %.6f\n",maxParity);

    for(int i=0;i<4;++i)glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,0);
    const GLuint buffers[]={input,prior,current};
    glDeleteBuffers(3,buffers);
    glDeleteTextures(1,&rgb);
    glDeleteTextures(1,&flat);
    glUseProgram(0);
    glDeleteProgram(program);
}

constexpr int w=XrayFrame::w,h=XrayFrame::h,W=2400,H=1350;
constexpr int sw=XrayFrame::rgbW,sh=XrayFrame::rgbH;
constexpr float conv=XrayFrame::conv;

// Left indices of camera links, recorded from the pre-history 518 profile
// (center-nearest). Both replays must cover the same rows, even if the
// projector fails to classify a single cliff on one of them.
struct Contour {
    const char* name;
    int eye,y0,y1;
    std::vector<int> links;
    // At joins and diffuse shoulders the RGB-guided cut can be several
    // links from the raw depth step. Fix these anchors for both strengths,
    // in camera coordinates, before looking at either projected eye.
    struct Cut { int row,nearest,reduced; };
    std::vector<Cut> cuts{};
    // First occupied x of a neighbouring contour in this eye, fixed from
    // the capture for {Standard, Enhanced}. Zero means no nearby contour.
    // Never infer the end of a clear flank from the reach being tested.
    struct Neighbor { int row,nearest[2],reduced[2]; };
    std::vector<Neighbor> neighbors{};
    int anchor(int y,bool reduced) const {
        for(const auto& cut:cuts)if(cut.row==y)return reduced?cut.reduced:cut.nearest;
        return links[y-y0];
    }
};
const Contour contours[]={
    {"temple",0,64,82,std::vector<int>(19,277),{},{
        {80,{285,285},{285,285}},{81,{286,286},{286,286}},{82,{286,287},{286,287}}}},
    {"right hair",1,61,80,{
        301,301,302,303,303,304,304,304,305,305,305,305,306,306,306,306,306,306,306,306}},
    {"left sleeve",0,110,134,{
        260,260,259,258,258,257,256,256,255,254,254,254,254,256,254,254,256,256,256,257,
        258,262,263,263,264}},
    {"waist",0,135,143,{
        264,265,266,265,265,269,270,275,275},{{135,266,266},{141,270,265}},{
        {142,{265,265},{265,265}},{143,{0,0},{265,264}}}},
    {"shorts",0,144,170,{
        274,274,274,274,274,274,273,273,273,273,273,273,273,273,273,273,272,272,271,271,
        270,270,271,270,267,266,265},{{166,268,271},{167,268,268}}},
    {"left outer",0,185,265,{
        255,255,254,253,253,253,252,252,251,251,250,250,249,249,249,249,249,249,249,249,
        249,250,250,251,251,252,252,253,253,253,254,254,255,255,256,256,256,256,257,257,
        258,258,259,259,260,260,260,261,261,262,262,263,263,263,263,264,265,265,266,266,
        266,267,267,267,267,266,267,268,268,269,269,269,269,269,269,269,269,269,269,269,
        269}},
    {"left inner",1,185,265,{
        281,280,280,279,278,277,276,275,274,274,272,271,270,269,269,268,267,266,266,265,
        266,266,267,268,268,268,269,269,269,269,270,270,270,271,271,271,272,272,273,273,
        273,273,273,274,273,273,273,274,274,274,274,274,274,275,275,276,276,276,276,277,
        277,278,278,279,279,279,279,280,281,281,281,279,286,286,284,283,282,281,281,280,
        280},{{195,272,274},{196,271,273},{256,281,281},{257,283,283},{258,284,284},{260,286,286}},{
        {258,{297,295},{298,296}},{259,{298,296},{298,296}},{260,{298,296},{298,296}}}},
    {"right inner",0,185,265,{
        294,294,294,294,294,294,294,294,294,293,293,293,293,293,293,293,293,293,293,293,
        293,293,293,293,293,293,293,293,293,293,293,294,294,293,293,293,294,293,293,293,
        293,292,292,292,292,292,292,292,293,293,293,293,293,292,293,293,293,293,294,294,
        294,294,294,294,294,294,294,293,293,293,292,292,292,291,291,291,291,291,291,291,
        291},{},{{260,{287,287},{287,288}}}},
    {"right outer",1,185,265,{
        312,312,312,312,312,312,310,310,309,309,309,308,308,308,308,308,307,307,307,307,
        307,307,307,307,306,306,306,307,307,307,307,307,307,307,307,307,307,307,307,307,
        307,307,307,307,307,307,306,306,306,306,305,305,305,305,305,304,303,303,303,303,
        302,302,302,302,301,301,301,300,300,300,300,300,300,300,300,300,300,300,301,300,
        300},{{190,310,310}},{
        {258,{285,285},{285,285}},{259,{285,285},{285,285}},{260,{287,287},{287,287}}}},
};

// Use the full-precision guided result from a separate stateless dispatch.
// In particular, neither camera classification nor history can affect it.
std::vector<float> guidedReference(DisparityGpu& reference,const std::vector<float>& input,
                                   GLuint guide,int width,int height,float shift){
    const auto map=cameraMap(width,height);
    require(reference.run(input.data(),guide,map,width,height,shift,16.f/9,nullptr,0,0,true),
            "R55 independent guided depth dispatch");
    glDeleteTextures(1,&map);
    return readRecords<float>(reference.bABTmp,width*height);
}

// Project the camera and its unfiltered border from the same dispatch.
GLuint projectCamera(DisparityGpu& gpu,pilivr::StereoProjector& projector,const std::vector<float>& depth,
                     GLuint guide,GLuint rgb,GLuint map,GLuint points,float shift,
                     const pilivr::TemporalFrameParams* temporal=nullptr){
    const int height=int(depth.size())/w;
    require(gpu.run(depth.data(),guide,map,w,height,shift,16.f/9,temporal,0,0,true,
                    DisparityPreset::standard(),0,0,0,points),
            "R55 camera and point border dispatch");
    const auto view=projector.resolve(map,shift,conv,0,0,0,1.f,rgb,0,0,0,0,points);
    require(view && projector.reachTexture(),"R55 camera projection");
    return view;
}

void testTroughThresholds(){
    // All twelve profiles share a 518-wide scanline, preserving K. Adjacent
    // mirrors meet on the same plateau, well outside either camera footprint.
    constexpr int cols=518,pitch=43;
    std::vector<int> centers={250,900,1400,1800,2000};
    for(int c=2200;c<=4000;c+=20)centers.push_back(c);
    for(int c=3000;c<=3400;++c)centers.push_back(c);
    std::sort(centers.begin(),centers.end());
    centers.erase(std::unique(centers.begin(),centers.end()),centers.end());
    require(centers.size()==476,"R55 incomplete trough sweep");
    // Interleave up to three adjacent thresholds, then repeat the triplet
    // above and below. Each measured row has identical walls at y +/- 3.
    std::vector<int> walls,measure;
    for(size_t i=0;i<centers.size();){
        size_t n=1;
        while(n<3 && i+n<centers.size() && centers[i+n]-centers[i+n-1]<=20)++n;
        for(size_t j=0;j<n;++j)measure.push_back(int(walls.size()+3+j));
        for(size_t j=0;j<9;++j)walls.push_back(centers[i+(j%3)%n]);
        i+=n;
    }
    const int rows=int(walls.size());
    DisparityGpu gpu;
    pilivr::StereoProjector projector;
    require(gpu.init() && gpu.hasImgStore,"R55 trough compute");
    const auto map=cameraMap(cols,rows);
    const auto points=cameraMap(DisparityGpu::pointBorderWidth,std::max(h,rows));
    std::vector<float> low(cols*rows),high(cols*rows);
    std::vector<int> material(cols);
    for(int x=0;x<cols;++x){
        const int u=std::clamp(x-1,0,12*pitch-1),lane=u/pitch,width=2+lane/2;
        const int k=(lane%2?pitch-1-u%pitch:u%pitch)-18;
        material[x]=k<0?0:k<width?1:2;
        for(int y=0;y<rows;++y){
            const int i=y*cols+x;
            const float wall=.10f+walls[y]/10000.f;
            low[i]=k<0?.68f:k<width?.10f:wall-1.e-5f;
            high[i]=k<0?.68f:k<width?.10f:wall+1.e-5f;
        }
    }
    struct Snapshot {
        std::vector<float> box;
        std::vector<SurfacePixel> camera,view,reach;
    };
    const auto capture=[&](const std::vector<float>& input,GLuint guide,GLuint output,float shift,bool reset){
        const int height=int(input.size())/cols;
        pilivr::TemporalFrameParams t;
        t.enabled=true;
        t.reset=reset;
        if(reset)gpu.resetTemporal();
        else require(gpu.surfaceValid && gpu.tempHasHistory,"R55 missing tracked trough history");
        const auto view=projectCamera(gpu,projector,input,guide,guide,output,points,shift,&t);
        return Snapshot{readRecords<float>(gpu.bBoxTmp,cols*height),readSurface(output,cols,height),
                        readSurface(view,cols,height),readSurface(projector.reachTexture(),cols,height)};
    };
    for(bool contrast:{false,true}){
        const auto guide=silhouetteRgb(cols,rows,[&](int x,int){
            constexpr uint8_t shades[]={132,124,128};
            return gray(contrast?shades[material[x]]:128);
        });
        for(float shift:r55Shifts){
            const float K=shift*cols;
            SurfacePixel peaks{};
            const auto compare=[&](const Snapshot& a,const Snapshot& b,const char* mode){
                for(int y:measure)for(int x=0;x<cols;++x){
                    const int i=y*cols+x;
                    const float box=std::abs(a.box[i]-b.box[i]);
                    const float blue=std::abs(a.camera[i][2]-b.camera[i][2]);
                    for(int eye:{0,1}){
                        const float inverse=K*std::abs(a.view[i][eye+1]-b.view[i][eye+1]);
                        const float reach=K*std::abs(a.reach[i][eye]-b.reach[i][eye]);
                        if(!(a.camera[i][3]==2 && b.camera[i][3]==2 && a.view[i][3]==-1 && b.view[i][3]==-1 &&
                             a.reach[i][3]==1 && b.reach[i][3]==1 &&
                             box<=.0005f && blue<=.0005f && inverse<=.05f && reach<=.05f)){
                            const int lane=std::clamp(x-1,0,12*pitch-1)/pitch;
                            std::ostringstream error;
                            error<<"R55 trough "<<mode<<" width "<<2+lane/2<<" mirror "<<lane%2
                                 <<" contrast "<<contrast<<" shift "<<shift<<" wall "<<walls[y]/10000.f
                                 <<" x "<<x<<" eye "<<eye<<" delta box/B/inverse/reach "
                                 <<box<<"/"<<blue<<"/"<<inverse<<"/"<<reach;
                            throw std::runtime_error(error.str());
                        }
                        const SurfacePixel delta={box,blue,inverse,reach};
                        for(int c=0;c<4;++c)peaks[c]=std::max(peaks[c],delta[c]);
                    }
                }
            };
            // Two independent resets, then alternate on the same history.
            auto previous=capture(low,guide,map,shift,true);
            auto current=capture(high,guide,map,shift,true);
            compare(previous,current,"reset");
            for(const auto* input:{&low,&high}){
                previous=std::move(current);
                current=capture(*input,guide,map,shift,false);
                compare(previous,current,"tracked");
            }
            std::printf("[R55 trough %.5f %s] %zu centers, max box/B/inverse/reach %.7f/%.7f/%.5f/%.5f\n",
                        shift,contrast?"low contrast":"uniform",measure.size(),peaks[0],peaks[1],peaks[2],peaks[3]);
        }
        glDeleteTextures(1,&guide);
    }
    glDeleteTextures(1,&map);

    // Separate constant-row bands for the two orientations, with uniform
    // and low-contrast RGB. Keep the original 518-wide projection scale.
    constexpr int wallX=267,band=(h+3)/4;
    const auto index=[](int scene,int x){
        return (scene*band+band/2)*cols+((scene&1)?cols-1-x:x);
    };
    const auto guide=silhouetteRgb(cols,h,[](int x,int y){
        if((y/band)&1)x=cols-1-x;
        return gray(y/band<2?128:x<260?132:x<wallX?124:128);
    });
    const auto output=cameraMap(cols,h);
    const auto transition=[&](float center,float shift,float boundary){
        const float K=cols*shift;
        const auto sample=[&](float delta){
            std::vector<float> depth(cols*h);
            for(int y=0;y<h;++y)for(int x=0;x<cols;++x){
                const int u=((y/band)&1)?cols-1-x:x;
                depth[y*cols+x]=u<260?.68f:u<wallX?.10f:.10f+delta;
            }
            return capture(depth,guide,output,shift,true);
        };
        const auto a=sample(center-1.e-5f),b=sample(center+1.e-5f);
        for(int scene=0;scene<4;++scene){
            const auto label="R55 trough transition "+std::to_string(center)+" shift "+std::to_string(shift)+
                             " mirror "+std::to_string(scene&1)+" contrast "+std::to_string(scene/2);
            const auto displacement=[&](const Snapshot& s,int x){
                return K*comfortableDisparityOffset(s.camera[index(scene,x)][2]-.5f-conv,shift);
            };
            const float lo=displacement(a,wallX),hi=displacement(b,wallX);
            require(lo<boundary && hi>boundary && hi-lo<=.05f,label+" missed subpixel edge crossing");
            // Half-cell coverage changes the occluding eye's inverse at one
            // center. Whole-cell coverage instead changes the other eye's
            // reach. Check both owners there, and every other sample normally.
            const bool reveal=boundary==1.f;
            const int crossing=reveal?wallX+1:int(wallX-.5f-boundary);
            const int crossingEye=(scene&1)^int(!reveal);
            for(int x=0;x<cols;++x){
                const int i=index(scene,x);
                const float box=std::abs(a.box[i]-b.box[i]);
                const float blue=std::abs(a.camera[i][2]-b.camera[i][2]);
                for(int eye:{0,1}){
                    const float inverse=K*std::abs(a.view[i][eye+1]-b.view[i][eye+1]);
                    const float reach=K*std::abs(a.reach[i][eye]-b.reach[i][eye]);
                    bool inverseOk=inverse<=.05f,reachOk=reach<=.05f;
                    if(x==crossing && eye==crossingEye){
                        if(reveal && !reachOk)
                            reachOk=a.reach[i][eye]==0 &&
                                    std::abs(K*b.reach[i][eye]-(hi-displacement(b,wallX-1)))<=.05f;
                        if(!reveal && !inverseOk)
                            inverseOk=std::abs(K*(a.view[i][eye+1]-conv)-displacement(a,wallX-1))<=.05f &&
                                      std::abs(K*(b.view[i][eye+1]-conv)-hi)<=.05f;
                    }
                    if(!(a.camera[i][3]==2 && b.camera[i][3]==2 && a.view[i][3]==-1 && b.view[i][3]==-1 &&
                         a.reach[i][3]==1 && b.reach[i][3]==1 && box<=.0005f && blue<=.0005f &&
                         inverseOk && reachOk)){
                        std::ostringstream error;
                        error<<label<<" x "<<i%cols<<" eye "<<eye<<" delta box/B/inverse/reach "
                             <<box<<"/"<<blue<<"/"<<inverse<<"/"<<reach;
                        throw std::runtime_error(error.str());
                    }
                }
            }
        }
    };
    transition(.31036f,.023f,.5f);
    transition(.32922f,.03708f,1.f);
    transition(.37632f,.03708f,1.5f);
    // Locate the remaining half/whole-cell crossings at the other strength
    // by bisecting the independent flat-wall transfer at its binary16 midpoint.
    const auto findTransition=[&](float shift,float boundary){
        const float depth=.5f+conv+boundary/(cols*shift);
        const float midpoint=(std::floor(depth*2048.f)+.5f)/2048.f;
        float lo=.22f,hi=.40f;
        for(int i=0;i<20;++i){
            const float m=.5f*(lo+hi);
            if(materialDepth(.10f+m,DisparityPreset::standard(),shift)<midpoint)lo=m;
            else hi=m;
        }
        transition(.5f*(lo+hi),shift,boundary);
    };
    findTransition(.023f,1.f);
    findTransition(.03708f,.5f);

    glDeleteTextures(1,&guide);

    // Use uniform RGB and the same four bands for mirrored profiles
    // with and without the distant trough. Perturb the wall independently
    // of the slope, including both sides of the .009652 rounding case.
    const auto flat=silhouetteRgb(cols,h,[](int,int){return gray(128);});
    struct Gradient {
        float slope,delta=.386905f;
        const char* name="linear";
        float (*curve)(float)=nullptr;
    };
    constexpr Gradient exponential{0,.38715f,"exponential",[](float d){return .37f*(1.f-std::exp(-d/8.f));}};
    constexpr Gradient gradients[]={
        {.0001f},{.00038f},{.007f,.58f},{.009642f},{.009652f},{.009662f},{.010f},
        {.015f},{.020f},{.025f},{.028f},{.029f},{.030f},{.031f},{.032f},{.035f},{.040f},{.050f},
        exponential,
        {0,.386905f,"cosine",[](float d){return .16f*(1.f-std::cos(3.14159265f*std::min(d,4.f)/4.f));}},
        {0,.386905f,"concave",[](float d){float t=std::min(d,8.f);return .08f*t*(1.f-t/16.f);}},
        {0,.386905f,"convex",[](float d){float t=std::min(d,12.f);return .03f*t*t/12.f;}},
        {0,.386905f,"piecewise",[](float d){return .05f*std::min(d,4.f)+.009f*std::max(0.f,d-4.f);}}
    };
    const auto profile=[&](const Gradient& g,float base){
        std::vector<float> depth(cols*h);
        for(int y=0;y<h;++y)for(int x=0;x<cols;++x){
            const int scene=y/band,u=(scene&1)?cols-1-x:x;
            const float d=cols-1-u;
            const float wall=base+(g.curve?g.curve(d):g.slope*std::min(20.f,d));
            depth[y*cols+x]=scene<2 && u<wallX?(u<260?.68f:.10f):std::min(1.f,wall);
        }
        return depth;
    };
    for(float shift:r55Shifts){
        const float K=cols*shift;
        float maxInverse=0,maxLink=0;
        for(const auto& g:gradients){
            const auto border=[&](float perturbation){
                return capture(profile(g,.10f+g.delta+perturbation),flat,output,shift,true);
            };
            const auto lo=border(-1.e-5f),mid=border(0),hi=border(1.e-5f);
            for(int scene=0;scene<4;++scene){
                const auto label="R55 border shift "+std::to_string(shift)+" "+g.name+" slope "+std::to_string(g.slope)+
                                 " mirror "+std::to_string(scene&1)+" trough "+std::to_string(scene<2);
                const int edge=index(scene,cols-1);
                for(const auto* s:{&lo,&mid,&hi}){
                    const auto& p=s->camera[edge];
                    require(p[1]==.5f && p[2]>.5f,label+" missing screen limit");
                }
                const auto physical=[&](const Snapshot& s,int dist){
                    const float b=s.camera[index(scene,cols-1-dist)][2];
                    return 20.f*comfortableDisparityOffset(b-.5f-conv,shift);
                };
                if(g.slope==.00038f){
                    const int inner=index(scene,cols-8);
                    require(lo.camera[inner][2]-lo.camera[edge][2]<=.001f &&
                            hi.camera[inner][2]-hi.camera[edge][2]>.001f,label+" missed B rounding transition");
                }
                if(g.slope==.009652f)
                    require(physical(lo,8)-physical(lo,0)<.78f && physical(hi,8)-physical(hi,0)>=.78f,
                            label+" missed physical range transition");
                for(int dist=1;dist<=12;++dist)
                    maxLink=std::max(maxLink,physical(hi,dist)-physical(hi,dist-1));
                for(int x=cols-32;x<cols;++x)for(int eye:{0,1}){
                    const int i=index(scene,x);
                    const auto where=label+" x "+std::to_string(i%cols)+" eye "+std::to_string(eye);
                    float minD=mid.view[i][eye+1],maxD=minD;
                    for(const auto* s:{&lo,&mid,&hi}){
                        const float d=s->view[i][eye+1];
                        require(s->camera[i][3]==2 && s->view[i][3]==-1 && s->reach[i][3]==1 &&
                                std::isfinite(d) && s->reach[i][eye]==0,
                                where+" invalid map or false reach "+std::to_string(K*s->reach[i][eye]));
                        minD=std::min(minD,d);
                        maxD=std::max(maxD,d);
                    }
                    const float change=K*(maxD-minD);
                    require(change<=.05f,where+" inverse jump "+std::to_string(change));
                    maxInverse=std::max(maxInverse,change);
                }
            }
        }
        require(maxLink>.35f,"R55 sloped border never crossed the strong-link threshold");

        // Keep history through the binary16 transitions at frames 29 and 32.
        Snapshot previous;
        float tracked=0;
        for(int frame=0;frame<=40;++frame){
            auto current=capture(profile(exponential,.4868f+frame*.00025f),flat,output,shift,frame==0);
            for(int scene=0;scene<4;++scene)for(int x=cols-32;x<cols;++x)for(int eye:{0,1}){
                const int i=index(scene,x);
                const float d=current.view[i][1+eye];
                require(std::isfinite(d) && current.reach[i][eye]==0,
                        "R55 tracked exponential false reach frame "+std::to_string(frame));
                if(frame)tracked=std::max(tracked,K*std::abs(d-previous.view[i][1+eye]));
            }
            previous=std::move(current);
        }
        std::printf("[R55 exponential %.5f] 41 tracked frames, zero reach, max inverse change %.6f\n",shift,tracked);
        require(tracked<=.05f,"R55 tracked exponential inverse jump");

        // Include the long screen-limited ramps at Enhanced as well.
        struct Cliff { int width; float bg,fg,standard,enhanced; };
        constexpr Cliff cliffs[]={{3,.10f,.30f,1.274007f,2.466580f},{3,.10f,.51f,2.885422f,4.583807f},
                                  {8,.40f,.60f,3.193743f,5.458364f}};
        for(const auto& c:cliffs){
            const float expected=shift==r55Shifts[0]?c.standard:c.enhanced;
            std::vector<float> depth(cols*h,c.fg);
            for(int y=0;y<h;++y)for(int dist=0;dist<c.width;++dist)
                depth[y*cols+((y/band)&1?dist:cols-1-dist)]=c.bg;
            const auto cliff=capture(depth,flat,output,shift,true);
            for(int mirror:{0,1}){
                float peak=0;
                for(int x=cols-21;x<cols;++x)
                    peak=std::max(peak,K*cliff.reach[index(mirror,x)][1-mirror]);
                std::printf("[R55 border cliff %.5f] %d px %.2f -> %.2f mirror %d reach %.6f texels\n",
                            shift,c.width,c.bg,c.fg,mirror,peak);
                require(std::abs(peak-expected)<=.01f,"R55 border cliff lost or misplaced");
            }
        }
        std::printf("[R55 sloped border %.5f] %zu gradients, max link %.6f, zero reach, "
                    "max inverse change %.6f texels\n",shift,std::size(gradients),maxLink,maxInverse);
    }
    glDeleteTextures(1,&flat);
    glDeleteTextures(1,&output);
    glDeleteTextures(1,&points);
    std::puts("PASS R55 binary16 trough crossings in both eyes and orientations");
}

void testCameraControls(const std::string& header,float shift){
    // Capture undilated confidence, the actual mixing coefficient, the
    // point remap after despiking, and the resulting material.
    // Re-run the production despike pass, since reconstruction reuses bClean.
    auto shader=extractShader(header,"pCameraDepth");
    replaceOnce(shader,"float camOut[];","vec4 camOut[];");
    replaceOnce(shader,"camOut[i]=finiteDepth(guided)?mix(guided,d,a):d;",
                "camOut[i]=vec4(max(sConf[lid+7].x,sConf[lid+7].y),a,d,finiteDepth(guided)?mix(guided,d,a):d);");
    const auto probe=DisparityGpu::compileCompute(shader.c_str(),"R55 camera confidence");
    DisparityGpu gpu,reference;
    require(probe && gpu.init() && gpu.hasImgStore,"R55 camera control programs");
    const auto preset=DisparityPreset::standard();
    constexpr int packed=DisparityGpu::pointBorderWidth;
    constexpr int cols=97,cx=64,stride=49,controls=8,scenes=controls+13,rows=2*scenes*stride;
    const auto points=cameraMap(packed,rows);
    GLuint buffers[4]{};
    glGenBuffers(4,buffers);
    const auto inspect=[&](int cols,int rows,const std::vector<float>& depth,const std::vector<float>& guided){
        const int count=cols*rows;
        // The extra 64 records must survive a partial last workgroup.
        std::vector<SurfacePixel> output(count+64,SurfacePixel{-1,-1,-1,-1});
        const auto bind=[&](int unit,GLuint buffer,GLsizeiptr bytes,const void* data){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
            glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,data,GL_STREAM_DRAW);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,unit,buffer);
        };
        const auto use=[&](GLuint program){
            glUseProgram(program);
            glUniform1i(glGetUniformLocation(program,"uW"),cols);
            glUniform1i(glGetUniformLocation(program,"uH"),rows);
        };
        use(gpu.pDespike);
        bind(0,buffers[3],count*sizeof(float),depth.data());
        bind(1,buffers[0],count*sizeof(float),nullptr);
        glDispatchCompute((cols+7)/8,(rows+7)/8,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        use(probe);
        glUniform1i(glGetUniformLocation(probe,"uWritePointBorder"),1);
        glBindImageTexture(0,points,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glUniform1f(glGetUniformLocation(probe,"uHalfLimit"),std::min(.5f,.068f/shift));
        glUniform1f(glGetUniformLocation(probe,"uDepthScale"),preset.depthScale);
        glUniform1f(glGetUniformLocation(probe,"uSCurveGain"),preset.sCurveGain);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);
        bind(1,buffers[1],count*sizeof(float),guided.data());
        bind(2,buffers[2],output.size()*sizeof(SurfacePixel),output.data());
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,buffers[3]);
        glDispatchCompute((cols+63)/64,rows,1);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        output=readRecords(buffers[2],count+64);
        const auto border=readSurface(points,packed,rows);
        for(int y=0;y<rows;++y)for(int side:{0,1})for(int i=0;i<std::min(16,cols);++i){
            const float actual=border[y*packed+4*side+i/4][i%4];
            const float expected=output[y*cols+(side?cols-1-i:i)][2];
            require(std::abs(actual-expected)<=1.f/4096,"R55 packed point mismatch at width "+std::to_string(cols));
        }
        for(int i=0;i<count+64;++i)for(float v:output[i])
            if(!(i<count ? v>=0 && v<=1 : v==-1))
                throw std::runtime_error("R55 invalid camera confidence or overrun "+
                                         std::to_string(cols)+"x"+std::to_string(rows)+" at "+std::to_string(i));
        checkGl("R55 confidence probe");
        return output;
    };

    // Keep the 14-row turn probes inside each scene even at the end
    // of the feather. Put the central control on a group boundary.
    const char* names[]={"ramp","horizontal","V","L","T","radius-six arc","vertical step","diagonal step"};
    const auto apex=[](int scene){
        const int margin=scene%scenes-controls;
        return margin<0?cx:scene<scenes?margin:cols-1-margin;
    };
    std::vector<float> depth(cols*rows);
    for(int y=0;y<rows;++y)for(int x=0;x<cols;++x){
        const int scene=y/stride;
        const int u=(x-apex(scene))*(scene>=scenes?-1:1),v=y%stride-stride/2;
        float& z=depth[y*cols+x];
        switch(scene%scenes){
            case 0:z=.10f+.58f*std::clamp(u/16.f,0.f,1.f);break;
            case 1:z=v>=0?.68f:.10f;break;
            case 3:z=u>=0 && v>=0?.68f:.10f;break;
            case 4:z=v<0?.40f:u>=0?.68f:.10f;break;
            case 5:z=(u-6)*(u-6)+v*v<=36?.68f:.10f;break;
            case 6:z=u>=0?.68f:.10f;break;
            case 7:z=u>=std::floor(-1.125f*v)?.68f:.10f;break;
            default:z=u>=std::abs(v)?.68f:.10f;break; // Central V and margins 0..12.
        }
    }
    const auto guide=silhouetteRgb(cols,rows,[](int,int){return gray(128);});
    const auto map=cameraMap(cols,rows);
    require(gpu.run(depth.data(),guide,map,cols,rows,shift,16.f/9,nullptr,0,0,true),
            "R55 camera negative controls");
    const auto camera=readSurface(map,cols,rows);
    const auto guided=guidedReference(reference,depth,guide,cols,rows,shift);
    const auto confidence=inspect(cols,rows,depth,guided);
    float maxVetoRise=0,maxFeatherRise=0;
    for(int scene=0;scene<2*scenes;++scene){
        const int i=(scene*stride+stride/2)*cols+apex(scene);
        const int kind=scene%scenes;
        const auto label=(kind<controls?std::string(names[kind]):"V margin "+std::to_string(kind-controls))+
                         (scene>=scenes?" mirrored":"");
        const auto& p=confidence[i];
        const float point=materialDepth(depth[i],preset,shift);
        require(std::abs(guided[i]-point)>.002f && std::abs(guided[i]-p[2])>.002f,
                "R55 vacuous guided control "+label);
        if(kind==6 || kind==7){
            require(p[0]>.99f && p[1]>.99f && std::abs(camera[i][2]-point)<=.0005f,
                    "R55 confidence probe missed positive step "+label);
            if(kind==7){
                // At row -5, extrapolating the raster step ten rows
                // overestimates travel. Dilation can hide a false veto.
                const int j=i-5*cols+(scene>=scenes?-5:5);
                require(confidence[j][0]==1 && confidence[j][1]==1,"R55 lost straight rim "+label);
            }
        }else{
            // A nearby step can leak into the apex through horizontal dilation.
            // The guided depths here lie in [0.5,1), with half-ULP 2^-12.
            const int radius=kind>=controls?2:0;
            for(int dx=-radius;dx<=radius;++dx){
                if(apex(scene)+dx<0 || apex(scene)+dx>=cols)continue;
                const int j=i+dx;
                const auto where=label+" x "+std::to_string(j%cols);
                require(confidence[j][0]==0 && confidence[j][1]==0,"R55 unexpected bypass "+where);
                require(camera[j][3]==2.f && std::abs(camera[j][2]-guided[j])<=1.f/4096 &&
                        std::abs(confidence[j][3]-guided[j])<=1.f/4096,"R55 lost guided material "+where);
            }
            if(kind==2 || kind>=controls){
                // Trace fixed columns through both arms, including the
                // last transition back to full bypass at row nine.
                const int dir=scene>=scenes?-1:1;
                for(int side:{-1,1})for(int dy=1;dy<=9;++dy){
                    const auto where=label+" dy "+std::to_string(side*dy);
                    for(int dx=0;dx<=9;++dx){
                        const int j=i+side*dy*cols+dir*dx;
                        const float rise=camera[j][2]-camera[j-side*cols][2];
                        if(dy<=4){
                            require(confidence[j][0]==0 && confidence[j][1]==0 &&
                                    std::abs(camera[j][2]-guided[j])<=1.f/4096,
                                    "R55 V bypass "+where+" x "+std::to_string(j%cols)+
                                    " confidence "+std::to_string(confidence[j][1]));
                            maxVetoRise=std::max(maxVetoRise,rise);
                        }else maxFeatherRise=std::max(maxFeatherRise,rise);
                        require(camera[j][3]==2 && rise<=(dy<=4?0.f:.011f),
                                "R55 V depth spike "+where+" x "+std::to_string(j%cols)+
                                " rise "+std::to_string(rise));
                    }
                }
            }
        }
    }
    std::printf("[R55 V %.5f] max fixed-column rise at rows 1..4 %.6f, 5..9 %.6f\n",shift,maxVetoRise,maxFeatherRise);
    glDeleteTextures(1,&guide);
    glDeleteTextures(1,&map);

    // A rectangular corner gradually becomes a straight limb. Test both
    // the material at the rim and the complete projected edge in each eye.
    constexpr int x0=259,y0=144;
    const auto flat=silhouetteRgb(w,h,[](int,int){return gray(128);});
    const auto surface=cameraMap(w,h);
    pilivr::StereoProjector projector;
    for(bool mirror:{false,true}){
        const auto at=[&](int x,int y){return y*w+(mirror?w-1-x:x);};
        std::vector<float> corner(w*h,.10f);
        for(int y=y0;y<h;++y)for(int x=x0;x<w;++x)corner[at(x,y)]=.68f;
        const auto view=projectCamera(gpu,projector,corner,flat,flat,surface,points,shift);
        const auto rim=readSurface(surface,w,h);
        const auto baseline=guidedReference(reference,corner,flat,w,h,shift);
        const auto mix=inspect(w,h,corner,baseline);
        const auto inverse=readSurface(view,w,h);
        const int start=at(x0,y0),end=at(x0,y0+12);
        require(mix[start][1]==0 && std::abs(rim[start][2]-baseline[start])<=1.f/4096 &&
                mix[end][1]>.99f && std::abs(rim[end][2]-materialDepth(.68f,preset,shift))<=.0005f,
                "R55 L corner must transition from guided to straight");
        for(int y=y0+1;y<=y0+12;++y){
            const auto label="R55 L corner mirror "+std::to_string(mirror)+" row "+std::to_string(y);
            const int i=at(x0,y);
            const float deltaB=std::abs(rim[i][2]-rim[i-w][2]);
            require(rim[i][3]==2 && std::abs(rim[i][2]-mix[i][3])<=1.f/4096 &&
                    std::abs(mix[i][1]-mix[i-w][1])<=.35f && deltaB<=.05f,
                    label+" abrupt confidence or rim B change "+std::to_string(deltaB));
            for(int eye:{0,1}){
                int switches=0;
                for(int x=x0-10;x<=x0+10;++x){
                    const int j=at(x,y);
                    const float jump=w*shift*std::abs(inverse[j][1+eye]-inverse[j-w][1+eye]);
                    require(inverse[j][3]==-1 && inverse[j-w][3]==-1 && std::isfinite(jump),
                            label+" invalid projected inverse");
                    // Only the occluding edge can change ownership at a
                    // single center. The former 149 -> 150 seam must be
                    // continuous across the entire footprint in both eyes.
                    if(jump>4.5f)++switches;
                    require(jump<=6.f && (y!=150 || jump<=1.2f) && switches<=(eye!=int(mirror)?1:0),
                            label+" eye "+std::to_string(eye)+" x "+std::to_string(j%w)+
                            " inverse jump "+std::to_string(jump));
                }
            }
        }
    }
    glDeleteTextures(1,&flat);
    glDeleteTextures(1,&surface);
    for(int height=1;height<=25;++height)for(int width=1;width<=(height==1?1024:25);++width){
        std::vector<float> small(width*height,.10f);
        for(int y=0;y<height;++y)for(int x=0;x<width;++x)
            if(height==1)small[x]=float((x*13+width)%47)/48.f;
            else if(x>=width/2+(y-height/2))small[y*width+x]=.68f;
        inspect(width,height,small,std::vector<float>(small.size(),.6f));
    }
    glDeleteTextures(1,&points);
    for(int i=0;i<4;++i)glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,0);
    glDeleteBuffers(4,buffers);
    glUseProgram(0);
    glDeleteProgram(probe);
    std::puts("PASS R55 camera confidence, border V and L corners, partial groups, 1..25 dimensions and 1..1024 widths");
}

void checkMaterial(const DisparityGpu& gpu,const std::vector<SurfacePixel>& camera,
                   const std::vector<float>& input,GLuint guide,float shift){
    DisparityGpu reference;
    const auto guided=guidedReference(reference,input,guide,w,h,shift);
    const auto box=readRecords<float>(gpu.bBoxTmp,w*h);
    float maxError=0,maxDrop=0;
    int spikes=0;
    for(int y=64;y<=82;++y)for(int x=276;x<=286;++x){
        const int i=y*w+x;
        const float b=camera[i][2];
        require(camera[i][3]==2.f && std::isfinite(b) && std::isfinite(box[i]),"R55a invalid camera material");
        require(std::abs(box[i]-guided[i])<=.0005f && std::abs(b-guided[i])<=.002f,
                "R55a temple guided depth mismatch at "+std::to_string(x)+","+std::to_string(y));
        maxError=std::max(maxError,std::abs(b-box[i]));
        if(x<286){
            const float drop=b-camera[i+1][2];
            maxDrop=std::max(maxDrop,drop);
            spikes+=drop>.015f;
        }
    }
    float minB=camera[220*w+296][2],maxB=minB;
    for(int x=296;x<=306;++x){
        const float b=camera[220*w+x][2];
        require(std::isfinite(b),"R55 invalid calf depth");
        minB=std::min(minB,b);
        maxB=std::max(maxB,b);
    }
    const float sleeve=camera[112*w+260][2];
    constexpr int thighX[]={257,256,256,255,255,255};
    float minPlateau=camera[185*w+thighX[0]][2],maxPlateau=minPlateau;
    for(int y=185;y<=190;++y){
        const float b=camera[y*w+thighX[y-185]][2];
        require(std::isfinite(b),"R55 invalid thigh depth");
        minPlateau=std::min(minPlateau,b);
        maxPlateau=std::max(maxPlateau,b);
    }
    std::printf("[R55a] B spikes %d, max drop %.6f, max |B-box| %.6f, calf min/range %.6f/%.6f, "
                "sleeve %.6f, thigh min/range %.6f/%.6f\n",
                spikes,maxDrop,maxError,minB,maxB-minB,sleeve,minPlateau,maxPlateau-minPlateau);
    require(spikes==0 && maxError<=.002f,"R55a temple material spike or history drift");
    require(minB>=.80f,"R55 calf rim depth loss");
    require(maxB-minB<=.040f,"R55 artificial calf dome");
    require(std::isfinite(sleeve) && sleeve>=.83f,"R55 sleeve halo");
    require(minPlateau>=.83f,"R55 thigh depth loss");
    require(maxPlateau-minPlateau<=.020f,"R55 alternating thigh plateau");
}

void checkScanlines(const std::vector<SurfacePixel>& camera,const std::vector<SurfacePixel>& views,
                    const std::vector<SurfacePixel>& reach,float shift,bool reduced){
    const float K=w*shift;
    float minStep=1,minReveal=100,minOcclusion=100,maxJump=0;
    for(int eye:{0,1})for(int y=0;y<h;++y)for(int x=1;x<w;++x){
        const int i=y*w+x;
        const float dq=1-(eye?-K:K)*(views[i][eye+1]-views[i-1][eye+1]);
        require(std::isfinite(dq) && dq>=-.02f,"R55b folded or non-finite inverse");
        minStep=std::min(minStep,dq);
    }
    int rows=0,legs=0;
    for(const auto& c:contours){
        require(int(c.links.size())==c.y1-c.y0+1,"R55b incomplete contour fixture");
        float prev=0;
        for(int y=c.y0;y<=c.y1;++y){
            const int eye=c.eye,dir=eye?-1:1;
            const int base=y*w+c.anchor(y,reduced)+eye;
            const auto where=std::string(c.name)+" row "+std::to_string(y);
            // Index from background to foreground, with the cut at +0.5.
            // Project both sides from camera samples three links beyond
            // the shoulder, independently of the view and reach outputs.
            const auto offset=[&](int k){
                const float z=camera[base+dir*k][2];
                require(z>=0 && z<=1,"R55b invalid anchor depth "+where);
                return K*comfortableDisparityOffset(z-.5f-conv,shift);
            };
            const float back=offset(-3),front=offset(4);
            const int center=std::lround(.5f+.5f*(back+front));
            const auto gap=[&](int k){return K*reach[base+dir*k][eye];};
            require(gap(center)>0,"R55b missing projected reveal "+where);
            // Follow only the component containing the predicted midpoint.
            // Both ends must terminate, with no holes or detached samples.
            int first=center,last=center;
            while(first>back-3 && gap(first-1)>0)--first;
            while(last<front+3 && gap(last+1)>0)++last;
            require(last-first>=2 && std::abs(first-.5f-back)<=2.5f && std::abs(last-.5f-front)<=2.5f,
                    "R55b misplaced or truncated reveal "+where);
            // Check ten samples on each flank, or the entire clear gap to
            // the next contour. The right eye walks towards decreasing x.
            int lo=first-10,hi=last+10;
            for(const auto& neighbor:c.neighbors)if(neighbor.row==y){
                const int x=(reduced?neighbor.reduced:neighbor.nearest)[shift==r55Shifts[1]];
                if(!x)continue;
                const int k=dir*(x-base%w);
                if(k<0)lo=std::max(lo,k+1);
                else hi=std::min(hi,k-1);
            }
            require(lo<=first-3 && hi>=last+3,"R55b reveal encroaches on neighbor "+where);
            for(int k=lo;k<=hi;++k)if(k<first || k>last)
                require(gap(k)==0,"R55b unbounded or split reveal "+where+" x "+std::to_string(base%w+dir*k));
            const auto visible=[&](int k){return K*(views[base+dir*k][1+eye]-conv);};
            const float exterior=visible(last)-gap(last);
            for(int k=first;k<=last;++k){
                require(gap(k)>gap(k-1) && std::abs(visible(k)-gap(k)-exterior)<=.35f,
                        "R55b incoherent reveal ramp "+where);
            }
            const float peak=gap(last);
            require(peak>=.5f,"R55b missing reveal "+where);
            // The opposite eye's near edge projects to link -front. It must
            // also land on the same foreground material as the reveal end.
            float occlusion=0;
            for(int k=int(std::ceil(-front-2.5f));k<=-front+2.5f;++k){
                const int i=base+dir*k;
                const float near=K*(views[i+dir][2-eye]-conv);
                if(std::abs(near-visible(last))<=.35f && std::abs(k+last-.5f)<=2.5f)
                    occlusion=std::max(occlusion,near-K*(views[i][2-eye]-conv));
            }
            require(occlusion>1.2f,"R55b missing complementary occlusion "+where);
            // At the waist the sleeve and shorts join on 141 and separate
            // on 142. Require both edges there, without equating their widths.
            if(y!=c.y0 && y!=141 && y!=142){
                const float jump=std::abs(peak-prev);
                require(jump<=2.f,"R55b discontinuous reveal "+where+" delta "+std::to_string(jump));
                maxJump=std::max(maxJump,jump);
            }
            prev=peak;
            minReveal=std::min(minReveal,peak);
            minOcclusion=std::min(minOcclusion,occlusion);
            ++rows;
            legs+=y>=185;
        }
    }
    require(rows==424 && legs==324,"R55b missing scanline coverage");
    std::printf("[R55b] %d rows (%d leg), min reveal/occlusion %.3f/%.3f, max jump %.3f, min dq %.5f\n",
                rows,legs,minReveal,minOcclusion,maxJump,minStep);
}

// Only fixed image-space expectations depend on the original two-layer
// geometry. Keep checking every row, including detached or missing contours,
// when a continuous surface places an intact subject elsewhere.
struct RecordedPosition {
    bool survey=false;
    bool displaced=false;
    void expect(bool ok,const std::string& why){
        if(ok)return;
        if(!survey)require(false,why);
        if(!displaced)std::printf("Diagnostic R55 position: %s\n",why.c_str());
        displaced=true;
    }
};

bool checkTemple(const std::vector<uint8_t>& eyes,bool survey=false){
    RecordedPosition position{survey};
    for(int eye:{0,1}){
        int prev=-1,minimum=W,maxJump=0;
        for(int y=294;y<=380;++y){
            auto sum=[&](int x){
                const auto c=wavePixel(eyes,W,eye,x,y);
                return c[0]+c[1]+c[2];
            };
            int first=1250;
            while(first<1340 && sum(first)>=3*50)++first;
            const auto where=" eye "+std::to_string(eye)+" row "+std::to_string(y);
            require(first<1340,"R55c missing temple"+where);
            position.expect(first>=(eye?1273:1283),"R55c temple beyond the recorded extent"+where);
            if(prev>=0)maxJump=std::max(maxJump,std::abs(first-prev));
            minimum=std::min(minimum,first);
            prev=first;
            int dark=first;
            while(dark<1340 && sum(dark)>=3*40)++dark;
            require(dark<1340,"R55c missing dark hair"+where);
            for(int k=1;k<=6;++k)require(sum(dark+k)<=3*75,"R55c detached hair outline"+where);
        }
        std::printf("[R55c] eye %d min firstDark %d, max row step %d px\n",eye,minimum,maxJump);
        require(maxJump<=4,"R55c jagged temple boundary");
    }
    return !position.displaced;
}

float separation(const std::vector<SurfacePixel>& camera,const std::vector<SurfacePixel>& views,float shift){
    auto median=[](std::vector<float>& samples){
        auto mid=samples.begin()+samples.size()/2;
        std::nth_element(samples.begin(),mid,samples.end());
        return *mid;
    };
    std::vector<float> calf;
    auto disparity=[&](int lo,int hi){
        std::vector<float> pixels;
        for(int y=228;y<=244;++y)for(int x=lo;x<=hi;++x){
            const float z=camera[y*w+x][2];
            require(z>=0 && z<=1,"R55e invalid camera depth");
            if(lo==296)calf.push_back(z);
            // Use the physical sample only to locate the corresponding
            // output rays. Measure disparity from the two resolved views.
            const int dx=std::lround(w*shift*comfortableDisparityOffset(z-.5f-conv,shift));
            const float l=views[y*w+x+dx][1]-conv,r=views[y*w+x-dx][2]-conv;
            pixels.push_back(W*shift*(l+r));
        }
        return median(pixels);
    };
    const float near=disparity(296,300),wall=disparity(319,327),z=median(calf);
    std::printf("[R55e] median calf B %.6f, calf/wall disparity %.3f/%.3f, separation %.3f px\n",
                z,near,wall,near-wall);
    require(z>.80f && near>wall,"R55e lost physical calf depth or disparity");
    const float minimum=shift==r55Shifts[0]?28.f:46.f;
    require(near-wall>=minimum,"R55e calf-to-wall separation below "+std::to_string(minimum)+" px");
    return near-wall;
}

// Foreground spans traced on the unprojected RGB, in 2400-wide coordinates
// at camera row centers. Interpolate the end points and the approximate
// foreground disparity (thousandths, relative to convergence) independently
// of the view/reach maps. A sleeve's inner end continues into the shirt.
enum class Region { LeftSleeve, RightSleeve, Shorts, Leg };
struct Span { int row,left,right,offset; };
struct Trace { const char* name; Region kind; std::vector<Span> spans; };
const Trace traces[]={
    {"left sleeve",Region::LeftSleeve,{
        {110,1213,1260,220},{115,1198,1260,210},{119,1190,1260,190},{124,1193,1260,185},
        {127,1200,1260,170},{130,1218,1260,160},{134,1236,1260,185}}},
    {"right sleeve",Region::RightSleeve,{
        {125,1420,1457,205},{130,1420,1456,215},{134,1420,1453,215}}},
    {"shorts",Region::Shorts,{
        {144,1280,1438,235},{150,1274,1454,230},{156,1273,1463,230},{161,1269,1467,225},
        {165,1262,1467,215},{166,1265,1467,205},{167,1265,1467,205},{168,1251,1467,195},
        {170,1243,1467,190}}},
    {"left leg",Region::Leg,{
        {185,1190,1302,185},{190,1179,1289,175},{195,1169,1260,165},{201,1159,1236,160},
        {204,1162,1230,160},{210,1177,1240,165},{215,1187,1253,165},{220,1199,1259,165},
        {225,1206,1261,165},{230,1217,1265,165},{235,1226,1268,170},{240,1235,1278,180},
        {245,1247,1283,190},{250,1252,1294,190},{255,1258,1296,190},{260,1262,1291,190},
        {265,1264,1279,190}}},
    {"right leg",Region::Leg,{
        {185,1372,1441,235},{190,1372,1435,230},{195,1369,1426,215},{200,1368,1422,200},
        {205,1367,1421,195},{210,1369,1419,190},{216,1372,1421,185},{222,1370,1423,180},
        {228,1366,1421,180},{235,1366,1411,195},{242,1367,1406,210},{248,1370,1399,220},
        {252,1368,1392,225},{257,1360,1385,230},{261,1361,1383,230},{265,1362,1382,240}}},
};

// Capture-specific colour evidence. Zero is definite background, one
// definite foreground. Mixed pixels participate in the subpixel boundary
// estimate but cannot on their own establish a detached island.
float foreground(Region kind,int y,const std::array<int,3>& c){
    const auto [r,g,b]=c;
    const float warm=2*r-g-b;
    if(kind==Region::LeftSleeve)return (warm+19)/20; // pale pink against blue-white wall
    if(kind==Region::RightSleeve)return (r-115)/35.f; // exposed edge against dark wall
    if(kind==Region::Shorts)return std::max((68-r)/32.f,(warm-1)/28); // black hem into skin
    // Red contrast falls towards the ankles in the shadow below the baseboard.
    return warm/std::clamp(16.f+.1f*(1200-y),16.f,28.f);
}

constexpr int curvatureRadii[]={2,3,5};
constexpr float curvatureLimit=1.90f;

template<class Check>
void forEachTooth(const std::vector<float>& errors,Check check){
    for(int r:curvatureRadii)for(int i=r;i+r<int(errors.size());++i)
        check(r,i,std::abs(errors[i]-.5f*(errors[i-r]+errors[i+r])));
}

void testCurvatureMutation(){
    // A five-row periodic defect is invisible at exactly radius five.
    constexpr float cycle[]={0,1,2,2,1};
    std::vector<float> errors(30);
    for(size_t i=0;i<errors.size();++i)errors[i]=cycle[i%5];
    float peak[6]{};
    forEachTooth(errors,[&](int r,int,float tooth){peak[r]=std::max(peak[r],tooth);});
    require(peak[5]==0.f && peak[2]>curvatureLimit && peak[3]>curvatureLimit,
            "R55d multi-radius curvature missed five-row sawtooth");
}

bool checkSpans(const std::vector<uint8_t>& eyes,float shift,bool survey=false){
    RecordedPosition position{survey};
    int rows=0;
    float maxStep=0;
    struct BoundaryStats {
        float maxStep=0,maxTooth=0;
        int steps[2][2]{},teeth[6][2][2]{}; // radius, eye, side
    } legs,calf,thigh;
    for(const auto& trace:traces)for(int eye:{0,1}){
        const auto& spans=trace.spans;
        const int begin=std::lround(double(spans.front().row)*H/h);
        const int end=std::lround(double(spans.back().row+1)*H/h);
        const bool rightLeg=std::string(trace.name)=="right leg";
        const bool leftLeg=std::string(trace.name)=="left leg";
        const auto inCalf=[&](float row){return rightLeg && row>=218.f && row<=235.f;};
        const auto inThigh=[&](float row,int side){return leftLeg && side==0 && row>=185.f && row<=194.f;};
        std::vector<float> errors[2];
        float previous[2]{};
        size_t j=1;
        for(int y=begin;y<end;++y){
            const float row=(y+.5f)*h/H-.5f;
            while(j+1<spans.size() && spans[j].row<row)++j;
            const auto a=spans[j-1],b=spans[j];
            const float t=std::clamp((row-a.row)/(b.row-a.row),0.f,1.f);
            auto mix=[&](int u,int v){return u+(v-u)*t;};
            const float dx=(eye?-shift:shift)*W*.001f*mix(a.offset,b.offset);
            const float leftEdge=mix(a.left,b.left)+dx,rightEdge=mix(a.right,b.right)+dx;
            const int left=std::lround(leftEdge),right=std::lround(rightEdge);
            const int mid=(left+right)/2,window=std::min(12,(right-left)/2);
            const auto where=std::string(trace.name)+" eye "+std::to_string(eye)+" row "+std::to_string(y);
            auto coverage=[&](int x){return foreground(trace.kind,y,wavePixel(eyes,W,eye,x,y));};
            require(coverage(mid)>.5f,"R55d missing foreground "+where);
            for(int side:{0,1}){
                const bool outer=side?trace.kind!=Region::LeftSleeve:trace.kind!=Region::RightSleeve;
                const int edge=side?right:left,dir=side?1:-1;
                bool outside=false;
                float error=-window,minExterior=1;
                for(int x=mid;dir*(x-edge)<(outer?18:0);x+=dir){
                    const int d=dir*(x-edge);
                    const float amount=coverage(x);
                    if(d>2)minExterior=std::min(minExterior,amount);
                    if(amount<=0){
                        position.expect(d>=-2,"R55d background incursion "+where+" x "+std::to_string(x));
                        outside=true;
                    }
                    if(outside && amount>=1)
                        throw std::runtime_error("R55d detached foreground "+where+" x "+std::to_string(x));
                    // Integrated coverage minus the traced half-window gives
                    // signed edge displacement. Differencing these errors
                    // subtracts the natural contour slope on slanted limbs.
                    if(d>-window && d<=window)error+=std::clamp(amount,0.f,1.f);
                }
                if(outer)position.expect(minExterior<.75f,"R55d missing exterior "+where);
                // Remove trace rounding for curvature only. Keep the original
                // one-row step measured against the rounded pixel boundaries.
                const float unroundedEdge=side?rightEdge:leftEdge;
                errors[side].push_back(error+float(dir)*(float(edge)-unroundedEdge));
                if(outer && y>begin){
                    const float step=std::abs(error-previous[side]);
                    require(step<=6.f,"R55d jagged boundary "+where+" delta "+std::to_string(step));
                    maxStep=std::max(maxStep,step);
                    const auto checkStep=[&](BoundaryStats& stats,float limit,const char* message){
                        ++stats.steps[eye][side];
                        stats.maxStep=std::max(stats.maxStep,step);
                        require(step<=limit,message+where+" side "+std::to_string(side)+
                                " delta "+std::to_string(step));
                    };
                    if(trace.kind==Region::Leg)checkStep(legs,4.30f,"R55d leg jagged boundary ");
                    if(inCalf(row))checkStep(calf,1.60f,"R55d right calf jagged boundary ");
                    if(inThigh(row,side))checkStep(thigh,1.50f,"R55d left thigh jagged boundary ");
                }
                previous[side]=error;
            }
            ++rows;
        }
        for(int side:{0,1}){
            forEachTooth(errors[side],[&](int r,int i,float tooth){
                const int y=begin+i;
                const float row=(y+.5f)*h/H-.5f;
                if(!inCalf(row) && !inThigh(row,side))return;
                auto& stats=rightLeg?calf:thigh;
                ++stats.teeth[r][eye][side];
                stats.maxTooth=std::max(stats.maxTooth,tooth);
                require(tooth<=curvatureLimit,"R55d sawtooth curvature "+std::string(trace.name)+" eye "+
                        std::to_string(eye)+" side "+std::to_string(side)+" row "+std::to_string(y)+
                        " radius "+std::to_string(r)+" delta "+std::to_string(tooth));
            });
        }
    }
    for(int eye:{0,1}){
        for(int side:{0,1}){
            const auto where=" eye "+std::to_string(eye)+" side "+std::to_string(side);
            require(legs.steps[eye][side]>0,"R55d missing leg steps"+where);
            require(calf.steps[eye][side]>0,"R55d missing right calf steps"+where);
            for(int r:curvatureRadii)
                require(calf.teeth[r][eye][side]>0,"R55d missing right calf radius "+std::to_string(r)+where);
        }
        require(thigh.steps[eye][0]>0,"R55d missing left thigh steps eye "+std::to_string(eye));
        for(int r:curvatureRadii)
            require(thigh.teeth[r][eye][0]>0,"R55d missing left thigh radius "+std::to_string(r)+
                    " eye "+std::to_string(eye));
    }
    std::printf("[R55d] %d rendered spans, max slope-compensated step %.3f px, leg %.3f, "
                "right calf step/tooth %.3f/%.3f, left thigh step/tooth %.3f/%.3f px\n",
                rows,maxStep,legs.maxStep,calf.maxStep,calf.maxTooth,thigh.maxStep,thigh.maxTooth);
    return !position.displaced;
}

bool checkColdReveal(const std::vector<uint8_t>& eyes,float shift,bool survey=false){
    RecordedPosition position{survey};
    // Native, unscaled camera coordinates in the right eye. Follow the
    // brown diagonal at one column per three rows, clear of the doorframe.
    const bool enhanced=shift==r55Shifts[1];
    const auto green=[&](int x,int y){return wavePixel(eyes,sw,1,x,y)[1];};
    int dark=0;
    for(int y=777;y<=813;++y){
        const int center=(enhanced?1018:1014)+int(std::lround((y-800)/3.));
        int minimum=255;
        for(int x=center-2;x<center+4;++x)minimum=std::min(minimum,green(x,y));
        dark+=minimum<55;
    }
    std::printf("[R55 cold %.5f] right-eye diagonal %d/37 dark rows\n",shift,dark);
    position.expect(dark==0,"R55 foreground diagonal outside the leg reveal");
    {
        // The same RGB window includes the outer rim at Standard, which
        // has more natural variation than the Enhanced calf interior.
        double sum=0,squares=0;
        int count=0;
        for(int y=825;y<847;++y)for(int x=1135;x<1147;++x){
            const int g=green(x,y);
            sum+=g;
            squares+=g*g;
            ++count;
        }
        const double mean=sum/count,deviation=std::sqrt(std::max(0.,squares/count-mean*mean));
        std::printf("[R55 cold %.5f] calf green mean %.3f, deviation %.3f, thigh %d, knee %d\n",
                    shift,mean,deviation,green(1011,720),green(990,750));
        position.expect(mean>=77 && deviation<=(enhanced?1.5:4.0),"R55 cold calf dark block");
        position.expect(green(1011,720)>=75 && green(990,750)>=110,"R55 stretched doorframe or blurred knee");
    }
    if(const char* prefix=std::getenv("PILIVR_XRAY_DUMP_PREFIX")){
        const std::string path=std::string(prefix)+(enhanced?"_518_enh.rgba":"_518_std.rgba");
        std::ofstream out(path,std::ios::binary);
        out.write(reinterpret_cast<const char*>(eyes.data()),eyes.size());
        out.close();
        require(out.good(),"R55 failed to write "+path);
    }
    return !position.displaced;
}

} // namespace r55

void cameraBlit(GLuint movie,const std::string& video,const char* shader,int width,int height){
    const auto program=buildProgram(extractShader(video,shader));
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,movie);
    glUniform1i(glGetUniformLocation(program,"src"),0);
    glViewport(0,0,width,height);
    glDrawArrays(GL_TRIANGLES,0,3);
    checkGl(shader);
    glDeleteProgram(program);
}

void testLiveXrayProjection(const std::string& fs,const std::string& video){
    using namespace r55;
    const char* dir=std::getenv("PILIVR_XRAY_DIR");
    require(dir && *dir,"set PILIVR_XRAY_DIR for --live-capture");
    const std::string prefix=std::string(dir)+"/xray_real_";
    std::vector<float> smooth(w*h);
    std::vector<uint8_t> source(sw*sh*4);
    XrayFrame::read(prefix+"smooth.bin",smooth.data(),smooth.size()*sizeof(float));
    XrayFrame::read(prefix+"src.rgba",source.data(),source.size());

    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R55 live surface compute");
    pilivr::StereoProjector projector;
    const auto map=cameraMap(w,h);
    const auto points=cameraMap(DisparityGpu::pointBorderWidth,h);
    const auto movie=createTexture2D(sw,sh,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,source.data());
    const auto nearest=silhouetteRgb(w,h,[&](int x,int y){
        int i=4*(int((y+.5f)*sh/h)*sw+int((x+.5f)*sw/w));
        return std::array<uint8_t,4>{source[i],source[i+1],source[i+2],source[i+3]};
    });
    Target sharp(sw,sh);
    cameraBlit(movie,video,"kSharpenSrc",sw,sh);
    Target linear(w,h);
    cameraBlit(movie,video,"reduce2d",w,h);
    const auto generic=buildProgram(fs),sharpBase=projectedBaseProgram(fs,true);
    const auto fullReveal=revealProgram(fs);
    const auto donorReveal=buildProgram(pilivr::donorRevealShader(fs),pilivr::kSparseRevealVertex);
    for(GLuint guide:{nearest,linear.tex}){
        float standard=0;
        for(float shift:r55Shifts){
            std::printf("[R55 live] %s %s %.5f\n",guide==nearest?"center-nearest":"reduce2d",
                        shift==r55Shifts[0]?"Standard":"Enhanced",shift);
            gpu.resetTemporal();
            const auto view=projectCamera(gpu,projector,smooth,guide,movie,map,points,shift);
            const auto camera=readSurface(map,w,h);
            checkMaterial(gpu,camera,smooth,guide,shift);
            const auto reach=projector.reachTexture(),left=projector.donorTexture(0),right=projector.donorTexture(1);
            require(view && reach && left && right,"R55 live projection and donors");
            const auto views=readSurface(view,w,h);
            checkScanlines(camera,views,readSurface(reach,w,h),shift,guide==linear.tex);
            // Match the cold 518 replay: center-nearest guide, no cache,
            // one 1920x1080 viewport per eye, rows in camera order.
            if(guide==nearest)
                checkColdReveal(drawWaveProjection(generic,sw,sh,movie,view,shift,conv,projector),shift);

            // Hold source-space RCAS fixed across all three paths. Inline
            // RCAS after fractional resampling is not the camera prepass.
            auto draw=[&](StereoPrograms programs,bool indirect=false){
                return renderStereo(programs,W,H,2,movie,view,shift,conv,0,0,false,0,reach,1.f,0,0,1.f,0,
                                    left,right,indirect?&projector:nullptr,sharp.tex);
            };
            const auto reference=draw(generic);
            const auto split=draw({sharpBase,fullReveal});
            const auto eyes=draw({sharpBase,donorReveal},true);
            checkTemple(eyes);
            int maxByte=0;
            for(size_t i=0;i<reference.size();++i){
                const auto range=std::minmax({reference[i],split[i],eyes[i]});
                maxByte=std::max(maxByte,range.second-range.first);
            }
            std::printf("[R55d] R18 generic/split/indirect max RGBA difference %d/255\n",maxByte);
            require(maxByte==0,"R55d R18 generic/split/indirect parity");
            checkSpans(eyes,shift);
            const float gap=separation(camera,views,shift);
            if(shift==r55Shifts[0])standard=gap;
            else{
                std::printf("[R55e] Enhanced/Standard %.4fx\n",gap/standard);
                require(gap>1.45f*standard,"R55e Enhanced separation collapsed");
            }
        }
    }
    glDeleteProgram(generic);
    glDeleteProgram(sharpBase);
    glDeleteProgram(fullReveal);
    glDeleteProgram(donorReveal);
    const GLuint textures[]={movie,nearest,map,points};
    glDeleteTextures(4,textures);
    std::puts("PASS R55 live capture");
}

void testWaveTwoRendering(const std::string& fs,const std::string& midFs){
    const auto generic=buildProgram(fs),motion=buildProgram(midFs);
    const auto split=projectedProgram(fs);
    pilivr::StereoProjector projector;
    if(const char* dir=std::getenv("PILIVR_XRAY_DIR")){
        using X=XrayFrame;
        constexpr int w=X::w,h=X::h,outW=2400,outH=1350;
        const std::string prefix=std::string(dir)+"/xray_real_";
        X frame(prefix);
        std::vector<SurfacePixel> geometry(w*h);
        std::vector<uint8_t> palette(w*h*4);
        X::read(prefix+"bggeom.bin",geometry.data(),geometry.size()*sizeof(SurfacePixel));
        X::read(prefix+"bgcol.rgba",palette.data(),palette.size());
        for(auto& g:geometry)if(g[3]>=.95f && g[1]>.001f)g[1]=5.f;
        const GLuint rgb=frame.movie(),depth=frame.depth();
        const GLuint col=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,palette.data());
        const GLuint geom=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,geometry.data());
        const GLuint view=projector.resolve(depth,X::shift,X::conv,0,0,0,1.f,rgb);
        require(view!=0,"R53 captured real projection");
        const auto full=drawWaveProjection(generic,outW,outH,rgb,view,X::shift,X::conv,projector,col,geom);
        const auto fixed=drawWaveProjection(split,outW,outH,rgb,view,X::shift,X::conv,projector,col,geom);
        requireRgbParity(full,fixed,"R53 2400x1350 full-eye R18 parity");
        const auto sparse=drawWaveProjection(split.reveal,outW,outH,rgb,view,X::shift,X::conv,projector,col,geom);
        size_t drawn=0;
        for(size_t i=3;i<sparse.size();i+=4)drawn+=sparse[i]!=0;
        const double discard=100.0*(1.0-4.0*drawn/sparse.size());
        require(discard>90.0,"R53 projected sparse discard <= 90%");
        const auto sample=[&](int eye,int x,int y){
            return wavePixel(full,outW,eye,int((x+.5f)*outW/w),int((y+.5f)*outH/h));
        };
        // Preserve the visible frame, including its fractional cache sample.
        const auto door=sample(0,278,68),exterior=sample(1,310,145);
        std::printf("[R53] Eye0 doorframe (%d,%d,%d), Eye1 exterior (%d,%d,%d), sparse discard %.2f%%\n",
                    door[0],door[1],door[2],exterior[0],exterior[1],exterior[2],discard);
        require(door==std::array<int,3>{17,19,18},
                "R53 captured Eye0 doorframe differs from registered RGB");
        const auto eyeMap=readSurface(view,w,h),reach=readSurface(projector.reachTexture(),w,h);
        const float extDepth=eyeMap[145*w+310][2]-X::conv-reach[145*w+310][1];
        const auto active=revealCounts(projector);
        constexpr int cols=(w+7)/8,rows=(h+7)/8;
        for(int eye:{0,1}){
            std::array<bool,cols*rows> previous{},expected{};
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const int i=y*w+x,tile=(y/8)*cols+x/8;
                const float d=eyeMap[i][eye+1],scale=X::shift*w;
                if(reach[i][eye]>.008f || (y+1<h && std::abs(d-eyeMap[i+w][eye+1])*scale>1.349f))
                    previous[tile]=true;
                if(previous[tile] || (x+1<w && (eye?-scale:scale)*(d-eyeMap[i+1][eye+1])>1.199f))
                    expected[tile]=true;
            }
            const unsigned baseline=std::count(previous.begin(),previous.end(),true);
            require(active[eye]==std::count(expected.begin(),expected.end(),true) && active[eye]>baseline,
                    "captured horizontal ownership tiles missing or excessive");
            std::printf("[Xray] eye %d active tiles %u/%d, horizontal adds %u\n",eye,active[eye],cols*rows,
                        active[eye]-baseline);
        }
        const auto cold=drawWaveProjection(generic,outW,outH,rgb,view,X::shift,X::conv,projector);
        auditXrayProjection(frame,eyeMap,reach,cold,full);
        const auto donor=buildProgram(pilivr::donorRevealShader(fs),pilivr::kSparseRevealVertex);
        const auto indirect=renderStereo({split.base,donor},outW,outH,2,rgb,view,X::shift,X::conv,
                0,0,false,0,projector.reachTexture(),1.f,col,geom,1.f,0,
                projector.donorTexture(0),projector.donorTexture(1),&projector);
        requireRgbParity(full,indirect,"R53 real capture indirect R18 parity");
        glDeleteProgram(donor);
        const auto cacheProbe=cacheWalkProgram(fs);
        const auto held=probeCache(cacheProbe,w,h,rgb,view,col,geom,280,278,68,-.131f,1.f,
                                   projector.reachTexture(),X::conv,X::shift);
        require(held[0]==17 && held[1]==19 && held[2]==19 && held[3]>=254,
                "R53 captured doorframe cache lost full weight at 5 s");
        std::printf("[R53] Eye0 cache (%d,%d,%d) weight %.3f at 5 s, Eye1 exterior disparity %.4f\n",
                    held[0],held[1],held[2],held[3]/255.f,extDepth);
        glDeleteProgram(cacheProbe);
        require(std::abs(extDepth-(-.10f))<=.045f &&
                std::all_of(exterior.begin(),exterior.end(),[](int c){return c>75 && c<135;}),
                "R53 captured Eye1 exterior material identity");
        const GLuint textures[]={rgb,depth,col,geom};
        glDeleteTextures(4,textures);
    }

    {
        constexpr int w=518,h=294,edge=258,cy=147;
        constexpr float shift=.043f;
        const auto hair=[](int x,int y){
            int dy=std::abs(y-cy);
            return dy<18 && x>=edge+dy/5 && x<edge+19-dy/6;
        };
        const auto wall=[](int x,int y){
            return x>=edge+2 && x<edge+7 && std::abs(y-cy)<=15?80:((x/6+y/42)%2?181:209);
        };
        const auto bare=waveRgb(w,h,[&](int x,int y){return waveGray(wall(x,y));});
        const auto rgb=waveRgb(w,h,[&](int x,int y){return waveGray(hair(x,y)?29:wall(x,y));});
        const auto flat=layeredDepth(w,h,[](int,int){return .39f;});
        const auto depth=layeredDepth(w,h,[&](int x,int y){return hair(x,y)?.87f:.39f;});
        const SurfacePixel zero{};
        const auto flow=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&zero);
        pilivr::ProjectedBgCache cache(true);
        pilivr::ProjectedBgInputs input{bare,flat,0,0,w,h,w,h,0};
        for(int i=0;i<4;++i){
            input.pts=i*33333333LL;
            require(cache.update(input),"R53 cold-to-warm hair-sequence seed");
        }
        input.rgb=rgb;input.layeredDepth=depth;
        for(int i=1;i<=20;++i){
            input.pts=100000000LL+i*250000000LL;
            require(cache.update(input),"R53 hair-sequence hold");
        }
        const auto held=readSurface(cache.geomTex(),w,h)[cy*w+edge+4];
        require(held[3]>=.95f && std::abs(held[1]-5.f)<.02f,"R53 hair sequence lost registered background");
        const auto view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
        const auto real=drawWaveProjection(generic,w,h,rgb,view,shift,0,projector,cache.colorTex(),cache.geomTex());
        const auto cold=drawWaveProjection(generic,w,h,rgb,view,shift,0,projector);
        requireRgbParity(real,drawWaveProjection(split,w,h,rgb,view,shift,0,projector,
                                                 cache.colorTex(),cache.geomTex()),"R53 real hair parity");
        require(wavePixel(real,w,0,edge+2,cy)[0]<100 &&
                wavePixel(cold,w,0,edge+2,cy)[0]>120,"R53 hair gap did not restore the warm dark frame");
        const auto generation=cache.gen();
        const auto drawMidpoint=[&](StereoPrograms programs){
            auto out=renderMid(motion,w,h,rgb,rgb,depth,depth,flow,flow,shift,false,0,0,.5f,0.f,
                               &projector,programs,0,0,1.f,0,0,cache.colorTex(),cache.geomTex());
            require(projector.midpoint() && projector.donorTexture(0) && projector.donorTexture(1),
                    "R53 midpoint did not build donors from camera color");
            return out;
        };
        const auto mid=drawMidpoint(generic);
        const auto donors=readSurface(projector.donorTexture(0),w,h);
        require(std::any_of(donors.begin(),donors.end(),[](const SurfacePixel& d){return d[2]>.20f;}),
                "R53 midpoint donor map never validated any donor");
        requireRgbParity(mid,drawMidpoint(split),"R53 midpoint hair parity");
        require(wavePixel(mid,w,0,edge+2,cy)[0]<100 && cache.gen()==generation,
                "R53 midpoint lost doorframe or advanced source history");
        const GLuint textures[]={bare,rgb,flat,depth,flow};
        glDeleteTextures(5,textures);
        std::puts("PASS R53 real and midpoint hair sequence, 5 s full-weight restoration and R18 parity");
    }

    {
        using S=WaveCacheScene;
        S scene;
        constexpr int outW=640,outH=240;
        const auto redBar=waveRgb(outW,outH,[](int x,int y){
            const int px=x*S::w/outW,py=y*S::h/outH;
            return S::body(px,py)?std::array<uint8_t,4>{216,40,40,255}:waveGray(S::wall(px));
        });
        scene.in.rgbW=outW;
        scene.in.rgbH=outH;
        const auto wall=waveRgb(outW,outH,[](int x,int){return waveGray(S::wall(x*S::w/outW));});
        for(int f=0;f<4;++f)scene.publish(f*33333333LL,wall,scene.flat);
        scene.publish(133333333LL,redBar,scene.depth);
        constexpr float shift=.052f;
        const GLuint view=projector.resolve(scene.depth,shift,0,0,0,0,1.f,redBar);
        const auto cold=drawWaveProjection(generic,outW,outH,redBar,view,shift,0,projector);
        const auto warm=drawWaveProjection(generic,outW,outH,redBar,view,shift,0,projector,
                                           scene.cache.colorTex(),scene.cache.geomTex());
        require(cold!=warm,"R54 fixture did not actually use the cache");
        const auto disparity=[&](const std::vector<uint8_t>& image){
            std::array<double,2> centers{};
            for(int eye=0;eye<2;++eye){
                double edges=0.0;
                int count=0,prev=0;
                for(int x=outW/4;x<3*outW/4;++x){
                    const auto p=wavePixel(image,outW,eye,x,outH/2);
                    const int chroma=p[0]-p[1];
                    if((chroma>=88)!=(prev>=88)){
                        edges+=x-1.+(88.-prev)/(chroma-prev);
                        ++count;
                    }
                    prev=chroma;
                }
                require(count==2,"R54 could not locate both edges of the foreground bar");
                centers[eye]=edges/2.0;
            }
            return centers[0]-centers[1];
        };
        const double a=disparity(cold),b=disparity(warm);
        std::printf("[R54] foreground disparity cold %.5f px, warm %.5f px\n",a,b);
        require(std::abs(a)>2.0 && std::abs(a-b)<=.01,"R54 warm cache changed foreground disparity");
        const GLuint textures[]={redBar,wall};
        glDeleteTextures(2,textures);
    }
    glDeleteProgram(generic);
    glDeleteProgram(motion);
    deleteProjectedProgram(split);
}

void testSharpenedSource(const std::string& fs,const std::string& sharpenFs){
    // Keep all rays on texel centers so this measures RCAS and reveal decisions
    // without conflating sharpening before vs after bilinear resampling.
    constexpr int w=512,h=32,left=w/4,right=3*w/4,faintY=8,pinkY=16,blockedY=24;
    constexpr float shift=16.f/w,reach=3.f/16.f,bg=.5f-reach;
    constexpr std::array<uint8_t,4> wall{186,189,199,255},front{143,103,127,255};
    const auto movie=waveRgb(w,h,[&](int x,int y){
        if(x==left+3 || x==right-3)return front;
        if(x==left || x==right){
            // Raw contrast is just below .004, RCAS takes it above the gate.
            if(y==faintY)return std::array<uint8_t,4>{177,180,190,255};
            // A 64% foreground mixture passes the raw alpha < .80 test.
            // Its sharpened color would be rejected as solid foreground.
            if(y==pinkY || y==blockedY)return std::array<uint8_t,4>{158,134,153,255};
        }
        return wall;
    });
    std::vector<SurfacePixel> view(w*h),geometry(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        // One held gap per eye. The next ray repeats the same camera texel.
        view[y*w+x]={bg,x>left?1.f/16.f:0.f,x<right?1.f/16.f:0.f,-1.f};
        // Same RGB mixture, with the near plane either beyond the fringe
        // probe or already covering it. Only the former can use raw RCAS.
        const int inset=y==pinkY?2:0;
        geometry[y*w+x]={x==left?reach:0.f,x==right?reach:0.f,x>left+inset && x<right-inset?.72f:bg,1.f};
    }
    const auto map=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,view.data());
    const auto reaches=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,geometry.data());
    const auto generic=buildProgram(fs);
    const auto inlineRcas=projectedProgram(fs);
    const auto sharpBase=projectedBaseProgram(fs,true);
    require(glGetUniformLocation(sharpBase,"sharpMovie")>=0 &&
            glGetUniformLocation(inlineRcas.reveal,"uSharpenedSource")>=0,"missing sharpened source uniforms");
    const auto prepass=buildProgram(sharpenFs);
    Target sharp(w,h);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,movie);
    glUniform1i(glGetUniformLocation(prepass,"src"),0);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    checkGl("camera RCAS prepass");

    const auto draw=[&](StereoPrograms programs,GLuint sharpMovie){
        return renderStereo(programs,w,h,2,movie,map,shift,0,0,0,false,0,reaches,
                            1.f,0,0,1.f,0,0,0,nullptr,sharpMovie);
    };
    const auto base=draw(sharpBase,sharp.tex);
    const auto reference=draw(inlineRcas,0);
    const auto actual=draw({sharpBase,inlineRcas.reveal},sharp.tex);
    requireRgbParity(reference,actual,"R18 camera RCAS vs inline base + reveal");
    requireRgbParity(draw(generic,0),actual,"R18 generic vs sharpened base + reveal");
    for(int eye:{0,1}){
        const int x=eye?right:left;
        const auto faintBase=wavePixel(base,w,eye,x,faintY),pinkBase=wavePixel(base,w,eye,x,pinkY);
        const auto faint=wavePixel(actual,w,eye,x,faintY),pink=wavePixel(actual,w,eye,x,pinkY);
        const auto blocked=wavePixel(actual,w,eye,x,blockedY);
        require(wall[1]-faintBase[1]>=10 && pinkBase[1]<front[1],"RCAS fixture missed fringe thresholds");
        for(int c=0;c<3;++c){
            require(std::abs(faint[c]-wall[c])<=1,"sharpening triggered spurious fringe classification");
            require(std::abs(pink[c]-(.25f*pinkBase[c]+.75f*wall[c]))<=1.f,
                    "sharpening suppressed raw fringe correction");
            require(std::abs(blocked[c]-wall[c])<=1,"foreground leaked through the fringe override");
        }
    }
    const GLuint textures[]={movie,map,reaches};
    glDeleteTextures(3,textures);
    glDeleteProgram(generic);
    glDeleteProgram(prepass);
    glDeleteProgram(sharpBase);
    deleteProjectedProgram(inlineRcas);
    std::puts("PASS raw fringe evidence and R18 camera RCAS vs inline base + reveal <= 1/255");
}

void testMovingHeadMidpoint(StereoPrograms full,StereoPrograms sparse){
    constexpr int w=518,h=294,W=1920,H=1080;
    constexpr float shift=.048f,drawHpX=-.00015f;
    // An exactly representable FP16 step straddles the left-eye thresholds:
    // no tile at the old pose (<1.349), vertical ownership at the new one (>1.35).
    constexpr float step=111.f/2048.f;
    static_assert(step*shift*w<1.349f && step*(shift-drawHpX)*w>1.35f);
    const auto depth=layeredDepth(w,h,[](int,int y){return y<h/2?.5f:.5f+step;});
    const auto movie=waveRgb(w,h,[](int x,int y){
        return waveGray((x/3)%2?(y<h/2?188:68):(y<h/2?106:215));
    });
    // Identical endpoints and a stationary track isolate the head pose.
    const SurfacePixel stationary{0,0,-1.f,0};
    const auto guide=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&stationary);
    pilivr::StereoProjector projector;
    for(float classifyHpX:{drawHpX,0.f}){
        const auto view=projector.resolve(depth,shift,0,depth,guide,.5f,1.f,movie,movie,classifyHpX);
        require(view && projector.midpoint() && projector.resolveDonors(movie),"moving-head midpoint donors");
        const auto active=revealCounts(projector);
        const bool samePose=classifyHpX==drawHpX;
        require(active[0]==(samePose?(w+7)/8:0) && active[1]==0,"moving-head midpoint tile threshold");
        const auto draw=[&](StereoPrograms programs,const pilivr::StereoProjector* tiles){
            return renderStereo(programs,W,H,1,movie,view,shift,0,drawHpX,0,false,0,projector.reachTexture(),
                                1.f,0,0,1.f,0,projector.donorTexture(0),projector.donorTexture(1),tiles);
        };
        const auto reference=draw(full,nullptr),actual=draw(sparse,&projector);
        int different=0,maxError=0;
        for(int y=H/2-8;y<H/2+8;++y)for(int x=0;x<W;++x){
            const int i=4*(y*W+x);
            int error=0;
            for(int c=0;c<3;++c)error=std::max(error,std::abs(int(reference[i+c])-actual[i+c]));
            different+=error>1;
            maxError=std::max(maxError,error);
        }
        std::printf("[Midpoint] classify hpX=%.5f, draw hpX=%.5f, left tiles=%u, >1/255 pixels=%d, max=%d\n",
                    classifyHpX,drawHpX,active[0],different,maxError);
        if(samePose)require(reference==actual,"consistent midpoint pose changed sparse reveal pixels");
        else require(different>0,"stale midpoint pose failed to expose a missed reveal");
    }
    const GLuint textures[]={depth,movie,guide};
    glDeleteTextures(3,textures);
}

void testSparseReveal(const std::string& fs,const std::string& midFs){
    constexpr int w=518,h=294,outW=2400,outH=1350;
    constexpr float shift=.048f,conv=.04f;
    pilivr::StereoProjector projector;
    const auto generic=buildProgram(fs),motion=buildProgram(midFs);
    const auto full=projectedProgram(fs);
    const auto donor=buildProgram(pilivr::donorRevealShader(fs),pilivr::kSparseRevealVertex);
    const StereoPrograms split{full.base,donor};
    require(glGetUniformLocation(donor,"hasDonorMap")<0,"sparse donor pass still links its fallback switch");
    require(glGetUniformLocation(donor,"revealStream")>=0,"sparse donor pass lacks a tile stream");
    testMovingHeadMidpoint(full,split);
    constexpr unsigned tileCount=((w+7)/8)*((h+7)/8);
    const auto body=[](int x,int y){return x>245+y/18 && x<276+y/23 && y>=61 && y<221;};
    const auto foreground=[&](int x,int y){return body(x,y) || (x>320 && x<349 && y>=158 && y<213);};
    const auto movie=waveRgb(w*2,h*2,[&](int x,int y){
        if(foreground(x/2,y/2))return std::array<uint8_t,4>{211,44,65,255};
        return waveGray(85+(x/5+y/13)%100);
    });
    const auto depth=layeredDepth(w,h,[&](int x,int y){return foreground(x,y)?.87f:.34f;});
    const auto draw=[&](StereoPrograms mode,GLuint image,GLuint view,float cw,float ch,float px,float py,bool sparse,
                        int edgeMode=0){
        return renderStereo(mode,outW,outH,2,image,view,shift,conv,px,py,false,0,projector.reachTexture(),
                            cw,0,0,ch,edgeMode,
                            projector.donorTexture(0),projector.donorTexture(1),sparse?&projector:nullptr);
    };
    for(const auto& params:{std::array<float,4>{1.f,1.f,0.f,0.f},{.83f,.81f,.006f,-.009f},
                            {.83f,.81f,-.006f,.009f}}){
        auto [cw,ch,hpX,hpY]=params;
        const auto view=projector.resolve(depth,shift,conv,0,0,0,cw,movie,0,hpX);
        require(view && projector.revealIndirectBuffer(),"sparse real projection");
        const auto active=revealCounts(projector);
        require(std::all_of(active.begin(),active.end(),[](GLuint n){return n>0 && n<tileCount/2;}),
                "reveal tile dispatch failed to cull inactive areas");
        const int edgeMode=hpY>0.f?1:0;
        requireRgbParity(draw(generic,movie,view,cw,ch,hpX,hpY,false,edgeMode),
                         draw(split,movie,view,cw,ch,hpX,hpY,true,edgeMode),"sparse real crop/head parallax parity",0);
    }

    const auto vertical=layeredDepth(w,h,[](int,int y){return y<137?.35f:.85f;});
    const auto stripes=waveRgb(w,h,[](int x,int y){
        return waveGray((x/3+y/7)%2?(y<137?188:68):(y<137?106:215));
    });
    const auto view=projector.resolve(vertical,shift,conv,0,0,0,1.f,stripes);
    require(view && projector.revealIndirectBuffer(),"vertical-only reveal projection");
    const auto reach=readSurface(projector.reachTexture(),w,h);
    require(std::all_of(reach.begin(),reach.end(),[](const SurfacePixel& p){return p[0]==0 && p[1]==0;}),
            "vertical-only fixture produced horizontal reveals");
    const auto vertCounts=revealCounts(projector);
    const unsigned cols=(w+7)/8;
    require(vertCounts==std::array<GLuint,2>{cols,cols},"vertical-only tiles must cover exactly one tile row per eye");
    const auto sparseVertical=draw({0,donor},stripes,view,1.f,1.f,0,.010f,true);
    require(std::any_of(sparseVertical.begin(),sparseVertical.end(),[](uint8_t c){return c!=0;}),
            "vertical-only sparse shader discarded every fragment");
    requireRgbParity(draw(generic,stripes,view,1.f,1.f,0,.010f,false),
                     draw(split,stripes,view,1.f,1.f,0,.010f,true),"sparse vertical ownership parity",0);

    const SurfacePixel zero{};
    const auto flow=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&zero);
    const auto mid=[&](StereoPrograms mode,bool sparse){
        return renderMid(motion,outW,outH,movie,movie,depth,depth,flow,flow,shift,false,0,0,.5f,conv,
                         &projector,mode,0,0,.84f,.005f,.010f,0,0,sparse,.86f,1);
    };
    const auto midpoint=mid(generic,false);
    require(projector.midpoint(),"sparse midpoint fixture did not transport the endpoint maps");
    requireRgbParity(midpoint,mid(split,true),"sparse real-color midpoint parity",0);
    const auto flat=layeredDepth(w,h,[](int,int){return .52f;});
    require(projector.resolve(flat,shift,conv,0,0,0,1.f,stripes)!=0,"sparse zero-draw projection");
    require(revealCounts(projector)==std::array<GLuint,2>{0,0},"indirect commands carried active tiles from an earlier frame");
    std::printf("PASS exact sparse indirect R18 RGBA parity at %dx%d per eye with crop, head parallax, vertical ownership, midpoint and edge fade\n",
                outW,outH);

    const GLuint textures[]={movie,depth,vertical,stripes,flow,flat};
    glDeleteTextures(6,textures);
    glDeleteProgram(generic);
    glDeleteProgram(motion);
    glDeleteProgram(donor);
    deleteProjectedProgram(full);
}

void testEndpointCache(){
    constexpr int w=518,h=294;
    constexpr float shift=.044f,conv=.08f;
    pilivr::StereoProjector cached,uncached;
    GLuint depths[3],movies[3];
    for(int i=0;i<3;++i){
        const auto fg=[i](int x,int y){return std::abs(x-i*3-250-y/18)<12 && std::abs(y-145)<23;};
        depths[i]=layeredDepth(w,h,[&](int x,int y){return fg(x,y)?.89f:.38f;});
        movies[i]=waveRgb(w,h,[&](int x,int y){return waveGray(fg(x,y)?45:109+(x*3+y)%90);});
    }
    const SurfacePixel stationary{0,0,-1.f,0};
    const auto guide=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&stationary);
    const auto check=[&](int a,int b,float phase,uint64_t verA,uint64_t verB,GLuint rgbA,
                         uint64_t expectedBuilds,float hpX=.004f,GLuint pointA=0,GLuint pointB=0){
        const auto resolve=[&](pilivr::StereoProjector& projector,uint64_t av,uint64_t bv){
            const GLuint view=projector.resolve(depths[a],shift,conv,b>=0?depths[b]:0,guide,phase,.86f,
                                                rgbA,b>=0?movies[b]:0,hpX,av,bv,pointA,pointB);
            require(view,"endpoint cache projection failed");
            if(projector.midpoint())require(projector.resolveDonors(movies[a]),"endpoint cache midpoint donors");
            return view;
        };
        const auto ref=resolve(uncached,0,0),actual=resolve(cached,verA,verB);
        require(cached.endpointBuildCount()==expectedBuilds,"projection did not reuse/invalidate the expected endpoint");
        const auto identical=[&](GLuint expected,GLuint output,const char* label){
            require(expected && output,label);
            const auto lhs=readSurface(expected,w,h),rhs=readSurface(output,w,h);
            require(std::memcmp(lhs.data(),rhs.data(),lhs.size()*sizeof(lhs[0]))==0,label);
        };
        identical(ref,actual,"cached view parity");
        identical(uncached.reachTexture(),cached.reachTexture(),"cached reach parity");
        for(int eye:{0,1})identical(uncached.donorTexture(eye),cached.donorTexture(eye),"cached donor parity");
    };
    check(0,-1,0,1,0,movies[0],1);
    check(0,1,.5f,1,2,movies[0],2);
    check(0,1,.3f,1,2,movies[0],2);
    check(1,-1,0,2,0,movies[1],2);
    check(1,2,.5f,2,3,movies[1],3);
    check(2,-1,0,3,0,movies[2],3);
    check(2,-1,0,3,0,movies[2],4,-.004f); // optics key
    check(2,-1,0,3,0,movies[1],5,-.004f); // color texture key

    std::vector<SurfacePixel> overwritten(w*h,SurfacePixel{.60f,.54f,.54f,2.f});
    glBindTexture(GL_TEXTURE_2D,depths[2]);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_FLOAT,overwritten.data());
    check(2,-1,0,4,0,movies[1],6,-.004f); // in-place write
    check(2,-1,0,0,0,movies[1],7,-.004f); // version zero always resolves
    check(2,-1,0,0,0,movies[1],8,-.004f);
    // Identical depth names and versions, different point evidence. The
    // endpoint at phase one must reuse B even when A's points have changed.
    constexpr int packed=DisparityGpu::pointBorderWidth;
    const std::vector<SurfacePixel> flat(packed*h,SurfacePixel{.6f,.6f,.6f,.6f});
    const auto a=createTexture2D(packed,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,flat.data());
    const auto b=createTexture2D(packed,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,flat.data());
    check(0,1,.5f,5,6,movies[0],10,.004f,a,b);
    check(0,1,1.f,5,6,movies[0],10,.004f,0,b);
    check(0,1,.5f,5,6,movies[0],11,.004f,b,b);
    check(0,1,.5f,5,6,movies[0],12,.004f,b,a);
    glDeleteTextures(1,&a);
    glDeleteTextures(1,&b);
    std::puts("PASS endpoint reuse A to A/B to B to B/C to C, key invalidation and bit-identical view/reach/donors");
    glDeleteTextures(3,depths);
    glDeleteTextures(3,movies);
    glDeleteTextures(1,&guide);
}

// Reuse the same depth, version and RGB for both endpoints. Only the
// point maps distinguish A (flat wall) from B (three-column step).
void testEndpointEvidence(){
    constexpr int w=r55::w,h=39;
    constexpr float shift=r55Shifts[0];
    DisparityGpu gpu;
    pilivr::StereoProjector projector;
    const auto rgb=silhouetteRgb(w,h,[](int,int){return gray(128);});
    const auto map=cameraMap(w,h),a=cameraMap(DisparityGpu::pointBorderWidth,h);
    const auto b=cameraMap(DisparityGpu::pointBorderWidth,h);
    const SurfacePixel stationary{0,0,-1.f,0};
    const auto guide=createTexture2D(1,1,GL_RGBA16F,GL_RGBA,GL_FLOAT,&stationary);
    std::vector<float> input(w*h,.30f);
    r55::projectCamera(gpu,projector,input,rgb,rgb,map,a,shift);
    for(int y=0;y<h;++y)for(int x=0;x<3;++x)input[y*w+x]=input[y*w+w-1-x]=.10f;
    r55::projectCamera(gpu,projector,input,rgb,rgb,map,b,shift);
    auto check=[&](float phase,GLuint first,GLuint second,float weight){
        require(projector.resolve(map,shift,r55::conv,map,guide,phase,1.f,rgb,rgb,0,20,20,first,second),
                "R56 endpoint resolve");
        const auto reach=readSurface(projector.reachTexture(),w,h);
        for(int eye:{0,1}){
            float peak=0;
            for(int x=0;x<20;++x){
                const float r=reach[h/2*w+(eye?w-1-x:x)][eye];
                require(std::isfinite(r) && r>=0,"R56 invalid endpoint reach");
                peak=std::max(peak,w*shift*r);
            }
            require(std::abs(peak-weight*1.274007f)<.01f,"R56 wrong endpoint point evidence");
        }
    };
    check(1,a,b,1);
    check(0,a,b,0);
    const auto builds=projector.endpointBuildCount();
    for(float phase:{.25f,.5f,.75f,1.f,0.f}){
        check(phase,a,b,phase);
        check(1.f-phase,b,a,phase);
    }
    require(projector.endpointBuildCount()==builds,"R56 lost endpoint reuse on reversal");
    for(auto tex:{rgb,map,a,b,guide})glDeleteTextures(1,&tex);
    std::puts("PASS R56 distinct point maps, reversed phases and endpoint reuse");
}

// Drive the same packed boundary through history. One half of the row
// has a step, the other a smooth transition, then swap eye directions.
void testTrackedBorder(){
    constexpr int w=r55::w,h=33;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R56 tracked init");
    pilivr::StereoProjector projector;
    const auto map=cameraMap(w,h),points=cameraMap(DisparityGpu::pointBorderWidth,h);
    const auto flat=silhouetteRgb(w,h,[](int,int){return gray(128);});
    std::vector<float> depth(w*h);
    for(float shift:r55Shifts){
        float minStep=100.f,maxFalse=0,maxChange=0;
        for(int mirror:{0,1}){
            gpu.resetTemporal();
            std::vector<SurfacePixel> prev;
            for(int frame=0;frame<=40;++frame){
                for(int x=0;x<w;++x){
                    const int d=std::min(x,w-1-x);
                    const float t=std::clamp((d-2.5f)/2.8f+.5f,0.f,1.f);
                    const float cliff=d<3?.10f:d==3?.51f:.54110f+frame*.00025f;
                    const float ramp=.486905f+(frame-20)*.00025f+.06514f*(1.f-std::cos(3.14159265f*t));
                    depth[x]=(x<w/2)==(mirror==0)?cliff:ramp;
                }
                for(int y=1;y<h;++y)std::copy_n(depth.data(),w,depth.data()+w*y);
                pilivr::TemporalFrameParams t;
                t.enabled=true;
                t.reset=frame==0;
                r55::projectCamera(gpu,projector,depth,flat,flat,map,points,shift,&t);
                require(gpu.surfaceValid && gpu.tempHasHistory,"R56 lost surface history");
                auto now=readSurface(projector.reachTexture(),w,h);
                float peak=0;
                for(int x=0;x<32;++x)for(int eye:{0,1}){
                    const int i=h/2*w+(eye?w-1-x:x);
                    const float r=now[i][eye];
                    require(std::isfinite(r) && r>=0,"R56 tracked invalid reach");
                    if(eye==mirror)peak=std::max(peak,w*shift*r);
                    else maxFalse=std::max(maxFalse,w*shift*r);
                    if(frame)maxChange=std::max(maxChange,w*shift*std::abs(r-prev[i][eye]));
                }
                minStep=std::min(minStep,peak);
                prev=std::move(now);
            }
        }
        std::printf("[R56 history %.5f] 41 frames x 2, min step %.4f, false %.4f, max change %.4f\n",
                    shift,minStep,maxFalse,maxChange);
        require(minStep>=.20f*w*shift && maxFalse==0 && maxChange<=.35f,"R56 unstable tracked border");
    }
    for(auto tex:{flat,map,points})glDeleteTextures(1,&tex);
}

// On the coarser grid a single half-cell can cross a visible mark,
// and a near-rim lookup can project that same mark a second time.
// Pack both mirrors and 12 distances into one frame, at native RGB scale.
void testNativeWall(const std::string& fs,const std::string& video){
    using namespace r55;
    const auto program=buildProgram(fs);
    const auto movie=silhouetteRgb(sw,sh,[](int x,int y){
        if(y>=sh/2)x=sw-1-x;
        const int gap=3+(y%(sh/2))/45;
        return gray(x>=sw/2 || x==sw/2-gap?30:190);
    });
    Target sharp(sw,sh);
    cameraBlit(movie,video,"kSharpenSrc",sw,sh);
    DisparityGpu gpu;
    pilivr::StereoProjector projector;
    for(int cols:{448,518}){
        const int rows=cols==448?252:294;
        Target linear(cols,rows);
        cameraBlit(movie,video,"reduce2d",cols,rows);
        const auto map=cameraMap(cols,rows),points=cameraMap(DisparityGpu::pointBorderWidth,rows);
        std::vector<float> depth(cols*rows);
        for(int y=0;y<rows;++y)for(int x=0;x<cols;++x)
            depth[y*cols+x]=(x<cols/2)==(y<rows/2)?.30f:.81f;
        for(float shift:r55Shifts){
            gpu.resetTemporal();
            require(gpu.run(depth.data(),linear.tex,map,cols,rows,shift,16.f/9,nullptr,0,0,true,
                            DisparityPreset::standard(),0,0,0,points),"R56 wall camera");
            const auto view=projector.resolve(map,shift,conv,0,0,0,1.f,movie,0,0,0,0,points);
            require(view && projector.reachTexture(),"R56 wall projection");
            const auto pixels=renderStereo(program,W,H,2,movie,view,shift,conv,0,0,false,0,
                projector.reachTexture(),1.f,0,0,1.f,0,projector.donorTexture(0),projector.donorTexture(1),
                nullptr,sharp.tex);
            int lightest=0,darkest=255;
            for(int eye:{0,1})for(int gap=3;gap<=14;++gap){
                const int y=int(1.25f*(eye*sh/2+(gap-3)*45+22));
                const int x=int(1.25f*(sw/2-gap+.5f));
                auto g=[&](int u){return wavePixel(pixels,W,eye,eye?W-1-u:u,y)[1];};
                // Allow one pixel of subpixel filtering around the projected mark.
                const int mark=std::min({g(x-1),g(x),g(x+1)});
                int fill=255;
                for(int u=W/2;u<W/2+8;++u)fill=std::min(fill,g(u));
                lightest=std::max(lightest,mark);
                darkest=std::min(darkest,fill);
                if(mark>150 || fill<170)
                    throw std::runtime_error("R56 native wall "+std::to_string(cols)+" eye "+std::to_string(eye)+
                        " shift "+std::to_string(shift)+" gap "+std::to_string(gap)+" mark/fill "+
                        std::to_string(mark)+"/"+std::to_string(fill));
            }
            std::printf("[R56 native %d %.5f] 12 offsets x 2 eyes, mark max %d, fill min %d\n",
                        cols,shift,lightest,darkest);
        }
        for(auto tex:{map,points})glDeleteTextures(1,&tex);
    }
    glDeleteTextures(1,&movie);
    glDeleteProgram(program);
}

// R56 reproduces the original 518 border and cold-frame failures through
// the production camera pass. A stable false reveal is still a failure.
void testBorderAndExterior(const std::string& fs,const std::string& video){
    using namespace r55;
    DisparityGpu gpu;
    require(gpu.init() && gpu.hasImgStore,"R56 camera init");
    pilivr::StereoProjector projector;
    const auto map=cameraMap(w,h),points=cameraMap(DisparityGpu::pointBorderWidth,h);
    const auto flat=silhouetteRgb(w,h,[](int,int){return gray(128);});
    std::vector<float> depth(w*h);
    bool ok=true;
    for(float shift:r55Shifts){
        for(int kind=0;kind<3;++kind){
            const char* name=kind==0?"plateau":kind==1?"cosine":"one-column";
            float minPeak=100.f,maxPeak=0.f,maxDelta=0.f;
            std::vector<SurfacePixel> previous;
            for(float eps:{-1.e-5f,1.e-5f}){
                for(int x=0;x<w;++x){
                    const int d=std::min(x,w-1-x);
                    const float t=std::clamp((d-2.5f)/2.8f+.5f,0.f,1.f);
                    if(kind==0)depth[x]=d<3?.10f:d==3?.51f:.54129f+eps;
                    if(kind==1)depth[x]=.486905f+eps+.06514f*(1.f-std::cos(3.14159265f*t));
                    if(kind==2)depth[x]=d==0?.10f:.51f;
                }
                for(int y=1;y<h;++y)std::copy_n(depth.data(),w,depth.data()+w*y);
                gpu.resetTemporal();
                projectCamera(gpu,projector,depth,flat,flat,map,points,shift);
                auto reach=readSurface(projector.reachTexture(),w,h);
                for(int eye:{0,1}){
                    float peak=0;
                    for(int x=0;x<32;++x){
                        const int i=h/2*w+(eye?w-1-x:x);
                        const float r=reach[i][eye];
                        require(std::isfinite(r) && r>=0.f,"R56 invalid reach");
                        peak=std::max(peak,r*shift*w);
                        if(!previous.empty())maxDelta=std::max(maxDelta,std::abs(r-previous[i][eye])*shift*w);
                    }
                    minPeak=std::min(minPeak,peak);
                    maxPeak=std::max(maxPeak,peak);
                }
                previous=std::move(reach);
            }
            std::printf("[R56 %.5f] %s reach %.4f..%.4f, max change %.4f texels\n",
                        shift,name,minPeak,maxPeak,maxDelta);
            // Require real cliffs at both strengths and no ownership on a
            // continuous surface, independently of the perturbation bound.
            ok &= (kind==1?maxPeak==0.f:minPeak>=.20f*shift*w) && maxDelta<=.35f;
        }
    }
    const GLuint program=buildProgram(fs);
    // Move the boundary one depth cell away, leaving the wall mark
    // fixed. Its visible position must survive on both mirrors.
    for(int eye:{0,1})for(int motion:{0,1}){
        const int edge=w/2+motion;
        for(int i=0;i<w*h;++i)depth[i]=(eye?w-1-i%w:i%w)<edge?.30f:.81f;
        const auto pixel=[&](int x,int y){
            if(eye)x=sw-1-x;
            if(x>=960+4*motion || (x==954 && y>=800 && y<840))return gray(30);
            if(y==528 && x>=952 && x<=955)return gray(70);
            return gray(190);
        };
        const auto movie=silhouetteRgb(sw,sh,pixel);
        const auto guide=silhouetteRgb(w,h,[&](int x,int y){
            return pixel(int((x+.5f)*sw/w),int((y+.5f)*sh/h));
        });
        gpu.resetTemporal();
        const auto view=projectCamera(gpu,projector,depth,guide,movie,map,points,r55Shifts[0]);
        const auto out=drawWaveProjection(program,W,H,movie,view,r55Shifts[0],conv,projector);
        const auto green=[&](int x,int y){return wavePixel(out,W,eye,eye?W-1-x:x,y)[1];};
        int mark=0,held=255,stripe=255;
        for(int y=1005;y<1045;++y){
            mark=std::max(mark,green(1192,y));
            for(int x=1197;x<=1207;++x)held=std::min(held,green(x+5*motion,y));
        }
        for(int x=1196;x<=1208;++x)stripe=std::min(stripe,green(x+5*motion,661));
        std::printf("[R56 wall eye %d motion %d] mark max %d, held min %d, stripe min %d\n",
                    eye,motion,mark,held,stripe);
        glDeleteTextures(1,&movie);
        glDeleteTextures(1,&guide);
        require(mark<=85 && held>=170 && stripe>=170,"R56 visible mark erased or copied into reveal");
    }
    for(auto tex:{map,points,flat})glDeleteTextures(1,&tex);
    glDeleteProgram(program);
    require(ok,"R56 missing cliff, unstable reach or false reveal on a continuous surface");
    testTrackedBorder();
    testEndpointEvidence();
    testNativeWall(fs,video);
}

// Permanent structural invariants guarding against hard-threshold regressions:
//  (1) Perturbation continuity (P1-1 / P1-2): +/-0.002 depth sweep on smooth cosine
//      ramps and border cliffs must not pop discontinuously, and 1-col border cliffs
//      must be detected.
//  (2) Horizontal mirror L/R symmetry (U2): mirror(L(scene)) == R(mirror(scene))
//      under wide-halo 518-like depth.
//  (3) Visible-area 1px high-contrast line zero-erasure (P1-3): farExterior must
//      never erase a visible 1px dark line on a bright wall.
//  (4) Fractional-scale 1-row stripe non-bleed (P1-4) + 448/518 dual dynamic-range
//      isoluminant wide-halo tolerance (U1/U4).
void testStructuralInvariants(const std::string& fs){
    const auto prog=projectedProgram(fs);
    pilivr::StereoProjector projector;
    constexpr float shift=.040f;

    // --- Invariant 1a: Smooth cosine ramp perturbation continuity (P1-2) ---
    {
        constexpr int w=128,h=32;
        const auto rgb=silhouetteRgb(w,h,[](int x,int){
            return x<64?gray(185):std::array<uint8_t,3>{60,90,140};
        });
        float prevReveal=-1.f,maxJump=0.f;
        for(int step=0;step<16;++step){
            const float delta=(step-8)*.0015f;
            const auto depth=layeredDepth(w,h,[&](int x,int){
                const float t=std::clamp((float(x)-56.f)/16.f,0.f,1.f);
                const float c=.5f-.5f*std::cos(3.14159265f*t);
                return std::clamp(.52f+(.20f+delta)*c,.50f,.98f);
            });
            const GLuint view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
            require(view!=0,"INV-1a cosine ramp projection");
            const auto reach=readSurface(projector.reachTexture(),w,h);
            float rowReveal=0.f;
            const float scale=shift*float(w);
            for(int x=0;x<w;++x)rowReveal+=reach[(h/2)*w+x][0]*scale;
            if(prevReveal>=0.f)maxJump=std::max(maxJump,std::abs(rowReveal-prevReveal));
            prevReveal=rowReveal;
            glDeleteTextures(1,&depth);
        }
        glDeleteTextures(1,&rgb);
        std::printf("INFO INV-1a cosine ramp maxRevealJump=%.4f texels\n",maxJump);
        require(maxJump<=.35f,"INV-1a cosine ramp popped discontinuously under +/-0.0015 perturbation");
    }

    // --- Invariant 1b: 1-column border cliff detection & continuity (P1-1) ---
    {
        constexpr int w=128,h=32;
        const float scale=shift*float(w);
        const auto rgb=silhouetteRgb(w,h,[](int x,int){
            return x==0?gray(190):std::array<uint8_t,3>{50,70,120};
        });
        float prevReveal=-1.f,maxJump=0.f,oneColReveal=0.f;
        for(int step=0;step<12;++step){
            const float fg=.64f+step*.004f;
            const auto depth=layeredDepth(w,h,[&](int x,int){
                return x==0?.50f:fg;
            });
            const GLuint view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
            require(view!=0,"INV-1b border cliff projection");
            const auto reach=readSurface(projector.reachTexture(),w,h);
            float r=0.f;
            for(int x=0;x<16;++x)r=std::max(r,reach[(h/2)*w+x][0]*scale);
            if(prevReveal>=0.f)maxJump=std::max(maxJump,std::abs(r-prevReveal));
            prevReveal=r;
            if(step==11)oneColReveal=r;
            glDeleteTextures(1,&depth);
        }
        glDeleteTextures(1,&rgb);
        std::printf("INFO INV-1b 1-col border cliff reveal=%.4f maxJump=%.4f texels\n",oneColReveal,maxJump);
        require(oneColReveal>=.40f,"INV-1b 1-column border cliff missed reveal");
        require(maxJump<=.35f,"INV-1b border cliff popped discontinuously");
    }

    // --- Invariant 2: Horizontal mirror L/R symmetry under wide-halo 518 depth (U2) ---
    {
        constexpr int w=128,h=32,W=256,H=64;
        auto makeScene=[&](bool mirrored){
            auto depthFn=[&](int x,int){
                const int mx=mirrored?(w-1-x):x;
                // Wide 5-texel halo on 518-like 0.50->0.96 jump
                float d=.50f;
                if(mx>=40 && mx<=80){
                    const float eL=std::clamp((float(mx)-37.f)/5.f,0.f,1.f);
                    const float eR=std::clamp((83.f-float(mx))/5.f,0.f,1.f);
                    d=.50f+.46f*std::min(eL,eR);
                }
                return d;
            };
            auto rgbFn=[&](int x,int){
                const int mx=mirrored?(W-1-x):x;
                if(mx>=80 && mx<=160)return std::array<uint8_t,3>{35,38,42};
                if(mx>160 && mx<184)return std::array<uint8_t,3>{175,182,190};
                return std::array<uint8_t,3>{215,212,208};
            };
            return std::pair<GLuint,GLuint>{layeredDepth(w,h,depthFn),silhouetteRgb(W,H,rgbFn)};
        };
        const auto [dA,rA]=makeScene(false);
        const auto [dB,rB]=makeScene(true);
        const GLuint vA=projector.resolve(dA,shift,0,0,0,0,1.f,rA);
        const auto outA=renderStereo(prog,W,H,2,rA,vA,shift,0,0,0,false,0,projector.reachTexture(),1.f,0,0,.94f,0);
        const GLuint vB=projector.resolve(dB,shift,0,0,0,0,1.f,rB);
        const auto outB=renderStereo(prog,W,H,2,rB,vB,shift,0,0,0,false,0,projector.reachTexture(),1.f,0,0,.94f,0);
        double sumDiff=0.0;
        int count=0,maxDiff=0;
        for(int x=16;x<W-16;++x){
            const auto pL=wavePixel(outA,W,0,x,H/2);
            const auto pR=wavePixel(outB,W,1,W-1-x,H/2);
            for(int c=0;c<3;++c){
                const int diff=std::abs(int(pL[c])-int(pR[c]));
                sumDiff+=diff;
                maxDiff=std::max(maxDiff,diff);
                ++count;
            }
        }
        const double meanDiff=sumDiff/std::max(1,count);
        const GLuint texs[]={dA,rA,dB,rB};
        glDeleteTextures(4,texs);
        std::printf("INFO INV-2 mirror L/R symmetry meanDiff=%.2f/255 maxDiff=%d/255\n",meanDiff,maxDiff);
        require(meanDiff<=3.0,"INV-2 horizontal mirror L/R asymmetry exceeded threshold");
    }

    // --- Invariant 3: Visible-area 1px high-contrast line zero-erasure (P1-3) ---
    {
        constexpr int w=128,h=32,W=256,H=64;
        const auto depth=layeredDepth(w,h,[](int x,int){
            return x>=64?.82f:.52f;
        });
        // Place a real 1px dark line (RGB=39) on bright visible wall (RGB=190) right
        // adjacent to the reveal boundary (in the visible zone where eyeReach <= 0.008).
        const int lineX=112;
        const auto rgb=silhouetteRgb(W,H,[&](int x,int){
            if(x>=128)return std::array<uint8_t,3>{35,38,40};
            if(x==lineX)return gray(39);
            return gray(190);
        });
        const GLuint view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
        require(view!=0,"INV-3 visible line projection");
        const auto out=renderStereo(prog,W,H,2,rgb,view,shift,0,0,0,false,0,projector.reachTexture(),1.f,0,0,.94f,0);
        // Find the darkest pixel near lineX in Left eye (eye 0); the 1px line must stay dark!
        int minLuma=255;
        for(int x=lineX-8;x<=lineX+8;++x){
            const auto p=wavePixel(out,W,0,x,H/2);
            minLuma=std::min(minLuma,int(p[0]));
        }
        glDeleteTextures(1,&depth);
        glDeleteTextures(1,&rgb);
        std::printf("INFO INV-3 visible 1px dark line minLuma=%d (expected <=85, bg=190)\n",minLuma);
        require(minLuma<=85,"INV-3 visible 1px dark wall line was erased by farExterior");
    }

    // --- Invariant 4: Fractional-scale 1-row stripe non-bleed (P1-4) + 518 isoluminant wide-halo ---
    {
        constexpr int w=128,h=32,W=256,H=80; // 1.25x fractional vertical ratio (H/h = 2.5, stripe=1 row)
        const auto depth=layeredDepth(w,h,[](int x,int){
            return x>=64?.84f:.52f;
        });
        const int stripeY=H/2;
        const auto rgb=silhouetteRgb(W,H,[&](int x,int y){
            if(x>=128)return std::array<uint8_t,3>{45,50,60};
            if(y==stripeY)return std::array<uint8_t,3>{55,55,55};
            return gray(190);
        });
        const GLuint view=projector.resolve(depth,shift,0,0,0,0,1.f,rgb);
        require(view!=0,"INV-4 fractional stripe projection");
        const auto out=renderStereo(prog,W,H,2,rgb,view,shift,0,0,0,false,0,projector.reachTexture(),1.f,0,0,.94f,0);
        int bledPixels=0;
        for(int dy:{-2,-1,1,2}){
            for(int x=104;x<126;++x){
                const auto p=wavePixel(out,W,0,x,stripeY+dy);
                if(p[0]<165)++bledPixels;
            }
        }
        glDeleteTextures(1,&depth);
        glDeleteTextures(1,&rgb);
        std::printf("INFO INV-4 fractional-scale 1-row stripe bleed count=%d\n",bledPixels);
        require(bledPixels<=4,"INV-4 1-row stripe bled vertically into neighboring reveal rows");
    }

    // INV-5: Background cache sub-pixel coverage continuity.
    // Sweeping a bilinear footprint across a 2-valid-corner boundary must ramp
    // tempW continuously from 0 (coverage<=0.25) to 1 (coverage>=0.50) with no
    // binary 0->1 pop.
    {
        std::string probe=fs;
        probe.replace(probe.rfind("void main(){"),std::string::npos,R"glsl(
uniform vec2 filterWant,filterExt;
void main(){
    vec3 rgb;
    float w;
    bool ok=sampleBgCache(bgCacheCol,bgCacheGeom,filterWant+uv*1e-7,filterExt,
                          -0.16,sourceRect,rgb,w);
    color=ok?vec4(rgb,w):vec4(0.0,0.0,0.0,0.0);
}
)glsl");
        const GLuint cacheProg=buildProgram(probe);
        SurfacePixel geom[16]{};
        uint8_t pixels[64]{};
        auto setValid=[&](int x,int y,int trust){
            const int idx=4*y+x;
            geom[idx]={.34f,0.f,0.f,1.f};
            pixels[4*idx+0]=186; pixels[4*idx+1]=189; pixels[4*idx+2]=199;
            pixels[4*idx+3]=uint8_t(trust);
        };
        setValid(0,0,255);
        setValid(2,1,0);
        setValid(2,2,0);
        const GLuint col=createTexture2D(4,4,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
        const GLuint geo=createTexture2D(4,4,GL_RGBA16F,GL_RGBA,GL_FLOAT,geom);
        float prevW=0.f,maxStep=0.f,wLow=0.f,wHigh=0.f;
        for(int step=0;step<=16;++step){
            const float x=0.375f+0.25f*(float(step)/16.f);
            glUseProgram(cacheProg);
            glUniform2f(glGetUniformLocation(cacheProg,"filterWant"),x,0.5f);
            glUniform2f(glGetUniformLocation(cacheProg,"filterExt"),0.125f,0.125f);
            const auto out=renderStereo(cacheProg,1,1,1,col,geo,.05f,0,0,0,false,0,0,1,col,geo);
            const float wVal=float(out[3])/255.f;
            if(step==0)wLow=wVal;
            if(step==16)wHigh=wVal;
            if(step>0){
                require(wVal+0.02f>=prevW,"INV-5 bgCache weight regressed during monotone coverage sweep");
                maxStep=std::max(maxStep,std::fabs(wVal-prevW));
            }
            prevW=wVal;
        }
        glDeleteTextures(1,&col);
        glDeleteTextures(1,&geo);
        glDeleteProgram(cacheProg);
        std::printf("INFO INV-5 bgCache coverage sweep wLow=%.3f wHigh=%.3f maxStep=%.3f\n",wLow,wHigh,maxStep);
        require(wLow<=0.01f && wHigh>=0.99f,"INV-5 bgCache endpoints out of range");
        require(maxStep<=0.35f,"INV-5 bgCache coverage boundary had a hard-cut jump");
    }

    // INV-6: Spatial donor confidence continuity across exterior-agreement boundary.
    // Varying exterior wall luminance smoothly across err2(original-ext) must ramp
    // donor confidence continuously without a binary step pop at extMatch==0.25.
    {
        constexpr int W=128,H=64;
        const float shift=0.05f;
        const int occX=56,occTop=26,occBot=38;
        pilivr::StereoProjector donorProj;
        const GLuint depth=layeredDepth(W,H,[&](int x,int y){
            return (x>=occX && x<occX+14 && y>=occTop && y<=occBot)?0.82f:0.34f;
        });
        float prevC=0.f,maxJump=0.f,cLow=1.f,cHigh=0.f;
        // Exterior wall at x<occX has original=190; above/below rows vary ext from 120->190
        // while donor feature at x=occX+2 has luminance 115 (err2(color-original) > 0.04).
        for(int step=0;step<=35;++step){
            const uint8_t extVal=uint8_t(120+step*2);
            const GLuint rgb=waveRgb(W,H,[&](int x,int y){
                if(x>=occX && x<occX+14 && y>=occTop && y<=occBot)return std::array<uint8_t,4>{30,30,30,255};
                if(x<occX && (y<occTop || y>occBot))return std::array<uint8_t,4>{extVal,extVal,extVal,255};
                if(x>=occX && x<occX+14 && (y<occTop || y>occBot))return std::array<uint8_t,4>{115,115,115,255};
                return std::array<uint8_t,4>{190,190,190,255};
            });
            const GLuint view=donorProj.resolve(depth,shift,0,0,0,0,1.f,rgb);
            require(view!=0,"INV-6 donor continuity projection");
            donorProj.resolveDonors(rgb);
            const GLuint donorTex=donorProj.donorTexture(0);
            require(donorTex!=0,"INV-6 donor texture missing");
            std::vector<float> donorData(size_t(W)*size_t(H)*4);
            GLuint fbo=0; glGenFramebuffers(1,&fbo);
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,donorTex,0);
            glReadPixels(0,0,W,H,GL_RGBA,GL_FLOAT,donorData.data());
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            glDeleteFramebuffers(1,&fbo);
            // Sample mid-reveal pixel on the left of the pillar (eye 0 reveal).
            float bestC=0.f;
            for(int x=occX-10;x<occX;++x){
                const float c=donorData[(size_t(32)*size_t(W)+size_t(x))*4+2];
                bestC=std::max(bestC,c);
            }
            if(step==0)cLow=bestC;
            if(step==35)cHigh=bestC;
            if(step>0){
                require(bestC+0.02f>=prevC,"INV-6 donor confidence regressed during monotone sweep");
                maxJump=std::max(maxJump,std::fabs(bestC-prevC));
            }
            prevC=bestC;
            glDeleteTextures(1,&rgb);
        }
        glDeleteTextures(1,&depth);
        std::printf("INFO INV-6 donor confidence sweep cLow=%.3f cHigh=%.3f maxJump=%.3f\n",cLow,cHigh,maxJump);
        require(cLow<=0.05f && cHigh>=0.50f,"INV-6 donor sweep endpoints out of range");
        require(maxJump<=0.25f,"INV-6 donor confidence had a hard-cut jump");
    }

    std::puts("PASS INV-1..INV-6 structural invariants (continuity, mirror symmetry, 1px line, fractional stripe, bgCache, donor)");
}

}  // namespace

#include "CameraLayersTest.h"
#include "StereoRevealCases.h"

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout,nullptr,_IOLBF,0);
        std::string mode;
        std::vector<std::string> candidates;
        for(int i=1;i<argc;++i){
            const std::string arg=argv[i];
            if(arg.rfind("--",0)==0){
                require(mode.empty(),"Specify only one test mode");
                mode=arg;
            }else{
                require(candidates.empty(),"Specify only one shader path");
                candidates.push_back(arg);
            }
        }
        const bool explicitPath=!candidates.empty();
        if(!explicitPath){
            const std::string fileArg = __FILE__;
            const size_t pos = fileArg.rfind("/tests/");
            if (pos != std::string::npos) candidates.push_back(fileArg.substr(0, pos) + "/native/video.h");
            candidates.emplace_back("player/native/video.h");
            candidates.emplace_back("native/video.h");
        }
        std::string videoText,nativeDir;
        for (const auto& p : candidates) {
            videoText = loadFile(p);
            if (!videoText.empty()) {
                nativeDir=p.substr(0,p.find_last_of("/\\")+1);
                break;
            }
        }
        require(!videoText.empty(),explicitPath?"Could not read shader "+candidates.front():
                "Could not locate player/native/video.h");
        initEgl();
        const std::string jbuFs = extractShader(videoText, "stereo2d");
        const std::string midFs = extractShader(videoText, "intermediate");
        if(mode=="--camera-unit"){
            cameraTest::unit();
            return 0;
        }
        if(mode=="--camera-surface"){
            cameraTest::unit();
            cameraTest::captured(videoText,true);
            revealCases::cameraAcceptance(true,true);
            return 0;
        }
        if(mode=="--camera-accept"){
            cameraTest::unit();
            revealCases::cameraAcceptance();
            cameraTest::captured(videoText);
            return 0;
        }
        if(mode=="--camera-hd"){
            revealCases::cameraAcceptance(true);
            return 0;
        }
        if(mode=="--reveal" || mode=="--reveal-accept"){
            revealCases::run(jbuFs,mode=="--reveal-accept");
            return 0;
        }
        if(mode=="--quality"){
            const char* dir=std::getenv("PILIVR_XRAY_DIR");
            require(dir && *dir,"--quality requires PILIVR_XRAY_DIR for the real-frame regression");
            mode.clear(); // full suite, including the real-camera regression
        }
        if(mode=="--live-capture"){
            r55::testCurvatureMutation();
            testLiveXrayProjection(jbuFs,videoText);
            testWaveTwoRendering(jbuFs,midFs);
            return 0;
        }
        if(mode=="--capture"){
            require(std::getenv("PILIVR_XRAY_DIR"),"set PILIVR_XRAY_DIR for capture tests");
            testWaveTwoRendering(jbuFs,midFs);
            return 0;
        }
        if(mode=="--adreno"){
            testSharpenedSource(jbuFs,extractShader(videoText,"kSharpenSrc"));
            testSparseReveal(jbuFs,midFs);
            testEndpointCache();
            return 0;
        }
        if(mode=="--wave2"){
            testWaveTwoExclusion();
            testWaveTwoCache(jbuFs);
            testWaveTwoDonors(jbuFs);
            testWaveTwoRendering(jbuFs,midFs);
            return 0;
        }
        if(mode=="--border"){
            testBorderAndExterior(jbuFs,videoText);
            return 0;
        }
        if(mode=="--invariants"){
            testStructuralInvariants(jbuFs);
            testBorderAndExterior(jbuFs,videoText);
            return 0;
        }
        if(mode=="--wave1"){
            testWaveOne(jbuFs);
            return 0;
        }
        require(mode.empty() || mode=="--surface" || mode=="--fusion" || mode=="--motion" || mode=="--mid",
                "Unknown test mode "+mode);
        testStructuralInvariants(jbuFs);
        testBorderAndExterior(jbuFs,videoText);
        testProjectedOwnership(jbuFs);
        testProjectedReach(jbuFs);
        testIntervalOwnership(jbuFs,midFs);
        testTrackOwnership(midFs);
        testProjectedBgHistory(jbuFs,midFs);
        testLateNormalizationCut(jbuFs);
        testProjectedFillGuards(jbuFs);
        testSharpenedSource(jbuFs,extractShader(videoText,"kSharpenSrc"));
        testBgCacheFilter(jbuFs);
        testSurfaceHistory();
        testConnectedRidges();
        testSilhouetteOwnership(jbuFs);
        const auto interval=extractShader(loadFile(nativeDir+"stereo_projector.h"),"interval");
        reversal::testIntervals(jbuFs,midFs,interval);
        reversal::testRetryThresholds(midFs,interval);
        testMovingCamera(jbuFs,midFs);
        if(mode=="--surface")return 0;
        testProjectedLayers(jbuFs,midFs);
        if(mode=="--fusion")return 0;
        testMotionInput(extractShader(videoText,"luma"));
        testShotBoundary(midFs,extractShader(videoText,"predictionGuide"));
        testMovingLayers(midFs,jbuFs);
        if(mode=="--motion")return 0;
        if(mode=="--mid"){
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
        testWaveOne(jbuFs);
        testWaveTwoExclusion();
        testWaveTwoCache(jbuFs);
        testWaveTwoDonors(jbuFs);
        testWaveTwoRendering(jbuFs,midFs);
        testSparseReveal(jbuFs,midFs);
        testEndpointCache();
        testR55Surface();
        r55::testCurvatureMutation();
        testR55LimbDome();
        r55::testTroughThresholds();
        for(float shift:r55Shifts)r55::testCameraControls(loadFile(nativeDir+"disparity_gpu.h"),shift);
        testR55Projection();
        const auto probe=r55::classificationProbe(loadFile(nativeDir+"stereo_projector.h"));
        r55::testClassifiedRuns(probe);
        r55::testBorderSlope(probe);
        r55::testGuidedCliffs();
        r55::testShiftedTies();
        r55::testUnconfirmedTies();
        r55::testForegroundValleys();
        r55::testAdjacentExtrema(probe);
        glDeleteProgram(probe);
        r55::testEqualGradients();
        r55::testMaterialHistory();
        revealCases::run(jbuFs,false);
        if(std::getenv("PILIVR_XRAY_DIR"))
            testLiveXrayProjection(jbuFs,videoText);
        else std::puts("SKIP real-camera capture: set PILIVR_XRAY_DIR or use --quality");
        std::printf("ALL STEREO JBU TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
