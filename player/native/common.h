#pragma once
#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <jni.h>
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <android/surface_texture.h>
#include <android/surface_texture_jni.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,"PiliXR",__VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR,"PiliXR",__VA_ARGS__)
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

inline double millis(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
inline void require(bool ok,const std::string& why) {
    if(!ok) throw std::runtime_error(why);
}
inline void xcheck(XrResult r,const char* what) {
    if (XR_FAILED(r)) throw std::runtime_error(std::string(what)+" failed "+std::to_string(r));
}
#define XR(call) xcheck((call),#call)
inline void glcheck(const char* what) {
    GLenum e=glGetError();
    if(e) throw std::runtime_error(std::string(what)+" GL error "+std::to_string(e));
}
struct Env {
    JavaVM* vm;
    JNIEnv* e=nullptr;
    bool owned=false;
    explicit Env(JavaVM* vm):vm(vm) {
        if(vm->GetEnv(reinterpret_cast<void**>(&e),JNI_VERSION_1_6)!=JNI_OK) {
            require(vm->AttachCurrentThread(&e,nullptr)==JNI_OK,"AttachCurrentThread");
            owned=true;
        }
    }
    ~Env(){ if(owned) vm->DetachCurrentThread(); }
};

struct GLContext {
    EGLDisplay d=EGL_NO_DISPLAY;
    EGLConfig cfg{};
    EGLContext ctx=EGL_NO_CONTEXT;
    EGLSurface surf=EGL_NO_SURFACE;
    bool main=false;
    explicit GLContext(const GLContext* share=nullptr) {
        main=!share;
        if (main) {
            d=eglGetDisplay(EGL_DEFAULT_DISPLAY);
            require(eglInitialize(d,nullptr,nullptr),"eglInitialize");
            const EGLint attr[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT|EGL_WINDOW_BIT,
                EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,
                EGL_BLUE_SIZE,8,EGL_ALPHA_SIZE,8,EGL_DEPTH_SIZE,0,EGL_SAMPLES,0,EGL_NONE};
            EGLint count=0;
            require(eglChooseConfig(d,attr,&cfg,1,&count)&&count,"eglChooseConfig");
        } else {
            d=share->d;
            cfg=share->cfg;
        }
        const EGLint ca[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};
        const EGLint sa[]={EGL_WIDTH,8,EGL_HEIGHT,8,EGL_NONE};
        // Let XR copies run ahead of the next pair's offscreen stereo work.
        // Priority is a driver hint. Keep the default context as a fallback.
        const char* extensions=eglQueryString(d,EGL_EXTENSIONS);
        const bool priorities=extensions && std::strstr(extensions,"EGL_IMG_context_priority");
        if(main && priorities){
            const EGLint xr[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_CONTEXT_PRIORITY_LEVEL_IMG,
                               EGL_CONTEXT_PRIORITY_HIGH_IMG,EGL_NONE};
            ctx=eglCreateContext(d,cfg,EGL_NO_CONTEXT,xr);
            if(!ctx)LOGI("XR context priority unavailable (0x%x)",eglGetError());
        }
        if(!ctx)ctx=eglCreateContext(d,cfg,share?share->ctx:EGL_NO_CONTEXT,ca);
        try{
            surf=eglCreatePbufferSurface(d,cfg,sa);
            require(ctx && surf && eglMakeCurrent(d,surf,surf,ctx),"eglMakeCurrent");
        }catch(...){
            if(d!=EGL_NO_DISPLAY){
                eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
                if(surf){eglDestroySurface(d,surf);surf=EGL_NO_SURFACE;}
                if(ctx){eglDestroyContext(d,ctx);ctx=EGL_NO_CONTEXT;}
                if(main)eglTerminate(d);
            }
            throw;
        }
        LOGI("%s GL %s, %s",main?"XR":"video",glGetString(GL_VERSION),glGetString(GL_RENDERER));
        EGLint actual=0;
        if(priorities && eglQueryContext(d,ctx,EGL_CONTEXT_PRIORITY_LEVEL_IMG,&actual))
            LOGI("GL priority %s=0x%x",main?"XR":"video",actual);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glDisable(GL_SCISSOR_TEST);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
    }
    ~GLContext() {
        if (d!=EGL_NO_DISPLAY) {
            eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
            if(surf) eglDestroySurface(d,surf);
            if(ctx) eglDestroyContext(d,ctx);
            if(main) eglTerminate(d);
        }
    }
};

inline GLuint program(const char* fs,const char* vs=R"glsl(#version 300 es
out highp vec2 uv;
void main(){
    uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
)glsl") {
    struct Build {
        GLuint v=0,f=0,p=0;
        ~Build(){
            if(p)glDeleteProgram(p);
            if(f)glDeleteShader(f);
            if(v)glDeleteShader(v);
        }
    } build;
    auto compile=[](GLuint& sh,GLenum type,const char* src){
        sh=glCreateShader(type);
        if(!sh)throw std::runtime_error("glCreateShader failed");
        glShaderSource(sh,1,&src,nullptr);
        glCompileShader(sh);
        GLint ok=0;
        glGetShaderiv(sh,GL_COMPILE_STATUS,&ok);
        if(!ok){
            char info[2048]{};
            glGetShaderInfoLog(sh,sizeof(info),nullptr,info);
            throw std::runtime_error(info);
        }
    };
    compile(build.v,GL_VERTEX_SHADER,vs);
    compile(build.f,GL_FRAGMENT_SHADER,fs);
    const GLuint p=build.p=glCreateProgram();
    if(!p)throw std::runtime_error("glCreateProgram failed");
    glAttachShader(p,build.v);glAttachShader(p,build.f);glLinkProgram(p);
    GLint ok=0; glGetProgramiv(p,GL_LINK_STATUS,&ok);
    if(!ok){
        char info[2048]{};
        glGetProgramInfoLog(p,sizeof(info),nullptr,info);
        throw std::runtime_error(std::string("GL link error: ")+info);
    }
    build.p=0;
    return p;
}
inline GLuint makeTexture(int w,int h,GLenum fmt=GL_RGBA8,bool external=false) {
    GLuint tex=0;
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1,&tex);
    GLenum target=external?GL_TEXTURE_EXTERNAL_OES:GL_TEXTURE_2D;
    glBindTexture(target,tex);
    glTexParameteri(target,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    glTexParameteri(target,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(target,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(target,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    if(!external) glTexStorage2D(target,1,fmt,w,h);
    try{
        glcheck("texture");
    }catch(...){
        if(tex)glDeleteTextures(1,&tex);
        throw;
    }
    return tex;
}
inline void attach(GLuint fbo,GLuint tex,GLenum target=GL_FRAMEBUFFER) {
    glBindFramebuffer(target,fbo);
    glFramebufferTexture2D(target,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
    require(glCheckFramebufferStatus(target)==GL_FRAMEBUFFER_COMPLETE,"incomplete framebuffer");
}

#include "panel_geometry.h"
#include "motion_pacer.h"
struct Frame {
    GLuint tex=0;
    // Screen-space overlay, protected by exactly the same producer and
    // consumer fences as tex. The depth estimator can reuse its texture.
    struct DepthInset {
        GLuint tex=0;
        int w=0,h=0;
        bool valid=false;
    } inset;
    GLsync fence=nullptr;
    GLsync consumerFence=nullptr;
    int stream=0,mode=0,strength=0,width=0;
    int epoch=0;
    pilivr::MovieFrame kind=pilivr::MovieFrame::Direct;
    int64_t timestamp=0;
    uint64_t id=0;
    Clock::time_point latchedAt{};
};
struct App {
    JavaVM* vm=nullptr;
    jobject activity=nullptr;
    AAssetManager* assets=nullptr;
    jmethodID command=nullptr,focus=nullptr,attachVideo=nullptr,ready=nullptr,stopped=nullptr,failed=nullptr,pointer=nullptr,eyes=nullptr,display=nullptr;
    std::atomic<bool> quit{false},playing{false},preview{false},videoSbs{false},interpolate{false},interpolationAvailable{false};
    std::atomic<int> captionMode{0};
    std::atomic<int> contentPreset{0}; // 0=Standard, 1=Anime
    std::atomic<bool> hudMaskEnabled{false}; // default false -> bit-exact unchanged baseline
    std::atomic<bool> isLiveStream{false};
    std::atomic<uint64_t> subtitleSerial{0},subtitleResetSerial{0};
    std::atomic<bool> danmakuEnabled{false};
    std::atomic<uint64_t> danmakuSerial{0},danmakuResetSerial{0};
    std::atomic<bool> passthrough{false};
    std::string cachePath;
#ifdef PILI_DA2_VARIANT
    std::atomic<int> mode{518};
#else
    std::atomic<int> mode{384};
#endif
    std::atomic<int> center{1}, strength{2}, spaceDepth{100}, stream{0}, epoch{0}, baseline{10000};
    std::atomic<int> presentation{0};
    std::atomic<int> sourceWidth{1920}, sourceHeight{1080};
    std::atomic<bool> decoupledDepth{true};
    std::atomic<bool> curvedScreen{false}, headParallax{true};
    std::atomic<float> headParallaxX{0.f}, headParallaxY{0.f};
    std::atomic<int> convBias{0};
    std::atomic<int> renderWidth{2400};
    std::atomic<int> playbackHz{0};
    std::atomic<int> inspection{0};
    int depthLayout()const{return pilivr::depthLayout(inspection.load(),strength.load());}
    int windowMm=2050,windowWidthMm=2895;
    std::atomic<float> aspect{16.f/9};
    std::atomic<uint64_t> signaled{0},revision{0},produced{0},consumed{0};
    std::atomic<uint64_t> inputStart{0};
    std::atomic<uint64_t> latchedFrames{0},presentedFrames{0},acceptedDepthFrames{0};
    std::atomic<uint64_t> filmTicks{0},heldTicks{0},missingTicks{0};
    std::atomic<int64_t> outputPeriodNs{0};
    std::atomic<float> realFps{0.f}, interpFps{0.f}, trackFps{0.f};
    std::atomic<bool> interpActive{false},orderedSurface{false};
    std::atomic<bool> ecoMotion{false},ecoActive{false};
    std::atomic<bool> normalRate{true};
    std::atomic<int> motionLeadUs{0},motionDelayMs{0};
    std::atomic<bool> xrFocused{false};
    std::atomic<int> edgeMode{1};
    std::atomic<float> fadeStrength{0.16f};
    std::atomic<bool> coverFit{false};
    std::atomic<bool> playlistVisible{false};
    std::atomic<bool> settingsVisible{false};
    std::atomic<bool> dockVisible{true};
    std::atomic<bool> menuActive{false};
    std::atomic<int> videoStereoMode{0};
    std::mutex workMutex,frameMutex,uiMutex;
    std::condition_variable cv;
    std::array<Frame,10> frames{};
    int latest=-1,reading=-1;
    // frameMutex protects the ring, reader pin and teardown handshake.
    std::condition_variable frameCv;
    bool frameRingClosing=false;
    bool frameCopyInFlight=false;
    bool consumerFencePending=false;
    bool xrActive=false;
    std::vector<uint8_t> ui,uiStaging;
    int uiWidth=0;
    Screen screen;
    std::vector<Target> targets,lenses;
    std::vector<uint8_t> playlistUi;
    int playlistUiW=0,playlistUiH=0;
    uint64_t playlistVersion=0;
    std::vector<Target> playlistTargets;
    std::vector<uint8_t> settingsUi;
    int settingsUiW=0,settingsUiH=0;
    uint64_t settingsVersion=0;
    std::vector<Target> settingsTargets;
    float previewNear=0;
    float previewFar = 0;
#if PILI_TEST
    std::string sampleDirectory;
    int sampleStream=0;
    int aimX=-1,aimY=-1,aimClick=0;
#endif
    uint64_t uiVersion=0;
    int panel=HIDDEN;
    App(JNIEnv* env,jobject obj,jobject am){
        env->GetJavaVM(&vm);
        activity=env->NewGlobalRef(obj);
        require(activity!=nullptr,"NewGlobalRef");
        assets=AAssetManager_fromJava(env,am);
        try{
            auto cls=env->GetObjectClass(obj);
            require(cls!=nullptr,"Activity class");
            command=env->GetMethodID(cls,"onCommand","(I)V");
            pointer=env->GetMethodID(cls,"onPointer","(IIII)V");
            eyes=env->GetMethodID(cls,"onEyeSpacing","(I)V");
            display=env->GetMethodID(cls,"onDisplay","(IIII)V");
            focus=env->GetMethodID(cls,"onFocus","(Z)V");
            attachVideo=env->GetMethodID(cls,"attachVideoTexture","(II)Landroid/graphics/SurfaceTexture;");
            ready=env->GetMethodID(cls,"onReady","()V");
            stopped=env->GetMethodID(cls,"onSessionStopped","()V");
            failed=env->GetMethodID(cls,"onFailure","(Ljava/lang/String;)V");
            env->DeleteLocalRef(cls);
            checkJNI(env);
            require(command&&pointer&&eyes&&display&&focus&&attachVideo&&ready&&stopped&&failed,"JNI callbacks");
        }catch(...){
            if(activity){env->DeleteGlobalRef(activity);activity=nullptr;}
            throw;
        }
    }
    void checkJNI(JNIEnv* env){
        if (env->ExceptionCheck()){
            env->ExceptionDescribe(); env->ExceptionClear();
            throw std::runtime_error("Java callback");
        }
    }
    void fail(JNIEnv* env,const char* s){
        const char* text=s?s:"failure";
        LOGE("%s",text);
        if(!env||!activity||!failed)return;
        if(env->ExceptionCheck()){env->ExceptionDescribe();env->ExceptionClear();}
        auto msg=env->NewStringUTF(text);
        if(!msg){if(env->ExceptionCheck()){env->ExceptionDescribe();env->ExceptionClear();}return;}
        env->CallVoidMethod(activity,failed,msg);
        env->DeleteLocalRef(msg);
        if(env->ExceptionCheck()){ env->ExceptionDescribe(); env->ExceptionClear(); }
    }
    void requestStop(){{std::lock_guard lock(workMutex);quit=true;}cv.notify_all();}
    void refresh(){{std::lock_guard lock(workMutex);revision++;}cv.notify_all();}
};
