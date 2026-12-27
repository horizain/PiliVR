// Host GLES 3.1 replay for bench/da2_e7.py. Read back pre-render disparity only.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <cstdio>
#define LOGE(...) do {fprintf(stderr,__VA_ARGS__);fprintf(stderr,"\n");}while(0)
#define LOGI(...) ((void)0)
#include "disparity_gpu.h"
static EGLDisplay display;
static EGLContext context;
extern "C" const char* renderer(){
    if(context) return (const char*)glGetString(GL_RENDERER);
    display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if(!eglInitialize(display,nullptr,nullptr)||!eglBindAPI(EGL_OPENGL_ES_API)) return nullptr;
    EGLint options[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT_KHR,EGL_NONE};
    EGLint count=0;
    EGLConfig config;
    if(!eglChooseConfig(display,options,&config,1,&count)||count!=1) return nullptr;
    EGLint params[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};
    context=eglCreateContext(display,config,EGL_NO_CONTEXT,params);
    if(!context||!eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,context)) return nullptr;
    return (const char*)glGetString(GL_RENDERER);
}
extern "C" int playFlow(const float* norm,const uint8_t* rgb,const float* states,float* stereo,int w,int h,int n,int mode,const float* flow) {
    DisparityGpu pipe;
    if(!pipe.init()) return -1;
    GLuint mv[2]{};
    if(flow){
        glGenTextures(2,mv);
        for(auto t:mv){
            glBindTexture(GL_TEXTURE_2D,t);
            glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,120,67);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        }
    }
    GLuint tex[2];
    glGenTextures(2,tex);
    for(int j=0;j<2;++j){
        glBindTexture(GL_TEXTURE_2D,tex[j]);
        glTexStorage2D(GL_TEXTURE_2D,1,j==0?GL_RGBA8:GL_R16F,w,h);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    }
    const int stride=(mode&32)?4:3; // WITH_VOLUME in bench/da2_replay.py
    mode&=~32;
    auto cfg=pilivr::TemporalDepthConfig::forViTW8A8();
    if(mode==1) cfg=pilivr::TemporalDepthConfig::forDa2E7();
    pilivr::TemporalDepthStabilizer stab(w,h,cfg);
    std::vector<float> surface;
    for(int j=0;j<n;j++){
        int at=j*w*h;
        auto rgba=rgb+4*at;
        const float* state=states+stride*j;
        if(state[0]==0.f){
            // The real player stays flat and resets history on a bad map.
            // A zero shift is not a legal compute dispatch.
            std::fill_n(stereo+at,w*h,0.f);
            stab.reset();
            pipe.resetTemporal();
            continue;
        }
        glBindTexture(GL_TEXTURE_2D,tex[0]);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,rgba);
        auto params=stab.estimateParamsRGBA(norm+at,rgba,state[2]>0);
        const auto preset=DisparityPreset::fromInt(0);
        float shift=eyeShift(2,10000)*state[0];
        if(flow && j){
            for(int i=0;i<2;i++){
                glBindTexture(GL_TEXTURE_2D,mv[i]);
                glTexSubImage2D(GL_TEXTURE_2D,0,0,0,120,67,GL_RGBA,GL_FLOAT,flow+((j-1)*2+i)*120*67*4);
            }
        }
        if(!pipe.run(norm+at,tex[0],tex[1],w,h,shift,16.f/9,mode==2 ? nullptr : &params,mv[0],mv[1],false,preset)) return -2;
        if(!pipe.readback(surface,w,h)) return -3;
        if(auto err=glGetError())return int(err);
        for(int i=0;i<w*h;i++)stereo[at+i]=2400.f*2.f*shift*comfortableDisparityOffset(surface[i]-.5f-state[1],shift);
    }
    glDeleteTextures(2,tex);
    if(flow)glDeleteTextures(2,mv);
    return 0;
}

extern "C" int play(const float* norm,const uint8_t* rgb,const float* states,float* stereo,int w,int h,int n,int mode) {
    return playFlow(norm,rgb,states,stereo,w,h,n,mode,nullptr);
}
