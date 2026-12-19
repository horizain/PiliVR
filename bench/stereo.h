#pragma once
#include "decoder.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>

// A true two-eye offscreen workload. Frame buffer origin is the first input row
// so that the returned raw data is already top-to-bottom in video coordinates.
struct Stereo {
    EGLDisplay display=EGL_NO_DISPLAY;
    EGLContext context=EGL_NO_CONTEXT;
    EGLSurface surface=EGL_NO_SURFACE;
    GLuint program=0, fbo=0, tex[4]{};
    int w,h;
    static GLuint shader(GLenum type, const char* src) {
        GLuint sh=glCreateShader(type);
        glShaderSource(sh,1,&src,nullptr);
        glCompileShader(sh);
        GLint ok=0;
        glGetShaderiv(sh,GL_COMPILE_STATUS,&ok);
        if (!ok) {
            char msg[1024]{};
            glGetShaderInfoLog(sh,sizeof(msg),nullptr,msg);
            throw std::runtime_error(msg);
        }
        return sh;
    }
    EGLConfig config{};
    Stereo(int w,int h,bool guide,float span,bool recording=false): w(w),h(h) {
        display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
        require(eglInitialize(display,nullptr,nullptr),"eglInitialize failed");
        EGLint attr[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT|(recording ? EGL_WINDOW_BIT:0),
                       EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,
                       recording ? EGL_RECORDABLE_ANDROID:EGL_NONE,EGL_TRUE,EGL_NONE};
        EGLint nconfig=0;
        require(eglChooseConfig(display,attr,&config,1,&nconfig) && nconfig>0,"no ES3 config");
        EGLint ca[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};
        EGLint sa[]={EGL_WIDTH,1,EGL_HEIGHT,1,EGL_NONE};
        context=eglCreateContext(display,config,EGL_NO_CONTEXT,ca);
        surface=eglCreatePbufferSurface(display,config,sa);
        require(eglMakeCurrent(display,surface,surface,context),"offscreen EGL context failed");
        fprintf(stderr,"GLES=%s renderer=%s\n",glGetString(GL_VERSION),glGetString(GL_RENDERER));
        auto vs=shader(GL_VERTEX_SHADER,R"glsl(#version 300 es
out highp vec2 uv;
void main() {
    uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
)glsl");
        std::string fsText=std::string("#version 300 es\n")+
            (guide?"#define GUIDE 1\n":"")+R"glsl(
precision highp float;
in highp vec2 uv;
uniform highp sampler2D luma;
uniform highp sampler2D chroma;
uniform highp sampler2D dep;
uniform float eye;
uniform float span;
out vec4 color;
float depthAt(vec2 p) {
#ifdef GUIDE
    vec2 sz=vec2(textureSize(dep,0));
    vec2 q=p*sz-.5;
    vec2 b=floor(q), f=fract(q);
    float y=texture(luma,p).r;
    vec2 acc=vec2(0.);
    for(int j=0;j<2;j++) for(int i=0;i<2;i++) {
        vec2 at=vec2(i,j);
        vec2 z=texture(dep,(b+at+.5)/sz).rg;
        vec2 w=mix(1.-f,f,at);
        float diff=(z.g-y)*12.;
        float wt=w.x*w.y/(1.+diff*diff);
        acc+=vec2(z.r,1.)*wt;
    }
    return acc.x/max(acc.y,.000001);
#else
    return texture(dep,p).r;
#endif
}
void main() {
    // span is the full near-to-far *binocular* disparity span as a fraction
    // of one eye's width. Exactly half goes to each eye, opposite signs.
    float shift=eye*.5*span*(depthAt(uv)-.5);
    vec2 p=uv+vec2(shift,0.);
    float y=(texture(luma,p).r*255.-16.)/219.;
    vec2 c=(texture(chroma,p).rg*255.-128.)/224.;
    color=vec4(y+1.5748*c.y,y-.187324*c.x-.468124*c.y,y+1.8556*c.x,1.);
}
)glsl";
        auto fs=shader(GL_FRAGMENT_SHADER,fsText.c_str());
        program=glCreateProgram();
        glAttachShader(program,vs);
        glAttachShader(program,fs);
        glLinkProgram(program);
        GLint ok=0;
        glGetProgramiv(program,GL_LINK_STATUS,&ok);
        require(ok,"stereo shader link failed");
        glDeleteShader(vs);
        glDeleteShader(fs);
        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program,"luma"),0);
        glUniform1i(glGetUniformLocation(program,"chroma"),1);
        glUniform1i(glGetUniformLocation(program,"dep"),2);
        glUniform1f(glGetUniformLocation(program,"span"),span);
        glGenTextures(4,tex);
        auto texture=[&](int i,GLenum fmt,int tw,int th) {
            glActiveTexture(GL_TEXTURE0+i);
            glBindTexture(GL_TEXTURE_2D,tex[i]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexStorage2D(GL_TEXTURE_2D,1,fmt,tw,th);
        };
        texture(0,GL_R8,1920,1080);
        texture(1,GL_RG8,960,540);
        texture(2,GL_RG16F,w,h);
        texture(3,GL_RGBA8,3840,1080);
        glGenFramebuffers(1,&fbo);
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex[3],0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE && !glGetError(),
                "incomplete stereo FBO");
    }
    void render(const Decoder& dec,const float* depthLuma) {
        glPixelStorei(GL_UNPACK_ROW_LENGTH,dec.stride);
        glActiveTexture(GL_TEXTURE0);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1920,1080,GL_RED,GL_UNSIGNED_BYTE,dec.data);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,dec.stride/2);
        glActiveTexture(GL_TEXTURE1);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,960,540,GL_RG,GL_UNSIGNED_BYTE,dec.chroma());
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        glActiveTexture(GL_TEXTURE2);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RG,GL_FLOAT,depthLuma);
        GLint eye=glGetUniformLocation(program,"eye");
        for(int i=0;i<2;i++) {
            glViewport(1920*i,0,1920,1080);
            glUniform1f(eye,i?1.f:-1.f);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glFinish(); // wall time through GPU completion, not just submission
        require(glGetError()==GL_NO_ERROR,"stereo render failed");
    }
    void snapshot() {
        std::vector<uint8_t> pixels(3840*1080*4);
        glReadPixels(0,0,3840,1080,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        require(glGetError()==GL_NO_ERROR,"stereo readback failed");
        FILE* f=fopen("stereo.rgba","wb");
        require(f && fwrite(pixels.data(),1,pixels.size(),f)==pixels.size(),"snapshot write error");
        fclose(f);
    }
    ~Stereo() {
        glDeleteFramebuffers(1,&fbo);
        glDeleteTextures(4,tex);
        glDeleteProgram(program);
        eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
        eglDestroyContext(display,context);
        eglDestroySurface(display,surface);
        eglTerminate(display);
    }
};
