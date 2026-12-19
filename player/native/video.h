#pragma once
#include "common.h"
#include "disparity.h"
#include <net.h>
#include <gpu.h>
#include <cpu.h>
#include <pipelinecache.h>
#include <unistd.h>

// The luma history and the un-normalized prediction use image coordinates (top row first).
// All three representations of a frame come from one and the same SurfaceTexture latch.
struct Zip {
    int w,h,n;
    ncnn::Net net;
    GLuint small=0,depth=0;
    std::vector<uint8_t> rgba;
    std::vector<float> smooth,lastLuma,previousDepth,previousLuma;
    std::vector<uint16_t> motionPixels;
    bool history=false;
    float loState=0.f,hiState=0.f;
    Zip(AAssetManager* assets,int width,int height,ncnn::PipelineCache* cache):w(width),h(height),n(w*h),
        rgba(n*4),smooth(n,.5f),lastLuma(n),previousDepth(n,.5f),previousLuma(n),motionPixels(120*67*4) {
        auto t=Clock::now();
        net.set_vulkan_device(0);
        net.opt.pipeline_cache=cache;
        net.opt.num_threads=2;
        net.opt.openmp_blocktime=0;
        net.opt.use_vulkan_compute=true;
        net.opt.use_fp16_packed=true;
        net.opt.use_fp16_storage=true;
        net.opt.use_fp16_arithmetic=true;
        std::string p="zip_"+std::to_string(w)+".param";
        require(net.load_param(assets,p.c_str())==0,"load "+p);
        require(net.load_model(assets,"zip.bin")==0 && net.opt.use_vulkan_compute,"ZipDepth weights / Vulkan");
        small=makeTexture(w,h);
        depth=makeTexture(w,h,GL_R16F);
        infer();
        history=false;loState=hiState=0.f;
        LOGI("ZipDepth %dx%d Vulkan ready %.0f ms",w,h,millis(t));
    }
    ~Zip(){glDeleteTextures(1,&small);glDeleteTextures(1,&depth);}
    static float halfValue(uint16_t h){
        const int s=(h>>15)&1,e=(h>>10)&31,m=h&1023;
        if(e==0)return (s?-1.f:1.f)*std::ldexp(float(m),-24);
        if(e==31)return m?0.f:((s?-1.f:1.f)*INFINITY);
        return (s?-1.f:1.f)*std::ldexp(float(1024+m),e-25);
    }
    static float sample(const std::vector<float>& v,int width,int height,float x,float y) {
        x=std::clamp(x,0.f,float(width-1));y=std::clamp(y,0.f,float(height-1));
        const int x0=int(x),y0=int(y),x1=std::min(x0+1,width-1),y1=std::min(y0+1,height-1);
        const float fx=x-x0,fy=y-y0;
        const float a=v[y0*width+x0]*(1-fx)+v[y0*width+x1]*fx;
        const float b=v[y1*width+x0]*(1-fx)+v[y1*width+x1]*fx;
        return a*(1-fy)+b*fy;
    }
    void blendMotion(){
        if(!history)return;
        constexpr int mw=120,mh=67;
        for(int y=0;y<h;y++) for(int x=0;x<w;x++){
            const int bx=std::clamp(int((x+.5f)*mw/w),0,mw-1);
            const int by=std::clamp(int((y+.5f)*mh/h),0,mh-1);
            const int k=(by*mw+bx)*4;
            const float fx=halfValue(motionPixels[k])*(float(w)/960.f);
            const float fy=halfValue(motionPixels[k+1])*(float(h)/536.f);
            const float px=x+fx,py=y+fy;
            const float prev=sample(previousDepth,w,h,px,py);
            const float prevL=sample(previousLuma,w,h,px,py);
            const float curL=rgba[(y*w+x)*4+1]/255.f;
            const float colorConfidence=std::clamp(1.f-6.f*std::abs(curL-prevL),0.f,1.f);
            const float motionConfidence=std::clamp(1.f-(fx*fx+fy*fy)/(18.f*18.f),0.f,1.f);
            const float keep=.38f*colorConfidence*motionConfidence;
            smooth[y*w+x]+=keep*(prev-smooth[y*w+x]);
        }
    }
    void infer() {
        if(history){previousDepth=smooth;previousLuma=lastLuma;}
        auto input=ncnn::Mat::from_pixels(rgba.data(),ncnn::Mat::PIXEL_RGBA2RGB,w,h);
        const float units[]={1.f/255,1.f/255,1.f/255};
        input.substract_mean_normalize(nullptr,units);
        auto ex=net.create_extractor();
        ncnn::Mat output;
        require(!ex.input("in0",input)&&!ex.extract("out0",output),"ZipDepth inference failed");
        require(output.w==w&&output.h==h&&output.c==1&&output.elemsize==4&&output.elempack==1,"bad ZipDepth size");
        auto raw=static_cast<const float*>(output.data);
        float lo=raw[0],hi=lo;
        int lumMin=255,lumMax=0,changed=0;
        for(int i=0;i<n;i++){
            if(!std::isfinite(raw[i])) { flat();return; }
            lo=std::min(raw[i],lo);hi=std::max(raw[i],hi);
            if(!(i%16)){
                int y=rgba[i*4+1];
                lumMin=std::min(lumMin,y);lumMax=std::max(lumMax,y);
                changed+=std::abs(y/255.f-lastLuma[i])>.16f;
            }
        }
        // Uniform title cards, fade to black and other low-signal frames stay on the screen.
        if(hi-lo<1.e-6f || lumMax-lumMin<6){flat();return;}
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for(int i=0;i<n;i++) counts[std::clamp(int((raw[i]-lo)*scale),0,511)]++;
        int a=0,b=511,t=0;
        while(a<510&&(t+=counts[a])<n/100)++a;
        t=0;
        while(b>1&&(t+=counts[b])<n/100)--b;
        float start=lo+a/scale,inv=scale/std::max(1,b-a);
        if(history){
            float loTarget=start,hiTarget=lo+b/scale;
            loState=.82f*loState+.18f*loTarget;
            hiState=.82f*hiState+.18f*hiTarget;
            if(hiState-loState>1.e-5f){start=loState;inv=1.f/(hiState-loState);}
        }else{loState=start;hiState=lo+b/scale;}
        bool blend=history && changed<=n/6;
        for(int i=0;i<n;i++){
            float d=std::clamp((raw[i]-start)*inv,0.f,1.f);
            float y=rgba[i*4+1]/255.f;
            if(blend) {
                float prev=smooth[i];
                float keep=.75f*std::max(0.f,1.f-8*std::abs(y-lastLuma[i]))*std::max(0.f,1.f-5*std::abs(d-prev));
                d+=keep*(prev-d);
            }
            smooth[i]=d; lastLuma[i]=y;
        }
        history=true;
    }
    void flat(){std::fill(smooth.begin(),smooth.end(),.5f);history=false;loState=hiState=0.f;}
};

struct Movie {
    App& app;
    JNIEnv* env;
    GLuint input=0,fbo=0,reduce=0,reduce2d=0,luma=0,stereo=0,stereo2d=0,intermediate=0;
    GLuint gray=0;
    GLuint rgb[2]{},lum[2]{},depthCopy[2]{},motionMap[2]{};
    using MotionEstimate=void(*)(GLuint,GLuint,GLuint);
    MotionEstimate estimate=nullptr;
    bool motionReady=false;
    Disparity disparity;
    ASurfaceTexture* texture=nullptr;
    float transform[16]{};
    std::unique_ptr<ncnn::PipelineCache> pipelines;
    std::unique_ptr<Zip> z320,z384,z512;
    Movie(App& app,JNIEnv* env):app(app),env(env){
        require(ncnn::get_gpu_count()>0,"Vulkan GPU unavailable");
        ncnn::set_omp_num_threads(2);ncnn::set_kmp_blocktime(0);
        LOGI("Vulkan %s",ncnn::get_gpu_info(0).device_name());
        glGenFramebuffers(1,&fbo);
        reduce=program(R"glsl(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp samplerExternalOES movie;
uniform mat4 transform;
in vec2 uv;
out vec4 color;
void main(){
    vec2 p=vec2(uv.x,1.-uv.y);
    color=vec4(texture(movie,(transform*vec4(p,0.,1.)).xy).rgb,1.);
}
)glsl");
        stereo=program(R"glsl(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp samplerExternalOES movie;
uniform highp sampler2D depthMap;
uniform mat4 transform;
uniform float offset;
in vec2 uv;
out vec4 color;
void main(){
    float d=offset==0.?0.5:texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    vec2 p=vec2(clamp(uv.x+offset*(d-.5),0.,1.),uv.y);
    color=vec4(texture(movie,(transform*vec4(p,0.,1.)).xy).rgb,1.);
}
)glsl");
        gray=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D depthMap;
uniform vec2 px;
in vec2 uv;
out vec4 color;
void main(){
    float d=texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    vec2 rim=min(uv,1.-uv)*px;
    color=vec4(vec3(min(rim.x,rim.y)<2.?0.89:d),1.);
}
)glsl");
        reduce2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
void main(){color=texture(src,vec2(uv.x,1.-uv.y));}
)glsl");
        luma=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
void main(){vec3 c=texture(src,vec2(uv.x,1.-uv.y)).rgb;color=vec4(vec3(dot(c,vec3(.299,.587,.114))),1.);}
)glsl");
        stereo2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D movie,depthMap;
uniform float offset;
in vec2 uv;out vec4 color;
void main(){
    float d=offset==0.?0.5:texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    vec2 p=vec2(uv.x+offset*(d-.5),1.-uv.y);
    color=vec4(texture(movie,p).rgb,1.);
}
)glsl");
        intermediate=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,DA,DB,F,R;
uniform int mid;
uniform float offset;
in vec2 uv;out vec4 color;
void main(){
    vec2 p=vec2(fract(uv.x*2.),1.-uv.y);
    float s=uv.x<.5?-offset:offset;
    if(mid==0){p.x+=s*(texture(DA,p).r-.5);color=texture(A,p);return;}
    vec2 delta=(texture(F,p).rg-texture(R,p).rg)*.25/vec2(960.,536.);
    float z=.5*(texture(DA,p-delta).r+texture(DB,p+delta).r);
    p.x+=s*(z-.5);
    color=.5*(texture(A,p-delta)+texture(B,p+delta));
}
)glsl");
        pipelines=std::make_unique<ncnn::PipelineCache>(ncnn::get_gpu_device(0));
        const bool cached=access(app.cachePath.c_str(),R_OK)==0&&pipelines->load_cache(app.cachePath.c_str())==0;
        LOGI("Vulkan cache loaded=%d",cached);
        z320=std::make_unique<Zip>(app.assets,320,192,pipelines.get());
        if(app.quit)return;
        z384=std::make_unique<Zip>(app.assets,384,224,pipelines.get());
        if(app.quit)return;
        z512=std::make_unique<Zip>(app.assets,512,288,pipelines.get());
        if(app.quit)return;
        if(!cached){
            std::string temp=app.cachePath+".new";
            if(pipelines->save_cache(temp.c_str())==0)rename(temp.c_str(),app.cachePath.c_str());
        }
        estimate=reinterpret_cast<MotionEstimate>(eglGetProcAddress("glTexEstimateMotionQCOM"));
        GLint bx=0,by=0;
        glGetIntegerv(0x8c90,&bx);glGetIntegerv(0x8c91,&by);
        motionReady=estimate&&bx==8&&by==8;
        LOGI("INTERPOLATE capability=%d block=%dx%d",motionReady?1:0,bx,by);
        if(motionReady)for(int i=0;i<2;i++){
            rgb[i]=makeTexture(1920,1080);lum[i]=makeTexture(960,536,GL_R8);
            depthCopy[i]=makeTexture(512,288,GL_R16F);motionMap[i]=makeTexture(120,67,GL_RGBA16F);
        }
        glActiveTexture(GL_TEXTURE0);
        input=makeTexture(0,0,0,true);
        auto st=env->CallObjectMethod(app.activity,app.makeSurface,jint(input));
        app.checkJNI(env);
        require(st,"SurfaceTexture creation");
        texture=ASurfaceTexture_fromSurfaceTexture(env,st);
        env->DeleteLocalRef(st);
        require(texture,"ASurfaceTexture");
        env->CallVoidMethod(app.activity,app.ready);
        app.checkJNI(env);
    }
    ~Movie(){
        if(texture)ASurfaceTexture_release(texture);
        glDeleteTextures(1,&input);
        for(int i=0;i<2;i++){glDeleteTextures(1,&rgb[i]);glDeleteTextures(1,&lum[i]);
            glDeleteTextures(1,&depthCopy[i]);glDeleteTextures(1,&motionMap[i]);}
        for(auto& frame:app.frames)glDeleteTextures(1,&frame.tex);
        glDeleteFramebuffers(1,&fbo);
        glDeleteProgram(reduce);glDeleteProgram(reduce2d);glDeleteProgram(luma);glDeleteProgram(stereo);
        glDeleteProgram(stereo2d);glDeleteProgram(intermediate);glDeleteProgram(gray);
    }
    void use(GLuint shader) {
        glUseProgram(shader);
        glUniformMatrix4fv(glGetUniformLocation(shader,"transform"),1,GL_FALSE,transform);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_EXTERNAL_OES,input);
        glUniform1i(glGetUniformLocation(shader,"movie"),0);
    }
    void ensureFrame(Frame& frame,int W){
        const int H=videoHeight(W);
        if(frame.width==W&&frame.tex)return;
        if(frame.tex)glDeleteTextures(1,&frame.tex);
        frame.tex=makeTexture(2*W,H);frame.width=W;
    }
    const float* prepare(Zip& zip,GLuint source,float aspect,float shift,double& aiMs,float space=1.f,
                         GLuint motionTexture=0,bool useTemporal=false){
        attach(fbo,zip.small);
        glUseProgram(reduce2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(glGetUniformLocation(reduce2d,"src"),0);
        glViewport(0,0,zip.w,zip.h);glDrawArrays(GL_TRIANGLES,0,3);
        glReadPixels(0,0,zip.w,zip.h,GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.data());
        auto t=Clock::now();zip.infer();
        if(useTemporal&&motionTexture){
            attach(fbo,motionTexture);
            glReadPixels(0,0,120,67,GL_RGBA,GL_HALF_FLOAT,zip.motionPixels.data());
            zip.blendMotion();
        }
        const float* data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,shift,aspect,space);
        glBindTexture(GL_TEXTURE_2D,zip.depth);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,zip.w,zip.h,GL_RED,GL_FLOAT,data);
        aiMs=millis(t);return data;
    }
    void copyLuma(GLuint source,GLuint target){
        attach(fbo,target);glUseProgram(luma);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(glGetUniformLocation(luma,"src"),0);
        glViewport(0,0,960,536);glDrawArrays(GL_TRIANGLES,0,3);
    }
    void copyDepth(GLuint source,GLuint target,int w,int h){
        attach(fbo,source);glBindTexture(GL_TEXTURE_2D,target);
        glCopyTexSubImage2D(GL_TEXTURE_2D,0,0,0,0,0,w,h);
    }
    void draw2d(Frame& frame,GLuint source,GLuint depthTex,int W,float aspect,int strength,
                int baseline,int inspection){
        ensureFrame(frame,W);const int H=videoHeight(W);const float shift=eyeShift(strength,baseline);
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(stereo2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
        glUniform1i(glGetUniformLocation(stereo2d,"movie"),0);
        glUniform1i(glGetUniformLocation(stereo2d,"depthMap"),1);
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        for(int i=0;i<2;i++){glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
            glUniform1f(glGetUniformLocation(stereo2d,"offset"),(i?1.f:-1.f)*shift);
            glDrawArrays(GL_TRIANGLES,0,3);}
        if(inspection){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glUseProgram(gray);glUniform1i(glGetUniformLocation(gray,"depthMap"),1);
            glUniform2f(glGetUniformLocation(gray,"px"),float(dw),float(dh));
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glFinish();glcheck("interpolated source frame");
    }
    void drawMid(Frame& frame,GLuint A,GLuint B,GLuint DA,GLuint DB,GLuint F,GLuint R,
                 int W,float aspect,int strength,int baseline,int inspection){
        ensureFrame(frame,W);const int H=videoHeight(W);const float shift=eyeShift(strength,baseline);
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(intermediate);
        GLuint ids[]={A,B,DA,DB,F,R};const char* names[]={"A","B","DA","DB","F","R"};
        for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);
            glUniform1i(glGetUniformLocation(intermediate,names[k]),k);}
        glUniform1i(glGetUniformLocation(intermediate,"mid"),1);
        glUniform1f(glGetUniformLocation(intermediate,"offset"),shift);
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        for(int i=0;i<2;i++){glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);glDrawArrays(GL_TRIANGLES,0,3);}
        if(inspection){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,DB);
            glUseProgram(gray);glUniform1i(glGetUniformLocation(gray,"depthMap"),1);
            glUniform2f(glGetUniformLocation(gray,"px"),float(dw),float(dh));
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glFinish();glcheck("interpolated midpoint");
    }
    void draw(Zip& zip,Frame& frame,int W,float aspect,int strength,int baseline,int inspection,double& aiMs,int spaceDepth=100) {
        const int H=videoHeight(W);
        if(frame.width!=W){
            // This slot is neither published nor being sampled by the OpenXR thread.
            if(frame.tex)glDeleteTextures(1,&frame.tex);
            glActiveTexture(GL_TEXTURE0);
            frame.tex=makeTexture(2*W,H);
            frame.width=W;
        }
        const float shift=eyeShift(strength,baseline);
        const float* data=nullptr;
        if(strength!=0 || inspection) {
            attach(fbo,zip.small);
            use(reduce);
            glViewport(0,0,zip.w,zip.h);
            glDrawArrays(GL_TRIANGLES,0,3);
            glReadPixels(0,0,zip.w,zip.h,GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.data());
            auto t=Clock::now();
            zip.infer();
            data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,shift,aspect,spaceDepth/100.f);
            aiMs=millis(t);
        }
        attach(fbo,frame.tex);
        glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        use(stereo);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,zip.depth);
        if(data)glTexSubImage2D(GL_TEXTURE_2D,0,0,0,zip.w,zip.h,GL_RED,GL_FLOAT,data);
        glUniform1i(glGetUniformLocation(stereo,"depthMap"),1);
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot);
        int h=std::clamp(int(std::lround(slot/aspect)),1,H);
        for(int i=0;i<2;i++){
            glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
            glUniform1f(glGetUniformLocation(stereo,"offset"),(i?1.f:-1.f)*shift);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        // The diagnostic samples the same frame's actual depth texture. It is
        // contained in both film images, so closing the HUD cannot hide it.
        if(inspection){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55;
            const int dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glUseProgram(gray);
            glUniform1i(glGetUniformLocation(gray,"depthMap"),1);
            glUniform2f(glGetUniformLocation(gray,"px"),float(dw),float(dh));
            for(int i=0;i<2;i++){
                glViewport(i*W+dx,dy,dw,dh);
                glDrawArrays(GL_TRIANGLES,0,3);
            }
        }
        glFinish();
        glcheck("stereo frame");
    }
    int reserveFrame(){
        for(;;){
            if(app.quit)return -1;
            std::lock_guard lock(app.frameMutex);
            const uint64_t p=app.produced.load();
            const uint64_t consumed=app.consumed.load();
            for(int i=0;i<int(app.frames.size());i++){
                int slot=int((p+i)%app.frames.size());
                const uint64_t id=app.frames[slot].id;
                if((id==0||id<=consumed)&&slot!=app.reading)return slot;
            }
            std::this_thread::sleep_for(500us);
        }
    }
    bool publish(Frame& frame,int slot,int stream,int mode,int strength,int64_t pts,
                 uint64_t& count,const Clock::time_point& started){
        if(app.quit)return false;
        frame.stream=stream;frame.mode=mode;frame.strength=strength;
        frame.timestamp=pts;frame.id=++count;frame.latchedAt=started;
        {std::lock_guard lock(app.frameMutex);app.latest=slot;app.produced=frame.id;}
        return true;
    }
    static float halfValue(uint16_t h){
        const int s=(h>>15)&1,e=(h>>10)&31,m=h&1023;
        if(e==0)return (s?-1.f:1.f)*std::ldexp(float(m),-24);
        if(e==31)return m?0.f:((s?-1.f:1.f)*INFINITY);
        return (s?-1.f:1.f)*std::ldexp(float(1024+m),e-25);
    }
    bool motionCut(){
        std::vector<uint16_t> a(120*67*4),b(a.size());
        attach(fbo,motionMap[0]);glReadPixels(0,0,120,67,GL_RGBA,GL_HALF_FLOAT,a.data());
        attach(fbo,motionMap[1]);glReadPixels(0,0,120,67,GL_RGBA,GL_HALF_FLOAT,b.data());
        int bad=0,total=120*67;
        for(int i=0;i<total;i++){
            float fx=halfValue(a[i*4]),fy=halfValue(a[i*4+1]);
            float rx=halfValue(b[i*4]),ry=halfValue(b[i*4+1]);
            float large=std::hypot(fx,fy)+std::hypot(rx,ry);
            float disagree=std::hypot(fx+rx,fy+ry);
            if(large>90.f||disagree>45.f)++bad;
        }
        return bad*100>=total*80;
    }
    void run() {
        int lastStream=-1,lastEpoch=-1,lastStrength=-1,lastMode=-1,lastBaseline=-1,lastSpaceDepth=-1,lastWidth=-1,lastInspect=-1;
        uint64_t count=0,got=0,serial=0;
        int64_t timestamp=0,previousPts=0,sourcePeriod=0;
        bool latched=false,havePrevious=false,lastInterpolation=false;
        int previousIndex=-1;
        auto stats=Clock::now();
        double inferTotal=0,work=0,maxMs=0;
        int frames=0,skips=0;
        while(!app.quit){
            {
                std::unique_lock lock(app.workMutex);
                app.cv.wait_for(lock,100ms,[&]{return app.quit || app.signaled!=got || app.revision!=serial;});
            }
            if(app.quit)break;
            const auto rev=app.revision.load(), signal=app.signaled.load();
            bool changed=rev!=serial;
            if(!changed && signal==got)continue;
            serial=rev;
            int stream=app.stream,mode=app.mode,strength=app.strength,epoch=app.epoch;
            int baseline=app.baseline,spaceDepth=app.spaceDepth,W=app.renderWidth;
            bool interpolation=app.interpolate&&motionReady;
            bool reset=stream!=lastStream||mode!=lastMode||epoch!=lastEpoch||strength!=lastStrength||
                baseline!=lastBaseline||spaceDepth!=lastSpaceDepth||W!=lastWidth||interpolation!=lastInterpolation;
            int inspect=app.inspection;
            bool inspectionChanged=lastInspect!=inspect;
            lastInspect=inspect;
            if(reset){
                z320->history=z384->history=z512->history=false;
                frames=skips=0;inferTotal=work=maxMs=0;stats=Clock::now();
                havePrevious=false;previousIndex=-1;sourcePeriod=0;app.outputPeriodNs=0;
            }
            lastStream=stream;lastEpoch=epoch;lastMode=mode;lastStrength=strength;
            lastBaseline=baseline;lastSpaceDepth=spaceDepth;lastWidth=W;lastInterpolation=interpolation;
            auto started=Clock::now();
            bool fresh=signal!=got;
            if(fresh){
                skips+=int(signal-got-1);got=signal;
                glActiveTexture(GL_TEXTURE0);
                require(ASurfaceTexture_updateTexImage(texture)==0,"updateTexImage");
                ASurfaceTexture_getTransformMatrix(texture,transform);
                int64_t now=ASurfaceTexture_getTimestamp(texture);
                if(latched&&!reset&&now>0&&now==timestamp)continue;
                timestamp=now;latched=true;
            }
            if(!latched||stream==0)continue;
            bool preview=fresh&&app.preview.exchange(false);
            if(!app.playing&&!changed&&!preview)continue;
            Zip& zip=mode==512?*z512:mode==384?*z384:*z320;
            double aiMs=0;
            if(interpolation&&fresh){
                int cur=(previousIndex+1)&1;
                attach(fbo,rgb[cur]);use(reduce);glViewport(0,0,1920,1080);glDrawArrays(GL_TRIANGLES,0,3);
                copyLuma(rgb[cur],lum[cur]);
                bool cut=!havePrevious||timestamp<=previousPts;
                int64_t delta=timestamp-previousPts;
                if(havePrevious&&delta>0){
                    if(!sourcePeriod)sourcePeriod=delta;
                    else sourcePeriod=std::llround(.8*double(sourcePeriod)+.2*double(delta));
                    if(delta>std::max<int64_t>(sourcePeriod*3/2,1))cut=true;
                }
                bool temporal=false;
                if(havePrevious&&!cut){
                    estimate(lum[previousIndex],lum[cur],motionMap[0]);
                    estimate(lum[cur],lum[previousIndex],motionMap[1]);
                    bool motionCutNow=motionCut();
                    if(motionCutNow){
                        cut=true;zip.history=false;
                    }else temporal=true;
                }
                prepare(zip,rgb[cur],app.aspect.load(),eyeShift(strength,baseline),aiMs,spaceDepth/100.f,
                        temporal?motionMap[1]:0,temporal);
                copyDepth(zip.depth,depthCopy[cur],zip.w,zip.h);
                if(havePrevious&&!cut){
                    int slot=reserveFrame();if(slot<0)break;
                    auto& frame=app.frames[slot];
                    drawMid(frame,rgb[previousIndex],rgb[cur],depthCopy[previousIndex],depthCopy[cur],
                        motionMap[0],motionMap[1],W,app.aspect.load(),strength,baseline,inspect);
                    if(!publish(frame,slot,stream,mode,strength,(previousPts+timestamp)/2,count,started))break;
                    frames++;work+=millis(started);maxMs=std::max(maxMs,millis(started));inferTotal+=aiMs;
                }
                if(cut&&havePrevious)LOGI("INTERPOLATE cut=1 motion=1 pts=%lld",(long long)timestamp);
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[cur],depthCopy[cur],W,app.aspect.load(),strength,baseline,inspect);
                if(!publish(frame,slot,stream,mode,strength,timestamp,count,started))break;
                frames++;work+=millis(started);maxMs=std::max(maxMs,millis(started));inferTotal+=aiMs;
                if(havePrevious&&sourcePeriod>0)app.outputPeriodNs=std::max<int64_t>(1,sourcePeriod/2);
                else if(sourcePeriod>0)app.outputPeriodNs=sourcePeriod;
                previousIndex=cur;previousPts=timestamp;havePrevious=true;
                if(inspectionChanged||reset)LOGI("DEPTH rendered=%d view=%d source=%dx%d",strength!=0||inspect,inspect,zip.w,zip.h);
            }else{
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw(zip,frame,W,app.aspect.load(),strength,baseline,inspect,aiMs,spaceDepth);
                if(!publish(frame,slot,stream,mode,strength,timestamp,count,started))break;
                if(fresh&&havePrevious&&timestamp>previousPts){
                    int64_t delta=timestamp-previousPts;
                    sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=sourcePeriod;
                }
                previousPts=timestamp;havePrevious=fresh;
                frames++;double elapsed=millis(started);work+=elapsed;maxMs=std::max(maxMs,elapsed);inferTotal+=aiMs;
                if(inspectionChanged||reset)LOGI("DEPTH rendered=%d view=%d source=%dx%d",strength!=0||inspect,inspect,zip.w,zip.h);
            }
#if PILI_TEST
            if(changed&&!app.playing){
                int H=videoHeight(W);std::vector<uint8_t> buffer(2*W*H*4);
                glReadPixels(0,0,2*W,H,GL_RGBA,GL_UNSIGNED_BYTE,buffer.data());
                uint64_t diff=0,original=0;
                for(int y=0;y<H;y++)for(int x=0;x<W;x++){int i=4*(2*W*y+x);
                    for(int c=0;c<3;c++){diff+=std::abs(int(buffer[i+c])-int(buffer[i+4*W+c]));original+=buffer[i+c];}}
                LOGI("PAUSED_SAMPLE mode=%d level=%d pts=%lld lrDiff=%llu leftSum=%llu",mode,strength,
                    (long long)timestamp,(unsigned long long)diff,(unsigned long long)original);
            }
#endif
            if(millis(stats)>3000){
                LOGI("VIDEO stream=%d mode=%d level=%d frames=%d skipped=%d fps=%.2f avg=%.2f max=%.2f infer=%.2f pts=%lld eye=%dx%d",
                    stream,mode,strength,frames,skips,1000*frames/millis(stats),frames?work/frames:0,maxMs,
                    frames?inferTotal/frames:0,(long long)timestamp,W,videoHeight(W));
                stats=Clock::now();frames=skips=0;inferTotal=work=maxMs=0;
            }
        }
    }
};
