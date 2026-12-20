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
struct PixelReadback {
    GLuint pbo[2]{};
    GLsync fence[2]{};
    size_t capacity=0;
    int next=0;
    ~PixelReadback(){
        for(auto& f:fence)if(f)glDeleteSync(f);
        glDeleteBuffers(2,pbo);
    }
    void ensure(size_t bytes){
        if(capacity>=bytes)return;
        if(!pbo[0])glGenBuffers(2,pbo);
        for(auto id:pbo){
            glBindBuffer(GL_PIXEL_PACK_BUFFER,id);
            glBufferData(GL_PIXEL_PACK_BUFFER,bytes,nullptr,GL_STREAM_READ);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        capacity=bytes;
    }
    // Queue a readback and return its PBO index. No CPU wait occurs here.
    int issue(int x,int y,int w,int h,GLenum format,GLenum type,size_t bytes){
        ensure(bytes);
        const int i=next;
        if(fence[i]){
            const GLenum status=glClientWaitSync(fence[i],0,0);
            if(status!=GL_ALREADY_SIGNALED&&status!=GL_CONDITION_SATISFIED)return -1;
            glDeleteSync(fence[i]);
            fence[i]=nullptr;
        }
        next^=1;
        glBindBuffer(GL_PIXEL_PACK_BUFFER,pbo[i]);
        glReadPixels(x,y,w,h,format,type,nullptr);
        fence[i]=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        // Let the driver start the transfer while CPU inference works on the
        // previous token. glFlush is cheap and does not wait for completion.
        glFlush();
        return i;
    }
    // Poll a previously-issued token. Mapping only happens after a signaled
    // fence, so this call never stalls the CPU for a GPU readback.
    bool poll(int token,void* dst,size_t bytes){
        if(token<0||token>=2||!fence[token])return false;
        const GLenum status=glClientWaitSync(fence[token],0,0);
        if(status!=GL_ALREADY_SIGNALED&&status!=GL_CONDITION_SATISFIED)return false;
        glBindBuffer(GL_PIXEL_PACK_BUFFER,pbo[token]);
        void* mapped=glMapBufferRange(GL_PIXEL_PACK_BUFFER,0,bytes,GL_MAP_READ_BIT);
        if(!mapped){ glBindBuffer(GL_PIXEL_PACK_BUFFER,0); return false; }
        std::memcpy(dst,mapped,bytes);
        const GLboolean ok=glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        glDeleteSync(fence[token]);
        fence[token]=nullptr;
        return ok==GL_TRUE;
    }
    void cancel(int token){
        if(token>=0&&token<2&&fence[token]){
            glDeleteSync(fence[token]);
            fence[token]=nullptr;
        }
    }
};
struct Zip {
    int w,h,n;
    ncnn::Net net;
    GLuint small=0,depth=0;
    std::vector<uint8_t> rgba;
    std::vector<float> smooth,lastLuma,previousDepth,previousLuma;
    std::vector<uint16_t> motionPixels;
    bool history=false;
    float loState=0.f,hiState=0.f,convState=0.085f;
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
    void infer(bool useMotionPrior=false) {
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
        int lumMin=255,lumMax=0,changed=0,sampled=0;
        for(int i=0;i<n;i++){
            if(!std::isfinite(raw[i])) { flat();return; }
            lo=std::min(raw[i],lo);hi=std::max(raw[i],hi);
            if(!(i%16)){
                int y=rgba[i*4+1];
                lumMin=std::min(lumMin,y);lumMax=std::max(lumMax,y);
                changed+=std::abs(y/255.f-lastLuma[i])>.16f;
                ++sampled;
            }
        }
        // Uniform title cards, fade to black and other low-signal frames stay on the screen.
        if(hi-lo<1.e-6f || lumMax-lumMin<6){flat();return;}
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for(int i=0;i<n;i++) counts[std::clamp(int((raw[i]-lo)*scale),0,511)]++;
        int a=0,b=511,t=0;
        // Robust p3..p96 range: ignores tiny near-camera corners, subtitles, or
        // black-bar outliers that previously compressed main subjects flat.
        while(a<510&&(t+=counts[a])<n*3/100)++a;
        t=0;
        while(b>1&&(t+=counts[b])<n*4/100)--b;
        int c35=0,t35=0;
        while(c35<511&&(t35+=counts[c35])<n*35/100)++c35;
        const bool sceneCut=history && sampled>0 && changed*6>sampled;
        float loTarget=lo+a/scale,hiTarget=lo+b/scale;
        if(history && !sceneCut){
            loState=.82f*loState+.18f*loTarget;
            hiState=.82f*hiState+.18f*hiTarget;
        }else{
            loState=loTarget;hiState=hiTarget;
        }
        float start=loState,inv=(hiState-loState>1.e-5f)?1.f/(hiState-loState):scale/std::max(1,b-a);
        // Adaptive convergence plane from p35 depth: pushes far background deep
        // behind the screen while draw2d/drawMid enforce an IPD-safe upper cap.
        const float norm35=std::clamp(((lo+c35/scale)-start)*inv,0.f,1.f);
        const float convTarget=std::clamp((Disparity::remap(norm35)-.5f)*.55f,0.06f,0.115f);
        convState=(history && !sceneCut)?(.92f*convState+.08f*convTarget):convTarget;
        // When motion-compensated blending runs next, skip unaligned per-pixel blending
        // here so moving foreground edges are not double-blended or smeared.
        const bool blend=history && !sceneCut && !useMotionPrior;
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
    void flat(){std::fill(smooth.begin(),smooth.end(),.5f);history=false;loState=hiState=0.f;convState=0.085f;}
};

struct Movie {
    App& app;
    JNIEnv* env;
    GLuint input=0,fbo=0,meshFbo=0,meshDepthRb=0,meshVao=0,meshIbo=0,eyeDepthTex=0;
    GLuint reduce=0,reduce2d=0,luma=0,stereo=0,stereo2d=0,intermediate=0,meshCompStereo=0,meshCompMid=0,meshStereo=0,meshMid=0,photoTexture=0;
    GLuint gray=0;
    GLuint rgb[2]{},lum[2]{},depthCopy[2]{},motionMap[2]{};
    int depthW=0,depthH=0,photoW=0,photoH=0,meshRbW=0,meshRbH=0,meshIndexCount=0;
    static constexpr int kMeshCols=384,kMeshRows=224;
    static constexpr int kEyeDepthW=640,kEyeDepthH=360;
    uint64_t photoUploaded=0;
    int64_t photoTimestamp=0;
    GLint reduceTransform=-1,reduceMovie=-1,reduce2dSrc=-1,lumaSrc=-1;
    GLint stereoTransform=-1,stereoMovie=-1,stereoDepth=-1,stereoOffset=-1;
    GLint stereo2dMovie=-1,stereo2dDepth=-1,stereo2dOffset=-1,stereo2dConv=-1,stereo2dSbs=-1,stereo2dEye=-1,stereo2dRect=-1;
    GLint intermediateMid=-1,intermediateOffset=-1,intermediateConv=-1,intermediateEye=-1;
    std::array<GLint,6> intermediateSamplers{};
    GLint meshCompStereoMovie=-1,meshCompStereoDepth=-1,meshCompStereoEyeDepth=-1,meshCompStereoOffset=-1,meshCompStereoConv=-1;
    GLint meshCompMidEyeDepth=-1,meshCompMidOffset=-1,meshCompMidConv=-1,meshCompMidEye=-1;
    std::array<GLint,6> meshCompMidSamplers{};
    GLint meshStereoDepth=-1,meshStereoOffset=-1,meshStereoConv=-1,meshStereoInvW=-1;
    GLint meshMidOffset=-1,meshMidConv=-1,meshMidEye=-1,meshMidInvW=-1;
    std::array<GLint,6> meshMidSamplers{};
    GLint grayDepth=-1,grayPx=-1,grayInverse=-1;
    using MotionEstimate=void(*)(GLuint,GLuint,GLuint);
    MotionEstimate estimate=nullptr;
    bool motionReady=false;
    Disparity disparity;
    ASurfaceTexture* texture=nullptr;
    float transform[16]{};
    std::unique_ptr<ncnn::PipelineCache> pipelines;
    std::unique_ptr<Zip> z320,z384,z512;
    PixelReadback rgbaReadback,motionReadback;
    struct PendingCapture {
        bool valid=false, rgbaReady=false, motionReady=false;
        bool motionTokenReady[2]{false,false};
        Zip* zip=nullptr;
        int sourceIndex=-1;
        int64_t timestamp=0;
        Clock::time_point started{};
        int rgbaToken=-1, motionToken[2]{-1,-1};
        bool temporalCandidate=false;
        std::vector<uint16_t> motionForward, motionReverse;
        PendingCapture():motionForward(120*67*4),motionReverse(120*67*4){}
        void clear(){
            valid=false; rgbaReady=false; motionReady=false; zip=nullptr;
            sourceIndex=-1; timestamp=0; rgbaToken=-1;
            motionToken[0]=motionToken[1]=-1; motionTokenReady[0]=motionTokenReady[1]=false;
            temporalCandidate=false;
        }
    } pending;
    Movie(App& app,JNIEnv* env):app(app),env(env){
        require(ncnn::get_gpu_count()>0,"Vulkan GPU unavailable");
        ncnn::set_omp_num_threads(2);ncnn::set_kmp_blocktime(0);
        LOGI("Vulkan %s",ncnn::get_gpu_info(0).device_name());
        glGenFramebuffers(1,&fbo);
        glGenFramebuffers(1,&meshFbo);
        glGenVertexArrays(1,&meshVao);
        glBindVertexArray(meshVao);
        glGenBuffers(1,&meshIbo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,meshIbo);
        {
            std::vector<uint32_t> idx;
            idx.reserve(size_t(kMeshCols)*kMeshRows*6);
            const uint32_t stride=kMeshCols+1;
            for(int y=0;y<kMeshRows;y++){
                for(int x=0;x<kMeshCols;x++){
                    uint32_t a=uint32_t(y)*stride+uint32_t(x);
                    uint32_t b=a+1,c=a+stride,d=c+1;
                    idx.push_back(a);idx.push_back(b);idx.push_back(d);
                    idx.push_back(a);idx.push_back(d);idx.push_back(c);
                }
            }
            meshIndexCount=int(idx.size());
            glBufferData(GL_ELEMENT_ARRAY_BUFFER,idx.size()*sizeof(uint32_t),idx.data(),GL_STATIC_DRAW);
        }
        glBindVertexArray(0);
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
uniform float inverse;
in vec2 uv;
out vec4 color;
void main(){
    float d=texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    // 3D frames hold the remapped disparity, whose screen plane sits at .5,
    // so undo it before display or the preview washes out to white.
    if(inverse>0.)d=pow(clamp(d*2.-1.,0.,1.),inverse);
    vec2 rim=min(uv,1.-uv)*px;
    color=vec4(vec3(min(rim.x,rim.y)<2.?0.89:d),1.);
}
)glsl");
        reduce2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
// Keep the reduced texture in the same coordinate space used by stereo2d.
// This makes the model's first row correspond to the displayed top row after
// the final shader's vertical sample transform.
void main(){color=texture(src,uv);}
)glsl");
        luma=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
// Motion estimation uses the same reduced-frame coordinates as depth.
void main(){vec3 c=texture(src,uv).rgb;color=vec4(vec3(dot(c,vec3(.299,.587,.114))),1.);}
)glsl");
        stereo2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D movie,depthMap;
uniform float offset,convBase;
uniform int sbs,eye;
uniform vec4 sourceRect;
in vec2 uv;out vec4 color;
// Crisp 3-tap joint-bilateral depth sample aligned to 1080p RGB edges.
float sharpDepth(float u,float y,float texel){
    vec3 c0=texture(movie,vec2(u,y)).rgb;
    float d0=texture(depthMap,vec2(u,y)).r;
    float uL=clamp(u-texel,0.,1.),uR=clamp(u+texel,0.,1.);
    vec3 cL=texture(movie,vec2(uL,y)).rgb,cR=texture(movie,vec2(uR,y)).rgb;
    float dL=texture(depthMap,vec2(uL,y)).r,dR=texture(depthMap,vec2(uR,y)).r;
    vec3 diffL=cL-c0,diffR=cR-c0;
    float wL=exp(-dot(diffL,diffL)*20.);
    float wR=exp(-dot(diffR,diffR)*20.);
    return (d0+wL*dL+wR*dR)/(1.+wL+wR);
}
// Ringing-free Contrast Adaptive Sharpening (CAS) to restore 1080p edge crispness after warp.
vec3 sampleSharp(vec2 q){
    vec2 px=1.0/vec2(textureSize(movie,0));
    vec3 c=texture(movie,q).rgb;
    vec3 l=texture(movie,clamp(q-vec2(px.x,0.),0.,1.)).rgb;
    vec3 r=texture(movie,clamp(q+vec2(px.x,0.),0.,1.)).rgb;
    vec3 t=texture(movie,clamp(q-vec2(0.,px.y),0.,1.)).rgb;
    vec3 b=texture(movie,clamp(q+vec2(0.,px.y),0.,1.)).rgb;
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    vec3 avg=0.25*(l+r+t+b);
    return clamp(c+0.55*(c-avg),mn,mx);
}
void main(){
    float y=1.-uv.y;
    if(sbs!=0){
        float baseX=eye==0?0.:.5;
        vec2 p=vec2(sourceRect.x+(baseX+uv.x*.5)*sourceRect.z,
                    sourceRect.y+y*sourceRect.w);
        color=vec4(texture(movie,p).rgb,1.);return;
    }
    if(offset==0.){color=vec4(texture(movie,vec2(uv.x,y)).rgb,1.);return;}
    float border=smoothstep(0.,.045,min(uv.x,1.-uv.x));
    float conv=convBase*border;
    float absOff=abs(offset);
    float depthTexel=1./float(textureSize(depthMap,0).x);
    // Exact Banach-contractive inverse of forward warp x_eye = x - offset*(d(x)-0.5-conv).
    // Since |offset * dd/dx| <= 0.36 < 1 everywhere, 4 steps converge cleanly with zero
    // oscillation, keeping foreground subjects at 100% of their true 2D width in both eyes.
    float x=uv.x;
    for(int it=0;it<4;it++){
        float di=texture(depthMap,vec2(clamp(x,0.,1.),y)).r;
        x=uv.x+offset*(di-.5-conv);
    }
    float d=sharpDepth(clamp(x,0.,1.),y,depthTexel);
    float finalX=uv.x+offset*(d-.5-conv);
    float clampedX=clamp(finalX,0.,1.);
    float outside=abs(finalX-clampedX);
    float edgeWidth=max(absOff*.75,.001);
    float safe=smoothstep(0.,edgeWidth,outside);
    vec3 warped=sampleSharp(vec2(clampedX,y));
    vec3 original=texture(movie,vec2(uv.x,y)).rgb;
    color=vec4(mix(warped,original,safe),1.);
}
)glsl");
        intermediate=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,DA,DB,F,R;
uniform int mid;
uniform float offset,convBase;
uniform int eye;
in vec2 uv;out vec4 color;
float midDepth(vec2 q,vec2 delta){
    return .5*(texture(DA,clamp(q-delta,0.,1.)).r+texture(DB,clamp(q+delta,0.,1.)).r);
}
vec3 midRgb(vec2 q,vec2 delta){
    return .5*(texture(A,clamp(q-delta,0.,1.)).rgb+texture(B,clamp(q+delta,0.,1.)).rgb);
}
float sharpDepthMid(float u,float y,float texel,vec2 delta){
    vec2 q0=vec2(u,y);
    vec3 c0=midRgb(q0,delta);
    float d0=midDepth(q0,delta);
    vec2 qL=vec2(clamp(u-texel,0.,1.),y),qR=vec2(clamp(u+texel,0.,1.),y);
    vec3 cL=midRgb(qL,delta),cR=midRgb(qR,delta);
    float dL=midDepth(qL,delta),dR=midDepth(qR,delta);
    vec3 diffL=cL-c0,diffR=cR-c0;
    float wL=exp(-dot(diffL,diffL)*20.);
    float wR=exp(-dot(diffR,diffR)*20.);
    return (d0+wL*dL+wR*dR)/(1.+wL+wR);
}
vec3 midRgbSharp(vec2 q,vec2 delta){
    vec2 px=1.0/vec2(textureSize(A,0));
    vec3 c=midRgb(q,delta);
    vec3 l=midRgb(clamp(q-vec2(px.x,0.),0.,1.),delta);
    vec3 r=midRgb(clamp(q+vec2(px.x,0.),0.,1.),delta);
    vec3 t=midRgb(clamp(q-vec2(0.,px.y),0.,1.),delta);
    vec3 b=midRgb(clamp(q+vec2(0.,px.y),0.,1.),delta);
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    vec3 avg=0.25*(l+r+t+b);
    return clamp(c+0.55*(c-avg),mn,mx);
}
void main(){
    // drawMid renders one eye per viewport, so uv spans that eye only.
    vec2 p=vec2(uv.x,1.-uv.y);
    float s=eye==0?-offset:offset;
    float border=smoothstep(0.,.045,min(p.x,1.-p.x));
    float conv=convBase*border;
    float absOff=abs(s);
    float depthTexel=1./float(textureSize(DA,0).x);
    if(mid==0){
        float d=texture(DA,p).r;
        float wx=p.x+s*(d-.5-conv);
        float cx=clamp(wx,0.,1.);
        float safe=smoothstep(0.,max(absOff*.75,.001),abs(wx-cx));
        color=mix(texture(A,vec2(cx,p.y)),texture(A,p),safe);
        return;
    }
    vec2 delta=(texture(F,p).rg-texture(R,p).rg)*.25/vec2(960.,536.);
    // Identical 4-step Banach-contractive inverse warp so interpolated and native
    // frames preserve 100% of true 2D foreground width and fuse identically.
    float x=p.x;
    for(int it=0;it<4;it++){
        float di=midDepth(vec2(clamp(x,0.,1.),p.y),delta);
        x=p.x+s*(di-.5-conv);
    }
    float d=sharpDepthMid(clamp(x,0.,1.),p.y,depthTexel,delta);
    float wx=p.x+s*(d-.5-conv);
    float cx=clamp(wx,0.,1.);
    float safe=smoothstep(0.,max(absOff*.75,.001),abs(wx-cx));
    vec3 warped=midRgbSharp(vec2(cx,p.y),delta);
    vec3 unwarped=midRgb(p,delta);
    color=vec4(mix(warped,unwarped,safe),1.);
}
)glsl");
        meshCompStereo=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D movie,depthMap,eyeDepth;
uniform float offset,convBase;
in vec2 uv;
out vec4 color;
vec3 holeBg(float y){
    float dir=sign(offset);
    float ds[8];
    float us[8];
    float dBg=1.0;
    for(int k=0;k<8;k++){
        float uk=clamp(uv.x+dir*(0.006+float(k)*0.0055),0.0,1.0);
        us[k]=uk;
        ds[k]=texture(depthMap,vec2(uk,y)).r;
        dBg=min(dBg,ds[k]);
    }
    vec3 acc=vec3(0.0);
    float wSum=0.0;
    for(int k=0;k<8;k++){
        float dd=max(0.0,ds[k]-dBg);
        float w=exp(-dd*65.0)*exp(-float(k)*0.55);
        float uSample=clamp(us[k]+dir*0.004,0.0,1.0);
        acc+=texture(movie,vec2(uSample,y)).rgb*w;
        wSum+=w;
    }
    return acc/max(wSum,1e-5);
}
void main(){
    float y=1.-uv.y;
    float border=smoothstep(0.,0.045,min(uv.x,1.-uv.x));
    vec2 tx=vec2(1.5/640.0,1.5/360.0);
    float sumD=0.0,sumW=0.0;
    float dHi=0.0,dLo=1.0;
    for(int dy=-1;dy<=1;dy++){
        float wy=(dy==0)?2.0:1.0;
        for(int dx=-1;dx<=1;dx++){
            float w=wy*((dx==0)?2.0:1.0);
            float td=texture(eyeDepth,clamp(uv+vec2(float(dx),float(dy))*tx,0.0,1.0)).r;
            sumD+=td*w;
            sumW+=w;
            dHi=max(dHi,td);
            dLo=min(dLo,td);
        }
    }
    float dSmooth=sumD/sumW;
    float dir=sign(offset);
    float dL=texture(eyeDepth,clamp(uv-vec2(2.5/640.0,0.0),0.0,1.0)).r;
    float dR=texture(eyeDepth,clamp(uv+vec2(2.5/640.0,0.0),0.0,1.0)).r;
    float disoccSlope=-dir*(dR-dL);
    float wHole=smoothstep(0.035,0.12,disoccSlope);
    vec3 meshCol;
    if(wHole>0.999){
        meshCol=holeBg(y);
    }else{
        if(dHi-dLo>0.12 && disoccSlope<=0.035){
            float fgU=clamp(uv.x+offset*(dHi-0.5-convBase)*border,0.0,1.0);
            float bgU=clamp(uv.x+offset*(dLo-0.5-convBase)*border,0.0,1.0);
            float wFg=clamp((dSmooth-dLo)/max(dHi-dLo,0.01),0.0,1.0);
            meshCol=mix(texture(movie,vec2(bgU,y)).rgb,texture(movie,vec2(fgU,y)).rgb,wFg);
        }else{
            float srcU=clamp(uv.x+offset*(dSmooth-0.5-convBase)*border,0.0,1.0);
            meshCol=texture(movie,vec2(srcU,y)).rgb;
        }
        if(wHole>0.001){
            meshCol=mix(meshCol,holeBg(y),wHole);
        }
    }
    color=vec4(meshCol,1.0);
}
)glsl");
        meshCompMid=program(R"glsl(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D A,B,DA,DB,F,R,eyeDepth;
uniform float offset,convBase;
uniform int eye;
in vec2 uv;
out vec4 color;
vec2 flowAt(vec2 q){return (texture(F,q).rg-texture(R,q).rg)*.25/vec2(960.,536.);}
float midDepth(vec2 q){
    vec2 dl=flowAt(q);
    return .5*(texture(DA,clamp(q-dl,0.,1.)).r+texture(DB,clamp(q+dl,0.,1.)).r);
}
vec3 midRgb(vec2 q){
    vec2 dl=flowAt(q);
    return .5*(texture(A,clamp(q-dl,0.,1.)).rgb+texture(B,clamp(q+dl,0.,1.)).rgb);
}
vec3 holeBg(float y,float s){
    float dir=sign(s);
    vec2 dl=flowAt(vec2(uv.x,y));
    float ds[8];
    float us[8];
    float dBg=1.0;
    for(int k=0;k<8;k++){
        float uk=clamp(uv.x+dir*(0.006+float(k)*0.0055),0.0,1.0);
        us[k]=uk;
        vec2 q=vec2(uk,y);
        ds[k]=.5*(texture(DA,clamp(q-dl,0.,1.)).r+texture(DB,clamp(q+dl,0.,1.)).r);
        dBg=min(dBg,ds[k]);
    }
    vec3 acc=vec3(0.0);
    float wSum=0.0;
    for(int k=0;k<8;k++){
        float dd=max(0.0,ds[k]-dBg);
        float w=exp(-dd*65.0)*exp(-float(k)*0.55);
        vec2 q=vec2(clamp(us[k]+dir*0.004,0.0,1.0),y);
        acc+=.5*(texture(A,clamp(q-dl,0.,1.)).rgb+texture(B,clamp(q+dl,0.,1.)).rgb)*w;
        wSum+=w;
    }
    return acc/max(wSum,1e-5);
}
void main(){
    float y=1.-uv.y;
    float s=eye==0?-offset:offset;
    float border=smoothstep(0.,0.045,min(uv.x,1.-uv.x));
    vec2 tx=vec2(1.5/640.0,1.5/360.0);
    float sumD=0.0,sumW=0.0;
    float dHi=0.0,dLo=1.0;
    for(int dy=-1;dy<=1;dy++){
        float wy=(dy==0)?2.0:1.0;
        for(int dx=-1;dx<=1;dx++){
            float w=wy*((dx==0)?2.0:1.0);
            float td=texture(eyeDepth,clamp(uv+vec2(float(dx),float(dy))*tx,0.0,1.0)).r;
            sumD+=td*w;
            sumW+=w;
            dHi=max(dHi,td);
            dLo=min(dLo,td);
        }
    }
    float dSmooth=sumD/sumW;
    float dir=sign(s);
    float dL=texture(eyeDepth,clamp(uv-vec2(2.5/640.0,0.0),0.0,1.0)).r;
    float dR=texture(eyeDepth,clamp(uv+vec2(2.5/640.0,0.0),0.0,1.0)).r;
    float disoccSlope=-dir*(dR-dL);
    float wHole=smoothstep(0.035,0.12,disoccSlope);
    vec3 meshCol;
    if(wHole>0.999){
        meshCol=holeBg(y,s);
    }else{
        if(dHi-dLo>0.12 && disoccSlope<=0.035){
            float fgU=clamp(uv.x+s*(dHi-0.5-convBase)*border,0.0,1.0);
            float bgU=clamp(uv.x+s*(dLo-0.5-convBase)*border,0.0,1.0);
            float wFg=clamp((dSmooth-dLo)/max(dHi-dLo,0.01),0.0,1.0);
            meshCol=mix(midRgb(vec2(bgU,y)),midRgb(vec2(fgU,y)),wFg);
        }else{
            float srcU=clamp(uv.x+s*(dSmooth-0.5-convBase)*border,0.0,1.0);
            meshCol=midRgb(vec2(srcU,y));
        }
        if(wHole>0.001){
            meshCol=mix(meshCol,holeBg(y,s),wHole);
        }
    }
    color=vec4(meshCol,1.0);
}
)glsl");
        meshStereo=program(R"glsl(#version 300 es
precision highp float;
precision highp int;
in float vDepth;
out vec4 color;
void main(){
    color=vec4(vDepth,1.0,0.0,1.0);
}
)glsl",R"glsl(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D depthMap;
uniform float offset,convBase;
out float vDepth;
void main(){
    int ix=gl_VertexID%385;
    int iy=gl_VertexID/385;
    float u=float(ix)/384.0;
    float v=float(iy)/224.0;
    float yTex=1.0-v;
    float d=texture(depthMap,vec2(u,yTex)).r;
    float border=smoothstep(0.0,0.045,min(u,1.0-u));
    float screenX=u-offset*(d-0.5-convBase)*border;
    vDepth=d;
    float z=clamp(1.0-2.0*d,-0.999,0.999);
    gl_Position=vec4(screenX*2.0-1.0,v*2.0-1.0,z,1.0);
}
)glsl");
        meshMid=program(R"glsl(#version 300 es
precision highp float;
precision highp int;
in float vDepth;
out vec4 color;
void main(){
    color=vec4(vDepth,1.0,0.0,1.0);
}
)glsl",R"glsl(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D DA,DB,F,R;
uniform float offset,convBase;
uniform int eye;
out float vDepth;
void main(){
    int ix=gl_VertexID%385;
    int iy=gl_VertexID/385;
    float u=float(ix)/384.0;
    float v=float(iy)/224.0;
    float yTex=1.0-v;
    vec2 p=vec2(u,yTex);
    vec2 delta=(texture(F,p).rg-texture(R,p).rg)*.25/vec2(960.,536.);
    float d=.5*(texture(DA,clamp(p-delta,0.,1.)).r+texture(DB,clamp(p+delta,0.,1.)).r);
    float s=eye==0?-offset:offset;
    float border=smoothstep(0.0,0.045,min(u,1.0-u));
    float screenX=u-s*(d-0.5-convBase)*border;
    vDepth=d;
    float z=clamp(1.0-2.0*d,-0.999,0.999);
    gl_Position=vec4(screenX*2.0-1.0,v*2.0-1.0,z,1.0);
}
)glsl");
        auto uniform=[](GLuint p,const char* name){return glGetUniformLocation(p,name);};
        reduceTransform=uniform(reduce,"transform");reduceMovie=uniform(reduce,"movie");
        reduce2dSrc=uniform(reduce2d,"src");lumaSrc=uniform(luma,"src");
        stereoTransform=uniform(stereo,"transform");stereoMovie=uniform(stereo,"movie");
        stereoDepth=uniform(stereo,"depthMap");stereoOffset=uniform(stereo,"offset");
        stereo2dMovie=uniform(stereo2d,"movie");stereo2dDepth=uniform(stereo2d,"depthMap");
        stereo2dOffset=uniform(stereo2d,"offset");stereo2dConv=uniform(stereo2d,"convBase");
        stereo2dSbs=uniform(stereo2d,"sbs");
        stereo2dEye=uniform(stereo2d,"eye");stereo2dRect=uniform(stereo2d,"sourceRect");
        const char* samplerNames[]={"A","B","DA","DB","F","R"};
        for(int i=0;i<6;i++){
            intermediateSamplers[i]=uniform(intermediate,samplerNames[i]);
            meshCompMidSamplers[i]=uniform(meshCompMid,samplerNames[i]);
            meshMidSamplers[i]=uniform(meshMid,samplerNames[i]);
        }
        intermediateMid=uniform(intermediate,"mid");intermediateOffset=uniform(intermediate,"offset");
        intermediateConv=uniform(intermediate,"convBase");
        intermediateEye=uniform(intermediate,"eye");
        meshCompStereoMovie=uniform(meshCompStereo,"movie");meshCompStereoDepth=uniform(meshCompStereo,"depthMap");
        meshCompStereoEyeDepth=uniform(meshCompStereo,"eyeDepth");
        meshCompStereoOffset=uniform(meshCompStereo,"offset");meshCompStereoConv=uniform(meshCompStereo,"convBase");
        meshCompMidEyeDepth=uniform(meshCompMid,"eyeDepth");
        meshCompMidOffset=uniform(meshCompMid,"offset");meshCompMidConv=uniform(meshCompMid,"convBase");
        meshCompMidEye=uniform(meshCompMid,"eye");
        meshStereoDepth=uniform(meshStereo,"depthMap");
        meshStereoOffset=uniform(meshStereo,"offset");meshStereoConv=uniform(meshStereo,"convBase");
        meshStereoInvW=uniform(meshStereo,"invW");
        meshMidOffset=uniform(meshMid,"offset");meshMidConv=uniform(meshMid,"convBase");
        meshMidEye=uniform(meshMid,"eye");meshMidInvW=uniform(meshMid,"invW");
        eyeDepthTex=makeTexture(kEyeDepthW,kEyeDepthH);
        grayDepth=uniform(gray,"depthMap");grayPx=uniform(gray,"px");grayInverse=uniform(gray,"inverse");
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
        app.interpolationAvailable=motionReady;
        LOGI("INTERPOLATE capability=%d block=%dx%d",motionReady?1:0,bx,by);
        LOGI("INTERPOLATE active=%d requested=%d capability=%d",
             (app.interpolate&&motionReady)?1:0,app.interpolate?1:0,motionReady?1:0);
        // Keep two source/depth slots even when the motion extension is not
        // available. The asynchronous readback pipeline uses the slots for a
        // one-frame queue in both 2D and interpolated modes.
        for(int i=0;i<2;i++){
            rgb[i]=makeTexture(1920,1080);
            // depthCopy is sized to the active model by ensureDepth().
            if(motionReady){
                lum[i]=makeTexture(960,536,GL_R8);
                motionMap[i]=makeTexture(120,67,GL_RGBA16F);
            }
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
        for(auto& frame:app.frames){
            if(frame.fence)glDeleteSync(frame.fence);
            if(frame.consumerFence)glDeleteSync(frame.consumerFence);
            glDeleteTextures(1,&frame.tex);
        }
        glDeleteFramebuffers(1,&fbo);
        if(eyeDepthTex)glDeleteTextures(1,&eyeDepthTex);
        if(meshDepthRb)glDeleteRenderbuffers(1,&meshDepthRb);
        if(meshFbo)glDeleteFramebuffers(1,&meshFbo);
        if(meshIbo)glDeleteBuffers(1,&meshIbo);
        if(meshVao)glDeleteVertexArrays(1,&meshVao);
        glDeleteTextures(1,&photoTexture);
        glDeleteProgram(reduce);glDeleteProgram(reduce2d);glDeleteProgram(luma);glDeleteProgram(stereo);
        glDeleteProgram(stereo2d);glDeleteProgram(intermediate);glDeleteProgram(meshCompStereo);glDeleteProgram(meshCompMid);glDeleteProgram(meshStereo);glDeleteProgram(meshMid);glDeleteProgram(gray);
    }
    void use(GLuint shader,GLint transformLoc,GLint movieLoc) {
        glUseProgram(shader);
        glUniformMatrix4fv(transformLoc,1,GL_FALSE,transform);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_EXTERNAL_OES,input);
        glUniform1i(movieLoc,0);
    }
    void ensureFrame(Frame& frame,int W){
        const int H=videoHeight(W);
        if(frame.width==W&&frame.tex)return;
        if(frame.tex)glDeleteTextures(1,&frame.tex);
        frame.tex=makeTexture(2*W,H);frame.width=W;
    }
    void attachMesh(GLuint tex,int w,int h){
        if(!meshDepthRb)glGenRenderbuffers(1,&meshDepthRb);
        if(meshRbW!=w||meshRbH!=h){
            glBindRenderbuffer(GL_RENDERBUFFER,meshDepthRb);
            glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT24,w,h);
            glBindRenderbuffer(GL_RENDERBUFFER,0);
            meshRbW=w;meshRbH=h;
        }
        glBindFramebuffer(GL_FRAMEBUFFER,meshFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,meshDepthRb);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"incomplete mesh framebuffer");
    }
    void reduceSource(Zip& zip,GLuint source){
        attach(fbo,zip.small);
        glUseProgram(reduce2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(reduce2dSrc,0);
        glViewport(0,0,zip.w,zip.h);glDrawArrays(GL_TRIANGLES,0,3);
    }
    bool uploadPhoto(uint64_t serial){
        std::lock_guard lock(app.photoMutex);
        if(serial==0||app.photoWidth<=0||app.photoHeight<=0||app.photoPixels.empty())return false;
        if(serial==photoUploaded)return true;
        const int w=app.photoWidth,h=app.photoHeight;
        if(photoTexture==0||photoW!=w||photoH!=h){
            if(photoTexture)glDeleteTextures(1,&photoTexture);
            photoTexture=makeTexture(w,h);photoW=w;photoH=h;
        }
        glBindTexture(GL_TEXTURE_2D,photoTexture);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,app.photoPixels.data());
        glPixelStorei(GL_UNPACK_ALIGNMENT,4);
        photoUploaded=serial;
        return true;
    }
    bool queueCapture(Zip& zip,int sourceIndex,int64_t pts,const Clock::time_point& started,
                      bool temporalCandidate){
        if(pending.valid)return false;
        reduceSource(zip,rgb[sourceIndex]);
        const int rgba=rgbaReadback.issue(0,0,zip.w,zip.h,GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.size());
        if(rgba<0)return false;
        pending.clear();
        pending.valid=true;pending.zip=&zip;pending.sourceIndex=sourceIndex;
        pending.timestamp=pts;pending.started=started;pending.rgbaToken=rgba;
        pending.temporalCandidate=temporalCandidate;
        if(temporalCandidate){
            attach(fbo,motionMap[0]);
            pending.motionToken[0]=motionReadback.issue(0,0,120,67,GL_RGBA,GL_HALF_FLOAT,
                pending.motionForward.size()*sizeof(uint16_t));
            attach(fbo,motionMap[1]);
            pending.motionToken[1]=motionReadback.issue(0,0,120,67,GL_RGBA,GL_HALF_FLOAT,
                pending.motionReverse.size()*sizeof(uint16_t));
            if(pending.motionToken[0]<0||pending.motionToken[1]<0){
                rgbaReadback.cancel(pending.rgbaToken);
                motionReadback.cancel(pending.motionToken[0]);
                motionReadback.cancel(pending.motionToken[1]);
                pending.clear();
                return false;
            }
        }
        return true;
    }
    bool motionCut(const std::vector<uint16_t>& a,const std::vector<uint16_t>& b){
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
    bool pollCapture(float aspect,float shift,double& aiMs,double& ncnnMs,double& motionMs,double& dispMs,bool& cut){
        if(!pending.valid||!pending.zip)return false;
        Zip& zip=*pending.zip;
        if(!pending.rgbaReady){
            if(!rgbaReadback.poll(pending.rgbaToken,zip.rgba.data(),zip.rgba.size()))return false;
            pending.rgbaReady=true;
        }
        if(pending.temporalCandidate&&!pending.motionReady){
            if(!pending.motionTokenReady[0]){
                if(!motionReadback.poll(pending.motionToken[0],pending.motionForward.data(),
                                        pending.motionForward.size()*sizeof(uint16_t)))return false;
                pending.motionTokenReady[0]=true;
            }
            if(!pending.motionTokenReady[1]){
                if(!motionReadback.poll(pending.motionToken[1],pending.motionReverse.data(),
                                        pending.motionReverse.size()*sizeof(uint16_t)))return false;
                pending.motionTokenReady[1]=true;
            }
            pending.motionReady=true;
        }
        const auto t=Clock::now();
        cut=pending.temporalCandidate&&motionCut(pending.motionForward,pending.motionReverse);
        if(cut)zip.history=false;
        const bool useMotion=pending.temporalCandidate&&!cut;
        const auto tNcnn=Clock::now();
        zip.infer(useMotion);
        ncnnMs=millis(tNcnn);
        motionMs=0;
        if(useMotion){
            const auto tMot=Clock::now();
            std::copy(pending.motionReverse.begin(),pending.motionReverse.end(),zip.motionPixels.begin());
            zip.blendMotion();
            motionMs=millis(tMot);
        }
        // spaceDepth is the user's total disparity gain. Keep the depth curve
        // fixed here so the same control cannot amplify both the curve and
        // the eye baseline.
        const auto tDisp=Clock::now();
        const float* data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,shift,aspect,1.f,zip.rgba.data());
        dispMs=millis(tDisp);
        glBindTexture(GL_TEXTURE_2D,zip.depth);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,zip.w,zip.h,GL_RED,GL_FLOAT,data);
        aiMs=millis(t);
        return true;
    }
    void copyLuma(GLuint source,GLuint target){
        attach(fbo,target);glUseProgram(luma);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(lumaSrc,0);
        glViewport(0,0,960,536);glDrawArrays(GL_TRIANGLES,0,3);
    }
    void copyDepth(GLuint source,GLuint target,int w,int h){
        attach(fbo,source);glBindTexture(GL_TEXTURE_2D,target);
        glCopyTexSubImage2D(GL_TEXTURE_2D,0,0,0,0,0,w,h);
    }
    void ensureDepth(int w,int h){
        if(depthW==w&&depthH==h)return;
        for(int i=0;i<2;i++){
            if(depthCopy[i])glDeleteTextures(1,&depthCopy[i]);
            depthCopy[i]=makeTexture(w,h,GL_R16F);
        }
        depthW=w;depthH=h;
    }
    void draw2d(Frame& frame,GLuint source,GLuint depthTex,int W,float aspect,int strength,
                int baseline,int inspection,int spaceDepth=100,bool sbs=false,float convBase=0.06f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=eyeShift(strength,baseline)*std::clamp(spaceDepth,75,135)/100.f;
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        const bool useMesh=false;
        if(useMesh){
            const float safeConv=std::min(convBase,0.0044f/shift);
            attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
            for(int i=0;i<2;i++){
                const float eyeOff=(i?1.f:-1.f)*shift;
                // Pass 1: forward-project 384x224 Z-buffered depth into 480x270 eyeDepthTex.
                attachMesh(eyeDepthTex,kEyeDepthW,kEyeDepthH);
                glViewport(0,0,kEyeDepthW,kEyeDepthH);
                glEnable(GL_DEPTH_TEST);glDepthFunc(GL_LESS);glDepthMask(GL_TRUE);
                glEnable(GL_CULL_FACE);glCullFace(GL_BACK);glFrontFace(GL_CCW);
                glClearDepthf(1.0f);glClearColor(0,0,0,1);
                glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
                glUseProgram(meshStereo);
                glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
                glUniform1i(meshStereoDepth,1);
                glUniform1f(meshStereoOffset,eyeOff);
                glUniform1f(meshStereoConv,safeConv);
                glUniform1f(meshStereoInvW,1.f/float(kEyeDepthW));
                glBindVertexArray(meshVao);
                glDrawElements(GL_TRIANGLES,meshIndexCount,GL_UNSIGNED_INT,nullptr);
                glBindVertexArray(0);
                glDisable(GL_CULL_FACE);
                glDisable(GL_DEPTH_TEST);
                // Pass 2: full-res 2400x1350 anti-aliased composite using projected eyeDepthTex.
                attach(fbo,frame.tex);
                glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
                glUseProgram(meshCompStereo);
                glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
                glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
                glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,eyeDepthTex);
                glUniform1i(meshCompStereoMovie,0);
                glUniform1i(meshCompStereoDepth,1);
                glUniform1i(meshCompStereoEyeDepth,2);
                glUniform1f(meshCompStereoOffset,eyeOff);
                glUniform1f(meshCompStereoConv,safeConv);
                glDrawArrays(GL_TRIANGLES,0,3);
            }
        }else{
            attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(stereo2d);
            glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
            glUniform1i(stereo2dMovie,0);
            glUniform1i(stereo2dDepth,1);
            const float safeConv=shift>1.e-5f?std::min(convBase,0.0044f/shift):0.f;
            glUniform1f(stereo2dConv,safeConv);
            glUniform1i(stereo2dSbs,sbs?1:0);
            const float sourceAspect=sbs?aspect*2.f:aspect;
            const float canvasAspect=16.f/9.f;
            const float sourceW=std::min(1.f,sourceAspect/canvasAspect);
            const float sourceH=std::min(1.f,canvasAspect/sourceAspect);
            glUniform4f(stereo2dRect,(1.f-sourceW)*.5f,(1.f-sourceH)*.5f,sourceW,sourceH);
            for(int i=0;i<2;i++){glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
                glUniform1i(stereo2dEye,i);
                glUniform1f(stereo2dOffset,(i?1.f:-1.f)*shift);
                glDrawArrays(GL_TRIANGLES,0,3);}
        }
        if(inspection&&!sbs){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glUseProgram(gray);glUniform1i(grayDepth,1);
            glUniform2f(grayPx,float(dw),float(dh));
            glUniform1f(grayInverse,shift>0.f?1.f/Disparity::Exponent:0.f);
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glcheck("interpolated source frame");
    }
    void drawMid(Frame& frame,GLuint A,GLuint B,GLuint DA,GLuint DB,GLuint F,GLuint R,
                 int W,float aspect,int strength,int baseline,int inspection,int spaceDepth=100,float convBase=0.06f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=eyeShift(strength,baseline)*std::clamp(spaceDepth,75,135)/100.f;
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        GLuint ids[]={A,B,DA,DB,F,R};
        if(false && shift>0.f){
            const float safeConv=std::min(convBase,0.0044f/shift);
            attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
            for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);}
            for(int i=0;i<2;i++){
                // Pass 1: forward-project 384x224 Z-buffered mid-frame depth into 480x270 eyeDepthTex.
                attachMesh(eyeDepthTex,kEyeDepthW,kEyeDepthH);
                glViewport(0,0,kEyeDepthW,kEyeDepthH);
                glEnable(GL_DEPTH_TEST);glDepthFunc(GL_LESS);glDepthMask(GL_TRUE);
                glEnable(GL_CULL_FACE);glCullFace(GL_BACK);glFrontFace(GL_CCW);
                glClearDepthf(1.0f);glClearColor(0,0,0,1);
                glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
                glUseProgram(meshMid);
                for(int k=0;k<6;k++) if(meshMidSamplers[k]>=0) glUniform1i(meshMidSamplers[k],k);
                glUniform1f(meshMidOffset,shift);
                glUniform1f(meshMidConv,safeConv);
                glUniform1i(meshMidEye,i);
                glUniform1f(meshMidInvW,1.f/float(kEyeDepthW));
                glBindVertexArray(meshVao);
                glDrawElements(GL_TRIANGLES,meshIndexCount,GL_UNSIGNED_INT,nullptr);
                glBindVertexArray(0);
                glDisable(GL_CULL_FACE);
                glDisable(GL_DEPTH_TEST);
                // Pass 2: full-res 2400x1350 anti-aliased composite using projected eyeDepthTex.
                attach(fbo,frame.tex);
                glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
                glUseProgram(meshCompMid);
                for(int k=0;k<6;k++) if(meshCompMidSamplers[k]>=0) glUniform1i(meshCompMidSamplers[k],k);
                glActiveTexture(GL_TEXTURE6);glBindTexture(GL_TEXTURE_2D,eyeDepthTex);
                glUniform1i(meshCompMidEyeDepth,6);
                glUniform1f(meshCompMidOffset,shift);
                glUniform1f(meshCompMidConv,safeConv);
                glUniform1i(meshCompMidEye,i);
                glDrawArrays(GL_TRIANGLES,0,3);
            }
        }else{
            attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(intermediate);
            for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);
                glUniform1i(intermediateSamplers[k],k);}
            glUniform1i(intermediateMid,1);
            glUniform1f(intermediateOffset,shift);
            const float safeConv=shift>1.e-5f?std::min(convBase,0.0044f/shift):0.f;
            glUniform1f(intermediateConv,safeConv);
            for(int i=0;i<2;i++){glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);glUniform1i(intermediateEye,i);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        if(inspection){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,DB);
            glUseProgram(gray);glUniform1i(grayDepth,1);
            glUniform2f(grayPx,float(dw),float(dh));
            glUniform1f(grayInverse,shift>0.f?1.f/Disparity::Exponent:0.f);
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glcheck("interpolated midpoint");
    }
    int reserveFrame(){
        for(;;){
            if(app.quit)return -1;
            {
                std::lock_guard lock(app.frameMutex);
                const uint64_t p=app.produced.load();
                const uint64_t consumed=app.consumed.load();
                for(int i=0;i<int(app.frames.size());i++){
                    int slot=int((p+i)%app.frames.size());
                    const uint64_t id=app.frames[slot].id;
                    if((id==0||id<=consumed)&&slot!=app.reading){
                        if(app.frames[slot].fence){
                            glDeleteSync(app.frames[slot].fence);
                            app.frames[slot].fence=nullptr;
                        }
                        if(app.frames[slot].consumerFence){
                            // The compositor has finished copying this frame
                            // only after its consumer fence signals. Keep the
                            // wait on the GPU so the worker never blocks the
                            // XR thread with a CPU-side glFinish.
                            glWaitSync(app.frames[slot].consumerFence,0,GL_TIMEOUT_IGNORED);
                            glDeleteSync(app.frames[slot].consumerFence);
                            app.frames[slot].consumerFence=nullptr;
                        }
                        return slot;
                    }
                }
            }
            std::this_thread::sleep_for(500us);
        }
    }
    bool publish(Frame& frame,int slot,int stream,int mode,int strength,int64_t pts,
                 uint64_t& count,const Clock::time_point& started){
        if(app.quit)return false;
        frame.stream=stream;frame.mode=mode;frame.strength=strength;
        frame.timestamp=pts;frame.id=++count;frame.latchedAt=started;
        if(frame.fence)glDeleteSync(frame.fence);
        frame.fence=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        {std::lock_guard lock(app.frameMutex);app.latest=slot;app.produced=frame.id;}
        return true;
    }
    uint32_t photoHash(GLuint source){
        attach(fbo,source);
        std::array<unsigned char,16*16*4> pixels{};
        glReadPixels(0,0,16,16,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        uint32_t hash=2166136261u;
        for(unsigned char v:pixels){hash^=v;hash*=16777619u;}
        return hash;
    }
    static float halfValue(uint16_t h){
        const int s=(h>>15)&1,e=(h>>10)&31,m=h&1023;
        if(e==0)return (s?-1.f:1.f)*std::ldexp(float(m),-24);
        if(e==31)return m?0.f:((s?-1.f:1.f)*INFINITY);
        return (s?-1.f:1.f)*std::ldexp(float(1024+m),e-25);
    }
    void run() {
        int lastStream=-1,lastEpoch=-1,lastStrength=-1,lastMode=-1,lastBaseline=-1,lastSpaceDepth=-1,lastWidth=-1,lastInspect=-1,lastVideoSbs=-1;
        uint64_t count=0,got=0,serial=0;
        int64_t timestamp=0,previousPts=0,sourcePeriod=0;
        bool latched=false,havePrevious=false,lastInterpolation=false;
        int previousIndex=-1;
        auto stats=Clock::now();
        double inferTotal=0,ncnnTotal=0,motionTotal=0,dispTotal=0,work=0,maxMs=0;
        int frames=0,inferred=0,skips=0,pboMiss=0;
        while(!app.quit){
            std::unique_lock lock(app.workMutex);
            const auto wakePeriod=pending.valid?1ms:100ms;
            const bool woke=app.cv.wait_for(lock,wakePeriod,[&]{
                return app.quit||app.signaled.load()!=got||app.revision.load()!=serial;
            });
            lock.unlock();
            if(app.quit)break;
            const auto rev=app.revision.load(), signal=app.signaled.load();
            bool changed=rev!=serial;
            bool signalFresh=signal!=got;
            if(!woke&&!pending.valid)continue;
            serial=rev;
            int stream=app.stream,mode=app.mode,strength=app.strength,epoch=app.epoch;
            int baseline=app.baseline,spaceDepth=app.spaceDepth,W=app.renderWidth;
            bool interpolation=app.interpolate&&motionReady;
            bool videoSbs=app.videoSbs.load();
            bool sourceChanged=stream!=lastStream||epoch!=lastEpoch;
            bool reset=sourceChanged||mode!=lastMode||strength!=lastStrength||
                baseline!=lastBaseline||spaceDepth!=lastSpaceDepth||W!=lastWidth||
                interpolation!=lastInterpolation||int(videoSbs)!=lastVideoSbs;
            if(interpolation!=lastInterpolation)
                LOGI("INTERPOLATE active=%d requested=%d capability=%d",interpolation?1:0,app.interpolate?1:0,motionReady?1:0);
            int inspect=app.inspection;
            bool inspectionChanged=lastInspect!=inspect;
            lastInspect=inspect;
            if(reset){
                if(pending.valid){
                    rgbaReadback.cancel(pending.rgbaToken);
                    motionReadback.cancel(pending.motionToken[0]);
                    motionReadback.cancel(pending.motionToken[1]);
                    pending.clear();
                }
                z320->history=z384->history=z512->history=false;
                frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;stats=Clock::now();
                havePrevious=false;previousIndex=-1;sourcePeriod=0;app.outputPeriodNs=0;
            }
            lastStream=stream;lastEpoch=epoch;lastMode=mode;lastStrength=strength;
            lastBaseline=baseline;lastSpaceDepth=spaceDepth;lastWidth=W;lastInterpolation=interpolation;
            lastVideoSbs=videoSbs;
            if(stream==0){latched=false;continue;}

            // Photos are uploaded directly from the UI Bitmap. They bypass
            // SurfaceTexture entirely so selecting a second still cannot
            // reuse the producer's previous buffer.
            if(app.photoMode.load()){
                const uint64_t serial=app.photoSerial.load();
                if(changed||serial!=photoUploaded){
                    if(!uploadPhoto(serial))continue;
                    int slot=reserveFrame();if(slot<0)break;
                    auto& frame=app.frames[slot];
                    LOGI("PHOTO_FRAME stream=%d source=bitmap hash=%08x",stream,photoHash(photoTexture));
                    draw2d(frame,photoTexture,0,W,app.aspect.load(),app.photoSbs.load()?strength:0,
                        baseline,inspect,spaceDepth,app.photoSbs.load());
                    if(!publish(frame,slot,stream,mode,strength,++photoTimestamp,count,Clock::now()))break;
                    frames++;
                }
                continue;
            }

            // Complete the previous source only after its PBO fences signal.
            // A timeout leaves it queued and never blocks this worker.
            if(pending.valid){
                double aiMs=0,ncnnMs=0,motionMs=0,dispMs=0; bool cut=false;
                const float aspect=app.aspect.load();
                const float shift=eyeShift(strength,baseline)*spaceDepth/100.f;
                if(!pollCapture(aspect,shift,aiMs,ncnnMs,motionMs,dispMs,cut)){
                    ++pboMiss;
                    std::this_thread::sleep_for(1ms);
                    continue;
                }
                Zip& pzip=*pending.zip;
                const int pi=pending.sourceIndex;
                const int64_t ppts=pending.timestamp;
                const bool temporal=interpolation&&pending.temporalCandidate&&!cut;
                ensureDepth(pzip.w,pzip.h);
                glBindTexture(GL_TEXTURE_2D,pzip.depth);
                copyDepth(pzip.depth,depthCopy[pi],pzip.w,pzip.h);
                auto started=pending.started;
                ++inferred;inferTotal+=aiMs;ncnnTotal+=ncnnMs;motionTotal+=motionMs;dispTotal+=dispMs;
                if(temporal&&havePrevious&&ppts>previousPts){
                    int slot=reserveFrame();if(slot<0)break;
                    auto& frame=app.frames[slot];
                    drawMid(frame,rgb[previousIndex],rgb[pi],depthCopy[previousIndex],depthCopy[pi],
                        motionMap[0],motionMap[1],W,aspect,strength,baseline,inspect,spaceDepth,pzip.convState);
                    if(!publish(frame,slot,stream,mode,strength,(previousPts+ppts)/2,count,started))break;
                    frames++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
                }
                if(cut&&havePrevious)LOGI("INTERPOLATE cut=1 motion=1 pts=%lld",(long long)ppts);
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[pi],depthCopy[pi],W,aspect,strength,baseline,inspect,spaceDepth,false,pzip.convState);
                if(!publish(frame,slot,stream,mode,strength,ppts,count,started))break;
                frames++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
                if(havePrevious&&ppts>previousPts){
                    const int64_t delta=ppts-previousPts;
                    sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=interpolation?std::max<int64_t>(1,sourcePeriod/2):sourcePeriod;
                }
                previousIndex=pi;previousPts=ppts;havePrevious=true;
                if(inspectionChanged||reset)
                    LOGI("DEPTH rendered=%d view=%d source=%dx%d",strength!=0||inspect,inspect,pzip.w,pzip.h);
                pending.clear();
            }

            if(!latched&&!signalFresh&&!changed)continue;
            bool fresh=false;
            if(signalFresh||changed){
                if(signalFresh){
                    skips+=signal>got?int(signal-got-1):0;
                    got=signal;
                    glActiveTexture(GL_TEXTURE0);
                    require(ASurfaceTexture_updateTexImage(texture)==0,"updateTexImage");
                    ASurfaceTexture_getTransformMatrix(texture,transform);
                    const int64_t now=ASurfaceTexture_getTimestamp(texture);
                    if(latched&&!reset&&now>0&&now==timestamp){
                        continue;
                    }
                    timestamp=now;latched=true;fresh=true;
                }else if(changed&&latched&&!sourceChanged){
                    // Settings revisions redraw the latched source through the
                    // same queue, avoiding a synchronous readback. Only a new
                    // stream or epoch invalidates the latched frame; mode,
                    // strength, baseline, space depth and interpolation changes
                    // while paused must redraw so the adjustment is visible.
                    fresh=true;
                }
            }
            if(!fresh)continue;
            bool preview=signalFresh&&app.preview.exchange(false);
            if(!app.playing&&!changed&&!preview)continue;
            if(!latched)continue;

            const int cur=previousIndex<0?0:(previousIndex+1)&1;
            attach(fbo,rgb[cur]);
            use(reduce,reduceTransform,reduceMovie);
            glViewport(0,0,1920,1080);glDrawArrays(GL_TRIANGLES,0,3);
            if(app.photoMode.load()){
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                LOGI("PHOTO_FRAME stream=%d source=%u hash=%08x",stream,cur,photoHash(rgb[cur]));
                draw2d(frame,rgb[cur],0,W,app.aspect.load(),app.photoSbs.load()?strength:0,baseline,inspect,spaceDepth,app.photoSbs.load());
                if(!publish(frame,slot,stream,mode,strength,timestamp,count,Clock::now()))break;
                frames++;
                continue;
            }
            // A full-SBS source already contains both eye views. Send it
            // through the low-latency split shader and skip mono depth and
            // interpolation, which would warp the two views as one image.
            if(videoSbs){
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[cur],0,W,app.aspect.load(),0,baseline,inspect,spaceDepth,true);
                if(!publish(frame,slot,stream,mode,0,timestamp,count,Clock::now()))break;
                frames++;
                if(havePrevious&&timestamp>previousPts){
                    const int64_t delta=timestamp-previousPts;
                    sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=sourcePeriod;
                }
                previousIndex=cur;previousPts=timestamp;havePrevious=true;
                continue;
            }
            // Pure 2D mode without depth inspection does not need ZipDepth inference.
            // Skip GPU readback and Vulkan inference entirely to save power and latency.
            if(strength==0 && inspect==0){
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[cur],0,W,app.aspect.load(),0,baseline,0,spaceDepth,false);
                if(!publish(frame,slot,stream,mode,0,timestamp,count,Clock::now()))break;
                frames++;
                if(havePrevious&&timestamp>previousPts){
                    const int64_t delta=timestamp-previousPts;
                    sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=sourcePeriod;
                }
                previousIndex=cur;previousPts=timestamp;havePrevious=true;
                continue;
            }
            bool temporalCandidate=interpolation&&havePrevious&&timestamp>previousPts;
            if(temporalCandidate){
                const int64_t delta=timestamp-previousPts;
                if(sourcePeriod>0&&delta>std::max<int64_t>(sourcePeriod*3/2,1)){
                    temporalCandidate=false;
                    Zip& z=mode==512?*z512:mode==384?*z384:*z320;
                    z.history=false;
                }else{
                    copyLuma(rgb[cur],lum[cur]);
                    estimate(lum[previousIndex],lum[cur],motionMap[0]);
                    estimate(lum[cur],lum[previousIndex],motionMap[1]);
                }
            }else if(interpolation){
                copyLuma(rgb[cur],lum[cur]);
            }
            Zip& zip=mode==512?*z512:mode==384?*z384:*z320;
            if(!queueCapture(zip,cur,timestamp,Clock::now(),temporalCandidate)){
                std::this_thread::sleep_for(1ms);
                continue;
            }
#if PILI_TEST
            if(changed&&!app.playing){
                LOGI("PAUSED_SAMPLE queued mode=%d level=%d pts=%lld",mode,strength,(long long)timestamp);
            }
#endif
            if(millis(stats)>3000){
                double dsum=0;
                for(float v:disparity.surface) dsum+=std::abs(v-.5f);
                const double dispMean=dsum/std::max<size_t>(size_t(1),disparity.surface.size())*
                    eyeShift(strength,baseline)*spaceDepth/100.f*W;
                LOGI("VIDEO stream=%d mode=%d level=%d frames=%d inferred=%d skipped=%d fps=%.2f avg=%.2f max=%.2f infer=%.2f ncnn=%.2f mot=%.2f dispMs=%.2f pts=%lld eye=%dx%d pbo=async misses=%d disp=%.2f",
                    stream,mode,strength,frames,inferred,skips,1000*frames/millis(stats),frames?work/frames:0,maxMs,
                    inferred?inferTotal/inferred:0,inferred?ncnnTotal/inferred:0,inferred?motionTotal/inferred:0,inferred?dispTotal/inferred:0,
                    (long long)timestamp,W,videoHeight(W),pboMiss,dispMean);
                stats=Clock::now();frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;
            }
        }
    }
};
