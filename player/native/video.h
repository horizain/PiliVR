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
    bool history=false;
    float loState=0.f,hiState=0.f,convState=0.075f,sceneScale=1.f;
    Zip(AAssetManager* assets,int width,int height,ncnn::PipelineCache* cache):w(width),h(height),n(w*h),
        rgba(n*4),smooth(n,.5f),lastLuma(n),previousDepth(n,.5f),previousLuma(n) {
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
        history=false;loState=hiState=0.f;sceneScale=1.f;
        LOGI("ZipDepth %dx%d Vulkan ready %.0f ms",w,h,millis(t));
    }
    ~Zip(){glDeleteTextures(1,&small);glDeleteTextures(1,&depth);}
    static float luma709(const uint8_t* p){
        return (0.2126f*p[0]+0.7152f*p[1]+0.0722f*p[2])*(1.f/255.f);
    }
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
        const float a=v[y0*width+x0]*(1.f-fx)+v[y0*width+x1]*fx;
        const float b=v[y1*width+x0]*(1.f-fx)+v[y1*width+x1]*fx;
        return a*(1.f-fy)+b*fy;
    }
    // Bilinear sampling of 120x67 QCOM half-float motion map (eliminates 8x8 macroblock tearing).
    static void sampleMotion(const std::vector<uint16_t>& map,float u,float v,float& ox,float& oy){
        constexpr int mw=120,mh=67;
        const float gx=std::clamp(u*mw-0.5f,0.f,float(mw-1));
        const float gy=std::clamp(v*mh-0.5f,0.f,float(mh-1));
        const int x0=int(gx),y0=int(gy),x1=std::min(x0+1,mw-1),y1=std::min(y0+1,mh-1);
        const float fx=gx-x0,fy=gy-y0;
        const int k00=(y0*mw+x0)*4,k10=(y0*mw+x1)*4,k01=(y1*mw+x0)*4,k11=(y1*mw+x1)*4;
        auto interp=[&](int ch){
            const float a=halfValue(map[k00+ch])*(1.f-fx)+halfValue(map[k10+ch])*fx;
            const float b=halfValue(map[k01+ch])*(1.f-fx)+halfValue(map[k11+ch])*fx;
            return a*(1.f-fy)+b*fy;
        };
        ox=interp(0);
        oy=interp(1);
    }
    // Motion-compensated temporal blending with bilinear flow + per-pixel
    // forward-backward (FB) consistency occlusion mask.
    void blendMotion(const std::vector<uint16_t>& motionForward,const std::vector<uint16_t>& motionReverse){
        if(!history)return;
        const float sx=float(w)/960.f,sy=float(h)/536.f;
        const float invW=1.f/float(w),invH=1.f/float(h);
        for(int y=0;y<h;y++){
            const float v=(y+0.5f)*invH;
            for(int x=0;x<w;x++){
                const float u=(x+0.5f)*invW;
                float rfx960=0.f,rfy960=0.f;
                sampleMotion(motionReverse,u,v,rfx960,rfy960);
                const float fx=rfx960*sx,fy=rfy960*sy;
                const float px=x+fx,py=y+fy;
                if(px<0.f||px>=float(w-1)||py<0.f||py>=float(h-1)) continue;
                // Sample forward motion at the back-projected previous-frame coordinate.
                float ffx960=0.f,ffy960=0.f;
                sampleMotion(motionForward,(px+0.5f)*invW,(py+0.5f)*invH,ffx960,ffy960);
                const float fbErr=std::hypot(rfx960+ffx960,rfy960+ffy960);
                const float mag=std::hypot(rfx960,rfy960);
                // Strict FB consistency rejects disoccluded pixels behind moving limbs.
                const float fbConf=std::clamp(1.f-fbErr/(4.f+0.15f*mag),0.f,1.f);
                const float prev=sample(previousDepth,w,h,px,py);
                const float prevL=sample(previousLuma,w,h,px,py);
                const float curL=lastLuma[y*w+x];
                const float colorConf=std::clamp(1.f-7.f*std::abs(curL-prevL),0.f,1.f);
                const float motionConf=std::clamp(1.f-(fx*fx+fy*fy)/(18.f*18.f),0.f,1.f);
                const float keep=.36f*fbConf*colorConf*motionConf;
                smooth[y*w+x]+=keep*(prev-smooth[y*w+x]);
            }
        }
    }
    void infer(bool useMotionPrior=false,bool externalCut=false) {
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
            if(!(i&15)){
                const float ly=luma709(&rgba[i*4]);
                const int yi=int(ly*255.f);
                lumMin=std::min(lumMin,yi);lumMax=std::max(lumMax,yi);
                changed+=(std::abs(ly-lastLuma[i])>.14f);
                ++sampled;
            }
        }
        // Uniform title cards, fade to black and other low-signal frames stay on the screen.
        if(hi-lo<1.e-6f || lumMax-lumMin<6){flat();return;}
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for(int i=0;i<n;i++) counts[std::clamp(int((raw[i]-lo)*scale),0,511)]++;
        auto pctBin=[&](int p)->int{
            int acc=0,target=n*p/100;
            for(int k=0;k<512;k++){
                acc+=counts[k];
                if(acc>=target) return k;
            }
            return 511;
        };
        const int bLo=pctBin(3),b25=pctBin(25),b35=pctBin(35),b75=pctBin(75),bHi=pctBin(96);
        // Combined luminance + external motion scene-cut detection (catches dark/fast cuts).
        const bool lumCut=history && sampled>0 && (changed*10>sampled*3);
        const bool sceneCut=externalCut || lumCut;
        const float loTarget=lo+bLo/scale,hiTarget=lo+bHi/scale;
        if(history && !sceneCut){
            loState=.85f*loState+.15f*loTarget;
            hiState=.85f*hiState+.15f*hiTarget;
        }else{
            loState=loTarget;hiState=hiTarget;
        }
        const float start=loState,inv=(hiState-loState>1.e-5f)?1.f/(hiState-loState):scale/std::max(1,bHi-bLo);
        // Scene-adaptive baseline scaling from depth IQR (p75-p25):
        // gently moderates flat/noisy scenes and extreme close-ups so relative
        // depth normalization does not inflate shallow walls to infinity.
        const float iqrNorm=std::clamp(((b75-b25)/scale)*inv,0.f,1.f);
        const float scaleTarget=std::clamp(0.78f+0.44f*iqrNorm,0.80f,1.08f);
        sceneScale=(history && !sceneCut)?(.90f*sceneScale+.10f*scaleTarget):scaleTarget;
        // Adaptive convergence plane anchored around p35 depth.
        const float norm35=std::clamp(((lo+b35/scale)-start)*inv,0.f,1.f);
        const float convTarget=std::clamp((Disparity::remap(norm35)-.5f)*.50f,0.045f,0.11f);
        convState=(history && !sceneCut)?(.92f*convState+.08f*convTarget):convTarget;
        // When motion-compensated blending runs next, skip unaligned per-pixel blending
        // so moving foreground edges are not double-blended or smeared.
        const bool blend=history && !sceneCut && !useMotionPrior;
        for(int i=0;i<n;i++){
            float d=std::clamp((raw[i]-start)*inv,0.f,1.f);
            const float ly=luma709(&rgba[i*4]);
            if(blend) {
                const float prev=smooth[i];
                const float keep=.65f*std::max(0.f,1.f-9.f*std::abs(ly-lastLuma[i]))*std::max(0.f,1.f-6.f*std::abs(d-prev));
                d+=keep*(prev-d);
            }
            smooth[i]=d; lastLuma[i]=ly;
        }
        history=true;
    }
    void flat(){std::fill(smooth.begin(),smooth.end(),.5f);history=false;loState=hiState=0.f;convState=0.075f;sceneScale=1.f;}
};

struct Movie {
    App& app;
    JNIEnv* env;
    GLuint input=0,fbo=0;
    GLuint reduce=0,reduce2d=0,luma=0,stereo=0,stereo2d=0,intermediate=0,photoTexture=0;
    GLuint gray=0;
    GLuint rgb[2]{},lum[2]{},depthCopy[2]{},motionMap[2]{};
    int depthW=0,depthH=0,photoW=0,photoH=0;
    uint64_t photoUploaded=0;
    int64_t photoTimestamp=0;
    GLint reduceTransform=-1,reduceMovie=-1,reduce2dSrc=-1,lumaSrc=-1;
    GLint stereoTransform=-1,stereoMovie=-1,stereoDepth=-1,stereoOffset=-1;
    GLint stereo2dMovie=-1,stereo2dDepth=-1,stereo2dOffset=-1,stereo2dConv=-1,stereo2dSbs=-1,stereo2dEye=-1,stereo2dRect=-1;
    GLint intermediateMid=-1,intermediateOffset=-1,intermediateConv=-1,intermediateEye=-1;
    std::array<GLint,6> intermediateSamplers{};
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

    // Lazy model loader: loads the active tier immediately and defers unused tiers
    // until selected, reducing startup latency and Vulkan memory footprint.
    Zip& getZip(int mode){
        auto saveCache=[&](){
            std::string temp=app.cachePath+".new";
            if(pipelines->save_cache(temp.c_str())==0) rename(temp.c_str(),app.cachePath.c_str());
        };
        if(mode==512){
            if(!z512){ z512=std::make_unique<Zip>(app.assets,512,288,pipelines.get()); saveCache(); }
            return *z512;
        }
        if(mode==384){
            if(!z384){ z384=std::make_unique<Zip>(app.assets,384,224,pipelines.get()); saveCache(); }
            return *z384;
        }
        if(!z320){ z320=std::make_unique<Zip>(app.assets,320,192,pipelines.get()); saveCache(); }
        return *z320;
    }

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
uniform float inverse;
in vec2 uv;
out vec4 color;
void main(){
    float d=texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    if(inverse>0.)d=pow(clamp(d*2.-1.,0.,1.),inverse);
    vec2 rim=min(uv,1.-uv)*px;
    color=vec4(vec3(min(rim.x,rim.y)<2.?0.89:d),1.);
}
)glsl");
        reduce2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
void main(){color=texture(src,uv);}
)glsl");
        luma=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
// BT.709 luminance for HD video motion estimation.
void main(){vec3 c=texture(src,uv).rgb;color=vec4(vec3(dot(c,vec3(.2126,.7152,.0722))),1.);}
)glsl");
        stereo2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D movie,depthMap;
uniform float offset,convBase;
uniform int sbs,eye;
uniform vec4 sourceRect;
in vec2 uv;out vec4 color;

// BT.709-weighted color distance squared for chroma-aware joint-bilateral alignment.
float colorDist2(vec3 a,vec3 b){
    vec3 d=a-b;
    return dot(d*d,vec3(0.29,0.58,0.13))*3.0;
}

// 5-tap cross (H+V) joint-bilateral depth alignment to 1080p RGB edges.
// Evaluated consistently inside the inverse-warp loop and final sample so the
// fixed point matches the rendered edge with zero discontinuity.
float sharpDepth(vec2 q,vec2 dTex){
    vec2 cq=clamp(q,0.,1.);
    vec3 c0=texture(movie,cq).rgb;
    float d0=texture(depthMap,cq).r;
    vec2 qL=clamp(cq-vec2(dTex.x,0.),0.,1.),qR=clamp(cq+vec2(dTex.x,0.),0.,1.);
    vec2 qU=clamp(cq-vec2(0.,dTex.y),0.,1.),qD=clamp(cq+vec2(0.,dTex.y),0.,1.);
    float wL=exp(-colorDist2(texture(movie,qL).rgb,c0)*26.0);
    float wR=exp(-colorDist2(texture(movie,qR).rgb,c0)*26.0);
    float wU=exp(-colorDist2(texture(movie,qU).rgb,c0)*26.0)*0.7;
    float wD=exp(-colorDist2(texture(movie,qD).rgb,c0)*26.0)*0.7;
    float dL=texture(depthMap,qL).r,dR=texture(depthMap,qR).r;
    float dU=texture(depthMap,qU).r,dD=texture(depthMap,qD).r;
    return (d0+wL*dL+wR*dR+wU*dU+wD*dD)/(1.+wL+wR+wU+wD);
}

// Sub-pixel-blur-adaptive, ringing-free CAS sharpening.
// Scales strength with fractional texel offset so integer-aligned pixels stay clean
// (no H.264 macroblock amplification) while 0.5-texel bilinear shifts stay crisp.
vec3 sampleAdaptive(vec2 q){
    vec2 texSz=vec2(textureSize(movie,0));
    vec2 px=1.0/texSz;
    vec2 frac=abs(fract(q*texSz)-0.5);
    float blur=1.0-2.0*max(frac.x,frac.y);
    float k=0.38*clamp(blur*1.35,0.0,1.0);
    vec3 c=texture(movie,q).rgb;
    if(k<0.02) return c;
    vec3 l=texture(movie,clamp(q-vec2(px.x,0.),0.,1.)).rgb;
    vec3 r=texture(movie,clamp(q+vec2(px.x,0.),0.,1.)).rgb;
    vec3 t=texture(movie,clamp(q-vec2(0.,px.y),0.,1.)).rgb;
    vec3 b=texture(movie,clamp(q+vec2(0.,px.y),0.,1.)).rgb;
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    vec3 avg=0.25*(l+r+t+b);
    return clamp(c+k*(c-avg),mn,mx);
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
    vec2 dTex=1.0/vec2(textureSize(depthMap,0));
    // Single unified floating-window border fade matching disparity.h slope cone.
    float border=smoothstep(0.,.045,min(uv.x,1.-uv.x));
    float conv=convBase*border;
    float absOff=abs(offset);
    // 4-step strictly Banach-contractive inverse of x_eye = x - offset*(d(x)-0.5-conv).
    // Uses the slope-bounded depthMap inside the loop (Lipschitz <= 0.24, error <= 0.0033)
    // so magnification stays tightly bounded and subjects never warp wide/flat.
    float x=uv.x;
    float d=0.5;
    for(int it=0;it<4;it++){
        d=texture(depthMap,vec2(clamp(x,0.,1.),y)).r;
        x=uv.x+offset*(d-.5-conv);
    }
    // Bounded RGB edge micro-snap after convergence (cannot violate slope bound).
    float dSharp=sharpDepth(vec2(clamp(x,0.,1.),y),dTex);
    float finalD=d+clamp(dSharp-d,-0.008,0.008);
    float finalX=uv.x+offset*(finalD-.5-conv);
    float clampedX=clamp(finalX,0.,1.);
    vec3 fg=sampleAdaptive(vec2(clampedX,y));
    float outside=abs(finalX-clampedX);
    float safe=smoothstep(0.,max(absOff*.75,.001),outside);
    vec3 original=sampleAdaptive(vec2(uv.x,y));
    color=vec4(mix(fg,original,safe),1.);
}
)glsl");
        intermediate=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,DA,DB,F,R;
uniform int mid;
uniform float offset,convBase;
uniform int eye;
in vec2 uv;out vec4 color;

float colorDist2(vec3 a,vec3 b){
    vec3 d=a-b;
    return dot(d*d,vec3(0.29,0.58,0.13))*3.0;
}

// Per-pixel forward-backward flow occlusion weight aligned to midpoint delta.
float flowBlendWeight(vec2 q,vec2 delta){
    vec2 f=texture(F,clamp(q-delta,0.,1.)).rg;
    vec2 r=texture(R,clamp(q+delta,0.,1.)).rg;
    float err=length(f+r);
    float mag=length(f)+length(r);
    float conf=clamp(1.0-err/(6.0+0.18*mag),0.0,1.0);
    // When motion disagrees strongly, bias toward A rather than double-exposing A and B.
    return mix(0.0,0.5,conf);
}

vec2 midDelta(vec2 q){
    return (texture(F,q).rg-texture(R,q).rg)*.25/vec2(960.,536.);
}

float midDepth(vec2 q,vec2 delta,float wb){
    float dA=texture(DA,clamp(q-delta,0.,1.)).r;
    float dB=texture(DB,clamp(q+delta,0.,1.)).r;
    return mix(dA,dB,wb);
}

vec3 midRgb(vec2 q,vec2 delta,float wb){
    vec3 cA=texture(A,clamp(q-delta,0.,1.)).rgb;
    vec3 cB=texture(B,clamp(q+delta,0.,1.)).rgb;
    return mix(cA,cB,wb);
}

float sharpDepthMid(vec2 q,vec2 dTex,vec2 delta,float wb){
    vec2 cq=clamp(q,0.,1.);
    vec3 c0=midRgb(cq,delta,wb);
    float d0=midDepth(cq,delta,wb);
    vec2 qL=clamp(cq-vec2(dTex.x,0.),0.,1.),qR=clamp(cq+vec2(dTex.x,0.),0.,1.);
    vec2 qU=clamp(cq-vec2(0.,dTex.y),0.,1.),qD=clamp(cq+vec2(0.,dTex.y),0.,1.);
    float wL=exp(-colorDist2(midRgb(qL,delta,wb),c0)*26.0);
    float wR=exp(-colorDist2(midRgb(qR,delta,wb),c0)*26.0);
    float wU=exp(-colorDist2(midRgb(qU,delta,wb),c0)*26.0)*0.7;
    float wD=exp(-colorDist2(midRgb(qD,delta,wb),c0)*26.0)*0.7;
    float dL=midDepth(qL,delta,wb),dR=midDepth(qR,delta,wb);
    float dU=midDepth(qU,delta,wb),dD=midDepth(qD,delta,wb);
    return (d0+wL*dL+wR*dR+wU*dU+wD*dD)/(1.+wL+wR+wU+wD);
}

vec3 midRgbAdaptive(vec2 q,vec2 delta,float wb){
    vec2 texSz=vec2(textureSize(A,0));
    vec2 px=1.0/texSz;
    vec2 frac=abs(fract(q*texSz)-0.5);
    float blur=1.0-2.0*max(frac.x,frac.y);
    float k=0.38*clamp(blur*1.35,0.0,1.0);
    vec3 c=midRgb(q,delta,wb);
    if(k<0.02) return c;
    vec3 l=midRgb(clamp(q-vec2(px.x,0.),0.,1.),delta,wb);
    vec3 r=midRgb(clamp(q+vec2(px.x,0.),0.,1.),delta,wb);
    vec3 t=midRgb(clamp(q-vec2(0.,px.y),0.,1.),delta,wb);
    vec3 b=midRgb(clamp(q+vec2(0.,px.y),0.,1.),delta,wb);
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    vec3 avg=0.25*(l+r+t+b);
    return clamp(c+k*(c-avg),mn,mx);
}

void main(){
    vec2 p=vec2(uv.x,1.-uv.y);
    float s=eye==0?-offset:offset;
    vec2 dTex=1.0/vec2(textureSize(DA,0));
    float border=smoothstep(0.,.045,min(p.x,1.-p.x));
    float conv=convBase*border;
    float absOff=abs(s);
    vec2 delta=mid==0?vec2(0.):midDelta(p);
    float wb=mid==0?0.0:flowBlendWeight(p,delta);
    if(offset==0.){color=vec4(midRgb(p,delta,wb),1.);return;}
    // Identical 4-step strictly Banach-contractive inverse warp for both mid==0 and mid==1.
    // Uses slope-bounded midDepth inside the loop and bounded micro-snap after convergence.
    float x=p.x;
    float d=0.5;
    for(int it=0;it<4;it++){
        d=midDepth(vec2(clamp(x,0.,1.),p.y),delta,wb);
        x=p.x+s*(d-.5-conv);
    }
    float dSharp=sharpDepthMid(vec2(clamp(x,0.,1.),p.y),dTex,delta,wb);
    float finalD=d+clamp(dSharp-d,-0.008,0.008);
    float finalX=p.x+s*(finalD-.5-conv);
    float cx=clamp(finalX,0.,1.);
    vec3 fg=midRgbAdaptive(vec2(cx,p.y),delta,wb);
    float safe=smoothstep(0.,max(absOff*.75,.001),abs(finalX-cx));
    vec3 unwarped=midRgbAdaptive(p,delta,wb);
    color=vec4(mix(fg,unwarped,safe),1.);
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
        for(int i=0;i<6;i++) intermediateSamplers[i]=uniform(intermediate,samplerNames[i]);
        intermediateMid=uniform(intermediate,"mid");intermediateOffset=uniform(intermediate,"offset");
        intermediateConv=uniform(intermediate,"convBase");
        intermediateEye=uniform(intermediate,"eye");
        grayDepth=uniform(gray,"depthMap");grayPx=uniform(gray,"px");grayInverse=uniform(gray,"inverse");

        pipelines=std::make_unique<ncnn::PipelineCache>(ncnn::get_gpu_device(0));
        const bool cached=access(app.cachePath.c_str(),R_OK)==0&&pipelines->load_cache(app.cachePath.c_str())==0;
        LOGI("Vulkan cache loaded=%d",cached);
        // Load active model eagerly; other tiers load lazily on mode switch.
        const int initMode=app.mode.load();
        if(!app.quit) getZip(initMode);

        estimate=reinterpret_cast<MotionEstimate>(eglGetProcAddress("glTexEstimateMotionQCOM"));
        GLint bx=0,by=0;
        glGetIntegerv(0x8c90,&bx);glGetIntegerv(0x8c91,&by);
        motionReady=estimate&&bx==8&&by==8;
        app.interpolationAvailable=motionReady;
        LOGI("INTERPOLATE capability=%d block=%dx%d",motionReady?1:0,bx,by);
        LOGI("INTERPOLATE active=%d requested=%d capability=%d",
             (app.interpolate&&motionReady)?1:0,app.interpolate?1:0,motionReady?1:0);
        for(int i=0;i<2;i++){
            rgb[i]=makeTexture(1920,1080);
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
        glDeleteTextures(1,&photoTexture);
        glDeleteProgram(reduce);glDeleteProgram(reduce2d);glDeleteProgram(luma);glDeleteProgram(stereo);
        glDeleteProgram(stereo2d);glDeleteProgram(intermediate);glDeleteProgram(gray);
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
    // Tightened scene-cut detection: triggers at 45% severe FB disagreement
    // (previously 80%, which missed dark/same-background cuts).
    bool motionCut(const std::vector<uint16_t>& a,const std::vector<uint16_t>& b){
        int bad=0,total=120*67;
        for(int i=0;i<total;i++){
            const float fx=Zip::halfValue(a[i*4]),fy=Zip::halfValue(a[i*4+1]);
            const float rx=Zip::halfValue(b[i*4]),ry=Zip::halfValue(b[i*4+1]);
            const float large=std::hypot(fx,fy)+std::hypot(rx,ry);
            const float disagree=std::hypot(fx+rx,fy+ry);
            if(large>70.f||disagree>28.f)++bad;
        }
        return bad*100>=total*45;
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
        if(cut) zip.history=false;
        const bool useMotion=pending.temporalCandidate&&!cut;
        const auto tNcnn=Clock::now();
        zip.infer(useMotion,cut);
        ncnnMs=millis(tNcnn);
        motionMs=0;
        if(useMotion){
            const auto tMot=Clock::now();
            zip.blendMotion(pending.motionForward,pending.motionReverse);
            motionMs=millis(tMot);
        }
        const auto tDisp=Clock::now();
        const float effectiveShift=shift*zip.sceneScale;
        const float* data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,effectiveShift,aspect,1.f,zip.rgba.data());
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
                int baseline,int inspection,int spaceDepth=100,bool sbs=false,float convBase=0.06f,float sceneScale=1.f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=eyeShift(strength,baseline)*sceneScale*std::clamp(spaceDepth,75,135)/100.f;
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(stereo2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
        glUniform1i(stereo2dMovie,0);
        glUniform1i(stereo2dDepth,1);
        const float safeConv=computeSafeConv(convBase,shift,
            app.screen.width>0?app.screen.width*0.1f:5.2f,
            app.screen.distance>0?app.screen.distance*0.1f:3.1f);
        glUniform1f(stereo2dConv,safeConv);
        glUniform1i(stereo2dSbs,sbs?1:0);
        const float sourceAspect=sbs?aspect*2.f:aspect;
        const float canvasAspect=16.f/9.f;
        const float sourceW=std::min(1.f,sourceAspect/canvasAspect);
        const float sourceH=std::min(1.f,canvasAspect/sourceAspect);
        glUniform4f(stereo2dRect,(1.f-sourceW)*.5f,(1.f-sourceH)*.5f,sourceW,sourceH);
        for(int i=0;i<2;i++){
            glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);
            glUniform1i(stereo2dEye,i);
            glUniform1f(stereo2dOffset,(i?1.f:-1.f)*shift);
            glDrawArrays(GL_TRIANGLES,0,3);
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
        glcheck("stereo2d frame");
    }
    void drawMid(Frame& frame,GLuint A,GLuint B,GLuint DA,GLuint DB,GLuint F,GLuint R,
                 int W,float aspect,int strength,int baseline,int inspection,int spaceDepth=100,float convBase=0.06f,float sceneScale=1.f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=eyeShift(strength,baseline)*sceneScale*std::clamp(spaceDepth,75,135)/100.f;
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        GLuint ids[]={A,B,DA,DB,F,R};
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(intermediate);
        for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);
            glUniform1i(intermediateSamplers[k],k);}
        glUniform1i(intermediateMid,1);
        glUniform1f(intermediateOffset,shift);
        const float safeConv=computeSafeConv(convBase,shift,
            app.screen.width>0?app.screen.width*0.1f:5.2f,
            app.screen.distance>0?app.screen.distance*0.1f:3.1f);
        glUniform1f(intermediateConv,safeConv);
        for(int i=0;i<2;i++){glViewport(i*W+(slot-w)/2,(H-h)/2,w,h);glUniform1i(intermediateEye,i);glDrawArrays(GL_TRIANGLES,0,3);}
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
                if(z320) z320->history=false;
                if(z384) z384->history=false;
                if(z512) z512->history=false;
                frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;stats=Clock::now();
                havePrevious=false;previousIndex=-1;sourcePeriod=0;app.outputPeriodNs=0;
            }
            lastStream=stream;lastEpoch=epoch;lastMode=mode;lastStrength=strength;
            lastBaseline=baseline;lastSpaceDepth=spaceDepth;lastWidth=W;lastInterpolation=interpolation;
            lastVideoSbs=videoSbs;
            if(stream==0){latched=false;continue;}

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
                        motionMap[0],motionMap[1],W,aspect,strength,baseline,inspect,spaceDepth,pzip.convState,pzip.sceneScale);
                    if(!publish(frame,slot,stream,mode,strength,(previousPts+ppts)/2,count,started))break;
                    frames++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
                }
                if(cut&&havePrevious)LOGI("INTERPOLATE cut=1 motion=1 pts=%lld",(long long)ppts);
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[pi],depthCopy[pi],W,aspect,strength,baseline,inspect,spaceDepth,false,pzip.convState,pzip.sceneScale);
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
                    if(latched&&!reset&&now>0&&now==timestamp) continue;
                    timestamp=now;latched=true;fresh=true;
                }else if(changed&&latched&&!sourceChanged){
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
            Zip& zip=getZip(mode);
            bool temporalCandidate=interpolation&&havePrevious&&timestamp>previousPts;
            if(temporalCandidate){
                const int64_t delta=timestamp-previousPts;
                if(sourcePeriod>0&&delta>std::max<int64_t>(sourcePeriod*3/2,1)){
                    temporalCandidate=false;
                    zip.history=false;
                }else{
                    copyLuma(rgb[cur],lum[cur]);
                    estimate(lum[previousIndex],lum[cur],motionMap[0]);
                    estimate(lum[cur],lum[previousIndex],motionMap[1]);
                }
            }else if(interpolation){
                copyLuma(rgb[cur],lum[cur]);
            }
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
                const float effShift=eyeShift(strength,baseline)*zip.sceneScale*spaceDepth/100.f;
                const float safeConv=computeSafeConv(zip.convState,effShift,
                    app.screen.width>0?app.screen.width*0.1f:5.2f,
                    app.screen.distance>0?app.screen.distance*0.1f:3.1f);
                const auto dm=Disparity::measure(disparity.surface.data(),zip.w,zip.h,effShift,safeConv);
                LOGI("VIDEO stream=%d mode=%d level=%d frames=%d inferred=%d skipped=%d fps=%.2f avg=%.2f max=%.2f infer=%.2f ncnn=%.2f mot=%.2f dispMs=%.2f pts=%lld eye=%dx%d pbo=async misses=%d dispP5=%.2f%% dispP50=%.2f%% dispP95=%.2f%% span=%.2f%% scale=%.2f",
                    stream,mode,strength,frames,inferred,skips,1000*frames/millis(stats),frames?work/frames:0,maxMs,
                    inferred?inferTotal/inferred:0,inferred?ncnnTotal/inferred:0,inferred?motionTotal/inferred:0,inferred?dispTotal/inferred:0,
                    (long long)timestamp,W,videoHeight(W),pboMiss,dm.p5Pct,dm.p50Pct,dm.p95Pct,dm.spanPct,zip.sceneScale);
                stats=Clock::now();frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;
            }
        }
    }
};
