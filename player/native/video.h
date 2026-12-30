#pragma once
#include <optional>
#include "common.h"
#include "depth_backend.h"
#include "caption_gl.h"
#include "caption.h"
#include "overlay_mask.h"
#include "depth_normalization.h"
#include "disparity_gpu.h"
#include "projected_layers.h"
#include "stereo_projector.h"
#include "projected_bg_cache.h"
#include "motion_surface.h"
#include "video_source_sizing.h"
#include "depth_cadence.h"
#include "eco_cadence.h"
#include "motion_match.h"
#include "vod_lookahead_ring.h"
#if PILI_TEST
#include "video_diagnostics.h"
#endif

// The current RGB guide and output always belong to the same SurfaceTexture
// latch. The immutable prediction may belong to an earlier frame in this epoch.
struct PixelReadback {
    GLuint pbo[2]{};
    GLsync fence[2]{};
    size_t capacity=0;
    int next=0;
    ~PixelReadback(){
        for(auto& f:fence)if(f)glDeleteSync(f);
        glDeleteBuffers(2,pbo);
    }
    enum class PollState { Pending, Ready, Failed };
    bool ensure(size_t bytes){
        if(capacity>=bytes)return true;
        capacity=0;
        while(glGetError()!=GL_NO_ERROR){}
        for(auto& f:fence){
            if(f){glDeleteSync(f);f=nullptr;}
        }
        if(!pbo[0])glGenBuffers(2,pbo);
        for(auto id:pbo){
            glBindBuffer(GL_PIXEL_PACK_BUFFER,id);
            glBufferData(GL_PIXEL_PACK_BUFFER,bytes,nullptr,GL_STREAM_READ);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        const GLenum err=glGetError();
        if(err!=GL_NO_ERROR){
            LOGE("PBO allocation failed with GL error 0x%x (%zu bytes)",unsigned(err),bytes);
            return false;
        }
        capacity=bytes;
        return true;
    }
    // Queue a readback and return its PBO index. No CPU wait occurs here.
    int issue(int x,int y,int w,int h,GLenum format,GLenum type,size_t bytes){
        if(!ensure(bytes))return -1;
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
        require(fence[i]!=nullptr,"Video readback fence creation failed");
        glFlush();
        return i;
    }
    // One bounded wait budget shared by the RGB and both optional flow PBOs.
    // A timeout returns to the worker so it can process seek/config/quit.
    PollState poll(int token,void* dst,size_t bytes,Clock::time_point deadline){
        if(token<0||token>=2||!fence[token]||bytes>capacity)return PollState::Failed;
        const auto left=std::chrono::duration_cast<std::chrono::nanoseconds>(deadline-Clock::now()).count();
        const GLenum status=glClientWaitSync(fence[token],0,left>0 ? GLuint64(left) : 0);
        if(status==GL_TIMEOUT_EXPIRED)return PollState::Pending;
        if(status==GL_WAIT_FAILED){
            glDeleteSync(fence[token]);fence[token]=nullptr;
            return PollState::Failed;
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER,pbo[token]);
        void* mapped=glMapBufferRange(GL_PIXEL_PACK_BUFFER,0,bytes,GL_MAP_READ_BIT);
        if(!mapped){
            glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
            glDeleteSync(fence[token]);fence[token]=nullptr;
            return PollState::Failed;
        }
        std::memcpy(dst,mapped,bytes);
        const GLboolean ok=glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
        glDeleteSync(fence[token]);
        fence[token]=nullptr;
        return ok==GL_TRUE?PollState::Ready:PollState::Failed;
    }
    void cancel(int token){
        if(token>=0&&token<2&&fence[token]){
            glDeleteSync(fence[token]);
            fence[token]=nullptr;
        }
    }
};

// The caller cannot own a texture until allocation returns. Release its
// name here on both required and optional allocation failures.
inline GLuint makeVideoTexture(int w,int h,GLenum fmt=GL_RGBA8,bool external=false,bool optional=false){
    if(optional)while(glGetError()!=GL_NO_ERROR){}
    GLuint tex=0;
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1,&tex);
    const GLenum target=external?GL_TEXTURE_EXTERNAL_OES:GL_TEXTURE_2D;
    glBindTexture(target,tex);
    glTexParameteri(target,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    glTexParameteri(target,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(target,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(target,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    if(!external)glTexStorage2D(target,1,fmt,w,h);
    const GLenum error=glGetError();
    if(error==GL_NO_ERROR && tex)return tex;
    glBindTexture(target,0);
    if(tex)glDeleteTextures(1,&tex);
    if(optional)return 0;
    throw std::runtime_error("Video texture GL error "+std::to_string(error));
}

struct Zip : pilivr::DepthNormalization {
#ifdef PILI_DA2_VARIANT
    static constexpr bool isDa2=true;
#else
    static constexpr bool isDa2=false;
#endif
    std::vector<float> motFwdF,motRevF;
    GLuint small=0,depth=0,priorDepthTex=0;
    GLuint pointBorderTex=0,priorPointBorderTex=0;
    uint64_t depthVersion=0,priorDepthVersion=0;
    void depthWritten(){
        // A texture name can be reused by a new Zip.
        static std::atomic<uint64_t> next{1};
        depthVersion=next.fetch_add(1,std::memory_order_relaxed);
    }
    bool layered=false,priorLayered=false;
    GLuint heldSmall=0;
    bool holdUnavailable=false;
    std::vector<uint8_t> heldRgba;
    void rotateGuide(){
        std::swap(small,heldSmall);
        rgba.swap(heldRgba);
    }
    GLuint overlayMaskTex = 0;
    GLuint ldiBgTex=0, ldiFgTex=0, ldiRangeTex=0;
    int ldiColorW=0, ldiColorH=0;
    bool ldiReady=false;
    // Remapped pre-Lipschitz depth for the current frame and its predecessor,
    // consumed by the midpoint two-layer LDI path.
    GLuint preDepthTex=0, priorPreDepthTex=0;
    bool priorLdiReady=false;
    GLuint midDepthTex=0, midBgTex=0, midFgTex=0, midRangeTex=0;
    int midColorW=0, midColorH=0;
    static pilivr::TemporalDepthConfig temporalConfig(){
#ifdef PILI_DA2_E7
        return pilivr::TemporalDepthConfig::forDa2E7();
#else
        return isDa2 ? pilivr::TemporalDepthConfig::forViTW8A8()
                     : pilivr::TemporalDepthConfig::forZipW8A16();
#endif
    }

private:
    Zip(int width,int height):DepthNormalization(width,height,temporalConfig()){}
public:
    Zip(AAssetManager* assets,int width,int height,void* cache=nullptr):Zip(width,height){
        (void)assets; (void)cache;
#ifdef PILI_DA2_E7
        LOGI("DA2 E7 temporal preset, E6 graph %dx%d", w, h);
#endif
        small=makeVideoTexture(w,h);
        depth=makeVideoTexture(w,h,GL_RGBA16F);
        pointBorderTex=makeVideoTexture(DisparityGpu::pointBorderWidth,h,GL_RGBA16F);
    }
    ~Zip(){glDeleteTextures(1,&heldSmall);glDeleteTextures(1,&small);glDeleteTextures(1,&depth);glDeleteTextures(1,&priorDepthTex);
        glDeleteTextures(1,&pointBorderTex);glDeleteTextures(1,&priorPointBorderTex);
        glDeleteTextures(1,&overlayMaskTex);
        glDeleteTextures(1,&ldiBgTex);glDeleteTextures(1,&ldiFgTex);glDeleteTextures(1,&ldiRangeTex);
        glDeleteTextures(1,&preDepthTex);glDeleteTextures(1,&priorPreDepthTex);
        glDeleteTextures(1,&midDepthTex);glDeleteTextures(1,&midBgTex);glDeleteTextures(1,&midFgTex);glDeleteTextures(1,&midRangeTex);}
    void rotateDepthTexture(){
        // Only a midpoint consumes two surfaces. The first frame and cuts
        // seed depth directly, with no second texture until the first pair.
        if(!priorDepthTex)priorDepthTex=makeVideoTexture(w,h,GL_RGBA16F);
        if(!priorPointBorderTex)priorPointBorderTex=makeVideoTexture(DisparityGpu::pointBorderWidth,h,GL_RGBA16F);
        std::swap(depth,priorDepthTex);
        std::swap(pointBorderTex,priorPointBorderTex);
        std::swap(depthVersion,priorDepthVersion);
        priorLayered=layered;
        layered=false;
        if(preDepthTex){
            if(!priorPreDepthTex)priorPreDepthTex=makeVideoTexture(w,h,GL_RGBA16F);
            std::swap(preDepthTex,priorPreDepthTex);
        }
        priorLdiReady=ldiReady;
        ldiReady=false;
    }
    void ensurePreDepthTexture(){
        if(!preDepthTex)preDepthTex=makeVideoTexture(w,h,GL_RGBA16F);
    }
    void ensureMidLdiTextures(int cw,int ch){
        if(cw<=0||ch<=0){ cw=w; ch=h; }
        if(!midDepthTex)midDepthTex=makeVideoTexture(w,h,GL_RGBA16F);
        if(!midRangeTex){
            midRangeTex=makeVideoTexture(w,h,GL_RGBA8);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,midRangeTex);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        }
        if(midBgTex && (midColorW!=cw || midColorH!=ch)){
            glDeleteTextures(1,&midBgTex); midBgTex=0;
            glDeleteTextures(1,&midFgTex); midFgTex=0;
        }
        if(!midBgTex)midBgTex=makeVideoTexture(cw,ch,GL_RGBA8);
        if(!midFgTex)midFgTex=makeVideoTexture(cw,ch,GL_RGBA8);
        midColorW=cw; midColorH=ch;
    }
    void uploadOverlayMask(const uint8_t* data){
        if(!data)return;
        if(!overlayMaskTex)overlayMaskTex=makeVideoTexture(w,h,GL_R8);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,overlayMaskTex);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RED,GL_UNSIGNED_BYTE,data);
        glPixelStorei(GL_UNPACK_ALIGNMENT,4);
    }
    void ensureLdiTextures(int cw=960,int ch=540){
        if(cw<=0||ch<=0){ cw=w; ch=h; }
        if(ldiBgTex && (ldiColorW!=cw || ldiColorH!=ch)){
            glDeleteTextures(1,&ldiBgTex); ldiBgTex=0;
            glDeleteTextures(1,&ldiFgTex); ldiFgTex=0;
        }
        if(!ldiBgTex) ldiBgTex=makeVideoTexture(cw,ch,GL_RGBA8);
        if(!ldiFgTex) ldiFgTex=makeVideoTexture(cw,ch,GL_RGBA8);
        ldiColorW=cw; ldiColorH=ch;
        if(!ldiRangeTex){
            ldiRangeTex=makeVideoTexture(w,h,GL_RGBA8);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,ldiRangeTex);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        }
    }
    static float halfValue(uint16_t h){
        const int s=(h>>15)&1,e=(h>>10)&31,m=h&1023;
        if(e==0)return (s?-1.f:1.f)*std::ldexp(float(m),-24);
        if(e==31)return m?NAN:((s?-1.f:1.f)*INFINITY);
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
    // Pre-decode 120x67 QCOM half-float motion map once per frame (16k conversions
    // instead of 2.36M ldexp calls inside blendMotion -> ~10x CPU speedup).
    static void decodeMotion(const std::vector<uint16_t>& src,std::vector<float>& dst){
        constexpr int count=120*67;
        dst.resize(size_t(count)*2);
        for(int i=0;i<count;i++){
            float x=halfValue(src[size_t(i)*4]);
            float y=halfValue(src[size_t(i)*4+1]);
            if(!std::isfinite(x)||!std::isfinite(y)){x=0.f;y=0.f;}
            dst[size_t(i)*2]=x;
            dst[size_t(i)*2+1]=y;
        }
    }
    static void sampleMotionF(const std::vector<float>& map,float u,float v,float& ox,float& oy){
        constexpr int mw=120,mh=67;
        const float gx=std::clamp(u*mw-0.5f,0.f,float(mw-1));
        const float gy=std::clamp(v*mh-0.5f,0.f,float(mh-1));
        const int x0=int(gx),y0=int(gy),x1=std::min(x0+1,mw-1),y1=std::min(y0+1,mh-1);
        const float fx=gx-x0,fy=gy-y0,ifx=1.f-fx,ify=1.f-fy;
        const int k00=(y0*mw+x0)*2,k10=(y0*mw+x1)*2,k01=(y1*mw+x0)*2,k11=(y1*mw+x1)*2;
        ox=(map[k00]*ifx+map[k10]*fx)*ify+(map[k01]*ifx+map[k11]*fx)*fy;
        oy=(map[k00+1]*ifx+map[k10+1]*fx)*ify+(map[k01+1]*ifx+map[k11+1]*fx)*fy;
    }
    // Motion-compensated temporal blending with pre-decoded bilinear flow +
    // per-pixel forward-backward (FB) consistency occlusion mask.
    void blendMotion(const std::vector<uint16_t>& motionForward,const std::vector<uint16_t>& motionReverse){
        if(!history)return;
        decodeMotion(motionForward,motFwdF);
        decodeMotion(motionReverse,motRevF);
        const float sx=float(w)/960.f,sy=float(h)/536.f;
        const float invW=1.f/float(w),invH=1.f/float(h);
        for(int y=0;y<h;y++){
            const float v=(y+0.5f)*invH;
            for(int x=0;x<w;x++){
                const float u=(x+0.5f)*invW;
                float rfx960=0.f,rfy960=0.f;
                sampleMotionF(motRevF,u,v,rfx960,rfy960);
                const float fx=rfx960*sx,fy=rfy960*sy;
                const float px=x+fx,py=y+fy;
                if(!(px>=0.f&&px<=float(w-1)&&py>=0.f&&py<=float(h-1))) continue;
                // Sample forward motion at the back-projected previous-frame coordinate.
                float ffx960=0.f,ffy960=0.f;
                sampleMotionF(motFwdF,(px+0.5f)*invW,(py+0.5f)*invH,ffx960,ffy960);
                const float ex=rfx960+ffx960,ey=rfy960+ffy960;
                const float fbErr=std::sqrt(ex*ex+ey*ey);
                const float mag=std::sqrt(rfx960*rfx960+rfy960*rfy960);
                // Strict FB consistency rejects disoccluded/transparent trails behind fast edges.
                const float fbConf=std::clamp(1.f-fbErr/(2.2f+0.10f*mag),0.f,1.f);
                const float prev=sample(previousDepth,w,h,px,py);
                const float prevL=sample(previousLuma,w,h,px,py);
                const float curL=lastLuma[y*w+x];
                const float colorConf=std::clamp(1.f-10.f*std::abs(curL-prevL),0.f,1.f);
                // Threshold anchored in 960x536 reference pixels (18px @ 384w == 45px @ 960w)
                // so temporal blending stays identical across 320/384/512 depth tiers.
                const float motionConf=std::clamp(1.f-(rfx960*rfx960+rfy960*rfy960)/(45.f*45.f),0.f,1.f);
                const float keep=.42f*fbConf*colorConf*motionConf;
                smooth[y*w+x]+=keep*(prev-smooth[y*w+x]);
            }
        }
    }

};

// Keep ownership local until the entire pass (including uniforms) is ready.
struct PendingVideoProgram {
    GLuint id;
    explicit PendingVideoProgram(GLuint p):id(p){}
    PendingVideoProgram(const PendingVideoProgram&)=delete;
    PendingVideoProgram& operator=(const PendingVideoProgram&)=delete;
    ~PendingVideoProgram(){if(id)glDeleteProgram(id);}
    GLuint release(){const GLuint p=id;id=0;return p;}
};

// The specialized eye shaders share uniform setup. The guided variant
// reads prefiltered depth, and the projected variant reads paired inverse maps.
struct GuidedEyes {
    GLuint id=0;
    GLint offset=-1,conv=-1,rect=-1,inv=-1,hp=-1,edge=-1,fade=-1,eye=-1,origin=-1,viewport=-1,bias=-1,hasReach=-1,hasBgCache=-1,hasDonorMap=-1;
    GLint sharpenedSource=-1,guideEncoding=-1;
    void reset(){if(id)glDeleteProgram(id);id=0;}
    ~GuidedEyes(){reset();}

    void init(const char* fragment,const char* specialization="#define PILI_GUIDED_EYES 1\n",const char* vertex=nullptr) try {
        reset();
        std::string src=fragment;
        src.insert(src.find('\n')+1,specialization);
        PendingVideoProgram pass(vertex?program(src.c_str(),vertex):program(src.c_str()));
        const auto location=[&](const char* name){return glGetUniformLocation(pass.id,name);};
        glUseProgram(pass.id);
        glUniform1i(location("movie"),0);glUniform1i(location("depthMap"),1);
        glUniform1i(location("sharpMovie"),10);
        sharpenedSource=location("uSharpenedSource");
        glUniform1i(sharpenedSource,0);
        glUniform1i(location("A"),0);glUniform1i(location("B"),1);
        glUniform1i(location("DA"),2);glUniform1i(location("DB"),3);
        glUniform1i(location("guide"),6);
        guideEncoding=location("guideEncoding");
        glUniform1i(location("reachMap"),5);
        hasReach=location("hasReachMap");
        glUniform1i(location("bgCacheCol"),2);
        glUniform1i(location("bgCacheGeom"),3);
        hasBgCache=location("hasBgCache");
        glUniform1i(location("donorL"),7);
        glUniform1i(location("donorR"),8);
        hasDonorMap=location("hasDonorMap");
        offset=location("offset");conv=location("convBase");rect=location("sourceRect");
        inv=location("invMovieSize");hp=location("headParallax");
        edge=location("edgeMode");fade=location("fadeStrength");
        eye=location("eye");origin=location("eyeOrigin");viewport=location("eyeViewport");bias=location("phaseBias");
        glcheck("eye uniforms");
        id=pass.release();
    }catch(const std::exception& e){
        glUseProgram(0);
        LOGI("STEREO using generic pass: %s",e.what());
    }
    void use(float shift,float convergence,const std::array<float,4>& crop,
             int w,int h,float hpX,float hpY,int edgeMode,float fadeStrength) const {
        glUseProgram(id);
        glUniform1f(offset,shift);glUniform1f(conv,convergence);
        glUniform4fv(rect,1,crop.data());
        glUniform2f(inv,1.f/std::max(w,1),1.f/std::max(h,1));
        glUniform2f(hp,hpX,hpY);
        glUniform1i(edge,edgeMode);glUniform1f(fade,fadeStrength);
    }
};

struct ProjectedEyes : GuidedEyes {
    void init(const char* fragment,bool sharpened=false){
        std::string lean=fragment;
        // Keep the shared geometry lookup and omit the reveal-only helpers.
        const auto start=lean.find("float eyeReachAt(");
        const auto end=lean.find("// BEGIN HORIZONTAL CLIFF",start);
        if(start==std::string::npos || end==std::string::npos)return;
        lean.erase(start,end-start);
        GuidedEyes::init(lean.c_str(),sharpened
            ? "#define PILI_PROJECTED_EYES 1\n#define PILI_SHARPENED_BASE 1\n"
            : "#define PILI_PROJECTED_EYES 1\n");
    }
};

struct ProjectedReveal : GuidedEyes {
    void init(const char* fragment){
        GuidedEyes::init(fragment,"#define PILI_PROJECTED_REVEAL 1\n");
    }
};

struct SparseProjectedReveal : GuidedEyes {
    GLint grid=-1,stride=-1,stream=-1;
    void init(const char* fragment){
        GLint vertexBlocks=0;
        glGetIntegerv(GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS,&vertexBlocks);
        if(vertexBlocks<1)return;
        const auto donor=pilivr::donorRevealShader(fragment);
        GuidedEyes::init(donor.c_str(),"",pilivr::kSparseRevealVertex);
        if(id){
            grid=glGetUniformLocation(id,"revealGrid");
            stride=glGetUniformLocation(id,"revealEyeStride");
            stream=glGetUniformLocation(id,"revealStream");
            if(glGetError()!=GL_NO_ERROR || grid<0 || stride<0 || stream<0){
                glUseProgram(0);
                reset();
                LOGI("STEREO sparse uniforms unavailable, using full reveal");
            }
        }
    }
};

inline GLuint program(const char* src,GuidedEyes& eyes,ProjectedEyes* projected=nullptr,
                      ProjectedReveal* reveal=nullptr,SparseProjectedReveal* donor=nullptr,
                      ProjectedEyes* projectedSharp=nullptr,GLuint* sharpenProgram=nullptr){
    const auto shader=pilivr::withGuideTrack(pilivr::projectedShader(src));
    PendingVideoProgram generic(program(shader.c_str()));
    eyes.init(shader.c_str());
    if(projected)projected->init(shader.c_str());
    if(reveal)reveal->init(shader.c_str());
    if(donor)donor->init(shader.c_str());
    if(projectedSharp && sharpenProgram){
        projectedSharp->init(shader.c_str(),true);
        if(projectedSharp->id){
            const char* kSharpenSrc=R"glsl(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D src;
out vec4 color;
vec3 adaptiveRcas(vec3 c,vec3 l,vec3 r,vec3 t,vec3 b){
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    const vec3 lumaW=vec3(0.2126,0.7152,0.0722);
    float lC=dot(c,lumaW),lL=dot(l,lumaW),lR=dot(r,lumaW),lT=dot(t,lumaW),lB=dot(b,lumaW);
    float mnL=min(lC,min(min(lL,lR),min(lT,lB)));
    float mxL=max(lC,max(max(lL,lR),max(lT,lB)));
    vec3 hitMinV=mn/max(4.0*mx,vec3(1e-4));
    vec3 hitMaxV=(1.0-mx)/max(4.0*(1.0-mn),vec3(1e-4));
    float hitMin=min(hitMinV.r,min(hitMinV.g,hitMinV.b));
    float hitMax=min(hitMaxV.r,min(hitMaxV.g,hitMaxV.b));
    float lobe=max(min(hitMin,hitMax),0.0);
    float noiseGate=smoothstep(0.015,0.065,mxL-mnL);
    float darkGate=smoothstep(0.025,0.12,mxL);
    float w=-min(lobe,0.10)*noiseGate*darkGate;
    vec3 sharp=(c+w*(l+r+t+b))/max(1.0+4.0*w,0.5);
    return clamp(sharp,0.0,1.0);
}
void main(){
    ivec2 coord=ivec2(gl_FragCoord.xy);
    ivec2 dims=textureSize(src,0);
    vec3 c=texelFetch(src,clamp(coord,ivec2(0),dims-1),0).rgb;
    vec3 l=texelFetch(src,clamp(coord+ivec2(-1,0),ivec2(0),dims-1),0).rgb;
    vec3 r=texelFetch(src,clamp(coord+ivec2( 1,0),ivec2(0),dims-1),0).rgb;
    vec3 t=texelFetch(src,clamp(coord+ivec2(0,-1),ivec2(0),dims-1),0).rgb;
    vec3 b=texelFetch(src,clamp(coord+ivec2(0, 1),ivec2(0),dims-1),0).rgb;
    color=vec4(adaptiveRcas(c,l,r,t,b),1.);
}
)glsl";
            try{
                PendingVideoProgram sharp(program(kSharpenSrc));
                glUseProgram(sharp.id);
                const GLint sampler=glGetUniformLocation(sharp.id,"src");
                if(sampler>=0)glUniform1i(sampler,0);
                glcheck("sharpen uniforms");
                require(sampler>=0,"Missing sharpening source sampler");
                *sharpenProgram=sharp.release();
            }catch(const std::exception& e){
                glUseProgram(0);
                projectedSharp->reset();
                LOGI("STEREO using per-eye sharpening: %s",e.what());
            }
        }
    }
    return generic.release();
}

struct Movie {
    GuidedEyes guidedSource,guidedMid;
    ProjectedEyes projectedEyes,projectedEyesSharp;
    ProjectedReveal projectedReveal;
    SparseProjectedReveal projectedRevealDonor;
    pilivr::EcoCadence ecoCadence;
    int64_t ecoPeriod=0;
    static std::array<float,4> filmCrop(bool cover,float aspect,int w,int h){
        if(!cover)return {0.f,0.f,1.f,1.f};
        const float dst=float(w)/float(h),src=std::max(.01f,aspect);
        const float rw=std::min(1.f,dst/src),rh=std::min(1.f,src/dst);
        return {(1.f-rw)*.5f,(1.f-rh)*.5f,rw,rh};
    }
    App& app;
    JNIEnv* env;
    GLuint input=0,fbo=0;
    GLuint reduce=0,reduce2d=0,reduceBox2d=0,luma=0,stereo=0,stereo2d=0,intermediate=0;
    GLuint gray=0,stereoGuide=0;
    GLint intermediateGuide=-1,stereo2dGuideMode=-1,stereo2dGuide=-1;
    GLint stereo2dReach=-1,stereo2dHasReach=-1,stereo2dHasBgCache=-1;
    GLint stereo2dHasDonorMap=-1,stereo2dEyeViewport=-1;
    bool guideUnavailable=false;
    pilivr::StereoProjector projector;
    pilivr::ProjectedBgCache bgCache{true};
    int64_t bgLastRenderPts=-1,bgClockNs=0,bgLastWallNs=0,bgCacheFramePts=-1;
    void resetBgCache(){
        bgCache.reset();
        bgLastRenderPts=-1;bgClockNs=0;bgLastWallNs=0;bgCacheFramePts=-1;
    }
    GLuint rgb[2]{},lum[2]{},motionMap[2]{},priorFlow[2]{};
    GLenum sourceFormat = GL_RGBA8; bool sourceFormatProbed = false;
    int rgbW=0, rgbH=0, maxTexSize=4096;
    GLint reduceTransform=-1,reduceMovie=-1,reduce2dSrc=-1,reduceBox2dSrc=-1,reduceBox2dHalf=-1,lumaSrc=-1,lumaDetail=-1;
    GLint stereoTransform=-1,stereoMovie=-1,flatCrop=-1,flatFade=-1;
    GLint stereo2dMovie=-1,stereo2dDepth=-1,stereo2dOffset=-1,stereo2dConv=-1,stereo2dSbs=-1,stereo2dEye=-1,stereo2dRect=-1,stereo2dEyeOrigin=-1;
    GLint stereo2dInvMovieSize=-1,stereo2dEdgeMode=-1,stereo2dFadeStrength=-1;
    GLint stereo2dBandRange=-1,stereo2dBgFilled=-1,stereo2dFgClean=-1,stereo2dLdiEnabled=-1;
    GLint intermediateMid=-1,intermediateOffset=-1,intermediateConv=-1,intermediateEye=-1,intermediateEyeOrigin=-1;
    GLint intermediateBias=-1,intermediateCamera=-1,intermediateEncoding=-1,predictionBias=-1;
    GLuint predictionGuide=0;
    GLint intermediateInvMovieSize=-1,intermediateInvFlowSize=-1,intermediateEdgeMode=-1,intermediateFadeStrength=-1,intermediateRect=-1;
    GLint stereo2dHeadParallax=-1,intermediateHeadParallax=-1;
    std::array<GLint,6> intermediateSamplers{};
    GLint grayDepth=-1,grayPx=-1,grayInverse=-1,grayFpsReal=-1,grayFpsInterp=-1,grayInterpOn=-1;
    GLint grayTimings=-1,grayHtp=-1,grayIo=-1;
    float htpNpu=-1.f,htpWait=-1.f,htpRpc=-1.f,htpVtcm=-1.f,htpP95=-1.f;
    int htpIo=0;
    float signalFps=-1.f,graphMs=-1.f,processMs=-1.f;
    using MotionEstimate=void(*)(GLuint,GLuint,GLuint);
    MotionEstimate estimate=nullptr;
    bool motionReady=false;
    Disparity disparity;
    DisparityGpu disparityGpu;
    pilivr::VodLookaheadRing vodRing;
    pilivr::TemporalFrameParams vodTempParams[pilivr::VodLookaheadRing::kCapacity]{};
    DisparityPreset vodPresets[pilivr::VodLookaheadRing::kCapacity]{};
    int vodRgbW=0, vodRgbH=0, vodDepthW=0, vodDepthH=0, vodColorW=0, vodColorH=0;
    bool vodOomDisabled=false;
    bool lastWasVodLdi=false;
    static constexpr int kLdiMaxPixels = 960 * 540;
    static constexpr int64_t kVodRingMaxSourcePixels = 2560LL * 1440LL;
#if PILI_TEST
    VideoDiagnostics diag;
    bool gpuSurface=false;
#endif
    CaptionFilter captionFilter;
    pilivr::OverlayMaskBuilder overlayMaskBuilder;
    CaptionLayers captions;
    CaptionBox captionBox;
    int captionBoxW=0,captionBoxH=0;
    std::vector<float> cpuDepthRgba;
    // A partially constructed Movie also has to drop the first NDK handle
    // if the activity is destroyed while creating the subtitle texture.
    using SurfaceHandle=std::unique_ptr<ASurfaceTexture,decltype(&ASurfaceTexture_release)>;
    SurfaceHandle subtitleTexture{nullptr,ASurfaceTexture_release};
    GLuint subtitleInput=0;
    uint64_t lastSubtitle=0;
    int subtitleRetries=0;
    bool hasSubtitle=false;
    float subtitleTransform[16]{};
    SurfaceHandle danmakuTexture{nullptr,ASurfaceTexture_release};
    GLuint danmakuInput=0;
    uint64_t lastDanmaku=0;
    int danmakuRetries=0,lastDanmakuRc=-999;
    bool hasDanmaku=false;
    float danmakuTransform[16]{};
    SurfaceHandle texture{nullptr,ASurfaceTexture_release};
    float transform[16]{};
    std::unique_ptr<Zip> z320,z384,z512,z448,z518;

    pilivr::DepthStream<pilivr::DepthPacket>& depthStream;
    pilivr::DepthScene scene;
    bool disableAnchorFlow=false;
    GLuint anchorGuide=0,anchorLum[2]{},anchorMotion[2]{};
    int guideW=0,guideH=0;
    uint64_t uploadedSequence=0;
    double postHostMs=0.;
    // The two existing RGB slots alternate. Retain the matching low-res
    // guide for one source interval so the async depth belongs to this RGB.
    struct HeldInput {
        int index=-1;
        int64_t pts=0;
        Clock::time_point started{};
        bool cut=false, visualCut=false, gap=false;
        bool motion=false, pair=false;
        pilivr::VerifiedMotion verified{};
        int64_t flowFromPts=-1;

        // A drain crosses this boundary alone. An immediate output that
        // skips this frame crosses both this boundary and the incoming one.
        struct Boundary {
            bool cut,visualCut,gap;
            // Normalization can still detect a chroma cut after staging.
            constexpr bool cacheCut(bool emittedCut) const {
                return emittedCut || visualCut || gap;
            }
        };
        constexpr Boundary mergeBoundary(Boundary next) const {
            if(index<0)return next;
            return {next.cut || cut || visualCut || gap,
                    next.visualCut || visualCut || cut,next.gap || gap};
        }
    } held;
    // While the decoder captures C, interpolation still needs A and B, as
    // well as A -> B. Rotate ownership without copying full-size images.
    GLuint motionLeft=0,heldFlow[2]{};
    GLuint cameraColor=0,cameraProgram=0;
    GLuint sharpColor=0,sharpenProgram=0;
    int sharpW=0,sharpH=0;
    GLint cameraPhase=-1,cameraEncoding=-1;
    bool cameraUnavailable=false;
    std::vector<uint16_t> heldForward,heldReverse;
    bool motionHoldFailed=false;
    void invalidateDepth(bool resetScene=true){
        // Invalidation can cancel a pending drain or capture. Discard the
        // background history together with any unconsumed held boundary.
        resetBgCache();
        held={};
        app.motionLeadUs=0;
        app.motionDelayMs=0;
        depthStream.reset();
        if(resetScene) scene.reset();
        uploadedSequence=0;
    }
    // This flow pair goes directly from the last completed job to the
    // current guide. Adjacent motionMap[] stays available for FRC and LDI.
    bool alignAnchor(Zip& zip,int64_t outputPts){
        const auto& anchor=depthStream.anchor;
        if(disableAnchorFlow || !motionReady || !disparityGpu.pAlignDepth ||
           (anchor.pts>0 && outputPts==anchor.pts)) return false;
        if(!anchorGuide || guideW!=zip.w || guideH!=zip.h){
            glDeleteTextures(1,&anchorGuide);
            anchorGuide=tryMakeTexture(zip.w,zip.h,GL_RGBA8);
            guideW=zip.w; guideH=zip.h;
            uploadedSequence=0;
        }
        if(!anchorLum[0]){
            for(int i=0;i<2;++i){
                anchorLum[i]=tryMakeTexture(960,536,GL_R8);
                anchorMotion[i]=tryMakeTexture(120,67,GL_RGBA16F);
            }
        }
        if(!anchorGuide || !anchorLum[0] || !anchorLum[1] || !anchorMotion[0] || !anchorMotion[1]){
            disableAnchorFlow=true;
            LOGE("DEPTH anchor flow textures unavailable");
            return false;
        }
        if(uploadedSequence!=anchor.sequence){
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,anchorGuide);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,zip.w,zip.h,GL_RGBA,GL_UNSIGNED_BYTE,anchor.rgba.data());
            copyLuma(anchorGuide,anchorLum[0]);
            uploadedSequence=anchor.sequence;
        }
        copyLuma(zip.small,anchorLum[1]);
        estimate(anchorLum[0],anchorLum[1],anchorMotion[0]);
        estimate(anchorLum[1],anchorLum[0],anchorMotion[1]);
        const GLenum error=glGetError();
        if(error==GL_NO_ERROR) return true;
        disableAnchorFlow=true;
        LOGE("DEPTH disabling anchor motion (0x%x)",unsigned(error));
        return false;
    }

    PixelReadback rgbaReadback,motionReadback;
    struct PendingCapture {
        bool valid=false, rgbaReady=false, motionReady=false;
        bool pairGap=false,sceneBoundary=false;
        pilivr::VerifiedMotion verified{};
        bool motionTokenReady[2]{false,false};
        Zip* zip=nullptr;
        int sourceIndex=-1,outputIndex=-1;
        int64_t timestamp=0,flowFromPts=-1;
        Clock::time_point started{};
        double captureMs=0.;
        Clock::time_point outputStarted{};
        bool drain=false;
        int rgbaToken=-1, motionToken[2]{-1,-1};
        bool temporalCandidate=false, reproject=false, pausedOrPreview=false, depthRedraw=false;
        std::vector<uint16_t> motionForward, motionReverse;
        PendingCapture():motionForward(120*67*4),motionReverse(120*67*4){}
        void clear(){
            valid=false; rgbaReady=false; motionReady=false;drain=false; zip=nullptr;pairGap=sceneBoundary=false;verified={};
            sourceIndex=outputIndex=-1; timestamp=0; flowFromPts=-1; rgbaToken=-1;
            motionToken[0]=motionToken[1]=-1; motionTokenReady[0]=motionTokenReady[1]=false;
            temporalCandidate=false; reproject=false; pausedOrPreview=false; depthRedraw=false;
        }
    } pending;

    void restoreHeldMotion(const HeldInput& output,bool rotateFlow){
        // Even without a motion hold, the incoming flow and its PTS
        // cannot describe the frame being emitted.
        pending.verified=output.verified;
        pending.flowFromPts=output.flowFromPts;
        pending.temporalCandidate=pending.reproject=rotateFlow && output.motion && output.pair;
        if(!rotateFlow)return;
        std::swap(heldFlow,motionMap);
        heldForward.swap(pending.motionForward);
        heldReverse.swap(pending.motionReverse);
        pending.outputIndex=output.index;
    }

    // Only GL resources live here. The worker owns the active model.
    Zip& getZip(int mode){
#ifdef PILI_DA2_VARIANT
        if(mode==448){
            z518.reset();
            if(!z448){ z448=std::make_unique<Zip>(app.assets,448,252,nullptr); }
            return *z448;
        }
        z448.reset();
        if(!z518){ z518=std::make_unique<Zip>(app.assets,518,294,nullptr); }
        return *z518;
#else
        const int target=(mode==320||mode==384||mode==512)?mode:384;
        if(target==320){
            if(!z320){ z320=std::make_unique<Zip>(app.assets,320,192,nullptr); }
            return *z320;
        }
        if(target==512){
            if(!z512){ z512=std::make_unique<Zip>(app.assets,512,288,nullptr); }
            return *z512;
        }
        if(!z384){ z384=std::make_unique<Zip>(app.assets,384,224,nullptr); }
        return *z384;
#endif
    }

    bool ensureSourceTextures(int srcW, int srcH, int eyeW, int stereoMode) {
        if (!sourceFormatProbed) {
            sourceFormatProbed = true;
            while (glGetError() != GL_NO_ERROR) {}
            GLint prevFbo = 0, prevTex = 0;
            glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFbo);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
            GLuint testTex = makeVideoTexture(16, 16, GL_RGB10_A2);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, testTex, 0);
            const bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE
                && glGetError() == GL_NO_ERROR;
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
            glBindFramebuffer(GL_FRAMEBUFFER, GLuint(prevFbo));
            glBindTexture(GL_TEXTURE_2D, GLuint(prevTex));
            glDeleteTextures(1, &testTex);
            while (glGetError() != GL_NO_ERROR) {}
            sourceFormat = complete ? GL_RGB10_A2 : GL_RGBA8;
            LOGI("SOURCE_FMT %s", sourceFormat==GL_RGB10_A2?"RGB10_A2":"RGBA8");
        }
        const SourceTexSize sz = resolveSourceTexSize(srcW, srcH, eyeW, stereoMode, maxTexSize);
        if (rgb[0] && rgb[1] && rgbW == sz.w && rgbH == sz.h) return false;
        glDeleteTextures(1,&motionLeft);
        motionLeft=0;
        glDeleteTextures(1,&cameraColor);
        cameraColor=0;
        cameraUnavailable=false;
        glDeleteTextures(1,&sharpColor);
        sharpColor=0;
        sharpW=sharpH=0;
        motionHoldFailed=false;
        for (int i = 0; i < 2; ++i) {
            if (rgb[i]) glDeleteTextures(1, &rgb[i]);
            rgb[i]=0;
            rgb[i]=makeVideoTexture(sz.w,sz.h,sourceFormat);
        }
        rgbW = sz.w; rgbH = sz.h;
        releaseVodRingTextures();
        LOGI("SOURCE_TEX %dx%d (src=%dx%d)", rgbW, rgbH, srcW, srcH);
        return true;
    }
    static void computeLdiColorSize(int srcW,int srcH,int dw,int dh,int& cw,int& ch){
        if(srcW<=0||srcH<=0){ cw=dw; ch=dh; return; }
        const double pixels=double(srcW)*double(srcH);
        const double scale=(pixels>double(kLdiMaxPixels))?std::sqrt(double(kLdiMaxPixels)/pixels):1.0;
        int w=std::clamp(int(std::lround(double(srcW)*scale))&~1,2,std::min(srcW,1280));
        int h=std::clamp(int(std::lround(double(srcH)*scale))&~1,2,std::min(srcH,1280));
        cw=std::max(2,w);
        ch=std::max(2,h);
    }
    static GLuint tryMakeTexture(int w,int h,GLenum fmt){
        return makeVideoTexture(w,h,fmt,false,true);
    }
    bool ensureMotionHold(){
        if(motionHoldFailed)return false;
        if(!motionLeft)motionLeft=tryMakeTexture(rgbW,rgbH,sourceFormat);
        for(auto& flow:heldFlow)if(!flow)flow=tryMakeTexture(120,67,GL_RGBA16F);
        if(!motionLeft || !heldFlow[0] || !heldFlow[1]){
            motionHoldFailed=true;
            LOGE("INTERPOLATE depth staging unavailable, keeping immediate output");
            return false;
        }
        if(heldForward.empty()){
            heldForward.resize(pending.motionForward.size());
            heldReverse.resize(pending.motionReverse.size());
        }
        return true;
    }
    void releaseVodRingTextures(){
        for(int i=0;i<pilivr::VodLookaheadRing::kCapacity;++i){
            auto& s=vodRing.slot(i);
            GLuint texs[]={s.rgbTex,s.halfRgbTex,s.smallTex,s.preDepthTex,s.fwdFlowTex,s.revFlowTex,s.overlayMaskTex,s.anchorFwd,s.anchorRev};
            for(GLuint t:texs) if(t) glDeleteTextures(1,&t);
            s.rgbTex=s.halfRgbTex=s.smallTex=s.preDepthTex=s.fwdFlowTex=s.revFlowTex=s.overlayMaskTex=0;
            s.hasOverlayMask=false;
            s.anchorFwd=s.anchorRev=0;
            s.hasAnchorFlow=false;
        }
        vodRgbW=vodRgbH=vodDepthW=vodDepthH=vodColorW=vodColorH=0;
        vodRing.reset();
        app.ldiLookaheadDelayMs=0;
    }
    bool ensureVodSlotTextures(pilivr::VodRingSlot& s,int dw,int dh,int cw,int ch){
        if(vodRgbW!=rgbW||vodRgbH!=rgbH||vodDepthW!=dw||vodDepthH!=dh||vodColorW!=cw||vodColorH!=ch){
            releaseVodRingTextures();
            vodRgbW=rgbW; vodRgbH=rgbH; vodDepthW=dw; vodDepthH=dh; vodColorW=cw; vodColorH=ch;
        }
        if(!s.rgbTex) s.rgbTex=tryMakeTexture(rgbW,rgbH,sourceFormat);
        if(!s.halfRgbTex) s.halfRgbTex=tryMakeTexture(cw,ch,GL_RGBA8);
        if(!s.smallTex) s.smallTex=tryMakeTexture(dw,dh,GL_RGBA8);
        if(!s.preDepthTex) s.preDepthTex=tryMakeTexture(dw,dh,GL_RGBA16F);
        bool ok=s.rgbTex && s.halfRgbTex && s.smallTex && s.preDepthTex;
        if(ok && motionReady){
            if(!s.fwdFlowTex) s.fwdFlowTex=tryMakeTexture(120,67,GL_RGBA16F);
            if(!s.revFlowTex) s.revFlowTex=tryMakeTexture(120,67,GL_RGBA16F);
            ok=s.fwdFlowTex && s.revFlowTex;
        }
        if(!ok){
            LOGE("VOD lookahead texture OOM (%dx%d / %dx%d); falling back to causal LDI",rgbW,rgbH,cw,ch);
            releaseVodRingTextures();
            vodOomDisabled=true;
            return false;
        }
        return true;
    }
    void copyTex2d(GLuint src,GLuint dst,int w,int h){
        attach(fbo,dst);
        glUseProgram(reduce2d);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,src);
        glUniform1i(reduce2dSrc,0);
        glViewport(0,0,w,h); glDrawArrays(GL_TRIANGLES,0,3);
    }
    void downsampleBox2d(GLuint src,GLuint dst,int srcW,int srcH,int dstW,int dstH){
        if(srcW<dstW*2 && srcH<dstH*2){ copyTex2d(src,dst,dstW,dstH); return; }
        attach(fbo,dst);
        glUseProgram(reduceBox2d);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,src);
        glUniform1i(reduceBox2dSrc,0);
        glUniform2f(reduceBox2dHalf,0.25f/float(std::max(1,dstW)),0.25f/float(std::max(1,dstH)));
        glViewport(0,0,dstW,dstH); glDrawArrays(GL_TRIANGLES,0,3);
    }

private:
    // Finish construction before acquiring GL handles so an exception in
    // shader, texture or JNI setup runs the same destructor as normal exit.
    Movie(App& app,JNIEnv* env,pilivr::DepthStream<pilivr::DepthPacket>& stream)
        :app(app),env(env),depthStream(stream){
        std::lock_guard lock(app.frameMutex);
        app.frameRingClosing=false;
    }
public:
    Movie(App& app,JNIEnv* env,pilivr::DepthStream<pilivr::DepthPacket>& stream,bool directDepth)
        :Movie(app,env,stream){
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
uniform mat4 transform;
uniform vec2 crop;
uniform float fade;
in vec2 uv;
out vec4 color;
void main(){
    vec2 p=0.5+(uv-0.5)*crop;
    float alpha=1.;
    if(fade>=0.){
        vec2 a=smoothstep(vec2(0.),max(vec2(.025,.03)*fade,vec2(1e-5)),min(uv,1.-uv));
        alpha=a.x*a.y;
    }
    color=vec4(texture(movie,(transform*vec4(p,0.,1.)).xy).rgb*alpha,alpha);
}
)glsl");
        gray=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D depthMap;
uniform highp vec2 px;
uniform highp float invGamma;
uniform highp float fpsReal;
uniform highp float fpsInterp;
uniform int interpOn;
uniform highp vec4 htpTimes; // accelerator excluding wait, wait, host RPC, VTCM acquisition
uniform highp vec2 htpIoInfo; // graph wall P95, input/output buffer mode
uniform highp vec4 timings; // track fps, SurfaceTexture signals/s, graph ms, latch-to-publish ms
in vec2 uv;
out vec4 color;

// 5x7 bitmap glyphs packed as 7 rows of 5 bits (MSB left).
// Codes: 0-9 = digits, 10='.', 11='/', 12='O', 13='F', 14='P', 15='S', 16='-', 17=' '
int glyphRow(int ch, int r){
    if(ch==0){ int g[7]=int[7](14,17,19,21,25,17,14); return g[r]; }
    if(ch==1){ int g[7]=int[7](4,12,4,4,4,4,14); return g[r]; }
    if(ch==2){ int g[7]=int[7](14,17,1,6,8,16,31); return g[r]; }
    if(ch==3){ int g[7]=int[7](14,17,1,6,1,17,14); return g[r]; }
    if(ch==4){ int g[7]=int[7](2,6,10,18,31,2,2); return g[r]; }
    if(ch==5){ int g[7]=int[7](31,16,30,1,1,17,14); return g[r]; }
    if(ch==6){ int g[7]=int[7](6,8,16,30,17,17,14); return g[r]; }
    if(ch==7){ int g[7]=int[7](31,1,2,4,8,8,8); return g[r]; }
    if(ch==8){ int g[7]=int[7](14,17,17,14,17,17,14); return g[r]; }
    if(ch==9){ int g[7]=int[7](14,17,17,15,1,2,12); return g[r]; }
    if(ch==10){ int g[7]=int[7](0,0,0,0,0,12,12); return g[r]; }
    if(ch==11){ int g[7]=int[7](1,2,2,4,8,8,16); return g[r]; }
    if(ch==12){ int g[7]=int[7](14,17,17,17,17,17,14); return g[r]; }
    if(ch==13){ int g[7]=int[7](31,16,16,30,16,16,16); return g[r]; }
    if(ch==14){ int g[7]=int[7](30,17,17,30,16,16,16); return g[r]; }
    if(ch==15){ int g[7]=int[7](15,16,16,14,1,1,30); return g[r]; }
    if(ch==16){ int g[7]=int[7](0,0,0,14,0,0,0); return g[r]; }
    if(ch==18){ int g[7]=int[7](30,17,17,30,20,18,17); return g[r]; } // R
    if(ch==19){ int g[7]=int[7](14,17,16,16,16,17,14); return g[r]; } // C
    if(ch==20){ int g[7]=int[7](14,4,4,4,4,4,14); return g[r]; } // I
    if(ch==21){ int g[7]=int[7](17,25,25,21,19,19,17); return g[r]; } // N
    if(ch==22){ int g[7]=int[7](17,17,17,31,17,17,17); return g[r]; } // H
    if(ch==23){ int g[7]=int[7](31,4,4,4,4,4,4); return g[r]; } // T
    if(ch==24){ int g[7]=int[7](31,16,16,30,16,16,31); return g[r]; } // E
    if(ch==25){ int g[7]=int[7](17,27,21,21,17,17,17); return g[r]; } // M
    if(ch==26){ int g[7]=int[7](17,17,17,17,17,17,14); return g[r]; } // U
    if(ch==27){ int g[7]=int[7](17,17,17,21,21,27,17); return g[r]; } // W
    if(ch==28){ int g[7]=int[7](14,17,17,31,17,17,17); return g[r]; } // A
    if(ch==29){ int g[7]=int[7](17,17,17,17,17,10,4); return g[r]; } // V
    return 0;
}

int timingGlyph(int line,int ci){
    // SRC and IN are rates. HTP times the background graph. PIPE times the video path.
    if(ci<4){
        if(line==1)return ivec4(15,18,19,17)[ci];
        if(line==2)return ivec4(20,21,17,17)[ci];
        if(line==3)return ivec4(22,23,14,17)[ci];
        if(line==4)return ivec4(14,20,14,24)[ci]; // PIPE
        if(line==5)return ivec4(21,14,26,17)[ci]; // NPU
        if(line==6)return ivec4(27,28,20,23)[ci]; // WAIT
        if(line==7)return ivec4(18,14,19,17)[ci]; // RPC
        if(line==8)return ivec4(29,23,19,25)[ci]; // VTCM
        if(line==9)return ivec4(14,9,5,17)[ci];   // P95
        return ivec4(20,12,17,17)[ci];           // IO
    }
    if(line==10){
        if(ci<6||ci>8)return 17;
        int mode=int(htpIoInfo.y);
        if(mode==1)return ivec3(18,28,27)[ci-6]; // RAW
        if(mode==2)return ivec3(15,22,25)[ci-6]; // SHM
        return 16;
    }
    if(ci==4)return 17;
    if(ci>=10)return line<=2?ivec3(13,14,15)[ci-10]:ivec3(17,25,15)[ci-10];
    float value=htpIoInfo.x;
    if(line<=4)value=timings[line-1];
    else if(line<=8)value=htpTimes[line-5];
    if(!(value>=0.0))return ci==7?16:17;
    int n=int(min(floor(value*10.0+0.5),9999.0));
    if(ci==5)return n<1000?17:n/1000;
    if(ci==6)return n<100?17:(n/100)%10;
    if(ci==7)return (n/10)%10;
    return ci==8?10:n%10;
}

float drawFpsBadge(highp vec2 fragPx){
    highp float cell=clamp(floor(min(px.x,px.y)/145.0),1.0,4.0);
    // Max 13 chars: "24.0/48.0 FPS" or "24.0/OFF  FPS"
    int nChars=13;
    highp float padX=cell*4.0, padY=cell*3.0;
    highp float bw=float(nChars)*cell*6.0-cell+padX*2.0;
    bool extended=px.y>=cell*111.0 && htpIoInfo.y>0.;
    highp float rows=extended?97.0:43.0;
    highp float bh=cell*rows+padY*2.0;
    highp float margin=cell*4.0;
    // Top-right corner of depth preview (uv.y==1 is top)
    highp float bx0=px.x-margin-bw;
    highp float by0=px.y-margin-bh;
    highp vec2 local=fragPx-vec2(bx0,by0);
    if(local.x<0.0||local.y<0.0||local.x>=bw||local.y>=bh) return -1.0;
    highp float safeReal=(fpsReal==fpsReal)?fpsReal:0.0;
    highp float safeInterp=(fpsInterp==fpsInterp)?fpsInterp:0.0;
    int vr=int(clamp(floor(safeReal*10.0+0.5),0.0,999.0));
    int rTens=(vr/100)%10, rOnes=(vr/10)%10, rDec=vr%10;
    int vi=int(clamp(floor(safeInterp*10.0+0.5),0.0,999.0));
    int iTens=(vi/100)%10, iOnes=(vi/10)%10, iDec=vi%10;
    int chars[13];
    chars[0]=rTens==0?17:rTens;
    chars[1]=rOnes;
    chars[2]=10;
    chars[3]=rDec;
    chars[4]=11;
    if(interpOn!=0){
        chars[5]=iTens==0?17:iTens;
        chars[6]=iOnes;
        chars[7]=10;
        chars[8]=iDec;
    }else{
        chars[5]=12; chars[6]=13; chars[7]=13; chars[8]=17;
    }
    chars[9]=17; chars[10]=13; chars[11]=14; chars[12]=15;
    highp float tx=local.x-padX;
    highp float ty=bh-padY-local.y;
    if(tx<0.0||ty<0.0||tx>=float(nChars)*cell*6.0-cell||ty>=cell*rows) return 0.0;
    int ci=clamp(int(floor(tx/(cell*6.0))),0,nChars-1);
    highp float lx=tx-float(ci)*cell*6.0;
    if(lx>=cell*5.0) return 0.0;
    int col=clamp(int(floor(lx/cell)),0,4);
    int gy=clamp(int(floor(ty/cell)),0,int(rows)-1);
    int line=gy/9,row=gy%9;
    if(row>=7)return 0.0;
    int bits=glyphRow(line==0?chars[ci]:timingGlyph(line,ci),row);
    int mask=1<<(4-col);
    return (bits&mask)!=0?1.0:0.0;
}

void main(){
    float d=texture(depthMap,vec2(uv.x,1.-uv.y)).r;
    if(invGamma>0.)d=pow(max(d*2.-1.,1.e-6),invGamma);
    vec2 rim=min(uv,1.-uv)*px;
    vec3 col=vec3(min(rim.x,rim.y)<2.?0.89:d);
    if(px.x>=96.0&&px.y>=64.0){
        float badge=drawFpsBadge(uv*px);
        if(badge>=0.0){
            vec3 bg=mix(col,vec3(0.05,0.06,0.08),0.78);
            col=badge>0.5?vec3(0.98,0.99,1.0):bg;
        }
    }
    color=vec4(col,1.);
}
)glsl");
        reduce2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
in vec2 uv;out vec4 color;
void main(){color=texture(src,uv);}
)glsl");
        reduceBox2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
uniform highp vec2 halfTexel;
in vec2 uv;out vec4 color;
void main(){
    vec4 c0=texture(src,uv+vec2(-halfTexel.x,-halfTexel.y));
    vec4 c1=texture(src,uv+vec2( halfTexel.x,-halfTexel.y));
    vec4 c2=texture(src,uv+vec2(-halfTexel.x, halfTexel.y));
    vec4 c3=texture(src,uv+vec2( halfTexel.x, halfTexel.y));
    color=0.25*(c0+c1+c2+c3);
}
)glsl");
        luma=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
uniform bool detail;
in vec2 uv;out vec4 color;
const vec3 lumaW=vec3(.2126,.7152,.0722);
float chromaEdge(vec3 diff){return length(diff-vec3(dot(diff,lumaW)));}
void main(){
    vec3 center=texture(src,uv).rgb;
    float y=dot(center,lumaW);
    if(detail){
        // The estimator sees only one channel. Preserve equal-luma edges
        // across an 8x8 block and damp fine texture that can swamp them.
        // This is the R8 matching input only. RGB and DA2 stay untouched.
        const vec2 px=3./vec2(960.,536.);
        vec3 a=texture(src,uv-px).rgb,b=texture(src,uv+px).rgb;
        vec3 c=texture(src,uv+vec2(-px.x,px.y)).rgb,d=texture(src,uv+vec2(px.x,-px.y)).rgb;
        float edge=max(chromaEdge(a-b),chromaEdge(c-d));
        y+=.55*dot(.25*(a+b+c+d)-center,lumaW)+clamp((edge-.025)*.85,0.,.25);
    }
    color=vec4(vec3(y),1.);
}
)glsl");
        stereo2d=program(R"glsl(#version 300 es
precision highp float;
precision highp int;

#ifndef PILI_SHARPENED_BASE
// The camera prepass and the per-eye fallback share the same RCAS gates.
vec3 adaptiveRcas(vec3 c,vec3 l,vec3 r,vec3 t,vec3 b){
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    const vec3 lumaW=vec3(0.2126,0.7152,0.0722);
    float lC=dot(c,lumaW),lL=dot(l,lumaW),lR=dot(r,lumaW),lT=dot(t,lumaW),lB=dot(b,lumaW);
    float mnL=min(lC,min(min(lL,lR),min(lT,lB)));
    float mxL=max(lC,max(max(lL,lR),max(lT,lB)));
    vec3 hitMinV=mn/max(4.0*mx,vec3(1e-4));
    vec3 hitMaxV=(1.0-mx)/max(4.0*(1.0-mn),vec3(1e-4));
    float hitMin=min(hitMinV.r,min(hitMinV.g,hitMinV.b));
    float hitMax=min(hitMaxV.r,min(hitMaxV.g,hitMaxV.b));
    float lobe=max(min(hitMin,hitMax),0.0);
    float noiseGate=smoothstep(0.015,0.065,mxL-mnL);
    float darkGate=smoothstep(0.025,0.12,mxL);
    float w=-min(lobe,0.10)*noiseGate*darkGate;
    vec3 sharp=(c+w*(l+r+t+b))/max(1.0+4.0*w,0.5);
    return clamp(sharp,0.0,1.0);
}
#endif

uniform highp sampler2D movie,depthMap;
uniform highp sampler2D sharpMovie;
uniform int uSharpenedSource;
#ifndef PILI_PROJECTED_EYES
uniform highp sampler2D reachMap;
uniform int hasReachMap;
uniform highp sampler2D bgCacheCol;
uniform highp sampler2D bgCacheGeom;
uniform int hasBgCache;
#endif
#if defined(PILI_PROJECTED_EYES) || defined(PILI_PROJECTED_REVEAL)
const int guideMode=0;
#elif defined(PILI_GUIDED_EYES)
uniform highp sampler2D guide;
const int guideMode=2;
#else
uniform highp sampler2D guide,uBandRange,uBgFilled,uFgClean;
uniform int guideMode,uLdiEnabled,sbs;
#endif
#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_GUIDED_EYES)
uniform highp sampler2D donorL,donorR;
uniform int hasDonorMap;
#endif
uniform float offset,convBase;
uniform int eye;
uniform vec4 sourceRect;
uniform vec2 eyeOrigin,eyeViewport,invMovieSize;
uniform vec2 headParallax;
uniform int edgeMode;
uniform float fadeStrength;
in vec2 uv;out vec4 color;

// Comfortable C1-continuous nonlinear disparity compression (matches disparity.h).
float comfortableDisp(float rawOffset,float absOff){
    const float kFarKnee=0.20;
    const float kFarHeadroom=0.14;
    const float kNearKnee=0.28;
    float t=clamp((absOff-0.032)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.22-0.06*s;
    if(rawOffset<-kFarKnee){
        float excess=-rawOffset-kFarKnee;
        return -kFarKnee-kFarHeadroom*excess/(kFarHeadroom+excess);
    }
    if(rawOffset<=kNearKnee) return rawOffset;
    float excess=rawOffset-kNearKnee;
    return kNearKnee+nearHeadroom*excess/(nearHeadroom+excess);
}

vec3 sampleAdaptive(vec2 q){
#ifdef PILI_SHARPENED_BASE
    return textureLod(sharpMovie,q,0.).rgb;
#else
    if(uSharpenedSource!=0)return textureLod(sharpMovie,q,0.).rgb;
    vec2 px=invMovieSize.x>0.0?invMovieSize:1.0/vec2(textureSize(movie,0));
    vec3 c=textureLod(movie,q,0.).rgb;
    vec3 l=textureLod(movie,clamp(q-vec2(px.x,0.),0.,1.),0.).rgb;
    vec3 r=textureLod(movie,clamp(q+vec2(px.x,0.),0.,1.),0.).rgb;
    vec3 t=textureLod(movie,clamp(q-vec2(0.,px.y),0.,1.),0.).rgb;
    vec3 b=textureLod(movie,clamp(q+vec2(0.,px.y),0.,1.),0.).rgb;
    return adaptiveRcas(c,l,r,t,b);
#endif
}

// Interleaved Gradient Noise (1/255 amplitude) eliminates 8-bit sky/dark-wall banding.
float ignDither(vec2 fragPos){
    return (fract(52.9829189*fract(dot(fragPos,vec2(0.06711056,0.00583715))))-0.5)*(1.0/255.0);
}

float edgeFadeAlpha(vec2 p){
    float k=clamp(fadeStrength/0.16,0.0,8.0);
    float ax=smoothstep(0.0,max(0.025*k,1e-5),min(p.x,1.0-p.x));
    float ay=smoothstep(0.0,max(0.03*k,1e-5),min(p.y,1.0-p.y));
    return ax*ay;
}

#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_PROJECTED_REVEAL) && !defined(PILI_GUIDED_EYES)
float jbuColorWeight(vec3 a, vec3 b){
    vec3 d = a - b;
    float e2 = dot(d, d);
    // Noise deadzone (~0.063 RGB) ignores film grain / subtle color stripes.
    float adj = max(e2 - 0.0040, 0.0);
    return exp(-adj * 26.0);
}
float jbuColumnVert(sampler2D dTex, sampler2D rgbTex, int ix, int iy0, int iy1, float fy, float qy, vec2 invD, float fSizeX, float absOff){
    ivec2 dSize = textureSize(dTex, 0);
    int ixL = max(ix - 1, 0);
    int ixR = min(ix + 1, dSize.x - 1);
    float dC0 = texelFetch(dTex, ivec2(ix, iy0), 0).r;
    float dC1 = texelFetch(dTex, ivec2(ix, iy1), 0).r;
    float dBCol = mix(dC0, dC1, fy);
    float dLT = texelFetch(dTex, ivec2(ixL, iy0), 0).r;
    float dLB = texelFetch(dTex, ivec2(ixL, iy1), 0).r;
    float dRT = texelFetch(dTex, ivec2(ixR, iy0), 0).r;
    float dRB = texelFetch(dTex, ivec2(ixR, iy1), 0).r;
    float dBL = mix(dLT, dLB, fy);
    float dBR = mix(dRT, dRB, fy);
    float hSlope = absOff * max(abs(dBCol - dBL), abs(dBR - dBCol)) * fSizeX;
    float atten = 0.55 * (1.0 - smoothstep(0.03, 0.11, hSlope));
    if(atten <= 1e-4) return dBCol;
    float uCol = (float(ix) + 0.5) * invD.x;
    float yRef = clamp(qy, 0.0, 1.0);
    vec3 cRefS = 0.25 * texture(rgbTex, vec2(max(uCol - invD.x, 0.0), yRef)).rgb
               + 0.50 * texture(rgbTex, vec2(uCol, yRef)).rgb
               + 0.25 * texture(rgbTex, vec2(min(uCol + invD.x, 1.0), yRef)).rgb;
    vec3 cTop = texture(rgbTex, vec2(uCol, (float(iy0) + 0.5) * invD.y)).rgb;
    vec3 cBot = texture(rgbTex, vec2(uCol, (float(iy1) + 0.5) * invD.y)).rgb;
    float wt = (1.0 - fy) * jbuColorWeight(cRefS, cTop);
    float wb = fy * jbuColorWeight(cRefS, cBot);
    float wSum = wt + wb;
    float dJbu = (wSum > 1e-5) ? (wt * dC0 + wb * dC1) / wSum : dBCol;
    return dBCol + atten * (dJbu - dBCol);
}

float sampleDepthJbu(vec2 q, float absOff){
    ivec2 dSize = textureSize(depthMap, 0);
    vec2 fSize = vec2(max(dSize, ivec2(1)));
    vec2 tc = q * fSize - 0.5;
    ivec2 i0 = clamp(ivec2(floor(tc)), ivec2(0), dSize - 1);
    ivec2 i1 = min(i0 + 1, dSize - 1);
    vec2 f = clamp(tc - vec2(i0), 0.0, 1.0);
    float d00 = texelFetch(depthMap, i0, 0).r;
    float d10 = texelFetch(depthMap, ivec2(i1.x, i0.y), 0).r;
    float d01 = texelFetch(depthMap, ivec2(i0.x, i1.y), 0).r;
    float d11 = texelFetch(depthMap, i1, 0).r;
    float dTop = mix(d00, d10, f.x);
    float dBot = mix(d01, d11, f.x);
    float dBilin = mix(dTop, dBot, f.y);
    float dMin = min(min(d00, d10), min(d01, d11));
    float dMax = max(max(d00, d10), max(d01, d11));
    // Fast-path skip on flat depth regions (>75% of pixels): zero extra movie fetches.
    if(dMax - dMin < 0.008) return dBilin;
    vec2 invD = 1.0 / fSize;
    // Column-aligned vertical JBU only: C0-continuous across cells, slope-attenuated.
    float dV0 = jbuColumnVert(depthMap, movie, i0.x, i0.y, i1.y, f.y, q.y, invD, fSize.x, absOff);
    float dV1 = jbuColumnVert(depthMap, movie, i1.x, i0.y, i1.y, f.y, q.y, invD, fSize.x, absOff);
    return mix(dV0, dV1, f.x);
}

vec4 fetchLdiCtrlVert(int col, int y0, int y1, float fy){
    vec4 a = texelFetch(depthMap, ivec2(col, y0), 0);
    if(y0 == y1) return a;
    vec4 b = texelFetch(depthMap, ivec2(col, y1), 0);
    bool aOn = a.a >= 0.03;
    bool bOn = b.a >= 0.03;
    if(aOn && bOn) return mix(a, b, fy);
    if(aOn) return vec4(mix(a.r, b.r, fy), a.g, a.b, a.a * (1.0 - fy));
    if(bOn) return vec4(mix(a.r, b.r, fy), b.g, b.b, b.a * fy);
    return vec4(mix(a.r, b.r, fy), a.g, a.b, 0.0);
}

// Pruned source-space continuous-interval two-layer LDI evaluator.
// Out-of-band pixels (rMin == 0 on both bracket rows, ~85%+) return sampleAdaptive(baseUv).
vec3 evalLocalLdiOrBase(vec2 p, vec2 baseUv, float s, float absOff, float hpY){
    ivec2 dSize = textureSize(depthMap, 0);
    vec2 fSize = vec2(max(dSize, ivec2(1)));
    int dx = clamp(int(p.x * fSize.x), 0, dSize.x - 1);
    float fyFull = clamp(p.y * fSize.y - 0.5, 0.0, fSize.y - 1.001);
    int y0 = int(floor(fyFull));
    int y1 = min(y0 + 1, dSize.y - 1);
    float fy = fyFull - float(y0);

    ivec4 rng0 = ivec4(floor(texelFetch(uBandRange, ivec2(dx, y0), 0) * 255.0 + 0.5));
    ivec4 rng1 = (y1 != y0) ? ivec4(floor(texelFetch(uBandRange, ivec2(dx, y1), 0) * 255.0 + 0.5)) : rng0;
    int rMin0 = (eye == 0) ? rng0.r : rng0.b;
    int rMax0 = (eye == 0) ? rng0.g : rng0.a;
    int rMin1 = (eye == 0) ? rng1.r : rng1.b;
    int rMax1 = (eye == 0) ? rng1.g : rng1.a;
    if(rMin0 == 0 && rMin1 == 0) return sampleAdaptive(baseUv);
    int rMin = (rMin0 == 0) ? rMin1 : ((rMin1 == 0) ? rMin0 : min(rMin0, rMin1));
    int rMax = max(rMax0, rMax1);

    int uLo = clamp(dx + rMin - 128, 0, dSize.x - 2);
    int uHi = clamp(dx + rMax - 128, uLo, dSize.x - 2);
    int maxEnd = min(uHi, uLo + 28);

    float targetX = p.x * fSize.x;
    float bestFgD = -1e5, fgU = p.x, fgConf = 0.0;
    vec4 bestFgTap = vec4(0.0);
    bool fgHit = false;
    float bestBgD = -1e5, bgU = p.x, bgConf = 0.0;
    bool bgHit = false;

    vec4 c0 = fetchLdiCtrlVert(uLo, y0, y1, fy);
    for(int k = uLo; k <= maxEnd; ++k){
        vec4 c1 = fetchLdiCtrlVert(k + 1, y0, y1, fy);
        float u0 = float(k) + 0.5;
        float u1 = float(k + 1) + 0.5;
        if(max(c0.a, c1.a) >= 0.03){
            // [1] Foreground continuous interval intersection (nearest-layer wins; premultiplied alpha).
            if(abs(c1.g - c0.g) <= 0.24){
                float x0 = u0 - s * fSize.x * comfortableDisp(c0.g - 0.5 - convBase, absOff);
                float x1 = u1 - s * fSize.x * comfortableDisp(c1.g - 0.5 - convBase, absOff);
                float lo = min(x0, x1), hi = max(x0, x1);
                if(targetX >= lo && targetX <= hi){
                    float denom = x1 - x0;
                    float t = (abs(denom) > 1e-5) ? clamp((targetX - x0) / denom, 0.0, 1.0) : 0.5;
                    float dHit = mix(c0.g, c1.g, t);
                    float uCand = clamp(mix(u0, u1, t) / fSize.x, 0.0, 1.0);
                    float yCand = clamp(p.y - hpY * comfortableDisp(dHit - 0.5 - convBase, absOff), 0.0, 1.0);
                    vec4 fgTap = texture(uFgClean, vec2(uCand, yCand));
                    if(fgTap.a > 0.01){
                        if(dHit > bestFgD){
                            bestFgD = dHit;
                            fgU = uCand;
                            fgConf = mix(c0.a, c1.a, t);
                            bestFgTap = fgTap;
                            fgHit = true;
                        }
                    }
                }
            }
            // [2] Background continuous interval intersection (un-dragged BG + unified hidden BG).
            if(abs(c1.b - c0.b) <= 0.12){
                float x0 = u0 - s * fSize.x * comfortableDisp(c0.b - 0.5 - convBase, absOff);
                float x1 = u1 - s * fSize.x * comfortableDisp(c1.b - 0.5 - convBase, absOff);
                float lo = min(x0, x1), hi = max(x0, x1);
                if(targetX >= lo && targetX <= hi){
                    float denom = x1 - x0;
                    float t = (abs(denom) > 1e-5) ? clamp((targetX - x0) / denom, 0.0, 1.0) : 0.5;
                    float dHit = mix(c0.b, c1.b, t);
                    if(dHit > bestBgD){
                        bestBgD = dHit;
                        bgU = clamp(mix(u0, u1, t) / fSize.x, 0.0, 1.0);
                        bgConf = mix(c0.a, c1.a, t);
                        bgHit = true;
                    }
                }
            }
        }
        c0 = c1;
    }

    if(!fgHit && !bgHit) return sampleAdaptive(baseUv);

    // Depth-buffer Z-test: if hidden dBg from a nearby cliff projected underneath solid
    // out-of-band foreground (outside R_FG), the nearer solid foreground occludes that BG.
    if(!fgHit && bgHit){
        vec4 baseCtrl = texture(depthMap, baseUv);
        if(baseCtrl.a < 0.30 && baseCtrl.r > bestBgD + 0.035){
            return sampleAdaptive(baseUv);
        }
    }

    float fgA = fgHit ? clamp(bestFgTap.a, 0.0, 1.0) : 0.0;
    vec3 fgPremul = vec3(0.0);
    if(fgHit){
        float fgY = clamp(p.y - hpY * comfortableDisp(bestFgD - 0.5 - convBase, absOff), 0.0, 1.0);
        float coreBlend = smoothstep(0.48, 0.82, fgA);
        if(coreBlend <= 0.001){
            fgPremul = bestFgTap.rgb;
        }else if(coreBlend >= 0.999){
            fgPremul = sampleAdaptive(vec2(fgU, fgY)) * fgA;
        }else{
            fgPremul = mix(bestFgTap.rgb, sampleAdaptive(vec2(fgU, fgY)) * fgA, coreBlend);
        }
    }

    vec3 bgCol = vec3(0.0);
    if(fgA < 0.995){
        if(bgHit){
            float bgY = clamp(p.y - hpY * comfortableDisp(bestBgD - 0.5 - convBase, absOff), 0.0, 1.0);
            vec2 uvBg = vec2(bgU, bgY);
            vec4 bgFill = texture(uBgFilled, uvBg);
            if(bgFill.a <= 0.005){
                bgCol = sampleAdaptive(uvBg);
            }else if(bgFill.a >= 0.995){
                bgCol = bgFill.rgb;
            }else{
                bgCol = mix(sampleAdaptive(uvBg), bgFill.rgb, bgFill.a);
            }
        }else{
            bgCol = sampleAdaptive(baseUv);
        }
    }

    vec3 ldiCol = clamp(fgPremul + (1.0 - fgA) * bgCol, 0.0, 1.0);
    float wLdi = clamp(max(fgConf, bgConf), 0.0, 1.0);
    if(wLdi >= 0.999) return ldiCol;
    return mix(sampleAdaptive(baseUv), ldiCol, wLdi);
}

#endif
// PILI_PROJECTED_LAYERS

vec3 projectedColor(vec2 center,vec2 source,vec3 layer,float scale,float eyeReach,vec4 rect){
#ifdef PILI_PROJECTED_EYES
    return sampleAdaptive(source);
#else
    vec3 base=sampleAdaptive(source);
    return extendBackground(movie,depthMap,center,source,base,layer,scale,reachMap,hasReachMap,eyeReach,rect);
#endif
}
vec2 projectedUv(vec2 center,float dirX,float d,vec4 rect){
    return vec2(clamp(center.x+dirX*d,rect.x,rect.x+rect.z),center.y);
}
#ifndef PILI_PROJECTED_EYES
float fetchReach(ivec2 at,ivec2 dims){
    vec2 reach=texelFetch(reachMap,clamp(at,ivec2(0),dims-1),0).rg;
    return eye==0?reach.x:reach.y;
}
#endif
vec2 stereoRasterUv(){
    // Derive the same sample coordinate for fullscreen and overlapping tiles.
    return eyeViewport.x>0.0?(gl_FragCoord.xy-eyeOrigin)/eyeViewport:uv;
}
void main(){
    vec2 uv=stereoRasterUv();
    float y=1.-uv.y;
#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_PROJECTED_REVEAL) && !defined(PILI_GUIDED_EYES)
    if(sbs==1||sbs==2){
        float baseX = eye == 0 ? 0.0 : 0.5;
        float halfPx = 0.5 / float(max(1, textureSize(movie, 0).x));
        float uEye = clamp(sourceRect.x + uv.x * sourceRect.z, 0.0, 1.0);
        float px = clamp(baseX + uEye * 0.5, baseX + halfPx, baseX + 0.5 - halfPx);
        float py = clamp(sourceRect.y + y * sourceRect.w, 0.0, 1.0);
        color=vec4(texture(movie,vec2(px,py)).rgb,1.);
        if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
        return;
    }
    if(sbs==3){
        float baseY = eye == 0 ? 0.0 : 0.5;
        float halfPy = 0.5 / float(max(1, textureSize(movie, 0).y));
        float vEye = clamp(sourceRect.y + y * sourceRect.w, 0.0, 1.0);
        float px = clamp(sourceRect.x + uv.x * sourceRect.z, 0.0, 1.0);
        float py = clamp(baseY + vEye * 0.5, baseY + halfPy, baseY + 0.5 - halfPy);
        color=vec4(texture(movie,vec2(px,py)).rgb,1.);
        if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
        return;
    }
#endif
    vec4 rect = sourceRect.z > 0.0 ? sourceRect : vec4(0., 0., 1., 1.);
    vec2 p = rect.xy + vec2(uv.x, y) * rect.zw;
#ifdef PILI_PROJECTED_REVEAL
    if(offset==0. || hasReachMap==0)discard;
#else
    if(offset==0.){
        color=vec4(texture(movie,p).rgb,1.);
        if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
        return;
    }
#endif
    float maxHpX = min(offset * 0.32, max(0.0, 0.054 - offset));
    float hpX = clamp(headParallax.x, -maxHpX, maxHpX);
    float hpY = clamp(headParallax.y, -offset * 0.25, offset * 0.25);
    float s = (eye == 0 ? -offset : offset) + hpX;
#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_PROJECTED_REVEAL) && !defined(PILI_GUIDED_EYES)
    if(guideMode==1){
        color=vec4(sampleDepthJbu(uv,offset+abs(hpX)),0.,0.,1.);
        return;
    }
#endif
    // The fallback surface has one inverse. A horizontal slope <= 0.42
    // leaves 1 - 0.42/(1 - 0.42) > 0 even for the finite iteration.
    // Every interior pixel has a source. Never replace that sample with
    // a distant colour just because a smooth ramp stretches the image.
    float absOff = max(abs(s), offset);
    float finalX = p.x, finalY = p.y, finalDisp = 0.0;
    // Sample the same projection grid as the midpoint. Resizing its
    // discontinuities through the 960-wide JBU guide changes the silhouette.
#if defined(PILI_PROJECTED_EYES) || defined(PILI_PROJECTED_REVEAL)
    vec4 map=hpY==0.0?vec4(0.,0.,0.,-1.):textureLod(depthMap,p,0.);
#else
    vec4 map=textureLod(depthMap,p,0.);
#endif
#ifdef PILI_PROJECTED_REVEAL
    if(map.a>=0.0)discard;
#endif
    vec2 center=p;
    vec3 r0A=map.gba, r0B=map.gba, r1A=map.gba, r1B=map.gba;
    float r0Blend=0.0, r1Blend=0.0;
    bool r0Occ=false, r1Occ=false;
#ifdef PILI_PROJECTED_REVEAL
    bool revealCorner=false;
#endif
    bool useProjected=(map.a<0.0);
    ivec2 pDims=textureSize(depthMap,0),pI0=ivec2(0);
    vec2 pF=vec2(0.);
    float dRow0=0.0,dRow1=0.0;
    float pSide=eye==0?1.0:-1.0;
    float eyeScale=abs(s)*rect.z;
    float pScale=eyeScale*float(pDims.x);
#ifndef PILI_PROJECTED_REVEAL
    if(useProjected)
#endif
    {
        if(hpY!=0.)center=headSample(p,rect,map.r,0.0,hpY);
        vec2 pFc=center*vec2(pDims)-0.5;
        pI0=ivec2(floor(pFc));
        pF=clamp(pFc-vec2(pI0),0.0,1.0);
#ifdef PILI_PROJECTED_REVEAL
        for(int row=0;row<2 && !revealCorner;++row){
            for(int col=0;col<2;++col){
                ivec2 at=pI0+ivec2(col,row);
                revealCorner=fetchReach(at,pDims)>.008 ||
                             fetchReach(at+ivec2(int(pSide),0),pDims)>.008;
                if(revealCorner)break;
            }
        }
#endif
        vec3 pv00=texelFetch(depthMap,clamp(pI0,ivec2(0),pDims-1),0).gba;
        vec3 pv10=texelFetch(depthMap,clamp(pI0+ivec2(1,0),ivec2(0),pDims-1),0).gba;
        vec3 pv01=texelFetch(depthMap,clamp(pI0+ivec2(0,1),ivec2(0),pDims-1),0).gba;
        vec3 pv11=texelFetch(depthMap,clamp(pI0+ivec2(1,1),ivec2(0),pDims-1),0).gba;
#ifdef PILI_PROJECTED_EYES
        if(hpY==0.0){
            vec4 alpha=vec4(pv00.z,pv10.z,pv01.z,pv11.z);
            useProjected=all(lessThan(alpha,vec4(0.0))) ||
                         (any(lessThan(alpha,vec4(0.0))) && textureLod(depthMap,p,0.).a<0.0);
        }
#endif
#ifdef PILI_PROJECTED_REVEAL
        if(hpY==0.0){
            vec4 alpha=vec4(pv00.z,pv10.z,pv01.z,pv11.z);
            if(!any(lessThan(alpha,vec4(0.0))) ||
               (!all(lessThan(alpha,vec4(0.0))) && textureLod(depthMap,p,0.).a>=0.0))discard;
        }
        // Conservative bounds match the 8x8 tile activation test.
        if(!revealCorner &&
           max((visibleOffset(pv00)-visibleOffset(pv10))*pSide,
               (visibleOffset(pv01)-visibleOffset(pv11))*pSide)*pScale<=1.199 &&
           max(abs(visibleOffset(pv00)-visibleOffset(pv01)),
               abs(visibleOffset(pv10)-visibleOffset(pv11)))*pScale<=1.349)discard;
#endif
        evalRowProjected(depthMap,pI0,pDims,pv00,pv10,pF.x,pSide,pScale,dRow0,r0A,r0B,r0Blend,r0Occ);
        evalRowProjected(depthMap,pI0+ivec2(0,1),pDims,pv01,pv11,pF.x,pSide,pScale,dRow1,r1A,r1B,r1Blend,r1Occ);
        finalDisp=mix(dRow0,dRow1,pF.y);
        finalX=center.x+s*finalDisp*rect.z;
        finalY=center.y;
    }
#ifndef PILI_PROJECTED_REVEAL
    if(!useProjected)for(int it=0;it<5;it++){
#if defined(PILI_PROJECTED_EYES) || defined(PILI_PROJECTED_REVEAL)
        float d=textureLod(depthMap,clamp(vec2(finalX,finalY),rect.xy,rect.xy+rect.zw),0.).r;
#elif defined(PILI_GUIDED_EYES)
        float d=textureLod(guide,clamp(vec2(finalX,finalY),rect.xy,rect.xy+rect.zw),0.).r;
#else
        float d=guideMode==2 ? texture(guide,clamp(vec2(finalX,finalY),rect.xy,rect.xy+rect.zw)).r
            : sampleDepthJbu(vec2(clamp(finalX, rect.x, rect.x + rect.z), clamp(finalY, rect.y, rect.y + rect.w)), absOff);
#endif
        finalDisp=comfortableDisp(d-.5-convBase,offset);
        finalX = p.x + s * finalDisp * rect.z;
        finalY = p.y - hpY * finalDisp * rect.w;
    }
#endif
    float clampedX=clamp(finalX,rect.x,rect.x+rect.z);
    float clampedY=clamp(finalY,rect.y,rect.y+rect.w);
    vec2 sampleUv=vec2(clampedX,clampedY);
    vec3 fg;
#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_PROJECTED_REVEAL) && !defined(PILI_GUIDED_EYES)
    if(uLdiEnabled!=0){
        fg=evalLocalLdiOrBase(p,sampleUv,s*rect.z,offset,hpY*rect.w);
    }else
#endif
#ifndef PILI_PROJECTED_REVEAL
    if(useProjected)
#endif
    {
        float projFy=pF.y;
        float jumpY=abs(dRow0-dRow1)*pScale;
        bool vertOcc=!r0Occ && !r1Occ && jumpY>1.35;
#ifdef PILI_PROJECTED_REVEAL
        if(!vertOcc && !r0Occ && !r1Occ && !revealCorner)discard;
#endif
        {
            bool split=r0Occ || r1Occ || vertOcc;
            float scale=eyeScale;
            float dirX=-pSide*scale;
            float vertBlend=projFy;
#ifdef PILI_PROJECTED_EYES
            if(!split){
                fg=sampleAdaptive(sampleUv);
            }else{
                fg=vec3(0.0);
                float wTotal=0.0;
                for(int row=0;row<2;++row){
                    float wRow=row==0?1.0-vertBlend:vertBlend;
                    if(wRow<=.001)continue;
                    bool occ=row==0?r0Occ:r1Occ;
                    float blendB=occ?(row==0?r0Blend:r1Blend):0.0;
                    if(blendB<=.001)blendB=0.0;
                    else if(blendB>=.999)blendB=1.0;
                    for(int endpoint=0;endpoint<2;++endpoint){
                        float weight=wRow*(endpoint==0?1.0-blendB:blendB);
                        if(weight<=.001)continue;
                        vec3 layer=endpoint==0?(row==0?r0A:r1A):(row==0?r0B:r1B);
                        vec2 source=projectedUv(center,dirX,visibleOffset(layer),rect);
                        fg+=weight*sampleAdaptive(source);
                        wTotal+=weight;
                    }
                }
                fg/=wTotal;
            }
#else
            vec3 unmix=vec3(0.);
            if(hasReachMap!=0){
                if(vertOcc)
                    vertBlend=verticalOwnership(center,rect,pI0,pDims,dirX,projFy,dRow0,dRow1);
                if(r0Occ || r1Occ){
                    // One native ray for compatible rows. A diagonal can
                    // cross the cell on just one of its two scanlines.
                    // Do not use the snapped geometry to switch between
                    // two cliffs halfway through a cell. Prefer the clean
                    // wider jump when both rows share the near material.
                    bool both=r0Occ && r1Occ;
                    bool first=r0Occ && (!both || abs(visibleOffset(r0A)-visibleOffset(r0B))>=
                                                   abs(visibleOffset(r1A)-visibleOffset(r1B)));
                    float da=visibleOffset(first?r0A:r1A),db=visibleOffset(first?r0B:r1B);
                    float other=first?dRow1:dRow0;
                    if(both)other=max(visibleOffset(first?r1A:r0A),visibleOffset(first?r1B:r0B));
                    bool compatible=min(abs(other-da),abs(other-db))*pScale<.8;
                    bool diagonal=compatible && !both;
                    if(!both && !compatible && other>min(da,db) && other<max(da,db)){
                        // An adjacent row may spread the drop across two links.
                        // Keep its geometry, but use the concentrated coverage
                        // when the near endpoint is independently present.
                        ivec2 nearAt=pI0+ivec2(da>db?0:1,first?1:0);
                        float d=visibleOffset(texelFetch(depthMap,clamp(nearAt,ivec2(0),pDims-1),0).gba);
                        compatible=abs(d-max(da,db))*pScale<.8;
                    }
                    if(compatible){
                        // At a diagonal the common near surface also
                        // bounds the continuation in the adjacent cell.
                        if(da>db){
                            da=max(da,other);
                            r0A[eye]=r1A[eye]=da+convBase;
                        }else{
                            db=max(db,other);
                            r0B[eye]=r1B[eye]=db+convBase;
                        }
                    }
                    float left=diagonal && abs(other-db)<abs(other-da)?1.:0.;
                    float span=diagonal?2.:1.;
                    float w=horizontalOwnership(center,rect,float(pI0.x)-left,pDims,dirX,
                                                (pF.x+left)/span,span,da,db,unmix);
                    if(compatible)vertBlend=first?0.:1.;
                    if(r0Occ)r0Blend=w;
                    if(r1Occ)r1Blend=w;
                    if(!compatible)unmix*=first?1.-vertBlend:vertBlend;
                }
            }

            // Compute and consume one sample at a time at a single background call site.
            fg=vec3(0.0);
            float wTotal=0.0;
            int nIter=split?4:1;
            for(int idx=0;idx<nIter;++idx){
                vec2 source;
                vec3 layer;
                float reach=0.0;
                float weight;
                if(!split){
                    source=sampleUv;
                    layer=mix(r0A,r1A,projFy);
                    if(hasReachMap!=0)reach=eyeReachAt(reachMap,center);
                    weight=1.0;
                }else{
                    int row=idx/2,endpoint=idx%2;
                    float wRow=row==0?1.0-vertBlend:vertBlend;
                    if(wRow<=.001)continue;
                    bool occ=row==0?r0Occ:r1Occ;
                    float blendB=occ?(row==0?r0Blend:r1Blend):0.0;
                    // Preserve the endpoint snaps before weighting the row.
                    if(blendB<=.001)blendB=0.0;
                    else if(blendB>=.999)blendB=1.0;
                    weight=wRow*(endpoint==0?1.0-blendB:blendB);
                    if(weight<=.001)continue;
                    layer=endpoint==0?(row==0?r0A:r1A):(row==0?r0B:r1B);
                    source=projectedUv(center,dirX,visibleOffset(layer),rect);
                    if(hasReachMap!=0){
                        ivec2 at=pI0+ivec2(0,row);
                        if(occ)reach=fetchReach(at+ivec2(endpoint,0),pDims);
                        else reach=mix(fetchReach(at,pDims),fetchReach(at+ivec2(1,0),pDims),pF.x);
                    }
                }
                fg+=weight*projectedColor(center,source,layer,scale,reach,rect);
                wTotal+=weight;
            }
            fg=clamp(fg/wTotal+unmix,0.,1.);
#endif
        }
    }
#ifndef PILI_PROJECTED_REVEAL
    else{
        fg=sampleAdaptive(sampleUv);
    }
#endif

    // Dynamic Cinema Floating Stereo Window: prevent VR Stereo Window Violation
    // on near-protruding foreground touching outer eye borders without rubber squeezing.
    float outside = abs(finalX - clampedX) / max(rect.z, 1e-4);
    float fwMargin=absOff*max(0.0,finalDisp);
    float borderDist=(eye==0)?uv.x:(1.0-uv.x);
    float fwExcess=max(0.0,fwMargin-borderDist);
    float edgeMask=1.0-smoothstep(0.0,0.008,max(outside,fwExcess));
    vec3 outRgb=fg*edgeMask;
    if(edgeMask>0.01) outRgb=clamp(outRgb+ignDither(floor(gl_FragCoord.xy-eyeOrigin))*edgeMask,0.0,1.0);
    color=vec4(outRgb,1.);
    if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
}
)glsl",guidedSource,&projectedEyes,&projectedReveal,&projectedRevealDonor,&projectedEyesSharp,&sharpenProgram);
        intermediate=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,DA,DB,F,R,guide;
uniform int guideEncoding;
uniform vec2 cameraFlow;
// 1 - 2 * phase. Zero retains the symmetric half-interval shader.
uniform float phaseBias;
#ifdef PILI_GUIDED_EYES
const int mid=3;
#else
uniform int mid;
#endif
uniform float offset,convBase;
uniform int eye;
uniform vec2 eyeOrigin,invMovieSize,invFlowSize;
uniform vec2 headParallax;
uniform vec4 sourceRect;
uniform int edgeMode;
uniform float fadeStrength;
in vec2 uv;out vec4 color;

// Identical C1-continuous nonlinear disparity compression as stereo2d (prevents 25 Hz flicker).
float comfortableDisp(float rawOffset,float absOff){
    const float kFarKnee=0.20;
    const float kFarHeadroom=0.14;
    const float kNearKnee=0.28;
    float t=clamp((absOff-0.032)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.22-0.06*s;
    if(rawOffset<-kFarKnee){
        float excess=-rawOffset-kFarKnee;
        return -kFarKnee-kFarHeadroom*excess/(kFarHeadroom+excess);
    }
    if(rawOffset<=kNearKnee) return rawOffset;
    float excess=rawOffset-kNearKnee;
    return kNearKnee+nearHeadroom*excess/(nearHeadroom+excess);
}

bool validFlow(vec2 v){
    return all(lessThanEqual(abs(v),vec2(128.)));
}
vec2 safeFlow(highp sampler2D tex,vec2 q){
    vec2 v=textureLod(tex,q,0.0).rg;
    return validFlow(v)?v:vec2(0.);
}

float safeDepth(float d){
    return (isnan(d)||isinf(d))?0.5:clamp(d,0.0,1.0);
}

// delta is half the displacement. Translate the center once, so the two
// samples are at q - phase * flow and q + (1 - phase) * flow.
vec2 sampleCenter(vec2 q,vec2 delta){return q+phaseBias*delta;}
float phase(){return .5-.5*phaseBias;}
// PILI_GUIDE_TRACK
float quantizeWeight(float w){
    return roundEven(clamp(w,0.,1.)*2048.)/2048.;
}
float visibleWeight(vec2 center,vec2 d,float wb){
    bool va=all(lessThanEqual(abs(center-d-.5),vec2(.5)));
    bool vb=all(lessThanEqual(abs(center+d-.5),vec2(.5)));
    if(!va && !vb)return phase();
    if(!va)return 1.;
    if(!vb)return 0.;
    // Resampled playback can request a time very close to a source.
    // Reduce the visibility correction there to meet that source exactly.
    return mix(phase(),wb,min(1.,2.*(1.-abs(phaseBias))));
}

vec2 warpDelta(vec2 v,vec2 px){
    return clamp(.5*v*px,vec2(-.08),vec2(.08));
}

// For this displacement, inspect the two *source* positions. A match
// needs both flow directions to close and the endpoint colors to agree.
// When two layers match, prefer the nearer surface visible in both.
vec4 matchFlow(vec2 q,vec2 v,vec2 px){
    vec2 d=warpDelta(v,px);
    vec2 c=sampleCenter(q,d);
    vec2 a=c-d,b=c+d;
    vec2 f=safeFlow(F,a),r=-safeFlow(R,b);
    float af=length(f-v),br=length(r-v);
    vec3 ca=textureLod(A,a,0.0).rgb,cb=textureLod(B,b,0.0).rgb;
    float mismatch=length(ca-cb);
    const vec3 luma=vec3(.2126,.7152,.0722);
    float brightness=max(dot(ca,luma),dot(cb,luma));
    // A small absolute error is more visible in a dim scene. Use relative
    // contrast for visibility without amplifying the input to the estimator.
    float gain=mix(6.,1.,smoothstep(.18,.42,brightness));
    float tol=2.5+.16*length(v);
    float err=(af+br)/tol;
    float da=safeDepth(textureLod(DA,a,0.0).r),db=safeDepth(textureLod(DB,b,0.0).r);
    float consistency=min(1.,err*.5)+.3*min(1.,min(af,br));
    float score=consistency+min(3.,mismatch*8.)-8.*min(da,db);
    // If the match is doubtful, favor the nearer layer. Weight by depth
    // difference so reversing the pair gives the same midpoint. A clear
    // disocclusion is handled separately after selecting the motion.
    float reject=min(1.,err)*smoothstep(.22,.58,mismatch*gain);
    float lead=25.*(db-da);
    float wb=mix(phase(),clamp(phase()+lead,0.,1.),reject);
    return vec4(d,wb,score);
}

// A single visible background endpoint has no photometric match at the
// occluded endpoint. Check its velocity one block beyond the moving edge,
// where both frames see the background. Only take the actual endpoint
// pixel, never the neighbour used to establish the correspondence.
bool revealedTrack(vec2 q,vec2 f,vec2 r,vec2 px,out vec3 result){
    vec2 split=f-r;
    float span=length(split);
    if(!(span>4. && span<56.))return false;
    float dz=safeDepth(textureLod(DA,q,0.0).r)-safeDepth(textureLod(DB,q,0.0).r);
    if(abs(dz)<.045)return false;
    bool takeB=dz>0.;
    vec2 front=takeB?f:r,back=takeB?r:f;
    // A bilinear block at the silhouette can underestimate the relative
    // speed. Look one block into the foreground, along the separating
    // direction. The same endpoint and background checks still apply.
    vec2 insideFront=q+split*(8./span)*px;
    if(all(lessThan(abs(insideFront-.5),vec2(.5)))){
        vec2 inner=takeB?textureLod(F,insideFront,0.0).rg:-textureLod(R,insideFront,0.0).rg;
        vec2 candidate=inner-back;
        float len=length(candidate);
        if(validFlow(inner) && len>span+1. && len<56. && dot(candidate,front-back)>.96*len*span){
            front=inner;
            span=len;
            split=takeB?candidate:-candidate;
        }
    }
    // The foreground still owns this pixel while its projected points
    // track that layer. Require both to have left it before revealing.
    vec2 fd=warpDelta(front,px),fc=sampleCenter(q,fd);
    if(any(greaterThan(abs(fc-.5)+abs(fd),vec2(.5))))return false;
    // A failed flow lookup must not count as proof of a static background.
    vec2 a=textureLod(F,fc-fd,0.0).rg,b=-textureLod(R,fc+fd,0.0).rg;
    if(!(length(a-back)<=.35*span && length(b-back)<=.35*span))return false;
    vec2 d=warpDelta(back,px),c=sampleCenter(q,d);
    vec2 check=c-split*(1.+8./span)*px;
    if(any(greaterThan(max(abs(c-.5),abs(check-.5))+abs(d),vec2(.499))))return false;
    vec2 vf=textureLod(F,check-d,0.0).rg,vr=-textureLod(R,check+d,0.0).rg;
    if(!(length(vf-back)<1.75 && length(vr-back)<1.75 && length(vf-vr)<2.))return false;
    vec3 diff=textureLod(A,check-d,0.0).rgb-textureLod(B,check+d,0.0).rgb;
    if(!(dot(diff,diff)<.0075))return false;
    float za=safeDepth(textureLod(DA,c-d,0.0).r),zb=safeDepth(textureLod(DB,c+d,0.0).r);
    float supportA=safeDepth(textureLod(DA,check-d,0.0).r),supportB=safeDepth(textureLod(DB,check+d,0.0).r);
    if((takeB?za-zb:zb-za)<.035 || abs(supportA-supportB)>.04 ||
       abs(min(za,zb)-.5*(supportA+supportB))>.055)return false;
    // The flow blocks can already see the background while the last
    // row of the foreground is still visible. If the two actual source
    // pixels agree on a different colour, keep the ordinary match.
    vec3 fa=textureLod(A,fc-fd,0.0).rgb,fb=textureLod(B,fc+fd,0.0).rgb;
    vec3 seen=takeB?textureLod(B,c+d,0.0).rgb:textureLod(A,c-d,0.0).rgb;
    vec3 contrast=.5*(fa+fb)-seen;
    if(dot(fa-fb,fa-fb)<.012 && dot(contrast,contrast)>.06)return false;
    result=vec3(d,takeB?1.:0.);
    return true;
}

vec3 motionAt(vec2 q){
    vec2 px=.125/vec2(textureSize(F,0));
    vec2 f=textureLod(F,q,0.0).rg,r=-textureLod(R,q,0.0).rg;
    bool validF=validFlow(f),validR=validFlow(r);
    if(!validF)f=vec2(0.);
    if(!validR)r=vec2(0.);
    vec2 v=.5*(f+r);
    vec2 d=warpDelta(v,px),c=sampleCenter(q,d);
    vec2 a=safeFlow(F,c-d),b=-safeFlow(R,c+d);
    float err=length(a-b);
    // Use the ordinary symmetric warp on coherent blocks. Additional
    // matches run in the shared 960x536 guide, once for the two eyes.
    if(max(length(f-r),err)<=1.)return vec3(d,phase());
    vec3 revealed;
    if(validF && validR && revealedTrack(q,f,r,px,revealed))return revealed;
    if(dot(cameraFlow,cameraFlow)>0.){
        // Even a verified pan must explain this pixel. An independently
        // moving subject can have a completely different velocity.
        vec2 dp=warpDelta(cameraFlow,px),p=sampleCenter(q,dp);
        vec3 diff=textureLod(A,p-dp,0.0).rgb-textureLod(B,p+dp,0.0).rgb;
        if(dot(diff,diff)<.0015)return vec3(dp,phase());
    }
    // The two blocks at q may straddle a silhouette. Also try the
    // endpoints and a block beyond the bilinear transition on each side.
    vec2 diff=dot(f-r,f-r)>1.?f-r:a-b;
    vec2 side=14.*px*normalize(diff);
    vec2 candidates[6]=vec2[6](f,r,a,b,safeFlow(F,q+side),-safeFlow(R,q-side));
    vec4 best=vec4(0.,0.,0.,1.e4);
    for(int i=0;i<6;++i){
        vec4 candidate=matchFlow(q,candidates[i],px);
        if(candidate.w<best.w)best=candidate;
    }
    return best.xyz;
}

float jbuColorWeight(vec3 a, vec3 b){
    vec3 d = a - b;
    float e2 = dot(d, d);
    // Noise deadzone (~0.063 RGB) ignores film grain / subtle color stripes.
    float adj = max(e2 - 0.0040, 0.0);
    return exp(-adj * 26.0);
}
float jbuColumnVert(highp sampler2D dTex, highp sampler2D rgbTex, int ix, int iy0, int iy1, float fy, float qy, vec2 invD, float fSizeX, float absOff){
    ivec2 dSize = textureSize(dTex, 0);
    int ixL = max(ix - 1, 0);
    int ixR = min(ix + 1, dSize.x - 1);
    float dC0 = texelFetch(dTex, ivec2(ix, iy0), 0).r;
    float dC1 = texelFetch(dTex, ivec2(ix, iy1), 0).r;
    float dBCol = mix(dC0, dC1, fy);
    float dLT = texelFetch(dTex, ivec2(ixL, iy0), 0).r;
    float dLB = texelFetch(dTex, ivec2(ixL, iy1), 0).r;
    float dRT = texelFetch(dTex, ivec2(ixR, iy0), 0).r;
    float dRB = texelFetch(dTex, ivec2(ixR, iy1), 0).r;
    float dBL = mix(dLT, dLB, fy);
    float dBR = mix(dRT, dRB, fy);
    float hSlope = absOff * max(abs(dBCol - dBL), abs(dBR - dBCol)) * fSizeX;
    float atten = 0.55 * (1.0 - smoothstep(0.03, 0.11, hSlope));
    if(atten <= 1e-4) return dBCol;
    float uCol = (float(ix) + 0.5) * invD.x;
    float yRef = clamp(qy, 0.0, 1.0);
    vec3 cRefS = 0.25 * textureLod(rgbTex, vec2(max(uCol - invD.x, 0.0), yRef),0.0).rgb
               + 0.50 * textureLod(rgbTex, vec2(uCol, yRef),0.0).rgb
               + 0.25 * textureLod(rgbTex, vec2(min(uCol + invD.x, 1.0), yRef),0.0).rgb;
    vec3 cTop = textureLod(rgbTex, vec2(uCol, (float(iy0) + 0.5) * invD.y),0.0).rgb;
    vec3 cBot = textureLod(rgbTex, vec2(uCol, (float(iy1) + 0.5) * invD.y),0.0).rgb;
    float wt = (1.0 - fy) * jbuColorWeight(cRefS, cTop);
    float wb = fy * jbuColorWeight(cRefS, cBot);
    float wSum = wt + wb;
    float dJbu = (wSum > 1e-5) ? (wt * dC0 + wb * dC1) / wSum : dBCol;
    return dBCol + atten * (dJbu - dBCol);
}

float sampleDepthJbuPair(highp sampler2D dTex, highp sampler2D rgbTex, vec2 q, float absOff){
    ivec2 dSize = textureSize(dTex, 0);
    vec2 fSize = vec2(max(dSize, ivec2(1)));
    vec2 tc = q * fSize - 0.5;
    ivec2 i0 = clamp(ivec2(floor(tc)), ivec2(0), dSize - 1);
    ivec2 i1 = min(i0 + 1, dSize - 1);
    vec2 f = clamp(tc - vec2(i0), 0.0, 1.0);
    float d00 = texelFetch(dTex, i0, 0).r;
    float d10 = texelFetch(dTex, ivec2(i1.x, i0.y), 0).r;
    float d01 = texelFetch(dTex, ivec2(i0.x, i1.y), 0).r;
    float d11 = texelFetch(dTex, i1, 0).r;
    float dTop = mix(d00, d10, f.x);
    float dBot = mix(d01, d11, f.x);
    float dBilin = mix(dTop, dBot, f.y);
    float dMin = min(min(d00, d10), min(d01, d11));
    float dMax = max(max(d00, d10), max(d01, d11));
    // Fast-path skip on flat depth regions (>75% of pixels): zero extra color fetches.
    if(dMax - dMin < 0.008) return dBilin;
    vec2 invD = 1.0 / fSize;
    // Column-aligned vertical JBU only: C0-continuous across cells, slope-attenuated.
    float dV0 = jbuColumnVert(dTex, rgbTex, i0.x, i0.y, i1.y, f.y, q.y, invD, fSize.x, absOff);
    float dV1 = jbuColumnVert(dTex, rgbTex, i1.x, i0.y, i1.y, f.y, q.y, invD, fSize.x, absOff);
    return mix(dV0, dV1, f.x);
}

// The inverse stereo warp needs a continuous depth field. Use the smooth
// bidirectional displacement and the actual time of the sample for depth.
// The discrete visibility decision below only affects the RGB sample.
vec2 depthDelta(vec2 q){
    vec2 px=.125/vec2(textureSize(F,0));
    vec2 v=.5*(safeFlow(F,q)-safeFlow(R,q));
    return warpDelta(v,px);
}
float midDepth(vec2 q,vec2 delta,float absOff){
    q=sampleCenter(q,delta);
    float dA = safeDepth(sampleDepthJbuPair(DA, A, clamp(q - delta, 0., 1.), absOff));
    float dB = safeDepth(sampleDepthJbuPair(DB, B, clamp(q + delta, 0., 1.), absOff));
    return mix(dA,dB,mid==0?0.:phase());
}

float cameraDepth(highp sampler2D tex,vec2 q){
    vec4 t=textureLod(tex,q,0.);
    return safeDepth(t.a>1.5?t.b:t.r);
}
float energy(vec3 v){return dot(v,v);}

vec3 visibleMotion(vec2 q){
    vec3 m=motionAt(q);
    vec2 c=sampleCenter(q,m.xy);
    vec2 pA=c-m.xy,pB=c+m.xy;
    float da=safeDepth(textureLod(DA,pA,0.0).r);
    float db=safeDepth(textureLod(DB,pB,0.0).r);
    float dz=abs(da-db);
    vec3 colorA=textureLod(A,pA,0.0).rgb,colorB=textureLod(B,pB,0.0).rgb;
    // A camera pan can pull stationary, high-contrast lettering along
    // with the background. Verify the same edge at the same position in
    // both frames. Matching only the center erases narrow moving objects.
    if(dot(m.xy,m.xy)>1.e-6){
        vec3 a=textureLod(A,q,0.0).rgb,b=textureLod(B,q,0.0).rgb;
        if(max(dot(colorA-a,colorA-a),dot(colorB-b,colorB-b))>.06){
            vec3 atA=textureLod(B,pA,0.0).rgb,atB=textureLod(A,pB,0.0).rgb;
            float contrastA=dot(colorA-a,atA-b),contrastB=dot(atB-a,colorB-b);
            float errorA=dot(colorA-atA,colorA-atA),errorB=dot(atB-colorB,atB-colorB);
            bool fixedA=contrastA>.13 && errorA<.10*contrastA;
            bool fixedB=contrastB>.13 && errorB<.10*contrastB;
            if(dot(a-b,a-b)<.0015 && (fixedA||fixedB))
                return vec3(0.,0.,phase());
            // A sample landing on fixed text would make a second copy.
            // In that case take the other endpoint for the background.
            if(contrastA>.1 && contrastB<contrastA) m.z=mix(1.,m.z,smoothstep(.0003,.003,errorA));
            if(contrastB>.1 && contrastA<contrastB) m.z=mix(0.,m.z,smoothstep(.0003,.003,errorB));
        }
    }
    if(dz>.025){
        // When both depth and color separate two layers, only the
        // farther sample shows the background emerging from behind them.
        vec3 diff=colorA-colorB;
        float mask=smoothstep(.025,.075,dz)*smoothstep(.14,.34,dot(diff,diff));
        m.z=mix(m.z,step(db,da),mask);
    }
    m.z=visibleWeight(c,m.xy,m.z);
    float time=phase();
    float diff=energy(colorA-colorB);
    if((mid==2 || mid==4) && time>0.0 && time<1.0 && diff>=.004){
        float best=min(cameraDepth(DA,pA),cameraDepth(DB,pB))-min(1.,4.*diff);
        // Each flow block covers 8 by 8 pixels of the shared guide.
        vec2 flowSize=8.*vec2(textureSize(F,0));
        vec2 spacing=8./flowSize;
        const vec2 neighbors[4]=vec2[4](vec2(-1,0),vec2(1,0),vec2(0,-1),vec2(0,1));
        for(int i=0;i<4;++i){
            vec3 other=motionAt(clamp(q+neighbors[i]*spacing,0.,1.));
            vec2 midPoint=sampleCenter(q,other.xy);
            vec2 u=midPoint-other.xy,v=midPoint+other.xy;
            if(!all(lessThanEqual(max(abs(u-.5),abs(v-.5)),vec2(.5))))continue;
            float error=energy(textureLod(A,u,0.).rgb-textureLod(B,v,0.).rgb);
            if(error>=diff)continue;
            float nearA=cameraDepth(DA,u),nearB=cameraDepth(DB,v);
            float score=min(nearA,nearB)-min(1.,4.*error);
            if(score>best+1e-4){
                best=score;
                float reveal=smoothstep(.025,.075,abs(nearA-nearB))*smoothstep(.14,.34,error);
                vec2 candidateMotion=other.xy;
                float wb=mix(time,step(nearB,nearA),reveal);
                wb=visibleWeight(midPoint,candidateMotion,wb);
                m=vec3(candidateMotion,wb);
            }
        }
    }
    return m;
}

vec3 endpointRgb(vec2 posA,vec2 posB,float wb){
    vec3 cA=textureLod(A,clamp(posA,0.,1.),0.0).rgb;
    vec3 cB=textureLod(B,clamp(posB,0.,1.),0.0).rgb;
    return mix(cA,cB,wb);
}
vec3 midRgb(vec2 q,vec2 delta,float wb){
    return endpointRgb(q-delta,q+delta,wb);
}

float ignDither(vec2 fragPos){
    return (fract(52.9829189*fract(dot(fragPos,vec2(0.06711056,0.00583715))))-0.5)*(1.0/255.0);
}

float edgeFadeAlpha(vec2 p){
    float k=clamp(fadeStrength/0.16,0.0,8.0);
    float ax=smoothstep(0.0,max(0.025*k,1e-5),min(p.x,1.0-p.x));
    float ay=smoothstep(0.0,max(0.03*k,1e-5),min(p.y,1.0-p.y));
    return ax*ay;
}

vec3 midRgbAdaptive(vec2 q,vec2 delta,float wb,vec3 c){
    vec2 px=invMovieSize.x>0.0?invMovieSize:1.0/vec2(textureSize(A,0));
    vec3 l=midRgb(clamp(q-vec2(px.x,0.),0.,1.),delta,wb);
    vec3 r=midRgb(clamp(q+vec2(px.x,0.),0.,1.),delta,wb);
    vec3 t=midRgb(clamp(q-vec2(0.,px.y),0.,1.),delta,wb);
    vec3 b=midRgb(clamp(q+vec2(0.,px.y),0.,1.),delta,wb);
    vec3 mn=min(c,min(min(l,r),min(t,b)));
    vec3 mx=max(c,max(max(l,r),max(t,b)));
    const vec3 lumaW=vec3(0.2126,0.7152,0.0722);
    float lC=dot(c,lumaW),lL=dot(l,lumaW),lR=dot(r,lumaW),lT=dot(t,lumaW),lB=dot(b,lumaW);
    float mnL=min(lC,min(min(lL,lR),min(lT,lB)));
    float mxL=max(lC,max(max(lL,lR),max(lT,lB)));
    vec3 hitMinV=mn/max(4.0*mx,vec3(1e-4));
    vec3 hitMaxV=(1.0-mx)/max(4.0*(1.0-mn),vec3(1e-4));
    float hitMin=min(hitMinV.r,min(hitMinV.g,hitMinV.b));
    float hitMax=min(hitMaxV.r,min(hitMaxV.g,hitMaxV.b));
    float lobe=max(min(hitMin,hitMax),0.0);
    float noiseGate=smoothstep(0.015,0.065,mxL-mnL);
    float darkGate=smoothstep(0.025,0.12,mxL);
    float w=-min(lobe,0.10)*noiseGate*darkGate;
    vec3 sharp=(c+w*(l+r+t+b))/max(1.0+4.0*w,0.5);
    return clamp(sharp,0.0,1.0);
}

void main(){
    vec4 rect=sourceRect.z>0.0?sourceRect:vec4(0.,0.,1.,1.);
    vec2 p=rect.xy+vec2(uv.x,1.-uv.y)*rect.zw;
    if(offset==0. && mid<2){
        vec3 m=mid==0?vec3(0.):motionAt(p);
        vec2 center=sampleCenter(p,m.xy);
        color=vec4(midRgb(center,m.xy,visibleWeight(center,m.xy,m.z)),1.);
        if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
        return;
    }
    float maxHpX = min(offset * 0.32, max(0.0, 0.054 - offset));
    float hpX = clamp(headParallax.x, -maxHpX, maxHpX);
    float hpY = clamp(headParallax.y, -offset * 0.25, offset * 0.25);
    float s = (eye == 0 ? -offset : offset) + hpX;
    // Build the shared guide in source coordinates, before either eye's
    // crop or vertical flip. Use the same offset bound for both eyes.
    if(mid==2){
        // LDI samples B directly as a blend weight.
        vec3 m=visibleMotion(uv);
        float depth=midDepth(uv,depthDelta(uv),offset+abs(hpX));
        color=vec4(m,depth);
        return;
    }
    if(mid==4){
        vec3 m=visibleMotion(uv);
        float t=phase();
        vec2 c=sampleCenter(uv,m.xy);
        bool va=all(lessThanEqual(abs(c-m.xy-.5),vec2(.5)));
        bool vb=all(lessThanEqual(abs(c+m.xy-.5),vec2(.5)));
        if(!va && !vb)m=vec3(0.,0.,t);
        bool two=va && vb && abs(m.z-t)<=.001;
        float code=two ? -1. : quantizeWeight(m.z);
        float depth=midDepth(uv,depthDelta(uv),offset+abs(hpX));
        color=vec4(m.xy,code,depth);
        return;
    }
    // Use the same inverse as stereo2d. Flow only supplies reprojected
    // samples from the two real frames, never a spatial background patch.
    float absOff = max(abs(s), offset);
    float finalX = p.x, finalY = p.y, finalDisp = 0.0;
    for(int it=0;it<5;it++){
        vec2 q=vec2(clamp(finalX,rect.x,rect.x+rect.z),clamp(finalY,rect.y,rect.y+rect.w));
        float d;
        if(mid==3){
            d=textureLod(guide,q,0.0).a;
        }else{
            vec2 delta=mid==0?vec2(0.):depthDelta(q);
            d=midDepth(q,delta,absOff);
        }
        finalDisp=comfortableDisp(d-.5-convBase,offset);
        finalX = p.x + s * finalDisp * rect.z;
        finalY = p.y - hpY * finalDisp * rect.w;
    }
    float cx = clamp(finalX, rect.x, rect.x + rect.z);
    float cy = clamp(finalY, rect.y, rect.y + rect.w);
    vec2 q=vec2(cx,cy);
    vec3 motion;
    vec2 posA,posB;
    if(mid==3)motion=sampleGuideTrack(guide,q,phase(),guideEncoding).xyz;
    else motion=mid==0?vec3(0.):visibleMotion(q);
    if(mid==3 && guideEncoding!=1){
        guideEndpoints(q,phase(),guideEncoding,motion,posA,posB);
    }else{
        // Prediction uses the original center-first rounding at movie resolution.
        vec2 center=sampleCenter(q,motion.xy);
        posA=center-motion.xy;
        posB=center+motion.xy;
    }
    vec3 fg=midRgbAdaptive(sampleCenter(q,motion.xy),motion.xy,motion.z,endpointRgb(posA,posB,motion.z));

    float outside = abs(finalX - cx) / max(rect.z, 1e-4);
    float fwMargin=absOff*max(0.0,finalDisp);
    float borderDist=(eye==0)?uv.x:(1.0-uv.x);
    float fwExcess=max(0.0,fwMargin-borderDist);
    float edgeMask=1.0-smoothstep(0.0,0.008,max(outside,fwExcess));
    vec3 outRgb=fg*edgeMask;
    if(edgeMask>0.01) outRgb=clamp(outRgb+ignDither(floor(gl_FragCoord.xy-eyeOrigin))*edgeMask,0.0,1.0);
    color=vec4(outRgb,1.);
    if(edgeMode==1){float a=edgeFadeAlpha(uv);color=vec4(color.rgb*a,a);}
}
)glsl",guidedMid);
        // Compile separately: putting prediction in the full-resolution
        // midpoint shader adds work to both eyes even on ordinary frames.
        predictionGuide=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D DA,F,R;
uniform float phaseBias;
in vec2 uv;out vec4 color;
void main(){
    // Reproject only the last shot. Check the reverse vector against
    // forward flow at the matching pixel and reject uncertain motion.
    vec2 scale=0.125/vec2(textureSize(R,0));
    vec2 back=texture(R,uv).rg;
    vec2 fwd=texture(F,clamp(uv+back*scale,0.,1.)).rg;
    vec2 delta=vec2(0.);
    if(all(lessThan(abs(back),vec2(32.)))&&all(lessThan(abs(fwd),vec2(32.)))){
        float trust=(1.-smoothstep(1.,4.,length(back+fwd)))*
                    (1.-smoothstep(16.,32.,length(back)));
        delta=-0.5*back*scale*trust;
    }
    float depth=texture(DA,clamp(uv-(1.-phaseBias)*delta,0.,1.)).r;
    color=vec4(delta,0.,isnan(depth)||isinf(depth)?.5:clamp(depth,0.,1.));
}
)glsl");
        auto uniform=[](GLuint p,const char* name){return glGetUniformLocation(p,name);};
        try{
            PendingVideoProgram camera(program(pilivr::kMotionSurface.c_str()));
            glUseProgram(camera.id);
            glUniform1i(uniform(camera.id,"A"),0);
            glUniform1i(uniform(camera.id,"B"),1);
            glUniform1i(uniform(camera.id,"guide"),6);
            cameraPhase=uniform(camera.id,"phase");
            cameraEncoding=uniform(camera.id,"guideEncoding");
            glcheck("camera uniforms");
            cameraProgram=camera.release();
        }catch(const std::exception& e){
            glUseProgram(0);
            LOGI("INTERPOLATE using scalar motion path: %s",e.what());
        }
        glUseProgram(predictionGuide);
        predictionBias=uniform(predictionGuide,"phaseBias");
        intermediateBias=uniform(intermediate,"phaseBias");
        intermediateEncoding=uniform(intermediate,"guideEncoding");
        intermediateCamera=uniform(intermediate,"cameraFlow");
        glUniform1i(uniform(predictionGuide,"DA"),2);
        glUniform1i(uniform(predictionGuide,"F"),4);
        glUniform1i(uniform(predictionGuide,"R"),5);
        reduceTransform=uniform(reduce,"transform");reduceMovie=uniform(reduce,"movie");
        reduce2dSrc=uniform(reduce2d,"src");
        reduceBox2dSrc=uniform(reduceBox2d,"src");
        reduceBox2dHalf=uniform(reduceBox2d,"halfTexel");
        lumaSrc=uniform(luma,"src");
        lumaDetail=uniform(luma,"detail");
        stereoTransform=uniform(stereo,"transform");stereoMovie=uniform(stereo,"movie");
        flatCrop=uniform(stereo,"crop");flatFade=uniform(stereo,"fade");
        stereo2dMovie=uniform(stereo2d,"movie");stereo2dDepth=uniform(stereo2d,"depthMap");
        stereo2dOffset=uniform(stereo2d,"offset");stereo2dConv=uniform(stereo2d,"convBase");
        stereo2dSbs=uniform(stereo2d,"sbs");
        stereo2dEye=uniform(stereo2d,"eye");stereo2dRect=uniform(stereo2d,"sourceRect");
        stereo2dEyeOrigin=uniform(stereo2d,"eyeOrigin");
        stereo2dEyeViewport=uniform(stereo2d,"eyeViewport");
        stereo2dInvMovieSize=uniform(stereo2d,"invMovieSize");
        stereo2dEdgeMode=uniform(stereo2d,"edgeMode");
        stereo2dFadeStrength=uniform(stereo2d,"fadeStrength");
        stereo2dHeadParallax=uniform(stereo2d,"headParallax");
        stereo2dBandRange=uniform(stereo2d,"uBandRange");
        stereo2dBgFilled=uniform(stereo2d,"uBgFilled");
        stereo2dFgClean=uniform(stereo2d,"uFgClean");
        stereo2dLdiEnabled=uniform(stereo2d,"uLdiEnabled");
        const char* samplerNames[]={"A","B","DA","DB","F","R"};
        for(int i=0;i<6;i++) intermediateSamplers[i]=uniform(intermediate,samplerNames[i]);
        stereo2dGuideMode=uniform(stereo2d,"guideMode");
        stereo2dGuide=uniform(stereo2d,"guide");
        stereo2dReach=uniform(stereo2d,"reachMap");
        stereo2dHasReach=uniform(stereo2d,"hasReachMap");
        glUseProgram(stereo2d);
        glUniform1i(uniform(stereo2d,"sharpMovie"),10);
        glUniform1i(uniform(stereo2d,"uSharpenedSource"),0);
        // Specialized scalar eyes bind their guide on unit 6.
        glUniform1i(stereo2dGuide,9);
        glUniform1i(uniform(stereo2d,"donorL"),7);
        glUniform1i(uniform(stereo2d,"donorR"),8);
        stereo2dHasDonorMap=uniform(stereo2d,"hasDonorMap");
        glUniform1i(uniform(stereo2d,"bgCacheCol"),2);
        glUniform1i(uniform(stereo2d,"bgCacheGeom"),3);
        stereo2dHasBgCache=uniform(stereo2d,"hasBgCache");
        intermediateGuide=uniform(intermediate,"guide");
        intermediateMid=uniform(intermediate,"mid");intermediateOffset=uniform(intermediate,"offset");
        intermediateConv=uniform(intermediate,"convBase");
        intermediateEye=uniform(intermediate,"eye");
        intermediateEyeOrigin=uniform(intermediate,"eyeOrigin");
        intermediateInvMovieSize=uniform(intermediate,"invMovieSize");
        intermediateInvFlowSize=uniform(intermediate,"invFlowSize");
        intermediateEdgeMode=uniform(intermediate,"edgeMode");
        intermediateFadeStrength=uniform(intermediate,"fadeStrength");
        intermediateRect=uniform(intermediate,"sourceRect");
        intermediateHeadParallax=uniform(intermediate,"headParallax");
        grayDepth=uniform(gray,"depthMap");grayPx=uniform(gray,"px");grayInverse=uniform(gray,"invGamma");
        grayFpsReal=uniform(gray,"fpsReal");grayFpsInterp=uniform(gray,"fpsInterp");grayInterpOn=uniform(gray,"interpOn");
        grayTimings=uniform(gray,"timings");
        grayHtp=uniform(gray,"htpTimes");
        grayIo=uniform(gray,"htpIoInfo");

        // The GL worker owns only the capture buffers, never the QNN model.
        const int initMode=app.mode.load();
        if(!app.quit) getZip(initMode);

        estimate=reinterpret_cast<MotionEstimate>(eglGetProcAddress("glTexEstimateMotionQCOM"));
        GLint bx=0,by=0;
        // A function pointer alone need not imply support. Query QCOM tokens
        // only on devices advertising the extension to avoid GL_INVALID_ENUM.
        GLint extensions=0;
        glGetIntegerv(GL_NUM_EXTENSIONS,&extensions);
        for(GLint i=0;estimate && i<extensions;++i){
            const auto* ext=reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS,i));
            if(ext && !std::strcmp(ext,"GL_QCOM_motion_estimation")){
                glGetIntegerv(0x8c90,&bx);glGetIntegerv(0x8c91,&by);
                break;
            }
        }
        motionReady=estimate&&bx==8&&by==8;
        app.interpolationAvailable=motionReady;
#if PILI_TEST
        diag.init();
#endif
#ifdef PILI_DA2_E8
        LOGI("DA2 E8 GPU reprojection available=%d (interpolation off)",int(motionReady));
#endif
        LOGI("INTERPOLATE capability=%d block=%dx%d",motionReady?1:0,bx,by);
        LOGI("INTERPOLATE active=%d requested=%d capability=%d",
             (app.interpolate&&motionReady)?1:0,app.interpolate?1:0,motionReady?1:0);
        GLint mt=4096; glGetIntegerv(GL_MAX_TEXTURE_SIZE,&mt); maxTexSize=std::clamp(int(mt),512,4096);
        ensureSourceTextures(app.sourceWidth.load(), app.sourceHeight.load(), app.renderWidth.load(), 0);
        for(int i=0;i<2;i++){
            if(motionReady){
                lum[i]=makeVideoTexture(960,536,GL_R8);
                motionMap[i]=makeVideoTexture(120,67,GL_RGBA16F);
                priorFlow[i]=tryMakeTexture(120,67,GL_RGBA16F);
            }
        }
        if(directDepth&&motionReady&&!app.quit){
            // Compile disparity compute programs before attaching the decoder.
            // Otherwise SurfaceTexture can coalesce the first few AV1 outputs
            // while the worker is still compiling its first depth pass.
            auto& zip=getZip(initMode);
            if(disparityGpu.init())disparityGpu.ensureSize(zip.w,zip.h);
            if(app.interpolate)ensureStereoGuide();
            rgbaReadback.ensure(zip.rgba.size());
            motionReadback.ensure(pending.motionForward.size()*sizeof(uint16_t));
        }
        // The producer is attached only when an embedded track is requested.
        // Create the external texture on its owning GL thread before onReady.
        {
            auto cls=env->GetObjectClass(app.activity);
            auto make=env->GetMethodID(cls,"makeSubtitleTexture","(I)Landroid/graphics/SurfaceTexture;");
            env->DeleteLocalRef(cls);
            app.checkJNI(env);
            subtitleInput=makeVideoTexture(0,0,0,true);
            auto layer=env->CallObjectMethod(app.activity,make,jint(subtitleInput));
            app.checkJNI(env);
            require(layer,"Subtitle SurfaceTexture creation");
            subtitleTexture.reset(ASurfaceTexture_fromSurfaceTexture(env,layer));
            env->DeleteLocalRef(layer);
            require(subtitleTexture!=nullptr,"Subtitle ASurfaceTexture");
        }
        {
            auto cls=env->GetObjectClass(app.activity);
            auto makeDm=env->GetMethodID(cls,"makeDanmakuTexture","(I)Landroid/graphics/SurfaceTexture;");
            env->DeleteLocalRef(cls);
            if(!env->ExceptionCheck()&&makeDm!=nullptr){
                danmakuInput=makeVideoTexture(0,0,0,true);
                auto layer=env->CallObjectMethod(app.activity,makeDm,jint(danmakuInput));
                app.checkJNI(env);
                if(layer){
                    danmakuTexture.reset(ASurfaceTexture_fromSurfaceTexture(env,layer));
                    env->DeleteLocalRef(layer);
                    LOGI("DANMAKU texture ready=%d input=%u",danmakuTexture!=nullptr,danmakuInput);
                }else{
                    LOGE("DANMAKU makeDanmakuTexture returned null");
                }
            }else if(env->ExceptionCheck()){
                LOGE("DANMAKU makeDanmakuTexture lookup exception");
                env->ExceptionClear();
            }else{
                LOGE("DANMAKU makeDanmakuTexture method not found");
            }
        }
        env->CallVoidMethod(app.activity,app.ready);
        app.checkJNI(env);
    }
    ~Movie(){
        decltype(app.frames) retired{};
        {
            std::unique_lock lock(app.frameMutex);
            app.frameRingClosing=true;
            app.latest=-1;
            app.frameCv.wait(lock,[&]{
                return !app.frameCopyInFlight && (!app.consumerFencePending || !app.xrActive);
            });
            // XR can no longer start a copy or publish another reader fence.
            retired.swap(app.frames);
            app.reading=-1;
            app.produced=0;
            app.consumed=0;
        }
        for(const auto& frame:retired){
            if(!frame.consumerFence)continue;
            for(int attempt=0;attempt<40;++attempt){
                const GLenum status=glClientWaitSync(frame.consumerFence,0,50000000ULL);
                if(status!=GL_TIMEOUT_EXPIRED)break;
            }
        }
        for(const auto& frame:retired){
            if(frame.fence)glDeleteSync(frame.fence);
            if(frame.consumerFence)glDeleteSync(frame.consumerFence);
            if(frame.tex)glDeleteTextures(1,&frame.tex);
        }
        glUseProgram(0);
        if(sharpenProgram)glDeleteProgram(sharpenProgram);
        glDeleteTextures(1,&sharpColor);
        if(cameraProgram)glDeleteProgram(cameraProgram);
        glDeleteTextures(1,&cameraColor);
        glDeleteTextures(1,&motionLeft);
        glDeleteTextures(2,heldFlow);
        glDeleteTextures(1,&anchorGuide);
        glDeleteTextures(2,anchorLum);
        glDeleteTextures(2,anchorMotion);
        glDeleteTextures(2,priorFlow);
        releaseVodRingTextures();
        subtitleTexture.reset();
        if(subtitleInput)glDeleteTextures(1,&subtitleInput);
        danmakuTexture.reset();
        if(danmakuInput)glDeleteTextures(1,&danmakuInput);
        texture.reset();
        glDeleteTextures(1,&input);
        for(int i=0;i<2;i++){glDeleteTextures(1,&rgb[i]);glDeleteTextures(1,&lum[i]);
            glDeleteTextures(1,&motionMap[i]);}
        glDeleteFramebuffers(1,&fbo);
        for(GLuint p:{reduce,reduce2d,reduceBox2d,luma,stereo,stereo2d,intermediate,predictionGuide,gray})
            if(p)glDeleteProgram(p);
        projector.release();
        bgCache.release();
        glDeleteTextures(1,&stereoGuide);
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
        frame.tex=0;
        frame.tex=makeVideoTexture(2*W,H);frame.width=W;
    }
    void reduceSource(Zip& zip,GLuint source){
        attach(fbo,zip.small);
        glUseProgram(reduce2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(reduce2dSrc,0);
        glViewport(0,0,zip.w,zip.h);glDrawArrays(GL_TRIANGLES,0,3);
    }
    bool queueCapture(Zip& zip,int sourceIndex,int64_t pts,const Clock::time_point& started,
                      bool temporalCandidate,bool preview=false){
        if(pending.valid)return false;
        reduceSource(zip,rgb[sourceIndex]);
        const int rgba=rgbaReadback.issue(0,0,zip.w,zip.h,GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.size());
        if(rgba<0)return false;
        pending.clear();
        pending.valid=true;pending.zip=&zip;pending.sourceIndex=sourceIndex;
        pending.timestamp=pts;pending.started=started;pending.rgbaToken=rgba;
        pending.temporalCandidate=temporalCandidate;
        pending.pausedOrPreview=preview||!app.playing.load();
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
    bool motionCut(const Zip& zip,const ActiveFrameRect& active){
        pilivr::MotionEvidence evidence;
        const auto& f=pending.motionForward;
        const auto& r=pending.motionReverse;
        for(int i=0;i<120*67*4;i+=4){
            evidence.add(Zip::halfValue(f[i]),Zip::halfValue(f[i+1]),
                         Zip::halfValue(r[i]),Zip::halfValue(r[i+1]));
        }
        const auto pan=evidence.proposal();
        if(pan && scene.matchesPan(zip.rgba.data(),zip.w,zip.h,active.x0,active.y0,active.x1,active.y1,
                int(std::lround(pan.x*zip.w/960.f)),int(std::lround(pan.y*zip.h/536.f))))
            pending.verified={pan,std::hypot(pan.x,pan.y)};
        else {
            pending.verified.pixels=scene.localMotion(zip.rgba.data(),zip.w,zip.h,
                active.x0,active.y0,active.x1,active.y1,evidence.cut(),[&](int x,int y,bool reverse){
                    const auto& map=reverse?r:f;
                    const int i=4*((y*67/zip.h)*120+x*120/zip.w);
                    return pilivr::Pan{Zip::halfValue(map[i]),Zip::halfValue(map[i+1])};
                });
        }
        return evidence.cut();
    }
    using CaptureRenderTarget = pilivr::CaptureRenderTarget;
    bool pollCapture(float aspect,float shift,bool interpolation,int64_t lastOutputPts,
                     double& aiMs,double& ncnnMs,double& motionMs,double& dispHostMs,bool& cut,
                     CaptureRenderTarget& target){
        if(!pending.valid||!pending.zip)return false;
        Zip& zip=*pending.zip;
        auto failPending=[&](){
            rgbaReadback.cancel(pending.rgbaToken);
            motionReadback.cancel(pending.motionToken[0]);
            motionReadback.cancel(pending.motionToken[1]);
            pending.clear();
            return false;
        };
        if(pending.valid&&!pending.drain&&millis(pending.started)>250.0){
            LOGE("PBO capture stalled for %.1f ms; cancelling pending readback",millis(pending.started));
            return failPending();
        }
        const auto deadline=Clock::now()+1ms;
        if(!pending.rgbaReady){
            const auto st=rgbaReadback.poll(pending.rgbaToken,zip.rgba.data(),zip.rgba.size(),deadline);
            if(st==PixelReadback::PollState::Pending)return false;
            if(st==PixelReadback::PollState::Failed)return failPending();
            pending.rgbaReady=true;
        }
        if(pending.temporalCandidate&&!pending.motionReady){
            if(!pending.motionTokenReady[0]){
                const auto st=motionReadback.poll(pending.motionToken[0],pending.motionForward.data(),
                                                  pending.motionForward.size()*sizeof(uint16_t),deadline);
                if(st==PixelReadback::PollState::Pending)return false;
                if(st==PixelReadback::PollState::Failed)return failPending();
                pending.motionTokenReady[0]=true;
            }
            if(!pending.motionTokenReady[1]){
                const auto st=motionReadback.poll(pending.motionToken[1],pending.motionReverse.data(),
                                                  pending.motionReverse.size()*sizeof(uint16_t),deadline);
                if(st==PixelReadback::PollState::Pending)return false;
                if(st==PixelReadback::PollState::Failed)return failPending();
                pending.motionTokenReady[1]=true;
            }
            pending.motionReady=true;
        }
#if PILI_TEST
        pending.captureMs=millis(pending.started);
        diag.captureReady(disparityGpu);
#endif
        const auto t=Clock::now();
        const bool paused=pending.pausedOrPreview||!app.playing.load();
        captionBox={};
        captionBoxW=captionBoxH=0;
        if(app.captionMode==1 && !(app.interpolate && motionReady) && zip.isDa2){
            captionBox=captionFilter.apply(zip.rgba.data(),zip.w,zip.h);
            if(captionBox){captionBoxW=zip.w;captionBoxH=zip.h;}
            if(captionBox){
                // QNN, temporal statistics and the GPU guide must all see the
                // same cleaned input. The full-size movie texture stays intact.
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D,zip.small);
                glTexSubImage2D(GL_TEXTURE_2D,0,0,captionBox.top,zip.w,captionBox.bottom-captionBox.top,
                                GL_RGBA,GL_UNSIGNED_BYTE,zip.rgba.data()+4*zip.w*captionBox.top);
            }
        }
        const auto tNcnn=Clock::now();
        const int64_t priorPts=depthStream.timeline.lastPts;
        const int64_t delta=priorPts>0?pending.timestamp-priorPts:0;
        const float fps=app.trackFps.load();
        const bool canHold=zip.isDa2 && !zip.holdUnavailable && !pending.depthRedraw && !pending.drain &&
            shift>0 && !app.isLiveStream && !app.captionMode;
        // The LDI lookahead ring only runs without interpolation. A motion
        // source can still use single-frame LDI after a scene reset.
        const auto timing=pilivr::motionTiming(fps,app.orderedSurface.load(),app.normalRate.load(),ecoPeriod!=0);
        const bool motionHold=canHold && interpolation && timing &&
            app.playing.load() && !app.inspection && ensureMotionHold();
        bool staged=motionHold || (canHold && !paused && !interpolation && !app.ldiMode && !pending.reproject &&
            pending.timestamp>0 && fps<=32.f && delta>=29000000 && delta<=46000000);
        if(staged && !zip.heldSmall){
            zip.heldSmall=tryMakeTexture(zip.w,zip.h,GL_RGBA8);
            if(zip.heldSmall)zip.heldRgba.resize(zip.rgba.size());
            else { zip.holdUnavailable=true; staged=false; }
        }
        app.motionLeadUs=staged&&motionHold?timing.leadUs:0;
        // Draining on pause neither changes the media clock nor the next
        // playback mode. Keep its compensation stable until resume/reset.
        if(!pending.drain&&!pending.depthRedraw&&app.playing.load())
            app.motionDelayMs=staged&&motionHold?timing.delayMs:0;
        int renderIndex=pending.sourceIndex;
        int64_t renderPts=pending.timestamp;
        pending.outputStarted=pending.started;
        float confidence;
        HeldInput::Boundary boundary{};
        if(pending.drain){
            zip.rotateGuide();
            boundary=held.mergeBoundary({});
            restoreHeldMotion(held,held.motion);
            held={};
            confidence=depthStream.sample(zip.rgba,zip.w,zip.h,renderPts,pending.started,paused,false,false,true);
        }else{
            const bool gap=pending.pairGap || depthStream.timeline.discontinuity(pending.timestamp) ||
                (held.motion && !pending.temporalCandidate && pending.timestamp!=held.pts);
            const auto active=detectActiveFrameRGBA(zip.rgba.data(),zip.w,zip.h);
            const bool flowCut=!gap && pending.temporalCandidate && motionCut(zip,active);
            const bool imageCut=scene.update(zip.rgba.data(),zip.w,zip.h,
                active.x0,active.y0,active.x1,active.y1,pending.temporalCandidate);
            const bool visualCut=pending.verified.pixels<=0.f && (imageCut || flowCut);
            const bool inputCut=gap || visualCut;
            if(inputCut)scene.breakExposure();
            // A skipped inference still consumes the previous result and
            // resamples its map with the current optical flow. Never reuse
            // the previous shot, including when a cut falls on a skip slot.
            using Request=pilivr::DepthRequest;
            const bool infer=!ecoPeriod||paused||pending.depthRedraw||
                ecoCadence.infer(pending.timestamp,ecoPeriod,inputCut);
            const auto request=infer?Request::Infer:Request::Reproject;
            if(staged){
                const HeldInput output=held;
                held={pending.sourceIndex,pending.timestamp,pending.started,inputCut,visualCut,gap,
                      motionHold,pending.temporalCandidate,pending.verified,pending.flowFromPts};
                confidence=depthStream.sample(zip.rgba,zip.w,zip.h,pending.timestamp,pending.started,
                    false,false,app.inspection.load()!=0,false,output.pts,inputCut,motionHold,request);
                zip.rotateGuide();
                restoreHeldMotion(output,motionHold);
                if(output.index<0){
                    target.emitReady=false;
                    aiMs=millis(t);
                    return true;
                }
                renderIndex=output.index;
                renderPts=output.pts;
                pending.outputStarted=output.started;
                boundary={output.cut,output.visualCut,output.gap};
            }else{
                if(held.motion)pending.temporalCandidate=pending.reproject=false;
                // A pause can overtake a pending capture, bypassing the drain.
                // The held cut already started a new depth generation when
                // staged. Keep that depth unless this input also starts a shot.
                boundary=held.mergeBoundary({inputCut,visualCut,gap});
                if(inputCut) invalidateDepth(false);
                else held={};
                const bool steadyMotion=interpolation&&!app.isLiveStream&&fps>=23.f&&fps<=30.1f;
                confidence=depthStream.sample(zip.rgba,zip.w,zip.h,pending.timestamp,pending.started,
                    paused,app.decoupledDepth.load(),app.inspection!=0,pending.depthRedraw,0,false,steadyMotion,request);
            }
        }
        cut=boundary.cut;
        pending.sceneBoundary=cut;
        if(cut){
            // Reset on the emitted side, before flat, skipped-depth or LDI
            // paths can return. An incoming staged cut still belongs to held.
            resetBgCache();
            zip.flat();
            disparityGpu.resetTemporal();
        }
        const bool useMotion=pending.temporalCandidate && zip.history && !cut;
        const bool hudEnabled=app.hudMaskEnabled.load();
        overlayMaskBuilder.update(zip.rgba.data(),zip.w,zip.h,captionBox,hudEnabled,cut);
        const uint8_t* overlayMaskPtr=overlayMaskBuilder.maskPtrIfActive();
        if(overlayMaskPtr)zip.uploadOverlayMask(overlayMaskPtr);
        const auto& anchor=depthStream.anchor;
        ncnnMs=depthStream.anchorFresh && anchor.ok?std::max(0.,anchor.callMs):0.;
        const bool gpuTemporal=confidence>0 && shift>0.f && disparityGpu.init() && disparityGpu.hasImgStore;
        if(confidence>0){
            // An interpolation pair needs a valid preceding normalized map.
            cut=cut || !zip.history;
            const float motionPixels=useMotion?pending.verified.pixels:0.f;
            if(zip.normalize(anchor.raw.data(),useMotion&&!gpuTemporal,cut,gpuTemporal,
                             interpolation&&!gpuTemporal,overlayMaskPtr,motionPixels))cut=true;
        }
        postHostMs=millis(tNcnn);
        motionMs=0;
        const bool noDepth=confidence<=0.f || !zip.history;
        if(noDepth){
            // A flat output is a cut and can return before the cache update.
            resetBgCache();
            if(zip.history) zip.flat();
            zip.ldiReady=false;
            zip.priorLdiReady=false;
            zip.layered=false;
            cut=true;
            ++depthStream.stats.flat;
            disparityGpu.resetTemporal();
        }
        // Preserve the PTS order of a running VOD lookahead. A late prediction
        // must not discard the preceding buffered RGB frames or restart warmup.
        const bool keepVod=vodRing.pendingCount()>0 && !pending.pausedOrPreview &&
            pending.timestamp>0 && app.ldiMode.load()!=0 && !app.isLiveStream.load() &&
            !interpolation && !vodOomDisabled && shift>0.f && disparityGpu.hasLdi;
        if(noDepth && !keepVod){
            vodRing.reset();
            lastWasVodLdi=false;
            app.ldiLookaheadDelayMs=0;
            target={true,rgb[renderIndex],renderPts,.14f,0.f,captionBox};
#if PILI_TEST
            gpuSurface=false;
#endif
            aiMs=millis(t);
            return true;
        }
        const bool sameTime=anchor.pts==renderPts && (renderPts>0||pending.outputIndex>=0);
        if(!noDepth && depthStream.anchorFresh && sameTime)
            ++depthStream.stats.exact;
        const auto tAlign=Clock::now();
        // If the completed job belongs to the preceding RGB frame, the
        // adjacent bidirectional vectors already map exactly these two PTS.
        const int64_t leftPts=pending.outputIndex>=0?lastOutputPts:priorPts;
        const bool adjacent=!noDepth && !sameTime && useMotion && !cut && leftPts>0 && anchor.pts==leftPts;
        const bool anchorFlow=adjacent || (!noDepth && !sameTime && shift>0.f && disparityGpu.init() && alignAnchor(zip,renderPts));
        if(anchorFlow) ++depthStream.stats.warped;
        motionMs=millis(tAlign);
        const GLuint anchorFwd=adjacent?motionMap[0]:(anchorFlow?anchorMotion[0]:0);
        const GLuint anchorRev=adjacent?motionMap[1]:(anchorFlow?anchorMotion[1]:0);
        if(useMotion&&!cut&&!gpuTemporal){
            const auto tMot=Clock::now();
            zip.blendMotion(pending.motionForward,pending.motionReverse);
            motionMs+=millis(tMot);
        }
        // A late reset from normalization can still need the outgoing depth
        // for half-frame prediction. Leave that texture intact until drawMid.
        if(useMotion || (pending.outputIndex>=0 && pending.temporalCandidate)) zip.rotateDepthTexture();
        const auto tDisp=Clock::now();
        const float frameScale=noDepth?0.f:zip.framing.scale*confidence;
        const bool tracked=app.headParallax.load() && !app.inspection.load();
        const float effectiveShift=sceneShift(shift,frameScale,tracked);
        const bool runGpuTemp=gpuTemporal && effectiveShift>0.f && zip.lastTempParams.enabled;
#if PILI_TEST
        diag.begin("disp",zip.w);
#endif
        const auto preset=DisparityPreset::fromInt(app.contentPreset.load());
        const bool ldiReq = keepVod || (!interpolation && app.ldiMode.load() != 0 && effectiveShift > 0.f && disparityGpu.init() && disparityGpu.hasLdi);
        // Lookahead can return early. A skipped depth observation cannot
        // seed a new shot, either, even if normalization detected the cut.
        const bool realDepth=anchor.ok && anchor.pts==renderPts;
        if(ldiReq || (!realDepth && boundary.cacheCut(cut)))resetBgCache();
        int ldiCW = zip.w, ldiCH = zip.h;
        if (ldiReq) {
            computeLdiColorSize(rgbW, rgbH, zip.w, zip.h, ldiCW, ldiCH);
            zip.ensureLdiTextures(ldiCW, ldiCH);
            if (interpolation || useMotion) zip.ensurePreDepthTexture();
        }
        const bool vodEligible = ldiReq && pending.timestamp > 0 && !app.isLiveStream.load() && !interpolation && !pending.pausedOrPreview &&
            !vodOomDisabled && (int64_t(rgbW) * int64_t(rgbH) <= kVodRingMaxSourcePixels);
        // Pre-Lipschitz depth is only consumed by the midpoint LDI path.
        const GLuint preDepthOut = (ldiReq && (interpolation || useMotion) && zip.preDepthTex) ? zip.preDepthTex : 0;
        const bool useVodRing = vodEligible && (app.playing.load() || vodRing.pendingCount() > 0);
        bool gpuOk = false;
        target = {true, rgb[renderIndex], renderPts, zip.framing.conv, frameScale, captionBox};
        if (useVodRing) {
            if (vodRgbW != rgbW || vodRgbH != rgbH || vodDepthW != zip.w || vodDepthH != zip.h ||
                vodColorW != ldiCW || vodColorH != ldiCH) {
                releaseVodRingTextures();
                vodRgbW = rgbW; vodRgbH = rgbH; vodDepthW = zip.w; vodDepthH = zip.h;
                vodColorW = ldiCW; vodColorH = ldiCH;
            }
            vodRing.configure(pilivr::VodLookaheadRing::kMaxK, false);
            const int wIdx = vodRing.acquireWriteSlot();
            if (wIdx >= 0 && ensureVodSlotTextures(vodRing.slot(wIdx), zip.w, zip.h, ldiCW, ldiCH)) {
                auto& ws = vodRing.slot(wIdx);
                copyTex2d(rgb[pending.sourceIndex], ws.rgbTex, rgbW, rgbH);
                downsampleBox2d(rgb[pending.sourceIndex], ws.halfRgbTex, rgbW, rgbH, ldiCW, ldiCH);
                copyTex2d(zip.small, ws.smallTex, zip.w, zip.h);
                ws.hasAnchorFlow=false;
                if(anchorFlow){
                    if(!ws.anchorFwd) ws.anchorFwd=tryMakeTexture(120,67,GL_RGBA16F);
                    if(!ws.anchorRev) ws.anchorRev=tryMakeTexture(120,67,GL_RGBA16F);
                    if(ws.anchorFwd && ws.anchorRev){
                        copyTex2d(anchorFwd,ws.anchorFwd,120,67);
                        copyTex2d(anchorRev,ws.anchorRev,120,67);
                        ws.hasAnchorFlow=true;
                    }
                }
                const bool slotHasFlow = pending.reproject && !cut;
                if (slotHasFlow && ws.fwdFlowTex && ws.revFlowTex) {
                    copyTex2d(motionMap[0], ws.fwdFlowTex, 120, 67);
                    copyTex2d(motionMap[1], ws.revFlowTex, 120, 67);
                }
                if (overlayMaskPtr) {
                    if (!ws.overlayMaskTex) ws.overlayMaskTex = tryMakeTexture(zip.w, zip.h, GL_R8);
                    if (ws.overlayMaskTex) {
                        glActiveTexture(GL_TEXTURE0);
                        glBindTexture(GL_TEXTURE_2D, ws.overlayMaskTex);
                        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, zip.w, zip.h, GL_RED, GL_UNSIGNED_BYTE, overlayMaskPtr);
                        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
                        ws.hasOverlayMask = true;
                    } else {
                        ws.hasOverlayMask = false;
                    }
                } else {
                    ws.hasOverlayMask = false;
                }
                ws.capL = captionBox.left; ws.capT = captionBox.top;
                ws.capR = captionBox.right; ws.capB = captionBox.bottom;
                ws.capW = captionBoxW; ws.capH = captionBoxH;
                ws.smoothDepth = zip.smooth;
                ws.convState = zip.framing.conv;
                ws.sceneScale = frameScale;
                ws.w = zip.w;
                ws.h = zip.h;
                vodTempParams[wIdx] = zip.lastTempParams;
                vodPresets[wIdx] = preset;
                const bool preOk = !noDepth && disparityGpu.computePreDepth(zip.smooth.data(), ws.smallTex, ws.preDepthTex,
                                                                zip.w, zip.h, effectiveShift, aspect, preset, anchorFwd, anchorRev,
                                                                ws.hasOverlayMask ? ws.overlayMaskTex : 0);
                const bool slotCut = cut || !preOk;
                const auto dec = vodRing.commitPush(wIdx, pending.timestamp, slotCut, slotHasFlow && preOk);
                app.ldiLookaheadDelayMs = vodRing.activeDelayMs();
                if (!dec.emitReady) {
                    target.emitReady = false;
                    zip.ldiReady = false;
#if PILI_TEST
                    diag.end(true);
                    gpuSurface = true;
#endif
                    dispHostMs = millis(tDisp);
                    aiMs = millis(t);
                    return true;
                }
                const auto& rs = vodRing.slot(dec.renderSlot);
                LdiLookaheadInputs la{};
                la.count = dec.futureCount;
                la.requireFlow = motionReady;
                for (int j = 0; j < dec.futureCount; ++j) {
                    const auto& fs = vodRing.slot(dec.futureSlots[j]);
                    la.guideTex[j] = fs.halfRgbTex ? fs.halfRgbTex : fs.smallTex;
                    la.preDepthTex[j] = fs.preDepthTex;
                    la.fwdFlowTex[j] = fs.hasFlow ? fs.fwdFlowTex : 0;
                    la.revFlowTex[j] = fs.hasFlow ? fs.revFlowTex : 0;
                    la.overlayMaskTex[j] = fs.hasOverlayMask ? fs.overlayMaskTex : 0;
                }
                const float rShift = sceneShift(shift,rs.sceneScale,tracked);
                const bool rGpuTemp = gpuTemporal && rShift > 0.f && vodTempParams[dec.renderSlot].enabled;
                if (!rGpuTemp || !lastWasVodLdi || rs.sceneCut) disparityGpu.resetTemporal();
                const bool rsFlowOk = rs.hasFlow && !rs.sceneCut;
                if(rShift>0.f)zip.depthWritten();
                gpuOk = rShift<=0.f || disparityGpu.run(rs.smoothDepth.data(), rs.smallTex, zip.depth, rs.w, rs.h, rShift, aspect,
                                         rGpuTemp ? &vodTempParams[dec.renderSlot] : nullptr,
                                         rsFlowOk ? rs.fwdFlowTex : 0, rsFlowOk ? rs.revFlowTex : 0,
                                         true, vodPresets[dec.renderSlot], true, rs.hasOverlayMask ? rs.overlayMaskTex : 0,
                                         zip.ldiBgTex, zip.ldiFgTex, &la,
                                         rs.halfRgbTex ? rs.halfRgbTex : rs.rgbTex, zip.ldiColorW, zip.ldiColorH,
                                         rs.hasAnchorFlow?rs.anchorFwd:0, rs.hasAnchorFlow?rs.anchorRev:0,
                                         0,zip.pointBorderTex);
                lastWasVodLdi = gpuOk && rShift>0.f;
                zip.ldiReady = lastWasVodLdi && disparityGpu.lastRunHadLdi;
                if (!vodRing.finishRender(dec.renderSlot, gpuOk, &target)) {
                    // target still describes the same current frame as zip.smooth/rgba.
                    app.ldiLookaheadDelayMs = 0;
                    disparityGpu.resetTemporal();
                    cut = true;
                }
            } else {
                vodRing.reset();
                disparityGpu.resetTemporal();
                lastWasVodLdi = false;
                app.ldiLookaheadDelayMs = 0;
                const bool curFlowOk = pending.reproject && !cut;
                zip.depthWritten();
                gpuOk = disparityGpu.run(zip.smooth.data(), zip.small, zip.depth, zip.w, zip.h, effectiveShift, aspect,
                                         runGpuTemp ? &zip.lastTempParams : nullptr,
                                         curFlowOk ? motionMap[0] : 0, curFlowOk ? motionMap[1] : 0, true, preset,
                                         ldiReq, overlayMaskPtr ? zip.overlayMaskTex : 0,
                                         ldiReq ? zip.ldiBgTex : 0, ldiReq ? zip.ldiFgTex : 0, nullptr,
                                         ldiReq ? rgb[renderIndex] : 0,
                                         ldiReq ? zip.ldiColorW : 0, ldiReq ? zip.ldiColorH : 0, anchorFwd, anchorRev,
                                         0,zip.pointBorderTex);
                zip.ldiReady = gpuOk && ldiReq && disparityGpu.lastRunHadLdi;
                zip.priorLdiReady = false;
            }
        } else {
            if (vodRing.isActive() || vodRing.pendingCount() > 0 || lastWasVodLdi) {
                vodRing.configure(0, true);
                disparityGpu.resetTemporal();
                lastWasVodLdi = false;
                app.ldiLookaheadDelayMs = 0;
            }
            if (!runGpuTemp) disparityGpu.resetTemporal();
            const bool curFlowOk = (pending.reproject || (useMotion && interpolation)) && !cut;
            zip.depthWritten();
            gpuOk = disparityGpu.run(zip.smooth.data(),zip.small,zip.depth,zip.w,zip.h,effectiveShift,aspect,
                                 runGpuTemp ? &zip.lastTempParams : nullptr,
                                 curFlowOk ? motionMap[0] : 0, curFlowOk ? motionMap[1] : 0, true,preset,
                                 ldiReq, overlayMaskPtr ? zip.overlayMaskTex : 0,
                                 ldiReq ? zip.ldiBgTex : 0, ldiReq ? zip.ldiFgTex : 0, nullptr,
                                 ldiReq ? rgb[renderIndex] : 0,
                                 ldiReq ? zip.ldiColorW : 0, ldiReq ? zip.ldiColorH : 0, anchorFwd, anchorRev,
                                 preDepthOut,zip.pointBorderTex);
            zip.ldiReady = gpuOk && ldiReq && disparityGpu.lastRunHadLdi;
        }
        zip.layered=gpuOk && effectiveShift>0.f && !zip.ldiReady;
        if(!gpuOk || !zip.layered){
            resetBgCache();
        }else if(!ldiReq && !noDepth && !useVodRing){
            const int64_t wallNowNs=std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count();
            int64_t cachePts=bgClockNs;
            if(renderPts!=bgLastRenderPts || !bgCache.valid()){
                const int64_t ptsStep=(bgLastRenderPts>=0)?(renderPts-bgLastRenderPts):-1;
                const int64_t wallStep=(bgLastWallNs>0)?(wallNowNs-bgLastWallNs):0;
                if(ptsStep>0 && ptsStep<=450000000LL){
                    cachePts=bgClockNs+ptsStep;
                }else if(bgCache.valid() && wallStep>0 && wallStep<=450000000LL){
                    // Keep monotonic time across LibVLC boot/media clock glitches or brief 66ms drops;
                    // true scene cuts are still rejected immediately by kRegistration's 5-sample check.
                    cachePts=bgClockNs+wallStep;
                }else{
                    cachePts=wallNowNs;
                }
            }
            pilivr::ProjectedBgInputs bg;
            bg.rgb=target.rgbTex;
            bg.layeredDepth=zip.depth;
            bg.overlayMask=overlayMaskPtr?zip.overlayMaskTex:0;
            bg.rgbW=rgbW;bg.rgbH=rgbH;
            bg.depthW=zip.w;bg.depthH=zip.h;
            bg.pts=cachePts;
            bg.cut=boundary.cacheCut(cut);
            bg.realDepth=realDepth;
            bg.flowMatchesPair=!bg.cut && useMotion && pending.reproject && pending.flowFromPts>=0 &&
                               bgLastRenderPts==pending.flowFromPts && bgCache.valid();
            if(bg.flowMatchesPair)bg.reverseFlow=motionMap[1];
            const auto& active=zip.lastActiveRect;
            if(active.valid())bg.active={float(active.x0)/zip.w,float(active.y0)/zip.h,
                                         float(active.x1)/zip.w,float(active.y1)/zip.h};
            if(bgCache.update(bg)){
                bgLastRenderPts=renderPts;
                bgClockNs=cachePts;
                bgLastWallNs=wallNowNs;
                bgCacheFramePts=renderPts;
            }else if(!bgCache.valid()){
                bgLastRenderPts=-1;bgLastWallNs=0;bgCacheFramePts=-1;
            }
        }
#if PILI_TEST
        diag.end(gpuOk);
        gpuSurface=gpuOk && target.sceneScale>0.f;
#endif
        if(!gpuOk && !noDepth){
            if(gpuTemporal){
                const auto& active=zip.lastActiveRect;
                zip.stabilizer.processRGBA(zip.smooth.data(),zip.rgba.data(),cut,
                    active.x0,active.y0,active.x1,active.y1,overlayMaskPtr);
            }
            const float* data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,effectiveShift,aspect,1.f,zip.rgba.data(),preset);
            const size_t nPix=size_t(zip.w)*size_t(zip.h);
            cpuDepthRgba.resize(nPix*4);
            for(size_t i=0;i<nPix;++i){
                cpuDepthRgba[i*4]=data[i];
                cpuDepthRgba[i*4+1]=0.f;
                cpuDepthRgba[i*4+2]=0.f;
                cpuDepthRgba[i*4+3]=1.f;
            }
            zip.depthWritten();
            if(!disparityGpu.uploadFallbackDepth(zip.depth,zip.w,zip.h,cpuDepthRgba.data())){
                LOGE("Depth fallback upload failed, displaying current RGB");
                disparityGpu.resetTemporal();
                zip.stabilizer.reset();
                zip.history=false;
                target={true,rgb[renderIndex],renderPts,.14f,0.f,captionBox};
            }
        }
        dispHostMs=millis(tDisp);
        aiMs=millis(t);
        return true;
    }
    void copyLuma(GLuint source,GLuint target,bool detail=false){
        attach(fbo,target);glUseProgram(luma);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(lumaSrc,0);
        glUniform1i(lumaDetail,detail);
        glViewport(0,0,960,536);glDrawArrays(GL_TRIANGLES,0,3);
    }
    void readScreenMetrics(float& scrW, float& scrD) {
        scrW = 5.2f; scrD = kDefaultViewDistM;
        std::lock_guard lock(app.uiMutex);
        if (app.screen.width > 0) scrW = app.screen.width * 0.1f;
        if (app.screen.distance > 0) scrD = app.screen.distance * 0.1f;
    }
    float fovBaseShift(int strength,int baseline,int spaceDepth){
        float w,d;
        readScreenMetrics(w,d);
        return computeFovSafeShift(baseStereoShift(strength,baseline,spaceDepth),w,d);
    }
    StereoProjection projection(int strength,int baseline,int spaceDepth,float scale,float conv,bool tracked){
        float w,d;
        readScreenMetrics(w,d);
        return stereoProjection(strength,baseline,spaceDepth,scale,conv,app.convBias.load(),w,d,tracked);
    }
    // Donor tiles and LDI ranges must describe the pose used by both eye passes.
    struct PreparedProjection {
        StereoProjection optics;
        float hpRawX,hpRawY;
        float clampedHpX() const {
            const float limit=std::min(optics.shift*.32f,std::max(0.f,.054f-optics.shift));
            return std::clamp(hpRawX,-limit,limit);
        }
    };
    PreparedProjection prepareProjection(int strength,int baseline,int spaceDepth,float scale,float conv,bool allowHp){
        const bool tracked=allowHp && app.headParallax.load();
        return {projection(strength,baseline,spaceDepth,scale,conv,tracked),
                tracked?app.headParallaxX.load():0.f,tracked?app.headParallaxY.load():0.f};
    }
    // With no depth preview or packed stereo, both eyes can sample the decoder
    // directly. The old OES -> RGB -> eye path flipped Y twice and copied a full frame.
    void drawFlat(Frame& frame,int W,float aspect,bool cover,int edgeMode,float fade){
        ensureFrame(frame,W);
        const int H=videoHeight(W);
        const int w=cover?W:std::clamp(int(std::lround(H*aspect)),1,W);
        const int h=cover?H:std::clamp(int(std::lround(W/aspect)),1,H);
        attach(fbo,frame.tex);
        glClearColor(0,0,0,edgeMode==1?0.f:1.f);glClear(GL_COLOR_BUFFER_BIT);
        use(stereo,stereoTransform,stereoMovie);
        const float ratio=cover?float(W)/H/aspect:1.f;
        glUniform2f(flatCrop,std::min(1.f,ratio),std::min(1.f,1.f/ratio));
        glUniform1f(flatFade,edgeMode==1?std::clamp(fade/.16f,0.f,8.f):-1.f);
        for(int i=0;i<2;i++){
            glViewport(i*W+(W-w)/2,(H-h)/2,w,h);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        drawSubtitle(W,H,w,h,0.f);
        drawDanmaku(W,H,w,h,0.f);
        glcheck("flat video");
    }
    void ensureStereoGuide(){
        // One 960x536 pass per frame instead of five flow or depth
        // evaluations per output pixel per eye. Keep full-resolution RGB.
        if(!stereoGuide&&!guideUnavailable){
            stereoGuide=tryMakeTexture(960,536,GL_RGBA16F);
            if(stereoGuide){
                glBindFramebuffer(GL_FRAMEBUFFER,fbo);
                glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,stereoGuide,0);
                if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE){
                    glDeleteTextures(1,&stereoGuide);
                    stereoGuide=0;
                }
            }
            guideUnavailable=!stereoGuide;
            LOGI("STEREO sharedGuide=%d",int(stereoGuide!=0));
        }
    }
    bool bindCameraColor(GLuint source){
        const bool allocating=!cameraColor;
        if(allocating){
            cameraColor=tryMakeTexture(rgbW,rgbH,sourceFormat);
            // tryMakeTexture uses unit 0 even when allocation fails.
            glBindTexture(GL_TEXTURE_2D,source);
        }
        if(cameraColor){
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,cameraColor,0);
            if(!allocating)return true;
            const GLenum status=glCheckFramebufferStatus(GL_FRAMEBUFFER);
            const GLenum error=glGetError();
            if(status!=GL_FRAMEBUFFER_COMPLETE || error!=GL_NO_ERROR){
                LOGI("STEREO camera framebuffer unavailable (status=0x%x error=0x%x)",status,error);
                glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,0,0);
                glDeleteTextures(1,&cameraColor);
                cameraColor=0;
            }
        }
        cameraUnavailable=!cameraColor;
        LOGI("STEREO camera frame=%d size=%dx%d",int(!cameraUnavailable),rgbW,rgbH);
        return !cameraUnavailable;
    }
    bool sharpenSource(GLuint source,int texW,int texH){
        if(texW<=0 || texH<=0)return false;
        // Remember a failed allocation until the source size changes.
        const bool resized=sharpW!=texW || sharpH!=texH;
        if(resized){
            glDeleteTextures(1,&sharpColor);
            sharpW=texW;sharpH=texH;
            sharpColor=tryMakeTexture(texW,texH,sourceFormat);
            if(!sharpColor)LOGI("STEREO sharp texture unavailable at %dx%d",texW,texH);
        }
        // tryMakeTexture uses unit 0, including on the failure path.
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        if(!sharpColor)return false;
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,sharpColor,0);
        if(resized){
            const GLenum status=glCheckFramebufferStatus(GL_FRAMEBUFFER);
            const GLenum error=glGetError();
            if(status!=GL_FRAMEBUFFER_COMPLETE || error!=GL_NO_ERROR){
                LOGI("STEREO sharp framebuffer unavailable (status=0x%x error=0x%x)",status,error);
                glDeleteTextures(1,&sharpColor);
                sharpColor=0;
                return false;
            }
        }
        glUseProgram(sharpenProgram);
        glViewport(0,0,texW,texH);
        glDrawArrays(GL_TRIANGLES,0,3);
        return true;
    }
    struct LdiDrawOverride {
        GLuint rangeTex = 0, bgTex = 0, fgTex = 0;
        int w = 0, h = 0;
        bool prebuiltRange = false;
    };
    void draw2d(Frame& frame,GLuint source,GLuint depthTex,int W,float aspect,int strength,
                int baseline,int inspection,int spaceDepth=100,int sbs=0,float convBase=0.06f,float sceneScale=1.f,
                const Zip* captured=nullptr,bool coverFit=false,int edgeMode=0,float fadeStrength=0.16f,
                const CaptionBox* capOverride=nullptr,const PreparedProjection* prepared=nullptr,
                const LdiDrawOverride* ldiOverride=nullptr,GLuint preparedReach=0,
                GLuint bgColor=0,GLuint bgGeom=0){
        ensureFrame(frame,W);const int H=videoHeight(W);
        sbs=std::clamp(sbs,0,3);
        const auto pose=prepared?*prepared:prepareProjection(strength,baseline,spaceDepth,sceneScale,convBase,!sbs && !inspection);
        const auto [shift,safeConv,referenceShift]=pose.optics;
        const int slot=(inspection==1&&!sbs)?W/2:W;
        const bool useCover=coverFit&&inspection!=1;
        const int effSlot=useCover?W:slot;
        const int w=useCover?W:std::clamp(int(std::lround(H*aspect)),1,slot);
        const int h=useCover?H:std::clamp(int(std::lround(slot/aspect)),1,H);
        // The inspection quad reads the same full depth texture after the
        // stereo pass. It does not need a second full-resolution JBU solve.
        const bool shareDepth=!sbs && shift>0.f && depthTex &&
            (app.interpolate || (captured && captured->isDa2 && !app.ldiMode && !app.isLiveStream));
        const auto crop=filmCrop(useCover,aspect,w,h);
        if(shareDepth && app.interpolate)ensureStereoGuide();
        // A failed interpolation allocation must not alternate between
        // projected real frames and the scalar fallback on midpoints.
        const bool compatible=!app.interpolate || (stereoGuide && cameraProgram && !cameraUnavailable);
        const float hpXClamped=pose.clampedHpX();
        GLuint reachTex=preparedReach;
        bool projected=prepared && preparedReach;
        if(!prepared && compatible && !inspection && !sbs && depthTex && shift>0.f &&
           captured && captured->layered){
            if(GLuint view=projector.resolve(depthTex,shift,safeConv,0,0,0.f,crop[2],source,0,hpXClamped,
                                              captured->depthVersion,0,captured->pointBorderTex)){
                depthTex=view;
                reachTex=projector.reachTexture();
                projected=true;
            }
        }
        if(shareDepth && !app.interpolate && !projected)ensureStereoGuide();
        glUseProgram(stereo2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
        GLint texW=0,texH=0;
        glActiveTexture(GL_TEXTURE0);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&texW);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_HEIGHT,&texH);
        glUniform1i(stereo2dMovie,0);
        glUniform1i(stereo2dDepth,1);
        glUniform2f(stereo2dInvMovieSize,texW>0?1.f/float(texW):0.f,texH>0?1.f/float(texH):0.f);
        glUniform1i(stereo2dEdgeMode,edgeMode);
        glUniform1f(stereo2dFadeStrength,fadeStrength);
        glUniform1f(stereo2dConv,safeConv);
        glUniform1i(stereo2dSbs,sbs);
        glUniform2f(stereo2dHeadParallax,pose.hpRawX,pose.hpRawY);
        bool ldiUse = false;
        GLuint ldiRangeTex = 0, ldiBgTex = 0, ldiFgTex = 0;
        if(ldiOverride && ldiOverride->rangeTex && ldiOverride->bgTex && ldiOverride->fgTex &&
           !sbs && !inspection && shift > 0.f){
            if(ldiOverride->prebuiltRange){
                ldiUse = true;
            }else{
                ldiUse = disparityGpu.buildLdiBandRange(ldiOverride->rangeTex, ldiOverride->fgTex,
                                                        ldiOverride->w, ldiOverride->h, shift, safeConv,
                                                        hpXClamped * crop[2], crop[2]);
            }
            ldiRangeTex = ldiOverride->rangeTex;
            ldiBgTex = ldiOverride->bgTex;
            ldiFgTex = ldiOverride->fgTex;
            glUseProgram(stereo2d);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, source);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, depthTex);
        }else if(app.ldiMode.load() != 0 && !sbs && !inspection && shift > 0.f &&
           captured && captured->ldiReady && depthTex == captured->depth &&
           captured->ldiBgTex && captured->ldiFgTex && captured->ldiRangeTex){
            ldiUse = disparityGpu.buildLdiBandRange(captured->ldiRangeTex, captured->ldiFgTex,
                                                    captured->w, captured->h, shift, safeConv,
                                                    hpXClamped * crop[2], crop[2]);
            ldiRangeTex = captured->ldiRangeTex;
            ldiBgTex = captured->ldiBgTex;
            ldiFgTex = captured->ldiFgTex;
            glUseProgram(stereo2d);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, source);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, depthTex);
        }
        const bool hasBgCache=bgColor && bgGeom && projected && !ldiUse && !inspection;
        glUniform1i(stereo2dHasBgCache,hasBgCache);
        glUniform1i(stereo2dLdiEnabled, ldiUse ? 1 : 0);
        if(hasBgCache){
            glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,bgColor);
            glActiveTexture(GL_TEXTURE3);glBindTexture(GL_TEXTURE_2D,bgGeom);
        }
        if(ldiUse){
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, ldiRangeTex);
            glUniform1i(stereo2dBandRange, 2);
            glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, ldiBgTex);
            glUniform1i(stereo2dBgFilled, 3);
            glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, ldiFgTex);
            glUniform1i(stereo2dFgClean, 4);
            glActiveTexture(GL_TEXTURE0);
        }
        glActiveTexture(GL_TEXTURE5);glBindTexture(GL_TEXTURE_2D,reachTex);
        glUniform1i(stereo2dReach,5);
        glUniform1i(stereo2dHasReach,reachTex?1:0);
        const bool hasDonors=projected && !ldiUse && !inspection &&
                             projector.donorTexture(0) && projector.donorTexture(1);
        if(hasDonors){
            for(int i=0;i<2;++i){
                glActiveTexture(GL_TEXTURE7+i);
                glBindTexture(GL_TEXTURE_2D,projector.donorTexture(i));
            }
        }
        glUniform1i(stereo2dHasDonorMap,hasDonors);
        glActiveTexture(GL_TEXTURE0);
        glUniform4fv(stereo2dRect,1,crop.data());
        // The preceding midpoint has finished sampling the guide in this
        // GL command stream. Only run the 960x536 JBU guide pass on the scalar
        // fallback path; projected viewMaps sample directly from StereoProjector.
        const bool cached=shareDepth && stereoGuide && !ldiUse && !projected;
        if(cached){
            glActiveTexture(GL_TEXTURE9);
            glBindTexture(GL_TEXTURE_2D,0);
            attach(fbo,stereoGuide);
            glViewport(0,0,960,536);
            glUniform1f(stereo2dOffset,shift);
            glUniform1i(stereo2dGuideMode,1);
            glUniform2f(stereo2dEyeViewport,0.f,0.f);
            glDrawArrays(GL_TRIANGLES,0,3);
            glBindTexture(GL_TEXTURE_2D,stereoGuide);
            glActiveTexture(GL_TEXTURE6);
            glBindTexture(GL_TEXTURE_2D,stereoGuide);
            glActiveTexture(GL_TEXTURE0);
        }
        const bool sparseReveal=hasDonors && projectedRevealDonor.id &&
                                projector.revealTilesBuffer() && projector.revealIndirectBuffer() &&
                                !glIsEnabled(GL_BLEND);
        const bool projectedPass=projected && reachTex && !ldiUse && !sbs && !inspection &&
                                 projectedEyes.id && (sparseReveal || projectedReveal.id);
        // Resolve and donor matching have finished. Keep raw movie on unit 0
        // for ownership and background extension in both reveal variants.
        const bool useSharp=projectedPass && projectedEyesSharp.id && sharpenProgram &&
                            sharpenSource(source,texW,texH);
        // Keep the base and sparse reveal draws in the same render target.
        attach(fbo,frame.tex);
        glClearColor(0,0,0,edgeMode==1?0.f:1.f);glClear(GL_COLOR_BUFFER_BIT);
        if(useSharp){
            glActiveTexture(GL_TEXTURE10);glBindTexture(GL_TEXTURE_2D,sharpColor);
            glActiveTexture(GL_TEXTURE0);
        }
        const GuidedEyes* eyes=nullptr;
        if(projectedPass)eyes=useSharp?&projectedEyesSharp:&projectedEyes;
        else if(cached && guidedSource.id)eyes=&guidedSource;
        const auto drawEyes=[&](const GuidedEyes* pass,float eyeShift,float convergence,
                                const SparseProjectedReveal* tiles=nullptr){
            if(pass){
                pass->use(eyeShift,convergence,crop,texW,texH,pose.hpRawX,pose.hpRawY,edgeMode,fadeStrength);
                glUniform1i(pass->hasReach,reachTex?1:0);
                glUniform1i(pass->hasDonorMap,hasDonors);
                glUniform1i(pass->hasBgCache,hasBgCache);
                glUniform1i(pass->sharpenedSource,useSharp);
            }else{
                glUniform1i(stereo2dGuideMode,cached?2:0);
                glUniform1f(stereo2dOffset,eyeShift);
            }
            glUniform2f(pass?pass->viewport:stereo2dEyeViewport,projected?float(w):0.f,projected?float(h):0.f);
            for(int i=0;i<2;i++){
                const int vx=i*W+(effSlot-w)/2, vy=(H-h)/2;
                glViewport(vx,vy,w,h);
                glUniform1i(pass?pass->eye:stereo2dEye,i);
                glUniform2f(pass?pass->origin:stereo2dEyeOrigin,float(vx),float(vy));
                if(tiles)projector.drawRevealTiles(i,tiles->grid,tiles->stride,tiles->stream);
                else glDrawArrays(GL_TRIANGLES,0,3);
            }
        };
        drawEyes(eyes,shift,safeConv);
        if(projectedPass){
            if(sparseReveal){
                projector.bindRevealTiles();
                drawEyes(&projectedRevealDonor,shift,safeConv,&projectedRevealDonor);
                projector.unbindRevealTiles();
            }else drawEyes(&projectedReveal,shift,safeConv);
        }
        if(useSharp){
            glActiveTexture(GL_TEXTURE10);glBindTexture(GL_TEXTURE_2D,0);
        }
        glActiveTexture(GL_TEXTURE5);glBindTexture(GL_TEXTURE_2D,0);
        if(cached){
            glActiveTexture(GL_TEXTURE9);glBindTexture(GL_TEXTURE_2D,0);
            glActiveTexture(GL_TEXTURE6);glBindTexture(GL_TEXTURE_2D,0);
        }
        if(hasDonors){
            for(int unit:{7,8}){
                glActiveTexture(GL_TEXTURE0+unit);glBindTexture(GL_TEXTURE_2D,0);
            }
        }
        glActiveTexture(GL_TEXTURE0);
        if(ldiUse || hasBgCache){
            for(int u=ldiUse?4:3;u>=2;--u){ glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0); }
            glActiveTexture(GL_TEXTURE0);
        }
        if(!inspection){
            const CaptionBox activeCap = capOverride ? *capOverride : captionBox;
            if(!sbs && depthTex && activeCap && captured){
                captions.protect(source,activeCap,captured->w,captured->h,shift,W,H,w,h);
            }else if(prepared && activeCap && captionBoxW>0 && captionBoxH>0){
                captions.protect(source,activeCap,captionBoxW,captionBoxH,shift,W,H,w,h);
            }
            drawTextLayers(W,H,w,h,referenceShift);
        }
        if(inspection&&!sbs&&depthTex!=0){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
            glUseProgram(gray);glUniform1i(grayDepth,1);
            glUniform2f(grayPx,float(dw),float(dh));
            glUniform1f(grayInverse,shift>0.f?1.f/Disparity::Exponent:0.f);
            glUniform1f(grayFpsReal,app.realFps.load());
            glUniform1f(grayFpsInterp,app.interpFps.load());
            glUniform1i(grayInterpOn,app.interpActive.load()?1:0);
            glUniform4f(grayTimings,app.trackFps>0.f?app.trackFps.load():-1.f,signalFps,graphMs,processMs);
            glUniform4f(grayHtp,htpNpu,htpWait,htpRpc,htpVtcm);
            glUniform2f(grayIo,htpP95,float(htpIo));
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glActiveTexture(GL_TEXTURE0);
        glcheck("stereo2d frame");
    }
    void drawTextLayers(int W,int H,int w,int h,float referenceShift){
        // Use a fixed plane for each text layer. A cut or a temporarily
        // missing depth map must not move text between the two eye passes.
        drawSubtitle(W,H,w,h,std::min(.006f,.10f*referenceShift));
        drawDanmaku(W,H,w,h,std::min(.008f,.14f*referenceShift));
    }
    void drawSubtitle(int W,int H,int w,int h,float disparityShift=0.f){
        if(!subtitleTexture||app.captionMode!=2)return;
        const auto version=app.subtitleSerial.load();
        if(version!=lastSubtitle){
            glActiveTexture(GL_TEXTURE0);
            const int rc=ASurfaceTexture_updateTexImage(subtitleTexture.get());
            if(rc==0){
                lastSubtitle=version;
                subtitleRetries=0;
                hasSubtitle=true;
                ASurfaceTexture_getTransformMatrix(subtitleTexture.get(),subtitleTransform);
            }else{
                if(++subtitleRetries>=8){
                    LOGE("subtitle updateTexImage failed rc=%d after %d retries",rc,subtitleRetries);
                    hasSubtitle=false;
                    lastSubtitle=version;
                    subtitleRetries=0;
                }
            }
        }
        if(hasSubtitle)captions.overlay(subtitleInput,subtitleTransform,W,H,w,h,disparityShift);
    }
    void latchDanmaku(){
        if(!danmakuTexture)return;
        const auto version=app.danmakuSerial.load();
        if(version!=lastDanmaku||!hasDanmaku){
            glActiveTexture(GL_TEXTURE0);
            const int rc=ASurfaceTexture_updateTexImage(danmakuTexture.get());
            lastDanmakuRc=rc;
            if(rc==0){
                if(!hasDanmaku)LOGI("DANMAKU first frame serial=%llu",(unsigned long long)version);
                lastDanmaku=version;
                danmakuRetries=0;
                hasDanmaku=true;
                ASurfaceTexture_getTransformMatrix(danmakuTexture.get(),danmakuTransform);
            }else{
                if(++danmakuRetries>=8){
                    LOGE("danmaku updateTexImage failed rc=%d after %d retries",rc,danmakuRetries);
                    hasDanmaku=false;
                    lastDanmaku=version;
                    danmakuRetries=0;
                }
            }
        }
    }
    void drawDanmaku(int W,int H,int w,int h,float disparityShift=0.f){
        if(!danmakuTexture||!app.danmakuEnabled.load())return;
        latchDanmaku();
        if(hasDanmaku)captions.overlay(danmakuInput,danmakuTransform,W,H,w,h,disparityShift);
    }
    struct MidEndpoint {
        pilivr::CanonicalFrameKey id;
        GLuint rgb,depth,flow,preDepth,pointBorder; // Flow from this frame to the other endpoint.
        pilivr::StereoSample stereo;
    };
    void drawMid(Frame& frame,MidEndpoint left,MidEndpoint right,pilivr::MotionStep step,double samplePhase,
                 int W,float aspect,int strength,int baseline,int inspection,int spaceDepth,
                 bool coverFit,int edgeMode,float fadeStrength,pilivr::Pan pan,
                 bool layeredPair,bool ldiPair,Zip* midZip,GLuint bgColor,GLuint bgGeom,
                 std::optional<int64_t> samplePts=std::nullopt){
        // Canonicalize before scoring flow candidates or interpolating optics.
        const auto midpoint=samplePts?pilivr::canonicalizeMidpointTimestamps(left.id,right.id,*samplePts)
                                     :pilivr::canonicalizeMidpointPhase(left.id,right.id,samplePhase);
        pilivr::orientMidpoint(midpoint,left,right,pan,step);
        const float phase=midpoint.phase;
        const auto [convBase,sceneScale]=pilivr::sampleStereo(step,phase,left.stereo,right.stereo);
        const bool predict=step==pilivr::MotionStep::Predict;
        const GLuint A=left.rgb,B=right.rgb,DA=left.depth,DB=right.depth;
        ensureFrame(frame,W);const int H=videoHeight(W);
        const auto pose=prepareProjection(strength,baseline,spaceDepth,sceneScale,convBase,!inspection);
        const auto [shift,safeConv,referenceShift]=pose.optics;
        const int slot=inspection==1?W/2:W;
        const bool useCover=coverFit&&inspection!=1;
        const int effSlot=useCover?W:slot;
        const int w=useCover?W:std::clamp(int(std::lround(H*aspect)),1,slot);
        const int h=useCover?H:std::clamp(int(std::lround(slot/aspect)),1,H);
        const GLuint ids[]={A,B,DA,DB,left.flow,right.flow};
        ensureStereoGuide();
        glUseProgram(intermediate);
        const float bias=1.f-2.f*phase;
        glUniform1f(intermediateBias,bias);
        glUniform2f(intermediateCamera,pan.x,pan.y);
        for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);
            glUniform1i(intermediateSamplers[k],k);}
        GLint aW=0,aH=0,fW=0,fH=0;
        glActiveTexture(GL_TEXTURE0);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&aW);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_HEIGHT,&aH);
        glActiveTexture(GL_TEXTURE4);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&fW);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_HEIGHT,&fH);
        glUniform2f(intermediateInvMovieSize,aW>0?1.f/float(aW):0.f,aH>0?1.f/float(aH):0.f);
        glUniform2f(intermediateInvFlowSize,fW>0?1.f/float(fW):0.f,fH>0?1.f/float(fH):0.f);
        glUniform1i(intermediateEdgeMode,edgeMode);
        glUniform1f(intermediateFadeStrength,fadeStrength);
        const auto crop=filmCrop(useCover,aspect,w,h);
        glUniform4fv(intermediateRect,1,crop.data());
        glUniform1f(intermediateOffset,shift);
        glUniform1f(intermediateConv,safeConv);
        const float hpXClamped=pose.clampedHpX();
        glUniform2f(intermediateHeadParallax,pose.hpRawX,pose.hpRawY);
        const bool cached=stereoGuide && shift>0.f;
        glUniform1i(intermediateGuide,6);
        const bool useLdi=cached && ldiPair && midZip && !inspection && !predict &&
                          cameraProgram && !cameraUnavailable && disparityGpu.hasLdi;
        auto encoding=predict?pilivr::PredictionGuide:useLdi?pilivr::LegacyLdiGuide:pilivr::EncodedGuide;
        const auto drawGuide=[&](){
            glActiveTexture(GL_TEXTURE6);
            glBindTexture(GL_TEXTURE_2D,0); // never sample the render target
            if(!cached)return;
            attach(fbo,stereoGuide);
            glViewport(0,0,960,536);
            if(predict){
                glUseProgram(predictionGuide);
                glUniform1f(predictionBias,bias);
            }
            else glUniform1i(intermediateMid,encoding==pilivr::LegacyLdiGuide?2:4);
            glDrawArrays(GL_TRIANGLES,0,3);
            if(predict)glUseProgram(intermediate);
            glBindTexture(GL_TEXTURE_2D,stereoGuide);
        };
        drawGuide();
        if(useLdi){
            if(bindCameraColor(A)){
                glUseProgram(cameraProgram);
                glUniform1f(cameraPhase,phase);
                glUniform1i(cameraEncoding,encoding);
                glViewport(0,0,rgbW,rgbH);
                glDrawArrays(GL_TRIANGLES,0,3);
                attach(fbo,frame.tex);

                int midCW = midZip->w, midCH = midZip->h;
                computeLdiColorSize(rgbW, rgbH, midZip->w, midZip->h, midCW, midCH);
                midZip->ensureMidLdiTextures(midCW, midCH);
                const GLuint ovTex = overlayMaskBuilder.maskPtrIfActive() ? midZip->overlayMaskTex : 0;
                if(disparityGpu.runMidLdi(left.preDepth, right.preDepth,
                                          DA, DB, A, B, stereoGuide, cameraColor,
                                          midZip->midDepthTex, midZip->midBgTex, midZip->midFgTex, midZip->midRangeTex,
                                          midZip->w, midZip->h, midCW, midCH,
                                          shift, safeConv, hpXClamped * crop[2], phase, ovTex, crop[2])){
                    const LdiDrawOverride ov{midZip->midRangeTex, midZip->midBgTex, midZip->midFgTex,
                                             midZip->w, midZip->h, true};
                    draw2d(frame,cameraColor,midZip->midDepthTex,W,aspect,strength,baseline,0,spaceDepth,0,convBase,sceneScale,
                           nullptr,coverFit,edgeMode,fadeStrength,&captionBox,&pose,&ov);
                    return;
                }
                for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);}
                glActiveTexture(GL_TEXTURE6);glBindTexture(GL_TEXTURE_2D,stereoGuide);
                glActiveTexture(GL_TEXTURE0);
                glUseProgram(intermediate);
                // Interval projection requires the encoded eligibility bit.
                if(layeredPair){
                    encoding=pilivr::EncodedGuide;
                    drawGuide();
                }
            }
        }
        if(cached && layeredPair && !inspection && !predict && cameraProgram && !cameraUnavailable){
            // Resolve both material and colour in camera space. Real and
            // synthetic images then follow exactly the same eye path.
            attach(fbo,frame.tex);
            const GLuint view=projector.resolve(DA,shift,safeConv,DB,stereoGuide,phase,crop[2],A,B,hpXClamped,
                                                left.id.version,right.id.version,left.pointBorder,right.pointBorder);
            if(view && bindCameraColor(A)){
                glUseProgram(cameraProgram);
                glUniform1f(cameraPhase,phase);
                glUniform1i(cameraEncoding,encoding);
                glViewport(0,0,rgbW,rgbH);
                glDrawArrays(GL_TRIANGLES,0,3);
                projector.resolveDonors(cameraColor);
                draw2d(frame,cameraColor,view,W,aspect,strength,baseline,0,spaceDepth,0,convBase,sceneScale,
                       nullptr,coverFit,edgeMode,fadeStrength,&captionBox,&pose,nullptr,projector.reachTexture(),bgColor,bgGeom);
                return;
            }
            glUseProgram(intermediate);
        }
        attach(fbo,frame.tex);
        const bool guided=cached&&guidedMid.id;
        if(guided){
            guidedMid.use(shift,safeConv,crop,aW,aH,pose.hpRawX,pose.hpRawY,edgeMode,fadeStrength);
            glUniform1f(guidedMid.bias,bias);
            glUniform1i(guidedMid.guideEncoding,encoding);
        }else{
            glUniform1i(intermediateMid,cached?3:1);
            glUniform1i(intermediateEncoding,encoding);
        }
        glClearColor(0,0,0,edgeMode==1?0.f:1.f);glClear(GL_COLOR_BUFFER_BIT);
        for(int i=0;i<2;i++){
            const int vx=i*W+(effSlot-w)/2, vy=(H-h)/2;
            glViewport(vx,vy,w,h);
            glUniform1i(guided?guidedMid.eye:intermediateEye,i);
            glUniform2f(guided?guidedMid.origin:intermediateEyeOrigin,float(vx),float(vy));
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        if(!inspection){
            if(captionBox&&captionBoxW>0&&captionBoxH>0){
                captions.protect(B,captionBox,captionBoxW,captionBoxH,shift,W,H,w,h);
            }
        }
        if(inspection){
            const float size=inspection==1?1.f:std::min(.298f*W/w,.342f*H/h);
            const int dw=std::max(1,int(std::lround(w*size))),dh=std::max(1,int(std::lround(h*size)));
            const int dx=inspection==1?slot+(slot-dw)/2:W-dw-W/55,dy=inspection==1?(H-dh)/2:H-dh-H/32;
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,DB);
            glUseProgram(gray);glUniform1i(grayDepth,1);
            glUniform2f(grayPx,float(dw),float(dh));
            glUniform1f(grayInverse,shift>0.f?1.f/Disparity::Exponent:0.f);
            glUniform1f(grayFpsReal,app.realFps.load());
            glUniform1f(grayFpsInterp,app.interpFps.load());
            glUniform1i(grayInterpOn,app.interpActive.load()?1:0);
            glUniform4f(grayTimings,app.trackFps>0.f?app.trackFps.load():-1.f,signalFps,graphMs,processMs);
            glUniform4f(grayHtp,htpNpu,htpWait,htpRpc,htpVtcm);
            glUniform2f(grayIo,htpP95,float(htpIo));
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        if(!inspection)drawTextLayers(W,H,w,h,referenceShift);
        glActiveTexture(GL_TEXTURE0);
        glcheck("interpolated midpoint");
    }
    int reserveFrame(){
        if(app.frames.empty())return -1;
        for(;;){
            if(app.quit)return -1;
            int found=-1;
            GLsync oldFence=nullptr,oldConsumerFence=nullptr;
            {
                std::lock_guard lock(app.frameMutex);
                if(app.quit)return -1;
                const uint64_t p=app.produced.load();
                const uint64_t consumed=app.consumed.load();
                const int activeStream=app.stream.load(),activeEpoch=app.epoch.load();
                for(int i=0;i<int(app.frames.size());i++){
                    int slot=int((p+i)%app.frames.size());
                    const uint64_t id=app.frames[slot].id;
                    if(slot!=app.reading&&(id==0||id<=consumed||app.frames[slot].stream!=activeStream||
                                          app.frames[slot].epoch!=activeEpoch)){
                        oldFence=app.frames[slot].fence;
                        app.frames[slot].fence=nullptr;
                        oldConsumerFence=app.frames[slot].consumerFence;
                        app.frames[slot].consumerFence=nullptr;
                        app.frames[slot].id=0;
                        app.frames[slot].stream=0;
                        if(app.latest==slot)app.latest=-1;
                        found=slot;
                        break;
                    }
                }
            }
            if(found>=0){
                if(oldFence) glDeleteSync(oldFence);
                if(oldConsumerFence){
                    glWaitSync(oldConsumerFence,0,GL_TIMEOUT_IGNORED);
                    glDeleteSync(oldConsumerFence);
                }
                return found;
            }
            std::this_thread::sleep_for(500us);
        }
    }
    bool publish(Frame& frame,int slot,int stream,int mode,int strength,int64_t pts,
                 uint64_t& count,const Clock::time_point& started,int epoch,
                 pilivr::MovieFrame kind=pilivr::MovieFrame::Direct){
        if(app.quit)return false;
        GLsync newFence=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        require(newFence!=nullptr,"Video producer fence creation failed");
        glFlush();
        GLsync oldFence=nullptr;
        bool cancelled=false;
        {
            std::lock_guard lock(app.frameMutex);
            if(app.quit){
                cancelled=true;
            }else{
                oldFence=frame.fence;
                frame.fence=newFence;
                frame.stream=stream;frame.mode=mode;frame.strength=strength;
                frame.epoch=epoch;frame.kind=kind;
                frame.timestamp=pts;frame.id=++count;frame.latchedAt=started;
                app.latest=slot;app.produced=frame.id;
            }
        }
        if(cancelled){glDeleteSync(newFence);return false;}
        if(oldFence)glDeleteSync(oldFence);
        return true;
    }
    bool bindInput(int stream){
        texture.reset();
        if(input)glDeleteTextures(1,&input);
        glActiveTexture(GL_TEXTURE0);
        // attachToGLContext requires a name that has not been bound yet.
        glGenTextures(1,&input);
        auto st=env->CallObjectMethod(app.activity,app.attachVideo,jint(stream),jint(input));
        app.checkJNI(env);
        if(!st)return false; // retired while this worker was rendering
        texture.reset(ASurfaceTexture_fromSurfaceTexture(env,st));
        env->DeleteLocalRef(st);
        require(texture!=nullptr,"ASurfaceTexture");
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,input);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glcheck("movie input");
        return true;
    }
    void run() {
        auto& depthStats=depthStream.stats;
        const auto& anchor=depthStream.anchor;
        int lastStream=-1,lastEpoch=-1,lastStrength=-1,lastMode=-1,lastBaseline=-1,lastSpaceDepth=-1,lastWidth=-1,lastInspect=-1,lastVideoSbs=-1;
        int lastConvBias=0,lastLdiMode=-1,lastPreset=-1;
        bool lastParallax=false;
        bool lastLiveStream=false;
        uint64_t count=0,got=0,serial=0;
        int boundStream=0;
        // Decoder history follows the newest input. The two images being
        // interpolated can be one source interval behind it.
        int64_t timestamp=0,rawTimestamp=0,previousPts=0,sourcePeriod=0,lastOutputPts=-1;
        pilivr::SurfaceClock surfaceClock;
        int clockBridges=0;
        bool latched=false,havePrevious=false,lastInterpolation=false;
        bool havePriorFlow=false;
        float prevConv=.14f,prevScale=0.f;
        int lastCaptionMode=-1;
        bool lastDanmakuEnabled=false;
        int previousIndex=-1;
        auto stats=Clock::now(), fpsWin=Clock::now();
        bool ldiStatsQueued=false;
        int fpsRealCnt=0, fpsOutCnt=0,graphCount=0;
        uint64_t signalBase=0;
        double graphTotal=0,processTotal=0;
        pilivr_qnn::HtpWindow htp;
        auto updatePower=[&](){
            const bool high=app.playing.load()&&app.xrFocused.load()&&app.stream.load()!=0&&
                !app.videoSbs.load()&&app.videoStereoMode.load()==0&&
                (app.strength.load()>0||app.inspection.load()!=0);
            depthStream.depthQueue.power(high);
        };
        auto flushFps=[&](bool interpOn){
            const double fpsElapsed=millis(fpsWin);
            if(fpsElapsed>=1000.0){
                const auto signals=app.signaled.load();
                signalFps=float(1000.*(signals-signalBase)/fpsElapsed);
                signalBase=signals;
                graphMs=graphCount?float(graphTotal/graphCount):-1.f;
                htpNpu=htp.npu.get(); htpWait=htp.wait.get(); htpRpc=htp.rpc.get();
                htpVtcm=htp.vtcm.get(); htpP95=htp.p95(); htpIo=htp.io;
                htp={};
                processMs=fpsRealCnt?float(processTotal/fpsRealCnt):-1.f;
                app.realFps.store(float(1000.0*fpsRealCnt/fpsElapsed));
                app.interpFps.store(float(1000.0*fpsOutCnt/fpsElapsed));
                app.interpActive.store(interpOn);
                fpsRealCnt=fpsOutCnt=graphCount=0;
                graphTotal=processTotal=0;
                fpsWin=Clock::now();
            }
        };
        double inferTotal=0,ncnnTotal=0,motionTotal=0,dispTotal=0,work=0,maxMs=0;
        int frames=0,captures=0,skips=0,pboMiss=0,pboWaits=0;
        auto latch=[&](uint64_t signal,bool reset,bool interpolate){
            const bool single=signal==got+1;
            const auto next=pilivr::nextSurfaceSignal(got,signal,app.orderedSurface.load());
            skips+=next>got?int(next-got-1):0;
            got=next;
            glActiveTexture(GL_TEXTURE0);
            if(ASurfaceTexture_updateTexImage(texture.get())!=0){
                got=signal;
                LOGE("updateTexImage failed transiently; skipping frame");
                return false;
            }
            ASurfaceTexture_getTransformMatrix(texture.get(),transform);
            const int64_t now=ASurfaceTexture_getTimestamp(texture.get());
            if(latched&&!reset&&now>0&&now==rawTimestamp){
                // A provider may coalesce notifications or flush on seek.
                got=signal;
                return false;
            }
            rawTimestamp=timestamp=now;
            const float fps=app.trackFps.load();
            if(interpolate && !app.orderedSurface && !app.isLiveStream && app.normalRate &&
               app.playing && !app.preview && fps>=20.f && fps<=60.f){
                const int64_t arrival=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now().time_since_epoch()).count();
                timestamp=surfaceClock.push(now,arrival,std::llround(1.e9/fps),single);
                if(surfaceClock.bridged)++clockBridges;
            }else surfaceClock={};
            latched=true;
            ++app.latchedFrames;
            return true;
        };
        auto copySource=[&](int index){
            attach(fbo,rgb[index]);
            use(reduce,reduceTransform,reduceMovie);
            glViewport(0,0,rgbW,rgbH);glDrawArrays(GL_TRIANGLES,0,3);
        };
        while(!app.quit){
            updatePower();
            // While a capture is in flight its fence is the only wait point.
            // A fresh SurfaceTexture signal is consumed after that capture.
            if(!pending.valid){
                std::unique_lock lock(app.workMutex);
                const bool woken=app.cv.wait_for(lock,held.index>=0?60ms:100ms,[&]{
                    return app.quit||app.signaled.load()!=got||app.revision.load()!=serial||
                        (!app.playing.load() && latched && depthStream.timeline.sequence && depthStream.depthQueue.available()) ||
                        (danmakuTexture && app.danmakuSerial.load()!=lastDanmaku);
                });
                if(!woken && held.index<0 && !(!app.playing.load() && vodRing.pendingCount()>0)) continue;
            }
            if(app.quit)break;
            // A paused movie or depth preview may never call drawDanmaku. Drain the
            // producer without counting an overlay as a decoded frame or running QNN.
            if(danmakuTexture && app.danmakuSerial.load()!=lastDanmaku)latchDanmaku();
            const auto rev=app.revision.load(), signal=app.signaled.load();
            // A paused/preview frame has no next decoder signal. Re-render
            // once on completion, without posting another job or counting FPS.
            const bool depthRedraw=!pending.valid && signal==got && rev==serial &&
                !app.playing.load() && depthStream.timeline.sequence && depthStream.depthQueue.available() && latched;
            // Drain a final frame on pause, end of stream or a decoder stall.
            if(!pending.valid && held.index>=0 && signal==got && rev==serial &&
               (millis(held.started)>=55.0 || !app.playing.load())){
                pending.clear();
                pending.valid=pending.rgbaReady=pending.drain=true;
                pending.zip=&getZip(lastMode);
                pending.sourceIndex=held.index;
                pending.timestamp=held.pts;
                pending.started=held.started;
            }
            if(!pending.valid && signal==got && rev==serial && !depthRedraw &&
               (app.playing.load()||vodRing.pendingCount()==0))continue;
            bool changed=rev!=serial || depthRedraw;
            bool signalFresh=signal!=got;
            serial=rev;
            int stream=app.stream,mode=app.mode,strength=app.strength,epoch=app.epoch;
            int baseline=app.baseline,spaceDepth=app.spaceDepth,W=app.renderWidth;
            int convBias=app.convBias.load();
            int stereoModeNow=std::clamp(app.videoStereoMode.load(),0,3);
            if(stereoModeNow==0&&app.videoSbs.load())stereoModeNow=1;
            const int inspect=app.inspection;
            const float fps=app.trackFps.load();
            const bool economy=app.ecoMotion.load();
            const bool eligible=pilivr::EcoCadence::eligible(fps,app.isLiveStream,app.normalRate,inspect!=0);
            bool interpolation=app.interpolate&&motionReady&&stereoModeNow==0&&strength>0&&(!economy||eligible);
            const int64_t period=economy&&interpolation?pilivr::EcoCadence::interval(fps):0;
            bool videoSbs=stereoModeNow!=0;
            bool sourceChanged=stream!=lastStream||epoch!=lastEpoch;
            const int captionsNow=app.captionMode.load();
            const int ldiModeNow=app.ldiMode.load();
            const bool isLiveNow=app.isLiveStream.load();
            const int presetNow=app.contentPreset.load();
            const bool parallaxNow=app.headParallax.load();
            const bool reset=sourceChanged||lastInspect!=inspect||captionsNow!=lastCaptionMode||mode!=lastMode||strength!=lastStrength||
                baseline!=lastBaseline||spaceDepth!=lastSpaceDepth||convBias!=lastConvBias||W!=lastWidth||
                interpolation!=lastInterpolation||stereoModeNow!=lastVideoSbs||ldiModeNow!=lastLdiMode||
                isLiveNow!=lastLiveStream||period!=ecoPeriod||presetNow!=lastPreset||parallaxNow!=lastParallax;
            if(interpolation!=lastInterpolation)
                LOGI("INTERPOLATE active=%d requested=%d capability=%d",interpolation?1:0,app.interpolate?1:0,motionReady?1:0);
            if(reset){
                surfaceClock={};
                clockBridges=0;
                ecoPeriod=period;
                ecoCadence={};
                app.ecoActive=ecoPeriod!=0;
                LOGI("ECO requested=%d active=%d periodNs=%lld",economy,ecoPeriod!=0,(long long)ecoPeriod);
            }
            lastInspect=inspect;
            // A theater redraw is not a decoder signal. Keep the existing frame,
            // recurrent state and motion history until the next distinct PTS.
            if(changed && !signalFresh && !reset && app.playing.load() &&
               (held.motion || (vodRing.isActive() && (lastWasVodLdi || vodRing.pendingCount()>0))))
                changed=false;
            // A redraw and a real decoder frame can arrive in the same wakeup.
            // Only a change that invalidates video history should reset the model.
            if(reset) invalidateDepth();
            if(reset){
                htp={};htpIo=0;
                htpNpu=htpWait=htpRpc=htpVtcm=htpP95=-1.f;
                captionBox={};
                overlayMaskBuilder.reset();
                if(sourceChanged||captionsNow!=lastCaptionMode){
                    hasSubtitle=false;
                    subtitleRetries=0;
                    if(sourceChanged)lastSubtitle=app.subtitleResetSerial.load();
                    if(captionsNow!=lastCaptionMode)lastSubtitle=app.subtitleSerial.load();
                }
                if(pending.valid){
                    rgbaReadback.cancel(pending.rgbaToken);
                    motionReadback.cancel(pending.motionToken[0]);
                    motionReadback.cancel(pending.motionToken[1]);
                    pending.clear();
                }
#if PILI_TEST
                diag.reset();
#endif
                auto resetZip=[](std::unique_ptr<Zip>& z){ if(z){ z->history=false; z->ldiReady=false; z->priorLdiReady=false; z->stabilizer.reset(); z->lastTempParams=pilivr::TemporalFrameParams{}; } };
                resetZip(z320); resetZip(z384); resetZip(z512); resetZip(z448); resetZip(z518);
                disparityGpu.resetTemporal();
                vodRing.reset();
                lastWasVodLdi=false;
                if(sourceChanged) vodOomDisabled=false;
                ldiStatsQueued=false;
                app.ldiLookaheadDelayMs=0;
                depthStats={};
                frames=captures=skips=pboMiss=pboWaits=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;stats=Clock::now();
                fpsRealCnt=fpsOutCnt=graphCount=0;fpsWin=Clock::now();
                graphTotal=processTotal=0;signalBase=signal;
                signalFps=graphMs=processMs=-1.f;
                app.realFps=app.interpFps=0.f;
                app.interpActive=false;
                havePrevious=false;previousIndex=-1;sourcePeriod=0;app.outputPeriodNs=0;
                havePriorFlow=false;prevScale=0.f;lastOutputPts=-1;
            }
            if (ensureSourceTextures(app.sourceWidth.load(), app.sourceHeight.load(), W, stereoModeNow)) {
                invalidateDepth();
                if(pending.valid){
                    rgbaReadback.cancel(pending.rgbaToken);
                    motionReadback.cancel(pending.motionToken[0]);
                    motionReadback.cancel(pending.motionToken[1]);
                    pending.clear();
                }
                havePrevious=false; previousIndex=-1;
                havePriorFlow=false;prevScale=0.f;lastOutputPts=-1;
                sourcePeriod = 0; app.outputPeriodNs = 0;
            }
            const bool danmakuNow=app.danmakuEnabled.load();
            if(sourceChanged||danmakuNow!=lastDanmakuEnabled){
                hasDanmaku=false;
                danmakuRetries=0;
                lastDanmaku=0;
            }
            lastCaptionMode=captionsNow;
            lastDanmakuEnabled=danmakuNow;
            lastStream=stream;lastEpoch=epoch;lastMode=mode;lastStrength=strength;
            lastBaseline=baseline;lastSpaceDepth=spaceDepth;lastConvBias=convBias;lastWidth=W;lastInterpolation=interpolation;
            lastVideoSbs=stereoModeNow;lastLdiMode=ldiModeNow;lastLiveStream=isLiveNow;
            lastParallax=parallaxNow;lastPreset=presetNow;
            const bool coverFit=app.coverFit.load();
            const int edgeMode=app.edgeMode.load();
            const float fadeStrength=app.fadeStrength.load();
            if(stream==0){
                got=signal;
                latched=false;
                continue;
            }
            if(stream!=boundStream){
                // A quick handover may skip the stream==0 iteration. Discard
                // old notifications without losing a queued first frame.
                latched=false;
                got=app.inputStart.load();
                signalFresh=signal>got;
                if(!bindInput(stream))continue;
                boundStream=stream;
            }

            if(pending.valid){
                double aiMs=0,ncnnMs=0,motionMs=0,dispHostMs=0; bool cut=false;
                CaptureRenderTarget renderTarget{};
                const float aspect=app.aspect.load();
                const float shift=fovBaseShift(strength,baseline,spaceDepth);
                const GLuint previousDepth=pending.zip?pending.zip->depth:0;
                const GLuint previousPoint=pending.zip?pending.zip->pointBorderTex:0;
                const uint64_t previousDepthVersion=pending.zip?pending.zip->depthVersion:0;
                const auto pollStart=Clock::now();
                if(!pollCapture(aspect,shift,interpolation,lastOutputPts,aiMs,ncnnMs,motionMs,dispHostMs,cut,renderTarget)){
                    if(pending.valid){
                        ++pboWaits;
                        // Some Adreno drivers return TIMEOUT immediately for a
                        // sub-ms fence wait. Avoid spinning until the readback
                        // completes. A full wait already exceeds this budget.
                        if(interpolation)std::this_thread::sleep_until(pollStart+200us);
                    }
                    else ++pboMiss;
                    continue;
                }
                Zip& pzip=*pending.zip;
                const int pi=pending.sourceIndex;
                const int64_t ppts=pending.timestamp;
                const int outputIndex=pending.outputIndex;
                const int64_t videoPts=renderTarget.ptsNs;
                const bool temporal=interpolation&&pending.temporalCandidate&&havePrevious&&
                    previousIndex>=0&&lastOutputPts>=0&&videoPts>lastOutputPts&&
                    (!pending.drain||app.playing.load());
                const bool boundary=pending.sceneBoundary;
                const auto pan=pending.verified.camera;
                auto started=pending.started;
                const auto outputStarted=pending.outputStarted;
#if PILI_TEST
                const double captureMs=pending.captureMs;
#endif
                const bool redrawn=pending.depthRedraw,draining=pending.drain;
                pending.clear();
                if(!redrawn && !draining) ++fpsRealCnt;
                ++captures;inferTotal+=aiMs;ncnnTotal+=ncnnMs;motionTotal+=motionMs;dispTotal+=dispHostMs;
                if(depthStream.anchorFresh && anchor.ok)++app.acceptedDepthFrames;
                if(depthStream.anchorFresh && anchor.ok && anchor.executeMs>=0.){
                    graphTotal+=anchor.executeMs;++graphCount;
                    if(inspect) htp.add(anchor.sample,anchor.executeMs,anchor.sharedIo);
                }
                if(!renderTarget.emitReady){
                    // On entry from a pause or a drained pipeline, protect
                    // the last rendered source before that slot is recycled.
                    if(held.motion && previousIndex>=0)std::swap(motionLeft,rgb[previousIndex]);
                    if(havePrevious&&ppts>previousPts){
                        const int64_t delta=ppts-previousPts;
                        if(delta>=1000000LL&&delta<=200000000LL)
                            sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                        app.outputPeriodNs=ecoPeriod?ecoPeriod:interpolation?sourcePeriod/2:sourcePeriod;
                    }
                    previousIndex=pi;previousPts=ppts;havePrevious=true;
                    continue;
                }
                using Step=pilivr::MotionStep;
                const bool rightDepth=renderTarget.sceneScale>0.f;
                const bool leftIntact=previousDepth&&(!rightDepth||previousDepth!=pzip.depth);
                // Normalization already discounted verified motion. Never
                // override a remaining hard cut with an intervening blend.
                const auto step=pilivr::motionStep(temporal,cut,boundary,inspect!=0,prevScale>0.f,
                    rightDepth,havePriorFlow&&stereoGuide&&leftIntact);
                const bool predict=step==Step::Predict;
                const bool recover=step==Step::FadeIn;
                const bool makeMid=step!=Step::None;
                const bool grid=ecoPeriod&&!redrawn&&app.playing.load();
                pilivr::EcoCadence::Plan plan;
                if(grid){
                    plan=ecoCadence.plan(lastOutputPts,videoPts,ecoPeriod,makeMid);
                    app.outputPeriodNs=ecoPeriod;
                }else if(makeMid){
                    plan.between[0]={(lastOutputPts+videoPts)/2,.5f};
                    plan.count=1;
                }
                // Pre-update trust applies to B only if B registered against
                // history. Both this source and its midpoints use that slot.
                const bool cacheForB=bgCache.valid() && bgCacheFramePts==renderTarget.ptsNs;
                const GLuint bgColor=cacheForB?bgCache.colorTex():0;
                const GLuint bgGeom=cacheForB?bgCache.geomTex():0;
                bool interrupted=false;
                for(int pass=0;pass<plan.count;++pass){
                    const auto sample=plan.between[pass];
                    int slot=reserveFrame();if(slot<0)return;
                    auto& frame=app.frames[slot];
#if PILI_TEST
                    diag.begin("mid",pzip.w);
#endif
                    const GLuint* flow=predict?priorFlow:motionMap;
                    const bool leftOnly=predict||step==Step::FadeOut;
                    const GLuint leftMap=leftOnly?previousDepth:recover?pzip.depth:pzip.priorDepthTex;
                    const GLuint leftPoint=leftOnly?previousPoint:recover?pzip.pointBorderTex:pzip.priorPointBorderTex;
                    const uint64_t leftVersion=leftOnly?previousDepthVersion:
                        recover?pzip.depthVersion:pzip.priorDepthVersion;
                    const GLuint left=outputIndex>=0?motionLeft:rgb[previousIndex];
                    const bool ldiPair = (ldiModeNow != 0 && step == Step::Blend && pzip.ldiReady &&
                        pzip.priorLdiReady && pzip.preDepthTex && pzip.priorPreDepthTex);
                    const MidEndpoint endpointA{{stream,epoch,lastOutputPts,leftVersion},left,leftMap,flow[0],
                        pzip.priorPreDepthTex,leftPoint,{prevConv,prevScale}};
                    const MidEndpoint endpointB{{stream,epoch,videoPts,leftOnly?leftVersion:pzip.depthVersion},
                        predict?left:renderTarget.rgbTex,leftOnly?leftMap:pzip.depth,flow[1],pzip.preDepthTex,
                        leftOnly?leftPoint:pzip.pointBorderTex,
                        {renderTarget.convState,renderTarget.sceneScale}};
                    drawMid(frame,endpointA,endpointB,step,sample.phase,W,aspect,strength,baseline,inspect,spaceDepth,
                        coverFit,edgeMode,fadeStrength,pan,
                        step==Step::Blend && pzip.layered && pzip.priorLayered,
                        ldiPair,&pzip,bgColor,bgGeom,sample.pts);
#if PILI_TEST
                    diag.end();
#endif
                    if(!publish(frame,slot,stream,mode,strength,sample.pts,count,outputStarted,
                                epoch,predict?pilivr::MovieFrame::Predicted:pilivr::MovieFrame::Midpoint))return;
                    frames++;fpsOutCnt++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
                    // Let the XR thread copy the ready midpoint without two
                    // full stereo draws competing on the same GPU. Wake early
                    // on a new decoder frame, seek, pause or mode change.
                    if(!plan.source&&pass+1==plan.count)break;
                    const auto offset=pilivr::sourcePassOffsetNs(videoPts-lastOutputPts,isLiveNow,inspect!=0);
                    const auto deadline=started+std::chrono::nanoseconds(offset);
                    if(offset&&Clock::now()<deadline){
                        std::unique_lock lock(app.workMutex);
                        app.cv.wait_until(lock,deadline,[&]{
                            return app.quit||app.revision.load()!=serial||app.signaled.load()!=got||
                                   !app.playing.load()||!app.xrFocused.load();
                        });
                        if(app.quit)return;
                        if(stream!=app.stream.load()||epoch!=app.epoch.load()){interrupted=true;break;}
                    }
                }
                if(interrupted)continue;
                if(cut&&lastOutputPts>=0&&interpolation)
                    LOGI("INTERPOLATE cut=1 motion=1 boundary=%d predicted=%d recovery=%d adjacent=%d deltaUs=%lld pts=%lld",
                        boundary,predict,recover,temporal,(long long)((videoPts-lastOutputPts)/1000),(long long)videoPts);
#if PILI_TEST
                double slotMs=0.;
#endif
                if(plan.source){
#if PILI_TEST
                    const auto slotStart=Clock::now();
#endif
                    int slot=reserveFrame();if(slot<0)break;
#if PILI_TEST
                    slotMs=millis(slotStart);
                    // Schedule diagnostics before the next capture.
                    if(gpuSurface&&millis(stats)>3000){
                        const auto p=projection(strength,baseline,spaceDepth,renderTarget.sceneScale,
                                                renderTarget.convState,app.headParallax.load() && !inspect);
                        diag.schedule(disparityGpu.bOutLast,pzip.w,pzip.h,p.shift,p.conv);
                    }
#endif
                    auto& frame=app.frames[slot];
#if PILI_TEST
                    diag.begin("stereo",pzip.w);
#endif
                    const bool flat=renderTarget.sceneScale<=0.f;
                    draw2d(frame,renderTarget.rgbTex,flat?0:pzip.depth,W,aspect,strength,baseline,flat?0:inspect,spaceDepth,stereoModeNow,
                           renderTarget.convState,renderTarget.sceneScale,&pzip,coverFit,edgeMode,fadeStrength,&renderTarget.capBox,
                           nullptr,nullptr,0,bgColor,bgGeom);
#if PILI_TEST
                    diag.end();
#endif
                    using Kind=pilivr::MovieFrame;
                    const auto kind=!interpolation||redrawn||(draining&&!makeMid)?Kind::Direct:
                        grid&&makeMid?Kind::GridSource:makeMid?Kind::Source:(cut&&lastOutputPts>=0?Kind::Cut:Kind::Unpaired);
                    if(!publish(frame,slot,stream,mode,strength,renderTarget.ptsNs,count,outputStarted,epoch,kind))break;
                    frames++;
                    if(!redrawn)++fpsOutCnt;
                }
                // The next pair always starts at this decoded RGB even if the
                // output grid only needed an in-between image this time.
                if(outputIndex>=0 && !draining)std::swap(motionLeft,rgb[outputIndex]);
                lastOutputPts=videoPts;
                havePriorFlow=makeMid&&!predict&&priorFlow[0]&&priorFlow[1];
                if(havePriorFlow)std::swap(motionMap,priorFlow);
                prevConv=renderTarget.convState;
                prevScale=renderTarget.sceneScale;
                const double elapsed=millis(started);
                if(plan.source){work+=elapsed;maxMs=std::max(maxMs,elapsed);}
                if(!redrawn)processTotal+=elapsed;
#if PILI_TEST
                const double postMs=postHostMs;
                LOGI("PIPE_TIMING width=%d processMs=%.4f dispHostMs=%.4f captureMs=%.4f postMs=%.4f slotMs=%.4f",
                     pzip.w,elapsed,dispHostMs,captureMs,postMs,slotMs);
#endif
                if(havePrevious&&ppts>previousPts){
                    const int64_t delta=ppts-previousPts;
                    if(delta>=1000000LL&&delta<=200000000LL)
                        sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=ecoPeriod?ecoPeriod:interpolation?std::max<int64_t>(1,sourcePeriod/2):sourcePeriod;
                }
                previousIndex=pi;previousPts=ppts;havePrevious=true;
                if(reset)
                    LOGI("DEPTH rendered=%d view=%d source=%dx%d",strength!=0||inspect,inspect,pzip.w,pzip.h);
                flushFps(interpolation);
                if(millis(stats)>2500 && !ldiStatsQueued && ldiModeNow!=0 && pzip.ldiReady){
                    LdiStats prefetch{};
                    disparityGpu.pollLdiStats(prefetch);
                    ldiStatsQueued=true;
                }
                if(millis(stats)>3000){
                    char ldiLog[160]="";
                    if(ldiModeNow!=0 && pzip.ldiReady){
                        LdiStats lst{};
                        if(disparityGpu.pollLdiStats(lst)){
                            const float pxDen=float(std::max(1,pzip.w*pzip.h));
                            const float occDen=float(std::max<uint32_t>(1u,lst.occPx));
                            std::snprintf(ldiLog,sizeof(ldiLog),
                                " ldi=1 band=%.1f%% tiles=%u/%u l1a=%.1f%% l1b=%.1f%% l2=%.1f%% fb=%.1f%% aff=%u",
                                100.f*float(lst.activeBandPx)/pxDen,
                                lst.activeTiles,lst.totalTiles,
                                100.f*float(lst.l1aHits)/occDen,
                                100.f*float(lst.l1bHits)/occDen,
                                100.f*float(lst.l2Hits)/occDen,
                                100.f*float(lst.conflictFallbackPx)/pxDen,
                                lst.bgAffineTier);
                        }
                    }
                    ldiStatsQueued=false;
                    const double rate=1000.0/millis(stats);
                    LOGI("VIDEO stream=%d mode=%d level=%d frames=%d inferred=%d skipped=%d fps=%.2f avg=%.2f max=%.2f infer=%.2f ncnn=%.2f mot=%.2f dispHostMs=%.2f pts=%lld inputPts=%lld leadUs=%d eye=%dx%d pbo=async misses=%d scale=%.2f waits=%d prefetched=0 trackFps=%.3f signalFps=%.2f graphMs=%.2f asyncDepth=1 acceptedDepthFps=%.2f exact=%d submitted=%d replaced=%d dropped=%d failed=%d reused=%d expired=%d flat=%d warped=%d maxAgeMs=%.1f dm=%d/%d/%llu/%llu/%d/%d/%d%s",
                        stream,mode,strength,frames,depthStats.received,skips,rate*frames,work/std::max(1,frames),maxMs,
                        inferTotal/captures,ncnnTotal/std::max(1,depthStats.received),motionTotal/captures,dispTotal/captures,
                        (long long)videoPts,(long long)ppts,app.motionLeadUs.load(),W,videoHeight(W),pboMiss,pzip.framing.scale,pboWaits,app.trackFps.load(),signalFps,graphMs,
                        rate*depthStats.received,depthStats.exact,depthStats.submitted,depthStats.replaced,depthStats.dropped,depthStats.failed,depthStats.reused,
                        depthStats.expired,depthStats.flat,depthStats.warped,depthStats.maxAgeMs,
                        danmakuTexture!=nullptr?1:0,app.danmakuEnabled.load()?1:0,(unsigned long long)app.danmakuSerial.load(),(unsigned long long)lastDanmaku,hasDanmaku?1:0,inspect,lastDanmakuRc,ldiLog);
                    if(clockBridges){
                        LOGI("INTERPOLATE clockBridges=%d",clockBridges);
                        clockBridges=0;
                    }
                    stats=Clock::now();frames=captures=skips=pboMiss=pboWaits=0;depthStats={};
                    inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;
                }
            }

            // Pause / EOF drain: flush buffered VOD lookahead slots only when playback actually stops
            // (!app.playing covers Pause, Menu, and LibVLC EndReached without false-flushing on network stalls).
            const bool shouldFlushVod=!pending.valid && vodRing.pendingCount()>0 && !signalFresh && !videoSbs &&
                strength>0 && ldiModeNow!=0 && !isLiveNow && !interpolation && !app.playing.load() &&
                disparityGpu.init() && disparityGpu.hasLdi;
            if(shouldFlushVod){
                Zip& fzip=getZip(mode);
                int fCW=fzip.w, fCH=fzip.h;
                computeLdiColorSize(rgbW,rgbH,fzip.w,fzip.h,fCW,fCH);
                fzip.ensureLdiTextures(fCW,fCH);
                const float fAspect=app.aspect.load();
                const float fShift=fovBaseShift(strength,baseline,spaceDepth);
                while(vodRing.pendingCount()>0 && !app.quit &&
                      app.signaled.load()==got && app.revision.load()==serial){
                    const auto dec=vodRing.flushNext();
                    if(!dec.emitReady || dec.renderSlot<0) break;
                    const auto& rs=vodRing.slot(dec.renderSlot);
                    LdiLookaheadInputs la{};
                    la.count=dec.futureCount;
                    la.requireFlow=motionReady;
                    for(int j=0;j<dec.futureCount;++j){
                        const auto& fs=vodRing.slot(dec.futureSlots[j]);
                        la.guideTex[j]=fs.halfRgbTex ? fs.halfRgbTex : fs.smallTex;
                        la.preDepthTex[j]=fs.preDepthTex;
                        la.fwdFlowTex[j]=fs.hasFlow ? fs.fwdFlowTex : 0;
                        la.revFlowTex[j]=fs.hasFlow ? fs.revFlowTex : 0;
                        la.overlayMaskTex[j]=fs.hasOverlayMask ? fs.overlayMaskTex : 0;
                    }
                    const float rShift=sceneShift(fShift,rs.sceneScale,app.headParallax.load() && !inspect);
                    const bool rGpuTemp=rShift>0.f && disparityGpu.hasImgStore && vodTempParams[dec.renderSlot].enabled;
                    if(!rGpuTemp || rs.sceneCut) disparityGpu.resetTemporal();
                    const bool rsFlowOk=rs.hasFlow && !rs.sceneCut;
                    const bool flatSlot=rShift<=0.f;
                    if(!flatSlot)fzip.depthWritten();
                    const bool okFlush=flatSlot || disparityGpu.run(
                        rs.smoothDepth.data(),rs.smallTex,fzip.depth,rs.w,rs.h,rShift,fAspect,
                        rGpuTemp ? &vodTempParams[dec.renderSlot] : nullptr,
                        rsFlowOk ? rs.fwdFlowTex : 0, rsFlowOk ? rs.revFlowTex : 0,
                        true,vodPresets[dec.renderSlot],true,rs.hasOverlayMask ? rs.overlayMaskTex : 0,
                        fzip.ldiBgTex,fzip.ldiFgTex,&la,
                        rs.halfRgbTex ? rs.halfRgbTex : rs.rgbTex, fzip.ldiColorW, fzip.ldiColorH,
                        rs.hasAnchorFlow?rs.anchorFwd:0, rs.hasAnchorFlow?rs.anchorRev:0,0,fzip.pointBorderTex);
                    fzip.ldiReady=!flatSlot && okFlush && disparityGpu.lastRunHadLdi;
                    if(!vodRing.finishRender(dec.renderSlot,okFlush)){
                        lastWasVodLdi=false;
                        disparityGpu.resetTemporal();
                        break;
                    }
                    int fSlot=reserveFrame();
                    if(fSlot<0) break;
                    auto& frame=app.frames[fSlot];
                    const CaptionBox slotCap{rs.capL,rs.capT,rs.capR,rs.capB};
                    draw2d(frame,rs.rgbTex,flatSlot?0:fzip.depth,W,fAspect,strength,baseline,flatSlot?0:inspect,spaceDepth,
                           stereoModeNow,rs.convState,rs.sceneScale,&fzip,coverFit,edgeMode,fadeStrength,&slotCap);
                    if(!publish(frame,fSlot,stream,mode,strength,rs.ptsNs,count,Clock::now(),epoch)) break;
                    frames++; fpsOutCnt++;
                }
                app.ldiLookaheadDelayMs=vodRing.activeDelayMs();
                continue;
            }

            if(!latched&&!signalFresh&&!changed)continue;
            bool fresh=false;
            if(signalFresh||changed){
                if(signalFresh){
                    fresh=latch(signal,reset,interpolation);
                }else if(changed&&latched&&!sourceChanged){
                    fresh=true;
                }
            }
            if(!fresh)continue;
            bool preview=signalFresh&&app.preview.exchange(false);
            if(!app.playing&&!changed&&!preview)continue;
            if(!latched)continue;

            const auto started=Clock::now();
            const int cur=previousIndex<0?0:(previousIndex+1)&1;
            if(videoSbs || strength>0 || inspect!=0)copySource(cur);
            if(videoSbs || (strength==0 && inspect==0)){
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                if(videoSbs)draw2d(frame,rgb[cur],0,W,app.aspect.load(),0,baseline,inspect,spaceDepth,stereoModeNow,
                    0.06f,1.f,nullptr,coverFit,edgeMode,fadeStrength);
                else drawFlat(frame,W,app.aspect.load(),coverFit,edgeMode,fadeStrength);
                if(!publish(frame,slot,stream,mode,0,timestamp,count,started,epoch))break;
                frames++;++fpsRealCnt;++fpsOutCnt;flushFps(false);
                if(havePrevious&&timestamp>previousPts){
                    const int64_t delta=timestamp-previousPts;
                    if(delta>=1000000LL&&delta<=200000000LL)
                        sourcePeriod=sourcePeriod?std::llround(.8*double(sourcePeriod)+.2*double(delta)):delta;
                    app.outputPeriodNs=sourcePeriod;
                }
                previousIndex=cur;previousPts=timestamp;havePrevious=true;
                continue;
            }
            Zip& zip=getZip(mode);
            // Independent from frame interpolation. The new depth path keeps
            // both flow maps on GPU and never queues motion PBO readbacks.
            bool reproject=false;
#ifdef PILI_DA2_E8
            reproject=!interpolation && motionReady && strength>0 && disparityGpu.init();
#endif
            const bool ldiFlow = ldiModeNow != 0 && !interpolation && !videoSbs && motionReady && strength > 0 &&
                disparityGpu.init() && disparityGpu.hasLdi;
            const bool vodRingMode = ldiModeNow != 0 && !isLiveNow && !interpolation && !videoSbs && strength > 0 &&
                disparityGpu.init() && disparityGpu.hasLdi;
            const bool needFlow = interpolation || reproject || ldiFlow;
            const int64_t delta=timestamp-previousPts;
            bool pair=needFlow && havePrevious && delta>0;
            bool pairGap=false;
            if(needFlow){
                // Always seed the next pair even when this pair has a PTS gap.
#if PILI_TEST
                diag.begin(pair?"flow":"luma",zip.w);
#endif
                copyLuma(rgb[cur],lum[cur],interpolation);
                if(havePrevious && (delta<=0 || delta>200000000LL ||
                                    (sourcePeriod>0 && delta>sourcePeriod*3/2))){
                    pair=false;
                    // A same-PTS redraw has no pair but is not a new shot.
                    // Carry a real gap with its capture, even if staging changes.
                    pairGap=delta!=0;
                    if(held.index<0){
                        zip.history=false;
                        zip.stabilizer.reset();
                        overlayMaskBuilder.reset();
                        if(!vodRingMode) disparityGpu.resetTemporal();
                    }
                }
                if(pair){
                    while(glGetError()!=GL_NO_ERROR){}
                    estimate(lum[previousIndex],lum[cur],motionMap[0]);
                    estimate(lum[cur],lum[previousIndex],motionMap[1]);
                    const GLenum flowErr=glGetError();
                    if(flowErr!=GL_NO_ERROR){
                        LOGE("glTexEstimateMotionQCOM failed (0x%x); disabling motion estimation",(unsigned)flowErr);
                        motionReady=false;
                        app.interpolationAvailable=false;
                        interpolation=false;reproject=false;pair=false;
                        zip.history=false;zip.stabilizer.reset();overlayMaskBuilder.reset();
                        disparityGpu.resetTemporal();
                    }
                }
#if PILI_TEST
                diag.end();
#endif
            }
            const int prevIndexBeforeQueue=previousIndex;
            const bool havePreviousBeforeQueue=havePrevious;
            if(!queueCapture(zip,cur,timestamp,started,interpolation&&pair,preview)){
                previousIndex=prevIndexBeforeQueue;
                havePrevious=havePreviousBeforeQueue;
                ++pboMiss;
                continue;
            }
            pending.pairGap=pairGap;
            pending.reproject=(reproject||ldiFlow||interpolation)&&pair;
            pending.flowFromPts=pending.reproject?previousPts:-1;
            pending.depthRedraw=depthRedraw;
#if PILI_TEST
            if(changed&&!app.playing){
                LOGI("PAUSED_SAMPLE queued mode=%d level=%d pts=%lld",mode,strength,(long long)timestamp);
            }
#endif
        }
    }
};
