#pragma once
#include "common.h"
#include "qnn_depth.h"
#include "caption_gl.h"
#include "temporal_depth.h"
#include "disparity.h"
#include "disparity_gpu.h"
#if PILI_TEST
#include "video_diagnostics.h"
#endif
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
    enum class PollState { Pending, Ready, Failed };
    void ensure(size_t bytes){
        if(capacity>=bytes)return;
        for(auto& f:fence){
            if(f){glDeleteSync(f);f=nullptr;}
        }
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

struct Zip {
    int w,h,n;
    ncnn::Net net;
    std::unique_ptr<pilivr_qnn::QnnDepth> qnn;
    std::vector<float> qnnOut;
    bool usingQnn=false;
    bool isDa2=false;
    pilivr::TemporalDepthStabilizer stabilizer;
    pilivr::TemporalFrameParams lastTempParams{};
    GLuint small=0,depth=0,priorDepthTex=0;
    std::vector<uint8_t> rgba;
    std::vector<float> smooth,lastLuma,previousDepth,previousLuma,motFwdF,motRevF;
    bool history=false;
    float loState=0.f,hiState=0.f,convState=0.080f,sceneScale=1.f;
    float activeRect[4]={0.f,0.f,1.f,1.f};
    Zip(AAssetManager* assets,int width,int height,ncnn::PipelineCache* cache):w(width),h(height),n(w*h),
        rgba(n*4),smooth(n,.5f),lastLuma(n) {
        auto t=Clock::now();
#ifdef PILI_DA2_VARIANT
        require((w==448 && h==252) || (w==518 && h==294), "Unsupported Stage A resolution");
        const std::string graph="da2_"+std::to_string(w)+"_" PILI_DA2_VARIANT;
        qnn=std::make_unique<pilivr_qnn::QnnDepth>(
            assets,w,h,"qnn/"+graph+"_htp_v69.bin",graph,false,true);
        require(qnn->ok(),"Invalid DA2 context "+graph);
        qnnOut.resize(n);
        usingQnn=isDa2=true;
#else
        if(w==644 || w==518 || w==322){
            const std::string suffix=(w==322)?"_w8a8":"_w8a8_v2";
            const std::string qAsset="qnn/da2_"+std::to_string(w)+suffix+"_htp_v69.bin";
            const std::string qGraph="da2_"+std::to_string(w)+suffix;
            auto cand=std::make_unique<pilivr_qnn::QnnDepth>(assets,w,h,qAsset,qGraph,true);
            if(cand->ok()){
                qnn=std::move(cand);
                qnnOut.resize(n);
                usingQnn=true;
                isDa2=true;
            }
        }
        if(!usingQnn && (w==384 || w==512 || w==640 || w==768)){
            const std::string qAsset="qnn/zip"+std::to_string(w)+"_w8a16_v2_htp_v69.bin";
            const std::string qGraph="zip"+std::to_string(w)+"_w8a16_v2";
            auto cand=std::make_unique<pilivr_qnn::QnnDepth>(assets,w,h,qAsset,qGraph,false);
            if(cand->ok()){
                qnn=std::move(cand);
                qnnOut.resize(n);
                usingQnn=true;
            }
        }
#endif
#ifdef PILI_DA2_E7
        const auto temporalConfig = pilivr::TemporalDepthConfig::forDa2E7();
        LOGI("DA2 E7 temporal preset, E6 graph %dx%d", w, h);
#else
        const auto temporalConfig = isDa2 ? pilivr::TemporalDepthConfig::forViTW8A8()
                                          : pilivr::TemporalDepthConfig::forZipW8A16();
#endif
        stabilizer = pilivr::TemporalDepthStabilizer(w, h, temporalConfig);
        if(!usingQnn){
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
        }
        small=makeTexture(w,h);
        depth=makeTexture(w,h,GL_R16F);
        infer();
        history=false;loState=hiState=0.f;sceneScale=1.f;stabilizer.reset();
        LOGI("ZipDepth %dx%d %s ready %.0f ms",w,h,usingQnn?"QNN-HTP-V69":"Vulkan",millis(t));
    }
    ~Zip(){glDeleteTextures(1,&small);glDeleteTextures(1,&depth);glDeleteTextures(1,&priorDepthTex);}
    void retainMotionPrior(){
        // Normal stabilization owns its history. A valid midpoint also needs
        // the previous maps while normalization overwrites both current maps.
        previousDepth.resize(n);
        previousLuma.resize(n);
        previousDepth.swap(smooth);
        previousLuma.swap(lastLuma);
    }
    void rotateDepthTexture(){
        // Only a midpoint consumes two surfaces. The first frame and cuts
        // seed depth directly, with no second texture until the first pair.
        if(!priorDepthTex)priorDepthTex=makeTexture(w,h,GL_R16F);
        std::swap(depth,priorDepthTex);
    }
    static float luma709(const uint8_t* p){
        return (0.2126f*p[0]+0.7152f*p[1]+0.0722f*p[2])*(1.f/255.f);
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
    bool infer(bool useMotionPrior=false,bool externalCut=false,bool skipCpuTemporal=false) {
        ncnn::Mat output;
        const float* raw=nullptr;
        if(usingQnn){
            if(!qnn->infer(rgba.data(),qnnOut.data())){
                LOGE("QNN HTP inference failed transiently; falling back to flat depth");
                flat();
                return true;
            }
            raw=qnnOut.data();
        } else {
            auto input=ncnn::Mat::from_pixels(rgba.data(),ncnn::Mat::PIXEL_RGBA2RGB,w,h);
            const float units[]={1.f/255,1.f/255,1.f/255};
            input.substract_mean_normalize(nullptr,units);
            auto ex=net.create_extractor();
            require(!ex.input("in0",input)&&!ex.extract("out0",output),"ZipDepth inference failed");
            require(output.w==w&&output.h==h&&output.c==1&&output.elemsize==4&&output.elempack==1,"bad ZipDepth size");
            raw=static_cast<const float*>(output.data);
        }
        for(int i=0;i<n;i++){
            if(!std::isfinite(raw[i])) { flat();return true; }
        }
        // Detect and exclude cinemascope letterbox / 4:3 pillarbox black bars from
        // percentile normalization and scene-cut statistics so black bars never crush
        // dark-scene dynamic range or trigger depth breathing.
        const ActiveFrameRect active=detectActiveFrameRGBA(rgba.data(),w,h);
        activeRect[0]=float(active.x0)/float(w);
        activeRect[1]=float(active.y0)/float(h);
        activeRect[2]=float(active.x1)/float(w);
        activeRect[3]=float(active.y1)/float(h);
        const int activeN=active.width()*active.height();
        float lo=raw[active.y0*w+active.x0],hi=lo;
        int lumMin=255,lumMax=0,changed=0,sampled=0;
        for(int y=active.y0;y<active.y1;y++){
            const int row=y*w;
            for(int x=active.x0;x<active.x1;x++){
                const int i=row+x;
                lo=std::min(raw[i],lo);hi=std::max(raw[i],hi);
                if(!(i&15)){
                    const float ly=luma709(&rgba[i*4]);
                    const int yi=int(ly*255.f);
                    lumMin=std::min(lumMin,yi);lumMax=std::max(lumMax,yi);
                    changed+=(std::abs(ly-lastLuma[i])>.14f);
                    ++sampled;
                }
            }
        }
        // Uniform title cards, fade to black and other low-signal frames stay on the screen.
        if(hi-lo<1.e-6f || lumMax-lumMin<6){flat();return true;}
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for(int y=active.y0;y<active.y1;y++){
            const int row=y*w;
            for(int x=active.x0;x<active.x1;x++){
                counts[std::clamp(int((raw[row+x]-lo)*scale),0,511)]++;
            }
        }
        auto pctBin=[&](int p)->int{
            int acc=0,target=activeN*p/100;
            for(int k=0;k<512;k++){
                acc+=counts[k];
                if(acc>=target) return k;
            }
            return 511;
        };
        // Use stable p3..p97 on the active movie frame to avoid 1% outlier depth breathing
        // while keeping full front-to-back dynamic range.
        const int bLo=pctBin(3),b10=pctBin(10),b25=pctBin(25),b45=pctBin(45),b75=pctBin(75),b90=pctBin(90),bHi=pctBin(97);
        // Combined luminance + external motion scene-cut detection (catches dark/fast cuts).
        const bool lumCut=history && sampled>0 && (changed*10>sampled*3);
        const bool sceneCut=externalCut || lumCut;
        const float loTarget=lo+bLo/scale,hiTarget=lo+bHi/scale;
        if(history && !sceneCut){
            loState=.90f*loState+.10f*loTarget;
            hiState=.90f*hiState+.10f*hiTarget;
        }else{
            loState=loTarget;hiState=hiTarget;
        }
        const float start=loState,inv=(hiState-loState>1.e-5f)?1.f/(hiState-loState):scale/std::max(1,bHi-bLo);
        // Blend IQR (p75-p25) and IDR (p90-p10) so small subjects on flat backgrounds
        // keep full 3D pop instead of being crushed flat.
        const float iqrNorm=std::clamp(((b75-b25)/scale)*inv,0.f,1.f);
        const float idrNorm=std::clamp(((b90-b10)/scale)*inv,0.f,1.f);
        const float rangeNorm=0.5f*iqrNorm+0.5f*idrNorm;
        const float scaleTarget=std::clamp(0.88f+0.26f*rangeNorm,0.90f,1.12f);
        sceneScale=(history && !sceneCut)?(.92f*sceneScale+.08f*scaleTarget):scaleTarget;
        // Anchor convergence plane around p45 midground with slew-rate limit & deadband
        // so vergence stays rock-steady on dark/static scenes while snapping on scene cuts.
        const float norm45=std::clamp(((lo+b45/scale)-start)*inv,0.f,1.f);
        const float convTarget=std::clamp((Disparity::remap(norm45)-.5f)*.72f,0.080f,0.22f);
        convState=stepConvergence(convState,convTarget,history,sceneCut);
        if(history && useMotionPrior && !sceneCut)retainMotionPrior();
        const bool hasBars=active.hasLetterbox||active.hasPillarbox;
        // When motion-compensated blending runs next, skip unaligned per-pixel blending
        // so moving foreground edges are not double-blended or smeared.
        for(int y=0;y<h;y++){
            const int row=y*w;
            const int cy=hasBars?std::clamp(y,active.y0,active.y1-1):y;
            const int cRow=cy*w;
            for(int x=0;x<w;x++){
                const int i=row+x;
                const int cx=hasBars?std::clamp(x,active.x0,active.x1-1):x;
                smooth[i]=std::clamp((raw[cRow+cx]-start)*inv,0.f,1.f);
                lastLuma[i]=luma709(&rgba[i*4]);
            }
        }
        bool finalCut=sceneCut;
        if(!useMotionPrior){
            if(skipCpuTemporal){
                lastTempParams=stabilizer.estimateParamsRGBA(smooth.data(),rgba.data(),sceneCut);
                finalCut=lastTempParams.sceneCut;
            }else{
                lastTempParams=pilivr::TemporalFrameParams{};
                const auto tst=stabilizer.processRGBA(smooth.data(),rgba.data(),sceneCut);
                finalCut=tst.sceneCut;
            }
        }else{
            lastTempParams=pilivr::TemporalFrameParams{};
        }
        history=true;
        return finalCut;
    }
    void flat(){std::fill(smooth.begin(),smooth.end(),.5f);history=false;loState=hiState=0.f;convState=0.080f;sceneScale=1.f;activeRect[0]=0.f;activeRect[1]=0.f;activeRect[2]=1.f;activeRect[3]=1.f;stabilizer.reset();lastTempParams=pilivr::TemporalFrameParams{};}
};

struct Movie {
    App& app;
    JNIEnv* env;
    GLuint input=0,fbo=0;
    GLuint reduce=0,reduce2d=0,luma=0,stereo=0,stereo2d=0,intermediate=0,photoTexture=0;
    GLuint gray=0;
    GLuint rgb[2]{},lum[2]{},motionMap[2]{};
    int photoW=0,photoH=0;
    uint64_t photoUploaded=0;
    int64_t photoTimestamp=0;
    GLint reduceTransform=-1,reduceMovie=-1,reduce2dSrc=-1,lumaSrc=-1;
    GLint stereoTransform=-1,stereoMovie=-1,stereoDepth=-1,stereoOffset=-1;
    GLint stereo2dMovie=-1,stereo2dDepth=-1,stereo2dOffset=-1,stereo2dConv=-1,stereo2dSbs=-1,stereo2dEye=-1,stereo2dRect=-1,stereo2dActive=-1,stereo2dEyeOrigin=-1;
    GLint intermediateMid=-1,intermediateOffset=-1,intermediateConv=-1,intermediateEye=-1,intermediateActive=-1,intermediateEyeOrigin=-1;
    std::array<GLint,6> intermediateSamplers{};
    GLint grayDepth=-1,grayPx=-1,grayInverse=-1,grayFpsReal=-1,grayFpsInterp=-1,grayInterpOn=-1;
    using MotionEstimate=void(*)(GLuint,GLuint,GLuint);
    MotionEstimate estimate=nullptr;
    bool motionReady=false;
    Disparity disparity;
    DisparityGpu disparityGpu;
#if PILI_TEST
    VideoDiagnostics diag;
    bool gpuSurface=false;
#endif
    CaptionFilter captionFilter;
    CaptionLayers captions;
    CaptionBox captionBox;
    ASurfaceTexture* subtitleTexture=nullptr;
    GLuint subtitleInput=0;
    uint64_t lastSubtitle=0;
    int subtitleRetries=0;
    bool hasSubtitle=false;
    float subtitleTransform[16]{};
    ASurfaceTexture* texture=nullptr;
    float transform[16]{};
    std::unique_ptr<ncnn::PipelineCache> pipelines;
    std::unique_ptr<Zip> z322,z448,z518,z644;
    PixelReadback rgbaReadback,motionReadback;
    struct PendingCapture {
        bool valid=false, rgbaReady=false, motionReady=false;
        bool motionTokenReady[2]{false,false};
        Zip* zip=nullptr;
        int sourceIndex=-1;
        int64_t timestamp=0;
        Clock::time_point started{};
        int rgbaToken=-1, motionToken[2]{-1,-1};
        bool temporalCandidate=false, reproject=false;
        std::vector<uint16_t> motionForward, motionReverse;
        PendingCapture():motionForward(120*67*4),motionReverse(120*67*4){}
        void clear(){
            valid=false; rgbaReady=false; motionReady=false; zip=nullptr;
            sourceIndex=-1; timestamp=0; rgbaToken=-1;
            motionToken[0]=motionToken[1]=-1; motionTokenReady[0]=motionTokenReady[1]=false;
            temporalCandidate=false; reproject=false;
        }
    } pending;

    // Lazy model loader: loads the active tier immediately and defers unused tiers
    // until selected, reducing startup latency and Vulkan memory footprint.
    Zip& getZip(int mode){
        auto saveCache=[&](){
            std::string temp=app.cachePath+".new";
            if(pipelines->save_cache(temp.c_str())==0) rename(temp.c_str(),app.cachePath.c_str());
        };
        if(mode==448){
            if(!z448){ z448=std::make_unique<Zip>(app.assets,448,252,pipelines.get()); saveCache(); }
            return *z448;
        }
        if(mode==644){
            if(!z644){ z644=std::make_unique<Zip>(app.assets,644,364,pipelines.get()); saveCache(); }
            return *z644;
        }
        if(mode==322){
            if(!z322){ z322=std::make_unique<Zip>(app.assets,322,182,pipelines.get()); saveCache(); }
            return *z322;
        }
        if(!z518){ z518=std::make_unique<Zip>(app.assets,518,294,pipelines.get()); saveCache(); }
        return *z518;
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
uniform highp vec2 px;
uniform highp float invGamma;
uniform highp float fpsReal;
uniform highp float fpsInterp;
uniform int interpOn;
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
    return 0;
}

float drawFpsBadge(highp vec2 fragPx){
    highp float cell=clamp(floor(min(px.x,px.y)/145.0),1.0,4.0);
    // Max 13 chars: "24.0/48.0 FPS" or "24.0/OFF  FPS"
    int nChars=13;
    highp float padX=cell*4.0, padY=cell*3.0;
    highp float bw=float(nChars)*cell*6.0-cell+padX*2.0;
    highp float bh=cell*7.0+padY*2.0;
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
    if(tx<0.0||ty<0.0||tx>=float(nChars)*cell*6.0-cell||ty>=cell*7.0) return 0.0;
    int ci=clamp(int(floor(tx/(cell*6.0))),0,nChars-1);
    highp float lx=tx-float(ci)*cell*6.0;
    if(lx>=cell*5.0) return 0.0;
    int col=clamp(int(floor(lx/cell)),0,4);
    int row=clamp(int(floor(ty/cell)),0,6);
    int bits=glyphRow(chars[ci],row);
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
uniform vec4 sourceRect,activeRect;
uniform vec2 eyeOrigin;
in vec2 uv;out vec4 color;

// BT.709-weighted color distance squared for chroma-aware joint-bilateral alignment.
float colorDist2(vec3 a,vec3 b){
    vec3 d=a-b;
    return dot(d*d,vec3(0.2126,0.7152,0.0722))*3.0;
}

// Comfortable C1-continuous nonlinear disparity compression (matches disparity.h).
float comfortableDisp(float rawOffset,float absOff){
    const float kFarKnee=0.12;
    const float kFarHeadroom=0.12;
    const float kNearKnee=0.22;
    float t=clamp((absOff-0.025)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.20-0.06*s;
    if(rawOffset<-kFarKnee){
        float excess=-rawOffset-kFarKnee;
        return -kFarKnee-kFarHeadroom*excess/(kFarHeadroom+excess);
    }
    if(rawOffset<=kNearKnee) return rawOffset;
    float excess=rawOffset-kNearKnee;
    return kNearKnee+nearHeadroom*excess/(nearHeadroom+excess);
}

// 5-tap cross (H+V) joint-bilateral depth alignment to 1080p RGB edges.
// Returns vec2(alignedDepth, horizRgbEdgeConf) so sharp vertical silhouettes snap
// horizontally without bloating flat/dark areas (zero extra texture taps).
vec2 sharpDepth(vec2 q,vec2 dTex){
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
    float dAvg=(d0+wL*dL+wR*dR+wU*dU+wD*dD)/(1.+wL+wR+wU+wD);
    return vec2(dAvg,abs(wL-wR));
}

// Ringing-free noise-gated RCAS (FSR 1 inspired) adaptive sharpening.
// Zero extra texture taps; suppresses film-grain/dark-scene noise amplification.
vec3 sampleAdaptive(vec2 q){
    vec2 px=1.0/vec2(textureSize(movie,0));
    vec3 c=texture(movie,q).rgb;
    vec3 l=texture(movie,clamp(q-vec2(px.x,0.),0.,1.)).rgb;
    vec3 r=texture(movie,clamp(q+vec2(px.x,0.),0.,1.)).rgb;
    vec3 t=texture(movie,clamp(q-vec2(0.,px.y),0.,1.)).rgb;
    vec3 b=texture(movie,clamp(q+vec2(0.,px.y),0.,1.)).rgb;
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

// Interleaved Gradient Noise (1/255 amplitude) eliminates 8-bit sky/dark-wall banding.
float ignDither(vec2 fragPos){
    return (fract(52.9829189*fract(dot(fragPos,vec2(0.06711056,0.00583715))))-0.5)*(1.0/255.0);
}

void main(){
    float y=1.-uv.y;
    if(sbs!=0){
        float baseX=eye==0?0.:.5;
        float halfPx=0.5/float(max(1,textureSize(movie,0).x));
        float minX=sourceRect.x+baseX*sourceRect.z+halfPx;
        float maxX=sourceRect.x+(baseX+.5)*sourceRect.z-halfPx;
        vec2 p=vec2(clamp(sourceRect.x+(baseX+uv.x*.5)*sourceRect.z,minX,maxX),
                    sourceRect.y+y*sourceRect.w);
        color=vec4(texture(movie,p).rgb,1.);return;
    }
    if(offset==0.){color=vec4(texture(movie,vec2(uv.x,y)).rgb,1.);return;}
    float s=eye==0?-offset:offset;
    vec2 dTex=min(1.0/vec2(textureSize(depthMap,0)),2.0/vec2(textureSize(movie,0)));
    float effOff=s;
    float absOff=abs(effOff);
    float x=uv.x;
    float d=0.5;
    for(int it=0;it<4;it++){
        d=texture(depthMap,vec2(clamp(x,0.,1.),y)).r;
        x=uv.x+effOff*comfortableDisp(d-.5-convBase,absOff);
    }
    // Order-independent smooth foreground-priority epipolar refinement:
    // compare strictly against immutable base d so L/R eyes stay symmetric
    // and silhouettes never snap or shimmer from binary thresholds.
    float sumX=0.0, sumD=0.0, sumW=0.0, maxW=0.0;
    float win=absOff*0.60;
    float errThresh=max(absOff*0.22,dTex.x*1.2);
    for(int j=-2;j<=2;j++){
        if(j==0) continue;
        float xsRaw=x+float(j)*0.5*win;
        if(xsRaw<0.0||xsRaw>1.0) continue;
        float ds=texture(depthMap,vec2(xsRaw,y)).r;
        float proj=xsRaw-effOff*comfortableDisp(ds-.5-convBase,absOff);
        float err=abs(proj-uv.x);
        float wDepth=smoothstep(0.025,0.055,ds-d);
        float wErr=1.0-smoothstep(errThresh*0.6,errThresh,err);
        float w=wDepth*wErr*2.5;
        sumX+=xsRaw*w;
        sumD+=ds*w;
        sumW+=w;
        maxW=max(maxW,w);
    }
    float wSeed=1.0-smoothstep(0.15,0.85,maxW);
    sumX+=x*wSeed; sumD+=d*wSeed; sumW+=wSeed;
    float bestX=sumX/max(sumW,1e-4), bestD=sumD/max(sumW,1e-4);
    vec2 sharpInfo=sharpDepth(vec2(clamp(bestX,0.,1.),y),dTex);
    float snapLimit=mix(0.014,0.032,sharpInfo.y);
    float finalD=bestD+clamp(sharpInfo.x-bestD,-snapLimit,snapLimit);
    float finalDisp=comfortableDisp(finalD-.5-convBase,absOff);
    float finalX=uv.x+effOff*finalDisp;
    float clampedX=clamp(finalX,0.,1.);
    // GAPW Jacobian stretch detector (zero extra texture taps, computed on unclamped finalX).
    float jac=dFdx(finalX)/max(dFdx(uv.x),1e-6);
    float stretchW=smoothstep(0.84,0.42,jac);
    vec3 fg=sampleAdaptive(vec2(clampedX,y));

    // Continuous 2-layer background-only disocclusion reconstruction & halo decontamination.
    // Clean visible background always lies toward bgDir = sign(effOff) in both eyes;
    // foreground plateau has rampPos ~ 0 so silhouettes keep 100% full width (zero leg thinning).
    float bgDir=(effOff<0.0)?-1.0:1.0;
    float probeStep=max(dTex.x*2.0,absOff*0.16);
    float xFgProbe=clamp(clampedX-bgDir*probeStep,0.0,1.0);
    float xBgProbe=clamp(clampedX+bgDir*probeStep,0.0,1.0);
    float dFgSide=texture(depthMap,vec2(xFgProbe,y)).r;
    float dBgSide=texture(depthMap,vec2(xBgProbe,y)).r;
    float disoccSlope=dFgSide-dBgSide;
    float lipSpan=2.0*probeStep*0.42/max(absOff,0.005);
    float normSlope=disoccSlope/max(lipSpan,0.02);
    float slopeGate=smoothstep(0.055,0.125,disoccSlope);
    float disoccW=max(smoothstep(0.30,0.65,normSlope),stretchW*smoothstep(0.14,0.36,normSlope))*slopeGate;
    float rampPos=clamp((dFgSide-finalD)/max(disoccSlope,0.001),0.0,1.0);
    float bgRoom=(bgDir<0.0)?(clampedX-activeRect.x):(activeRect.z-clampedX);
    float borderSafe=smoothstep(probeStep*1.5,probeStep*3.5,bgRoom);
    float fillAlpha=disoccW*smoothstep(0.20,0.60,rampPos)*borderSafe;
    if(fillAlpha>0.002){
        // Priority-cascade equidistant background donor (preserves crisp high-frequency texture
        // instead of multi-offset horizontal blur; exits early on clean background).
        vec3 bgPatch=vec3(0.0);
        float remaining=1.0;
        float bestXDonor=clampedX;
        float bestConf=0.0;
        float bgStep=max(dTex.x*2.4,absOff*0.20);
        for(int k=1;k<=3;k++){
            float xkRaw=clampedX+bgDir*(probeStep*0.90+float(k)*bgStep);
            if(xkRaw<activeRect.x||xkRaw>activeRect.z) continue;
            float dk=texture(depthMap,vec2(xkRaw,y)).r;
            float wLayer=1.0-smoothstep(0.012,0.042,dk-dBgSide);
            float dkNext=texture(depthMap,vec2(clamp(xkRaw+bgDir*dTex.x*1.5,0.0,1.0),y)).r;
            float wFlat=1.0-smoothstep(0.012,0.040,abs(dkNext-dk));
            float support=wLayer*(0.30+0.70*wFlat);
            float w=remaining*support;
            if(w>0.001){
                bgPatch+=texture(movie,vec2(xkRaw,y)).rgb*w;
                remaining-=w;
                if(w>bestConf){ bestConf=w; bestXDonor=xkRaw; }
            }
            if(remaining<=0.02) break;
        }
        float filled=1.0-remaining;
        if(filled>0.05){
            vec3 bgDonor=bgPatch/filled;
            // Gentle depth-gated vertical anti-comb-streak stabilization at bestXDonor.
            if(bestConf>0.20){
                vec3 vSum=vec3(0.0);
                float vW=0.0;
                for(int dv=-1;dv<=1;dv+=2){
                    float yv=clamp(y+float(dv)*dTex.y*1.2,activeRect.y,activeRect.w);
                    float dvDepth=texture(depthMap,vec2(bestXDonor,yv)).r;
                    float wV=1.0-smoothstep(0.012,0.038,abs(dvDepth-dBgSide));
                    if(wV>0.001){
                        vSum+=texture(movie,vec2(bestXDonor,yv)).rgb*wV;
                        vW+=wV;
                    }
                }
                if(vW>0.1) bgDonor=mix(bgDonor,vSum/vW,0.16);
            }
            vec3 cFg=texture(movie,vec2(xFgProbe,y)).rgb;
            float dToFg=colorDist2(fg,cFg);
            float dToBg=colorDist2(fg,bgDonor);
            float spill=smoothstep(0.0,0.06,dToBg-dToFg);
            float mixW=clamp(fillAlpha*(0.72+0.28*spill),0.0,0.92);
            fg=mix(fg,bgDonor,mixW);
        }
    }

    // Dynamic Cinema Floating Stereo Window: prevent VR Stereo Window Violation
    // on near-protruding foreground touching outer eye borders without rubber squeezing.
    float outside=abs(finalX-clampedX);
    float fwMargin=absOff*max(0.0,finalDisp);
    float borderDist=(eye==0)?uv.x:(1.0-uv.x);
    float fwExcess=max(0.0,fwMargin-borderDist);
    float edgeMask=1.0-smoothstep(0.0,0.008,max(outside,fwExcess));
    vec3 outRgb=fg*edgeMask;
    if(edgeMask>0.01) outRgb=clamp(outRgb+ignDither(floor(gl_FragCoord.xy-eyeOrigin))*edgeMask,0.0,1.0);
    color=vec4(outRgb,1.);
}
)glsl");
        intermediate=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,DA,DB,F,R;
uniform int mid;
uniform float offset,convBase;
uniform int eye;
uniform vec4 activeRect;
uniform vec2 eyeOrigin;
in vec2 uv;out vec4 color;

float colorDist2(vec3 a,vec3 b){
    vec3 d=a-b;
    return dot(d*d,vec3(0.2126,0.7152,0.0722))*3.0;
}

// Identical C1-continuous nonlinear disparity compression as stereo2d (prevents 25 Hz flicker).
float comfortableDisp(float rawOffset,float absOff){
    const float kFarKnee=0.12;
    const float kFarHeadroom=0.12;
    const float kNearKnee=0.22;
    float t=clamp((absOff-0.025)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.20-0.06*s;
    if(rawOffset<-kFarKnee){
        float excess=-rawOffset-kFarKnee;
        return -kFarKnee-kFarHeadroom*excess/(kFarHeadroom+excess);
    }
    if(rawOffset<=kNearKnee) return rawOffset;
    float excess=rawOffset-kNearKnee;
    return kNearKnee+nearHeadroom*excess/(nearHeadroom+excess);
}

vec2 safeFlow(sampler2D tex,vec2 q){
    vec2 v=texture(tex,q).rg;
    if(any(isnan(v))||any(isinf(v))||max(abs(v.x),abs(v.y))>128.0)return vec2(0.0);
    return v;
}

float safeDepth(float d){
    return (isnan(d)||isinf(d))?0.5:clamp(d,0.0,1.0);
}

// Per-pixel forward-backward flow occlusion weight (0 = occluded/disagree, 0.5 = reliable midpoint blend).
float flowBlendWeight(vec2 q,vec2 delta){
    vec2 f=safeFlow(F,clamp(q-delta,0.,1.));
    vec2 r=safeFlow(R,clamp(q+delta,0.,1.));
    float err=length(f+r);
    float mag=length(f)+length(r);
    float conf=(isnan(err)||isinf(err)||isnan(mag)||isinf(mag))?0.0:clamp(1.0-err/(2.5+0.08*mag),0.0,1.0);
    // When motion disagrees strongly, bias toward A rather than double-exposing A and B.
    return mix(0.0,0.5,conf);
}

vec2 midDelta(vec2 q){
    vec2 d=(safeFlow(F,q)-safeFlow(R,q))*.25/(vec2(textureSize(F,0))*8.0);
    return clamp(d,vec2(-0.08),vec2(0.08));
}

float midDepth(vec2 q,vec2 delta,float wb){
    float dA=safeDepth(texture(DA,clamp(q-delta,0.,1.)).r);
    float dB=safeDepth(texture(DB,clamp(q+delta,0.,1.)).r);
    return mix(dA,dB,wb);
}

vec3 midRgb(vec2 q,vec2 delta,float wb){
    vec3 cA=texture(A,clamp(q-delta,0.,1.)).rgb;
    vec3 cB=texture(B,clamp(q+delta,0.,1.)).rgb;
    return mix(cA,cB,wb);
}

vec2 sharpDepthMid(vec2 q,vec2 dTex,vec2 delta,float wb){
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
    float dAvg=(d0+wL*dL+wR*dR+wU*dU+wD*dD)/(1.+wL+wR+wU+wD);
    return vec2(dAvg,abs(wL-wR));
}

float ignDither(vec2 fragPos){
    return (fract(52.9829189*fract(dot(fragPos,vec2(0.06711056,0.00583715))))-0.5)*(1.0/255.0);
}

vec3 midRgbAdaptive(vec2 q,vec2 delta,float wb){
    vec2 px=1.0/vec2(textureSize(A,0));
    vec3 c=midRgb(q,delta,wb);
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
    vec2 p=vec2(uv.x,1.-uv.y);
    if(offset==0.){
        vec2 delta=mid==0?vec2(0.):midDelta(p);
        float wb=mid==0?0.0:flowBlendWeight(p,delta);
        color=vec4(midRgb(p,delta,wb),1.);
        return;
    }
    float s=eye==0?-offset:offset;
    vec2 dTex=min(1.0/vec2(textureSize(DA,0)),2.0/vec2(textureSize(A,0)));
    float effS=s;
    float absOff=abs(effS);
    float x=p.x;
    float d=0.5;
    vec2 deltaWarp=vec2(0.0);
    float wbWarp=0.0;
    for(int it=0;it<4;it++){
        vec2 qi=vec2(clamp(x,0.,1.),p.y);
        if(mid!=0){
            deltaWarp=midDelta(qi);
            wbWarp=flowBlendWeight(qi,deltaWarp);
        }
        d=midDepth(qi,deltaWarp,wbWarp);
        x=p.x+effS*comfortableDisp(d-.5-convBase,absOff);
    }
    float sumX=0.0, sumD=0.0, sumW=0.0, maxW=0.0;
    float win=absOff*0.60;
    float errThresh=max(absOff*0.22,dTex.x*1.2);
    for(int j=-2;j<=2;j++){
        if(j==0) continue;
        float xsRaw=x+float(j)*0.5*win;
        if(xsRaw<0.0||xsRaw>1.0) continue;
        vec2 qs=vec2(xsRaw,p.y);
        vec2 dsDelta=(mid==0)?vec2(0.0):midDelta(qs);
        float dsWb=(mid==0)?0.0:flowBlendWeight(qs,dsDelta);
        float ds=midDepth(qs,dsDelta,dsWb);
        float proj=xsRaw-effS*comfortableDisp(ds-.5-convBase,absOff);
        float err=abs(proj-p.x);
        float wDepth=smoothstep(0.025,0.055,ds-d);
        float wErr=1.0-smoothstep(errThresh*0.6,errThresh,err);
        float w=wDepth*wErr*2.5;
        sumX+=xsRaw*w;
        sumD+=ds*w;
        sumW+=w;
        maxW=max(maxW,w);
    }
    float wSeed=1.0-smoothstep(0.15,0.85,maxW);
    sumX+=x*wSeed; sumD+=d*wSeed; sumW+=wSeed;
    float bestX=sumX/max(sumW,1e-4), bestD=sumD/max(sumW,1e-4);
    vec2 qWarp=vec2(clamp(bestX,0.,1.),p.y);
    if(mid!=0){
        deltaWarp=midDelta(qWarp);
        wbWarp=flowBlendWeight(qWarp,deltaWarp);
    }
    vec2 sharpInfo=sharpDepthMid(qWarp,dTex,deltaWarp,wbWarp);
    float snapLimit=mix(0.014,0.032,sharpInfo.y);
    float finalD=bestD+clamp(sharpInfo.x-bestD,-snapLimit,snapLimit);
    float finalDisp=comfortableDisp(finalD-.5-convBase,absOff);
    float finalX=p.x+effS*finalDisp;
    float cx=clamp(finalX,0.,1.);
    // GAPW Jacobian stretch detector (identical to stereo2d, computed on unclamped finalX).
    float jac=dFdx(finalX)/max(dFdx(uv.x),1e-6);
    float stretchW=smoothstep(0.84,0.42,jac);
    vec2 deltaFinal=deltaWarp;
    float wbFinal=wbWarp;
    if(mid!=0&&abs(cx-qWarp.x)>dTex.x*0.25){
        deltaFinal=midDelta(vec2(cx,p.y));
        wbFinal=flowBlendWeight(vec2(cx,p.y),deltaFinal);
    }
    vec3 fg=midRgbAdaptive(vec2(cx,p.y),deltaFinal,wbFinal);

    // Identical continuous 2-layer background-only disocclusion reconstruction as stereo2d
    // plus temporal historical-background reprojection when motion reveals true background.
    float bgDir=(effS<0.0)?-1.0:1.0;
    float probeStep=max(dTex.x*2.0,absOff*0.16);
    float xFgProbe=clamp(cx-bgDir*probeStep,0.0,1.0);
    float xBgProbe=clamp(cx+bgDir*probeStep,0.0,1.0);
    vec2 fgDelta=deltaWarp;
    float fgWb=wbWarp;
    if(mid!=0&&abs(xFgProbe-qWarp.x)>dTex.x*0.5){
        fgDelta=midDelta(vec2(xFgProbe,p.y));
        fgWb=flowBlendWeight(vec2(xFgProbe,p.y),fgDelta);
    }
    vec2 bgDelta=(mid==0)?vec2(0.0):midDelta(vec2(xBgProbe,p.y));
    float bgWb=(mid==0)?0.0:flowBlendWeight(vec2(xBgProbe,p.y),bgDelta);
    float dFgSide=midDepth(vec2(xFgProbe,p.y),fgDelta,fgWb);
    float dBgSide=midDepth(vec2(xBgProbe,p.y),bgDelta,bgWb);
    float disoccSlope=dFgSide-dBgSide;
    float lipSpan=2.0*probeStep*0.42/max(absOff,0.005);
    float normSlope=disoccSlope/max(lipSpan,0.02);
    float slopeGate=smoothstep(0.055,0.125,disoccSlope);
    float disoccW=max(smoothstep(0.30,0.65,normSlope),stretchW*smoothstep(0.14,0.36,normSlope))*slopeGate;
    float rampPos=clamp((dFgSide-finalD)/max(disoccSlope,0.001),0.0,1.0);
    float bgRoom=(bgDir<0.0)?(cx-activeRect.x):(activeRect.z-cx);
    float borderSafe=smoothstep(probeStep*1.5,probeStep*3.5,bgRoom);
    float fillAlpha=disoccW*smoothstep(0.20,0.60,rampPos)*borderSafe;
    if(fillAlpha>0.002){
        vec3 bgPatch=vec3(0.0);
        float remaining=1.0;
        float bestXDonor=cx;
        float bestConf=0.0;
        float bgStep=max(dTex.x*2.4,absOff*0.20);
        for(int k=1;k<=3;k++){
            float xkRaw=cx+bgDir*(probeStep*0.90+float(k)*bgStep);
            if(xkRaw<activeRect.x||xkRaw>activeRect.z) continue;
            float dk=midDepth(vec2(xkRaw,p.y),bgDelta,bgWb);
            float wLayer=1.0-smoothstep(0.012,0.042,dk-dBgSide);
            float dkNext=midDepth(vec2(clamp(xkRaw+bgDir*dTex.x*1.5,0.0,1.0),p.y),bgDelta,bgWb);
            float wFlat=1.0-smoothstep(0.012,0.040,abs(dkNext-dk));
            float support=wLayer*(0.30+0.70*wFlat);
            float w=remaining*support;
            if(w>0.001){
                bgPatch+=midRgb(vec2(xkRaw,p.y),bgDelta,bgWb)*w;
                remaining-=w;
                if(w>bestConf){ bestConf=w; bestXDonor=xkRaw; }
            }
            if(remaining<=0.02) break;
        }
        float filled=1.0-remaining;
        if(filled>0.05){
            vec3 bgDonor=bgPatch/filled;
            if(bestConf>0.20){
                vec3 vSum=vec3(0.0);
                float vW=0.0;
                for(int dv=-1;dv<=1;dv+=2){
                    float yv=clamp(p.y+float(dv)*dTex.y*1.2,activeRect.y,activeRect.w);
                    float dvDepth=midDepth(vec2(bestXDonor,yv),bgDelta,bgWb);
                    float wV=1.0-smoothstep(0.012,0.038,abs(dvDepth-dBgSide));
                    if(wV>0.001){
                        vSum+=midRgb(vec2(bestXDonor,yv),bgDelta,bgWb)*wV;
                        vW+=wV;
                    }
                }
                if(vW>0.1) bgDonor=mix(bgDonor,vSum/vW,0.16);
            }
            // Temporal historical-background reprojection: if moving foreground uncovered
            // real background in frame A or B along background flow, blend real texture in.
            if(mid!=0){
                float flowConf=smoothstep(0.15,0.45,bgWb);
                if(flowConf>0.02){
                    vec2 qA=clamp(vec2(cx,p.y)-bgDelta,0.0,1.0);
                    vec2 qB=clamp(vec2(cx,p.y)+bgDelta,0.0,1.0);
                    float wA=1.0-smoothstep(0.015,0.045,abs(texture(DA,qA).r-dBgSide));
                    float wB=1.0-smoothstep(0.015,0.045,abs(texture(DB,qB).r-dBgSide));
                    float wTemp=max(wA,wB)*flowConf;
                    if(wTemp>0.05){
                        vec3 tempBg=(texture(A,qA).rgb*wA+texture(B,qB).rgb*wB)/max(wA+wB,1e-4);
                        bgDonor=mix(bgDonor,tempBg,clamp(wTemp*0.85,0.0,0.85));
                    }
                }
            }
            vec3 cFg=midRgb(vec2(xFgProbe,p.y),fgDelta,fgWb);
            float dToFg=colorDist2(fg,cFg);
            float dToBg=colorDist2(fg,bgDonor);
            float spill=smoothstep(0.0,0.06,dToBg-dToFg);
            float mixW=clamp(fillAlpha*(0.72+0.28*spill),0.0,0.92);
            fg=mix(fg,bgDonor,mixW);
        }
    }

    float outside=abs(finalX-cx);
    float fwMargin=absOff*max(0.0,finalDisp);
    float borderDist=(eye==0)?uv.x:(1.0-uv.x);
    float fwExcess=max(0.0,fwMargin-borderDist);
    float edgeMask=1.0-smoothstep(0.0,0.008,max(outside,fwExcess));
    vec3 outRgb=fg*edgeMask;
    if(edgeMask>0.01) outRgb=clamp(outRgb+ignDither(floor(gl_FragCoord.xy-eyeOrigin))*edgeMask,0.0,1.0);
    color=vec4(outRgb,1.);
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
        stereo2dActive=uniform(stereo2d,"activeRect");stereo2dEyeOrigin=uniform(stereo2d,"eyeOrigin");
        const char* samplerNames[]={"A","B","DA","DB","F","R"};
        for(int i=0;i<6;i++) intermediateSamplers[i]=uniform(intermediate,samplerNames[i]);
        intermediateMid=uniform(intermediate,"mid");intermediateOffset=uniform(intermediate,"offset");
        intermediateConv=uniform(intermediate,"convBase");
        intermediateEye=uniform(intermediate,"eye");
        intermediateActive=uniform(intermediate,"activeRect");intermediateEyeOrigin=uniform(intermediate,"eyeOrigin");
        grayDepth=uniform(gray,"depthMap");grayPx=uniform(gray,"px");grayInverse=uniform(gray,"invGamma");
        grayFpsReal=uniform(gray,"fpsReal");grayFpsInterp=uniform(gray,"fpsInterp");grayInterpOn=uniform(gray,"interpOn");

        pipelines=std::make_unique<ncnn::PipelineCache>(ncnn::get_gpu_device(0));
        const bool cached=access(app.cachePath.c_str(),R_OK)==0&&pipelines->load_cache(app.cachePath.c_str())==0;
        LOGI("Vulkan cache loaded=%d",cached);
        // Load active model eagerly; other tiers load lazily on mode switch.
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
        // The producer is attached only when an embedded track is requested.
        // Create the external texture on its owning GL thread before onReady.
        {
            auto cls=env->GetObjectClass(app.activity);
            auto make=env->GetMethodID(cls,"makeSubtitleTexture","(I)Landroid/graphics/SurfaceTexture;");
            env->DeleteLocalRef(cls);
            app.checkJNI(env);
            subtitleInput=makeTexture(0,0,0,true);
            auto layer=env->CallObjectMethod(app.activity,make,jint(subtitleInput));
            app.checkJNI(env);
            require(layer,"Subtitle SurfaceTexture creation");
            subtitleTexture=ASurfaceTexture_fromSurfaceTexture(env,layer);
            env->DeleteLocalRef(layer);
            require(subtitleTexture,"Subtitle ASurfaceTexture");
        }
        env->CallVoidMethod(app.activity,app.ready);
        app.checkJNI(env);
    }
    ~Movie(){
        if(subtitleTexture)ASurfaceTexture_release(subtitleTexture);
        if(subtitleInput)glDeleteTextures(1,&subtitleInput);
        if(texture)ASurfaceTexture_release(texture);
        glDeleteTextures(1,&input);
        for(int i=0;i<2;i++){glDeleteTextures(1,&rgb[i]);glDeleteTextures(1,&lum[i]);
            glDeleteTextures(1,&motionMap[i]);}
        {
            std::vector<GLsync> fences;
            std::vector<GLuint> textures;
            {
                std::lock_guard lock(app.frameMutex);
                for(auto& frame:app.frames){
                    if(frame.fence){fences.push_back(frame.fence);frame.fence=nullptr;}
                    if(frame.consumerFence){fences.push_back(frame.consumerFence);frame.consumerFence=nullptr;}
                    if(frame.tex){textures.push_back(frame.tex);frame.tex=0;}
                    frame.width=0;
                    frame.id=0;
                }
                app.latest=-1;
                app.reading=-1;
                app.produced=0;
                app.consumed=0;
            }
            for(auto f:fences)glDeleteSync(f);
            for(auto t:textures)glDeleteTextures(1,&t);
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
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,photoTexture);
        glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,app.photoPixels.data());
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
            if(!std::isfinite(fx)||!std::isfinite(fy)||!std::isfinite(rx)||!std::isfinite(ry)){++bad;continue;}
            const float large=std::hypot(fx,fy)+std::hypot(rx,ry);
            const float disagree=std::hypot(fx+rx,fy+ry);
            if(large>70.f||disagree>28.f)++bad;
        }
        return bad*100>=total*45;
    }
    bool pollCapture(float aspect,float shift,double& aiMs,double& ncnnMs,double& motionMs,double& dispHostMs,bool& cut){
        if(!pending.valid||!pending.zip)return false;
        Zip& zip=*pending.zip;
        auto failPending=[&](){
            rgbaReadback.cancel(pending.rgbaToken);
            motionReadback.cancel(pending.motionToken[0]);
            motionReadback.cancel(pending.motionToken[1]);
            pending.clear();
            return false;
        };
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
        diag.captureReady(disparityGpu);
#endif
        const auto t=Clock::now();
        // A flat/invalid frame discarded CPU history. Never blend stale maps.
        cut=pending.temporalCandidate && (!zip.history || motionCut(pending.motionForward,pending.motionReverse));
        if(cut) zip.history=false;
        const bool useMotion=pending.temporalCandidate&&!cut;
        const bool gpuTemporal=!useMotion && disparityGpu.init();
        captionBox={};
        if(app.captionMode==1 && !(app.interpolate && motionReady) && zip.isDa2){
            captionBox=captionFilter.apply(zip.rgba.data(),zip.w,zip.h);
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
        const bool inferCut=zip.infer(useMotion,cut,gpuTemporal);
        if(inferCut) cut=true;
        ncnnMs=millis(tNcnn);
        motionMs=0;
        if(useMotion&&!cut){
            const auto tMot=Clock::now();
            zip.blendMotion(pending.motionForward,pending.motionReverse);
            motionMs=millis(tMot);
        }
        if(useMotion&&!cut) zip.rotateDepthTexture();
        const auto tDisp=Clock::now();
        const float effectiveShift=shift*zip.sceneScale;
        const bool runGpuTemp=gpuTemporal && zip.lastTempParams.enabled;
        if(!runGpuTemp) disparityGpu.resetTemporal();
#if PILI_TEST
        diag.begin("disp",zip.w);
#endif
        const bool gpuOk=disparityGpu.run(zip.smooth.data(),zip.small,zip.depth,zip.w,zip.h,effectiveShift,aspect,
                             runGpuTemp ? &zip.lastTempParams : nullptr,
                             pending.reproject ? motionMap[0] : 0, pending.reproject ? motionMap[1] : 0);
#if PILI_TEST
        diag.end(gpuOk);
        gpuSurface=gpuOk;
#endif
        if(!gpuOk){
            if(runGpuTemp){
                zip.stabilizer.processRGBA(zip.smooth.data(),zip.rgba.data(),cut);
            }
            const float* data=disparity.prepare(zip.smooth.data(),zip.w,zip.h,effectiveShift,aspect,1.f,zip.rgba.data());
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,zip.depth);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,zip.w,zip.h,GL_RED,GL_FLOAT,data);
        }
        dispHostMs=millis(tDisp);
        aiMs=millis(t);
        return true;
    }
    void copyLuma(GLuint source,GLuint target){
        attach(fbo,target);glUseProgram(luma);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glUniform1i(lumaSrc,0);
        glViewport(0,0,960,536);glDrawArrays(GL_TRIANGLES,0,3);
    }
    static float effectiveShift(int strength,int baseline,float sceneScale,int spaceDepth){
        return eyeShift(strength,baseline)*sceneScale*float(std::clamp(spaceDepth,75,135))/100.f;
    }
    void draw2d(Frame& frame,GLuint source,GLuint depthTex,int W,float aspect,int strength,
                int baseline,int inspection,int spaceDepth=100,bool sbs=false,float convBase=0.06f,float sceneScale=1.f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=effectiveShift(strength,baseline,sceneScale,spaceDepth);
        const int slot=(inspection==1&&!sbs)?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(stereo2d);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depthTex);
        glUniform1i(stereo2dMovie,0);
        glUniform1i(stereo2dDepth,1);
        float scrW=5.2f, scrD=3.1f;
        {
            std::lock_guard lock(app.uiMutex);
            if(app.screen.width>0) scrW=app.screen.width*0.1f;
            if(app.screen.distance>0) scrD=app.screen.distance*0.1f;
        }
        const float safeConv=computeSafeConv(convBase,shift,scrW,scrD);
        glUniform1f(stereo2dConv,safeConv);
        glUniform1i(stereo2dSbs,sbs?1:0);
        const float sourceAspect=sbs?aspect*2.f:aspect;
        const float canvasAspect=16.f/9.f;
        const float sourceW=std::min(1.f,sourceAspect/canvasAspect);
        const float sourceH=std::min(1.f,canvasAspect/sourceAspect);
        glUniform4f(stereo2dRect,(1.f-sourceW)*.5f,(1.f-sourceH)*.5f,sourceW,sourceH);
        if(!sbs && pending.zip){
            const auto& ar=pending.zip->activeRect;
            glUniform4f(stereo2dActive,ar[0],ar[1],ar[2],ar[3]);
        }else{
            glUniform4f(stereo2dActive,0.f,0.f,1.f,1.f);
        }
        for(int i=0;i<2;i++){
            const int vx=i*W+(slot-w)/2, vy=(H-h)/2;
            glViewport(vx,vy,w,h);
            glUniform1i(stereo2dEye,i);
            glUniform2f(stereo2dEyeOrigin,float(vx),float(vy));
            glUniform1f(stereo2dOffset,shift);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        if(!inspection && !app.photoMode){
            if(!sbs && depthTex && captionBox && pending.zip){
                auto& zip=*pending.zip;
                captions.protect(source,captionBox,zip.w,zip.h,shift,W,H,w,h);
            }
            drawSubtitle(W,H,w,h);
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
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        glActiveTexture(GL_TEXTURE0);
        glcheck("stereo2d frame");
    }
    void drawSubtitle(int W,int H,int w,int h){
        if(!subtitleTexture||app.captionMode!=2)return;
        const auto version=app.subtitleSerial.load();
        if(version!=lastSubtitle){
            glActiveTexture(GL_TEXTURE0);
            const int rc=ASurfaceTexture_updateTexImage(subtitleTexture);
            if(rc==0){
                lastSubtitle=version;
                subtitleRetries=0;
                hasSubtitle=true;
                ASurfaceTexture_getTransformMatrix(subtitleTexture,subtitleTransform);
            }else{
                hasSubtitle=false;
                if(++subtitleRetries>=8){
                    LOGE("subtitle updateTexImage failed rc=%d after %d retries",rc,subtitleRetries);
                    lastSubtitle=version;
                    subtitleRetries=0;
                }
            }
        }
        if(hasSubtitle)captions.overlay(subtitleInput,subtitleTransform,W,H,w,h);
    }
    void drawMid(Frame& frame,GLuint A,GLuint B,GLuint DA,GLuint DB,GLuint F,GLuint R,
                 int W,float aspect,int strength,int baseline,int inspection,int spaceDepth=100,float convBase=0.06f,float sceneScale=1.f){
        ensureFrame(frame,W);const int H=videoHeight(W);
        const float shift=effectiveShift(strength,baseline,sceneScale,spaceDepth);
        const int slot=inspection==1?W/2:W;
        int w=std::clamp(int(std::lround(H*aspect)),1,slot),h=std::clamp(int(std::lround(slot/aspect)),1,H);
        GLuint ids[]={A,B,DA,DB,F,R};
        attach(fbo,frame.tex);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(intermediate);
        for(int k=0;k<6;k++){glActiveTexture(GL_TEXTURE0+k);glBindTexture(GL_TEXTURE_2D,ids[k]);
            glUniform1i(intermediateSamplers[k],k);}
        glUniform1i(intermediateMid,1);
        glUniform1f(intermediateOffset,shift);
        float scrW=5.2f, scrD=3.1f;
        {
            std::lock_guard lock(app.uiMutex);
            if(app.screen.width>0) scrW=app.screen.width*0.1f;
            if(app.screen.distance>0) scrD=app.screen.distance*0.1f;
        }
        const float safeConv=computeSafeConv(convBase,shift,scrW,scrD);
        glUniform1f(intermediateConv,safeConv);
        if(pending.zip){
            const auto& ar=pending.zip->activeRect;
            glUniform4f(intermediateActive,ar[0],ar[1],ar[2],ar[3]);
        }else{
            glUniform4f(intermediateActive,0.f,0.f,1.f,1.f);
        }
        for(int i=0;i<2;i++){
            const int vx=i*W+(slot-w)/2, vy=(H-h)/2;
            glViewport(vx,vy,w,h);
            glUniform1i(intermediateEye,i);
            glUniform2f(intermediateEyeOrigin,float(vx),float(vy));
            glDrawArrays(GL_TRIANGLES,0,3);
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
            for(int i=0;i<2;i++){glViewport(i*W+dx,dy,dw,dh);glDrawArrays(GL_TRIANGLES,0,3);}
        }
        if(!inspection)drawSubtitle(W,H,w,h);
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
                const uint64_t p=app.produced.load();
                const uint64_t consumed=app.consumed.load();
                for(int i=0;i<int(app.frames.size());i++){
                    int slot=int((p+i)%app.frames.size());
                    const uint64_t id=app.frames[slot].id;
                    if((id==0||id<=consumed)&&slot!=app.reading){
                        oldFence=app.frames[slot].fence;
                        app.frames[slot].fence=nullptr;
                        oldConsumerFence=app.frames[slot].consumerFence;
                        app.frames[slot].consumerFence=nullptr;
                        app.frames[slot].id=0;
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
                 uint64_t& count,const Clock::time_point& started){
        if(app.quit)return false;
        GLsync newFence=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        GLsync oldFence=nullptr;
        {
            std::lock_guard lock(app.frameMutex);
            oldFence=frame.fence;
            frame.fence=newFence;
            frame.stream=stream;frame.mode=mode;frame.strength=strength;
            frame.timestamp=pts;frame.id=++count;frame.latchedAt=started;
            app.latest=slot;app.produced=frame.id;
        }
        if(oldFence)glDeleteSync(oldFence);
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
        int lastCaptionMode=-1;
        int previousIndex=-1;
        auto stats=Clock::now(), fpsWin=Clock::now();
        int fpsRealCnt=0, fpsOutCnt=0;
        auto flushFps=[&](bool interpOn){
            const double fpsElapsed=millis(fpsWin);
            if(fpsElapsed>=1000.0){
                app.realFps.store(float(1000.0*fpsRealCnt/fpsElapsed));
                app.interpFps.store(float(1000.0*fpsOutCnt/fpsElapsed));
                app.interpActive.store(interpOn);
                fpsRealCnt=fpsOutCnt=0;
                fpsWin=Clock::now();
            }
        };
        double inferTotal=0,ncnnTotal=0,motionTotal=0,dispTotal=0,work=0,maxMs=0;
        int frames=0,inferred=0,skips=0,pboMiss=0;
        while(!app.quit){
            // While a capture is in flight its fence is the only wait point.
            // A fresh SurfaceTexture signal is consumed after that capture.
            if(!pending.valid){
                std::unique_lock lock(app.workMutex);
                if(!app.cv.wait_for(lock,100ms,[&]{
                    return app.quit||app.signaled.load()!=got||app.revision.load()!=serial;
                }))continue;
            }
            if(app.quit)break;
            const auto rev=app.revision.load(), signal=app.signaled.load();
            bool changed=rev!=serial;
            bool signalFresh=signal!=got;
            serial=rev;
            int stream=app.stream,mode=app.mode,strength=app.strength,epoch=app.epoch;
            int baseline=app.baseline,spaceDepth=app.spaceDepth,W=app.renderWidth;
            bool interpolation=app.interpolate&&motionReady;
            bool videoSbs=app.videoSbs.load();
            bool sourceChanged=stream!=lastStream||epoch!=lastEpoch;
            const int captionsNow=app.captionMode.load();
            bool reset=sourceChanged||captionsNow!=lastCaptionMode||mode!=lastMode||strength!=lastStrength||
                baseline!=lastBaseline||spaceDepth!=lastSpaceDepth||W!=lastWidth||
                interpolation!=lastInterpolation||int(videoSbs)!=lastVideoSbs;
            if(interpolation!=lastInterpolation)
                LOGI("INTERPOLATE active=%d requested=%d capability=%d",interpolation?1:0,app.interpolate?1:0,motionReady?1:0);
            int inspect=app.inspection;
            bool inspectionChanged=lastInspect!=inspect;
            lastInspect=inspect;
            if(reset){
                captionBox={};
                if(sourceChanged||captionsNow!=lastCaptionMode){
                    hasSubtitle=false;
                    subtitleRetries=0;
                    if(sourceChanged)lastSubtitle=app.subtitleResetSerial.load();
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
                auto resetZip=[](std::unique_ptr<Zip>& z){ if(z){ z->history=false; z->stabilizer.reset(); z->lastTempParams=pilivr::TemporalFrameParams{}; } };
                resetZip(z322); resetZip(z448); resetZip(z518); resetZip(z644);
                disparityGpu.resetTemporal();
                frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;stats=Clock::now();
                fpsRealCnt=fpsOutCnt=0;fpsWin=Clock::now();
                havePrevious=false;previousIndex=-1;sourcePeriod=0;app.outputPeriodNs=0;
            }
            lastCaptionMode=captionsNow;
            lastStream=stream;lastEpoch=epoch;lastMode=mode;lastStrength=strength;
            lastBaseline=baseline;lastSpaceDepth=spaceDepth;lastWidth=W;lastInterpolation=interpolation;
            lastVideoSbs=videoSbs;
            if(stream==0){latched=false;continue;}

            if(app.photoMode.load()){
                if(signalFresh)got=signal;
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
                double aiMs=0,ncnnMs=0,motionMs=0,dispHostMs=0; bool cut=false;
                const float aspect=app.aspect.load();
                const float shift=effectiveShift(strength,baseline,1.f,spaceDepth);
                if(!pollCapture(aspect,shift,aiMs,ncnnMs,motionMs,dispHostMs,cut)){
                    ++pboMiss;
                    continue;
                }
                Zip& pzip=*pending.zip;
                const int pi=pending.sourceIndex;
                const int64_t ppts=pending.timestamp;
                const bool temporal=interpolation&&pending.temporalCandidate&&!cut;
                auto started=pending.started;
                ++inferred;++fpsRealCnt;inferTotal+=aiMs;ncnnTotal+=ncnnMs;motionTotal+=motionMs;dispTotal+=dispHostMs;
                if(temporal&&havePrevious&&ppts>previousPts){
                    int slot=reserveFrame();if(slot<0)break;
                    auto& frame=app.frames[slot];
                    drawMid(frame,rgb[previousIndex],rgb[pi],pzip.priorDepthTex,pzip.depth,
                        motionMap[0],motionMap[1],W,aspect,strength,baseline,inspect,spaceDepth,pzip.convState,pzip.sceneScale);
                    if(!publish(frame,slot,stream,mode,strength,(previousPts+ppts)/2,count,started))break;
                    frames++;fpsOutCnt++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
                }
                if(cut&&havePrevious)LOGI("INTERPOLATE cut=1 motion=1 pts=%lld",(long long)ppts);
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[pi],pzip.depth,W,aspect,strength,baseline,inspect,spaceDepth,false,pzip.convState,pzip.sceneScale);
                if(!publish(frame,slot,stream,mode,strength,ppts,count,started))break;
                frames++;fpsOutCnt++;work+=millis(started);maxMs=std::max(maxMs,millis(started));
#if PILI_TEST
                LOGI("PIPE_TIMING width=%d processMs=%.4f dispHostMs=%.4f",pzip.w,millis(started),dispHostMs);
                if(gpuSurface&&millis(stats)>3000){
                    const float effShift=shift*pzip.sceneScale;
                    float scrW=5.2f, scrD=3.1f;
                    {
                        std::lock_guard lock(app.uiMutex);
                        if(app.screen.width>0) scrW=app.screen.width*0.1f;
                        if(app.screen.distance>0) scrD=app.screen.distance*0.1f;
                    }
                    const float conv=computeSafeConv(pzip.convState,effShift,scrW,scrD);
                    diag.schedule(disparityGpu.bOutLast,pzip.w,pzip.h,effShift,conv);
                }
#endif
                if(havePrevious&&ppts>previousPts){
                    const int64_t delta=ppts-previousPts;
                    if(delta>=1000000LL&&delta<=200000000LL)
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
                    if(ASurfaceTexture_updateTexImage(texture)!=0){
                        LOGE("updateTexImage failed transiently; skipping frame");
                        continue;
                    }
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

            const auto started=Clock::now();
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
            if(strength==0 && inspect==0){
                int slot=reserveFrame();if(slot<0)break;
                auto& frame=app.frames[slot];
                draw2d(frame,rgb[cur],0,W,app.aspect.load(),0,baseline,0,spaceDepth,false);
                if(!publish(frame,slot,stream,mode,0,timestamp,count,Clock::now()))break;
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
            const bool needFlow=interpolation||reproject;
            const int64_t delta=timestamp-previousPts;
            bool pair=needFlow && havePrevious && delta>0;
            if(needFlow){
                // Always seed the next pair even when this pair has a PTS gap.
#if PILI_TEST
                diag.begin(pair?"flow":"luma",zip.w);
#endif
                copyLuma(rgb[cur],lum[cur]);
                if(havePrevious && (delta<=0 || delta>200000000LL ||
                                    (sourcePeriod>0 && delta>sourcePeriod*3/2))){
                    pair=false;
                    zip.history=false;
                    zip.stabilizer.reset();
                    disparityGpu.resetTemporal();
                }
                if(pair){
                    estimate(lum[previousIndex],lum[cur],motionMap[0]);
                    estimate(lum[cur],lum[previousIndex],motionMap[1]);
                }
#if PILI_TEST
                diag.end();
#endif
            }
            if(!queueCapture(zip,cur,timestamp,started,interpolation&&pair)){
                ++pboMiss;
                continue;
            }
            pending.reproject=reproject&&pair;
#if PILI_TEST
            if(changed&&!app.playing){
                LOGI("PAUSED_SAMPLE queued mode=%d level=%d pts=%lld",mode,strength,(long long)timestamp);
            }
#endif
            flushFps(interpolation);
            if(millis(stats)>3000){
                LOGI("VIDEO stream=%d mode=%d level=%d frames=%d inferred=%d skipped=%d fps=%.2f avg=%.2f max=%.2f infer=%.2f ncnn=%.2f mot=%.2f dispHostMs=%.2f pts=%lld eye=%dx%d pbo=async misses=%d scale=%.2f",
                    stream,mode,strength,frames,inferred,skips,1000*frames/millis(stats),frames?work/frames:0,maxMs,
                    inferred?inferTotal/inferred:0,inferred?ncnnTotal/inferred:0,inferred?motionTotal/inferred:0,inferred?dispTotal/inferred:0,
                    (long long)timestamp,W,videoHeight(W),pboMiss,zip.sceneScale);
                stats=Clock::now();frames=inferred=skips=pboMiss=0;inferTotal=ncnnTotal=motionTotal=dispTotal=work=maxMs=0;
            }
        }
    }
};
