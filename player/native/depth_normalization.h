#pragma once
#include "disparity.h"
#include "motion_match.h"
#include "temporal_depth.h"

namespace pilivr {

// Shared by the GLES worker, CPU fallback and offline replay. No GL state.
struct DepthNormalization {
    int w,h,n;
    pilivr::TemporalDepthStabilizer stabilizer;
    pilivr::TemporalFrameParams lastTempParams{};
    ActiveFrameRect lastActiveRect{};
    std::vector<uint8_t> rgba;
    std::vector<float> smooth,lastLuma,previousDepth,previousLuma;
    bool history=false,hadFullLuma=false;
    float loState=0.f,hiState=0.f;
    StereoScene framing;

    DepthNormalization(int width,int height,TemporalDepthConfig config=TemporalDepthConfig::forViTW8A8()):
        w(width),h(height),n(w*h),stabilizer(w,h,config),rgba(n*4),smooth(n,.5f),lastLuma(n){}

    void retainMotionPrior(){
        // Normal stabilization owns its history. A valid midpoint also needs
        // the previous maps while normalization overwrites both current maps.
        previousDepth.resize(n);
        previousLuma.resize(n);
        previousDepth.swap(smooth);
        previousLuma.swap(lastLuma);
    }
    static float luma709(const uint8_t* p){
        return (0.2126f*p[0]+0.7152f*p[1]+0.0722f*p[2])*(1.f/255.f);
    }
    bool normalize(const float* raw,bool useMotionPrior,bool externalCut,bool skipCpuTemporal,
                   bool keepMotionHistory,const uint8_t* overlayMask=nullptr,float motionPixels=0.f){
        // Detect and exclude cinemascope letterbox / 4:3 pillarbox black bars from
        // percentile normalization and scene-cut statistics so black bars never crush
        // dark-scene dynamic range or trigger depth breathing.
        const ActiveFrameRect active=detectActiveFrameRGBA(rgba.data(),w,h);
        lastActiveRect=active;
        const int activeN=active.width()*active.height();
        int unmaskedN=0,firstIdx=active.y0*w+active.x0;
        if(overlayMask){
            for(int y=active.y0;y<active.y1;++y){
                const int row=y*w;
                for(int x=active.x0;x<active.x1;++x){
                    if(overlayMask[row+x]<128){if(unmaskedN==0)firstIdx=row+x;++unmaskedN;}
                }
            }
            if(unmaskedN<32){overlayMask=nullptr;unmaskedN=activeN;firstIdx=active.y0*w+active.x0;}
        }
        const int histN=overlayMask?unmaskedN:activeN;
        // Check the entire prediction, including bars. A reduction vectorizes
        // without an early-exit branch at every pixel.
        unsigned invalid=0;
        for(int i=0;i<n;++i)invalid|=unsigned(!std::isfinite(raw[i]));
        if(invalid){flat();return true;}
        const float first=raw[firstIdx];
        float lower[4]={first,first,first,first},upper[4]={first,first,first,first};
        int lumMin=255,lumMax=0,changed=0,sampled=0;
        const bool fullLuma=keepMotionHistory||useMotionPrior;
        for(int y=0;y<h;++y){
            const int row=y*w;
            const bool inside=y>=active.y0 && y<active.y1;
            const int begin=row+active.x0,end=row+active.x1;
            // Seed hidden samples in case bars later move.
            for(int i=firstSceneSample(w,y);i<row+w;i+=16){
                const float ly=luma709(&rgba[i*4]);
                // A GPU fallback may switch between compact and full maps.
                // Read using the previous layout, write using today's.
                const float previous=lastLuma[hadFullLuma?i:i/16];
                if(!fullLuma)lastLuma[i/16]=ly;
                if(!inside||i<begin||i>=end)continue;
                if(overlayMask && overlayMask[i]>=128)continue;
                const int yi=int(ly*255.f);
                lumMin=std::min(lumMin,yi);lumMax=std::max(lumMax,yi);
                changed+=(std::abs(ly-previous)>.14f);
                ++sampled;
            }
            if(!inside)continue;
            if(overlayMask){
                for(int i=begin;i<end;++i){
                    if(overlayMask[i]>=128)continue;
                    lower[0]=std::min(raw[i],lower[0]);upper[0]=std::max(raw[i],upper[0]);
                }
                continue;
            }
            // Independent lanes avoid a frame-long serial min/max reduction.
            int i=begin;
            for(;i+4<=end;i+=4){
                for(int k=0;k<4;++k){
                    lower[k]=std::min(raw[i+k],lower[k]);upper[k]=std::max(raw[i+k],upper[k]);
                }
            }
            for(;i<end;++i){
                lower[0]=std::min(raw[i],lower[0]);upper[0]=std::max(raw[i],upper[0]);
            }
        }
        const float lo=*std::min_element(lower,lower+4),hi=*std::max_element(upper,upper+4);
        // Uniform title cards, fade to black and other low-signal frames stay on the screen.
        if(!std::isfinite(hi-lo) || hi-lo<1.e-6f || lumMax-lumMin<6){flat();return true;}
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for(int y=active.y0;y<active.y1;y++){
            const int row=y*w;
            for(int x=active.x0;x<active.x1;x++){
                if(overlayMask && overlayMask[row+x]>=128)continue;
                counts[std::clamp(int((raw[row+x]-lo)*scale),0,511)]++;
            }
        }
        auto pctBin=[&](int p)->int{
            int acc=0,target=histN*p/100;
            for(int k=0;k<512;k++){
                acc+=counts[k];
                if(acc>=target) return k;
            }
            return 511;
        };
        // Use stable p3..p97 on the active movie frame to avoid 1% outlier depth breathing
        // while keeping full front-to-back dynamic range.
        const int bLo=pctBin(3),b10=pctBin(10),b90=pctBin(90),bHi=pctBin(97);
        // Average ranks around each quartile. A single hard order statistic can
        // cross the gap between modes when just one silhouette pixel moves.
        // Use the same spread for the shoulder and the scene scale.
        const float b25=stereoBandMean(counts,histN,20,30);
        const float b75=stereoBandMean(counts,histN,70,80);
        // Combined luminance + external motion scene-cut detection (catches dark/fast cuts).
        const bool lumCut=history && motionPixels<=0.f && sampled>0 && (changed*10>sampled*3);
        const bool sceneCut=externalCut || lumCut || (useMotionPrior && !hadFullLuma);
        const float loTarget=lo+bLo/scale,hiTarget=lo+bHi/scale;
        // Equalize extreme bimodal models (e.g. DA2 R1 518 pushing subject to 0.90-1.00
        // against a flat 0.00 background) with a C1-continuous soft upper shoulder when
        // the interquartile span collapses relative to p3..p97. Continuous scenes (iqr>=0.28)
        // are completely untouched.
        const float rawSpan=std::max(hiTarget-loTarget,1.e-5f);
        const float rawIqr=std::clamp(((b75-b25)/scale)/rawSpan,0.f,1.f);
        const float tBi=std::clamp((0.28f-rawIqr)*(1.f/0.20f),0.f,1.f);
        const float bimodal=tBi*tBi*(3.f-2.f*tBi);
        const float hiEqualized=hiTarget+0.35f*bimodal*rawSpan;
        if(history && !sceneCut){
            loState=.90f*loState+.10f*loTarget;
            hiState=.90f*hiState+.10f*hiEqualized;
        }else{
            loState=loTarget;hiState=hiEqualized;
        }
        if(history && useMotionPrior && !sceneCut)retainMotionPrior();
        // The ordinary path only needs the sampled luma above. Seed the full
        // maps on the first interpolation frame and after a cut as well.
        if(fullLuma){
            for(int i=0;i<n;++i)lastLuma[i]=luma709(&rgba[i*4]);
        }
        hadFullLuma=fullLuma;
        float inv=0.f,globalMotion=0.f;
        auto normalizeDepth=[&](bool reset){
            inv=(hiState-loState>1.e-5f)?1.f/(hiState-loState):scale/std::max(1,bHi-bLo);
            for(int y=active.y0;y<active.y1;++y){
                const int row=y*w;
                const int begin=row+active.x0,end=row+active.x1;
                for(int i=begin;i<end;++i)smooth[i]=std::clamp((raw[i]-loState)*inv,0.f,1.f);
                std::fill_n(&smooth[row],active.x0,smooth[begin]);
                if(active.x1<w)std::fill_n(&smooth[end],w-active.x1,smooth[end-1]);
            }
            for(int y=0;y<active.y0;++y)std::copy_n(&smooth[active.y0*w],w,&smooth[y*w]);
            for(int y=active.y1;y<h;++y)std::copy_n(&smooth[(active.y1-1)*w],w,&smooth[y*w]);
            if(!useMotionPrior && skipCpuTemporal){
                lastTempParams=stabilizer.estimateParamsRGBA(smooth.data(),rgba.data(),reset,
                    active.x0,active.y0,active.x1,active.y1,overlayMask,motionPixels>0.f);
                globalMotion=lastTempParams.globalMotion;
                return lastTempParams.sceneCut;
            }
            lastTempParams={};
            if(useMotionPrior)return false;
            const auto stats=stabilizer.processRGBA(smooth.data(),rgba.data(),reset,
                active.x0,active.y0,active.x1,active.y1,overlayMask);
            globalMotion=stats.globalMotion;
            return stats.sceneCut;
        };
        const bool finalCut=normalizeDepth(sceneCut) || sceneCut;
        if(finalCut && !sceneCut){
            // A chroma cut may be invisible to the luma pass. Reseed the
            // current map and its history on the new shot's own depth range.
            loState=loTarget;hiState=hiEqualized;
            normalizeDepth(true);
        }
        auto normBand=[&](int a,int b){
            const float bin=stereoBandMean(counts,histN,a,b);
            return std::clamp((lo+bin/scale-loState)*inv,0.f,1.f);
        };
        const float iqr=std::clamp(((b75-b25)/scale)*inv,0.f,1.f);
        const float idr=std::clamp(((b90-b10)/scale)*inv,0.f,1.f);
        const float motion=std::max({globalMotion,float(changed)/std::max(1,sampled),motionPixels/40.f});
        framing.update(normBand(35,55),normBand(70,90),.5f*(iqr+idr),motion,!history||finalCut);
        history=true;
        return finalCut;
    }
    void flat(){
        std::fill(smooth.begin(),smooth.end(),.5f);
        history=hadFullLuma=false;
        loState=hiState=0.f;
        framing={};
        stabilizer.reset();
        lastTempParams={};
    }
};

} // namespace pilivr
