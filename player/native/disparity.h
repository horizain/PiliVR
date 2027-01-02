#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Single-eye horizontal shift factor as a fraction of eye width.
// Calibrated against Pico official spatial photos (p95 binocular disparity ~3.1-3.3%
// of eye width) while keeping uncrossed background divergence below human IPD.
inline float eyeShift(int strength,int baseline){
    // 80-deg cinema screen Panum fusion calibration: calibrated cinema screen spans
    // ~1.1 / 2.0 / 3.2 deg total span. Enhanced matches Pico official spatial photos
    // (p95 ~3.1-3.3% eye width), with a nominal Enhanced/Standard ratio of 1.565 (0.036 / 0.023).
    constexpr float ranges[]={0.f,.014f,.023f,.036f};
    return ranges[std::clamp(strength,0,3)]*(std::clamp(baseline,8000,12500)*.0001f);
}

inline constexpr float kDefaultViewDistM = 3.1f;

inline float computeFovSafeShift(float shift,float screenWidthM=5.2f,float viewDistM=kDefaultViewDistM) {
    if (!std::isfinite(shift) || shift <= 0.f) return 0.f;
    if (!std::isfinite(screenWidthM) || !std::isfinite(viewDistM)) return shift;
    const float w = std::max(screenWidthM, 0.5f);
    const float d = std::max(viewDistM, 0.5f);
    constexpr float kRefRatio = 5.2f / kDefaultViewDistM;
    const float curRatio = w / d;
    const float scale = (curRatio > kRefRatio) ? std::clamp(kRefRatio / curRatio, 0.55f, 1.0f) : 1.0f;
    return shift * scale;
}

// Bound far-background binocular separation (2 * shift * convBase)
// by the smaller of the angular (~1.12 degrees, 0.01955 rad) and physical (5.6 cm, 0.028 m per eye) limits.
inline float computeSafeConv(float convBase,float shift,float screenWidthM=5.2f,float viewDistM=kDefaultViewDistM){
    if(!std::isfinite(convBase)||!std::isfinite(shift)||!std::isfinite(screenWidthM)||!std::isfinite(viewDistM)||shift<=1.e-5f) return 0.f;
    const float w=std::max(screenWidthM,0.5f);
    const float d=std::max(viewDistM,0.5f);
    const float ipdCap=0.028f/w;
    const float angCap=(0.01955f*d*0.5f)/w;
    const float maxPerEyeShift=std::min(ipdCap,angCap);
    return std::clamp(std::min(convBase,maxPerEyeShift/shift),0.f,0.28f);
}

inline float baseStereoShift(int strength,int baseline,int spaceDepth){
    return eyeShift(strength,baseline)*float(std::clamp(spaceDepth,75,135))*.01f;
}

// Only the eye projection changes when switching between active 3D levels.
// Interpolate the nominal baseline before applying the screen and head limits.
// One sample per video worker iteration feeds both eyes and any motion frame.
class StereoLevelTransition {
    static constexpr int64_t durationNs=240000000;
    int64_t start=0;
    float origin=0.f,target=0.f;
    float at(int64_t now) const {
        if(origin==target || now-start>=durationNs)return target;
        const float t=std::clamp(float(now-start)/float(durationNs),0.f,1.f);
        return origin+(target-origin)*(t*t*(3.f-2.f*t));
    }
public:
    float gain(int level,int64_t now,bool continuous){
        const float end=eyeShift(level,10000);
        if(!continuous || !end || !target || now<start){
            origin=target=end;
            start=now;
            return 1.f;
        }
        if(target!=end){
            origin=at(now);
            target=end;
            start=now;
        }
        return at(now)/end;
    }
};

// Cap tracked scene shift at 0.048 after scene/confidence scaling.
// The eye shaders separately bound horizontal head displacement.
inline float sceneShift(float base,float scale,bool tracked){
    const float shift=base*scale;
    return tracked?std::min(shift,.048f):shift;
}

// Comfortable nonlinear disparity offset compression (C1-continuous at both knees,
// strictly monotonic with derivative in (0, 1] so the inverse warp stays contractive).
// Preserves 100% linear 3D pop in midground/normal foreground [-0.20, +0.28] while
// softly compressing extreme near protrusion and far divergence into Panum's fusion zone.
inline float comfortableDisparityOffset(float rawOffset,float absShift){
    constexpr float kFarKnee=0.20f;
    constexpr float kFarHeadroom=0.14f;
    constexpr float kNearKnee=0.28f;
    const float t=std::clamp((absShift-0.032f)/0.030f,0.f,1.f);
    const float s=t*t*(3.f-2.f*t);
    const float nearHeadroom=0.22f-0.06f*s;
    if(rawOffset<-kFarKnee){
        const float excess=-rawOffset-kFarKnee;
        return -kFarKnee-kFarHeadroom*excess/(kFarHeadroom+excess);
    }
    if(rawOffset<=kNearKnee) return rawOffset;
    const float excess=rawOffset-kNearKnee;
    return kNearKnee+nearHeadroom*excess/(nearHeadroom+excess);
}

struct StereoProjection {
    float shift,conv,referenceShift;
    // Positive displacement moves a feature to the right in the left eye.
    float leftOffset(float depth) const {
        return shift*comfortableDisparityOffset(depth-.5f-conv,shift);
    }
};

inline float projectionConvergence(float autoConv,int biasMilli,float shift,float width,float distance){
    // The shader subtracts conv. Positive UI steps move the foreground out.
    // Start at the actual automatic plane, even when the far cap is active.
    const float origin=computeSafeConv(autoConv,shift,width,distance);
    const float adjusted=origin-std::clamp(biasMilli,-30,30)*.001f;
    return computeSafeConv(adjusted,shift,width,distance);
}

inline StereoProjection stereoProjection(int strength,int baseline,int spaceDepth,float sceneScale,
                                         float autoConv,int biasMilli,float width,float distance,bool tracked,
                                         float levelGain=1.f){
    const float base=computeFovSafeShift(baseStereoShift(strength,baseline,spaceDepth)*levelGain,width,distance);
    const float shift=sceneShift(base,sceneScale,tracked);
    return {shift,projectionConvergence(autoConv,biasMilli,shift,width,distance),sceneShift(base,1.f,tracked)};
}

// Dynamic Cinema Floating Stereo Window excess (0 when background or well inside frame).
// Prevents VR Stereo Window Violation when near-protruding foreground (effDisp > 0)
// touches the outer eye border (left border in left eye, right border in right eye).
inline float floatingWindowExcess(float uvX,int eye,float absShift,float effDisp){
    const float fwMargin=absShift*std::max(0.f,effDisp);
    const float borderDist=(eye==0)?uvX:(1.f-uvX);
    return std::max(0.f,fwMargin-borderDist);
}

// Slew-rate-limited convergence update with deadband to eliminate vergence pumping
// on dark/static scenes while still snapping immediately on scene cuts.
inline float stepConvergence(float current,float target,bool hasHistory,bool sceneCut,
                             float alpha=0.08f,float deadband=0.002f,float maxStep=0.0045f){
    if(!std::isfinite(target)) return std::isfinite(current)?std::clamp(current,0.04f,0.28f):0.08f;
    target=std::clamp(target,0.04f,0.28f);
    if(!hasHistory||sceneCut||!std::isfinite(current)) return target;
    const float diff=target-current;
    if(std::abs(diff)<=deadband) return current;
    const float step=std::clamp(alpha*diff,-maxStep,maxStep);
    return std::clamp(current+step,0.04f,0.28f);
}

// Active (non-letterbox / non-pillarbox) frame bounds in depth-map pixel coordinates.
struct ActiveFrameRect {
    int x0=0,y0=0,x1=0,y1=0;
    bool hasLetterbox=false;
    bool hasPillarbox=false;
    int width() const { return std::max(0,x1-x0); }
    int height() const { return std::max(0,y1-y0); }
    bool valid() const { return x1>x0&&y1>y0; }
};

// Fast (<0.05 ms) black-bar detector on RGBA depth-input buffer.
// Excludes cinemascope letterbox / 4:3 pillarbox bars from depth percentile normalization
// so solid black bars never crush dark-scene dynamic range or trigger depth breathing.
inline ActiveFrameRect detectActiveFrameRGBA(const uint8_t* rgba,int w,int h){
    ActiveFrameRect full{0,0,w,h,false,false};
    if(!rgba||w<16||h<16) return full;

    constexpr int kBarRgbThresh=18;       // TV-range black (16) + codec noise margin
    constexpr int kSignalRgbThresh=26;    // Minimum interior signal to avoid cropping fade-to-black
    constexpr int kMinBarPx=4;
    const int maxCropY=std::max(0,(h*22)/100);
    const int maxCropX=std::max(0,(w*22)/100);
    const int stepX=std::max(1,w/64);
    const int stepY=std::max(1,h/48);

    auto bounds=[&](int extent,int limit,int samples,auto signal,int& first,int& end){
        auto dark=[&](int i){return 100*signal(i)<=samples*6;};
        first=0;
        end=extent;
        while(first<limit && dark(first)) ++first;
        while(end>extent-limit && dark(end-1)) --end;
        // A night sky or a shadow on just one side is not a pair of bars.
        if(first<kMinBarPx || extent-end<kMinBarPx){first=0;end=extent;return;}
#ifdef PILI_HYBRID_518
        // A logo or an outlined subtitle can interrupt the dark run. Cutting
        // through the lettering leaves half of it at zero disparity. Only
        // extend across marks if black resumes on both sides and the
        // picture edges agree to within one cell. Start the paired search
        // at the longer dark run (minus that tolerance). An entire line of
        // text can cover more samples than the picture edge itself.
        if(w==518 && h==294){
            const int inset=std::max(first,extent-end)-1;
            int lo=std::max(first,inset),hi=std::min(end,extent-inset);
            while(lo<limit && signal(lo)*2<samples) ++lo;
            while(hi>extent-limit && signal(hi-1)*2<samples) --hi;
            if((lo==first && hi==end) || lo==limit || hi==extent-limit ||
               std::abs(lo-(extent-hi))>1)return;
            for(int i=0;i<kMinBarPx;++i)
                if(!dark(lo-1-i) || !dark(hi+i))return;
            first=lo;
            end=hi;
        }
#endif
    };
    auto rowSignal=[&](int y){
        const uint8_t* row=rgba+size_t(y)*size_t(w)*4;
        int nonBlack=0;
        for(int x=0;x<w;x+=stepX){
            const uint8_t* q=row+size_t(x)*4;
            const int mx=std::max(int(q[0]),std::max(int(q[1]),int(q[2])));
            if(mx>kBarRgbThresh) ++nonBlack;
        }
        return nonBlack;
    };

    int y0,y1;
    bounds(h,maxCropY,(w+stepX-1)/stepX,rowSignal,y0,y1);

    auto columnSignal=[&](int x){
        int nonBlack=0;
        for(int y=y0;y<y1;y+=stepY){
            const uint8_t* q=rgba+(size_t(y)*size_t(w)+size_t(x))*4;
            const int mx=std::max(int(q[0]),std::max(int(q[1]),int(q[2])));
            if(mx>kBarRgbThresh) ++nonBlack;
        }
        return nonBlack;
    };

    int x0,x1;
    bounds(w,maxCropX,(y1-y0+stepY-1)/stepY,columnSignal,x0,x1);

    // Require minimum active area (>=55% width and height) and real interior brightness.
    if((x1-x0)*100<w*55 || (y1-y0)*100<h*55) return full;
    if(x0==0 && y0==0 && x1==w && y1==h) return full;

    int interiorMax=0;
    for(int y=y0;y<y1;y+=std::max(1,(y1-y0)/16)){
        const uint8_t* row=rgba+size_t(y)*size_t(w)*4;
        for(int x=x0;x<x1;x+=std::max(1,(x1-x0)/16)){
            const uint8_t* q=row+size_t(x)*4;
            interiorMax=std::max(interiorMax,std::max(int(q[0]),std::max(int(q[1]),int(q[2]))));
        }
    }
    if(interiorMax<kSignalRgbThresh) return full;

    ActiveFrameRect out{x0,y0,x1,y1,(y0>0||y1<h),(x0>0||x1<w)};
    return out;
}

enum class ContentPreset : int { Standard = 0, Anime = 1 };
struct DisparityPreset {
    float reliefGain = 0.22f;       // Local r=7 cliff-suppressed relief boost
    float sCurveGain = 0.35f;       // Midground cubic S-curve separation
    float chromaTrustScale = 1.0f;  // Color-edge snap trust in guidedRGB (softened for cel-shading)
    float depthScale = 1.0f;        // Global depth contrast multiplier in [0.5..1.0]
    static constexpr DisparityPreset standard() { return {0.22f, 0.35f, 1.0f, 1.0f}; }
    static constexpr DisparityPreset anime()    { return {0.06f, 0.12f, 0.40f, 0.88f}; }
    static constexpr DisparityPreset forContent(ContentPreset p) {
        return p == ContentPreset::Anime ? anime() : standard();
    }
    static constexpr DisparityPreset fromInt(int v) {
        return v == int(ContentPreset::Anime) ? anime() : standard();
    }
};

// Work in normalized inverse depth. The two eyes share a single surface,
// so their displacements remain equal and opposite at every output pixel.
struct Disparity {
    std::vector<float> surface,upper,clean,refined;
    // Reusable per-instance scratch buffers (thread-safe, zero per-frame allocations).
    std::vector<float> gL,gMeanP,gCorrL,gCorrLP,gA,gBcoef,gMA,gMB,gTmp,gBoxTmp,gRowSum;
    std::vector<float> remCopy,protBuf;
    std::vector<float> narrowRowTmp;
    std::vector<int> narrowDq,narrowPos;

    // Horizontal-memory-order separable box mean (cache-friendly, thread-safe).
    void boxMean(const float* in,float* out,int w,int h,int r){
        if(!in||!out||w<=0||h<=0||r<0) return;
        const size_t n=size_t(w)*size_t(h);
        if(r==0){if(in!=out) std::copy_n(in,n,out);return;}
        gBoxTmp.resize(n);
        const float inv=1.f/float(2*r+1);
        for(int y=0;y<h;y++){
            const float* row=in+size_t(y)*w;
            float* dst=gBoxTmp.data()+size_t(y)*w;
            float sum=0.f;
            for(int k=-r;k<=r;k++) sum+=row[k<0?0:(k>=w?w-1:k)];
            for(int x=0;x<std::min(r+1,w);x++){
                dst[x]=sum*inv;
                const int rm=x-r<0?0:x-r;
                const int ad=x+r+1>=w?w-1:x+r+1;
                sum+=row[ad]-row[rm];
            }
            for(int x=r+1;x<w-r-1;x++){
                dst[x]=sum*inv;
                sum+=row[x+r+1]-row[x-r];
            }
            for(int x=std::max(r+1,w-r-1);x<w;x++){
                dst[x]=sum*inv;
                const int rm=x-r<0?0:x-r;
                const int ad=x+r+1>=w?w-1:x+r+1;
                sum+=row[ad]-row[rm];
            }
        }
        gRowSum.assign(size_t(w),0.f);
        float* colSum=gRowSum.data();
        for(int k=-r;k<=r;k++){
            const float* row=gBoxTmp.data()+size_t(k<0?0:(k>=h?h-1:k))*w;
            for(int x=0;x<w;x++) colSum[x]+=row[x];
        }
        for(int y=0;y<h;y++){
            float* dst=out+size_t(y)*w;
            for(int x=0;x<w;x++) dst[x]=colSum[x]*inv;
            const int rm=y-r<0?0:y-r;
            const int ad=y+r+1>=h?h-1:y+r+1;
            const float* rRow=gBoxTmp.data()+size_t(rm)*w;
            const float* aRow=gBoxTmp.data()+size_t(ad)*w;
            for(int x=0;x<w;x++) colSum[x]+=aRow[x]-rRow[x];
        }
    }

    // Specialized unrolled 5-tap separable box mean (r=2) for guidedRGB:
    // zero sliding-window drift and fully auto-vectorizable on ARM64 NEON.
    void boxMeanR2(const float* in,float* out,int w,int h){
        if(!in||!out||w<=0||h<=0) return;
        if(w<5||h<5){boxMean(in,out,w,h,2);return;}
        const size_t n=size_t(w)*size_t(h);
        gBoxTmp.resize(n);
        constexpr float kInv5=0.2f;
        for(int y=0;y<h;y++){
            const float* __restrict row=in+size_t(y)*w;
            float* __restrict dst=gBoxTmp.data()+size_t(y)*w;
            dst[0]=(row[0]+row[0]+row[0]+row[1]+row[2])*kInv5;
            dst[1]=(row[0]+row[0]+row[1]+row[2]+row[3])*kInv5;
            for(int x=2;x<w-2;x++)
                dst[x]=(row[x-2]+row[x-1]+row[x]+row[x+1]+row[x+2])*kInv5;
            dst[w-2]=(row[w-4]+row[w-3]+row[w-2]+row[w-1]+row[w-1])*kInv5;
            dst[w-1]=(row[w-3]+row[w-2]+row[w-1]+row[w-1]+row[w-1])*kInv5;
        }
        const float* __restrict tmp=gBoxTmp.data();
        for(int y=0;y<h;y++){
            const float* __restrict r0=tmp+size_t(y<2?0:y-2)*w;
            const float* __restrict r1=tmp+size_t(y<1?0:y-1)*w;
            const float* __restrict r2=tmp+size_t(y)*w;
            const float* __restrict r3=tmp+size_t(y+1>=h?h-1:y+1)*w;
            const float* __restrict r4=tmp+size_t(y+2>=h?h-1:y+2)*w;
            float* __restrict dst=out+size_t(y)*w;
            for(int x=0;x<w;x++)
                dst[x]=(r0[x]+r1[x]+r2[x]+r3[x]+r4[x])*kInv5;
        }
    }

    // Unified 3x3 outlier-resistant median filter (single code path for interior & borders).
    static void despike3x3(const float* depth,std::vector<float>& out,int w,int h){
        if(!depth||w<=0||h<=0) return;
        out.resize(size_t(w)*size_t(h));
        for(int y=0;y<h;y++){
            const size_t row=size_t(y)*size_t(w);
            for(int x=0;x<w;x++){
                const size_t i=row+size_t(x);
                const float v=std::isfinite(depth[i])?depth[i]:0.5f;
                float q[8];
                int n=0,farCnt=0;
                if(y>0&&y<h-1&&x>0&&x<w-1){
                    q[0]=depth[i-size_t(w)-1];q[1]=depth[i-size_t(w)];q[2]=depth[i-size_t(w)+1];
                    q[3]=depth[i-1];                   q[4]=depth[i+1];
                    q[5]=depth[i+size_t(w)-1];q[6]=depth[i+size_t(w)];q[7]=depth[i+size_t(w)+1];
                    n=8;
                    for(int k=0;k<8;k++) farCnt+=(std::abs(q[k]-v)>.09f);
                    if(farCnt<5){out[i]=v;continue;}
                }else{
                    for(int oy=-1;oy<=1;oy++){
                        const int ny=y+oy;
                        if(ny<0||ny>=h) continue;
                        for(int ox=-1;ox<=1;ox++){
                            if(!ox&&!oy) continue;
                            const int nx=x+ox;
                            if(nx<0||nx>=w) continue;
                            const float nv=depth[size_t(ny)*size_t(w)+size_t(nx)];
                            q[n++]=nv;
                            farCnt+=(std::abs(nv-v)>.09f);
                        }
                    }
                    if(n<5||farCnt<n-3){out[i]=v;continue;}
                }
                for(int k=1;k<n;k++){
                    const float key=q[k];int j=k-1;
                    while(j>=0&&q[j]>key){q[j+1]=q[j];--j;}
                    q[j+1]=key;
                }
                const float med=q[n/2];
                int near=0;
                for(int k=0;k<n;k++) near+=(std::abs(q[k]-med)<.045f);
                out[i]=(near>=std::max(4,n-3)&&std::abs(v-med)>.09f)?med:v;
            }
        }
    }

    // Two-stage color-aware edge filter:
    //  1) Fast BT.709 Guided Filter (r=2) removes blockiness inside uniform regions.
    //  2) Full-RGB 5-tap joint-bilateral snap aligns isoluminant chroma boundaries
    //     (e.g., red foreground against green background of identical brightness).
    void guidedRGB(const float* __restrict p,const unsigned char* __restrict rgba,std::vector<float>& out,int w,int h,float chromaTrustScale=1.0f){
        if(!p||!rgba||w<=0||h<=0) return;
        const size_t n=size_t(w)*size_t(h);
        constexpr float eps=.0010f;
        gL.resize(n);gMeanP.resize(n);gCorrL.resize(n);gCorrLP.resize(n);
        gA.resize(n);gBcoef.resize(n);gMA.resize(n);gMB.resize(n);gTmp.resize(n);
        constexpr float kInv255=1.f/255.f;
        // Fused pass: compute luma, luma^2, and luma*p together (cuts 2 full-frame passes).
        for(size_t i=0;i<n;i++){
            const unsigned char* q=rgba+i*4;
            const float L=(0.2126f*q[0]+0.7152f*q[1]+0.0722f*q[2])*kInv255;
            const float pv=p[i];
            gL[i]=L;
            gCorrL[i]=L*L;
            gCorrLP[i]=L*pv;
        }
        boxMeanR2(gL.data(),gTmp.data(),w,h);
        boxMeanR2(p,gMeanP.data(),w,h);
        boxMeanR2(gCorrL.data(),gCorrL.data(),w,h);
        boxMeanR2(gCorrLP.data(),gCorrLP.data(),w,h);
        for(size_t i=0;i<n;i++){
            const float mL=gTmp[i],mP=gMeanP[i];
            const float var=std::max(0.f,gCorrL[i]-mL*mL);
            const float cov=gCorrLP[i]-mL*mP;
            const float a=cov/(var+eps);
            gA[i]=a;
            gBcoef[i]=mP-a*mL;
        }
        boxMeanR2(gA.data(),gMA.data(),w,h);
        boxMeanR2(gBcoef.data(),gMB.data(),w,h);
        for(size_t i=0;i<n;i++) gTmp[i]=std::clamp(gMA[i]*gL[i]+gMB[i],0.f,1.f);

        // Stage 2: RGB joint-bilateral snap (4x fewer RGB distance ops via symmetric
        // dR/dD caching into gMA/gMB + precomputed blend value v[i] into gBcoef).
        out.resize(n);
        constexpr float kInv255Sq=kInv255*kInv255;
        auto rgbDist2=[&](size_t a,size_t b)->float{
            const unsigned char* qa=rgba+a*4;
            const unsigned char* qb=rgba+b*4;
            const int dr=int(qa[0])-int(qb[0]);
            const int dg=int(qa[1])-int(qb[1]);
            const int db=int(qa[2])-int(qb[2]);
            return float(dr*dr+dg*dg+db*db)*kInv255Sq;
        };
        float* __restrict dRbuf=gMA.data();
        float* __restrict dDbuf=gMB.data();
        float* __restrict vBuf=gBcoef.data();
        for(int y=0;y<h;y++){
            const size_t row=size_t(y)*size_t(w);
            const size_t yd=size_t(y+1<h?y+1:h-1)*size_t(w);
            const unsigned char* __restrict pRow=rgba+row*4;
            const unsigned char* __restrict pDown=rgba+yd*4;
            for(int x=0;x<w-1;x++){
                const unsigned char* qa=pRow+size_t(x)*4;
                const unsigned char* qr=qa+4;
                const unsigned char* qd=pDown+size_t(x)*4;
                const int dr1=int(qa[0])-int(qr[0]),dg1=int(qa[1])-int(qr[1]),db1=int(qa[2])-int(qr[2]);
                const int dr2=int(qa[0])-int(qd[0]),dg2=int(qa[1])-int(qd[1]),db2=int(qa[2])-int(qd[2]);
                dRbuf[row+size_t(x)]=float(dr1*dr1+dg1*dg1+db1*db1)*kInv255Sq;
                dDbuf[row+size_t(x)]=float(dr2*dr2+dg2*dg2+db2*db2)*kInv255Sq;
            }
            const size_t last=row+size_t(w-1);
            dRbuf[last]=0.f;
            dDbuf[last]=rgbDist2(last,yd+size_t(w-1));
        }
        constexpr float kInvEdge=1.f/0.12f;
        const float trustScale=std::clamp(chromaTrustScale,0.f,1.f);
        for(int y=0;y<h;y++){
            const size_t row=size_t(y)*size_t(w);
            const size_t yu=size_t(std::max(0,y-1))*size_t(w);
            for(int x=0;x<w;x++){
                const size_t i=row+size_t(x);
                const float dL=x>0?dRbuf[i-1]:0.f;
                const float dR=dRbuf[i];
                const float dU=y>0?dDbuf[yu+size_t(x)]:0.f;
                const float dD=dDbuf[i];
                const float maxColorEdge=std::max(std::max(dL,dR),std::max(dU,dD));
                const float trust=std::clamp((maxColorEdge-0.035f)*kInvEdge,0.f,1.f)*trustScale;
                const float g=gTmp[i];
                vBuf[i]=g+trust*(p[i]-g);
            }
        }
        auto fastExpNeg=[](float x)->float{
            return 1.f/(1.f+x+0.5f*x*x+0.166667f*x*x*x);
        };
        for(int y=0;y<h;y++){
            const size_t row=size_t(y)*size_t(w);
            const size_t yu=size_t(std::max(0,y-1))*size_t(w),yd=size_t(std::min(h-1,y+1))*size_t(w);
            for(int x=0;x<w;x++){
                const size_t i=row+size_t(x);
                const size_t xl=row+size_t(std::max(0,x-1)),xr=row+size_t(std::min(w-1,x+1));
                const float dL=x>0?dRbuf[i-1]:0.f;
                const float dR=dRbuf[i];
                const float dU=y>0?dDbuf[yu+size_t(x)]:0.f;
                const float dD=dDbuf[i];
                const float wL=fastExpNeg(dL*28.f),wR=fastExpNeg(dR*28.f);
                const float wU=fastExpNeg(dU*28.f)*0.7f,wD=fastExpNeg(dD*28.f)*0.7f;
                const float num=vBuf[i]+wL*vBuf[xl]+wR*vBuf[xr]+wU*vBuf[yu+size_t(x)]+wD*vBuf[yd+size_t(x)];
                const float den=1.f+wL+wR+wU+wD;
                out[i]=std::clamp(num/den,0.f,1.f);
            }
        }
    }

    // Shared with the depth-map preview shader, which undoes remap() so the
    // 3D preview keeps the same 0=far,1=near scale as the 2D one.
    static constexpr float Exponent=1.08f;
    static float remap(float depth,float /*space*/=1.f){
        static constexpr int kLutN=1024;
        static const struct PowLut {
            float v[kLutN+1];
            PowLut(){ for(int i=0;i<=kLutN;i++) v[i]=.5f+.5f*std::pow(float(i)/float(kLutN),Exponent); }
        } lut;
        if(!std::isfinite(depth)) return 0.5f;
        const float t=std::clamp(depth,0.f,1.f)*float(kLutN);
        const int idx=std::clamp(int(t),0,kLutN);
        if(idx>=kLutN) return 1.f;
        const float f=t-float(idx);
        return std::clamp(lut.v[idx]+f*(lut.v[idx+1]-lut.v[idx]),0.f,1.f);
    }
    static float unmap(float disparity,float /*space*/=1.f){
        if(!std::isfinite(disparity)) return 0.f;
        const float t=std::clamp(disparity*2.f-1.f,0.f,1.f);
        return std::pow(t,1.f/Exponent);
    }

    // Prepare the slope-bounded disparity surface for continuous inverse-warp rendering.
    static constexpr float kLipDx=0.42f, kLipDy=0.52f, kLipDxShift=42.f, kLipDyShift=52.f;
    // Match disparity_gpu.h. At a silhouette, the upper envelope extends
    // onto the background. Fade that excess quadratically near its toe.
    // Both partial derivatives are in [0,1] and sum to one, so combining
    // the two bounded surfaces cannot increase either slope bound.
    static float combineEnvelopes(float upper,float lower){
        constexpr float knee=0.42f;
        const float gap=std::max(0.f,upper-lower);
        const float t=std::min(gap,knee);
        return lower+(gap-t)+t*t*(0.5f/knee);
    }
    // Multi-scale bilateral window radii scaled to the 1-sided Lipschitz ramp width
    // (0.25/dx). Tight mults {1.00, 1.32, 1.65, 1.98} keep windows narrow enough to
    // reject wide torsos while confirming narrow limb plateaus without vertical
    // shear or halo wobble.
    static constexpr float kNarrowLiftGain = 0.68f;
    static void narrowProtectRadii(float dx,int w,int outR[4]){
        const float rLip=0.25f/std::max(dx,1.e-6f);
        constexpr float kMults[4]={1.00f,1.32f,1.65f,1.98f};
        const int maxR=std::min(40,std::max(2,(w-1)/4));
        for(int k=0;k<4;k++){
            outR[k]=std::clamp(int(std::lround(rLip*kMults[k])),2,maxR);
        }
    }
    static float smoothGate(float e0,float e1,float x){
        const float t=std::clamp((x-e0)/(e1-e0),0.f,1.f);
        return t*t*(3.f-2.f*t);
    }
    static float smoothTopHat(float th){
        return smoothGate(0.055f,0.13f,th);
    }
    // O(W) sliding-window minimum and argmin over [x-r, x] (reverse=false) or
    // [x, x+r] (reverse=true) via one forward monotonic deque on the mapped index.
    // Ties keep the largest virtual index j (closest window extremum), so on flat
    // background argmin picks the innermost background pixel adjacent to foreground.
    static void minWindowRow(const float* __restrict src,float* __restrict minOut,int* __restrict posOut,
                             int w,int r,bool reverse,std::vector<int>& dq){
        int head=0,tail=0;
        for(int j=0;j<w;j++){
            const int x=reverse?(w-1-j):j;
            const float v=src[x];
            while(tail>head){
                const int back=reverse?(w-1-dq[tail-1]):dq[tail-1];
                if(src[back]<v) break;
                --tail;
            }
            dq[tail++]=j;
            const int lo=j-r;
            while(head<tail&&dq[head]<lo) ++head;
            const int best=reverse?(w-1-dq[head]):dq[head];
            minOut[x]=src[best];
            posOut[x]=best;
        }
    }
    static float rgbDist2Norm(const unsigned char* rgba,int a,int b){
        constexpr float kInv255Sq=1.f/(255.f*255.f);
        const unsigned char* qa=rgba+size_t(a)*4;
        const unsigned char* qb=rgba+size_t(b)*4;
        const int dr=int(qa[0])-int(qb[0]);
        const int dg=int(qa[1])-int(qb[1]);
        const int db=int(qa[2])-int(qb[2]);
        return float(dr*dr+dg*dg+db*db)*kInv255Sq;
    }
    // O(W*H) bilateral adaptive narrow-foreground protection. Per scale r, a pixel
    // qualifies only when BOTH [x-r, x] and [x, x+r] drop below d by a symmetric cliff
    // height biDrop=min(dropL,dropR) (smoothGate(0.40,0.80) on sym suppresses one-sided
    // cliffs and asymmetric overlaps). Scale weights combine by max (not mean) so the
    // limb rim keeps full weight. A non-skirt gate (1-smoothGate on local slope plus
    // smooth skirt gate) rejects transition ramps, and optional RGB distance to
    // 3-tap smoothed background anchors around posL/posR rejects color-ambiguous
    // bumps. Final LipUpper horizontal +
    // vertical pass and pointwise max(surf, protBuf) + border cone clamp preserve
    // strict (dx, dy) Lipschitz bounds everywhere. Zero heap realloc after warmup.
    void narrowProtectStage(const float* remCopy,float* surf,int width,int height,float dx,float dy,
                            const unsigned char* guide=nullptr,float liftGain=kNarrowLiftGain){
        if(!remCopy||!surf||width<=0||height<=0) return;
        const size_t nPix=size_t(width)*size_t(height);
        int rads[4];
        narrowProtectRadii(dx,width,rads);
        protBuf.resize(nPix);
        narrowRowTmp.resize(size_t(width)*3u);
        narrowPos.resize(size_t(width)*2u);
        narrowDq.resize(size_t(width));
        float* minL=narrowRowTmp.data();
        float* minR=minL+width;
        float* wAcc=minR+width;
        int* posL=narrowPos.data();
        int* posR=posL+width;
        for(int y=0;y<height;y++){
            const size_t row=size_t(y)*size_t(width);
            const float* __restrict srcRow=remCopy+row;
            for(int x=0;x<width;x++) wAcc[x]=0.f;
            for(int m=0;m<4;m++){
                const int r=rads[m];
                minWindowRow(srcRow,minL,posL,width,r,false,narrowDq);
                minWindowRow(srcRow,minR,posR,width,r,true,narrowDq);
                for(int x=0;x<width;x++){
                    const float d=srcRow[x];
                    const float dropL=std::max(0.f,d-minL[x]);
                    const float dropR=std::max(0.f,d-minR[x]);
                    const float biDrop=std::min(dropL,dropR);
                    const float sym=biDrop/std::max(std::max(dropL,dropR),1.e-4f);
                    float w=smoothTopHat(biDrop)*smoothGate(0.40f,0.80f,sym);
                    if(guide){
                        const unsigned char* cur=guide+(row+size_t(x))*4u;
                        auto anchorDist2=[&](int ax){
                            const unsigned char* p0=guide+(row+size_t(std::clamp(ax-1,0,width-1)))*4u;
                            const unsigned char* p1=guide+(row+size_t(std::clamp(ax,0,width-1)))*4u;
                            const unsigned char* p2=guide+(row+size_t(std::clamp(ax+1,0,width-1)))*4u;
                            float d2=0.f;
                            for(int c=0;c<3;c++){
                                const float a=(0.25f*p0[c]+0.50f*p1[c]+0.25f*p2[c])/255.f;
                                const float diff=cur[c]/255.f-a;
                                d2+=diff*diff;
                            }
                            return d2;
                        };
                        const float d2L=anchorDist2(posL[x]);
                        const float d2R=anchorDist2(posR[x]);
                        w*=smoothGate(0.018f,0.085f,std::min(d2L,d2R));
                    }
                    wAcc[x]=std::max(wAcc[x],w);
                }
            }
            float* __restrict dstRow=protBuf.data()+row;
            const float* __restrict baseRow=surf+row;
            for(int x=0;x<width;x++){
                const float d=srcRow[x];
                const float dl=srcRow[x>0?x-1:0];
                const float dr=srcRow[x<width-1?x+1:width-1];
                const float localSlope=std::max(std::abs(d-dl),std::abs(dr-d));
                const float rampW=1.f-smoothGate(0.025f,0.075f,localSlope);
                const float skirtW=smoothGate(-0.045f,-0.008f,d-std::max(dl,dr));
                const float alpha=wAcc[x]*rampW*skirtW;
                const float sb=baseRow[x];
                dstRow[x]=sb+liftGain*alpha*std::max(0.f,d-sb);
            }
            for(int x=1;x<width;x++) dstRow[x]=std::max(dstRow[x],dstRow[x-1]-dx);
            for(int x=width-2;x>=0;x--) dstRow[x]=std::max(dstRow[x],dstRow[x+1]-dx);
        }
        for(size_t i=size_t(width);i<nPix;i++) protBuf[i]=std::max(protBuf[i],protBuf[i-size_t(width)]-dy);
        for(int x=0;x<width;x++){
            const size_t i=size_t(height-1)*size_t(width)+size_t(x);
            const float room=dx*std::min(x,width-1-x);
            surf[i]=std::clamp(std::max(surf[i],protBuf[i]),.5f-room,.5f+room);
        }
        for(int y=height-2;y>=0;y--){
            const size_t row=size_t(y)*size_t(width);
            for(int x=0;x<width;x++){
                const size_t i=row+size_t(x);
                protBuf[i]=std::max(protBuf[i],protBuf[i+size_t(width)]-dy);
                const float room=dx*std::min(x,width-1-x);
                surf[i]=std::clamp(std::max(surf[i],protBuf[i]),.5f-room,.5f+room);
            }
        }
    }
    // Grayscale reconstruction by dilation along the epipolar line. A peak
    // must have horizontal support on both sides, then its supported depth
    // can extend back to the silhouette, but never across a deeper valley.
    // For a rectangular object of width w this limits the extra disparity
    // to about kWidthFraction * w (both eyes together), uniformly across it.
    // No scene histogram, connected-component threshold or running gain.
    static constexpr float kWidthFraction=0.24f;
    // A width cap inversely proportional to the requested shift cancels
    // the strength control for small subjects. Share the gain equally
    // in log space between silhouette protection and stereo projection.
    // Use at most the nominal Standard shift for reconstruction support.
    // The projector applies the requested shift to that camera surface.
    static float projectedSupportShift(float shift){
        const float standard=eyeShift(2,10000);
        return std::min(shift,standard);
    }
    // The width of a connected region can jump from one scanline to
    // another when two silhouettes join. Allow physical changes in the
    // input, but limit the extra shear caused by the width correction.
    static constexpr float kShapeSlope=kWidthFraction*.25f;
    static void regularizeRows(const float* mask,float* layer,int w,int h,float dy){
        const size_t n=size_t(w)*h;
        for(size_t i=w;i<n;++i)
            layer[i]=std::min(layer[i],layer[i-w]+dy+std::abs(mask[i]-mask[i-w]));
        for(size_t i=n-w;i>0;){
            --i;
            layer[i]=std::min(layer[i],layer[i+w]+dy+std::abs(mask[i]-mask[i+w]));
        }
    }
    static void seedRow(const float* mask,float* marker,int w,float step){
        marker[0]=mask[0];
        for(int x=1;x<w;++x) marker[x]=std::min(mask[x],marker[x-1]+step);
        for(int x=w-2;x>=0;--x) marker[x]=std::min(marker[x],marker[x+1]+step);
    }
    static void reconstructRow(const float* mask,const float* marker,float* dst,int w){
        dst[0]=marker[0];
        for(int x=1;x<w;++x) dst[x]=std::max(marker[x],std::min(mask[x],dst[x-1]));
        for(int x=w-2;x>=0;--x) dst[x]=std::max(dst[x],std::min(mask[x],dst[x+1]));
    }
    const float* prepare(const float* depth,int width,int height,float shift,float aspect=16.f/9,float space=1.f,const unsigned char* guide=nullptr,DisparityPreset preset=DisparityPreset::standard()){
        if(!depth||width<=0||height<=0||!std::isfinite(shift)||shift<=0.f) return depth;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(width)/float(std::max(1,height));
        const size_t nPix=size_t(width)*size_t(height);
        surface.resize(nPix);
        upper.resize(nPix);

        despike3x3(depth,clean,width,height);
        const float* source=clean.data();
        if(guide){
            guidedRGB(clean.data(),guide,refined,width,height,preset.chromaTrustScale);
            source=refined.data();
        }

        // Cliff-suppressed local relief (r=7): boosts small interior detail
        // while suppressing relief at silhouette cliffs to avoid concave moats.
        gTmp.resize(nPix);
        boxMean(source,gTmp.data(),width,height,7);
        for(size_t i=0;i<nPix;i++){
            const int x=int(i%size_t(width)),y=int(i/size_t(width));
            const float v=std::isfinite(source[i])?source[i]:0.5f;
            const float m=std::isfinite(gTmp[i])?gTmp[i]:v;
            const float detail=v-m;
            const float tCliff=std::clamp((std::abs(detail)-0.035f)*(1.f/0.070f),0.f,1.f);
            const float cliffKeep=1.f-tCliff*tCliff*(3.f-2.f*tCliff);
            // Suppress relief across wide edge halos (e.g. 518 R1) using local +/-2 cross span
            // while preserving small interior surface detail.
            auto tap=[&](int tx,int ty){
                const float s=source[size_t(std::clamp(ty,0,height-1))*size_t(width)+size_t(std::clamp(tx,0,width-1))];
                return std::isfinite(s)?s:v;
            };
            const float vL2=tap(x-2,y),vR2=tap(x+2,y),vU2=tap(x,y-2),vD2=tap(x,y+2);
            const float hRamp=((v-vL2)*(vR2-v)>0.f)?std::min(std::abs(v-vL2),std::abs(vR2-v)):0.f;
            const float vRamp=((v-vU2)*(vD2-v)>0.f)?std::min(std::abs(v-vU2),std::abs(vD2-v)):0.f;
            const float span=std::max(hRamp,vRamp);
            const float tHalo=std::clamp((span-0.06f)*(1.f/0.10f),0.f,1.f);
            const float haloKeep=1.f-tHalo*tHalo*(3.f-2.f*tHalo);
            float r=std::clamp(v+preset.reliefGain*detail*cliffKeep*haloKeep,0.f,1.f);
            // Gentle midground S-curve (smooth cubic) widens front/back separation
            // without clipping near/far plateaus or exceeding safe Panum disparity.
            const float c=r-0.5f;
            r=std::clamp(r+preset.sCurveGain*c*(0.25f-c*c),0.f,1.f);
            surface[i]=r;
        }
        source=surface.data();

        // Tighter foldover-safe binocular shear bounds (dx <= 0.42, dy <= 0.52):
        // bound the inverse iteration and limit the transition
        // width around small foreground subjects.
        const float dx=std::min(kLipDx,kLipDxShift*shift)/(shift*width);
        const float dy=std::min(kLipDy,kLipDyShift*shift)/(shift*height*aspect);
        const float halfLimit=std::min(.5f,.068f/std::max(shift,1.e-6f));

        remCopy.resize(nPix);
        const float support=projectedSupportShift(shift);
        for(int y=0;y<height;y++){
            const size_t row=size_t(y)*size_t(width);
            for(int x=0;x<width;x++){
                const size_t i=row+size_t(x);
                float d=remap(source[i],space);
                if(d>0.5f) d=0.5f+(d-0.5f)*preset.depthScale;
                d=std::clamp(d,.5f-halfLimit,.5f+halfLimit);
                surface[i]=d;
            }
            seedRow(surface.data()+row,upper.data()+row,width,kWidthFraction/(support*width));
        }
        regularizeRows(surface.data(),upper.data(),width,height,kShapeSlope/(support*height*aspect));
        for(int y=0;y<height;++y){
            const size_t row=size_t(y)*size_t(width);
            reconstructRow(surface.data()+row,upper.data()+row,remCopy.data()+row,width);
            for(int x=0;x<width;++x) upper[row+x]=surface[row+x]=remCopy[row+x];
        }
        for(int y=0;y<height;++y){
            const size_t row=size_t(y)*size_t(width);
            for(int x=1;x<width;x++){
                const size_t i=row+size_t(x);
                upper[i]=std::max(upper[i],upper[i-1]-dx);
                surface[i]=std::min(surface[i],surface[i-1]+dx);
            }
            for(int x=width-2;x>=0;x--){
                const size_t i=row+size_t(x);
                upper[i]=std::max(upper[i],upper[i+1]-dx);
                surface[i]=std::min(surface[i],surface[i+1]+dx);
            }
        }
        for(size_t i=size_t(width);i<nPix;i++){
            upper[i]=std::max(upper[i],upper[i-size_t(width)]-dy);
            surface[i]=std::min(surface[i],surface[i-size_t(width)]+dy);
        }
        for(int y=height-2;y>=0;y--){
            const size_t row=size_t(y)*size_t(width);
            for(int x=0;x<width;x++){
                const size_t i=row+size_t(x);
                upper[i]=std::max(upper[i],upper[i+size_t(width)]-dy);
                surface[i]=std::min(surface[i],surface[i+size_t(width)]+dy);
            }
        }
        for(size_t row=0;row<nPix;row+=size_t(width)){
            for(int x=0;x<width;x++){
                const size_t i=row+size_t(x);
                const float room=dx*std::min(x,width-1-x);
                surface[i]=std::clamp(combineEnvelopes(upper[i],surface[i]),.5f-room,.5f+room);
            }
        }

        // Adaptive bilateral narrow-foreground plateau protection: only symmetric
        // two-sided narrow cliffs (non-skirt, RGB-confirmed when guide is available)
        // are lifted toward remCopy via LipUpper(P). Pointwise max of two (dx, dy)-
        // Lipschitz surfaces strictly preserves both slope bounds everywhere.
        narrowProtectStage(remCopy.data(),surface.data(),width,height,dx,dy,guide,
                           kNarrowLiftGain);
        return surface.data();
    }

    // Compute p5/p50/p95 binocular total disparity (% of eye width) accounting for
    // the convergence plane and border cone.
    struct DisparityMetrics {
        float p5Pct=0.f,p50Pct=0.f,p95Pct=0.f,spanPct=0.f;
    };
    static DisparityMetrics measure(const float* surf,int width,int height,float shift,float convBase,size_t surfSize=0){
        DisparityMetrics m{};
        if(!surf||width<=0||height<=0||shift<=0.f) return m;
        const size_t need=size_t(width)*size_t(height);
        if(surfSize>0&&surfSize<need) return m;
        int bins[512]{};
        int64_t total=0;
        const int x0=width/20,x1=width-x0;
        for(int y=0;y<height;y+=2){
            for(int x=x0;x<x1;x+=2){
                const float d=surf[size_t(y)*size_t(width)+size_t(x)];
                const float dispPct=2.f*shift*comfortableDisparityOffset(d-.5f-convBase,shift)*100.f;
                if(!std::isfinite(dispPct)) continue;
                // Range [-10%, +10%] covers the full +/-9% halfLimit without bin[511] clipping.
                const int idx=int(std::clamp(std::floor((dispPct+10.f)*(512.f/20.f)),0.f,511.f));
                bins[idx]++;
                total++;
            }
        }
        if(total==0) return m;
        auto pct=[&](int p)->float{
            int64_t acc=0;
            const int64_t target=std::max<int64_t>(1,(total*p+99)/100);
            for(int i=0;i<512;i++){
                acc+=bins[i];
                if(acc>=target) return ((float(i)+0.5f)/512.f)*20.f-10.f;
            }
            return 10.f;
        };
        m.p5Pct=pct(5);m.p50Pct=pct(50);m.p95Pct=pct(95);
        m.spanPct=m.p95Pct-m.p5Pct;
        return m;
    }
};

// Average an interval of ranks rather than a single quantile. A subject
// covering 19% then 21% of the picture must not flip the whole p80 anchor.
inline float stereoBandMean(const int (&counts)[512],int count,int low,int high){
    const int a=count*low/100,b=std::max(a+1,count*high/100);
    int pos=0;
    double sum=0.;
    for(int k=0;k<512 && pos<b;++k){
        const int end=pos+counts[k];
        sum+=double(k)*std::max(0,std::min(end,b)-std::max(pos,a));
        pos=end;
    }
    return float(sum/(b-a));
}

struct StereoScene {
    float conv=.14f,scale=1.f;

    // Relative inverse depth describes the framing, not metric subject
    // distance. Avoid over-expanding a close-up or fast camera motion.
    void update(float mid,float front,float range,float motion,bool reset){
        const float close=Disparity::smoothGate(.50f,.80f,mid);
        const float speed=reset?0.f:Disparity::smoothGate(.12f,.55f,motion);
        const float targetScale=std::clamp(.88f+.26f*range-.035f*close-.04f*speed,.90f,1.12f);
        const float anchor=.55f*mid+.45f*front;
        const float targetConv=std::clamp((Disparity::remap(anchor)-.5f)*.92f,.13f,.26f);
        // Slow down drift on pans. A real edit adopts the new values
        // together, including a cut reported late by temporal stabilization.
        const float follow=1.f-.70f*speed;
        conv=stepConvergence(conv,targetConv,!reset,reset,.08f*follow,.0035f+.004f*speed,.0045f*follow);
        // Scale also moves the apparent screen plane, especially when
        // convergence is limited. Avoid pumping on small histogram changes.
        const float delta=targetScale-scale;
        const float response=.05f*Disparity::smoothGate(.0025f,.0085f,std::abs(delta));
        scale=reset?targetScale:scale+std::clamp(response*delta,-.003f,.003f);
    }
};
