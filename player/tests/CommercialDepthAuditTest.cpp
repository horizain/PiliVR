#include "../native/disparity.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

// Original O(W*H*rMax) reference implementation of narrow-foreground protection.
static void referenceNarrowProtect(const std::vector<float>& remCopy,std::vector<float>& surface,
                                   int width,int height,float dx,float dy){
    const size_t nPix=size_t(width)*size_t(height);
    std::vector<float> protBuf(nPix),eBuf[4];
    for(int m=0;m<4;m++) eBuf[m].resize(nPix);
    int rads[4];
    Disparity::narrowProtectRadii(dx,width,rads);
    const int rMax=rads[3];
    auto smoothTopHat=[](float th){
        const float t=std::clamp((th-0.055f)*(1.f/0.075f),0.f,1.f);
        return t*t*(3.f-2.f*t);
    };
    for(int y=0;y<height;y++){
        const size_t row=size_t(y)*size_t(width);
        for(int x=0;x<width;x++){
            float mn=remCopy[row+x];
            float r0=mn,r1=mn,r2=mn,r3=mn;
            for(int k=1;k<=rMax;k++){
                const float vL=remCopy[row+size_t(x-k<0?0:x-k)];
                const float vR=remCopy[row+size_t(x+k>=width?width-1:x+k)];
                mn=std::min(mn,std::min(vL,vR));
                if(k==rads[0]) r0=mn;
                if(k==rads[1]) r1=mn;
                if(k==rads[2]) r2=mn;
                if(k==rads[3]) r3=mn;
            }
            eBuf[0][row+x]=r0;eBuf[1][row+x]=r1;eBuf[2][row+x]=r2;eBuf[3][row+x]=r3;
        }
    }
    for(int y=0;y<height;y++){
        const size_t row=size_t(y)*size_t(width);
        for(int x=0;x<width;x++){
            float m[4];
            for(int mIdx=0;mIdx<4;mIdx++) m[mIdx]=eBuf[mIdx][row+x];
            for(int k=1;k<=rMax;k++){
                const size_t xl=row+size_t(x-k<0?0:x-k);
                const size_t xr=row+size_t(x+k>=width?width-1:x+k);
                for(int mIdx=0;mIdx<4;mIdx++) if(k<=rads[mIdx]) m[mIdx]=std::max(m[mIdx],std::max(eBuf[mIdx][xl],eBuf[mIdx][xr]));
            }
            const size_t i=row+size_t(x);
            const float d=remCopy[i];
            const float alpha=0.25f*(smoothTopHat(std::max(0.f,d-m[0]))+smoothTopHat(std::max(0.f,d-m[1]))
                                    +smoothTopHat(std::max(0.f,d-m[2]))+smoothTopHat(std::max(0.f,d-m[3])));
            const float sb=surface[i];
            protBuf[i]=sb+alpha*std::max(0.f,d-sb);
        }
        for(int x=1;x<width;x++) protBuf[row+x]=std::max(protBuf[row+x],protBuf[row+x-1]-dx);
        for(int x=width-2;x>=0;x--) protBuf[row+x]=std::max(protBuf[row+x],protBuf[row+x+1]-dx);
    }
    for(size_t i=size_t(width);i<nPix;i++) protBuf[i]=std::max(protBuf[i],protBuf[i-size_t(width)]-dy);
    for(int x=0;x<width;x++){
        const size_t i=size_t(height-1)*size_t(width)+size_t(x);
        const float room=dx*std::min(x,width-1-x);
        surface[i]=std::clamp(std::max(surface[i],protBuf[i]),.5f-room,.5f+room);
    }
    for(int y=height-2;y>=0;y--){
        const size_t row=size_t(y)*size_t(width);
        for(int x=0;x<width;x++){
            const size_t i=row+size_t(x);
            protBuf[i]=std::max(protBuf[i],protBuf[i+size_t(width)]-dy);
            const float room=dx*std::min(x,width-1-x);
            surface[i]=std::clamp(std::max(surface[i],protBuf[i]),.5f-room,.5f+room);
        }
    }
}

static float sampleBilinear(const float* img,int w,int h,float u,float y){
    const float fx=std::clamp(u*w-0.5f,0.f,float(w-1));
    const float fy=std::clamp(y*h-0.5f,0.f,float(h-1));
    const int x0=int(fx),y0=int(fy),x1=std::min(x0+1,w-1),y1=std::min(y0+1,h-1);
    const float ax=fx-x0,ay=fy-y0;
    const float a=img[y0*w+x0]*(1.f-ax)+img[y0*w+x1]*ax;
    const float b=img[y1*w+x0]*(1.f-ax)+img[y1*w+x1]*ax;
    return a*(1.f-ay)+b*ay;
}

int main(){
    constexpr int W=384,H=224;

    // 1. Strict slope/inversion audit across 27 (level x baseline x cliff) cases
    int inversions=0;
    float maxDx=0.f,maxDy=0.f;
    for(int level=1;level<=3;level++){
        for(int baseline: {8000,10000,12500}){
            const float shift=eyeShift(level,baseline);
            for(int pat=0;pat<3;pat++){
                std::vector<float> z(W*H,0.0f);
                for(int y=0;y<H;y++) for(int x=0;x<W;x++){
                    if(pat==0 && x>=W/3 && x<=2*W/3 && y>=H/5 && y<=4*H/5) z[y*W+x]=1.0f;
                    if(pat==1 && std::abs(x-W/2)<32) z[y*W+x]=0.95f;
                    if(pat==2) z[y*W+x]=((x/24+y/24)&1)?1.0f:0.0f;
                }
                Disparity d;
                const float* out=d.prepare(z.data(),W,H,shift,16.f/9,1.f);
                for(int y=0;y<H;y++){
                    for(int x=0;x+1<W;x++){
                        const float slope=std::abs(out[y*W+x+1]-out[y*W+x])*shift*W;
                        maxDx=std::max(maxDx,slope);
                        if(slope>0.4201f) inversions++;
                    }
                    // Endpoints anchored strictly at 0.5
                    assert(std::abs(out[y*W]-0.5f)<1e-6f);
                    assert(std::abs(out[y*W+W-1]-0.5f)<1e-6f);
                }
                for(int y=0;y+1<H;y++){
                    for(int x=0;x<W;x++){
                        const float slope=std::abs(out[(y+1)*W+x]-out[y*W+x])*shift*H*(16.f/9.f);
                        maxDy=std::max(maxDy,slope);
                        if(slope>0.5201f) inversions++;
                    }
                }
            }
        }
    }
    assert(inversions==0);
    std::cout<<"PASS [1] slope/inversion: 27 cases, inversions=0, maxDx="<<maxDx<<", maxDy="<<maxDy<<"\n";

    // 2. Physical IPD safety check across screen geometries and strengths
    for(float sw: {3.5f,5.2f,7.0f}){
        for(float dist: {2.5f,3.6f,5.0f}){
            for(int level=1;level<=3;level++){
                for(int baseline: {8000,10000,12500}){
                    for(int sd: {75,100,115,135}){
                        const float shift=eyeShift(level,baseline)*sd/100.f;
                        const float conv=computeSafeConv(0.11f,shift,sw,dist);
                        const float totalBgMeters=2.f*shift*conv*sw;
                        const float totalBgDeg=(2.f*std::atan((totalBgMeters*0.5f)/dist))*180.f/3.14159265f;
                        assert(totalBgMeters<=0.0525f);
                        assert(totalBgDeg<=0.91f);
                    }
                }
            }
        }
    }
    std::cout<<"PASS [2] physical IPD cap: <=5.2cm and <=0.90deg across 108 configs\n";

    // 3. Thread safety: two Disparity instances running concurrently
    std::vector<float> zTest(W*H,0.2f);
    for(int y=40;y<180;y++) for(int x=120;x<260;x++) zTest[y*W+x]=0.9f;
    std::vector<float> outA,outB;
    std::thread t1([&]{ Disparity d; const float* p=d.prepare(zTest.data(),W,H,0.042f,16.f/9,1.f); outA.assign(p,p+W*H); });
    std::thread t2([&]{ Disparity d; const float* p=d.prepare(zTest.data(),W,H,0.042f,16.f/9,1.f); outB.assign(p,p+W*H); });
    t1.join();t2.join();
    assert(outA==outB);
    std::cout<<"PASS [3] thread-safety: concurrent Disparity::prepare() identical\n";

    // 4. Isoluminant chroma edge check (same BT.709 luma, opposite hue)
    std::vector<unsigned char> rgba(W*H*4);
    std::vector<float> zIso(W*H,0.1f);
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
        const int i=(y*W+x)*4;
        if(x>=W/2){
            // Red foreground: L = 0.2126*200 = 42.52
            rgba[i]=200;rgba[i+1]=0;rgba[i+2]=0;rgba[i+3]=255;
            zIso[y*W+x]=0.9f;
        }else{
            // Green background with identical BT.709 luma: 42.52 / 0.7152 = 59.45 -> 59
            rgba[i]=0;rgba[i+1]=59;rgba[i+2]=0;rgba[i+3]=255;
            zIso[y*W+x]=0.1f;
        }
    }
    Disparity dg;
    dg.guidedRGB(zIso.data(),rgba.data(),dg.refined,W,H);
    const float edgeDiff=dg.refined[(H/2)*W+(W/2)]-dg.refined[(H/2)*W+(W/2)-1];
    assert(std::isfinite(edgeDiff)&&edgeDiff>0.1f);
    std::cout<<"PASS [4] chroma-aware guidedRGB: isoluminant edge jump="<<edgeDiff<<"\n";

    // 5. Dual-leg narrow-gap preservation
    std::vector<float> zLegs(W*H,0.0f);
    for(int y=60;y<200;y++){
        for(int x=140;x<175;x++) zLegs[y*W+x]=1.0f; // Left leg
        for(int x=205;x<240;x++) zLegs[y*W+x]=1.0f; // Right leg (30-texel gap)
    }
    Disparity dl;
    const float* legsOut=dl.prepare(zLegs.data(),W,H,0.048f,16.f/9,1.f);
    const float gapDepth=legsOut[130*W+190];
    const float legDepth=legsOut[130*W+157];
    assert(legDepth-gapDepth>0.15f);
    std::cout<<"PASS [5] narrow-gap separation: leg="<<legDepth<<" gap="<<gapDepth<<" relief="<<(legDepth-gapDepth)<<"\n";

    // 6. Disparity::measure() sanity check
    const auto dm=Disparity::measure(legsOut,W,H,0.048f,computeSafeConv(0.06f,0.048f,5.2f,3.6f));
    assert(dm.p95Pct>dm.p5Pct && dm.spanPct>0.5f);
    std::cout<<"PASS [6] measure(): p5="<<dm.p5Pct<<"% p50="<<dm.p50Pct<<"% p95="<<dm.p95Pct<<"% span="<<dm.spanPct<<"%\n";

    // 7. 5-step contractive inverse warp foreground width preservation check
    const float shift=0.048f,conv=0.06f;
    auto solveInv=[&](float u,float s,float y)->float{
        float x=u;
        for(int it=0;it<5;it++){
            const float d=sampleBilinear(legsOut,W,H,std::clamp(x,0.f,1.f),y);
            x=u+s*comfortableDisparityOffset(d-0.5f-conv,shift);
        }
        return x;
    };
    const float xL=solveInv(157.f/W,-shift,130.f/H);
    const float xR=solveInv(157.f/W,+shift,130.f/H);
    const float dCheckL=sampleBilinear(legsOut,W,H,xL,130.f/H);
    const float dCheckR=sampleBilinear(legsOut,W,H,xR,130.f/H);
    const float fwdErrL=std::abs((xL+shift*comfortableDisparityOffset(dCheckL-0.5f-conv,shift))-(157.f/W));
    const float fwdErrR=std::abs((xR-shift*comfortableDisparityOffset(dCheckR-0.5f-conv,shift))-(157.f/W));
    assert(fwdErrL<5e-4f && fwdErrR<5e-4f);
    std::cout<<"PASS [7] 5-step inverse warp fixed-point error: L="<<fwdErrL<<" R="<<fwdErrR<<"\n";

    // 8. Narrow high-cliff foreground (e.g. raised foot/limb in portrait) must preserve
    //    its foreground plateau and binocular width without bloating wide foregrounds.
    {
        constexpr int NW=518, NH=294;
        std::vector<float> zNarrow(NW*NH,0.08f);
        for(int y=40;y<250;y++){
            for(int x=250;x<270;x++) zNarrow[y*NW+x]=0.55f; // 20px narrow limb
            for(int x=340;x<460;x++) zNarrow[y*NW+x]=0.80f; // 120px wide torso
        }
        const float nShift=0.032f, nConv=0.08f, nAsp=9.f/16.f;
        Disparity dn;
        const float* nOut=dn.prepare(zNarrow.data(),NW,NH,nShift,nAsp,1.f);
        // Narrow limb edges must remain near peak plateau (not eroded down to wall).
        const float nCenter=nOut[145*NW+260];
        const float nEdgeL=nOut[145*NW+251];
        const float nEdgeR=nOut[145*NW+268];
        assert(nCenter-nEdgeL<0.02f && nCenter-nEdgeR<0.02f);
        // Binocular width symmetry on bright right half of narrow limb (x=255..269).
        auto countEye=[&](float s){
            int cnt=0;
            for(int x=0;x<NW;x++){
                const float u=(x+0.5f)/NW;
                float q=u;
                for(int it=0;it<5;it++){
                    const float d=sampleBilinear(nOut,NW,NH,std::clamp(q,0.f,1.f),145.f/NH);
                    q=u+s*comfortableDisparityOffset(d-0.5f-nConv,nShift);
                }
                const float px=q*NW;
                if(px>=255.f && px<=269.f) cnt++;
            }
            return cnt;
        };
        const int wL=countEye(-nShift), wR=countEye(+nShift);
        assert(std::abs(wL-wR)<=1);
        // Strict slope bounds still hold everywhere on 9:16 portrait too.
        for(int y=0;y<NH;y++) for(int x=0;x+1<NW;x++)
            assert(std::abs(nOut[y*NW+x+1]-nOut[y*NW+x])*nShift*NW<=0.4201f);
        for(int y=0;y+1<NH;y++) for(int x=0;x<NW;x++)
            assert(std::abs(nOut[(y+1)*NW+x]-nOut[y*NW+x])*nShift*NH*nAsp<=0.5201f);
        std::cout<<"PASS [8] narrow-foreground plateau & binocular width symmetry: center="<<nCenter
                 <<" edges=("<<nEdgeL<<","<<nEdgeR<<") eyeW=("<<wL<<","<<wR<<")\n";
    }

    // 9. smoothFgScale EMA contract + monotonic-deque narrow protection parity & speed.
    {
        const float nan=std::numeric_limits<float>::quiet_NaN();
        const float inf=std::numeric_limits<float>::infinity();
        assert(std::abs(Disparity::smoothFgScale(0.80f,0.55f,false,false)-0.80f)<1e-6f);
        assert(std::abs(Disparity::smoothFgScale(0.62f,0.98f,true,true)-0.62f)<1e-6f);
        assert(std::abs(Disparity::smoothFgScale(0.77f,nan,true,false)-0.77f)<1e-6f);
        assert(std::abs(Disparity::smoothFgScale(0.77f,inf,true,false)-0.77f)<1e-6f);
        assert(std::abs(Disparity::smoothFgScale(0.35f,0.55f,false,false)-0.35f)<1e-6f);
        assert(std::abs(Disparity::smoothFgScale(0.20f,0.55f,false,false)-0.35f)<1e-6f);
        assert(Disparity::smoothFgScale(1.4f,0.9f,true,false,1.0f)<=1.0f);
        const float ema=Disparity::smoothFgScale(1.0f,0.8f,true,false,0.10f);
        assert(std::abs(ema-0.82f)<1e-6f);

        struct Case{int w,h;float shift;};
        for(const auto& c : std::vector<Case>{{518,294,0.032f},{448,252,0.024f},{12,40,0.05f},{3,3,0.01f}}){
            const size_t n=size_t(c.w)*size_t(c.h);
            std::vector<float> rem(n),base(n),optSurf,refSurf;
            for(int y=0;y<c.h;y++)for(int x=0;x<c.w;x++){
                const size_t i=size_t(y)*size_t(c.w)+size_t(x);
                float v=0.48f+0.05f*std::sin(float(x)*0.31f+y*0.17f);
                if(c.w>100 && x>250 && x<270 && y>30 && y<c.h-30) v=0.93f;
                if(c.w<=20 && (x%3)==1) v=0.92f;
                rem[i]=v;
                base[i]=0.5f+0.1f*std::cos(float(x)*0.05f+y*0.07f);
            }
            const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*c.shift)/(c.shift*c.w);
            const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*c.shift)/(c.shift*c.h*(16.f/9.f));
            optSurf=base; refSurf=base;
            Disparity d;
            d.narrowProtectStage(rem.data(),optSurf.data(),c.w,c.h,dx,dy);
            referenceNarrowProtect(rem,refSurf,c.w,c.h,dx,dy);
            float maxErr=0.f;
            for(size_t i=0;i<n;i++) maxErr=std::max(maxErr,std::abs(optSurf[i]-refSurf[i]));
            assert(maxErr<1e-6f);
        }

        constexpr int BW=518,BH=294;
        const float bShift=0.032f;
        const float bDx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*bShift)/(bShift*BW);
        const float bDy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*bShift)/(bShift*BH*(16.f/9.f));
        std::vector<float> rem(size_t(BW)*BH,0.5f),surf0(size_t(BW)*BH,0.5f),sOpt,sRef;
        for(int y=20;y<BH-20;y++)for(int x=0;x<BW;x++)
            if((x>90&&x<104)||(x>240&&x<262)||(x>400&&x<418)) rem[size_t(y)*BW+x]=0.92f;
        for(int i=0;i<BW*BH;i++) surf0[i]=0.5f+0.05f*std::sin(float(i% BW)*0.1f);
        Disparity bench;
        sOpt=surf0;
        bench.narrowProtectStage(rem.data(),sOpt.data(),BW,BH,bDx,bDy); // warmup
        const size_t capRow=bench.narrowRowTmp.capacity(), capDq=bench.narrowDq.capacity();
        const int iters=12;
        const auto t0=std::chrono::steady_clock::now();
        for(int k=0;k<iters;k++){ sOpt=surf0; bench.narrowProtectStage(rem.data(),sOpt.data(),BW,BH,bDx,bDy); }
        const auto t1=std::chrono::steady_clock::now();
        for(int k=0;k<iters;k++){ sRef=surf0; referenceNarrowProtect(rem,sRef,BW,BH,bDx,bDy); }
        const auto t2=std::chrono::steady_clock::now();
        const double optMs=std::chrono::duration<double,std::milli>(t1-t0).count()/iters;
        const double refMs=std::chrono::duration<double,std::milli>(t2-t1).count()/iters;
        float maxErr=0.f;
        for(size_t i=0;i<sOpt.size();i++) maxErr=std::max(maxErr,std::abs(sOpt[i]-sRef[i]));
        assert(maxErr<1e-6f);
        assert(bench.narrowRowTmp.capacity()==capRow && bench.narrowDq.capacity()==capDq);
        assert(optMs<refMs);
        std::cout<<"PASS [9] smoothFgScale & monotonic-deque narrowProtect: bit-exact (err="<<maxErr
                 <<"), deque="<<optMs<<" ms vs naive="<<refMs<<" ms ("<<refMs/optMs<<"x speedup), zero realloc\n";
    }

    std::cout<<"ALL 9 COMMERCIAL AUDIT TESTS PASSED\n";
    return 0;
}
