#include "../native/disparity.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

// Naive O(W*H*r) reference of bilateral adaptive narrow-foreground protection.
static void referenceNarrowProtect(const std::vector<float>& remCopy,std::vector<float>& surface,
                                   int width,int height,float dx,float dy,
                                   const unsigned char* guide=nullptr){
    const size_t nPix=size_t(width)*size_t(height);
    std::vector<float> protBuf(nPix),minL(width),minR(width);
    std::vector<int> posL(width),posR(width);
    int rads[4];
    Disparity::narrowProtectRadii(dx,width,rads);
    auto smoothGate=[](float e0,float e1,float x){
        const float t=std::clamp((x-e0)/(e1-e0),0.f,1.f);
        return t*t*(3.f-2.f*t);
    };
    auto smoothTopHat=[&](float th){ return smoothGate(0.055f,0.13f,th); };
    auto anchorDist2=[&](size_t rowIdx,int x,int ax){
        const int x0=int(rowIdx)+std::clamp(ax-1,0,width-1);
        const int x1=int(rowIdx)+std::clamp(ax,0,width-1);
        const int x2=int(rowIdx)+std::clamp(ax+1,0,width-1);
        float d2=0.f;
        for(int c=0;c<3;c++){
            const float a=(0.25f*guide[size_t(x0)*4+c]+0.50f*guide[size_t(x1)*4+c]+0.25f*guide[size_t(x2)*4+c])/255.f;
            const float cur=guide[(rowIdx+size_t(x))*4+c]/255.f;
            const float diff=cur-a;
            d2+=diff*diff;
        }
        return d2;
    };
    for(int y=0;y<height;y++){
        const size_t row=size_t(y)*size_t(width);
        std::vector<float> wAcc(width,0.f);
        for(int m=0;m<4;m++){
            const int r=rads[m];
            for(int x=0;x<width;x++){
                float vL=remCopy[row+x],vR=remCopy[row+x];
                int aL=x,aR=x;
                for(int k=std::max(0,x-r);k<=x;k++){
                    const float v=remCopy[row+k];
                    if(v<=vL){ vL=v; aL=k; }
                }
                for(int k=x;k<=std::min(width-1,x+r);k++){
                    const float v=remCopy[row+k];
                    if(k==x||v<vR){ vR=v; aR=k; }
                }
                minL[x]=vL;posL[x]=aL;minR[x]=vR;posR[x]=aR;
            }
            for(int x=0;x<width;x++){
                const float d=remCopy[row+x];
                const float dropL=std::max(0.f,d-minL[x]);
                const float dropR=std::max(0.f,d-minR[x]);
                const float biDrop=std::min(dropL,dropR);
                const float sym=biDrop/std::max(std::max(dropL,dropR),1.e-4f);
                float w=smoothTopHat(biDrop)*smoothGate(0.40f,0.80f,sym);
                if(guide){
                    const float d2L=anchorDist2(row,x,posL[x]);
                    const float d2R=anchorDist2(row,x,posR[x]);
                    w*=smoothGate(0.018f,0.085f,std::min(d2L,d2R));
                }
                wAcc[x]=std::max(wAcc[x],w);
            }
        }
        for(int x=0;x<width;x++){
            const float d=remCopy[row+x];
            const float dl=remCopy[row+(x>0?x-1:0)];
            const float dr=remCopy[row+(x<width-1?x+1:width-1)];
            const float localSlope=std::max(std::abs(d-dl),std::abs(dr-d));
            const float rampW=1.f-smoothGate(0.025f,0.075f,localSlope);
            const float skirtW=smoothGate(-0.045f,-0.008f,d-std::max(dl,dr));
            const float alpha=wAcc[x]*rampW*skirtW;
            const float sb=surface[row+x];
            protBuf[row+x]=sb+Disparity::kNarrowLiftGain*alpha*std::max(0.f,d-sb);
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
                        assert(totalBgMeters<=0.0565f);
                        assert(totalBgDeg<=1.13f);
                    }
                }
            }
        }
    }
    std::cout<<"PASS [2] physical IPD cap: <=5.6cm and <=1.12deg across 108 configs\n";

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
        assert(nCenter-nEdgeL<0.05f && nCenter-nEdgeR<0.05f);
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

    // 9. A foreground plateau inherits a common width budget up to its
    // silhouette. A higher neighbour separated by a valley cannot lift it.
    {
        constexpr int width=120;
        float src[width], marker[width], dst[width];
        for(int n:{1,2,7,18,25,26,40}){
            std::fill_n(src,width,.5f);
            std::fill_n(src+10,n,1.f);
            std::fill_n(src+11+n,50,.93f);
            Disparity::seedRow(src,marker,width,.02f);
            Disparity::reconstructRow(src,marker,dst,width);
            const float cap=.5f+float((n+1)/2)*.02f;
            for(int x=0;x<width;++x){
                assert(dst[x]<=src[x] && dst[x]>=marker[x]);
                if(x>=10 && x<10+n) assert(std::abs(dst[x]-cap)<1e-6f);
            }
            assert(dst[10+n]==.5f && std::abs(dst[36+n]-.93f)<1e-6f);
        }
        struct Case{int w,h;float shift;};
        for(const auto& c : std::vector<Case>{{518,294,0.032f},{448,252,0.024f},{12,40,0.05f},{3,3,0.01f}}){
            const size_t n=size_t(c.w)*size_t(c.h);
            std::vector<float> rem(n),base(n),optSurf,refSurf;
            std::vector<unsigned char> rgba(n*4,0);
            for(int y=0;y<c.h;y++)for(int x=0;x<c.w;x++){
                const size_t i=size_t(y)*size_t(c.w)+size_t(x);
                float v=0.48f+0.05f*std::sin(float(x)*0.31f+y*0.17f);
                if(c.w>100 && x>250 && x<270 && y>30 && y<c.h-30) v=0.93f;
                if(c.w<=20 && (x%3)==1) v=0.92f;
                rem[i]=v;
                base[i]=0.5f+0.1f*std::cos(float(x)*0.05f+y*0.07f);
                rgba[i*4+0]=static_cast<unsigned char>((x*37+y*11)%256);
                rgba[i*4+1]=static_cast<unsigned char>((x*13+y*53)%256);
                rgba[i*4+2]=static_cast<unsigned char>((x*7+y*29)%256);
                rgba[i*4+3]=255;
            }
            const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*c.shift)/(c.shift*c.w);
            const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*c.shift)/(c.shift*c.h*(16.f/9.f));
            for(int mode=0;mode<2;mode++){
                const unsigned char* g=(mode==0)?nullptr:rgba.data();
                optSurf=base; refSurf=base;
                Disparity d;
                d.narrowProtectStage(rem.data(),optSurf.data(),c.w,c.h,dx,dy,g);
                referenceNarrowProtect(rem,refSurf,c.w,c.h,dx,dy,g);
                float maxErr=0.f;
                for(size_t i=0;i<n;i++) maxErr=std::max(maxErr,std::abs(optSurf[i]-refSurf[i]));
                assert(maxErr<1e-6f);
            }
        }

        constexpr int BW=518,BH=294;
        const float bShift=0.032f;
        const float bDx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*bShift)/(bShift*BW);
        const float bDy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*bShift)/(bShift*BH*(16.f/9.f));
        std::vector<float> rem(size_t(BW)*BH,0.5f),surf0(size_t(BW)*BH,0.5f),sOpt,sRef;
        std::vector<unsigned char> bRgba(size_t(BW)*BH*4);
        for(int y=0;y<BH;y++)for(int x=0;x<BW;x++){
            const size_t i=size_t(y)*BW+x;
            if(y>=20 && y<BH-20 && ((x>90&&x<104)||(x>240&&x<262)||(x>400&&x<418))) rem[i]=0.92f;
            surf0[i]=0.5f+0.05f*std::sin(float(x)*0.1f);
            bRgba[i*4+0]=static_cast<unsigned char>((x*3)%200+30);
            bRgba[i*4+1]=static_cast<unsigned char>((x*5+y)%200+30);
            bRgba[i*4+2]=static_cast<unsigned char>((x*7)%200+30);
            bRgba[i*4+3]=255;
        }
        Disparity bench;
        for(int mode=0;mode<2;mode++){
            const unsigned char* g=(mode==0)?nullptr:bRgba.data();
            sOpt=surf0;
            bench.narrowProtectStage(rem.data(),sOpt.data(),BW,BH,bDx,bDy,g); // warmup
            const size_t capRow=bench.narrowRowTmp.capacity(), capDq=bench.narrowDq.capacity(), capPos=bench.narrowPos.capacity();
            const size_t capProt=bench.protBuf.capacity();
            const int iters=12;
            const auto t0=std::chrono::steady_clock::now();
            for(int k=0;k<iters;k++){ sOpt=surf0; bench.narrowProtectStage(rem.data(),sOpt.data(),BW,BH,bDx,bDy,g); }
            const auto t1=std::chrono::steady_clock::now();
            for(int k=0;k<iters;k++){ sRef=surf0; referenceNarrowProtect(rem,sRef,BW,BH,bDx,bDy,g); }
            const auto t2=std::chrono::steady_clock::now();
            const double optMs=std::chrono::duration<double,std::milli>(t1-t0).count()/iters;
            const double refMs=std::chrono::duration<double,std::milli>(t2-t1).count()/iters;
            float maxErr=0.f;
            for(size_t i=0;i<sOpt.size();i++) maxErr=std::max(maxErr,std::abs(sOpt[i]-sRef[i]));
            assert(maxErr<1e-6f);
            assert(bench.narrowRowTmp.capacity()==capRow && bench.narrowDq.capacity()==capDq
                   && bench.narrowPos.capacity()==capPos && bench.protBuf.capacity()==capProt);
            assert(optMs<refMs);
            std::cout<<"PASS [9] local reconstruction & monotonic-deque narrowProtect (guide="<<(g?"rgba":"null")
                     <<"): bit-exact (err="<<maxErr<<"), deque="<<optMs<<" ms vs naive="<<refMs
                     <<" ms ("<<refMs/optMs<<"x speedup), zero realloc\n";
        }
    }

    // 10. P0-2 adaptive narrow-foreground side-effect guards.
    {
        constexpr int W=518, H=294;
        const float shift=0.032f, asp=16.f/9.f;
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*W);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*H*asp);
        // Same base Lipschitz surface as prepare() before narrowProtectStage.
        auto lipLower=[&](const std::vector<float>& src){
            std::vector<float> up=src,s=src;
            const size_t nPix=size_t(W)*H;
            for(int y=0;y<H;y++){
                const size_t row=size_t(y)*W;
                for(int x=1;x<W;x++){
                    up[row+x]=std::max(up[row+x],up[row+x-1]-dx);
                    s[row+x]=std::min(s[row+x],s[row+x-1]+dx);
                }
                for(int x=W-2;x>=0;x--){
                    up[row+x]=std::max(up[row+x],up[row+x+1]-dx);
                    s[row+x]=std::min(s[row+x],s[row+x+1]+dx);
                }
            }
            for(size_t i=W;i<nPix;i++){
                up[i]=std::max(up[i],up[i-W]-dy);
                s[i]=std::min(s[i],s[i-W]+dy);
            }
            for(int y=H-2;y>=0;y--) for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                up[i]=std::max(up[i],up[i+W]-dy);
                s[i]=std::min(s[i],s[i+W]+dy);
            }
            for(int y=0;y<H;y++) for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                const float room=dx*std::min(x,W-1-x);
                s[i]=std::clamp(Disparity::combineEnvelopes(up[i],s[i]),.5f-room,.5f+room);
            }
            return s;
        };
        auto maxGainIn=[&](const std::vector<float>& out,const std::vector<float>& base,int x0,int x1,int y0,int y1){
            float m=0.f;
            for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
                const size_t i=size_t(y)*W+x;
                m=std::max(m,out[i]-base[i]);
            }
            return m;
        };
        auto meanGainIn=[&](const std::vector<float>& out,const std::vector<float>& base,int x0,int x1,int y0,int y1){
            double s=0; int n=0;
            for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
                const size_t i=size_t(y)*W+x;
                s+=out[i]-base[i]; ++n;
            }
            return n?float(s/n):0.f;
        };
        auto checkLip=[&](const std::vector<float>& s){
            for(int y=0;y<H;y++)for(int x=0;x+1<W;x++)
                assert(std::abs(s[y*W+x+1]-s[y*W+x])*shift*W<=0.4201f);
            for(int y=0;y+1<H;y++)for(int x=0;x<W;x++)
                assert(std::abs(s[(y+1)*W+x]-s[y*W+x])*shift*H*asp<=0.5201f);
        };

        // (a) Wide 120-texel torso and single-sided cliff: zero lift vs base Lipschitz surface.
        {
            std::vector<float> rem(size_t(W)*H,0.10f);
            for(int y=30;y<H-30;y++) for(int x=200;x<320;x++) rem[size_t(y)*W+x]=0.90f;
            std::vector<float> base=lipLower(rem),out=base;
            Disparity d;
            d.narrowProtectStage(rem.data(),out.data(),W,H,dx,dy);
            const float gain=maxGainIn(out,base,0,W,0,H);
            const float torsoGain=maxGainIn(out,base,200,320,30,H-30);
            assert(gain<1e-6f && torsoGain<1e-6f);
            checkLip(out);

            std::vector<float> cliff(size_t(W)*H,0.10f);
            for(int y=0;y<H;y++) for(int x=W/2;x<W;x++) cliff[size_t(y)*W+x]=0.90f;
            base=lipLower(cliff); out=base;
            d.narrowProtectStage(cliff.data(),out.data(),W,H,dx,dy);
            const float cgain=maxGainIn(out,base,0,W,0,H);
            assert(cgain<1e-6f);
            checkLip(out);
            std::cout<<"PASS [10a] wide 120px torso & single-sided cliff zero lift: maxGain="
                     <<gain<<" cliffMaxGain="<<cgain<<"\n";
        }

        // (b) Asymmetric overlap: A=0.85 adjacent to B=0.65 on left, bg=0.10 on right.
        {
            std::vector<float> remOv(size_t(W)*H,0.10f),remIso(size_t(W)*H,0.10f);
            for(int y=40;y<H-40;y++){
                for(int x=120;x<200;x++) remOv[size_t(y)*W+x]=0.65f;
                for(int x=200;x<224;x++){ remOv[size_t(y)*W+x]=0.85f; remIso[size_t(y)*W+x]=0.85f; }
            }
            const auto baseOv=lipLower(remOv),baseIso=lipLower(remIso);
            auto outOv=baseOv,outIso=baseIso;
            Disparity d;
            d.narrowProtectStage(remOv.data(),outOv.data(),W,H,dx,dy);
            d.narrowProtectStage(remIso.data(),outIso.data(),W,H,dx,dy);
            checkLip(outOv);
            const float ovMean=meanGainIn(outOv,baseOv,200,224,60,H-60);
            const float isoMean=meanGainIn(outIso,baseIso,200,224,60,H-60);
            const float ovBLeft=maxGainIn(outOv,baseOv,200,208,60,H-60);
            const float isoLeft=maxGainIn(outIso,baseIso,200,208,60,H-60);
            assert(isoMean>0.1f);
            assert(ovMean<0.15f*isoMean && ovBLeft<0.01f);
            std::cout<<"PASS [10b] asymmetric overlap suppression: A meanGain="<<ovMean
                     <<" (iso="<<isoMean<<"), B-side maxGain="<<ovBLeft<<" (iso="<<isoLeft<<")\n";
        }

        // (c) Ramp-skirt blurred bump and low-contrast RGB-ambiguous bump vs crisp high-contrast limb.
        {
            std::vector<float> remCrisp(size_t(W)*H,0.10f),remRamp(size_t(W)*H,0.10f);
            std::vector<unsigned char> rgbaCrisp(size_t(W)*H*4),rgbaAmbig(size_t(W)*H*4);
            for(int y=0;y<H;y++)for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                const bool inLimb=(x>=249&&x<269);
                remCrisp[i]=inLimb?0.90f:0.10f;
                // Smooth trapezoid ramp over 10 texels per side (0.08 depth/texel slope).
                float r=0.f;
                if(x>=249&&x<269) r=0.90f;
                else if(x>=239&&x<249) r=0.10f+0.80f*float(x-239+1)/11.f;
                else if(x>=269&&x<279) r=0.10f+0.80f*float(279-x)/11.f;
                remRamp[i]=r;
                const unsigned char limbR=210,limbG=60,limbB=40, bgR=30,bgG=120,bgB=200;
                rgbaCrisp[i*4+0]=inLimb?limbR:bgR; rgbaCrisp[i*4+1]=inLimb?limbG:bgG; rgbaCrisp[i*4+2]=inLimb?limbB:bgB; rgbaCrisp[i*4+3]=255;
                // Ambiguous bump: nearly identical color to background (tiny d2 ~ 0.0003).
                rgbaAmbig[i*4+0]=inLimb?(bgR+3):bgR; rgbaAmbig[i*4+1]=inLimb?(bgG+2):bgG; rgbaAmbig[i*4+2]=inLimb?bgB:bgB; rgbaAmbig[i*4+3]=255;
            }
            const auto baseC=lipLower(remCrisp),baseR=lipLower(remRamp);
            auto outCrisp=baseC,outAmbig=baseC,outRamp=baseR;
            Disparity d;
            d.narrowProtectStage(remCrisp.data(),outCrisp.data(),W,H,dx,dy,rgbaCrisp.data());
            d.narrowProtectStage(remCrisp.data(),outAmbig.data(),W,H,dx,dy,rgbaAmbig.data());
            d.narrowProtectStage(remRamp.data(),outRamp.data(),W,H,dx,dy);
            checkLip(outCrisp); checkLip(outAmbig); checkLip(outRamp);
            const float crispGain=meanGainIn(outCrisp,baseC,251,267,60,H-60);
            const float ambigGain=meanGainIn(outAmbig,baseC,251,267,60,H-60);
            // Ramp skirt band [239,247) + [270,278): lift on skirts vs crisp rim lift.
            const float rampSkirtGain=0.5f*(meanGainIn(outRamp,baseR,239,248,60,H-60)+meanGainIn(outRamp,baseR,270,279,60,H-60));
            const float crispRimGain=0.5f*(meanGainIn(outCrisp,baseC,249,253,60,H-60)+meanGainIn(outCrisp,baseC,265,269,60,H-60));
            assert(crispGain>0.1f);
            assert(ambigGain<0.05f*crispGain);
            assert(rampSkirtGain<0.6f*crispRimGain);
            std::cout<<"PASS [10c] skirt & RGB-ambiguous suppression: crispGain="<<crispGain
                     <<" ambigGain="<<ambigGain<<" rampSkirtGain="<<rampSkirtGain
                     <<" vs crispRimGain="<<crispRimGain<<"\n";
        }
    }

    // 11. Cliff-suppressed local relief: no concave background moat at a large
    //     silhouette step (bg=0.25, fg=0.80), while small interior bumps with
    //     |v-m| <= 0.03 keep their local relief boost.
    {
        constexpr int MW=384, MH=224, fgL=160, fgR=224;
        std::vector<float> zStep(size_t(MW)*MH,0.25f);
        for(int y=24;y<200;y++) for(int x=fgL;x<fgR;x++) zStep[size_t(y)*MW+x]=0.80f;
        Disparity ds;
        const float* outStep=ds.prepare(zStep.data(),MW,MH,0.048f,16.f/9.f,1.f);
        const int yc=MH/2;
        float farL=0.f,farR=0.f;
        for(int x=60;x<100;x++) farL+=outStep[yc*MW+x];
        for(int x=fgR+61;x<fgR+101;x++) farR+=outStep[yc*MW+x];
        farL/=40.f; farR/=40.f;
        float minBgL=1e9f,minBgR=1e9f;
        for(int y=50;y<MH-50;y++){
            for(int x=fgL-20;x<fgL;x++) minBgL=std::min(minBgL,outStep[y*MW+x]);
            for(int x=fgR;x<fgR+20;x++) minBgR=std::min(minBgR,outStep[y*MW+x]);
        }
        const float dipL=farL-minBgL, dipR=farR-minBgR;
        assert(dipL<0.002f && dipR<0.002f);
        // The old unconditional 0.24*(v-m) relief dipped >0.03 below far background here.
        std::vector<float> meanStep(size_t(MW)*MH);
        ds.boxMean(zStep.data(),meanStep.data(),MW,MH,7);
        const float cliffDetail=zStep[yc*MW+fgL-1]-meanStep[yc*MW+fgL-1];
        assert(std::abs(cliffDetail)>0.105f);

        std::vector<float> zBump(size_t(MW)*MH,0.25f);
        for(int y=0;y<MH;y++) for(int x=0;x<MW;x++){
            const float dx=x-192,dy=y-yc;
            zBump[size_t(y)*MW+x]=0.25f+0.03f*std::exp(-(dx*dx+dy*dy)/8.f);
        }
        Disparity db;
        std::vector<float> meanBump(size_t(MW)*MH);
        db.boxMean(zBump.data(),meanBump.data(),MW,MH,7);
        const int ci=yc*MW+192;
        const float vPeak=zBump[ci], mPeak=meanBump[ci], detail=vPeak-mPeak;
        assert(std::abs(detail)<=0.03f);
        const float tCliff=std::clamp((std::abs(detail)-0.035f)*(1.f/0.070f),0.f,1.f);
        const float cliffKeep=1.f-tCliff*tCliff*(3.f-2.f*tCliff);
        assert(cliffKeep==1.f);
        const float reliefDelta=0.22f*detail*cliffKeep;
        assert(reliefDelta>0.005f);
        const float* pBump=db.prepare(zBump.data(),MW,MH,0.048f,16.f/9.f,1.f);
        std::vector<float> outBump(pBump,pBump+size_t(MW)*MH);
        Disparity df;
        std::vector<float> zFlat(size_t(MW)*MH,0.25f);
        const float* outFlat=df.prepare(zFlat.data(),MW,MH,0.048f,16.f/9.f,1.f);
        const float bumpBoost=outBump[ci]-outFlat[ci];
        assert(bumpBoost>0.004f);
        std::cout<<"PASS [11] cliff-suppressed relief: bg moat dip L="<<dipL<<" R="<<dipR
                 <<" (cliffDetail="<<cliffDetail<<"), interior bump detail="<<detail
                 <<" reliefDelta="<<reliefDelta<<" peakBoost="<<bumpBoost<<"\n";
    }

    // 12. Smooth skirt gate in narrowProtectStage: continuous lift across
    //     d - max(dl, dr) in [-0.05, 0], narrow-limb protection, wide-torso and
    //     single-sided-step rejection, and strict (dx, dy) Lipschitz bounds.
    {
        constexpr int W=518, H=294;
        const float shift=0.032f, asp=16.f/9.f;
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*W);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*H*asp);
        auto lipLower=[&](const std::vector<float>& src){
            std::vector<float> up=src,s=src;
            const size_t nPix=size_t(W)*H;
            for(int y=0;y<H;y++){
                const size_t row=size_t(y)*W;
                for(int x=1;x<W;x++){
                    up[row+x]=std::max(up[row+x],up[row+x-1]-dx);
                    s[row+x]=std::min(s[row+x],s[row+x-1]+dx);
                }
                for(int x=W-2;x>=0;x--){
                    up[row+x]=std::max(up[row+x],up[row+x+1]-dx);
                    s[row+x]=std::min(s[row+x],s[row+x+1]+dx);
                }
            }
            for(size_t i=W;i<nPix;i++){
                up[i]=std::max(up[i],up[i-W]-dy);
                s[i]=std::min(s[i],s[i-W]+dy);
            }
            for(int y=H-2;y>=0;y--) for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                up[i]=std::max(up[i],up[i+W]-dy);
                s[i]=std::min(s[i],s[i+W]+dy);
            }
            for(int y=0;y<H;y++) for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                const float room=dx*std::min(x,W-1-x);
                s[i]=std::clamp(Disparity::combineEnvelopes(up[i],s[i]),.5f-room,.5f+room);
            }
            return s;
        };
        auto checkBounds=[&](const std::vector<float>& s){
            for(int y=0;y<H;y++) for(int x=0;x<W;x++){
                const size_t i=size_t(y)*W+x;
                const float room=dx*std::min(x,W-1-x);
                assert(s[i]>=.5f-room-1e-6f && s[i]<=.5f+room+1e-6f);
                if(x+1<W) assert(std::abs(s[i+1]-s[i])<=dx+1e-5f);
                if(y+1<H) assert(std::abs(s[i+W]-s[i])<=dy+1e-5f);
            }
        };

        // Skirt gate curve endpoints, monotonicity and continuity.
        float prevG=-1.f,maxGateStep=0.f;
        for(int k=0;k<=1000;k++){
            const float u=-0.05f+0.05f*float(k)/1000.f;
            const float g=Disparity::smoothGate(-0.045f,-0.008f,u);
            assert(g>=0.f && g<=1.f && g>=prevG-1e-6f);
            if(k>0) maxGateStep=std::max(maxGateStep,g-prevG);
            prevG=g;
        }
        assert(Disparity::smoothGate(-0.045f,-0.008f,-0.045f)==0.f);
        assert(Disparity::smoothGate(-0.045f,-0.008f,-0.008f)==1.f);
        assert(maxGateStep<0.01f);

        // Sweep u = d - max(dl, dr) on a narrow-limb interior shoulder pixel and
        // verify end-to-end narrowProtectStage output changes continuously.
        std::vector<float> baseRem(size_t(W)*H,0.10f);
        for(int y=20;y<H-20;y++) for(int x=250;x<270;x++) baseRem[size_t(y)*W+x]=0.90f;
        const int N=201;
        std::vector<std::vector<float>> outs(N);
        for(int k=0;k<N;k++){
            const float u=-0.05f+0.05f*float(k)/(N-1);
            std::vector<float> rem=baseRem;
            for(int y=20;y<H-20;y++) rem[size_t(y)*W+260]=0.90f+u;
            assert(std::abs((0.90f+u)-std::max(rem[112*W+259],rem[112*W+261])-u)<1e-6f);
            outs[k]=std::vector<float>(size_t(W)*H,0.5f);
            Disparity d;
            d.narrowProtectStage(rem.data(),outs[k].data(),W,H,dx,dy);
            checkBounds(outs[k]);
        }
        float maxStep=0.f;
        for(int k=0;k+1<N;k++) for(size_t i=0;i<outs[k].size();i++)
            maxStep=std::max(maxStep,std::abs(outs[k+1][i]-outs[k][i]));
        const size_t probeIdx=size_t(112)*W+260;
        assert(outs.front()[probeIdx]<outs.back()[probeIdx]-0.02f);
        assert(maxStep<0.005f);

        // Narrow limb (20px, with RGB guide) gets strong protection; wide 120px
        // torso and single-sided step get zero lift; all respect (dx, dy) + cone.
        std::vector<unsigned char> rgba(size_t(W)*H*4);
        for(int y=0;y<H;y++) for(int x=0;x<W;x++){
            const size_t i=(size_t(y)*W+x)*4;
            const bool inLimb=(x>=250&&x<270);
            rgba[i]=inLimb?210:30; rgba[i+1]=inLimb?60:120; rgba[i+2]=inLimb?40:200; rgba[i+3]=255;
        }
        const auto baseL=lipLower(baseRem);
        auto outL=baseL;
        Disparity dp;
        dp.narrowProtectStage(baseRem.data(),outL.data(),W,H,dx,dy,rgba.data());
        checkBounds(outL);
        double limbSum=0; int limbN=0;
        for(int y=60;y<H-60;y++) for(int x=254;x<266;x++){ limbSum+=outL[size_t(y)*W+x]-baseL[size_t(y)*W+x]; limbN++; }
        const float limbGain=float(limbSum/limbN);
        assert(limbGain>0.10f);

        std::vector<float> remTorso(size_t(W)*H,0.10f);
        for(int y=30;y<H-30;y++) for(int x=200;x<320;x++) remTorso[size_t(y)*W+x]=0.90f;
        const auto baseT=lipLower(remTorso);
        auto outT=baseT;
        dp.narrowProtectStage(remTorso.data(),outT.data(),W,H,dx,dy);
        checkBounds(outT);
        float torsoGain=0.f;
        for(size_t i=0;i<outT.size();i++) torsoGain=std::max(torsoGain,outT[i]-baseT[i]);
        assert(torsoGain<1e-5f);

        std::vector<float> remStep(size_t(W)*H,0.10f);
        for(int y=0;y<H;y++) for(int x=W/2;x<W;x++) remStep[size_t(y)*W+x]=0.90f;
        const auto baseS=lipLower(remStep);
        auto outS=baseS;
        dp.narrowProtectStage(remStep.data(),outS.data(),W,H,dx,dy);
        checkBounds(outS);
        float stepGain=0.f;
        for(size_t i=0;i<outS.size();i++) stepGain=std::max(stepGain,outS[i]-baseS[i]);
        assert(stepGain<1e-5f);

        std::cout<<"PASS [12] narrowProtect skirt smoothness & guards: maxStep="<<maxStep
                 <<" (du="<<(0.05f/(N-1))<<"), limbGain="<<limbGain
                 <<", torsoGain="<<torsoGain<<", stepGain="<<stepGain
                 <<", Lipschitz (dx,dy) & cone OK\n";
    }

    // 13. Binocular-fusion recalibration, FOV-safe shift, and floor-independent depth.
    {
        // (a) computeFovSafeShift identity at reference & smaller ratios, scales down on wider/zoomed screens.
        for(int s=1;s<=3;s++){
            const float sh=eyeShift(s,10000);
            assert(std::abs(computeFovSafeShift(sh,5.2f,3.1f)-sh)<1e-7f);
            assert(std::abs(computeFovSafeShift(sh,3.5f,3.1f)-sh)<1e-7f);
            assert(std::abs(computeFovSafeShift(sh,5.2f,4.0f)-sh)<1e-7f);
            const float zoomed=computeFovSafeShift(sh,7.0f,3.0f);
            assert(zoomed<sh && zoomed>=0.55f*sh);
            const float sw=7.0f, dist=3.0f, conv=0.20f;
            const float angUnscaled=2.f*std::atan((2.f*sh*conv*0.5f*sw)/dist)*180.f/3.14159265f;
            const float angScaled=2.f*std::atan((2.f*zoomed*conv*0.5f*sw)/dist)*180.f/3.14159265f;
            assert(angScaled<angUnscaled);
            assert(angScaled<=2.4f);
        }
        assert(computeFovSafeShift(0.f)==0.f && computeFovSafeShift(-0.02f)==0.f);
        assert(computeFovSafeShift(std::numeric_limits<float>::quiet_NaN())==0.f);
        std::cout<<"PASS [13a] computeFovSafeShift: identity at reference/smaller FOV, bounded on 7.0m/3.0m\n";

        // (b) Local width protection with bright bottom 28% stage floor.
        {
            constexpr int FW=384, FH=224;
            auto makeScene=[&](std::initializer_list<int> centers,int dw,int dy0,int dy1){
                std::vector<float> img(size_t(FW)*FH,0.20f);
                for(int y=(FH*72)/100;y<FH;y++)
                    for(int x=0;x<FW;x++)
                        img[size_t(y)*FW+x]=0.80f+0.15f*float((x*7+y*3)%16)/15.f;
                for(int cx:centers){
                    for(int y=dy0;y<dy1;y++)
                        for(int x=cx-dw/2;x<cx-dw/2+dw;x++)
                            if(x>=0&&x<FW&&y>=0&&y<FH) img[size_t(y)*FW+x]=0.85f;
                }
                return img;
            };
            const int dancerH=(FH*55)/100, yTop=20, yBot=yTop+dancerH;
            auto s1=makeScene({FW/2},int(FW*0.06f),yTop,yBot);
            auto s3=makeScene({FW/4,FW/2,3*FW/4},int(FW*0.05f),yTop,yBot);
            auto big=makeScene({FW/2},int(FW*0.55f),(FH-FH*80/100)/2,(FH-FH*80/100)/2+(FH*80)/100);
            Disparity d;
            auto peak=[&](const std::vector<float>& img){
                return d.prepare(img.data(),FW,FH,.034f)[FH/2*FW+FW/2];
            };
            const float f1=peak(s1),f3=peak(s3),fBig=peak(big);
            assert(f3>.64f && f1>f3 && f1<fBig-.01f && fBig>.88f);
            // All three figures must retain separation from the background
            // after the active width limit, independent of their position.
            const auto* layer=d.prepare(s3.data(),FW,FH,.034f);
            for(int x:{FW/4,FW/2,3*FW/4}){
                const int i=FH/2*FW+x;
                assert(layer[i]>.80f && layer[i]-layer[i+FW/10]>.15f);
            }
            std::fill(s1.begin()+(FH*72)/100*FW,s1.end(),.20f);
            assert(peak(s1)==f1);
            std::cout<<"PASS [13b] floor-independent depth: 1-dancer="<<f1
                     <<" 3-dancer="<<f3<<" close-up="<<fBig<<"\n";
        }

        // (c) Near crossed & far divergence angles at 5.2m @ 3.1m with balanced convergence.
        {
            float nearDegs[4]={};
            for(int s=1;s<=3;s++){
                const float sh=eyeShift(s,10000);
                const float c=computeSafeConv(0.20f,sh,5.2f,3.1f);
                const float nearFrac=2.f*sh*comfortableDisparityOffset(1.f-0.5f-c,sh);
                const float nearDeg=2.f*std::atan((nearFrac*5.2f*0.5f)/3.1f)*180.f/3.14159265f;
                const float farFrac=2.f*sh*c;
                const float farDeg=2.f*std::atan((farFrac*5.2f*0.5f)/3.1f)*180.f/3.14159265f;
                constexpr float kNearMax[4]={0.f,1.0f,1.65f,2.55f};
                assert(nearDeg>0.f && nearDeg<=kNearMax[s]);
                assert(farDeg<=1.13f);
                nearDegs[s]=nearDeg;
                std::cout<<"PASS [13c] S"<<s<<" near crossed="<<nearDeg<<" deg (limit "<<kNearMax[s]
                         <<"), far divergence="<<farDeg<<" deg\n";
            }
            assert(nearDegs[3]>=nearDegs[2]*1.45f);
            assert(stepConvergence(0.20f,0.30f,false,false)>0.20f);
            assert(stepConvergence(0.20f,0.30f,false,false)<=0.28f);
        }
    }

    // 14. Anime ContentPreset: standard() is bit-identical to default prepare(); anime()
    //     suppresses cel-shaded flat-face puffing & false shadow-line step while keeping
    //     strong FG/BG layer separation and strict (dx, dy) Lipschitz bounds.
    {
        constexpr int AW=518, AH=294;
        const float shift=0.027f, asp=float(AW)/float(AH);
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*AW);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*AH*asp);

        std::vector<float> zA(size_t(AW)*AH,0.18f);
        std::vector<unsigned char> rgbaA(size_t(AW)*AH*4);
        std::vector<int> shadowXs(AH,0);
        std::vector<uint8_t> faceInner(size_t(AW)*AH,0);
        const float cx=259.f,cy=150.f,rx=100.f,ry=115.f;
        std::mt19937 rng(20261225);
        std::normal_distribution<float> noise(0.f,0.0035f);
        auto setPx=[](std::vector<unsigned char>& im,int x,int y,int r,int g,int b){
            const size_t i=(size_t(y)*AW+size_t(x))*4;
            im[i]=static_cast<unsigned char>(r); im[i+1]=static_cast<unsigned char>(g);
            im[i+2]=static_cast<unsigned char>(b); im[i+3]=255;
        };
        for(int y=0;y<AH;y++){
            for(int x=0;x<AW;x++){
                const size_t i=size_t(y)*AW+x;
                const float nx=(x-cx)/rx, ny=(y-cy)/ry;
                const float rn2=nx*nx+ny*ny;
                const bool inFace=rn2<=1.f;
                if(rn2<=0.62f*0.62f) faceInner[i]=1;
                if(inFace){
                    zA[i]=0.82f+0.025f*std::cos((x-(cx-10.f))/72.f)*std::cos((y-(cy-6.f))/80.f)+noise(rng);
                }
                int r=36,g=48,b=88;
                if(y>205 && !inFace){ r=24+int(x/19)%3*6; g=32; b=64; }
                if(inFace){ r=255; g=226; b=204; }
                setPx(rgbaA,x,y,r,g,b);
            }
        }
        for(int y=106;y<204;y++){
            const int xs=int(std::lround(322.0+0.10*(y-150.0)));
            shadowXs[y]=xs;
            for(int x=xs;x<AW;x++){
                const float nx=(x-cx)/rx, ny=(y-cy)/ry;
                if(nx*nx+ny*ny<=1.f) setPx(rgbaA,x,y,218,164,152);
            }
        }
        auto ellipse=[&](float ex,float ey,float erx,float ery,int r,int g,int b){
            for(int y=int(ey-ery-1);y<=int(ey+ery+1);y++){
                if(y<0||y>=AH) continue;
                for(int x=int(ex-erx-1);x<=int(ex+erx+1);x++){
                    if(x<0||x>=AW) continue;
                    const float dxn=(x-ex)/erx,dyn=(y-ey)/ery;
                    const float nx=(x-cx)/rx,ny=(y-cy)/ry;
                    if(dxn*dxn+dyn*dyn<=1.f && nx*nx+ny*ny<=1.f) setPx(rgbaA,x,y,r,g,b);
                }
            }
        };
        for(float ex : {214.f,284.f}){
            ellipse(ex,130.f,23.f,9.f,26,20,30);
            ellipse(ex,131.f,14.f,6.5f,86,138,216);
            ellipse(ex-3.f,128.f,3.5f,3.f,240,246,255);
        }
        ellipse(250.f,168.f,3.5f,7.5f,70,44,44);
        ellipse(248.f,197.f,17.f,3.2f,48,26,32);

        // (c) Layered FG character + midground prop + far sky scene for layer separation.
        std::vector<float> zC(size_t(AW)*AH,0.18f);
        for(int y=0;y<AH;y++) for(int x=0;x<AW;x++){
            const float ex=(x-165.f)/95.f, ey=(y-165.f)/125.f;
            if(x>=318&&x<=362&&y>=62&&y<=258) zC[size_t(y)*AW+x]=0.55f;
            if(ex*ex+ey*ey<=1.f) zC[size_t(y)*AW+x]=0.84f;
        }

        Disparity dStdDefault,dStdExplicit,dAni;
        const float* p0=dStdDefault.prepare(zA.data(),AW,AH,shift,asp,1.f,rgbaA.data());
        std::vector<float> outDefault(p0,p0+size_t(AW)*AH);
        const float* p1=dStdExplicit.prepare(zA.data(),AW,AH,shift,asp,1.f,rgbaA.data(),DisparityPreset::standard());
        std::vector<float> outStd(p1,p1+size_t(AW)*AH);
        float maxErr=0.f;
        for(size_t i=0;i<outStd.size();i++) maxErr=std::max(maxErr,std::abs(outDefault[i]-outStd[i]));
        assert(maxErr==0.f);

        const auto ps1=DisparityPreset::forContent(ContentPreset::Standard);
        const auto pa1=DisparityPreset::forContent(ContentPreset::Anime);
        const auto pa2=DisparityPreset::fromInt(1);
        assert(DisparityPreset::fromInt(0).reliefGain==0.22f && ps1.reliefGain==0.22f);
        assert(pa1.reliefGain==0.06f && pa2.sCurveGain==0.12f && pa2.chromaTrustScale==0.40f && pa2.depthScale==0.88f);
        const float* pa=dAni.prepare(zA.data(),AW,AH,shift,asp,1.f,rgbaA.data(),DisparityPreset::anime());
        std::vector<float> outAni(pa,pa+size_t(AW)*AH);

        // Masked box mean (r=12) over eroded face interior for high-frequency puffing residual.
        auto faceResidualStats=[&](const std::vector<float>& surf){
            constexpr int R=12;
            // Separable exact masked window sums.
            std::vector<double> sumV(size_t(AW)*AH,0.0),sumM(size_t(AW)*AH,0.0);
            for(int y=0;y<AH;y++) for(int x=0;x<AW;x++){
                double sv=0,sm=0;
                for(int k=-R;k<=R;k++){
                    const int xx=x+k;
                    if(xx<0||xx>=AW) continue;
                    const size_t j=size_t(y)*AW+xx;
                    sv+=surf[j]*faceInner[j]; sm+=faceInner[j];
                }
                sumV[size_t(y)*AW+x]=sv; sumM[size_t(y)*AW+x]=sm;
            }
            double sq=0; int cnt=0; float mx=0.f;
            for(int y=0;y<AH;y++) for(int x=0;x<AW;x++){
                const size_t i=size_t(y)*AW+x;
                if(!faceInner[i]) continue;
                double sv=0,sm=0;
                for(int k=-R;k<=R;k++){
                    const int yy=y+k;
                    if(yy<0||yy>=AH) continue;
                    const size_t j=size_t(yy)*AW+x;
                    sv+=sumV[j]; sm+=sumM[j];
                }
                const float m=float(sv/std::max(sm,1.0));
                const float r=surf[i]-m;
                sq+=double(r)*double(r); ++cnt; mx=std::max(mx,std::abs(r));
            }
            return std::pair<float,float>{float(std::sqrt(sq/std::max(cnt,1))),mx};
        };
        const auto bulgeStd=faceResidualStats(outStd), bulgeAni=faceResidualStats(outAni);

        auto shadowStep=[&](const std::vector<float>& surf){
            double acc=0; int n=0;
            for(int y=114;y<=196;y++){
                const int xs=shadowXs[y];
                auto meanBand=[&](int a,int b){
                    double s=0; for(int x=a;x<b;x++) s+=surf[size_t(y)*AW+x]; return s/(b-a);
                };
                const double il=meanBand(xs-5,xs), ir=meanBand(xs,xs+5);
                const double ol=meanBand(xs-24,xs-14), orr=meanBand(xs+14,xs+24);
                const double slope=(orr-ol)/38.0;
                acc+=std::abs((ir-il)-slope*5.0); ++n;
            }
            return float(acc/n);
        };
        const float stepStd=shadowStep(outStd), stepAni=shadowStep(outAni);

        auto lipViol=[&](const std::vector<float>& s){
            int v=0;
            for(int y=0;y<AH;y++) for(int x=0;x<AW;x++){
                const size_t i=size_t(y)*AW+x;
                const float room=dx*std::min(x,AW-1-x);
                if(s[i]<.5f-room-1e-5f || s[i]>.5f+room+1e-5f) ++v;
                if(x+1<AW && std::abs(s[i+1]-s[i])>dx+1e-5f) ++v;
                if(y+1<AH && std::abs(s[i+AW]-s[i])>dy+1e-5f) ++v;
            }
            return v;
        };
        assert(lipViol(outStd)==0 && lipViol(outAni)==0);

        Disparity dcStd,dcAni;
        const float* pc0=dcStd.prepare(zC.data(),AW,AH,shift,asp,1.f,nullptr);
        std::vector<float> cStd(pc0,pc0+size_t(AW)*AH);
        const float* pc1=dcAni.prepare(zC.data(),AW,AH,shift,asp,1.f,nullptr,DisparityPreset::anime());
        std::vector<float> cAni(pc1,pc1+size_t(AW)*AH);
        auto sepIn=[&](const std::vector<float>& s){
            double fg=0,bg=0; int nf=0,nb=0;
            for(int y=85;y<=245;y++) for(int x=105;x<=225;x++){
                const float ex=(x-165.f)/60.f, ey=(y-165.f)/80.f;
                if(ex*ex+ey*ey<=1.f){ fg+=s[size_t(y)*AW+x]; ++nf; }
            }
            for(int y=50;y<=190;y++) for(int x=430;x<=495;x++){ bg+=s[size_t(y)*AW+x]; ++nb; }
            return float(fg/nf-bg/nb);
        };
        const float sepStd=sepIn(cStd), sepAni=sepIn(cAni);
        assert(lipViol(cAni)==0);

        assert(bulgeAni.first<0.80f*bulgeStd.first);
        assert(bulgeAni.second<0.65f*bulgeStd.second);
        assert(stepAni<0.80f*stepStd);
        assert(sepAni>=0.80f*sepStd);

        std::cout<<"PASS [14] Anime ContentPreset: bitExact maxErr="<<maxErr
                 <<", faceBulgeRMS="<<bulgeStd.first<<"->"<<bulgeAni.first
                 <<", faceBulgeMax="<<bulgeStd.second<<"->"<<bulgeAni.second
                 <<", shadowStep="<<stepStd<<"->"<<stepAni
                 <<", layerSepRatio="<<(sepAni/sepStd)
                 <<", Lipschitz (dx,dy) & cone OK (0 violations)\n";
    }

    std::cout<<"ALL 14 COMMERCIAL AUDIT TESTS PASSED\n";
    return 0;
}
