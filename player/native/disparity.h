#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Single-eye horizontal shift factor as a fraction of eye width.
// Calibrated against Pico official spatial photos (p95 binocular disparity ~3.1-3.3%
// of eye width) while keeping uncrossed background divergence below human IPD.
inline float eyeShift(int strength,int baseline){
    constexpr float ranges[]={0.f,.028f,.042f,.054f};
    return ranges[std::clamp(strength,0,3)]*(std::clamp(baseline,8000,12500)*.0001f);
}

// Physical IPD-safe convergence cap.
// Guarantees uncrossed far-background binocular disparity (2 * shift * convBase)
// never exceeds safe angular divergence (~0.75 deg) or safe physical separation
// (4.6 cm, well under average 6.3 cm adult IPD) on the current cinema screen.
inline float computeSafeConv(float convBase,float shift,float screenWidthM=5.2f,float viewDistM=3.6f){
    if(shift<=1.e-5f) return 0.f;
    const float w=std::max(screenWidthM,0.5f);
    const float d=std::max(viewDistM,0.5f);
    // Physical cap: 4.6 cm total binocular separation -> 2.3 cm per eye.
    const float ipdCap=0.023f/w;
    // Angular cap: ~0.75 deg total divergence (tan(0.75 deg) = 0.01309) -> half per eye.
    const float angCap=(0.01309f*d*0.5f)/w;
    const float maxPerEyeShift=std::min(ipdCap,angCap);
    return std::clamp(std::min(convBase,maxPerEyeShift/shift),0.f,0.14f);
}

// Work in normalized inverse depth. The two eyes share a single surface,
// so their displacements remain equal and opposite at every output pixel.
struct Disparity {
    std::vector<float> surface,upper,clean,refined;
    // Reusable per-instance scratch buffers (thread-safe, zero per-frame allocations).
    std::vector<float> gL,gMeanP,gCorrL,gCorrLP,gA,gBcoef,gMA,gMB,gTmp,gBoxTmp,gRowSum;

    // Horizontal-memory-order separable box mean (cache-friendly, thread-safe).
    void boxMean(const float* in,float* out,int w,int h,int r){
        const int n=w*h;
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

    // Unified 3x3 outlier-resistant median filter (single code path for interior & borders).
    static void despike3x3(const float* depth,std::vector<float>& out,int w,int h){
        out.resize(size_t(w)*h);
        for(int y=0;y<h;y++){
            const int row=y*w;
            for(int x=0;x<w;x++){
                const int i=row+x;
                const float v=depth[i];
                float q[8];
                int n=0,farCnt=0;
                if(y>0&&y<h-1&&x>0&&x<w-1){
                    q[0]=depth[i-w-1];q[1]=depth[i-w];q[2]=depth[i-w+1];
                    q[3]=depth[i-1];                  q[4]=depth[i+1];
                    q[5]=depth[i+w-1];q[6]=depth[i+w];q[7]=depth[i+w+1];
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
                            const float nv=depth[ny*w+nx];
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
    void guidedRGB(const float* p,const unsigned char* rgba,std::vector<float>& out,int w,int h){
        const int n=w*h,r=2;
        const float eps=.0010f;
        gL.resize(n);gMeanP.resize(n);gCorrL.resize(n);gCorrLP.resize(n);
        gA.resize(n);gBcoef.resize(n);gMA.resize(n);gMB.resize(n);gTmp.resize(n);
        constexpr float kInv255=1.f/255.f;
        for(int i=0;i<n;i++){
            const unsigned char* q=rgba+size_t(i)*4;
            gL[i]=(0.2126f*q[0]+0.7152f*q[1]+0.0722f*q[2])*kInv255;
        }
        boxMean(gL.data(),gTmp.data(),w,h,r);
        boxMean(p,gMeanP.data(),w,h,r);
        for(int i=0;i<n;i++) gCorrL[i]=gL[i]*gL[i];
        boxMean(gCorrL.data(),gCorrL.data(),w,h,r);
        for(int i=0;i<n;i++) gCorrLP[i]=gL[i]*p[i];
        boxMean(gCorrLP.data(),gCorrLP.data(),w,h,r);
        for(int i=0;i<n;i++){
            const float var=std::max(0.f,gCorrL[i]-gTmp[i]*gTmp[i]);
            const float cov=gCorrLP[i]-gTmp[i]*gMeanP[i];
            gA[i]=cov/(var+eps);
            gBcoef[i]=gMeanP[i]-gA[i]*gTmp[i];
        }
        boxMean(gA.data(),gMA.data(),w,h,r);
        boxMean(gBcoef.data(),gMB.data(),w,h,r);
        for(int i=0;i<n;i++) gTmp[i]=std::clamp(gMA[i]*gL[i]+gMB[i],0.f,1.f);

        // Stage 2: RGB joint-bilateral snap (preserves raw crispness at strong color edges
        // while keeping smooth guided-filter interiors).
        out.resize(n);
        auto rgbDist2=[&](int a,int b)->float{
            const unsigned char* qa=rgba+size_t(a)*4;
            const unsigned char* qb=rgba+size_t(b)*4;
            const float dr=(float(qa[0])-float(qb[0]))*kInv255;
            const float dg=(float(qa[1])-float(qb[1]))*kInv255;
            const float db=(float(qa[2])-float(qb[2]))*kInv255;
            return dr*dr+dg*dg+db*db;
        };
        for(int y=0;y<h;y++){
            const int row=y*w;
            const int yu=std::max(0,y-1)*w,yd=std::min(h-1,y+1)*w;
            for(int x=0;x<w;x++){
                const int i=row+x;
                const int xl=row+std::max(0,x-1),xr=row+std::min(w-1,x+1);
                const float dL=rgbDist2(i,xl),dR=rgbDist2(i,xr);
                const float dU=rgbDist2(i,yu+x),dD=rgbDist2(i,yd+x);
                const float maxColorEdge=std::max(std::max(dL,dR),std::max(dU,dD));
                // On strong RGB edges, trust the unblurred edge-aligned raw depth p[i]
                // rather than the luma-blurred guided output gTmp[i].
                const float edgeTrust=std::clamp((maxColorEdge-0.02f)/0.12f,0.f,1.f);
                const float base=gTmp[i]+edgeTrust*(p[i]-gTmp[i]);
                // 5-tap RGB joint bilateral polish.
                const float wL=std::exp(-dL*28.f),wR=std::exp(-dR*28.f);
                const float wU=std::exp(-dU*28.f)*0.7f,wD=std::exp(-dD*28.f)*0.7f;
                const float vL=gTmp[xl]+edgeTrust*(p[xl]-gTmp[xl]);
                const float vR=gTmp[xr]+edgeTrust*(p[xr]-gTmp[xr]);
                const float vU=gTmp[yu+x]+edgeTrust*(p[yu+x]-gTmp[yu+x]);
                const float vD=gTmp[yd+x]+edgeTrust*(p[yd+x]-gTmp[yd+x]);
                out[i]=std::clamp((base+wL*vL+wR*vR+wU*vU+wD*vD)/(1.f+wL+wR+wU+wD),0.f,1.f);
            }
        }
    }

    // Shared with the depth-map preview shader, which undoes remap() so the
    // 3D preview keeps the same 0=far,1=near scale as the 2D one.
    static constexpr float Exponent=1.25f;
    static float remap(float depth,float /*space*/=1.f){
        const float t=std::clamp(depth,0.f,1.f);
        return std::clamp(.5f+.5f*std::pow(t,Exponent),0.f,1.f);
    }
    static float unmap(float disparity,float /*space*/=1.f){
        const float t=std::clamp(disparity*2.f-1.f,0.f,1.f);
        return std::pow(t,1.f/Exponent);
    }

    // Prepare the slope-bounded disparity surface for continuous inverse-warp rendering.
    const float* prepare(const float* depth,int width,int height,float shift,float aspect=16.f/9,float space=1.f,const unsigned char* guide=nullptr){
        if(shift<=0.f) return depth;
        const int nPix=width*height;
        surface.resize(nPix);
        upper.resize(nPix);

        despike3x3(depth,clean,width,height);
        const float* source=clean.data();
        if(guide){
            guidedRGB(clean.data(),guide,refined,width,height);
            source=refined.data();
        }

        // Meso-scale 3D relief boost (depth unsharp mask).
        gTmp.resize(nPix);
        boxMean(source,gTmp.data(),width,height,10);
        refined.resize(nPix);
        for(int i=0;i<nPix;i++){
            const float v=source[i];
            refined[i]=std::clamp(v+0.14f*(v-gTmp[i]),0.f,1.f);
        }
        source=refined.data();

        // Strict shear & stretch bounds (dx <= 0.30, dy <= 0.36):
        // Guarantees background separation at w/5, single-eye stretch <= 1.42x,
        // and strict Banach contraction (Lipschitz <= 0.30, 0.30^4 = 0.0081).
        const float dx=std::min(.30f,30.f*shift)/(shift*width);
        const float dy=std::min(.36f,36.f*shift)/(shift*height*aspect);
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));

        for(int y=0;y<height;y++){
            const int row=y*width;
            for(int x=0;x<width;x++){
                float d=remap(source[row+x],space);
                d=std::clamp(d,.5f-halfLimit,.5f+halfLimit);
                upper[row+x]=surface[row+x]=d;
            }
            for(int i=row+1;i<row+width;i++){
                upper[i]=std::max(upper[i],upper[i-1]-dx);
                surface[i]=std::min(surface[i],surface[i-1]+dx);
            }
            for(int i=row+width-2;i>=row;i--){
                upper[i]=std::max(upper[i],upper[i+1]-dx);
                surface[i]=std::min(surface[i],surface[i+1]+dx);
            }
        }
        for(int i=width;i<nPix;i++){
            upper[i]=std::max(upper[i],upper[i-width]-dy);
            surface[i]=std::min(surface[i],surface[i-width]+dy);
        }
        for(int y=height-2;y>=0;y--){
            const int row=y*width;
            for(int i=row;i<row+width;i++){
                upper[i]=std::max(upper[i],upper[i+width]-dy);
                surface[i]=std::min(surface[i],surface[i+width]+dy);
            }
        }
        for(int row=0;row<nPix;row+=width){
            for(int x=0;x<width;x++){
                const int i=row+x;
                const float room=dx*std::min(x,width-1-x);
                // 0.70/0.30 envelope keeps foreground subjects rigidly proportional
                // (avoiding wide/flat distortion on torso/face) while limiting
                // background skirt expansion between narrow gaps.
                surface[i]=std::clamp(.70f*upper[i]+.30f*surface[i],.5f-room,.5f+room);
            }
        }
        return surface.data();
    }

    // Compute p5/p50/p95 binocular total disparity (% of eye width) accounting for
    // the convergence plane and border cone.
    struct DisparityMetrics {
        float p5Pct=0.f,p50Pct=0.f,p95Pct=0.f,spanPct=0.f;
    };
    static DisparityMetrics measure(const float* surf,int width,int height,float shift,float convBase){
        DisparityMetrics m{};
        if(!surf||width<=0||height<=0||shift<=0.f) return m;
        int bins[512]{};
        int total=0;
        const int x0=width/20,x1=width-x0;
        for(int y=0;y<height;y+=2){
            for(int x=x0;x<x1;x+=2){
                const float u=float(x)/std::max(1,width-1);
                const float border=std::clamp(std::min(u,1.f-u)/0.045f,0.f,1.f);
                const float d=surf[y*width+x];
                const float dispPct=2.f*shift*(d-.5f-convBase*border)*100.f;
                const int idx=std::clamp(int((dispPct+5.f)*(511.f/10.f)),0,511);
                bins[idx]++;
                total++;
            }
        }
        if(total==0) return m;
        auto pct=[&](int p)->float{
            int acc=0,target=total*p/100;
            for(int i=0;i<512;i++){
                acc+=bins[i];
                if(acc>=target) return (float(i)/511.f)*10.f-5.f;
            }
            return 5.f;
        };
        m.p5Pct=pct(5);m.p50Pct=pct(50);m.p95Pct=pct(95);
        m.spanPct=m.p95Pct-m.p5Pct;
        return m;
    }
};
