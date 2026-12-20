#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

inline float eyeShift(int strength,int baseline){
    // Calibrated against the 7 Pico official spatial photos in 3d_picture
    // (p95 binocular disparity ~3.1-3.3% of eye width) while keeping uncrossed
    // background disparity strictly below human IPD on a 5.2m cinema screen.
    constexpr float ranges[]={0.f,.028f,.042f,.054f};
    return ranges[std::clamp(strength,0,3)]*(std::clamp(baseline,8000,12500)*.0001f);
}

// Work in normalized inverse depth. The two eyes share a single surface,
// so their displacements remain equal and opposite at every output pixel.
struct Disparity {
    std::vector<float> surface,upper,clean,refined;
    // Reusable scratch buffers for guided filtering (zero per-frame heap allocations).
    std::vector<float> gI,gMeanI,gMeanP,gCorrI,gCorrIP,gA,gB,gMA,gMB,gTmp,gBoxTmp;
    inline static std::vector<float> gRowSum;

    static void boxMean(const float* in,float* out,int w,int h,int r,std::vector<float>& tmp){
        tmp.resize(size_t(w)*h);
        const float inv=1.f/float(2*r+1);
        for(int y=0;y<h;y++){
            const float* row=in+size_t(y)*w;
            float* dst=tmp.data()+size_t(y)*w;
            float sum=0.f;
            for(int k=-r;k<=r;k++) sum+=row[k<0?0:(k>=w?w-1:k)];
            for(int x=0;x<r+1;x++){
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
        // Horizontal-memory-order vertical pass for cache locality (no strided column thrashing).
        gRowSum.assign(size_t(w),0.f);
        float* colSum=gRowSum.data();
        for(int k=-r;k<=r;k++){
            const float* row=tmp.data()+size_t(k<0?0:(k>=h?h-1:k))*w;
            for(int x=0;x<w;x++) colSum[x]+=row[x];
        }
        for(int y=0;y<h;y++){
            float* dst=out+size_t(y)*w;
            for(int x=0;x<w;x++) dst[x]=colSum[x]*inv;
            const int rm=y-r<0?0:y-r;
            const int ad=y+r+1>=h?h-1:y+r+1;
            const float* rRow=tmp.data()+size_t(rm)*w;
            const float* aRow=tmp.data()+size_t(ad)*w;
            for(int x=0;x<w;x++) colSum[x]+=aRow[x]-rRow[x];
        }
    }
    // Edge-aware guided filter: snap the low-resolution depth to the RGB edges.
    void guided(const float* p,const unsigned char* rgba,std::vector<float>& out,int w,int h){
        const int n=w*h,r=2;
        const float eps=.0012f;
        gI.resize(n);gMeanI.resize(n);gMeanP.resize(n);
        gCorrI.resize(n);gCorrIP.resize(n);
        gA.resize(n);gB.resize(n);gMA.resize(n);gMB.resize(n);gTmp.resize(n);
        constexpr float kInv255=1.f/255.f;
        for(int i=0;i<n;i++){
            const unsigned char* q=rgba+size_t(i)*4;
            gI[i]=(.299f*q[0]+.587f*q[1]+.114f*q[2])*kInv255;
        }
        boxMean(gI.data(),gMeanI.data(),w,h,r,gBoxTmp);
        boxMean(p,gMeanP.data(),w,h,r,gBoxTmp);
        for(int i=0;i<n;i++) gTmp[i]=gI[i]*gI[i];
        boxMean(gTmp.data(),gCorrI.data(),w,h,r,gBoxTmp);
        for(int i=0;i<n;i++) gTmp[i]=gI[i]*p[i];
        boxMean(gTmp.data(),gCorrIP.data(),w,h,r,gBoxTmp);
        for(int i=0;i<n;i++){
            const float var=gCorrI[i]-gMeanI[i]*gMeanI[i];
            const float cov=gCorrIP[i]-gMeanI[i]*gMeanP[i];
            gA[i]=cov/(var+eps);
            gB[i]=gMeanP[i]-gA[i]*gMeanI[i];
        }
        boxMean(gA.data(),gMA.data(),w,h,r,gBoxTmp);
        boxMean(gB.data(),gMB.data(),w,h,r,gBoxTmp);
        out.resize(n);
        for(int i=0;i<n;i++) out[i]=std::clamp(gMA[i]*gI[i]+gMB[i],0.f,1.f);
    }

    // Shared with the depth-map preview shader, which undoes remap() so the
    // 3D preview keeps the same 0=far,1=near scale as the 2D one.
    // Convex optical 1/Z curve (Exponent > 1): keeps far background deep while
    // accelerating near foreground forward for natural "near-big, far-small" depth.
    static constexpr float Exponent=1.25f;
    static float remap(float depth,float /*space*/=1.f){
        // Keep 0->0.5 and 1->1.0 so the screen-plane contract holds, while
        // compressing shallow background variation and boosting foreground
        // separation to match Pico official spatial photo depth distribution.
        const float t=std::clamp(depth,0.f,1.f);
        const float e=Exponent;
        return std::clamp(.5f+.5f*std::pow(t,e),0.f,1.f);
    }
    // Inverse of remap() for display: 3D frames store the disparity surface,
    // whose screen plane sits at .5 and never goes dark, so a raw preview
    // looked washed out next to the 2D depth map.
    static float unmap(float disparity,float /*space*/=1.f){
        const float t=std::clamp(disparity*2.f-1.f,0.f,1.f);
        return std::pow(t,1.f/Exponent);
    }

    const float* prepare(const float* depth,int width,int height,float shift,float aspect=16.f/9,float space=1.f,const unsigned char* guide=nullptr){
        if(shift<=0.f)return depth;
        surface.resize(width*height);
        upper.resize(width*height);
        clean.resize(width*height);
        // Remove isolated depth spikes while preserving genuine object edges.
        // A pixel is replaced only when five of its eight neighbours agree.
        // Fast path skips sorting whenever the center pixel is within .09 of its local range.
        for(int y=0;y<height;y++){
            const int row=y*width;
            if(y>0 && y<height-1){
                for(int x=0;x<width;x++){
                    const int i=row+x;
                    const float v=depth[i];
                    if(x>0 && x<width-1){
                        float q[8]={
                            depth[i-width-1],depth[i-width],depth[i-width+1],
                            depth[i-1],depth[i+1],
                            depth[i+width-1],depth[i+width],depth[i+width+1]
                        };
                        int farCnt=0;
                        for(int k=0;k<8;k++) farCnt+=(std::abs(q[k]-v)>.09f);
                        if(farCnt<5){clean[i]=v;continue;}
                        for(int k=1;k<8;k++){
                            float key=q[k];int j=k-1;
                            while(j>=0&&q[j]>key){q[j+1]=q[j];--j;}
                            q[j+1]=key;
                        }
                        const float med=q[4];
                        float near=0.f;
                        for(int k=0;k<8;k++) near+=std::abs(q[k]-med)<.045f;
                        clean[i]=(near>=5.f && std::abs(v-med)>.09f)?med:v;
                    }else{
                        float q[8]; int n=0;
                        for(int oy=-1;oy<=1;oy++) for(int ox=-1;ox<=1;ox++)
                            if((ox||oy)&&x+ox>=0&&x+ox<width) q[n++]=depth[(y+oy)*width+x+ox];
                        for(int k=1;k<n;k++){
                            float key=q[k];int j=k-1;
                            while(j>=0&&q[j]>key){q[j+1]=q[j];--j;}
                            q[j+1]=key;
                        }
                        const float med=q[n/2];
                        float near=0.f;
                        for(int k=0;k<n;k++) near+=std::abs(q[k]-med)<.045f;
                        clean[i]=(near>=5.f && std::abs(v-med)>.09f)?med:v;
                    }
                }
            }else{
                for(int x=0;x<width;x++){
                    const int i=row+x;
                    const float v=depth[i];
                    float q[8]; int n=0;
                    for(int oy=-1;oy<=1;oy++) for(int ox=-1;ox<=1;ox++)
                        if((ox||oy)&&x+ox>=0&&x+ox<width&&y+oy>=0&&y+oy<height) q[n++]=depth[(y+oy)*width+x+ox];
                    for(int k=1;k<n;k++){
                        float key=q[k];int j=k-1;
                        while(j>=0&&q[j]>key){q[j+1]=q[j];--j;}
                        q[j+1]=key;
                    }
                    const float med=q[n/2];
                    float near=0.f;
                    for(int k=0;k<n;k++) near+=std::abs(q[k]-med)<.045f;
                    clean[i]=(near>=5.f && std::abs(v-med)>.09f)?med:v;
                }
            }
        }
        const float* source=clean.data();
        if(guide){
            guided(clean.data(),guide,refined,width,height);
            source=refined.data();
        }
        // Meso-scale 3D relief boost (depth unsharp mask): adds sculptural volume
        // to faces, bodies, and layered objects before slope bounding.
        const int nPix=width*height;
        gTmp.resize(nPix);
        boxMean(source,gTmp.data(),width,height,10,gBoxTmp);
        refined.resize(nPix);
        for(int i=0;i<nPix;i++){
            const float v=source[i];
            refined[i]=std::clamp(v+0.14f*(v-gTmp[i]),0.f,1.f);
        }
        source=refined.data();
        // Tight shear & stretch bounds (dx<=0.36, dy<=0.42) prevent curved limb and
        // diagonal contour warping while preserving full global binocular depth span.
        const float dx=std::min(.36f,36.f*shift)/(shift*width);
        const float dy=std::min(.42f,42.f*shift)/(shift*height*aspect);
        // Bound the continuous part of the map before the envelope pass.
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        for(int y=0;y<height;y++){
            int row=y*width;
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
        // Separable upper and lower envelopes across rows, too. A single
        // spurious depth edge should not kink a shoulder on one scanline.
        for(int i=width;i<width*height;i++){
            upper[i]=std::max(upper[i],upper[i-width]-dy);
            surface[i]=std::min(surface[i],surface[i-width]+dy);
        }
        for(int y=height-2;y>=0;y--){
            int row=y*width;
            for(int i=row;i<row+width;i++){
                upper[i]=std::max(upper[i],upper[i+width]-dy);
                surface[i]=std::min(surface[i],surface[i+width]+dy);
            }
        }
        for(int row=0;row<width*height;row+=width){
            for(int x=0;x<width;x++){
                int i=row+x;
                // Anchor first/last texels at zero offset. Clamping to a cone
                // preserves the slope bound, unlike a final shader vignette.
                float room=dx*std::min(x,width-1-x);
                // Strongly favor the upper envelope (0.80/0.20) so foreground limbs stay
                // rigid while the gentle slope transition happens in the background.
                surface[i]=std::clamp(.80f*upper[i]+.20f*surface[i],.5f-room,.5f+room);
            }
        }
        return surface.data();
    }

    // Sharp un-flattened depth surface for hardware Z-buffered 3D mesh warping.
    // Preserves crisp foreground/background depth cliffs (|dd/dx| matching Pico
    // official 3D photos) without the wide rubber-ramp slope flattening that
    // backward pixel warping required.
    const float* prepareMesh(const float* depth,int width,int height,float shift,const unsigned char* guide=nullptr){
        if(shift<=0.f)return depth;
        const int nPix=width*height;
        surface.resize(nPix);
        clean.resize(nPix);
        for(int y=0;y<height;y++){
            const int row=y*width;
            if(y>0 && y<height-1){
                for(int x=0;x<width;x++){
                    const int i=row+x;
                    const float v=depth[i];
                    if(x>0 && x<width-1){
                        float q[8]={
                            depth[i-width-1],depth[i-width],depth[i-width+1],
                            depth[i-1],depth[i+1],
                            depth[i+width-1],depth[i+width],depth[i+width+1]
                        };
                        int farCnt=0;
                        for(int k=0;k<8;k++) farCnt+=(std::abs(q[k]-v)>.09f);
                        if(farCnt<5){clean[i]=v;continue;}
                        for(int k=1;k<8;k++){
                            float key=q[k];int j=k-1;
                            while(j>=0&&q[j]>key){q[j+1]=q[j];--j;}
                            q[j+1]=key;
                        }
                        const float med=q[4];
                        float near=0.f;
                        for(int k=0;k<8;k++) near+=std::abs(q[k]-med)<.045f;
                        clean[i]=(near>=5.f && std::abs(v-med)>.09f)?med:v;
                    }else{
                        clean[i]=v;
                    }
                }
            }else{
                for(int x=0;x<width;x++) clean[row+x]=depth[row+x];
            }
        }
        const float* source=clean.data();
        if(guide){
            guided(clean.data(),guide,refined,width,height);
            source=refined.data();
        }
        // Meso-scale 3D relief boost (unsharp mask on depth) for sculptural volume.
        gTmp.resize(nPix);
        boxMean(source,gTmp.data(),width,height,10,gBoxTmp);
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        for(int i=0;i<nPix;i++){
            const float v=std::clamp(source[i]+0.26f*(source[i]-gTmp[i]),0.f,1.f);
            surface[i]=std::clamp(remap(v,1.f),.5f-halfLimit,.5f+halfLimit);
        }
        return surface.data();
    }
};
