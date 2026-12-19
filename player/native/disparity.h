#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

inline float eyeShift(int strength,int baseline){
    constexpr float ranges[]={0.f,.005f,.010f,.014f};
    return ranges[std::clamp(strength,0,3)]*(std::clamp(baseline,8000,12500)*.0001f);
}

// Work in normalized inverse depth. The two eyes share a single surface,
// so their displacements remain equal and opposite at every output pixel.
struct Disparity {
    std::vector<float> surface,upper,clean;

    static float remap(float depth,float space=1.f){
        // Start with the monotone inverse-depth curve used by the renderer.
        // Apply a signed power around the screen plane. The power is monotone,
        // keeps the screen plane fixed, and lets the foreground/background have
        // separate conservative gains without changing their order.
        const float z=std::clamp(depth,0.f,1.f)-.5f;
        const float base=z*(1.65f/(1.f+2.6f*z*z));
        const float u=std::clamp(std::abs(base)*2.f,0.f,1.f);
        const float delta=std::clamp(space,.75f,1.35f)-1.f;
        const float gamma=z>=0.f?1.f-.30f*delta:1.f+.18f*delta;
        const float signedGain=std::copysign(.5f*std::pow(u,gamma),base);
        return std::clamp(.5f+signedGain,0.f,1.f);
    }

    const float* prepare(const float* depth,int width,int height,float shift,float aspect=16.f/9,float space=1.f){
        if(shift<=0.f)return depth;
        surface.resize(width*height);
        upper.resize(width*height);
        clean.resize(width*height);
        // Remove isolated depth spikes while preserving genuine object edges.
        // A pixel is replaced only when five of its eight neighbours agree.
        auto at=[&](int x,int y){ return depth[y*width+x]; };
        for(int y=0;y<height;y++) for(int x=0;x<width;x++){
            const int i=y*width+x;
            float v=depth[i], q[8]; int n=0;
            for(int oy=-1;oy<=1;oy++) for(int ox=-1;ox<=1;ox++)
                if((ox||oy)&&x+ox>=0&&x+ox<width&&y+oy>=0&&y+oy<height) q[n++]=at(x+ox,y+oy);
            std::sort(q,q+n);
            float med=q[n/2], near=0.f;
            for(int k=0;k<n;k++) near+=std::abs(q[k]-med)<.045f;
            clean[i]=(near>=5.f && std::abs(v-med)>.09f)?med:v;
        }
        // Limit horizontal magnification and vertical shear in film pixels.
        // For a wide film a depth texel spans fewer vertical pixels.
        const float dx=std::min(.185f,18.f*shift)/(shift*width);
        const float dy=std::min(.32f,28.f*shift)/(shift*height*aspect);
        for(int y=0;y<height;y++){
            int row=y*width;
            for(int x=0;x<width;x++){
                const float d=remap(clean[row+x],space);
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
                surface[i]=std::clamp(.5f*(surface[i]+upper[i]),.5f-room,.5f+room);
            }
        }
        return surface.data();
    }
};
