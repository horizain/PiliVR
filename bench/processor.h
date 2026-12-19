#pragma once
#include "decoder.h"
struct Processor {
    int w,h,n;
    std::vector<uint8_t> y,uv,rgb;
    std::vector<float> raw,dl;
    Processor(int w,int h):w(w),h(h),n(w*h),y(n),uv(2*n),rgb(3*n),raw(n),dl(2*n){}
    ncnn::Mat input(Engine& engine,const Decoder& d) {
        require(d.color==21,"stereo pipeline expects linear NV12");
        ncnn::resize_bilinear_c1(d.data,d.w,d.h,d.stride,y.data(),w,h,w);
        ncnn::resize_bilinear_c2(d.chroma(),d.w/2,d.h/2,d.stride,uv.data(),w,h,w*2);
        // BT.709, studio range. Scale Y and UV directly before conversion to RGB.
        auto clip=[](int a) -> uint8_t { return uint8_t(std::clamp((a+128)>>8,0,255)); };
        for (int i=0;i<n;i++) {
            int l=(int(y[i])-16)*298, u=int(uv[2*i])-128, v=int(uv[2*i+1])-128;
            rgb[i*3+0]=clip(l+459*v);
            rgb[i*3+1]=clip(l-55*u-136*v);
            rgb[i*3+2]=clip(l+541*u);
        }
        return engine.prepare(rgb.data(),w,h);
    }
    void post(bool smooth) {
        // Estimate 1st and 99th percentiles. Quantization only affects the two
        // range limits, not depth values. No future frame is used.
        float lo=raw[0],hi=lo;
        for (float v:raw) {
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite video depth");
            lo=std::min(lo,v);
            hi=std::max(hi,v);
        }
        require(hi-lo>1e-6f,"flat video depth");
        int counts[512]{};
        const float scale=511.f/(hi-lo);
        for (float v:raw) counts[std::min(511,int((v-lo)*scale))]++;
        int k=0,m=511,t=0;
        while(k<510 && (t+=counts[k])<n/100) k++;
        t=0;
        while(m>1 && (t+=counts[m])<n/100) m--;
        float start=lo+float(k)/scale, inv=scale/std::max(m-k,1);
        if (smooth) {
            int changed=0;
            for(int i=0;i<n;i+=16) changed+=(std::abs(y[i]/255.f-dl[2*i+1])>.16f);
            if (changed>n/48) smooth=false;
        }
        for(int i=0;i<n;i++) {
            float v=std::clamp((raw[i]-start)*inv,0.f,1.f);
            float luma=y[i]/255.f;
            if (smooth) {
                // Dampen small fluctuations, release history on motion/depth discontinuities.
                float prev=dl[2*i], dy=std::abs(luma-dl[2*i+1]), dz=std::abs(v-prev);
                float history=.66f*std::max(0.f,1.f-8*dy)*std::max(0.f,1.f-5*dz);
                v+=(prev-v)*history;
            }
            dl[2*i]=v;
            dl[2*i+1]=luma;
        }
    }
};
