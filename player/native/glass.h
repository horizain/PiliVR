#pragma once
#include "panel_geometry.h"
#include <array>
#include <cmath>
#include <cstdint>

// One persistent lens per selected row. Its position is independent of both
// hit regions and labels, even when the user changes direction mid-slide.
struct Glass {
    struct Motion {
        Target goal{};
        float from=0;
        int64_t start=0;
        static float mid(const Target& v){return (v.left+v.right)*.5f;}
        float center(int64_t t) const {
            float u=std::clamp(float(t-start)/175000000.f,0.f,1.f);
            return from+(mid(goal)-from)*(u*u*(3.f-2.f*u));
        }
    };
    static constexpr int capacity=8;
    std::array<Motion,capacity> motion{};
    std::array<float,capacity*4> rects{};
    int active=0,kind=HIDDEN;
    float x=485.f,y=48.f;
    int64_t previous=0;
    void reset(){active=0;kind=HIDDEN;previous=0;}
    void assign(const std::vector<Target>& boxes,int panel,int64_t t){
        const auto old=motion;
        const int n=active;
        active=0;
        for(auto b:boxes){
            if(active==capacity)break;
            if(b.right<=b.left||b.bottom<=b.top)continue;
            Motion m{b,Motion::mid(b),t};
            // -1 is a free-standing button. Other IDs identify option rows.
            if(kind==panel&&b.id<-1){
                for(int j=0;j<n;j++){
                    const auto& a=old[j].goal;
                    if(a.id==b.id&&a.top==b.top&&a.bottom==b.bottom){
                        if(a.left==b.left&&a.right==b.right)m=old[j];
                        else m.from=old[j].center(t);
                        break;
                    }
                }
            }
            motion[active++]=m;
        }
        kind=panel;
    }
    bool update(int64_t t,const Ray& ray,bool cursor) {
        if(!active)return false;
        bool dirty=false;
        for(int i=0;i<active;i++){
            auto& m=motion[i];auto& b=m.goal;
            float cx=m.center(t);
            float u=std::clamp(float(t-m.start)/175000000.f,0.f,1.f);
            float swell=std::min(10.f,std::abs(m.from-Motion::mid(b))*.045f)*4.f*u*(1.f-u);
            const float v[]={cx,.5f*(b.top+b.bottom),.5f*(b.right-b.left)+swell,.5f*(b.bottom-b.top)-.16f*swell};
            for(int k=0;k<4;k++){
                auto& f=rects[4*i+k];
                if(f!=v[k])dirty=true;
                f=v[k];
            }
        }
        // Ignore tracking jitter. Idle panels reuse the compositor image.
        const bool valid=cursor&&ray.inside;
        const float tx=valid?ray.x:485.f,ty=valid?ray.y:48.f;
        const float dx=tx-x,dy=ty-y;
        if((!previous||t-previous>=21000000||dirty)&&(dx*dx+dy*dy>25.f)){
            const float follow=!previous?1.f:std::clamp(float(t-previous)/45500000.f,.18f,1.f);
            x+=dx*follow;y+=dy*follow;
            dirty=true;previous=t;
        }
        return dirty;
    }
};
