#pragma once
#include <array>
#include <cmath>

namespace pilivr {

// The early cut detector and depth normalization must compare the same
// points. Stagger rows at 448 / 512 so a vertical pattern cannot alias
// every sample. Keep one entry per 16-pixel bin, including at width 518.
inline int firstSceneSample(int width,int y){
    const int row=width*y;
    return width%16==0 ? row+((5*y)&15) : ((row+15)&~15);
}

// Forward displacement in pixels of the 960 x 536 motion input.
struct Pan {
    float x=0,y=0;
    explicit operator bool() const {return x!=0 || y!=0;}
};

// Non-rigid motion can confirm the same shot without a single camera
// velocity. Never pass an average of opposing movements to the shader.
struct VerifiedMotion {
    Pan camera{};
    float pixels=0.f;
};

// Reuse the two readbacks already needed by the cut detector. A large pan
// can trip both its speed limit and the unregistered scene luma test. A
// cluster here is only a proposal. The actual RGB frames must confirm it.
class MotionEvidence {
    struct Bin {float x=0,y=0; int count=0;};
    static constexpr int radius=16, side=2*radius+1;
    std::array<Bin,side*side> bins{};
    int strongest=0,blocks=0,bad=0;

    void vote(float x,float y){
        // Four-pixel bins retain subpixel precision in the mean. Ignore
        // stationary bars and vectors beyond the useful search range.
        if(std::abs(x)>64 || std::abs(y)>64 || x*x+y*y<16)return;
        const int i=int(x*.25f+radius+.5f)+side*int(y*.25f+radius+.5f);
        auto& b=bins[i];
        b.x+=x;b.y+=y;++b.count;
        if(b.count>bins[strongest].count)strongest=i;
    }
public:
    void add(float fx,float fy,float rx,float ry){
        ++blocks;
        if(!std::isfinite(fx)||!std::isfinite(fy)||!std::isfinite(rx)||!std::isfinite(ry)){
            ++bad;
            return;
        }
        const float dx=fx+rx,dy=fy+ry;
        if(dx*dx+dy*dy>28.f*28.f || std::sqrt(fx*fx+fy*fy)+std::sqrt(rx*rx+ry*ry)>70.f)
            ++bad;
        vote(fx,fy);
        vote(-rx,-ry);
    }
    bool cut() const {return blocks && bad*100>=blocks*45;}
    Pan proposal() const {
        const auto& b=bins[strongest];
        if(!blocks || b.count*10<blocks*2)return {};
        return {b.x/b.count,b.y/b.count};
    }
};

} // namespace pilivr
