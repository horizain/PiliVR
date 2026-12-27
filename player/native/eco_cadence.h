#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace pilivr {

// Keep all decoded RGBs for motion estimation. Two independent media clocks
// decide which inputs go to the depth model and which instants get stereo
// draws. Dropping every third 30 fps input before 2x interpolation would give
// alternating 16.7 / 33.3 ms steps and span cuts with the wrong flow.
struct EcoCadence {
    struct Sample { int64_t pts=0; float phase=.5f; };
    struct Plan {
        std::array<Sample,2> between{};
        int count=0;
        bool source=true;
    };
    int64_t nextDepth=-1,nextVideo=-1;
    static constexpr int64_t tolerance=1000000; // millisecond container timestamps

    static bool eligible(float fps,bool live,bool normal,bool preview){
        return !live&&normal&&!preview&&fps>=23.f&&fps<=30.1f;
    }
    static int64_t interval(float fps){
        return std::abs(fps-29.97f)<.01f||std::abs(fps-23.976f)<.01f?25025000:25000000;
    }
    bool infer(int64_t pts,int64_t period,bool cut){
        if(nextDepth<0||cut||pts<0||pts>nextDepth+2*period||pts<nextDepth-2*period-tolerance){
            nextDepth=pts+2*period;
            return true;
        }
        if(pts+tolerance<nextDepth)return false;
        nextDepth+=2*period;
        return true;
    }
    // Work strictly between consecutive RGB timestamps. A seek, decoder
    // discontinuity or unavailable motion starts with an unblended source.
    Plan plan(int64_t left,int64_t right,int64_t period,bool adjacent){
        const int64_t span=right-left;
        if(!adjacent||left<0||span<period-tolerance||span>2*period+tolerance||
           nextVideo<=left||nextVideo>left+period+tolerance){
            nextVideo=right+period;
            return {};
        }
        Plan out;
        out.source=false;
        while(nextVideo<=right+tolerance&&out.count<2){
            const int64_t target=nextVideo;
            nextVideo+=period;
            if(target>=right-tolerance){
                out.source=true;
                break;
            }
            out.between[out.count++]={target,float(target-left)/float(span)};
        }
        return out;
    }
};

} // namespace pilivr
