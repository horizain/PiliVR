#pragma once
#include "depth_cadence.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// Each stream owns only the last successful, undecayed recurrent state.
// Allocate once per stream. Call after a cut/settings change is known and bind to
// the validated 1x21x37x16 FP32 NHWC state ports of the two-input R1 graph.
namespace pilivr_r1 {
inline constexpr char graphName[]="da2_r1_518";

class State {
public:
    static constexpr int elements=21*37*16;
    void reset() { last_=pendingPts_=0; pending_=false; }
    int64_t pts() const {return last_;}
    bool begin(DepthAction action,const DepthCadenceInput& info,float* in,
               bool backendOrModelChanged=false,int64_t gapNs=DepthCadenceConfig{}.maxGapNs) {
        if(action!=DepthAction::InferFull)return false;
        if(!in){reset();return false;}
        const auto pts=info.ptsNs;
        const bool carry=!pending_ && last_>0 && pts>last_ && pts-last_<=gapNs &&
            !info.sceneCut && !info.settingsChanged && !info.pausedOrPreview && !backendOrModelChanged;
        if(carry){
            const float beta=std::exp(-float(pts-last_)/180000000.f);
            for(int i=0;i<elements;++i) in[i]=beta*state_[i];
        }else std::fill_n(in,elements,0.f);
        pendingPts_=info.pausedOrPreview ? 0 : pts;
        pending_=true;
        return true;
    }
    bool finish(bool accepted,const float* out){
        if(!pending_ || !accepted || !out){reset();return false;}
        for(int i=0;i<elements;++i){
            if(!std::isfinite(out[i])){reset();return false;}
        }
        last_=pendingPts_;
        pending_=false;
        if(last_>0)std::copy_n(out,elements,state_.begin());
        return true;
    }
private:
    std::array<float,elements> state_{};
    int64_t last_=0,pendingPts_=0;
    bool pending_=false;
};
} // namespace pilivr_r1
