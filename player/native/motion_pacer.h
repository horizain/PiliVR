#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace pilivr {

// With frame dropping disabled one update consumes only one queued image.
// Keep outstanding callbacks visible to the worker, even if it was busy
// drawing the previous pair when multiple images became available.
inline uint64_t nextSurfaceSignal(uint64_t consumed,uint64_t signaled,bool ordered){
    return ordered&&signaled>consumed?consumed+1:signaled;
}

// Split the two heavy eye draws across the input interval. This is an
// absolute offset from capture, not a delay added to processing time.
inline int64_t sourcePassOffsetNs(int64_t delta,bool live,bool inspect){
    return !live&&!inspect&&delta>=29000000&&delta<=46000000?delta/2:0;
}

enum class MovieFrame : uint8_t { Direct, Source, Midpoint, Cut, Unpaired, Predicted };

// Image cuts and depth-history resets are independent. When only the depth
// disappears, both adjacent RGBs are still usable. A real cut (or a reset
// between two valid maps) must never sample the incoming shot at half time.
enum class MotionStep { None, Blend, Flat, FadeIn, FadeOut, Predict };

inline MotionStep motionStep(bool adjacent,bool reset,bool boundary,bool inspect,
                             bool leftDepth,bool rightDepth,bool previousFlow){
    if(!adjacent)return MotionStep::None;
    if(!reset&&!boundary)return MotionStep::Blend;
    if(inspect)return MotionStep::None;
    if(!boundary){
        if(!leftDepth)return rightDepth?MotionStep::FadeIn:MotionStep::Flat;
        if(!rightDepth)return MotionStep::FadeOut;
    }
    return leftDepth&&previousFlow?MotionStep::Predict:MotionStep::None;
}

// The producer finishes one midpoint and its right-hand source frame in a
// burst. Keep the fractional phase of the output clock across missed XR ticks.
// The next deadline advances only when a distinct image is selected.
class MotionPacer {
    int64_t due=0,period=0,lastTick=0,fullSince=0;
public:
    void reset(){due=period=lastTick=fullSince=0;}
    void selected(MovieFrame kind){
        if(kind==MovieFrame::Unpaired||kind==MovieFrame::Cut)reset();
    }

    // 'last' is the last image selected from this stream and seek generation.
    // Time and periods are all in nanoseconds, in the predicted display clock.
    uint64_t select(uint64_t last,uint64_t newest,int64_t when,
                    int64_t framePeriod,int64_t displayPeriod,uint64_t capacity){
        if(newest<=last){fullSince=0;return last;}
        if(framePeriod<=0){reset();return last+1;}
        const uint64_t ready=newest-last;
        const int64_t halfTick=std::clamp<int64_t>(displayPeriod,0,framePeriod)/2;
        if(!due||when<lastTick||std::abs(framePeriod-period)>period/10){
            // Align to the arrival of the first pair. A midpoint can only be
            // ready once the next source has arrived.
            due=when+halfTick;
            fullSince=0;
        }
        period=framePeriod;
        lastTick=when;
        // Give an isolated stall (e.g. loading the HUD) one source interval
        // to drain. Bound latency if the producer stays blocked on a full ring.
        if(capacity>3&&ready>=capacity-1){
            if(!fullSince)fullSince=when;
            else if(when-fullSince>=2*period){
                fullSince=0;
                due=when+period;
                return last+1+2*((ready-2)/2);
            }
        }else if(capacity<=3||ready<capacity-2){
            fullSince=0;
        }
        // With more than one pair waiting, spend this display tick catching
        // up. Do not skip the midpoint or charge a full period for being late.
        constexpr int64_t roundingNs=2000; // Microsecond-quantized decoder PTS.
        if(ready<=2&&when+halfTick+roundingNs<due)return last;
        due=std::clamp(due,when-period,when+halfTick)+period;
        return last+1;
    }
};

// reserveFrame may bypass the nominal slot while a reader holds it. If an
// epoch starts in the middle of the ring, start at its first surviving ID.
template<class Frames>
int movieSlot(const Frames& frames,uint64_t id,int stream,int epoch){
    if(!id||frames.empty())return -1;
    const auto matches=[&](const auto& f){
        return f.id==id&&f.stream==stream&&f.epoch==epoch;
    };
    const int slot=int((id-1)%frames.size());
    if(matches(frames[slot]))return slot;
    int best=-1;
    for(int i=0;i<int(frames.size());++i){
        const auto& f=frames[i];
        if(f.stream==stream&&f.epoch==epoch&&f.id>=id&&
           (best<0||f.id<frames[best].id))best=i;
    }
    return best;
}

// Count complete (midpoint, source) pairs at xrEndFrame. Keep the previous
// frame across reporting windows so pairs that straddle a boundary count once.
struct MotionDelivery {
    uint64_t lastId=0,omitted=0,maxReady=0;
    int stream=0,epoch=0;
    int sources=0,midpoints=0,pairs=0,cuts=0,unpaired=0,predicted=0;
    int oneTick=0,twoTicks=0,threePlus=0,withXrGap=0;
    int64_t lastTime=0,maxGap=0,lastTick=0;
    bool missedTick=false;
    MovieFrame lastKind=MovieFrame::Direct;

    bool record(uint64_t id,int s,int e,MovieFrame kind,int64_t when,int64_t tick=0){
        // Called on every successful XR submission, including repeated video.
        // Keep that history separate from the time of the last new image.
        if(lastTick&&tick>0&&when-lastTick>tick+tick/2)missedTick=true;
        lastTick=when;
        const bool same=lastId&&s==stream&&e==epoch;
        if(!id||(same&&id<=lastId))return false;
        if(same&&id>lastId+1)omitted+=id-lastId-1;
        if(kind!=MovieFrame::Direct){
            if(same&&lastKind!=MovieFrame::Direct&&when>lastTime){
                const auto gap=when-lastTime;
                maxGap=std::max(maxGap,gap);
                if(tick>0){
                    const auto periods=(gap+tick/2)/tick;
                    if(periods==1)++oneTick;
                    else if(periods==2)++twoTicks;
                    else if(periods>=3){
                        ++threePlus;
                        if(missedTick)++withXrGap;
                    }
                }
            }
            if(kind==MovieFrame::Midpoint)++midpoints;
            else if(kind==MovieFrame::Predicted)++predicted;
            else{
                ++sources;
                if(kind==MovieFrame::Cut)++cuts;
                if(kind==MovieFrame::Unpaired)++unpaired;
                if(kind==MovieFrame::Source&&same&&id==lastId+1&&
                   (lastKind==MovieFrame::Midpoint||lastKind==MovieFrame::Predicted))
                    ++pairs;
            }
        }
        lastId=id;stream=s;epoch=e;lastKind=kind;lastTime=when;missedTick=false;
        return true;
    }
    void nextWindow(){
        sources=midpoints=pairs=cuts=unpaired=predicted=0;
        oneTick=twoTicks=threePlus=withXrGap=0;
        omitted=maxGap=maxReady=0;
    }
};

} // namespace pilivr
