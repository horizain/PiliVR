#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace pilivr {

// The two released eye images outlive their decoder slot. A seek invalidates
// motion history, but the compositor can keep using this pair until its
// replacement is complete, including across a reconnect to the same movie.
struct FilmPicture {
    uint64_t id=0;
    int presentation=0;
    void retain(int current){
        if(!current||presentation!=current)*this={};
    }
};

// With frame dropping disabled one update consumes only one queued image.
// Keep outstanding callbacks visible to the worker, even if it was busy
// drawing the previous pair when multiple images became available.
inline uint64_t nextSurfaceSignal(uint64_t consumed,uint64_t signaled,bool ordered){
    return ordered&&signaled>consumed?consumed+1:signaled;
}

// Keep one RGB/flow pair until its own depth is ready. Ordered decoders
// release early. VLC owns its surface clock, so compensate its other tracks
// by one source interval instead. Never apply both corrections.
struct MotionTiming {
    int leadUs=0,delayMs=0;
    explicit operator bool() const {return leadUs>0||delayMs>0;}
};
inline MotionTiming motionTiming(float fps,bool ordered,bool normal,bool economy){
    if(!normal || !(fps>=23.f && fps<=30.1f))return {};
    if(ordered)return {int(1000000.f/fps+.5f)+20000,0};
    if(economy)return {};
    return {0,int(1000.f/fps+.5f)};
}

// Split the two heavy eye draws across the input interval. This is an
// absolute offset from capture, not a delay added to processing time.
inline int64_t sourcePassOffsetNs(int64_t delta,bool live,bool inspect){
    return !live&&!inspect&&delta>=29000000&&delta<=46000000?delta/2:0;
}

enum class MovieFrame : uint8_t { Direct, Source, Midpoint, Cut, Unpaired, Predicted, GridSource };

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

struct StereoSample { float conv,scale; };

// Use the same instant for the stereo parameters and the RGB sample.
// Cut predictions and fades have only one valid depth map.
inline StereoSample sampleStereo(MotionStep step,float phase,StereoSample left,StereoSample right){
    switch(step){
        case MotionStep::Blend:
            return {left.conv+(right.conv-left.conv)*phase,left.scale+(right.scale-left.scale)*phase};
        case MotionStep::Predict:return left;
        case MotionStep::FadeOut:return {left.conv,left.scale*(1.f-phase)};
        case MotionStep::FadeIn:return {right.conv,right.scale*phase};
        default:return {0.f,0.f};
    }
}

// The producer finishes one midpoint and its right-hand source frame in a
// burst. Keep the fractional phase of the output clock across missed XR ticks.
// The next deadline advances only when a distinct image is selected.
class MotionPacer {
    int64_t due=0,period=0,lastTick=0,lastSelection=0,fullSince=0;
public:
    void reset(){due=period=lastTick=lastSelection=fullSince=0;}
    void selected(MovieFrame kind){
        if(kind==MovieFrame::Unpaired||kind==MovieFrame::Cut)reset();
    }

    // 'last' is the last image selected from this stream and seek generation.
    // Time and periods are all in nanoseconds, in the predicted display clock.
    uint64_t select(uint64_t last,uint64_t newest,int64_t when,
                    int64_t framePeriod,int64_t displayPeriod,uint64_t capacity,
                    bool buffered=false){
        const int64_t tick=std::max<int64_t>(0,std::min(displayPeriod,framePeriod));
        const int64_t halfTick=tick/2;
        const bool reserve=buffered&&capacity>=6&&tick>0;
        if(newest<=last){
            fullSince=0;
            // After decoder starvation do not repay an imaginary backlog by
            // bunching both parts of the next pair onto adjacent XR ticks.
            if(reserve&&due&&when+halfTick>=due)due=when+halfTick+tick;
            return last;
        }
        if(framePeriod<=0){reset();return last+1;}
        const uint64_t ready=newest-last;
        if(!due||when<lastTick||std::abs(framePeriod-period)>period/10){
            // Stage up to two display ticks once on ordered VOD. This keeps
            // the eye copy clear of an unfinished render after a warm resume.
            // No per-frame delay and no additional latency for live streams.
            due=when+halfTick+(reserve&&last?std::min(2*tick,framePeriod+halfTick):0);
            lastSelection=0;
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
                lastSelection=when;
                return last+1+2*((ready-2)/2);
            }
        }else if(capacity<=3||ready<capacity-2){
            fullSince=0;
        }
        // With more than one pair waiting, spend this display tick catching
        // up. Do not skip the midpoint or charge a full period for being late.
        constexpr int64_t roundingNs=2000; // Microsecond-quantized decoder PTS.
        if(ready<=2&&when+halfTick+roundingNs<due)return last;
        // 40 on 90 Hz has room for a two-tick minimum. A third queued
        // image from a slightly early decoder burst can wait one tick.
        // Never impose that floor on 40/72, 60/90 or a congested ring.
        if(reserve&&ready<=3&&period+roundingNs>=2*tick&&lastSelection&&
           when-lastSelection<tick+halfTick)return last;
        lastSelection=when;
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
    int oneTick=0,twoTicks=0,threePlus=0,withXrGap=0,fourPlus=0;
    int repeatedSpan=0,lastSpan=0;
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
                        if(periods>=4)++fourPlus;
                        if(missedTick)++withXrGap;
                    }
                    if(periods==lastSpan&&(periods==1||periods==2))++repeatedSpan;
                    lastSpan=int(periods);
                }
            }else lastSpan=0;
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
        oneTick=twoTicks=threePlus=withXrGap=fourPlus=repeatedSpan=0;
        omitted=maxGap=maxReady=0;
    }
};

} // namespace pilivr
