#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include "motion_match.h"

namespace pilivr {

// Only the side-by-side inspector changes the movie layout. In 2D the
// inspector still has to request depth, which is otherwise never produced.
inline constexpr int depthLayout(int inspection,int strength){
    return inspection==2 && strength>0 ? 0 : inspection;
}

// Quantize only after choosing a common orientation for the interval.
inline constexpr int kCanonicalPhaseTicks = 1 << 20;
inline int canonicalPhaseTick(double phase) {
    if (std::isnan(phase)) return kCanonicalPhaseTicks / 2;
    return int(std::llround(std::clamp(phase, 0., 1.) * kCanonicalPhaseTicks));
}
inline float canonicalPhaseFloat(int tick) {
    return float(std::clamp(tick, 0, kCanonicalPhaseTicks)) / float(kCanonicalPhaseTicks);
}

struct CanonicalFrameKey {
    int stream = 0;
    int epoch = 0;
    int64_t pts = 0;
    uint64_t version = 0;
    bool operator<(const CanonicalFrameKey& o) const {
        if (stream != o.stream) return stream < o.stream;
        if (epoch != o.epoch) return epoch < o.epoch;
        if (pts != o.pts) return pts < o.pts;
        return version < o.version;
    }
    bool operator==(const CanonicalFrameKey& o) const {
        return stream == o.stream && epoch == o.epoch && pts == o.pts && version == o.version;
    }
};
using MotionEndpointId = CanonicalFrameKey;

struct CanonicalMidpoint {
    bool swapped = false;
    int tick = kCanonicalPhaseTicks / 2;
    float phase = 0.5f;
};

inline CanonicalMidpoint canonicalizeMidpointTimestamps(
        const CanonicalFrameKey& a, const CanonicalFrameKey& b, int64_t samplePts) {
    const bool swapped = b < a;
    // Widen before subtracting. Even a full int64 clock span times 2^20 fits.
    const __int128 start = swapped ? b.pts : a.pts;
    const __int128 end = swapped ? a.pts : b.pts;
    if (start == end) return {swapped};
    const __int128 span = end > start ? end - start : start - end;
    const __int128 offset = end > start ? samplePts - start : start - samplePts;
    const __int128 elapsed = std::clamp(offset, __int128(0), span);
    const int tick = int((elapsed * kCanonicalPhaseTicks + span / 2) / span);
    return {swapped, tick, canonicalPhaseFloat(tick)};
}

inline CanonicalMidpoint canonicalizeMidpointPhase(
        const CanonicalFrameKey& a, const CanonicalFrameKey& b, double phase) {
    const bool swapped = b < a;
    const int tick = canonicalPhaseTick(swapped ? 1. - phase : phase);
    return {swapped, tick, canonicalPhaseFloat(tick)};
}

// The two released eye images outlive their decoder slot. A seek invalidates
// motion history, but the compositor can keep using this pair until its
// replacement is complete, including across a reconnect to the same movie.
struct FilmPicture {
    uint64_t id=0;
    int presentation=0;
    bool depthInset=false;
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

// The decoder may release several buffers after pause. They must still
// be acquired, but only an accepted picture owns an RGB slot and PTS.
// The slot stays intact until the next capture, resize or source change.
struct CapturedPicture {
    int index=-1;
    int64_t pts=0;
    bool onSurface=false;
    bool snapshotBeforeLatch(bool playing,bool preview) const {
        return onSurface && !playing && !preview;
    }
    bool reuse(bool playing,bool preview) const {
        return index>=0 && !playing && !preview;
    }
};

// On an unordered VOD surface, a timed decoder release can carry a
// monotonic display timestamp while an immediate release carries media
// PTS. They are two clocks for the same frames. Keep real deltas within
// each clock and learn their offset once, without adjusting the player.
struct SurfaceClock {
    int64_t raw=0,arrival=0,pts=0,offset[2]{};
    int adjacent=0;
    bool paired=false,bridged=false;

    static bool timed(int64_t v,int64_t now){
        return std::abs(v-now)<1000000000LL;
    }
    int64_t push(int64_t value,int64_t now,int64_t period,bool single){
        bridged=false;
        auto start=[&](){
            *this={};
            raw=pts=value;
            arrival=now;
            return value;
        };
        if(value<=0 || value>INT64_MAX/4 || now<=0 || period<16000000 || period>50000000){
            *this={};
            return value;
        }
        if(!raw || !single || now<=arrival) return start();
        const int domain=timed(value,now);
        const bool switched=domain!=timed(raw,arrival);
        if(switched){
            // Never heal an ordinary gap, a coalesced callback, a stall,
            // or a change inside one timebase. A seek resets this object.
            if(adjacent<3 || std::abs(value-raw)<10000000000LL ||
               std::abs((now-arrival)-period)>period*2/3) return start();
            if(!paired) offset[domain]=pts+period-value;
        }
        const int64_t next=value+offset[domain];
        const bool continuous=std::abs(next-pts-period)<=period/4;
        if(switched && !continuous) return start();
        if(!continuous && paired) return start();
        if(switched) paired=bridged=true;
        adjacent=continuous?std::min(adjacent+1,3):0;
        raw=value;
        arrival=now;
        return pts=next;
    }
};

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

// Keep each frame's textures, flow and optics together when changing
// direction. Pan and the fading endpoint are relative to that order.
template<class Endpoint>
inline void orientMidpoint(const CanonicalMidpoint& sample,Endpoint& left,Endpoint& right,
                           Pan& pan,MotionStep& step){
    // A negated zero survives RGBA16F packing. Give stationary axes
    // the same bit pattern in both playback directions.
    const auto component=[&](float v){return v==0.f?0.f:(sample.swapped?-v:v);};
    pan={component(pan.x),component(pan.y)};
    if(!sample.swapped)return;
    std::swap(left,right);
    if(step==MotionStep::FadeIn)step=MotionStep::FadeOut;
    else if(step==MotionStep::FadeOut)step=MotionStep::FadeIn;
}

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
    int64_t deadline() const {return due;}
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
    unsigned fenceDeferredTicks=0;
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
        fenceDeferredTicks=0;
        sources=midpoints=pairs=cuts=unpaired=predicted=0;
        oneTick=twoTicks=threePlus=withXrGap=fourPlus=repeatedSpan=0;
        omitted=maxGap=maxReady=0;
    }
};

enum class MovieFence { Ready, Pending, Failed };

// A subsequent fence on the XR context covers the original eye copies.
// Keep the reader pinned until then, but bound the number of failed attempts.
class ConsumerFenceTracker {
    unsigned failures=0;
public:
    static constexpr unsigned kMaxFailures=8;
    enum class Status { Retry, Exhausted };

    bool pending() const {return failures!=0;}
    Status failure(){
        if(failures<kMaxFailures)++failures;
        return failures==kMaxFailures?Status::Exhausted:Status::Retry;
    }
    void success(){failures=0;}
};

struct MovieTick {
    int64_t when,displayPeriod,period;
    bool motion,buffered,fastDirect;
};

// XR owns this state. The worker's ring and its fence handles are never copied.
struct MovieLatch {
    int slot=-1,stream=-1,epoch=-1;
    uint64_t displayedId=0,baseProduced=0;
    int64_t base=0,basePeriod=0;
    MotionPacer motionClock;

    // Check under frameMutex before inspecting even the latest frame's kind.
    template<class Ring>
    bool canLatch(Ring& ring){
        if(ring.frameRingClosing){
            slot=ring.reading=-1;
            return false;
        }
        return !ring.consumerFencePending;
    }

    // Ordinary/LDI playback retains its bounded presentation queue.
    uint64_t directFrame(int64_t when,uint64_t total,int64_t period,bool fastDirect){
        const bool periodChanged=period>0 && (basePeriod<=0 || std::llabs(period-basePeriod)>basePeriod/20);
        if(base==0||period<=0||periodChanged){
            base=when;baseProduced=total;basePeriod=period;
        }
        uint64_t wanted=total;
        if(basePeriod>0&&when>=base){
            wanted=std::min(total,baseProduced+uint64_t(when-base)/uint64_t(basePeriod));
            if(displayedId>0&&wanted>displayedId+1&&total-displayedId<=4){
                wanted=displayedId+1;
                base=when;baseProduced=wanted;
            }
            if(total>wanted+3){
                wanted=total-3;
                base=when;baseProduced=wanted;
            }
        }
        if(fastDirect&&basePeriod>=25000000&&total-displayedId<=3)
            wanted=std::min(total,displayedId+1);
        return std::max(displayedId,wanted);
    }

    // Called with frameMutex held. Invalidation precedes the transaction so a
    // delayed first frame can never restore a reader from the old generation.
    template<class Ring,class Fence,class Poll>
    bool latch(Ring& ring,const MovieTick& tick,MotionDelivery& delivery,Fence& waitFence,Poll poll){
        const uint64_t total=ring.produced,consumed=ring.consumed;
        if(stream!=ring.stream||epoch!=ring.epoch||total<displayedId){
            *this={};
            stream=ring.stream;epoch=ring.epoch;
            ring.reading=-1;
        }
        if(!total||ring.latest<0||ring.frames[ring.latest].stream!=stream||
           ring.frames[ring.latest].epoch!=epoch){
            slot=ring.reading=-1;
            return false;
        }

        MovieLatch trial=*this;
        uint64_t wanted;
        if(tick.motion){
            trial.base=0;
            const auto last=displayedId?displayedId:std::min(total-1,consumed);
            delivery.maxReady=std::max(delivery.maxReady,total-last);
            wanted=trial.motionClock.select(last,total,tick.when,tick.period,tick.displayPeriod,
                                            ring.frames.size(),tick.buffered);
        }else{
            trial.motionClock.reset();
            wanted=trial.directFrame(tick.when,total,tick.period,tick.fastDirect);
        }
        const int candidate=movieSlot(ring.frames,wanted,stream,epoch);
        if(candidate<0||(candidate==slot&&ring.frames[candidate].id==displayedId)){
            // Commit idle ticks too, including buffering and starvation updates.
            *this=trial;
            return false;
        }
        auto& next=ring.frames[candidate];
        // A previously consumed image may be reattached after a menu without
        // a fence. A fresh publication must have one, even on the first tick.
        if(next.fence||next.id>consumed){
            const auto state=poll(next);
            if(state==MovieFence::Pending){
                ++delivery.fenceDeferredTicks;
                return false;
            }
            waitFence=next.fence;
            next.fence=nullptr;
            if(state==MovieFence::Failed){
                // Discard an unverifiable publication. Only the producer may
                // reuse it, in order on its own context. Never sample it later.
                next.id=0;
                if(ring.latest==candidate)ring.latest=-1;
                return false;
            }
        }
        *this=trial;
        slot=ring.reading=candidate;
        displayedId=next.id;
        if(next.id>consumed)ring.consumed=next.id;
        motionClock.selected(next.kind);
        return true;
    }
};

} // namespace pilivr
