#pragma once
#include "motion_match.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <semaphore.h>
#endif
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace pilivr {

// macOS does not implement unnamed POSIX semaphores. Keep the Android/Linux
// path on sem_post so publishing a video frame never takes a mutex.
class DepthSignal {
#ifdef __APPLE__
    dispatch_semaphore_t event=dispatch_semaphore_create(0);
public:
    DepthSignal(){if(!event)throw std::runtime_error("depth semaphore");}
    ~DepthSignal(){dispatch_release(event);}
    void post(){dispatch_semaphore_signal(event);}
    bool wait(){return dispatch_semaphore_wait(event,DISPATCH_TIME_FOREVER)==0;}
#else
    sem_t event;
public:
    DepthSignal(){if(sem_init(&event,0,0)!=0)throw std::runtime_error("depth semaphore");}
    ~DepthSignal(){sem_destroy(&event);}
    void post(){sem_post(&event);}
    bool wait(){
        while(sem_wait(&event)!=0)if(errno!=EINTR)return false;
        return true;
    }
#endif
    DepthSignal(const DepthSignal&)=delete;
    DepthSignal& operator=(const DepthSignal&)=delete;
};

// Exactly one video producer/consumer and one inference thread. Ownership moves
// by exchange, never by borrowing a buffer that another thread can overwrite.
// With two pictures in flight the preceding result can still be required
// after a newer inference finishes. Partition completions by sequence parity.
// Five slots cover two results, the running job, the pending job and a new
// submission. The video thread alone writes the slot's identity.
template<class Packet>
class DepthMailbox {
    struct Slot {
        std::atomic<bool> busy{false};
        Packet packet;
        uint64_t generation=0,sequence=0;
    };
    std::array<Slot,5> pool;
    std::atomic<Slot*> pending{nullptr};
    std::atomic<Slot*> ready[2]{{nullptr},{nullptr}};
    std::atomic<uint64_t> generation{1};
    std::atomic<bool> stopping{false}, notified{false}, high{false};
    DepthSignal event;
    std::thread worker;

    static void release(Slot* slot) {
        if(slot) slot->busy.store(false,std::memory_order_release);
    }
    void wake() {
        if(!notified.exchange(true)) event.post();
    }
    template<class Backend>
    void loop(Backend& backend) {
        for(;;){
            if(!event.wait())return;
            notified.store(false);
            if(stopping.load()) return;
            backend.power(high.load());
            auto slot=pending.exchange(nullptr);
            if(!slot) continue;
            auto& job=slot->packet;
            if(job.generation==generation.load()){
                backend.process(job);
                if(!stopping.load() && job.generation==generation.load()){
                    release(ready[slot->sequence&1].exchange(slot));
                    continue;
                }
            }
            release(slot);
        }
    }
public:
    template<class Factory>
    explicit DepthMailbox(Factory make) {
        worker=std::thread([this,make]{
            auto backend=make();
            loop(backend);
        });
    }
    ~DepthMailbox(){
        stopping.store(true);
        wake();
        worker.join();  // Session teardown only. No join on seek, mode or model changes.
    }
    void power(bool value){
        if(high.exchange(value)!=value) wake();
    }
    void invalidate(){
        ++generation;
        release(pending.exchange(nullptr));
        for(auto& result:ready)release(result.exchange(nullptr));
    }
    bool current(uint64_t epoch) const { return generation.load()==epoch; }
    bool available() const { return ready[0].load() || ready[1].load(); }
    // Called on the video thread. No published packet is inspected
    // before ownership transfers. The slot metadata belongs to submit().
    bool available(uint64_t sequence) const {
        const auto* slot=ready[sequence&1].load();
        return slot && slot->sequence==sequence && current(slot->generation);
    }
    enum class Submitted { New, Replaced, Dropped };
    template<class Fill>
    Submitted submit(Fill fill){
        for(auto& s:pool){
            if(s.busy.exchange(true,std::memory_order_acquire)) continue;
            s.packet.generation=generation.load();
            try { fill(s.packet); }
            catch(...){release(&s); throw;}
            s.generation=s.packet.generation;
            s.sequence=s.packet.sequence;
            auto old=pending.exchange(&s);
            release(old);
            wake();
            return old?Submitted::Replaced:Submitted::New;
        }
        return Submitted::Dropped;
    }
    bool take(Packet& out,uint64_t through=0){
        Slot* best=nullptr;
        for(auto& result:ready){
            auto slot=result.load();
            while(slot){
                // A later picture is still waiting for its own draw.
                // On seek discard stale generations regardless of sequence.
                if(through && current(slot->generation) && slot->sequence>through)break;
                if(!result.compare_exchange_strong(slot,nullptr))continue;
                if(current(slot->generation) && (!best || slot->sequence>best->sequence))
                    std::swap(slot,best);
                release(slot);
                break;
            }
        }
        if(!best)return false;
        std::swap(out,best->packet);
        release(best);
        return true;
    }
};

struct DepthFrame {
    uint64_t generation=0, sequence=0;
    int w=0,h=0;
    int64_t pts=0, capturedNs=0;
    bool inspect=false,paused=false,ok=false,motion=false;
    std::vector<uint8_t> rgba;
    std::vector<float> raw;
    uint64_t shot=0;
};

// Independent of normalized-depth history so a cut is visible even while
// loading the model or recovering from a stall. Skip the letterbox bars.
class DepthScene {
    struct Sample {
        uint8_t r,g,b;
        int luma() const {return 54*r+183*g+19*b;}
        int error(const uint8_t* p) const {
            return std::max({std::abs(r-p[0]),std::abs(g-p[1]),std::abs(b-p[2])});
        }
    };
    std::vector<Sample> previous;
    int width=0,height=0;
    float lastGain=1.f;
public:
    void reset(){ width=height=0; lastGain=1.f; }
    void breakExposure(){ lastGain=1.f; }
    // Check a proposed camera translation before update() advances history.
    // Compare actual colors, including chroma on equal-luma shot changes.
    bool matchesPan(const uint8_t* rgba,int w,int h,int x0,int y0,int x1,int y1,int dx,int dy) const {
        if(width!=w || height!=h || (!dx && !dy))return false;
        const int left=std::max(x0,x0-dx),right=std::min(x1,x1-dx);
        const int top=std::max(y0,y0-dy),bottom=std::min(y1,y1-dy);
        if(left>=right || top>=bottom)return false;
        int count=0,base=0,aligned=0,outliers=0;
        for(int y=top;y<bottom;y+=5){
            for(int i=firstSceneSample(w,y);i<y*w+right;i+=16){
                if(i<y*w+left)continue;
                const auto& sample=previous[i/16];
                const int e=sample.error(rgba+4*(i+dy*w+dx));
                base+=std::min(96,sample.error(rgba+4*i));
                aligned+=std::min(96,e);
                outliers+=e>30;
                ++count;
            }
        }
        // Demand both a good absolute match and real improvement over the
        // stationary image. Flat areas or a matching logo alone cannot win.
        return count>=64 && base>=8*count && 2*aligned<base &&
            aligned<14*count && outliers*10<count;
    }
    // An actor, zoom or rotating camera need not have one dominant vector.
    // Check the actual previous colours against their forward destinations
    // and sample reverse flow *there*, not at the original block.
    template<class Flow>
    float localMotion(const uint8_t* rgba,int w,int h,int x0,int y0,int x1,int y1,
                      bool fast,Flow flow) const {
        if(width!=w || height!=h)return 0.f;
        if(!fast){
            // Most pairs are far from either luma threshold. Avoid decoding
            // additional motion samples in this common case.
            int changed=0,n=0;
            for(int y=y0;y<y1;y+=11)for(int i=firstSceneSample(w,y);i<y*w+x1;i+=16){
                if(i<y*w+x0)continue;
                const auto p=rgba+4*i;
                changed+=std::abs(previous[i/16].luma()-(54*p[0]+183*p[1]+19*p[2]))>9140;
                ++n;
            }
            if(changed*5<n)return 0.f;
        }
        int count=0,inside=0,matched=0,outliers=0,base=0,aligned=0;
        int changed=0,confirmed=0;
        double a=0,b=0,aa=0,bb=0,ab=0,c=0,cc=0,ac=0;
        float travel=0.f;
        for(int y=y0;y<y1;y+=5)for(int i=firstSceneSample(w,y);i<y*w+x1;i+=16){
            const int x=i-y*w;
            if(x<x0)continue;
            ++count;
            const auto f=flow(x,y,false);
            if(!(std::abs(f.x)<=128 && std::abs(f.y)<=128))continue;
            const int xx=x+int(std::round(f.x*w/960.f)),yy=y+int(std::round(f.y*h/536.f));
            if(xx<x0 || xx>=x1 || yy<y0 || yy>=y1)continue;
            const auto r=flow(xx,yy,true);
            if(!(std::abs(r.x)<=128 && std::abs(r.y)<=128))continue;
            const auto& old=previous[i/16];
            const auto p=rgba+4*(yy*w+xx);
            // Correlate the unadjusted destination. A small colour search
            // alone can find spurious matches in unrelated texture.
            const double u=old.luma()/256.,v=(54*p[0]+183*p[1]+19*p[2])/256.;
            a+=u;b+=v;aa+=u*u;bb+=v*v;ab+=u*v;
            const auto current=rgba+4*i;
            const double stationary=(54*current[0]+183*current[1]+19*current[2])/256.;
            c+=stationary;cc+=stationary*stationary;ac+=stationary*u;
            int err=old.error(p);
            if(err>8){
                for(int j=std::max(y0,yy-1);j<=std::min(y1-1,yy+1);++j)
                    for(int k=std::max(x0,xx-1);k<=std::min(x1-1,xx+1);++k)
                        err=std::min(err,old.error(rgba+4*(j*w+k)));
            }
            const float speed=std::sqrt(f.x*f.x+f.y*f.y),tol=2.5f+.16f*speed;
            const float dx=f.x+r.x,dy=f.y+r.y;
            const bool match=err<=25 && dx*dx+dy*dy<tol*tol;
            matched+=match;
            if(std::abs(stationary-u)>35.7){++changed;confirmed+=match;}
            outliers+=err>44;
            base+=old.error(rgba+4*i);aligned+=err;
            travel+=speed;
            ++inside;
        }
        if(inside<64 || inside*5<count*4 || travel<inside || base<inside*8 || aligned*2>=base)return 0.f;
        // Static bars, logos and unmoving background must not outvote
        // a genuine replacement of the moving subject.
        if(!changed || confirmed*6<changed)return 0.f;
        const double va=inside*aa-a*a,vb=inside*bb-b*b;
        if(std::min(va,vb)<16.*inside*inside)return 0.f;
        const double corr=(inside*ab-a*b)/std::sqrt(va*vb);
        // For very fast motion some blocks exceed the reverse search
        // range. Require exceptionally good colour agreement in that case.
        const bool tracked=corr>.78 && matched*10>=inside*6 && outliers*12<inside && aligned<15*inside;
        const bool blurred=fast && corr>.55 && matched*3>=inside && outliers*50<inside && aligned<8*inside;
        if(tracked || blurred)return travel/inside;
        // In a zoom through changing light even a correct track can fail
        // an absolute RGB threshold. Require a continuing exposure ramp,
        // a substantial improvement in structure and real two-way matches.
        const double gain=(c+2.*inside)/(a+2.*inside);
        if(!fast || corr<.75 || matched*6<inside || outliers*6>inside ||
           std::abs(gain-1.)<.18 || std::abs(gain-lastGain)>.12*gain)return 0.f;
        const double vc=inside*cc-c*c;
        if(vc<16.*inside*inside)return 0.f;
        const double unaligned=(inside*ac-a*c)/std::sqrt(va*vc);
        return unaligned>.50 && corr>unaligned+.10 ? travel/inside : 0.f;
    }
    bool update(const uint8_t* rgba,int w,int h,int x0,int y0,int x1,int y1,bool checkColor=false){
        const bool known=width==w && height==h;
        width=w; height=h;
        previous.resize((w*h+15)/16);
        int changed=0,colorChanges=0,count=0;
        int64_t prevSum=0,sum=0;
        for(int y=0;y<h;++y){
            const int row=y*w;
            for(int i=firstSceneSample(w,y);i<row+w;i+=16){
                const auto p=rgba+i*4;
                const Sample value{p[0],p[1],p[2]};
                if(y>=y0 && y<y1 && i>=row+x0 && i<row+x1){
                    const Sample& old=previous[i/16];
                    changed+=std::abs(value.luma()-old.luma())>9140;
                    if(checkColor){
                        prevSum+=old.luma();sum+=value.luma();
                        // A change in exposure alone shifts all three channels
                        // together. A cut between equal-luma colors does not.
                        const int r=value.r-old.r,g=value.g-old.g,b=value.b-old.b;
                        colorChanges+=std::max({r,g,b})-std::min({r,g,b})>96;
                    }
                    ++count;
                }
                previous[i/16]=value;
            }
        }
        // Two levels of black offset avoid amplifying dark quantization noise.
        lastGain=known && checkColor && count ? float(sum+512LL*count)/float(prevSum+512LL*count) : 1.f;
        return known && (changed*10>count*3 || colorChanges*10>count*6);
    }
};

// PTS follows the movie across rate changes. The monotonic clock covers
// missing/repeated timestamps and a stalled decoder. A paused exact frame
// remains valid even if model loading takes seconds.
struct DepthTimeline {
    int64_t lastPts=0, submittedPts=0;
    uint64_t sequence=0;
    bool discontinuity(int64_t pts,bool epochTracked=false) const {
        return pts>0 && lastPts>0 && (pts<lastPts || (!epochTracked && pts-lastPts>200000000));
    }
    bool due(int64_t pts,bool throttle,bool paused) const {
        if(!submittedPts || !pts || paused) return true;
        if(pts==submittedPts) return false;
        // Submit alternate frames on high-rate sources, including 50/59.94 Hz.
        return !throttle || lastPts<=0 || pts-lastPts>22000000 || submittedPts!=lastPts;
    }
    static float weight(const DepthFrame& d,int w,int h,int64_t pts,int64_t now,bool paused,
                        float& ageMs){
        ageMs=-1.f;
        if(!d.ok || d.w!=w || d.h!=h || (pts>0 && d.pts>pts)) return 0.f;
        const bool exact=paused && pts==d.pts;
        const int64_t delta=(d.pts>0 && pts>0)?pts-d.pts:0;
        ageMs=exact?0.f:float(std::max(delta,now-d.capturedNs))*1e-6f;
        return std::clamp((160.f-ageMs)/60.f,0.f,1.f);
    }
};

// The decoder clock can skip several pictures without crossing a shot.
// Use the encoded period for VOD. A moving average of callbacks can learn
// a dropped-frame cadence and subsequently accept a non-adjacent pair.
inline int64_t vodPeriodNs(float fps,bool normal,bool interpolating=false){
    // 20 fps VOD has a 50 ms interval, within the held-frame drain window.
    // Binding its own inference avoids warping the preceding frame on every
    // exposure. Motion synthesis retains its independent 23 fps minimum.
    return normal && fps>=(interpolating?23.f:19.9f) && fps<=30.1f ? int64_t(1.e9/fps+.5) : 0;
}
// Some videos never report an encoded rate. The first picture after
// a drain or a clock change has no reliable interval. Hold that
// picture for its own job within a fixed budget.
// Do not infer adjacency or alternate jobs from the guessed interval.
inline int64_t unknownVodBudgetNs(int64_t delta,bool restart=false){
    if(delta<=0 || (restart && delta>=55000000))return 33333333;
    return delta>=29000000 && delta<55000000?std::min<int64_t>(delta,50000000):0;
}
// A 518 inference fits two exposures of 48/50/59.94/60 fps video.
// Keep the two actual pictures. This mode never synthesizes a midpoint.
inline int64_t pairedPeriodNs(float fps,bool eligible){
    return eligible && fps>=47.9f && fps<=60.1f ? int64_t(1.e9/fps+.5) : 0;
}
// Some sources never report their encoded rate. An overloaded decoder
// may deliver 16, 33, 33, 16 ms even though the stream is 60 fps. Count
// only real short intervals as evidence. A missed callback can preserve
// the estimate but never qualifies two pictures as adjacent.
struct ObservedCadence {
    int64_t candidate=0,locked=0;
    int missing=0;
    int64_t update(int64_t delta,bool eligible){
        if(!eligible || delta<=0 || delta>80000000){
            *this={};
        }else{
            const int64_t fast=delta>=15500000 && delta<=17900000?16666667:
                delta>=18900000 && delta<=21600000?20000000:0;
            if(fast){
                locked=candidate==fast?fast:0;
                candidate=fast;
                missing=0;
            }else if(candidate){
                const int64_t mult=(delta+candidate/2)/candidate;
                if(++missing>=4 || mult<2 || mult>3 || std::abs(delta-mult*candidate)>1600000)
                    *this={};
            }
        }
        return locked;
    }
};
inline int64_t measuredPeriodNs(int64_t old,int64_t delta,int64_t nominal){
    if(nominal)return nominal;
    if(delta<1000000 || delta>200000000)return old;
    return old?std::llround(.8*double(old)+.2*double(delta)):delta;
}
inline bool consecutivePictures(int64_t delta,int64_t period){
    return delta>0 && delta<=200000000 && (!period || (delta>=period/2 && delta<=period*3/2));
}

// A generation alone identifies a shot, not an image. PTS can repeat
// (pause, re-latch, decoder clock change), and sequence resets on seek.
struct DepthTicket {
    uint64_t generation=0,sequence=0;
    int64_t pts=0,capturedNs=0,submittedNs=0;
    explicit operator bool() const {return generation && sequence && pts>0;}
    bool identifies(const DepthFrame& d) const {
        return *this && generation==d.generation && sequence==d.sequence &&
            pts==d.pts && capturedNs==d.capturedNs;
    }
    // At most one extra decoder interval. Neither a poll nor a late PBO
    // restarts the deadline. The existing slot continues owning its RGB.
    bool pending(int64_t now,int64_t incomingNs,int64_t period) const {
        return *this && period>0 && submittedNs>0 && now>=submittedNs &&
            now-submittedNs<2*period && now>=incomingNs && now-incomingNs<period;
    }
};
enum class DepthMatch { Missing, Exact, Previous, Paired };
struct DepthBinding {
    DepthTicket output{},previous{};
    const std::vector<uint8_t>* guide=nullptr;
    int64_t period=0;
    bool allowWarp=false;
    // The second picture of a planned pair has no inference job. Its
    // ticket names the first picture, which must have actually been shown.
    int64_t pairedPts=0;

    // Previous only authorizes checking an adjacent warp. The renderer
    // must still verify correspondence and actually run the two-way warp.
    DepthMatch match(const DepthFrame& d,int w,int h,int64_t pts) const {
        if(!output || (pairedPts?pairedPts:output.pts)!=pts || !d.ok || d.w!=w || d.h!=h ||
           !guide || w<=0 || h<=0 || d.raw.size()!=size_t(w)*h ||
           d.rgba.size()!=d.raw.size()*4 || guide->size()!=d.rgba.size())
            return DepthMatch::Missing;
        if(pairedPts){
            if(allowWarp && output.identifies(d) && previous.identifies(d) && period>0 &&
               consecutivePictures(pts-d.pts,period))return DepthMatch::Paired;
            return DepthMatch::Missing;
        }
        if(output.identifies(d) && *guide==d.rgba)return DepthMatch::Exact;
        if(allowWarp && previous.identifies(d) && output.generation==d.generation &&
           output.sequence==d.sequence+1 && output.capturedNs>d.capturedNs &&
           period>0 && consecutivePictures(pts-d.pts,period))
            return DepthMatch::Previous;
        return DepthMatch::Missing;
    }
};

// Verify flow at the mapped position using the original adjacent guides.
// When FRC is off there is no motion readback. Require a close stationary
// match before requesting direct forward/reverse flow on the GPU.
template<class Flow>
inline bool verifyDepthPair(const DepthFrame& old,const std::vector<uint8_t>& current,
                            int x0,int y0,int x1,int y1,Flow flow){
    const int w=old.w,h=old.h;
    if(x0<0 || y0<0 || x1>w || y1>h || w<=0 || h<=0 ||
       old.rgba.size()!=size_t(w)*h*4 || current.size()!=old.rgba.size())return false;
    int total=0,good=0;
    for(int y=y0+4;y<y1;y+=8)for(int x=x0+4;x<x1;x+=8){
        ++total;
        const auto f=flow(x,y,false);
        if(!(std::abs(f.x)<=128.f && std::abs(f.y)<=128.f))continue;
        const int xx=x+int(std::round(f.x*w/960.f)),yy=y+int(std::round(f.y*h/536.f));
        if(xx<x0 || xx>=x1 || yy<y0 || yy>=y1)continue;
        const auto b=flow(xx,yy,true);
        const float dx=f.x+b.x,dy=f.y+b.y;
        if(!(dx*dx+dy*dy<=9.f))continue;
        const auto* a=old.rgba.data()+4*(y*w+x);
        const auto* c=current.data()+4*(yy*w+xx);
        if(std::max({std::abs(a[0]-c[0]),std::abs(a[1]-c[1]),std::abs(a[2]-c[2])})<=30)++good;
    }
    return total>=64 && good*10>=7*total;
}

enum class DepthRequest { Infer, Reproject, NewShot };

// Only the mailbox is shared. Timeline, anchor and counters belong to
// the video thread. This is also the entry point for the host simulator.
template<class Packet>
struct DepthStream {
    using Clock=std::chrono::steady_clock;
    using DepthQueue=DepthMailbox<Packet>;
    DepthQueue depthQueue;
    DepthTimeline timeline;
    uint64_t shot=0;
    Packet anchor;
    DepthTicket submitted{};
    DepthMatch match=DepthMatch::Missing;
    bool anchorFresh=false;
    float ageMs=-1.f;
    struct DepthStats {
        int submitted=0,replaced=0,dropped=0,received=0,failed=0;
        int reused=0,flat=0,warped=0,expired=0,exact=0;
        float maxAgeMs=0;
    } stats;

    template<class Factory>
    explicit DepthStream(Factory make):depthQueue(make){}
    // An older completion may wake the consumer first. A failed result
    // still completes its ticket and must not leave a pause waiting forever.
    bool awaiting(int64_t pts) const {
        return submitted && submitted.pts==pts && depthQueue.current(submitted.generation) &&
               !submitted.identifies(anchor);
    }
    void reset(){
        depthQueue.invalidate();
        anchor.ok=anchorFresh=false;
        timeline={};
        submitted={};
        match=DepthMatch::Missing;
        ageMs=-1.f;
    }

    // Never wait for inference, including the first frame, a seek and a
    // model switch. Only CPU-owned snapshots cross the thread boundary.
    float sample(const std::vector<uint8_t>& rgba,int w,int h,int64_t pts,Clock::time_point started,
                 bool paused,bool throttle,bool inspect,bool redraw=false,
                 int64_t renderPts=0,bool cutBeforeSubmit=false,bool motion=false,
                 DepthRequest request=DepthRequest::Infer,const DepthBinding* binding=nullptr){
        const auto ns=[](Clock::time_point t){
            return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
        };
        // A future job can already be complete when rendering the second
        // picture of a pair. Keep the matching anchor until both draws have
        // used it. A generation change still invalidates it immediately.
        const bool retained=binding && binding->output.identifies(anchor) &&
                            (binding->pairedPts || !redraw) && anchor.ok;
        const uint64_t through=binding && depthQueue.current(binding->output.generation)
            ?binding->output.sequence:0;
        anchorFresh=!retained && depthQueue.take(anchor,through);
        if(!anchorFresh && anchor.ok && !depthQueue.current(anchor.generation)) anchor.ok=false;
        if(anchorFresh){
            if(anchor.ok) ++stats.received;
            else ++stats.failed;
        }
        const int64_t outputPts=renderPts>0?renderPts:pts;
        const auto selectTime=ns(Clock::now());
        match=DepthMatch::Missing;
        if(binding && depthQueue.current(binding->output.generation))
            match=binding->match(anchor,w,h,outputPts);
        // A buffered frame still belongs to the preceding shot. Consume its
        // completed depth before resetting the worker for this new input.
        if(cutBeforeSubmit) depthQueue.invalidate();
        // With two buffered pictures the previous shot may still have a
        // valid frame in flight. Reset the model on the input side without
        // discarding it. Keep the shot number if a pending job is replaced.
        if(request==DepthRequest::NewShot)++shot;
        if(!redraw)submitted={};
        if(request!=DepthRequest::Reproject && !redraw && (binding || timeline.due(pts,throttle,paused))){
            const auto result=depthQueue.submit([&](Packet& job){
                job.sequence=++timeline.sequence;
                job.shot=shot;
                job.w=w; job.h=h;
                job.pts=pts; job.capturedNs=ns(started);
                job.inspect=inspect; job.paused=paused; job.motion=motion;
                job.rgba=rgba;
                submitted={job.generation,job.sequence,job.pts,job.capturedNs,ns(Clock::now())};
            });
            if(result==DepthQueue::Submitted::Dropped) ++stats.dropped;
            else {
                ++stats.submitted;
                if(result==DepthQueue::Submitted::Replaced) ++stats.replaced;
                timeline.submittedPts=pts;
            }
        }
        timeline.lastPts=pts;
        // A verified frame has binary validity. Wall age stays observable
        // but cannot animate convergence or attenuate a matched disparity.
        float weight;
        if(binding){
            ageMs=anchor.ok?float(std::max<int64_t>(0,selectTime-anchor.capturedNs))*1e-6f:-1.f;
            weight=match==DepthMatch::Missing?0.f:1.f;
        }else weight=DepthTimeline::weight(anchor,w,h,outputPts,selectTime,paused,ageMs);
        if(weight>0.f){
            if(!anchorFresh) ++stats.reused;
            stats.maxAgeMs=std::max(stats.maxAgeMs,ageMs);
        }else if(anchor.ok && (!binding || binding->output)) ++stats.expired;
        return weight;
    }
};

} // namespace pilivr
