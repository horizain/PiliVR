#pragma once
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
// The fourth slot lets the producer replace a pending job while the other three
// are pending, executing and completed. No mutex or wait on the video side.
template<class Packet>
class DepthMailbox {
    struct Slot {
        std::atomic<bool> busy{false};
        Packet packet;
    };
    std::array<Slot,4> pool;
    std::atomic<Slot*> pending{nullptr}, ready{nullptr};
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
                    release(ready.exchange(slot));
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
        release(ready.exchange(nullptr));
    }
    bool current(uint64_t epoch) const { return generation.load()==epoch; }
    bool available() const { return ready.load()!=nullptr; }
    enum class Submitted { New, Replaced, Dropped };
    template<class Fill>
    Submitted submit(Fill fill){
        for(auto& s:pool){
            if(s.busy.exchange(true,std::memory_order_acquire)) continue;
            s.packet.generation=generation.load();
            try { fill(s.packet); }
            catch(...){release(&s); throw;}
            auto old=pending.exchange(&s);
            release(old);
            wake();
            return old?Submitted::Replaced:Submitted::New;
        }
        return Submitted::Dropped;
    }
    bool take(Packet& out){
        auto s=ready.exchange(nullptr);
        if(!s) return false;
        // Recheck here as well: invalidate can race the final publication.
        const bool valid=s->packet.generation==generation.load();
        if(valid) std::swap(out,s->packet);
        release(s);
        return valid;
    }
};

struct DepthFrame {
    uint64_t generation=0, sequence=0;
    int w=0,h=0;
    int64_t pts=0, capturedNs=0;
    bool inspect=false,paused=false,ok=false,motion=false;
    std::vector<uint8_t> rgba;
    std::vector<float> raw;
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
public:
    void reset(){ width=height=0; }
    // Check a proposed camera translation before update() advances history.
    // Compare actual colors, including chroma on equal-luma shot changes.
    bool matchesPan(const uint8_t* rgba,int w,int h,int x0,int y0,int x1,int y1,int dx,int dy) const {
        if(width!=w || height!=h || (!dx && !dy))return false;
        const int left=std::max(x0,x0-dx),right=std::min(x1,x1-dx);
        const int top=std::max(y0,y0-dy),bottom=std::min(y1,y1-dy);
        if(left>=right || top>=bottom)return false;
        int count=0,base=0,aligned=0,outliers=0;
        for(int y=top;y<bottom;y+=5){
            for(int i=(y*w+left+15)&~15;i<y*w+right;i+=16){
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
    bool update(const uint8_t* rgba,int w,int h,int x0,int y0,int x1,int y1,bool checkColor=false){
        const bool known=width==w && height==h;
        width=w; height=h;
        previous.resize((w*h+15)/16);
        int changed=0,colorChanges=0,count=0;
        for(int y=0;y<h;++y){
            const int row=y*w;
            for(int i=(row+15)&~15;i<row+w;i+=16){
                const auto p=rgba+i*4;
                const Sample value{p[0],p[1],p[2]};
                if(y>=y0 && y<y1 && i>=row+x0 && i<row+x1){
                    const Sample& old=previous[i/16];
                    changed+=std::abs(value.luma()-old.luma())>9140;
                    if(checkColor){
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
        return known && (changed*10>count*3 || colorChanges*10>count*6);
    }
};

// PTS follows the movie across rate changes. The monotonic clock covers
// missing/repeated timestamps and a stalled decoder. A paused exact frame
// remains valid even if model loading takes seconds.
struct DepthTimeline {
    int64_t lastPts=0, submittedPts=0;
    uint64_t sequence=0;
    bool discontinuity(int64_t pts) const {
        return pts>0 && lastPts>0 && (pts<lastPts || pts-lastPts>200000000);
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

enum class DepthRequest { Infer, Reproject };

// Only the mailbox is shared. Timeline, anchor and counters belong to
// the video thread. This is also the entry point for the host simulator.
template<class Packet>
struct DepthStream {
    using Clock=std::chrono::steady_clock;
    using DepthQueue=DepthMailbox<Packet>;
    DepthQueue depthQueue;
    DepthTimeline timeline;
    Packet anchor;
    bool anchorFresh=false;
    float ageMs=-1.f;
    struct DepthStats {
        int submitted=0,replaced=0,dropped=0,received=0,failed=0;
        int reused=0,flat=0,warped=0,expired=0,exact=0;
        float maxAgeMs=0;
    } stats;

    template<class Factory>
    explicit DepthStream(Factory make):depthQueue(make){}
    void reset(){
        depthQueue.invalidate();
        anchor.ok=anchorFresh=false;
        timeline={};
        ageMs=-1.f;
    }

    // Never wait for inference, including the first frame, a seek and a
    // model switch. Only CPU-owned snapshots cross the thread boundary.
    float sample(const std::vector<uint8_t>& rgba,int w,int h,int64_t pts,Clock::time_point started,
                 bool paused,bool throttle,bool inspect,bool redraw=false,
                 int64_t renderPts=0,bool cutBeforeSubmit=false,bool motion=false,
                 DepthRequest request=DepthRequest::Infer){
        const auto ns=[](Clock::time_point t){
            return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
        };
        anchorFresh=depthQueue.take(anchor);
        if(!anchorFresh && anchor.ok && !depthQueue.current(anchor.generation)) anchor.ok=false;
        if(anchorFresh){
            if(anchor.ok) ++stats.received;
            else ++stats.failed;
        }
        // A buffered frame still belongs to the preceding shot. Consume its
        // completed depth before resetting the worker for this new input.
        if(cutBeforeSubmit) depthQueue.invalidate();
        if(request!=DepthRequest::Reproject && !redraw && timeline.due(pts,throttle,paused)){
            const auto result=depthQueue.submit([&](Packet& job){
                job.sequence=++timeline.sequence;
                job.w=w; job.h=h;
                job.pts=pts; job.capturedNs=ns(started);
                job.inspect=inspect; job.paused=paused; job.motion=motion;
                job.rgba=rgba;
            });
            if(result==DepthQueue::Submitted::Dropped) ++stats.dropped;
            else {
                ++stats.submitted;
                if(result==DepthQueue::Submitted::Replaced) ++stats.replaced;
                timeline.submittedPts=pts;
            }
        }
        timeline.lastPts=pts;
        const float weight=DepthTimeline::weight(anchor,w,h,renderPts>0?renderPts:pts,ns(Clock::now()),paused,ageMs);
        if(weight>0.f){
            if(!anchorFresh) ++stats.reused;
            stats.maxAgeMs=std::max(stats.maxAgeMs,ageMs);
        }else if(anchor.ok) ++stats.expired;
        return weight;
    }
};

} // namespace pilivr
