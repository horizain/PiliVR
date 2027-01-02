// Host test. Real video-side submission and result selection, synthetic
// source clock and inference delay. No claim about decoder or GL throughput.
#include "async_depth.h"
#include "eco_cadence.h"
#include "motion_match.h"
#include "disparity.h"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <string>
using namespace std::chrono_literals;
using namespace pilivr;
using Stream=DepthStream<DepthFrame>;
using Clock=Stream::Clock;

struct SlowDepth {
    int ms;
    std::atomic<bool>* blocked=nullptr;
    void power(bool) {}
    void process(DepthFrame& job){
        const auto stamp=job.rgba[0],last=job.rgba.back();
        if(blocked && job.sequence==2){
            blocked->store(true);
            std::this_thread::sleep_for(500ms);
            blocked->store(false);
        }else std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        assert(job.rgba.front()==stamp && job.rgba.back()==last);
        job.raw.assign(size_t(job.w)*job.h,float(stamp));
        job.ok=true;
    }
};

static void simulate(int fps,int delay,bool throttle,bool stall){
    std::atomic<bool> blocked{false};
    Stream stream([&]{return SlowDepth{delay,stall?&blocked:nullptr};});
    const int w=518,h=294,frames=2*fps;
    std::vector<uint8_t> rgba(w*h*4);
    int duringStall=0,staleFlat=0,used=0,recovered=0;
    uint64_t lastSequence=0;
    std::vector<double> calls;
    double maxLateMs=0;
    const auto start=Clock::now();
    for(int i=0;i<frames;++i){
        const auto offset=std::chrono::nanoseconds(int64_t(i)*1000000000/fps);
        std::this_thread::sleep_until(start+offset);
        std::fill(rgba.begin(),rgba.end(),uint8_t(i));
        const auto t=Clock::now();
        const int64_t pts=1000000000LL+offset.count();
        const float weight=stream.sample(rgba,w,h,pts,t,false,throttle,false);
        const auto done=Clock::now();
        calls.push_back(std::chrono::duration<double,std::milli>(done-t).count());
        maxLateMs=std::max(maxLateMs,std::chrono::duration<double,std::milli>(done-(start+offset)).count());
        assert(rgba.front()==i && rgba.back()==i);
        if(blocked) ++duringStall;
        if(weight>0){
            auto& a=stream.anchor;
            assert(a.ok && a.pts<=pts && a.sequence>=lastSequence);
            assert(a.raw.front()==a.rgba.front() && a.raw.back()==a.rgba.back());
            assert(stream.ageMs<160.f);
            lastSequence=a.sequence;
            ++used;
            if(staleFlat) ++recovered;
        }else if(stream.ageMs>=160.f) ++staleFlat;
    }
    const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    const double hz=(frames-1)/seconds;
    std::sort(calls.begin(),calls.end());
    const auto& s=stream.stats;
    std::printf("source=%d delay=%dms throttle=%d stall=%d frames=%d rate=%.2f accepted=%d "
                "reused=%d noDepth=%d replaced=%d duringStall=%d expired=%d recovered=%d "
                "handoffP95=%.3fms maxLate=%.3fms\n",fps,delay,throttle,stall,frames,hz,
                s.received,s.reused,frames-used,s.replaced,duringStall,staleFlat,recovered,
                calls[calls.size()*95/100],maxLateMs);
    assert(hz>fps*.95 && used>frames/2 && s.dropped==0);
    assert(s.submitted==(throttle && fps>=46?frames/2:frames));
    if(delay==40 && fps==60) assert(s.received<frames/2 && s.reused>0 && s.replaced>0);
    if(stall) assert(duringStall>=20 && staleFlat>=10 && recovered>=20);
    else assert(used>frames*9/10);
}

static void pairedCuts(bool motion){
    Stream stream([]{return SlowDepth{2};});
    const int w=64,h=32;
    std::vector<uint8_t> rgba(w*h*4,0);
    int64_t previous=0;
    for(int i=1;i<=18;++i){
        std::fill(rgba.begin(),rgba.end(),uint8_t(i));
        const int64_t pts=(motion?0:1000000000LL)+(i-1)*33333333LL;
        // Inputs in different scenes can be adjacent. The preceding output
        // should survive the reset, and no motion warp should be necessary.
        const float weight=stream.sample(rgba,w,h,pts,Clock::now(),false,false,false,false,previous,i>1,motion);
        if(i>1){
            assert(weight==1.f && stream.anchorFresh && stream.anchor.pts==previous);
            assert(stream.anchor.motion==motion);
            assert(stream.anchor.raw.front()==i-1 && !stream.depthQueue.current(stream.anchor.generation));
        }else assert(!weight);
        const auto deadline=Clock::now()+2s;
        while(!stream.depthQueue.available()){assert(Clock::now()<deadline);std::this_thread::yield();}
        previous=pts;
    }
    assert(stream.sample(rgba,w,h,previous,Clock::now(),true,false,false,true)==1.f);
    assert(stream.anchor.pts==previous && stream.anchor.raw.front()==18);
    assert(stream.stats.submitted==18 && stream.stats.received==18 && !stream.stats.reused);
    stream.depthQueue.invalidate();
    assert(!stream.sample(rgba,w,h,previous,Clock::now(),true,false,false,true));
    assert(!stream.anchor.ok);
    std::puts("[PASS] paired RGB and depth through cuts, final drain and stale-result rejection");
}

static void economy(){
    Stream stream([]{return SlowDepth{1};});
    EcoCadence cadence;
    std::vector<uint8_t> rgba(32*16*4,0);
    bool submitted=false;
    int64_t lastRequest=-1;
    for(int i=0;i<30;++i){
        const int64_t pts=i*33333333LL;
        const bool cut=i==10; // normally a skipped inference
        const bool request=cadence.infer(pts,25000000,cut);
        std::fill(rgba.begin(),rgba.end(),uint8_t(i));
        const float weight=stream.sample(rgba,32,16,pts,Clock::now(),false,false,false,false,
                                          pts-33333333,cut,true,request?DepthRequest::Infer:DepthRequest::Reproject);
        if(i){
            assert(weight==1.f&&stream.anchorFresh==submitted);
            assert(stream.anchor.pts==lastRequest);
            if(cut)assert(request&&!stream.depthQueue.current(stream.anchor.generation));
            if(i==11)assert(stream.anchor.raw[0]==10);
        }
        submitted=request;
        if(!request)continue;
        lastRequest=pts;
        const auto deadline=Clock::now()+2s;
        while(!stream.depthQueue.available()){assert(Clock::now()<deadline);std::this_thread::yield();}
    }
    assert(stream.stats.submitted==20&&stream.stats.reused>=8&&!stream.stats.dropped);
    std::puts("[PASS] consume skipped-depth inputs without crossing a scene boundary");
}

static void policy(){
    DepthFrame a;
    a.ok=true; a.w=518; a.h=294; a.pts=1000000000LL; a.capturedNs=0;
    float age;
    auto weight=[&](int ms){return DepthTimeline::weight(a,518,294,a.pts+ms*1000000LL,0,false,age);};
    assert(weight(-1)==0 && weight(100)==1 && std::abs(weight(130)-.5f)<.001f && weight(160)==0);
    assert(DepthTimeline::weight(a,448,252,a.pts,0,false,age)==0);
    assert(DepthTimeline::weight(a,518,294,0,170000000,false,age)==0);
    assert(DepthTimeline::weight(a,518,294,a.pts,3000000000LL,true,age)==1);
    DepthTimeline clock;
    clock.lastPts=a.pts;
    assert(clock.discontinuity(a.pts-1) && clock.discontinuity(a.pts+201000000));
    assert(!clock.discontinuity(a.pts+41000000));
    DepthScene scene;
    std::vector<uint8_t> frame(64*64*4,8);
    auto cut=[&]{return scene.update(frame.data(),64,64,0,8,64,56);};
    assert(!cut() && !cut());
    std::fill_n(frame.data(),8*64*4,240);
    assert(!cut()); // letterbox
    std::fill(frame.begin(),frame.end(),225);
    assert(cut() && !cut());
    scene.reset(); assert(!cut());
    Stream stream([]{return SlowDepth{5};});
    assert(stream.sample(frame,64,64,1,Clock::now(),true,false,false)==0);
    assert(stream.awaiting(1) && !stream.awaiting(2));
    const auto deadline=Clock::now()+2s;
    while(!stream.depthQueue.available()){assert(Clock::now()<deadline);std::this_thread::yield();}
    // The mailbox is ready but the video thread has not taken the job yet.
    assert(stream.awaiting(1));
    assert(stream.sample(frame,64,64,1,Clock::now(),true,false,false,true)==1);
    assert(!stream.awaiting(1));
    assert(stream.stats.submitted==1); // no self-perpetuating preview redraw
    stream.anchor.ok=false;
    assert(!stream.awaiting(1)); // a failed inference is a completed ticket too
    assert(stream.sample(frame,64,64,1,Clock::now(),true,false,false)==0);
    assert(stream.awaiting(1)); // the same timestamp on a different capture
    stream.reset();
    assert(!stream.awaiting(1) && !stream.anchor.ok && !stream.depthQueue.available());
    std::puts("[PASS] cuts, PTS gaps, wrong tier, expiry, paused redraw and reset");
}

static void stress(){
    Stream stream([]{return SlowDepth{0};});
    std::vector<uint8_t> rgba(16*16*4);
    int resets=0;
    for(int i=1;i<=100000;++i){
        if(i%113==0){stream.reset();++resets;}
        std::fill(rgba.begin(),rgba.end(),uint8_t(i));
        float w=stream.sample(rgba,16,16,i,Clock::now(),false,false,false);
        if(w>0){
            const auto& a=stream.anchor;
            assert(a.generation==uint64_t(resets+1) && a.pts<i);
            assert(a.raw[0]==float(uint8_t(a.pts)) && a.rgba.back()==uint8_t(a.pts));
        }
        if(i%4==0) std::this_thread::yield();
    }
    assert(stream.stats.received>0 && stream.stats.dropped==0);
    std::printf("[PASS] 100000 concurrent submissions, %d invalidations\n",resets);
}

// Optional real input from the packaged 25 fps demo, scaled to RGBA by
// ffmpeg. Stream over stdin so tests never leave a directory of frame dumps.
static void replay(){
    const int w=518,h=294;
    std::vector<uint8_t> frame(w*h*4);
    Stream stream([]{return SlowDepth{40};});
    DepthScene scene;
    int frames=0,used=0,cuts=0;
    int64_t epochStart=0;
    Clock::time_point start{};
    while(std::fread(frame.data(),1,frame.size(),stdin)==frame.size()){
        if(!frames) start=Clock::now();
        std::this_thread::sleep_until(start+frames*40ms);
        const int64_t pts=1000000000LL+frames*40000000LL;
        const auto a=detectActiveFrameRGBA(frame.data(),w,h);
        if(scene.update(frame.data(),w,h,a.x0,a.y0,a.x1,a.y1)){
            stream.reset();
            epochStart=pts;
            ++cuts;
        }
        auto weight=stream.sample(frame,w,h,pts,Clock::now(),false,true,false);
        if(weight>0){
            assert(stream.anchor.pts>=epochStart && stream.anchor.pts<pts);
            ++used;
        }
        ++frames;
    }
    const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::printf("demo frames=%d cuts=%d rate=%.2f accepted=%d reused=%d usable=%d noDepth=%d\n",
                frames,cuts,(frames-1)/seconds,stream.stats.received,stream.stats.reused,used,frames-used);
    assert(frames==300 && cuts>=2 && used>frames*8/10);
}

static void cameraMotion(){
    MotionEvidence pan,invalid,staticField;
    for(int i=0;i<120*67;++i){
        pan.add(40.f,-8.f,-40.f,8.f);
        invalid.add(NAN,0.f,0.f,0.f);
        staticField.add(0.f,0.f,0.f,0.f);
    }
    const auto p=pan.proposal();
    assert(pan.cut() && p && p.x==40.f && p.y==-8.f);
    assert(invalid.cut() && !invalid.proposal());
    assert(!staticField.cut() && !staticField.proposal());
    // A fast pan can also trip the same-pixel luma detector. Only allow a
    // verified shift in the correct direction, even with a letterbox.
    constexpr int w=518,h=294,bar=26;
    const int dx=int(std::lround(p.x*w/960.f)),dy=int(std::lround(p.y*h/536.f));
    auto image=[](int ox,int oy,bool changeColor){
        std::vector<uint8_t> frame(w*h*4,0);
        for(int y=bar;y<h-bar;y++)for(int x=0;x<w;x++){
            const int i=4*(y*w+x);
            unsigned v=(x-ox)*19391u+(y-oy)*10993u;
            v=(v^(v>>11))*307u;
            const uint8_t g=uint8_t(32+(v>>9)%192);
            frame[i]=changeColor?0:128;
            frame[i+1]=changeColor?g+24:g;
            frame[i+2]=changeColor?255:128;
        }
        return frame;
    };
    const auto a=image(0,0,false),b=image(dx,dy,false),cut=image(dx,dy,true);
    DepthScene scene;
    auto match=[&](const auto& frame,int x,int y){
        return scene.matchesPan(frame.data(),w,h,0,bar,w,h-bar,x,y);
    };
    assert(!match(b,dx,dy));
    assert(!scene.update(a.data(),w,h,0,bar,w,h-bar));
    assert(!match(a,dx,dy) && !match(b,-dx,-dy) && !match(cut,dx,dy));
    assert(!match(b,w,h) && !match(b,0,0));
    assert(match(b,dx,dy));
    assert(scene.update(b.data(),w,h,0,bar,w,h-bar));
    assert(match(a,-dx,-dy));
    scene.reset();
    assert(!match(a,-dx,-dy));

    // A new palette can carry almost identical luma. Reject a full-frame
    // chroma cut, but keep a moving color patch and a mild exposure change.
    const auto recolored=image(0,0,true);
    auto patch=a,brighter=a;
    std::copy_n(recolored.begin(),w*(h/2)*4,patch.begin());
    for(size_t i=0;i<brighter.size();i+=4)
        for(int k=0;k<3;++k)brighter[i+k]+=20;
    auto note=[&](const auto& frame,bool color=true){
        return scene.update(frame.data(),w,h,0,bar,w,h-bar,color);
    };
    assert(!note(a) && !note(patch) && !note(a));
    assert(!note(brighter) && !note(a));
    assert(note(recolored) && !note(recolored));
    assert(!note(a,false));
}

static void opposingMotion(){
    for(int w:{448,518}){
        const int h=156,bar=12,dx=7;
        auto image=[&](int move,int seed,bool recolor=false){
            std::vector<uint8_t> frame(w*h*4,0);
            for(int y=bar;y<h-bar;++y)for(int x=0;x<w;++x){
                const int i=4*(y*w+x),src=x+(y<h/2?-move:move);
                unsigned v=unsigned(y*w+src+seed)*2654435761u;
                v=(v^(v>>16))*2246822519u;
                const int g=36+int((v>>22)%172);
                frame[i]=recolor?0:128;
                frame[i+1]=recolor?g+24:g;
                frame[i+2]=recolor?255:128;
            }
            return frame;
        };
        const auto a=image(0,0),b=image(dx,0),edit=image(dx,95173),chroma=image(dx,0,true);
        auto flow=[&](int,int y,bool rev){
            return Pan{(rev!=(y<h/2)?1.f:-1.f)*dx*960.f/w,0.f};
        };
        DepthScene scene;
        auto verify=[&](const auto& frame,auto motion,bool fast=false){
            return scene.localMotion(frame.data(),w,h,0,bar,w,h-bar,fast,motion);
        };
        assert(verify(b,flow)==0.f);
        assert(!scene.update(a.data(),w,h,0,bar,w,h-bar));
        assert(!scene.matchesPan(b.data(),w,h,0,bar,w,h-bar,dx,0));
        assert(verify(b,flow)>12.f && verify(b,flow,true)>12.f);
        assert(!verify(edit,flow,true) && !verify(chroma,flow,true));
        assert(!verify(b,[&](int x,int y,bool){return flow(x,y,false);}));
        assert(!verify(b,[&](int x,int y,bool r){return flow(x,y,!r);}));
        assert(!verify(b,[](int,int,bool){return Pan{NAN,0.f};},true));
        assert(!verify(b,[&](int x,int y,bool r){return r?Pan{0.f,INFINITY}:flow(x,y,r);}));
        assert(scene.update(b.data(),w,h,0,bar,w,h-bar));
        scene.reset();
        assert(!verify(a,flow,true));
    }
    // A fixed grid used to sample only the unchanged stripe at width 448.
    DepthScene scene;
    std::vector<uint8_t> stripes(448*64*4);
    assert(!scene.update(stripes.data(),448,64,0,0,448,64));
    for(int i=0;i<448*64;++i)if(i%16)stripes[4*i+1]=255;
    assert(scene.update(stripes.data(),448,64,0,0,448,64));
    std::puts("[PASS] local motion, reverse consistency, edits and staggered scene sampling");
}

static void exposureRamp(){
    constexpr int w=448,h=160,dx=14;
    auto image=[](int move,float gain){
        std::vector<uint8_t> frame(w*h*4,255);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            const float wave=std::sin((x-move+2*y)*.06545f);
            std::fill_n(frame.data()+4*(y*w+x),3,uint8_t(gain*(58.f+54.f*wave)));
        }
        return frame;
    };
    auto flow=[](int,int y,bool reverse){
        // A fast move with only one in four rows tracking in both directions.
        return Pan{(reverse?(y%4==0?-1.f:0.f):1.f)*dx*960.f/w,0.f};
    };
    DepthScene scene;
    auto push=[&](const auto& f){scene.update(f.data(),w,h,0,0,w,h,true);};
    auto verify=[&](const auto& f){return scene.localMotion(f.data(),w,h,0,0,w,h,true,flow);};
    const auto a=image(0,1.f),b=image(dx,1.25f);
    push(a);
    assert(!verify(b)); // One sudden flash is not evidence.
    push(image(0,.80f));push(a);
    assert(verify(b)>29.f);
    assert(!verify(image(-dx,1.25f)) && !verify(image(dx,.8f)));
    scene.breakExposure();
    assert(!verify(b));
    std::puts("[PASS] consistent moving exposure ramp, isolated flash and hard boundary");
}

int main(int argc,char** argv){
    if(argc==2 && std::string(argv[1])=="--demo"){replay();return 0;}
    policy(); cameraMotion(); opposingMotion(); exposureRamp(); pairedCuts(false); pairedCuts(true); economy(); stress();
    if(argc==1){
        simulate(25,40,true,false);
        simulate(30,40,true,false);
        simulate(60,40,true,false);
        simulate(60,40,false,false);
        simulate(60,10,false,true);
    }
}
