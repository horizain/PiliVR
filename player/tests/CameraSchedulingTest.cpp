// A frame's eligibility follows identity and verified motion, independent
// of the time already spent waiting for a GPU fence. No GL or NPU needed.
#include "async_depth.h"
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

using namespace pilivr;
using Stream=DepthStream<DepthFrame>;
using Clock=Stream::Clock;
using namespace std::chrono_literals;

namespace {
constexpr int width=128,height=72;
constexpr int64_t period=33333333;
using Guide=std::vector<uint8_t>;
void check(bool ok,const char* reason){
    if(!ok)throw std::runtime_error(reason);
}
template<class P> void await(P ready){
    const auto until=Clock::now()+2s;
    while(!ready()){
        check(Clock::now()<until,"depth worker timeout");
        std::this_thread::yield();
    }
}
struct Backend {
    void power(bool){}
    void process(DepthFrame& job){
        job.raw.assign(size_t(job.w)*job.h,job.rgba[0]/255.f);
        job.ok=true;
    }
};
void identityAndCuts(){
    Guide a(width*height*4,1),b(a.size(),2),c(a.size(),3);
    Stream s([]{return Backend{};});
    auto next=[&](const Guide& guide,int64_t pts,const DepthBinding& bind,bool cut=false){
        const auto capture=Clock::now()-250ms;
        return s.sample(guide,width,height,pts,capture,false,false,false,false,
                        bind.output.pts,cut,true,DepthRequest::Infer,&bind);
    };
    auto drain=[&](const DepthBinding& bind){
        return s.sample(*bind.guide,width,height,bind.output.pts,Clock::now(),true,
                        false,false,true,0,false,false,DepthRequest::Infer,&bind);
    };
    check(next(a,period,{})==0.f,"warmup manufactured an anchor");
    const auto first=s.submitted;
    await([&]{return s.depthQueue.available();});
    // B arrives after one missed picture. A is already buffered. Keep it,
    // prohibit A/B interpolation, and let B's job run in A's generation.
    check(next(b,period*3,{first,{},&a})==1.f && s.match==DepthMatch::Exact &&
          s.ageMs>=249 && s.stats.expired==0,"slow exact A faded during B's capture");
    const auto second=s.submitted;
    check(second.generation==first.generation && first.sequence+1==second.sequence,
          "gap reset an in-flight generation");
    await([&]{return s.depthQueue.available();});
    // C is now a genuine cut. B is still the outgoing image.
    check(next(c,period*4,{second,first,&b,period,false},true)==1.f,
          "incoming cut erased last held image");
    const auto third=s.submitted;
    check(!s.depthQueue.current(second.generation) && third.generation!=second.generation,
          "first image of new shot kept prior generation");
    await([&]{return s.depthQueue.available();});
    check(drain({third,second,&c})==1.f && s.stats.submitted==3,"drain submitted or lost C");
    check(drain({second,first,&b})==0.f,"drain accepted the old shot");
    check(drain({third,{},&b})==0.f,"same PTS with a changed guide");
    check(drain({third,{},&c})==1.f,"exact paused redraw lost C");
    check(next(a,third.pts,{third,{},&c})==1.f,"repeated PTS dropped prior image");
    const auto fourth=s.submitted;
    check(fourth.sequence==third.sequence+1,"repeated PTS did not get a new ticket");
    await([&]{return s.depthQueue.available();});
    check(drain({third,{},&a})==0.f,"sequence alias on repeated PTS");
    check(drain({fourth,{},&a})==1.f,"missing submission for repeated PTS");
    s.reset();
    check(!s.submitted && !s.anchor.ok && drain({fourth,{},&a})==0.f,"seek retained stale RGB");
}
void verifyWarp(){
    DepthFrame d;
    d.ok=true;d.w=width;d.h=height;d.generation=4;d.sequence=11;d.pts=period;d.capturedNs=100;
    d.rgba.resize(width*height*4);
    d.raw.assign(width*height,.5f);
    Guide g(d.rgba.size());
    for(int y=0;y<height;++y)for(int x=0;x<width;++x)for(int k=0;k<4;++k){
        const uint8_t value=uint8_t((x*41+y*17+k*83)&255);
        d.rgba[4*(y*width+x)+k]=value;
        g[4*(y*width+(x+4)%width)+k]=value;
    }
    const DepthTicket a{4,11,period,100,150},b{4,12,period*2,200,250};
    DepthBinding bind{b,a,&g,period,true};
    auto match=[&](const DepthBinding& use){return use.match(d,width,height,use.output.pts);};
    check(match(bind)==DepthMatch::Previous,"valid neighboring map rejected");
    for(int i=0;i<10;++i){
        auto invalid=bind;
        switch(i){
            case 0: ++invalid.output.sequence;break;
            case 1: invalid.output.pts+=period;break;
            case 2: ++invalid.previous.capturedNs;break;
            case 3: invalid.output.pts=a.pts-1;break;
            case 4: ++invalid.output.generation;break;
            case 5: invalid.allowWarp=false;break;
            case 6: invalid.output.pts=a.pts;break;
            case 7: ++invalid.previous.generation;break;
            case 8: invalid.guide=nullptr;break;
            case 9: invalid.output.capturedNs=a.capturedNs;break;
        }
        check(match(invalid)==DepthMatch::Missing,"invalid adjacent warp accepted");
    }
    auto verify=[&](auto flow){return verifyDepthPair(d,g,0,0,width,height,flow);};
    check(verify([](int,int,bool back){return Pan{back?-30.f:30.f,0};}),"two-way match lost");
    check(!verify([](int,int,bool){return Pan{30,0};}),"bad reverse motion accepted");
    check(!verify([](int,int,bool){return Pan{};}),"wrong stationary colors accepted");
    check(!verify([](int,int,bool){return Pan{std::numeric_limits<float>::quiet_NaN(),0};}),
          "non-finite motion accepted");
    g=d.rgba;
    check(verify([](int,int,bool){return Pan{};}),"identical guides rejected");
    d.raw.pop_back();
    check(match(bind)==DepthMatch::Missing,"short map accepted");
}
void gapTiming(){
    check(vodPeriodNs(30,true)==period && !vodPeriodNs(30,false) && !vodPeriodNs(60,true),
          "nominal period selected for the wrong playback mode");
    DepthTimeline clock;
    clock.lastPts=1000000000;
    int64_t estimate=0;
    for(int64_t gap:{67000000,66000000,100000000,134000000,167000000,200000000,267000000}){
        estimate=measuredPeriodNs(estimate,gap,period);
        check(estimate==period && !consecutivePictures(gap,estimate),"learned a missing picture as adjacent");
        check(!clock.discontinuity(clock.lastPts+gap,true),"same-shot gap reset VOD");
    }
    check(consecutivePictures(33000000,period) && consecutivePictures(34000000,period) &&
          !consecutivePictures(0,period) && !consecutivePictures(-1,period),"invalid motion cadence");
    check(clock.discontinuity(clock.lastPts-1,true) && clock.discontinuity(clock.lastPts+267000000),
          "timebase reset not recognized");
    DepthScene scene;
    Guide red(width*height*4),green(red.size());
    for(size_t i=0;i<red.size();i+=4){red[i]=255; green[i+1]=75;}
    check(!scene.update(red.data(),width,height,0,0,width,height,true) &&
          !scene.update(red.data(),width,height,0,0,width,height,true) &&
          scene.update(green.data(),width,height,0,0,width,height,true),
          "equal-luma shot change without FRC");
}
// Original target capture. Job 68 finishes early, but its matching image
// gets to selection after the old timeout. Job 69 is in flight at the gap.
void frozenEvents(const char* path){
    std::ifstream file(path);
    check(file.good(),"missing gap trace");
    std::string line;
    DepthTicket a{},b{};
    int64_t done=0,arrival=0;
    bool expired=false,kept=false;
    while(std::getline(file,line)){
        std::istringstream s(line);
        int64_t t,x[8];char op;
        s>>t>>op;
        for(auto& v:x)check(bool(s>>v),"malformed trace");
        if(op=='J' && (x[1]==68 || x[1]==69)){
            (x[1]==68?a:b)={uint64_t(x[0]),uint64_t(x[1]),x[2],x[3],t};
        }else if(op=='D' && x[1]==68 && x[3])done=t;
        else if(op=='S' && x[0]==a.pts && x[3]==68){
            DepthFrame d;
            d.ok=true;d.w=d.h=1;d.generation=x[2];d.sequence=x[3];d.pts=x[5];d.capturedNs=x[6];
            d.rgba.resize(4);d.raw.resize(1);
            float age=0;
            check(done>a.submittedNs && done<x[1] && x[7]==0 &&
                  DepthTimeline::weight(d,1,1,x[0],x[1],false,age)==0 && age>215.f,
                  "historical timeout control no longer reproduces");
            check(DepthBinding{a,{},&d.rgba}.match(d,1,1,x[0])==DepthMatch::Exact,
                  "exact held frame depends on wall time");
            expired=true;
        }else if(op=='L' && x[2]==70){
            arrival=t;
            check(!consecutivePictures(x[0]-b.pts,period),"paired across 167 ms hole");
            DepthTimeline c;
            c.lastPts=b.pts;
            check(!c.discontinuity(x[0],true),"dropped active job at 167 ms hole");
        }else if(op=='S' && x[0]==b.pts){
            check(arrival>0 && b.pending(x[1],arrival,period),"discarded job before deadline");
            check(!b.pending(arrival+period,arrival,period) &&
                  !b.pending(b.submittedNs+2*period,b.submittedNs+2*period,period),
                  "poll extended deadline");
            kept=true;
        }
    }
    check(expired && kept,"required historical counterexample missing");
}
}
int main()try{
    gapTiming();
    frozenEvents("player/tests/data/stereo_gap_518.events");
    identityAndCuts();
    verifyWarp();
    std::puts("PASS camera scheduling: job 68, job 69, gaps, deadline, identity, cuts, pause, seek, two-way warp");
    return 0;
}catch(const std::exception& e){
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
