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
void readyOrder(){
    Stream s([]{return Backend{};});
    auto& queue=s.depthQueue;
    auto submit=[&](uint64_t seq){
        queue.submit([&](DepthFrame& packet){
            packet.w=width;packet.h=height;packet.sequence=seq;
            packet.rgba.assign(width*height*4,uint8_t(seq));
        });
        await([&]{return queue.available(seq);});
    };
    DepthFrame frame;
    // Sample N is still in the older slot when N+1 finishes early.
    submit(1);submit(2);
    check(queue.take(frame,1) && frame.sequence==1 && frame.rgba[0]==1 &&
          !queue.available(1) && queue.available(2),"early completion displaced an exact job");
    check(!queue.take(frame,1) && queue.available(2),"consumed a future job");
    check(queue.take(frame,2) && frame.sequence==2 && !queue.available(),
          "future job was stranded");
    submit(3);submit(4);submit(5);
    check(!queue.available(3) && queue.available(4) && queue.available(5),
          "unbounded or incorrectly evicted completions");
    check(queue.take(frame) && frame.sequence==5 && !queue.available(),
          "unbound playback must take the newest and release older results");
    submit(6);submit(7);
    const auto before=frame.generation;
    queue.invalidate();
    check(!queue.available() && !queue.take(frame,7),"stale completion crossed seek");
    submit(1);
    check(queue.take(frame,1) && before!=frame.generation && frame.sequence==1,
          "sequence cannot restart after generation change");
    std::puts("PASS two in-flight results, exact order, bounded replacement, seek and unbound drain");
}
void unknownRate(){
    ObservedCadence source;
    auto step=[&](int us){return source.update(int64_t(us)*1000,true);};
    for(int dt:{33000,34000,40000,42000,50000,160000,-33000})
        check(!step(dt) && !source.candidate,"ordinary VOD claimed a high frame rate");
    check(!step(16683) && !step(33367) && !step(33367) && step(16683)==16666667,
          "coalesced 59.94 fps callbacks never reached high rate");
    check(!consecutivePictures(33367000,step(33367)) && consecutivePictures(16683000,step(16683)),
          "inferred rate allowed a nonadjacent picture");
    check(!step(20000) && step(20000)==20000000 && !consecutivePictures(40000000,step(40000)),
          "50 fps switch or missing callback");
    for(int i=0;i<3;i++)step(40000);
    check(!source.candidate && !source.locked,"normal 25 fps playback retained the previous lock");
    check(!step(20833) && step(20833) && !step(-1) && !step(20833) && step(20833),
          "48 fps reversal retained a candidate");
    check(!source.update(16667000,false) && !source.candidate && !step(16667),
          "disabled mode leaked a stale observation");
    check(!step(42000) && !step(16667) && !step(500000) && !source.candidate,
          "irregular VOD triggered high rate");
    std::puts("PASS metadata-free 48/50/60 fps, dropped callbacks, speed changes and reset");
}
void highRatePairs(){
    const auto step=pairedPeriodNs(60,true);
    check(step==16666667 && pairedPeriodNs(50,true)==20000000 &&
          pairedPeriodNs(59.94f,true)>step && pairedPeriodNs(48,true)>20000000 &&
          !pairedPeriodNs(30,true) && !pairedPeriodNs(60,false) && !pairedPeriodNs(90,true),
          "unexpected high rate scheduling");
    Guide a(width*height*4,32),b(a.size(),40),c(a.size(),190),d(a.size(),195);
    Stream s([]{return Backend{};});
    auto tick=[&](const Guide& in,int i,DepthRequest req,const DepthBinding& output){
        const auto pts=i*step;
        return s.sample(in,width,height,pts,Clock::now(),false,false,false,false,
                        i>2?pts-2*step:0,false,false,req,&output);
    };
    check(!tick(a,1,DepthRequest::Infer,{}),"first picture invented a job");
    const auto first=s.submitted;
    await([&]{return s.depthQueue.available();});
    check(!tick(b,2,DepthRequest::Reproject,{}) && !s.submitted,
          "second picture submitted an extra job");
    // A cut arrives at C. Both A and B are still visible, and C can
    // finish inference before B is drawn. The cut must not erase A.
    check(tick(c,3,DepthRequest::NewShot,{first,{},&a,step})==1.f &&
          s.match==DepthMatch::Exact && first.identifies(s.anchor),"lost exact A");
    const auto third=s.submitted;
    await([&]{return s.depthQueue.available();});
    const DepthBinding pair{first,first,&b,step,true,2*step};
    check(tick(d,4,DepthRequest::Reproject,pair)==1.f && s.match==DepthMatch::Paired &&
          s.depthQueue.available() && !s.anchorFresh && first.identifies(s.anchor),
          "new job replaced the previous picture's depth before its partner");
    for(int i=0;i<6;++i){
        auto bad=pair;
        switch(i){
            case 0: bad.pairedPts+=step;break;
            case 1: bad.previous={};break;
            case 2: ++bad.previous.generation;break;
            case 3: ++bad.output.sequence;break;
            case 4: bad.allowWarp=false;break;
            case 5: bad.pairedPts=first.pts;break;
        }
        check(bad.match(s.anchor,width,height,bad.pairedPts)==DepthMatch::Missing,
              "paired across stale, skipped, repeated or unshown picture");
    }
    check(tick(d,5,DepthRequest::NewShot,{third,first,&c,step,false})==1.f &&
          s.match==DepthMatch::Exact && third.identifies(s.anchor) && s.anchor.shot==1,
          "new shot lost its own result");
    s.reset();
    check(!tick(d,6,DepthRequest::Infer,{third,third,&d,step,true,4*step}),
          "paired with an invalidated generation after seek");
    std::puts("PASS high rate real pairs, cut, early future completion, missing donor and seek");
}
void gapTiming(){
    check(vodPeriodNs(30,true)==period && !vodPeriodNs(30,false) && !vodPeriodNs(60,true),
          "nominal period selected for the wrong playback mode");
    check(unknownVodBudgetNs(0)==period && unknownVodBudgetNs(-1)==period &&
          unknownVodBudgetNs(40000000)==40000000 && !unknownVodBudgetNs(16666667) &&
          !unknownVodBudgetNs(60000000),"invalid startup budget without an encoded rate");
    check(unknownVodBudgetNs(51207000)==50000000 && unknownVodBudgetNs(54999999)==50000000 &&
          !unknownVodBudgetNs(55000000) && unknownVodBudgetNs(100000000,true)==period &&
          !unknownVodBudgetNs(16666667,true),"poster offset lost depth or extended the drain deadline");
    DepthTimeline resume;
    resume.lastPts=4746667001000LL;
    const int64_t timed=263925473878000LL;
    check(unknownVodBudgetNs(1775558000,true)==period &&
          unknownVodBudgetNs(timed-resume.lastPts,resume.discontinuity(timed))==period &&
          !unknownVodBudgetNs(60000000,resume.discontinuity(resume.lastPts+60000000)),
          "unrated resume must bind across the media to display clock switch only");
    const auto slow=vodPeriodNs(20,true);
    check(slow==50000000 && vodPeriodNs(19.98f,true)>slow && !vodPeriodNs(20,false) &&
          !vodPeriodNs(15,true) && !vodPeriodNs(20,true,true) && vodPeriodNs(24,true,true)>0,
          "20 fps frame binding must stay inside the normal-speed single-frame budget");
    check(consecutivePictures(slow,slow) && !consecutivePictures(2*slow,slow),
          "skipped 20 fps exposure treated as adjacent");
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
    readyOrder();
    unknownRate();
    highRatePairs();
    verifyWarp();
    std::puts("PASS camera scheduling: job 68, job 69, gaps, deadline, identity, cuts, pause, seek, two-way warp");
    return 0;
}catch(const std::exception& e){
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
