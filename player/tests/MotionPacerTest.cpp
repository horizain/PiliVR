#include "motion_pacer.h"
#include "eco_cadence.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace pilivr;

static void check(bool ok,const char* message){
    if(!ok){std::fprintf(stderr,"FAIL %s\n",message);std::exit(1);}
}

// Model both back-to-back draws (a busy worker) and the split source pass.
// Repeated XR ticks do not count as new video.
static void simulate(double fps,int hz,int lostPerThousand,int jitterUs,bool split,bool buffered=false){
    constexpr int seconds=180;
    const int64_t framePeriod=std::llround(5.e8/fps),tick=std::llround(1.e9/hz);
    std::mt19937 rng(412);
    std::vector<int64_t> arrivals;
    for(int n=0;n<seconds*fps;++n){
        const auto jitter=(int(rng()%(2*jitterUs+1))-jitterUs)*1000LL;
        const int64_t capture=std::llround(n*1.e9/fps)+jitter;
        const int64_t midpoint=capture+10000000;
        const int64_t offset=split&&n?sourcePassOffsetNs(2*framePeriod,false,false):0;
        if(n)arrivals.push_back(midpoint);
        arrivals.push_back(std::max(midpoint,capture+offset)+600000);
    }
    MotionPacer clock;
    MotionDelivery report;
    uint64_t ready=0,last=0,maxReady=0;
    int worst=0,changes=0;
    for(int i=0;i<hz*(seconds+1);++i){
        if(int(rng()%1000)<lostPerThousand)continue;
        const int64_t when=std::llround(i*1.e9/hz)+1000000;
        while(ready<arrivals.size()&&arrivals[ready]<=when)++ready;
        maxReady=std::max(maxReady,ready-last);
        const auto id=clock.select(last,ready,when,framePeriod,tick,10,buffered);
        check(id>=last&&id<=ready,"out of order or not produced yet");
        if(id==last)continue;
        check(id==last+1,"lost an output at a sustainable display rate");
        worst=std::max(worst,int((when-arrivals[id-1])/1000000));
        const auto kind=id==1?MovieFrame::Unpaired:id%2?MovieFrame::Source:MovieFrame::Midpoint;
        clock.selected(kind);
        if(report.record(id,1,1,kind,when)&&i<hz*seconds)++changes;
        // The first source arrives one full input period before interpolation
        // is possible. Measure the steady gaps from the first midpoint on.
        if(id==2)report.maxGap=0;
        last=id;
    }
    std::printf("%.3f -> %.3f fps at %d Hz (%s), missed ticks %d/1000, +/- %d us, max queue %llu, max wait %d ms\n",
        fps,double(changes)/seconds,hz,split?"split":"burst",lostPerThousand,jitterUs,(unsigned long long)maxReady,worst);
    check(last==arrivals.size()&&!report.omitted,"did not drain the stream");
    check(report.pairs==report.midpoints&&report.sources==report.midpoints+1,"incorrect pair ratio");
    check(arrivals.size()-changes<=maxReady+2,"sustained throughput");
    check(worst<120,"unbounded queue latency");
    if(!lostPerThousand&&!jitterUs)
        check(report.maxGap<=int64_t(std::ceil(double(hz)/(2*fps)))*tick+2,"irregular steady cadence");
}

static void economy(double fps,int64_t quantumNs){
    EcoCadence clock;
    const auto period=clock.interval(float(fps));
    int64_t left=-1,last=-1;
    int requests=0,images=0,real=0,skips=0;
    for(int i=0;i<18000;++i){
        const int64_t right=std::llround(i*1.e9/(fps*quantumNs))*quantumNs;
        if(clock.infer(right,period,false)){++requests;skips=0;}
        else check(++skips==1,"two consecutive stale depth inputs");
        auto plan=clock.plan(left,right,period,i>0);
        auto emit=[&](int64_t pts){
            check(last<0||std::abs(pts-last-period)<=1000000,"uneven 40 fps timeline");
            check(std::abs(pts-images*period)<=1000000,"rounded inputs drifted off the output timeline");
            last=pts;++images;
        };
        for(int n=0;n<plan.count;++n){
            const auto v=plan.between[n];
            check(v.pts>left&&v.pts<right&&v.phase>0&&v.phase<1,"in-between outside input interval");
            check(std::abs(v.phase-double(v.pts-left)/(right-left))<1e-6,"wrong flow phase");
            emit(v.pts);
        }
        if(plan.source){emit(right);++real;}
        left=right;
    }
    check(std::abs(double(left)/period-images)<1.01,"video cadence drift");
    check(std::abs(double(left)/(period*2)-requests)<1.01,"depth cadence drift");
    if(fps==30.)check(images==23999&&requests==12000&&real==6000,"30 to 20 / 40");
    auto jump=clock.plan(left,0,period,false);
    check(jump.source&&!jump.count&&clock.infer(0,period,false),"seek restarts both media clocks");
    check(clock.infer(33333333,period,true),"cut must force a new anchor");
    auto gap=clock.plan(0,200000000,period,true);
    check(gap.source&&!gap.count,"decoder gap must not generate a burst");
}

// Check the actual source/flow draw pattern against a quantized XR clock.
// 72 Hz must allow single-tick holds. At 90 Hz the same burst can be spread
// over two or three ticks, including when both stereo passes finish early.
static void economyDisplay(int hz){
    constexpr int64_t period=25000000;
    const int64_t tick=std::llround(1.e9/hz);
    EcoCadence grid;
    MotionPacer pacer;
    std::vector<int64_t> readyAt;
    int64_t left=-1;
    for(int i=0;i<5400;++i){
        const int64_t right=std::llround(i*1.e6/30.)*1000;
        const auto plan=grid.plan(left,right,period,i>0);
        for(int n=0;n<plan.count+int(plan.source);++n)
            readyAt.push_back(right+(n?18000000:6500000));
        left=right;
    }
    uint64_t ready=0,last=0;
    int previous=0,singles=0;
    for(int i=0;i<hz*181;++i){
        const int64_t when=std::llround(i*1.e9/hz);
        while(ready<readyAt.size()&&readyAt[ready]<=when)++ready;
        const auto id=pacer.select(last,ready,when,period,tick,10,true);
        if(id==last)continue;
        check(id==last+1&&id<=ready,"economy dropped a grid sample");
        if(id==1)pacer.selected(MovieFrame::Unpaired);
        if(id>8){
            const int ticks=i-previous;
            if(ticks==1)++singles;
            check(ticks>=hz/40&&ticks<=(hz+39)/40,"unexpected economy XR interval");
        }
        last=id;
        previous=i;
    }
    check(last==readyAt.size(),"economy output failed to drain");
    check(hz==72?std::abs(singles-int(last/5))<4:singles==0,"incorrect fraction of single-tick holds");
}

int main(){
    for(float fps:{23.976f,24.f,25.f,29.97f,30.f}){
        const auto ordered=motionTiming(fps,true,true,false);
        const auto vlc=motionTiming(fps,false,true,false);
        check(ordered&&ordered.leadUs==20000+std::lround(1.e6/fps)&&!ordered.delayMs,"ordered lead");
        check(vlc&&!vlc.leadUs&&vlc.delayMs==std::lround(1000./fps),"VLC delay");
        check(!motionTiming(fps,false,true,true)&&!motionTiming(fps,false,false,false),"unpaced VLC");
        check(motionTiming(fps,true,true,true).leadUs==ordered.leadUs,"ordered economy");
    }
    for(float fps:{0.f,20.f,50.f,59.94f,60.f,NAN})
        check(!motionTiming(fps,true,true,false)&&!motionTiming(fps,false,true,false),"unsupported clock");
    {
        FilmPicture picture{42,7};
        MotionDelivery cadence;
        check(cadence.record(42,7,1,MovieFrame::Direct,1),"first displayed frame");
        for(int tick=2;tick<200;++tick){
            picture.retain(7);
            check(picture.id==42,"seek exposed the background");
            check(!cadence.record(0,0,0,MovieFrame::Direct,tick),"held image counted as new");
        }
        check(cadence.record(43,8,2,MovieFrame::Direct,200),"first picture after decoder restart");
        picture={43,7};
        picture.retain(9);
        check(!picture.id,"previous film visible during a switch");
        picture={44,9};
        picture.retain(0);
        picture.retain(9);
        check(!picture.id,"stale film restored after leaving playback");
    }
    // Both microsecond and millisecond containers must stay on the same grid.
    for(double fps:{23.,24000./1001,24.,25.,30000./1001,30.,30.1})
        for(int quantumNs:{1000,1000000})economy(fps,quantumNs);
    for(int hz:{72,80,90,120})economyDisplay(hz);
    check(EcoCadence::eligible(30,false,true,false)&&!EcoCadence::eligible(60,false,true,false)&&
          !EcoCadence::eligible(30,true,true,false)&&!EcoCadence::eligible(30,false,false,false)&&
          !EcoCadence::eligible(30,false,true,true),"unsupported economy input");
    for(int hz:{72,90,120}){
        simulate(30,hz,0,0,true,true);
        simulate(30,hz,60,4000,true,true);
    }
    uint64_t consumed=5;
    for(uint64_t expected=6;expected<=8;++expected){
        consumed=nextSurfaceSignal(consumed,8,true);
        check(consumed==expected,"ordered surface lost a pending image");
    }
    check(nextSurfaceSignal(consumed,8,true)==8,"ordered surface overrun");
    check(nextSurfaceSignal(5,8,false)==8,"latest-image surface must coalesce");
    check(nextSurfaceSignal(8,0,true)==0,"surface recreation");
    check(sourcePassOffsetNs(33333333,false,false)==16666666,"30 fps pass timing");
    check(sourcePassOffsetNs(41666666,false,false)==20833333,"24 fps pass timing");
    check(!sourcePassOffsetNs(33333333,true,false)&&!sourcePassOffsetNs(33333333,false,true),
          "do not defer live video or depth previews");
    check(!sourcePassOffsetNs(16666667,false,false)&&!sourcePassOffsetNs(66666666,false,false),
          "do not defer high frame rates or discontinuities");
    using Step=MotionStep;
    for(float phase:{.125f,.25f,.5f,.75f,.875f}){
        const StereoSample a{.14f,.9f},b{.24f,1.1f};
        const auto blend=sampleStereo(Step::Blend,phase,a,b);
        const auto reverse=sampleStereo(Step::Blend,1.f-phase,b,a);
        check(std::abs(blend.conv-(.14f+.1f*phase))<1.e-6f &&
              std::abs(blend.scale-(.9f+.2f*phase))<1.e-6f,"stereo tracks RGB phase");
        check(std::abs(blend.conv-reverse.conv)<1.e-6f && std::abs(blend.scale-reverse.scale)<1.e-6f,"symmetric pair");
        const auto predict=sampleStereo(Step::Predict,phase,a,b);
        check(predict.scale==a.scale && predict.conv==a.conv,"no cross-cut convergence");
        const auto in=sampleStereo(Step::FadeIn,phase,a,b),out=sampleStereo(Step::FadeOut,phase,a,b);
        check(in.conv==b.conv && in.scale==b.scale*phase && out.conv==a.conv && out.scale==a.scale*(1-phase),
              "fade owns its visible plane");
        check(!sampleStereo(Step::Flat,phase,a,b).scale,"no depth during flat transition");
    }
    check(motionStep(true,false,false,false,true,true,true)==Step::Blend,"ordinary midpoint");
    check(motionStep(true,true,false,false,false,false,false)==Step::Flat,"initial motion before depth");
    check(motionStep(true,true,false,false,false,true,false)==Step::FadeIn,"first depth");
    check(motionStep(true,true,false,false,true,false,false)==Step::FadeOut,"lost depth");
    check(motionStep(true,true,false,false,true,true,true)==Step::Predict,"depth reset before cut detector");
    check(motionStep(true,true,true,false,true,false,true)==Step::Predict,"outgoing shot only");
    check(motionStep(true,true,true,false,true,false,false)==Step::None,"no trusted previous flow");
    check(motionStep(true,true,true,false,false,true,true)==Step::None,"no outgoing depth");
    check(motionStep(false,true,true,false,true,true,true)==Step::None,"seek or nonadjacent pair");
    check(motionStep(true,true,true,true,true,true,true)==Step::None,"inspection never predicts");
    for(double fps:{23.976,24.,25.,29.97,30.}){
        for(int hz:{72,90,120}){
            for(bool split:{false,true}){
                simulate(fps,hz,0,0,split);
                simulate(fps,hz,60,4000,split);
            }
        }
    }
    MotionPacer clock;
    constexpr int64_t t=1000000000LL,p=16666667,tick=13888889;
    check(clock.select(0,1,t,p,tick,10)==1,"initial frame");
    check(clock.select(1,2,t+1000000,p,tick,10)==1,"too early");
    check(clock.select(1,3,t+3*tick,p,tick,10)==2,"missed tick discarded midpoint");
    check(clock.select(2,4,t+4*tick,p,tick,10)==3,"lost phase on missed tick");
    check(clock.select(3,3,t+9*p,p,tick,10)==3,"duplicate while starved");
    check(clock.select(3,5,t+10*p,p,tick,10)==4,"restart after starvation");
    check(clock.select(4,6,t+2*p,p,tick,10)==5,"time discontinuity");
    check(clock.select(5,14,t+3*p,p,tick,10)==6,"one full tick skipped pending video");
    check(clock.select(6,15,t+4*p,p,tick,10)==7,"short stall skipped pending video");
    const auto next=clock.select(7,16,t+5*p,p,tick,10);
    check(next>8&&next<=16&&(next-8)%2==0,"persistent saturation must shed pairs");
    clock.reset();
    check(clock.select(14,16,t,0,tick,10)==15,"no measured source cadence yet");
    // A three-image burst used to bring a 40 Hz frame forward to the very
    // next 90 Hz refresh. Do not apply the minimum hold to 72 Hz.
    constexpr int64_t grid=25000000,refresh90=11111111;
    for(auto display:{tick,refresh90}){
        clock.reset();
        check(clock.select(0,1,t,grid,display,10,true)==1,"first economy frame");
        auto burst=clock.select(1,4,t+display,grid,display,10,true);
        check(burst==(display==tick?2u:1u),"respect the display-specific minimum hold");
        if(burst==1)
            check(clock.select(1,4,t+2*display,grid,display,10,true)==2,"release an early burst on tick two");
    }

    struct Slot {uint64_t id;int stream,epoch;};
    const std::array<Slot,5> slots{{{14,1,2},{13,1,1},{12,1,2},{15,1,2},{17,2,2}}};
    check(movieSlot(slots,12,1,2)==2,"protected reader displaced the nominal slot");
    check(movieSlot(slots,13,1,2)==0,"stale epoch leaked into seek");
    check(movieSlot(slots,16,1,2)<0,"other stream");
    check(movieSlot(slots,0,1,2)<0,"absent frame");

    MotionDelivery d;
    check(d.record(9,1,1,MovieFrame::Midpoint,t),"first midpoint");
    check(!d.record(9,1,1,MovieFrame::Midpoint,t+tick),"duplicate tick counted");
    check(!d.record(8,1,1,MovieFrame::Source,t+tick),"older texture counted again");
    d.nextWindow();
    d.record(10,1,1,MovieFrame::Source,t+2*tick);
    check(d.pairs==1&&d.sources==1&&d.midpoints==0,"pair split over log boundary");
    d.record(12,1,1,MovieFrame::Source,t+3*tick);
    d.record(13,1,1,MovieFrame::Cut,t+4*tick);
    d.record(14,1,1,MovieFrame::Unpaired,t+5*tick);
    check(d.omitted==1&&d.pairs==1&&d.cuts==1&&d.unpaired==1,"skipped frames and cuts");
    d.record(30,1,2,MovieFrame::Source,t+30*tick);
    check(d.omitted==1&&d.maxGap==2*tick,"seek counted as a drop");
    d.record(31,1,2,MovieFrame::Direct,t+31*tick);
    check(d.sources==5&&d.pairs==1,"direct redraw counted as interpolated video");
    d.nextWindow();
    d.record(32,1,2,MovieFrame::Predicted,t+32*tick);
    d.record(33,1,2,MovieFrame::Source,t+33*tick);
    check(d.pairs==1&&d.midpoints==0&&d.predicted==1&&d.sources==1,
          "one-sided prediction reported as a two-sided interpolation");
    MotionDelivery timing;
    auto at=[&](int id,int i){
        timing.record(id,1,1,id%2?MovieFrame::Source:MovieFrame::Midpoint,t+i*tick,tick);
    };
    at(1,0);at(2,1);at(2,2);at(3,3);
    check(timing.oneTick==1&&timing.twoTicks==1&&!timing.threePlus,"expected one/two tick cadence");
    at(3,5); // An XR tick was missed before the reporting boundary.
    timing.nextWindow();
    at(4,6);at(4,7);at(4,8);at(5,9);
    check(!timing.oneTick&&!timing.twoTicks&&timing.threePlus==2&&timing.withXrGap==1,
          "distinguish a missed XR tick from a held video image");
    timing.record(7,1,2,MovieFrame::Source,t+20*tick,tick);
    check(timing.threePlus==2&&timing.withXrGap==1,"exclude seek from interval histogram");
    std::puts("MotionPacerTest OK");
}
