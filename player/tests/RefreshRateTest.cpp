#define PILI_REFRESH_POLICY_ONLY
#include "refresh.h"

#include <cstdio>
#include <cstdlib>
#include <limits>

static int checks=0;

static void expectNear(float actual,float expected,const char* what){
    ++checks;
    if(std::abs(actual-expected)>0.01f){
        std::fprintf(stderr,"FAIL %s: got %.3f expected %.3f\n",what,actual,expected);
        std::exit(1);
    }
}

static void expectTrue(bool cond,const char* what){
    ++checks;
    if(!cond){
        std::fprintf(stderr,"FAIL %s\n",what);
        std::exit(1);
    }
}

int main(){
    const std::vector<float> pico{72.f,90.f};
    const std::vector<float> ext{72.f,75.f,90.f,100.f,120.f};
    const std::vector<float> ext96{72.f,75.f,90.f,96.f,100.f,120.f};
    const float nan=std::numeric_limits<float>::quiet_NaN();

    expectNear(Refresh::filmRate(0.f,41708333,23.98f),24.f,"unknown rate NTSC film");
    expectNear(Refresh::filmRate(0.f,41666667,24.2f),24.f,"unknown rate 24");
    expectNear(Refresh::filmRate(0.f,40000000,24.1f),0.f,"25 fps is not film");
    expectNear(Refresh::filmRate(0.f,41666667,12.f),0.f,"decoder stalled");
    expectNear(Refresh::filmRate(0.f,0,24.f),0.f,"no timestamps");
    expectNear(Refresh::filmRate(0.f,41666667,nan),0.f,"bad measured rate");
    expectNear(Refresh::filmRate(30.f,41666667,24.f),30.f,"respect declared rate");
    const auto film=Refresh::filmRate(0.f,41708333,23.99f);
    expectNear(Refresh::selectTargetRate(film,true,false,pico),72.f,"three refreshes per frame");
    expectNear(Refresh::selectTargetRate(film,true,false,pico,90),90.f,"respect display setting");

    expectNear(Refresh::selectTargetRate(24.f,true,false,{}),0.f,"empty supported");
    expectNear(Refresh::selectTargetRate(60.f,false,false,{}),0.f,"empty supported ui");

    expectNear(Refresh::selectTargetRate(23.976f,true,false,pico),72.f,"pico 23.976");
    expectNear(Refresh::selectTargetRate(24.f,true,false,pico),72.f,"pico 24");
    expectNear(Refresh::selectTargetRate(24.f,true,true,pico),72.f,"pico 24 interpolated");
    expectNear(Refresh::selectTargetRate(25.f,true,false,pico),90.f,"pico 25");
    expectNear(Refresh::selectTargetRate(29.97f,true,false,pico),90.f,"pico 29.97");
    expectNear(Refresh::selectTargetRate(30.f,true,false,pico),90.f,"pico 30");
    expectNear(Refresh::selectTargetRate(60.f,true,false,pico),90.f,"pico 60");
    expectNear(Refresh::selectTargetRate(24.f,false,false,pico),90.f,"pico browse");
    expectNear(Refresh::selectTargetRate(0.f,true,false,pico),90.f,"pico fps 0");
    expectNear(Refresh::selectTargetRate(nan,true,false,pico),90.f,"pico fps NaN");
    expectNear(Refresh::selectTargetRate(-1.f,true,false,pico),90.f,"pico fps -1");

    expectNear(Refresh::selectTargetRate(24.f,true,false,ext),72.f,"ext 24");
    expectNear(Refresh::selectTargetRate(25.f,true,false,ext),100.f,"ext 25");
    expectNear(Refresh::selectTargetRate(50.f,true,false,ext),100.f,"ext 50");
    expectNear(Refresh::selectTargetRate(30.f,true,false,ext),90.f,"ext 30");
    expectNear(Refresh::selectTargetRate(60.f,true,false,ext),120.f,"ext 60");
    expectNear(Refresh::selectTargetRate(48.f,true,false,ext),72.f,"ext 48 without 96");
    expectNear(Refresh::selectTargetRate(48.f,true,false,ext96),96.f,"ext 48 with 96");
    expectNear(Refresh::selectTargetRate(24.f,true,true,ext96),96.f,"ext 24 interpolated with 96");

    // Fallbacks and general cadence scoring.
    expectNear(Refresh::selectTargetRate(25.f,true,false,{75.f,90.f}),75.f,"PAL 75 fallback");
    expectNear(Refresh::selectTargetRate(50.f,true,false,pico),90.f,"50 on pico");
    expectNear(Refresh::selectTargetRate(30.f,true,false,{72.f,120.f}),120.f,"30 highest >=72 fallback");
    expectNear(Refresh::selectTargetRate(60.f,false,false,{72.f,75.f,120.f}),120.f,"browse without 90 picks max");
    expectNear(Refresh::selectTargetRate(40.f,true,false,{72.f,90.f,120.f}),120.f,"40fps exact 3x");
    expectNear(Refresh::selectTargetRate(40.f,true,false,pico),90.f,"40 fps without single-tick holds");
    expectNear(Refresh::selectTargetRate(39.96f,true,false,{72.f,80.f,90.f,120.f}),80.f,"economy exact 2x");
    expectNear(Refresh::selectTargetRate(40.f,true,false,{72.f}),72.f,"economy respects reported modes");
    expectNear(Refresh::selectTargetRate(40.f,true,false,pico,72),72.f,"manual economy playback at 72");
    expectNear(Refresh::selectTargetRate(30.f,true,true,pico,72),72.f,"manual 2x playback at 72");
    expectNear(Refresh::selectTargetRate(24.f,true,false,pico,90),90.f,"manual film playback at 90");
    expectNear(Refresh::selectTargetRate(40.f,true,false,{90.f},72),90.f,"unsupported preference");
    expectNear(Refresh::selectTargetRate(30.f,false,true,pico,72),90.f,"auto in menus");
    expectNear(Refresh::selectTargetRate(40.f,true,false,pico,60),90.f,"unsupported rate setting");
    expectNear(Refresh::selectTargetRate(32.f,true,false,{72.f,90.f,120.f}),90.f,"32fps lowest cadence error");

    // Debounce / hysteresis state machine driven with synthetic timestamps.
    Refresh r;
    r.supported=pico;
    const Clock::time_point t0{};

    expectTrue(r.updateTarget(24.f,true,false,t0),"initial selection switches immediately");
    expectNear(r.preferred,72.f,"initial preferred 72");
    expectTrue(r.pending&&r.attempts==0,"initial selection marks pending and resets attempts");

    // Simulate an acknowledged 72 Hz switch.
    r.pending=false;r.attempts=1;r.actual=72.f;

    // Alternate 24 fps and 30 fps faster than 1200 ms for ~5 s: never switches.
    for(int i=1;i<=25;++i){
        const auto now=t0+std::chrono::milliseconds(i*200);
        const float fps=(i%2==1)?30.f:24.f;
        expectTrue(!r.updateTarget(fps,true,false,now),"oscillation does not switch");
    }
    expectNear(r.preferred,72.f,"oscillation keeps 72 Hz");
    expectTrue(!r.pending&&r.attempts==1,"oscillation does not request or reset attempts");
    r.updateTarget(24.f,true,false,t0+std::chrono::milliseconds(5900));

    // Now hold 30 fps steadily: must not switch before 1200 ms, switches once at 1200 ms.
    const auto t1=t0+std::chrono::milliseconds(6000);
    expectTrue(!r.updateTarget(30.f,true,false,t1),"steady start still debounced");
    expectTrue(!r.updateTarget(30.f,true,false,t1+std::chrono::milliseconds(1199)),"1199 ms still debounced");
    expectNear(r.preferred,72.f,"1199 ms preferred unchanged");
    expectTrue(r.updateTarget(30.f,true,false,t1+std::chrono::milliseconds(1200)),"1200 ms switches");
    expectNear(r.preferred,90.f,"switched preferred 90");
    expectTrue(r.pending&&r.attempts==0,"switch resets attempts and sets pending");

    // Simulate request + ack; further ticks at 30 fps must not re-request or reset attempts.
    r.attempts=1;r.pending=false;r.actual=90.f;
    for(int i=1;i<=10;++i){
        expectTrue(!r.updateTarget(30.f,true,false,t1+std::chrono::milliseconds(1200+i*500)),"post-ack steady no change");
    }
    expectNear(r.preferred,90.f,"post-ack preferred stays 90");
    expectTrue(!r.pending&&r.attempts==1,"post-ack no new pending or attempts reset");

    // Resume resets preferred to 0, allowing immediate first selection.
    r.preferred=0;r.candidate=0;
    expectTrue(r.updateTarget(24.f,true,false,t1+std::chrono::milliseconds(8000)),"post-resume immediate selection");
    expectNear(r.preferred,72.f,"post-resume preferred 72");

    Refresh manual;
    manual.supported=pico;
    expectTrue(manual.updateTarget(30.f,true,true,t0,72),"manual 2x at startup");
    expectNear(manual.preferred,72.f,"honor measured playback mode");
    expectTrue(!manual.updateTarget(30.f,false,true,t0+std::chrono::seconds(1),72),"debounce pause");
    expectTrue(!manual.updateTarget(40.f,true,false,t0+std::chrono::seconds(2),72),"cancel brief pause");
    expectNear(manual.preferred,72.f,"keep mode across 2x to economy");
    expectTrue(!manual.updateTarget(40.f,false,false,t0+std::chrono::seconds(3),72),"enter browser");
    expectTrue(manual.updateTarget(40.f,false,false,t0+std::chrono::seconds(5),72),"restore UI rate");
    expectNear(manual.preferred,90.f,"manual playback cannot override UI");
    expectTrue(!manual.updateTarget(40.f,true,false,t0+std::chrono::seconds(7),72),"debounce resume");
    expectTrue(manual.updateTarget(40.f,true,false,t0+std::chrono::seconds(9),72),"restore explicit rate");
    expectNear(manual.preferred,72.f,"resume at 72 Hz");

    std::printf("RefreshRateTest OK (%d checks)\n",checks);
    return 0;
}
