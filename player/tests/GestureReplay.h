#pragma once
#include <chrono>
using Clock=std::chrono::steady_clock;
inline double millis(Clock::time_point start){
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
#define LOGI(...) ((void)0)
#define PILI_TEST 0
#include "../native/gestures.h"
#undef PILI_TEST
#undef LOGI

// Same input state machine as on the headset, with two synthetic poses and a
// recording host in place of the Android callback. No app or simulator required.
struct Replay {
    struct Hand {
        XrPosef pose{};
        bool valid=false,press=false,held=false,squeeze=false,squeezeStart=false;
        XrVector2f move{};
    } hand[2];
    int direction=0;
    std::vector<int> actions;
    void pointer(int,int id,int,int){actions.push_back(id);}
    void send(int id){actions.push_back(id);}
    XrPosef origin{{0,0,0,1},{0,0,0}};
    Screen screen;
    Gestures g;
    std::vector<Target> hit{{10120,50,130,635,478}};
    void frame(int k){
        g.tick=Clock::now()-std::chrono::milliseconds(15);
        g.sent=Clock::now()-std::chrono::milliseconds(65);
        g.update(*this,origin,screen,k,hit);
        for(auto& h:hand)h.press=h.squeezeStart=false;
    }
    void aim(int i,int kind,float x,float y,bool film=false){
        auto plane=film?g.film.pose(origin):g.planeFor(origin,kind,screen);
        float w=film?g.film.width:g.width(kind);
        float rows=film?float(PH):float(panelRows(kind));
        auto& h=hand[i];h.valid=true;
        XrVector3f start{i?.22f:-.22f,-.17f,-.35f};
        auto p=add(plane.position,{(x-768.f)*w/1536.f,(rows*.5f-y)*w/1536.f,0});
        auto d=add(p,mul(start,-1));
        d=mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z));
        float norm=std::sqrt(2.f-2.f*d.z);
        h.pose={{d.y/norm,-d.x/norm,0,(1.f-d.z)/norm},start};
    }
    void only(int id){
        assert(actions.size()==1&&actions.front()==id);
        actions.clear();
    }
};
static void replay(){
    for(int i:{0,1}){
        Replay r;
        auto& h=r.hand[i];
        auto press=[&](int kind){h.held=h.press=true;r.frame(kind);};
        auto release=[&](int kind){h.held=h.squeeze=false;r.frame(kind);};
        r.aim(i,BROWSE,331,334);
        press(BROWSE);assert(r.actions.empty());release(BROWSE);r.only(10120);
        press(BROWSE);r.aim(i,BROWSE,331,224);r.frame(BROWSE);release(BROWSE);r.only(190);
        press(BROWSE);r.hit[0].id++;release(BROWSE);assert(r.actions.empty());
        press(BROWSE);h.valid=false;release(BROWSE);assert(r.actions.empty());
        r.aim(i,BROWSE,331,334);
        h.move={0,-.8f};r.frame(BROWSE);r.only(190);
        float z=r.g.window.distance;
        h.move={};h.squeeze=h.squeezeStart=true;r.frame(BROWSE);
        h.move={0,1};r.frame(BROWSE);
        assert(r.g.window.distance>z);h.move={};release(BROWSE);r.only(191);
        // Keep this point on the bottom transport strip instead of relying on
        // an absolute pixel from an older browse canvas.
        r.aim(i,BROWSE,768,panelRows(BROWSE)-175);
        press(BROWSE);h.pose.position.z+=.17f;r.frame(BROWSE);
        assert(r.g.window.distance<z);release(BROWSE);r.only(191);
        for(int k:{BROWSE,BAR}){
            const bool movie=k==BAR;
            auto& w=movie?r.g.film:r.g.window;
            const float width=w.width;
            r.aim(i,k,1515,movie?float(PH-32):float(panelRows(BROWSE)-32),movie);
            press(k);
            assert(r.g.grab==i&&r.g.move.sx==1&&r.g.move.sy==-1);
            h.pose.position.x+=.2f;r.frame(k);
            assert(w.width>width);
            release(k);r.only(movie?192:191);
        }
        r.hit={{5,709,226,827,344},{100,261,352,1275,420}};
        r.aim(i,BAR,113,103);
        press(BAR);release(BAR);r.only(TOOLBAR);
        press(HIDDEN);release(HIDDEN);r.only(TOOLBAR);
        r.aim(i,TOOLS,1284,610);
        press(TOOLS);release(TOOLS);r.only(TOOLBAR);
        r.aim(i,BAR,768,285);
        press(BAR);release(BAR);r.only(OK);
        r.aim(i,BAR,768,383);press(BAR);r.only(SEEK_BAR);
        release(BAR);r.only(SEEK_BAR);
        r.aim(i,BAR,768,489);
        press(BAR);h.pose.position.z-=.15f;r.frame(BAR);release(BAR);r.only(192);
        assert(r.g.film.distance>3.1f);
    }
    std::cout<<"PASS two-hand replay: drag without opening, stale target, lost tracking, scroll, distance, resize, blank hit, HUD toggle, playback, seek\n";
}


