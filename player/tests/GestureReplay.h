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
    int direction=0,frameMs=15;
    std::vector<int> actions,payloads,phases;
    void pointer(int,int id,int x,int phase){actions.push_back(id);payloads.push_back(x);phases.push_back(phase);}
    void send(int id){actions.push_back(id);payloads.push_back(0);}
    XrPosef origin{{0,0,0,1},{0,0,0}};
    Screen screen;
    Gestures g;
    std::vector<Target> hit{{10120,50,130,635,478}};
    void frame(int k){
        g.tick=Clock::now()-std::chrono::milliseconds(frameMs);
        g.sent=Clock::now()-std::chrono::milliseconds(65);
        g.update(*this,origin,screen,k,hit);
        for(auto& h:hand)h.press=h.squeezeStart=false;
    }
    void multiFrame(int k,const std::vector<Target>& dock,const std::vector<Target>& pl,bool plOpen,bool dockOpen,
                    const std::vector<Target>& set={},bool setOpen=false){
        g.tick=Clock::now()-std::chrono::milliseconds(frameMs);
        g.sent=Clock::now()-std::chrono::milliseconds(65);
        g.update(*this,origin,screen,k,dock,-1,-1,0,pl,plOpen,dockOpen,set,setOpen);
        for(auto& h:hand)h.press=h.squeezeStart=false;
    }
    void aimOn(int i,const XrPosef& plane,float logicalW,float logicalH,float physW,float x,float y){
        const float scale=logicalW/physW;
        auto& h=hand[i];h.valid=true;
        XrVector3f start{i?.22f:-.22f,-.17f,-.35f};
        auto p=add(plane.position,rotate(plane.orientation,{(x-logicalW*.5f)/scale,(logicalH*.5f-y)/scale,0.f}));
        auto d=add(p,mul(start,-1));
        d=mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z));
        float norm=std::sqrt(2.f-2.f*d.z);
        h.pose={{d.y/norm,-d.x/norm,0,(1.f-d.z)/norm},start};
    }
    void aim(int i,int kind,float x,float y,bool film=false){
        auto plane=film?g.film.pose(origin):g.planeFor(origin,kind,screen);
        float w=film?g.film.width:g.width(kind);
        float rows=film?float(videoHeight(PW)):float(panelRows(kind));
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
        actions.clear();payloads.clear();
    }
};
static void multiWindowReplay(){
    const XrPosef origin{{0,0,0,1},{0,0,0}};
    const WindowPlacement film{0,0,3.1f,5.2f};
    float plW=0,plH=0;
    playlistDimensions(film.width,plW,plH);
    assert(plH==film.width*(9.f/16.f));
    assert(std::abs(plW/plH-float(PLAYLIST_W)/float(PLAYLIST_H))<1e-6f);
    auto pp=playlistPose(origin,film);
    assert(std::abs(pp.position.y-film.y)<1e-5f);
    assert(std::abs((origin.position.z-pp.position.z)-film.distance)<1e-5f);
    auto dp=dockPose(origin,film);
    const float filmH=film.width*(9.f/16.f);
    assert(std::abs(dp.position.y-(film.y-.5f*filmH-.14f*filmH))<1e-5f);
    assert(std::abs((origin.position.z-dp.position.z)-(film.distance-.06f))<1e-5f);
    auto sp=settingsPose(origin,film);
    assert(std::abs((origin.position.z-sp.position.z)-film.distance)<1e-5f);
    assert(std::abs(sp.position.y-film.y)<1e-5f);
    const float localPlX=pp.position.x-origin.position.x;
    const float localSetX=sp.position.x-origin.position.x;
    assert(std::abs(localPlX+localSetX-2.f*film.x)<1e-4f);
    assert(std::abs(dp.position.x-(origin.position.x+film.x))<1e-5f);
    assert(BROWSE_ROWS==1344);
    assert(!windowSpec(BROWSE_HOME).filmVisible&&!windowSpec(BROWSE).filmVisible&&!windowSpec(LIST).filmVisible);
    const WindowSpec ws=windowSpec(THEATER_DUAL);
    assert(ws.hasPlaylist&&ws.filmVisible&&ws.dockBelowFilm&&ws.hasSettings&&ws.logicalW==PW&&ws.logicalH==PH);
    assert(windowSpec(THEATER_SINGLE).hasSettings&&!windowSpec(THEATER_SINGLE).hasPlaylist);

    Replay r;
    r.g.film=film;
    r.frameMs=11; // ~90 Hz input cadence
    const std::vector<Target> dockTargets{{201,80,80,520,560}};
    const std::vector<Target> plTargets{{301,30,40,390,200}};
    auto plPlane=playlistPose(origin,film),dPlane=dockPose(origin,film),fPlane=film.pose(origin);
    auto& h=r.hand[0];
    // Left playlist ray hit and click without scrolling.
    r.aimOn(0,plPlane,PLAYLIST_W,PLAYLIST_H,plW,210,120);
    r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(r.g.overPlaylist&&r.g.playlistHover.id==301&&r.actions.empty());
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    h.held=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    r.only(301);h.press=false;
    // Independent bottom dock target hit.
    r.aimOn(0,dPlane,PW,PH,film.width,300,320);
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    r.only(201);
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(r.actions.empty());
    // Right film click toggles the dock via TOOLBAR.
    r.aimOn(0,fPlane,PW,float(videoHeight(PW)),film.width,768,200);
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    r.only(TOOLBAR);
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);

    // Playlist drag scrolling emits 193 and continues with 90 Hz inertia on release.
    r.aimOn(0,plPlane,PLAYLIST_W,PLAYLIST_H,plW,210,600);
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(r.actions.empty());
    r.aimOn(0,plPlane,PLAYLIST_W,PLAYLIST_H,plW,210,430);
    r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(!r.actions.empty()&&r.actions[0]==PLAYLIST_SCROLL_EVENT);
    assert(r.g.scrolling&&r.g.scrollVel>120.f);
    r.only(PLAYLIST_SCROLL_EVENT);
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(r.g.inertiaActive&&r.actions.empty());
    r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(r.actions.size()==1&&r.actions[0]==PLAYLIST_SCROLL_EVENT&&r.payloads[0]>0);
    const int earlyDelta=std::abs(r.payloads[0]);
    r.actions.clear();r.payloads.clear();
    for(int f=0;f<10;f++)r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(!r.actions.empty()&&r.actions.back()==PLAYLIST_SCROLL_EVENT);
    const int lateDelta=std::abs(r.payloads.back());
    assert(lateDelta<earlyDelta);
    r.actions.clear();r.payloads.clear();
    // New trigger press stops inertia immediately.
    r.aimOn(0,plPlane,PLAYLIST_W,PLAYLIST_H,plW,210,600);
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(!r.g.inertiaActive&&r.g.scrollVel==0.f);
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    assert(!r.g.inertiaActive);
    r.actions.clear();r.payloads.clear();
    // Stick scroll on playlist also emits 193.
    r.aimOn(0,plPlane,PLAYLIST_W,PLAYLIST_H,plW,210,600);
    h.move={0,-.8f};r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
    r.only(PLAYLIST_SCROLL_EVENT);h.move={};

    // Browse inertia decays to a stop and stops instantly on a new press.
    Replay b;
    b.frameMs=11;
    auto& bh=b.hand[1];
    auto pressBrowse=[&](){bh.held=bh.press=true;b.frame(BROWSE);};
    auto releaseBrowse=[&](){bh.held=bh.press=false;b.frame(BROWSE);};
    b.aim(1,BROWSE,331,334);
    pressBrowse();
    b.aim(1,BROWSE,331,200);b.frame(BROWSE);
    b.only(190);b.payloads.clear();
    releaseBrowse();
    assert(b.g.inertiaActive&&b.actions.empty());
    std::vector<int> speeds;
    for(int f=0;f<90;f++){
        b.frame(BROWSE);
        for(size_t j=0;j<b.payloads.size();j++)if(b.actions[j]==190&&b.payloads[j]!=0)speeds.push_back(std::abs(b.payloads[j]));
        b.actions.clear();b.payloads.clear();
    }
    assert(!b.g.inertiaActive&&speeds.size()>5&&speeds.front()>speeds.back());
    b.aim(1,BROWSE,331,334);
    pressBrowse();
    b.aim(1,BROWSE,331,190);b.frame(BROWSE);
    releaseBrowse();
    assert(b.g.inertiaActive);
    pressBrowse();
    assert(!b.g.inertiaActive&&b.g.scrollVel==0.f);
    releaseBrowse();b.actions.clear();b.payloads.clear();

    // Dock SEEK_BAR drag emits continuous seek updates and terminates on release.
    const std::vector<Target> dockWithSeek{{201,80,80,520,560},{SEEK_BAR,1050,290,1422,342}};
    r.aimOn(0,dPlane,PW,PH,film.width,1100,316);
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockWithSeek,plTargets,true,true);
    r.only(SEEK_BAR);
    r.g.lastDrag=Clock::now()-std::chrono::milliseconds(80);
    r.aimOn(0,dPlane,PW,PH,film.width,1280,316);
    r.multiFrame(THEATER_DUAL,dockWithSeek,plTargets,true,true);
    assert(r.actions.size()==1&&r.actions[0]==SEEK_BAR&&r.payloads[0]>1200);
    r.actions.clear();r.payloads.clear();
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockWithSeek,plTargets,true,true);
    r.only(SEEK_BAR);

    // Right quick-settings quad: ray projection, hover and click in THEATER_DUAL
    // (with left playlist visible) and THEATER_SINGLE (left playlist hidden).
    const std::vector<Target> setTargets{{401,30,40,390,200},{402,30,260,390,420}};
    auto setPlane=settingsPose(origin,film);
    r.aimOn(0,setPlane,SETTINGS_W,SETTINGS_H,plW,210,120);
    r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true,setTargets,true);
    assert(r.g.overSettings&&r.g.settingsHover.id==401&&r.g.settingsRays[0].inside&&r.actions.empty());
    h.press=h.held=true;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true,setTargets,true);
    r.only(401);
    h.held=h.press=false;r.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true,setTargets,true);
    assert(r.actions.empty());
    r.aimOn(0,setPlane,SETTINGS_W,SETTINGS_H,plW,210,340);
    h.press=h.held=true;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,true);
    assert(r.g.overSettings&&r.g.settingsHover.id==402);
    r.only(402);
    h.held=h.press=false;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,true);
    assert(r.actions.empty()&&!r.g.overPlaylist);
    // Click on non-target area of settings quad does not leak to film/dock TOOLBAR.
    r.aimOn(0,setPlane,SETTINGS_W,SETTINGS_H,plW,210,700);
    h.press=h.held=true;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,true);
    assert(r.actions.empty());
    h.held=h.press=false;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,true);
    // When right settings is closed, the same ray falls through to the film TOOLBAR toggle.
    r.aimOn(0,setPlane,SETTINGS_W,SETTINGS_H,plW,210,120);
    h.press=h.held=true;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,false);
    r.only(TOOLBAR);
    h.held=h.press=false;r.multiFrame(THEATER_SINGLE,dockTargets,plTargets,false,true,setTargets,false);
    std::cout<<"PASS multi-window routing: playlist/dock/settings/film rays, settings click in dual+single, dock seek drag, playlist scroll 193, 90Hz inertia decay/stop\n";
}
static void theaterAndBrowseReplay(){
    const XrPosef origin{{0,0,0,1},{0,0,0}};
    const WindowPlacement film{0,0,3.1f,5.2f};
    auto dPlane=dockPose(origin,film),fPlane=film.pose(origin),plPlane=playlistPose(origin,film);
    float pw=0,ph=0;playlistDimensions(film.width,pw,ph);
    const std::vector<Target> dockTargets{{201,80,280,520,360},{202,1050,280,1422,342}};
    const std::vector<Target> plTargets{{301,30,40,390,200}};

    // (a) A card click inside the old 198px bottom band is never hijacked by window drag.
    {
        Replay b;
        b.hit={{10120,50,130,635,478},{555,600,1200,936,1350}};
        auto& h=b.hand[0];
        b.aim(0,BROWSE,768,1280);
        h.press=h.held=true;b.frame(BROWSE);
        assert(b.g.grab==-1&&!b.g.overBar[0]);
        h.held=h.press=false;b.frame(BROWSE);
        b.only(555);
    }

    // (b) Transparent Dock top falls through to TOOLBAR; Dock pill captures its target.
    {
        Replay t;t.g.film=film;t.frameMs=11;
        auto& h=t.hand[0];
        t.aimOn(0,dPlane,PW,PH,film.width,768,80);
        h.press=h.held=true;t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        h.held=h.press=false;t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        t.only(TOOLBAR);
        t.aimOn(0,dPlane,PW,PH,film.width,300,320);
        h.press=h.held=true;t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        h.held=h.press=false;t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        t.only(201);

        // (c) Dock bottom grab handle moves the film (192), across kind transitions too.
        t.aimOn(0,dPlane,PW,PH,film.width,768,396);
        h.press=h.held=true;t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        assert(t.g.grab==0&&t.g.move.film&&!t.g.move.sx);
        const float fx0=t.g.film.x;
        h.pose.position.x+=.18f;
        t.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        assert(t.g.film.x>fx0+.05f);
        h.pose.position.x+=.08f;
        t.multiFrame(THEATER_SINGLE,dockTargets,{},false,true);
        assert(t.g.grab==0&&t.g.move.film);
        h.held=h.press=false;t.multiFrame(THEATER_SINGLE,dockTargets,{},false,true);
        assert(t.g.grab==-1);
        t.only(192);

        // 16:9 film corner resizes the film and keeps its opposite-corner geometry.
        t.g.film=film;
        auto cf=film.pose(origin);
        t.aimOn(0,cf,PW,float(videoHeight(PW)),film.width,1515,float(videoHeight(PW)-32));
        h.press=h.held=true;t.multiFrame(THEATER_SINGLE,dockTargets,{},false,true);
        assert(t.g.grab==0&&t.g.move.sx==1&&t.g.move.sy==-1);
        const float fw0=t.g.film.width,oppX0=t.g.film.x-.5f*fw0,oppY0=t.g.film.y+.5f*fw0*(9.f/16.f);
        h.pose.position.x+=.25f;h.pose.position.y-=.12f;
        t.multiFrame(THEATER_SINGLE,dockTargets,{},false,true);
        assert(t.g.film.width>fw0+.05f);
        assert(std::abs((t.g.film.x-.5f*t.g.film.width)-oppX0)<.02f);
        assert(std::abs((t.g.film.y+.5f*t.g.film.width*(9.f/16.f))-oppY0)<.02f);
        h.held=h.press=false;t.multiFrame(THEATER_SINGLE,dockTargets,{},false,true);
        t.only(192);

        // (d) Hover transfers owner from a blank film hand to a hand over Dock or Playlist.
        Replay d;d.g.film=film;d.frameMs=11;
        d.aimOn(0,fPlane,PW,float(videoHeight(PW)),film.width,768,200);
        d.aimOn(1,dPlane,PW,PH,film.width,300,320);
        d.g.owner=0;
        d.multiFrame(THEATER_DUAL,dockTargets,plTargets,false,true);
        assert(d.g.owner==1&&d.g.hover.id==201&&!d.g.overPlaylist);
        d.g.owner=0;
        d.aimOn(1,plPlane,PLAYLIST_W,PLAYLIST_H,pw,210,120);
        d.multiFrame(THEATER_DUAL,dockTargets,plTargets,true,true);
        assert(d.g.owner==1&&d.g.overPlaylist&&d.g.playlistHover.id==301);
    }

    // (e) Browse track drags keep the dragging hand as owner and run through drag path.
    for(int track:{SPACE_DEPTH_TRACK,EDGE_FADE_TRACK}){
        Replay b;
        b.hit={{SPACE_DEPTH_TRACK,200,300,1300,360},{EDGE_FADE_TRACK,200,400,1300,460}};
        auto& h=b.hand[0];
        const float y=track==SPACE_DEPTH_TRACK?330.f:430.f;
        b.g.owner=1;
        b.aim(0,BROWSE,768,y);
        h.press=h.held=true;b.frame(BROWSE);
        assert(b.g.drag==0&&b.g.owner==0&&b.g.dragTarget==track);
        b.only(track);
        b.aim(0,BROWSE,880,y);b.g.lastDrag=Clock::now()-std::chrono::milliseconds(80);
        b.frame(BROWSE);
        assert(b.g.owner==0&&b.g.drag==0);
        h.held=h.press=false;b.frame(BROWSE);
        assert(b.g.drag==-1&&!b.actions.empty()&&b.actions.back()==track);
    }

    // Calibration IPD slider drags emit phases 0, 1, 2 and keep the dragging hand as owner.
    for(int i:{0,1}){
        Replay r;
        r.hit={{IPD_TRACK,200,240,1300,300}};
        auto& h=r.hand[i];
        r.aim(i,CALIBRATION,600,270);
        h.press=h.held=true;r.frame(CALIBRATION);
        assert(r.g.drag==i&&r.g.owner==i&&r.g.dragTarget==IPD_TRACK);
        r.g.lastDrag=Clock::now()-std::chrono::milliseconds(80);
        r.aim(i,CALIBRATION,900,270);r.frame(CALIBRATION);
        assert(r.g.drag==i&&r.g.owner==i);
        h.held=h.press=false;r.frame(CALIBRATION);
        assert(r.g.drag==-1);
        std::vector<int> ipdPhases;
        for(size_t j=0;j<r.actions.size();j++)if(r.actions[j]==IPD_TRACK)ipdPhases.push_back(r.phases[j]);
        assert(ipdPhases==std::vector<int>({0,1,2}));
    }
    std::cout<<"PASS theater/browse gestures: card outside grab bar, dock fallthrough/pill, dock handle move, 16:9 corner resize, hover owner transfer, track drag owner\n";
}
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
        r.aim(i,BROWSE,768,panelRows(BROWSE)-20);
        press(BROWSE);h.pose.position.z+=.17f;r.frame(BROWSE);
        assert(r.g.window.distance<z);release(BROWSE);r.only(191);
        for(int k:{BROWSE,BAR}){
            const bool movie=k==BAR;
            auto& w=movie?r.g.film:r.g.window;
            const float width=w.width;
            r.aim(i,k,1515,movie?float(videoHeight(PW)-32):float(panelRows(BROWSE)-32),movie);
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
    multiWindowReplay();
    theaterAndBrowseReplay();
}


