#pragma once
#include "panel_geometry.h"

// Geometry and interaction state are shared by the headset and controller replay tests.
struct Gestures {
    int owner=1,drag=-1,dragTarget=0,lastX=0,previous=HIDDEN;
    bool stick=false;
    float stickX=0,stickY=0;
    Target hover{},playlistHover{},settingsHover{},dockHover{};
    bool overPlaylist=false,overSettings=false;
    WindowPlacement window{},film{0,0,3.1f,5.2f};
    WindowDrag move;
    int grab=-1,pending=-1,pendingId=0,pendingPane=0;
    bool handle=false,scrolling=false;
    int corner[2]{};
    bool overBar[2]{};
    float downY=0,previousY=0,downX=0,carry=0;
    float scrollVel=0.f;
    bool inertiaActive=false;
    int inertiaEvent=190;
    Ray playlistRays[2]{},settingsRays[2]{};
    Clock::time_point tick=Clock::now(),sent=Clock::now();
    void cancelDrag(){grab=pending=drag=-1;pendingPane=0;scrolling=false;carry=0;stick=false;inertiaActive=false;scrollVel=0.f;}
    float width(int kind)const{return isTallPanel(kind)?window.width:panelWidth(kind);}
    XrPosef planeFor(const XrPosef& origin,int kind,const Screen& screen)const{
        if(isTallPanel(kind))return window.pose(origin);
        auto pose=panelPose(origin,kind,window,screen);
        if(kind==BAR||kind==TOOLS){
            float y=kind==BAR?-std::clamp(.28125f*film.width/film.distance+.128f,.31f,.61f):-.08f;
            XrVector3f shift{film.x/film.distance*PANEL_DISTANCE,
                (y+film.y/film.distance)*PANEL_DISTANCE,-PANEL_DISTANCE};
            pose.position=add(origin.position,rotate(origin.orientation,shift));
        }
        return pose;
    }
    Ray rays[2]{};
    Clock::time_point lastDrag{};
    template<class Input>
    void update(Input& ctrl,const XrPosef& origin,const Screen& screen,int kind,const std::vector<Target>& targets,
                int testX=-1,int testY=-1,int testClick=0,
                const std::vector<Target>& playlistTargets={},bool playlistOpen=false,bool dockOpen=true,
                const std::vector<Target>& settingsTargets={},bool settingsOpen=false,bool curvedFilm=false){
        auto send=[&](int id,int x,int phase){
            ctrl.pointer(kind,id,x,phase);
        };
        if(previous!=kind){
            if(!(grab>=0&&move.film&&(isTheaterKind(kind)||kind==BAR||kind==HIDDEN)))cancelDrag();
            inertiaActive=false;scrollVel=0.f;overPlaylist=false;playlistHover={};overSettings=false;settingsHover={};pendingPane=0;
            previous=kind;
        }
        hover={};
        auto now=Clock::now();
        float dt=std::clamp(float(millis(tick))*.001f,0.f,.04f);
        tick=now;
        if(grab>=0||ctrl.hand[0].press||ctrl.hand[1].press){inertiaActive=false;scrollVel=0.f;}
        auto& w=isBrowseKind(kind)?window:film;
        if(grab>=0){
            auto& hand=ctrl.hand[grab];
            if(!hand.valid||!(handle?hand.held:hand.squeeze)||
               !move.update(w,origin,hand.pose,WindowDrag::vertical(hand.move),dt)){
                if(move.active){
                    if(move.film){
                        const int distance=int(std::lround(w.distance*10));
                        const int width=int(std::lround(w.width*10));
                        w.width=.1f*width;w.distance=.1f*distance;
                        send(192,width,distance);
                    }else send(191,int(std::lround(w.distance*1000)),int(std::lround(w.width*1000)));
                    LOGI("WINDOW film=%d resize=%d width=%.2f distance=%.2f",move.film,move.sx!=0,w.width,w.distance);
                }
                grab=-1;
            }
        }
        auto plane=planeFor(origin,kind,screen);
        Ray screenRays[2]{};
        for(int i=0;i<2;i++){
            auto& r=rays[i];r={};
            const auto& h=ctrl.hand[i];
            r.press=h.press;r.held=h.held;
            corner[i]=0;overBar[i]=false;
            if(!h.valid)continue;
            const auto dir=rotate(h.pose.orientation,{0,0,-1});
            if(kind!=HIDDEN&&kind!=LOADING)
                r.project(plane,h.pose.position,dir,targets,kind,width(kind));
            if(isBrowseKind(kind)&&r.corner(BROWSE_ROWS))corner[i]=(r.x<768.f)==(r.y<BROWSE_ROWS*.5f)?4:3;
            if(kind==BAR||kind==HIDDEN){
                auto& s=screenRays[i];
                if(curvedFilm)s.projectCylinder(film.pose(origin),film.width,film.distance,h.pose.position,dir,{},PW,float(videoHeight(PW)));
                else s.projectRect(film.pose(origin),h.pose.position,dir,{},PW,float(videoHeight(PW)),film.width);
                if(kind==BAR&&!r.hit.id&&s.corner(videoHeight(PW)))corner[i]=(s.x<768.f)==(s.y<videoHeight(PW)*.5f)?4:3;
                if(corner[i]||(grab==i&&move.sx))r.end=s.end;
            }
            overBar[i]=r.inside&&std::abs(r.x-768.f)<140.f&&
                (isBrowseKind(kind)?(!r.hit.id&&r.y>BROWSE_ROWS-38.f):kind==BAR&&std::abs(r.y-489.f)<26.f);
            if(grab==i&&move.sx)corner[i]=move.sx==move.sy?3:4;
        }
#if PILI_TEST
        if(testX>=0){
            auto target=add(plane.position,rotate(plane.orientation,
                {(testX-PW*.5f)*width(kind)/PW,(panelRows(kind)*.5f-testY)*width(kind)/PW,0}));
            auto start=add(origin.position,rotate(origin.orientation,{.18f,-.22f,-.43f}));
            auto d=add(target,mul(start,-1));
            rays[0]={};auto& r=rays[1];r={};
            r.project(plane,start,mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z)),targets,kind,width(kind));
            r.press=testClick==1;r.held=testClick>0;
        }
#else
        (void)testX;(void)testY;(void)testClick;
#endif
        if(inertiaActive){
            if(grab>=0||pending>=0){inertiaActive=false;scrollVel=0.f;}
            else{
                scrollVel*=std::exp(-dt/.18f);
                carry+=scrollVel*dt;
                if(std::abs(scrollVel)<45.f){inertiaActive=false;scrollVel=0.f;carry=0.f;}
            }
        }
        if(isTheaterKind(kind)){
            const bool plOpen=kind==THEATER_DUAL&&(playlistOpen||!playlistTargets.empty());
            const bool setOpen=settingsOpen;
            const bool dkOpen=dockOpen;
            const auto filmPlane=film.pose(origin);
            const auto plPlane=playlistPose(origin,film);
            const auto setPlane=settingsPose(origin,film);
            const auto dPlane=dockPose(origin,film);
            float plW,plH;playlistDimensions(film.width,plW,plH);
            Ray dockR[2]{},plR[2]{},setR[2]{},filmR[2]{};
            auto dockHit=[&](const Ray& d){
                return dkOpen&&(d.hit.id!=0||(d.inside&&d.x>=88.f&&d.x<=1448.f&&d.y>=256.f&&d.y<=416.f));
            };
            auto dockHandle=[&](const Ray& d){
                return dkOpen&&d.inside&&!d.hit.id&&d.x>=628.f&&d.x<=908.f&&d.y>=374.f&&d.y<=418.f;
            };
            float axis=0;
            for(int i=0;i<2;i++){
                float v=WindowDrag::vertical(ctrl.hand[i].move);
                if(std::abs(v)>std::abs(axis))axis=v;
                auto& h=ctrl.hand[i];
                if(!h.valid)continue;
                const auto dir=rotate(h.pose.orientation,{0,0,-1});
                if(curvedFilm)filmR[i].projectCylinder(filmPlane,film.width,film.distance,h.pose.position,dir,{},PW,float(videoHeight(PW)));
                else filmR[i].projectRect(filmPlane,h.pose.position,dir,{},PW,float(videoHeight(PW)),film.width);
                filmR[i].press=h.press;filmR[i].held=h.held;
                if(dkOpen)dockR[i].projectRect(dPlane,h.pose.position,dir,targets,PW,float(PH),film.width);
                if(plOpen)plR[i].projectRect(plPlane,h.pose.position,dir,playlistTargets,float(PLAYLIST_W),float(PLAYLIST_H),plW);
                if(setOpen)setR[i].projectRect(setPlane,h.pose.position,dir,settingsTargets,float(SETTINGS_W),float(SETTINGS_H),plW);
            }
            playlistRays[0]=plR[0];playlistRays[1]=plR[1];
            settingsRays[0]=setR[0];settingsRays[1]=setR[1];
            for(int i=0;i<2;i++){
                if(plOpen&&(plR[i].inside||plR[i].hit.id))rays[i]=plR[i];
                else if(setOpen&&(setR[i].inside||setR[i].hit.id))rays[i]=setR[i];
                else if(dockHit(dockR[i]))rays[i]=dockR[i];
                else rays[i]=filmR[i];
                rays[i].press=ctrl.hand[i].press;rays[i].held=ctrl.hand[i].held;
            }
            if(rays[0].press||rays[1].press)owner=rays[1].press?1:0;
            else if(!rays[owner].visible&&rays[1-owner].visible)owner=1-owner;
            if(pending<0&&drag<0&&grab<0&&!rays[owner].hit.id&&
               !(plOpen&&(plR[owner].inside||plR[owner].hit.id))&&
               !(setOpen&&(setR[owner].inside||setR[owner].hit.id))){
                const int o=1-owner;
                if(rays[o].hit.id||(plOpen&&(plR[o].inside||plR[o].hit.id))||
                   (setOpen&&(setR[o].inside||setR[o].hit.id))||dockHit(dockR[o]))owner=o;
            }
            const int activeHand=pending>=0?pending:owner;
            overPlaylist=plOpen&&(plR[activeHand].inside||plR[activeHand].hit.id);
            playlistHover=overPlaylist?plR[activeHand].hit:Target{};
            overSettings=setOpen&&(setR[activeHand].inside||setR[activeHand].hit.id);
            settingsHover=overSettings?setR[activeHand].hit:Target{};
            dockHover=dockHit(dockR[activeHand])?dockR[activeHand].hit:Target{};
            hover=rays[owner].hit;
            stick=false;
            if(grab<0&&drag<0&&pending<0){
                for(int i=0;i<2;i++){
                    const auto& hand=ctrl.hand[i];
                    if(!hand.valid)continue;
                    const bool overPl=plOpen&&(plR[i].inside||plR[i].hit.id);
                    const bool overSet=setOpen&&(setR[i].inside||setR[i].hit.id);
                    const bool dh=dockHandle(dockR[i]);
                    const bool fc=filmR[i].corner(videoHeight(PW))&&!overPl&&!overSet&&!dockHit(dockR[i]);
                    const bool resize=fc&&(hand.press||hand.squeezeStart);
                    const bool moveNow=(dh&&hand.press)||(hand.squeezeStart&&(dh||filmR[i].inside));
                    if(resize||moveNow){
                        const int sx=resize?(filmR[i].x>=768.f?1:-1):0;
                        const int sy=resize?(filmR[i].y<videoHeight(PW)*.5f?1:-1):0;
                        if(move.begin(film,origin,hand.pose,true,sx,sy)){
                            grab=owner=i;handle=hand.press;pending=drag=-1;pendingPane=0;stick=false;carry=0;
                            inertiaActive=false;scrollVel=0.f;
                            return;
                        }
                    }
                }
            }
            if(grab>=0)return;
            if(drag>=0&&dragTarget==SEEK_BAR){
                auto& dr=dockR[drag];
                if(!dr.visible||!ctrl.hand[drag].held){
                    send(SEEK_BAR,dr.visible?std::clamp(int(dr.x),0,PW):lastX,dr.visible?2:3);
                    drag=-1;
                }else if(millis(lastDrag)>=50&&std::abs(dr.x-lastX)>2){
                    lastX=std::clamp(int(dr.x),0,PW);lastDrag=Clock::now();send(SEEK_BAR,lastX,1);
                }
                return;
            }
            if(pending>=0&&pendingPane==2){
                auto& pr=plR[pending];
                const bool held=ctrl.hand[pending].held&&pr.visible;
                if(!held){
                    const bool was=scrolling;
                    if(!was&&pr.inside&&pr.hit.id&&pr.hit.id==pendingId)send(pendingId,int(pr.x),0);
                    pending=-1;pendingPane=0;scrolling=false;
                    if(was&&std::abs(scrollVel)>120.f){inertiaActive=true;inertiaEvent=PLAYLIST_SCROLL_EVENT;}
                    else{inertiaActive=false;scrollVel=0.f;}
                }else{
                    if(!scrolling&&std::abs(pr.y-downY)>15.f){scrolling=true;stick=false;}
                    if(scrolling){
                        const float step=previousY-pr.y;
                        carry+=step;previousY=pr.y;
                        scrollVel=std::clamp(scrollVel*.48f+.52f*(step/std::max(dt,.005f)),-4200.f,4200.f);
                        inertiaEvent=PLAYLIST_SCROLL_EVENT;
                    }else hover=pr.hit;
                }
            }else if(axis!=0.f&&overPlaylist){
                if(inertiaActive){inertiaActive=false;scrollVel=0.f;carry=0.f;}
                carry-=axis*(.42f+.58f*std::abs(axis))*1270.f*dt;
                inertiaEvent=PLAYLIST_SCROLL_EVENT;
            }
            if(std::abs(carry)>=1.f&&(inertiaEvent!=PLAYLIST_SCROLL_EVENT||millis(sent)>=20||(pending<0&&axis==0.f&&!inertiaActive))){
                const int delta=std::clamp(int(carry),-290,290);
                send(inertiaEvent,delta,0);carry-=delta;sent=now;
            }
            if(pending<0){
                int pi=rays[1].press?1:(rays[0].press?0:-1);
                if(pi>=0&&ctrl.hand[pi].valid){
                    owner=pi;
                    inertiaActive=false;scrollVel=0.f;
                    if(plOpen&&(plR[pi].inside||plR[pi].hit.id)){
                        pending=pi;pendingPane=2;pendingId=plR[pi].hit.id;
                        downY=previousY=plR[pi].y;downX=plR[pi].x;scrolling=false;carry=0;
                        inertiaEvent=PLAYLIST_SCROLL_EVENT;
                    }else if(setOpen&&(setR[pi].inside||setR[pi].hit.id)){
                        if(setR[pi].hit.id)send(setR[pi].hit.id,int(setR[pi].x),0);
                    }else if(dockHit(dockR[pi])){
                        if(dockR[pi].hit.id){
                            lastX=std::clamp(int(dockR[pi].x),0,PW);
                            if(dockR[pi].hit.id==SEEK_BAR){drag=pi;dragTarget=SEEK_BAR;lastDrag=Clock::now();}
                            send(dockR[pi].hit.id,lastX,0);
                        }
                    }else{
                        ctrl.send(TOOLBAR);
                    }
                }
            }
            return;
        }
        overPlaylist=false;playlistHover={};overSettings=false;settingsHover={};
        if(isBrowseKind(kind)||kind==BAR||kind==HIDDEN){
            if(grab>=0)return;
            for(int i=0;i<2;i++){
                auto& ray=rays[i];
                auto& hand=ctrl.hand[i];
                const bool browse=isBrowseKind(kind);
                const bool bottom=overBar[i];
                const bool grip=hand.squeezeStart&&(browse?ray.inside:screenRays[i].inside||bottom);
                const bool resize=corner[i]&&(ray.press||hand.squeezeStart);
                if((grip||resize||(!ray.hit.id&&ray.press&&bottom))&&hand.valid){
                    const auto& hit=browse?ray:screenRays[i];
                    int sx=resize?(hit.x>=768.f?1:-1):0,sy=resize?(hit.y<(browse?panelRows(kind)*.5f:videoHeight(PW)*.5f)?1:-1):0;
                    if(move.begin(w,origin,hand.pose,!browse,sx,sy)){
                        grab=owner=i;handle=ray.press;pending=drag=-1;stick=false;carry=0;
                        inertiaActive=false;scrollVel=0.f;
                        return;
                    }
                }
            }
        }
        if(drag>=0){
            Ray& r=rays[drag];
            if(!r.visible||!r.held){
                send(dragTarget,r.visible?std::clamp(int(r.x),0,PW):lastX,r.visible?2:3);
                drag=-1;
            }else if(millis(lastDrag)>=50&&std::abs(r.x-lastX)>2){
                lastX=std::clamp(int(r.x),0,PW);lastDrag=Clock::now();send(dragTarget,lastX,1);
            }
            return;
        }
        if(isBrowseKind(kind)){
            for(int i=0;i<2;i++){
                auto& ray=rays[i];
                if(ray.press&&(ray.hit.id==SPACE_DEPTH_TRACK||ray.hit.id==EDGE_FADE_TRACK)){
                    drag=i;dragTarget=ray.hit.id;owner=i;lastX=std::clamp(int(ray.x),0,PW);
                    lastDrag=Clock::now();pending=-1;send(dragTarget,lastX,0);return;
                }
            }
            float axis=0;
            for(int i=0;i<2;i++){
                float v=WindowDrag::vertical(ctrl.hand[i].move);
                if(std::abs(v)>std::abs(axis))axis=v;
            }
            if(axis!=0&&pending<0&&!ctrl.hand[0].squeeze&&!ctrl.hand[1].squeeze){
                carry-=axis*(.42f+.58f*std::abs(axis))*1270.f*dt;stick=false;inertiaEvent=190;
            }
            if(pending>=0){
                const auto& ray=rays[pending];
                if(!ray.visible){pending=-1;carry=0;scrolling=false;return;}
                if(!scrolling && std::abs(ray.y-downY)>15.f){
                    scrolling=true;
                    stick=false;
                }
                if(scrolling){
                    const float step=previousY-ray.y;
                    carry+=step;
                    previousY=ray.y;
                    scrollVel=std::clamp(scrollVel*.48f+.52f*(step/std::max(dt,.005f)),-4200.f,4200.f);
                    inertiaEvent=190;
                }
                if(!ray.held){
                    const bool wasScrolling=scrolling;
                    if(!wasScrolling && ray.inside && ray.hit.id==pendingId && std::abs(ray.x-downX)<46){
                        send(pendingId?pendingId:119,int(ray.x),0);
                    }
                    pending=-1;scrolling=false;
                    if(wasScrolling&&std::abs(scrollVel)>120.f){inertiaActive=true;inertiaEvent=190;}
                    else{inertiaActive=false;scrollVel=0.f;}
                }
            }
            if(std::abs(carry)>=1.f && (millis(sent)>=45 || inertiaActive || (pending<0&&axis==0.f))){
                int delta=std::clamp(int(carry),-290,290);
                send(inertiaEvent,delta,0);carry-=delta;sent=now;
            }
            if(pending>=0){if(!scrolling)hover=rays[pending].hit;return;}
        }
        if(rays[0].press||rays[1].press)owner=rays[1].press?1:0;
        else if((!rays[owner].visible&&rays[1-owner].visible)||
                (!rays[owner].hit.id&&!corner[owner]&&!overBar[owner]&&
                (rays[1-owner].hit.id||corner[1-owner]||overBar[1-owner])))owner=1-owner;
        auto& r=rays[owner];
        if(ctrl.direction&&(kind==LIST||kind==CALIBRATION||kind==DISPLAY||isBrowseKind(kind))){
            stick=true;stickX=r.x;stickY=r.y;
        }else if(stick&&r.hit.id&&std::hypot(stickX-r.x,stickY-r.y)>48.f)stick=false;
        if(r.press)stick=false;
        if(!stick)hover=r.hit;
        if(!r.press)return;
        if(isBrowseKind(kind)&&r.inside&&r.y>=109&&(!stick||r.hit.id)){
            pending=owner;pendingId=r.hit.id;downY=previousY=r.y;downX=r.x;
            scrolling=false;stick=false;carry=0;inertiaEvent=190;return;
        }
        if(kind==HIDDEN||(!r.hit.id&&(kind==BAR||kind==TOOLS))){
            ctrl.send(TOOLBAR);
        }else if(!r.hit.id&&!stick&&(kind==DISPLAY||kind==CALIBRATION||isBrowseKind(kind))){
            send(119,0,0);
        }else if(!ctrl.hand[owner].valid&&!r.hit.id){
            return;
        }else if(r.hit.id){
            LOGI("POINT hand=%d panel=%d target=%d x=%.1f y=%.1f",owner,kind,r.hit.id,r.x,r.y);
            lastX=int(r.x);
            if(r.hit.id==SEEK_BAR||r.hit.id==WIDTH_TRACK||r.hit.id==DIST_TRACK||r.hit.id==SPACE_DEPTH_TRACK||r.hit.id==EDGE_FADE_TRACK||(kind==CALIBRATION&&r.hit.id==IPD_TRACK)){
                drag=owner;dragTarget=r.hit.id;lastDrag=Clock::now();
            }
            send(r.hit.id,lastX,0);
        }
    }
};
