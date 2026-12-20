#pragma once
#include "panel_geometry.h"

// Geometry and interaction state are shared by the headset and controller replay tests.
struct Gestures {
    int owner=1,drag=-1,dragTarget=0,lastX=0,previous=HIDDEN;
    bool stick=false;
    float stickX=0,stickY=0;
    Target hover{};
    WindowPlacement window{},film{0,0,3.1f,5.2f};
    WindowDrag move;
    int grab=-1,pending=-1,pendingId=0;
    bool handle=false,scrolling=false;
    int corner[2]{};
    bool overBar[2]{};
    float downY=0,previousY=0,downX=0,carry=0;
    Clock::time_point tick=Clock::now(),sent=Clock::now();
    void cancelDrag(){grab=pending=drag=-1;scrolling=false;carry=0;stick=false;}
    float width(int kind)const{return isBrowseKind(kind)?window.width:panelWidth(kind);}
    XrPosef planeFor(const XrPosef& origin,int kind,const Screen& screen)const{
        if(isBrowseKind(kind))return window.pose(origin);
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
                int testX=-1,int testY=-1,int testClick=0){
        auto send=[&](int id,int x,int phase){
            ctrl.pointer(kind,id,x,phase);
        };
        if(previous!=kind){
            if(!(grab>=0&&move.film&&(kind==BAR||kind==HIDDEN)))cancelDrag();
            previous=kind;
        }
        hover={};
        auto now=Clock::now();
        float dt=std::clamp(float(millis(tick))*.001f,0.f,.04f);
        tick=now;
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
                // The movie transport uses the independent 1536x640 HUD
                // layer. Using BROWSE here couples its ray to the taller
                // browse texture and shifts every control after a resize.
                s.project(film.pose(origin),h.pose.position,dir,{},BAR,film.width);
                if(kind==BAR&&!r.hit.id&&s.corner(PH))corner[i]=(s.x<768.f)==(s.y<PH*.5f)?4:3;
                if(corner[i]||(grab==i&&move.sx))r.end=s.end;
            }
            overBar[i]=r.inside&&std::abs(r.x-768.f)<140.f&&
                (isBrowseKind(kind)?r.y>BROWSE_ROWS-198.f:kind==BAR&&std::abs(r.y-489.f)<26.f);
            if(grab==i&&move.sx)corner[i]=move.sx==move.sy?3:4;
        }
#if PILI_TEST
        // Project a deterministic test pose through the real plane and hit test.
        if(testX>=0){
            auto target=add(plane.position,rotate(plane.orientation,
                {(testX-PW*.5f)*width(kind)/PW,(panelRows(kind)*.5f-testY)*width(kind)/PW,0}));
            auto start=add(origin.position,rotate(origin.orientation,{.18f,-.22f,-.43f}));
            auto d=add(target,mul(start,-1));
            rays[0]={};auto& r=rays[1];r={};
            r.project(plane,start,mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z)),targets,kind);
            r.press=testClick==1;r.held=testClick>0;
        }
#else
        (void)testX;(void)testY;(void)testClick;
#endif
        if(isBrowseKind(kind)||kind==BAR||kind==HIDDEN){
            if(grab>=0)return;
            for(int i=0;i<2;i++){
                auto& ray=rays[i];
                auto& hand=ctrl.hand[i];
                const bool browse=isBrowseKind(kind);
                const bool bottom=overBar[i];
                const bool grip=hand.squeezeStart&&(browse?ray.inside:screenRays[i].inside||bottom);
                const bool resize=corner[i]&&(ray.press||hand.squeezeStart);
                if((grip||resize||(ray.press&&bottom))&&hand.valid){
                    const auto& hit=browse?ray:screenRays[i];
                    int sx=resize?(hit.x>=768.f?1:-1):0,sy=resize?(hit.y<panelRows(kind)*.5f?1:-1):0;
                    if(move.begin(w,origin,hand.pose,!browse,sx,sy)){
                        grab=owner=i;handle=ray.press;pending=drag=-1;stick=false;carry=0;
                        return;
                    }
                }
            }
        }
        if(isBrowseKind(kind)){
            // The depth slider is a continuous control. Start the same drag
            // state used by the playback and display tracks before the browse
            // click/scroll state claims the press.
            for(int i=0;i<2;i++){
                auto& ray=rays[i];
                if(ray.press&&ray.hit.id==SPACE_DEPTH_TRACK){
                    drag=i;dragTarget=SPACE_DEPTH_TRACK;lastX=std::clamp(int(ray.x),0,PW);
                    lastDrag=Clock::now();pending=-1;send(dragTarget,lastX,0);return;
                }
            }
            float axis=0;
            for(int i=0;i<2;i++){
                float v=WindowDrag::vertical(ctrl.hand[i].move);
                if(std::abs(v)>std::abs(axis))axis=v;
            }
            if(axis!=0&&pending<0&&!ctrl.hand[0].squeeze&&!ctrl.hand[1].squeeze){
                carry-=axis*(.42f+.58f*std::abs(axis))*1270.f*dt;stick=false;
            }
            if(pending>=0){
                const auto& ray=rays[pending];
                if(!ray.visible){pending=-1;carry=0;return;}
                if(!scrolling && std::abs(ray.y-downY)>15.f){
                    scrolling=true;
                    stick=false;
                }
                if(scrolling){
                    carry+=previousY-ray.y;
                    previousY=ray.y;
                }
                if(!ray.held){
                    if(!scrolling && ray.inside && ray.hit.id==pendingId && std::abs(ray.x-downX)<46){
                        send(pendingId?pendingId:119,int(ray.x),0);
                    }
                    pending=-1;
                }
            }
            if(std::abs(carry)>=1.f && (millis(sent)>=45 || (pending<0&&axis==0.f))){
                int delta=std::clamp(int(carry),-290,290);
                send(190,delta,0);carry-=delta;sent=now;
            }
            if(pending>=0){if(!scrolling)hover=rays[pending].hit;return;}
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
            scrolling=false;stick=false;carry=0;return;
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
            if(r.hit.id==SEEK_BAR||r.hit.id==WIDTH_TRACK||r.hit.id==DIST_TRACK||r.hit.id==SPACE_DEPTH_TRACK){
                drag=owner;dragTarget=r.hit.id;lastDrag=Clock::now();
            }
            send(r.hit.id,lastX,0);
        }
    }
};

