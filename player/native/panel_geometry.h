#pragma once
#include <openxr/openxr.h>
#include "immersive_geometry.h"
#include <vector>
#include <algorithm>
#include <cmath>

constexpr int PW=1536,PH=640;
// Browse uses the tall 4:3 canvas used by the page composition.
// Keeping this in one native constant makes the texture, ray projection and
// corner resize math agree on the visible window height.
constexpr int BROWSE_ROWS=1344;
constexpr float BROWSE_ASPECT=float(BROWSE_ROWS)/float(PW);
constexpr int PLAYLIST_W=420,PLAYLIST_H=820;
constexpr int SETTINGS_W=420,SETTINGS_H=820;
constexpr int PLAYLIST_SCROLL_EVENT=193;
inline int videoHeight(int eye){return eye*9/16;}
inline int uiHeight(int eye){return eye*BROWSE_ROWS/PW;}
inline bool eyeSize(int width){return width==1920||width==2400||width==2880;}
struct Screen {
    int eye=2400, width=52, distance=31; // decimetres, except eye (pixels)
};
enum Command { MENU=2, OK=5, LEFT, RIGHT, UP, DOWN, TOOLBAR, CONFIRM=13, APP_MENU=14 };
enum PanelKind { HIDDEN=0, BAR, LIST, CALIBRATION, LOADING, DISPLAY, BROWSE, TOOLS, BROWSE_HOME, THEATER_DUAL, THEATER_SINGLE };
inline bool isBrowseKind(int kind){return kind==BROWSE||kind==BROWSE_HOME;}
inline bool isTallPanel(int kind){return isBrowseKind(kind);}
inline bool isTheaterKind(int kind){return kind==THEATER_DUAL||kind==THEATER_SINGLE;}
inline bool isDualPaneKind(int kind){return kind==THEATER_DUAL;}
inline int panelRows(int kind){return isTallPanel(kind)?BROWSE_ROWS:PH;}
inline int panelPixels(int w,int kind){return w*panelRows(kind)/PW;}
constexpr int SEEK_BAR=100,WIDTH_TRACK=116,DIST_TRACK=117,IPD_TRACK=197,EDGE_FADE_TRACK=198,SPACE_DEPTH_TRACK=199;
struct WindowSpec{
    int logicalW,logicalH;
    float aspect;
    bool hasPlaylist,filmVisible,dockBelowFilm,hasSettings;
};
inline WindowSpec windowSpec(int kind){
    if(isBrowseKind(kind))return {PW,BROWSE_ROWS,float(PW)/float(BROWSE_ROWS),false,false,false,false};
    if(kind==THEATER_DUAL)return {PW,PH,float(PW)/float(PH),true,true,true,true};
    if(kind==THEATER_SINGLE)return {PW,PH,float(PW)/float(PH),false,true,true,true};
    if(kind==CALIBRATION||kind==LOADING||kind==LIST)return {PW,PH,float(PW)/float(PH),false,false,false,false};
    return {PW,PH,float(PW)/float(PH),false,true,false,false};
}
struct Target { int id,left,top,right,bottom; };

inline XrVector3f add(XrVector3f a,XrVector3f b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline XrVector3f mul(XrVector3f a,float t){return {a.x*t,a.y*t,a.z*t};}
inline XrVector3f cross(XrVector3f a,XrVector3f b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline XrVector3f rotate(XrQuaternionf q,XrVector3f v){
    XrVector3f u{q.x,q.y,q.z},t=mul(cross(u,v),2);
    return add(v,add(mul(t,q.w),cross(u,t)));
}
inline XrQuaternionf inverse(XrQuaternionf q){return {-q.x,-q.y,-q.z,q.w};}
inline XrPosef offsetPose(const XrPosef& base,float y,float z){
    return {base.orientation,add(base.position,rotate(base.orientation,{0,y,z}))};
}

// The menu texture, hit boxes and both eyes use this same physical plane.
constexpr float PANEL_DISTANCE=2.05f;
constexpr float PANEL_WIDTH=3.72f*PANEL_DISTANCE/2.95f;
inline float panelWidth(int kind){return PANEL_WIDTH*(isTallPanel(kind)?1.12f:1.f);}
struct WindowPlacement{
    float x=0,y=0,distance=PANEL_DISTANCE,width=panelWidth(BROWSE);
    void move(float dx,float dy,float dz,bool film=false){
        distance=std::clamp(distance+dz,film?2.2f:1.55f,film?5.f:3.65f);
        x=std::clamp(x+dx,-distance*.64f,distance*.64f);
        y=std::clamp(y+dy,-distance*.50f,distance*.50f);
    }
    XrPosef pose(const XrPosef& origin)const{
        return {origin.orientation,add(origin.position,rotate(origin.orientation,{x,y,-distance}))};
    }
};
// PICO OS 5.15.8, 使用引导 > 如何调整全景屏 / 如何调整窗口.
// Use a fixed reference plane throughout a drag to avoid feedback from
// the changing size and distance of the very window being manipulated.
struct WindowDrag {
    WindowPlacement original;
    XrVector3f point{};
    float startZ=0,stickZ=0;
    int sx=0,sy=0;
    bool film=false,active=false;
    static float vertical(XrVector2f move){
        float d=std::abs(move.y);
        if(d<.23f||d<std::abs(move.x))return 0.f;
        return std::copysign(std::min(1.f,(d-.23f)/.77f),move.y);
    }
    static bool contact(const XrPosef& base,const XrPosef& hand,float distance,XrVector3f& hit,float& z){
        auto inv=inverse(base.orientation);
        auto p=rotate(inv,add(hand.position,mul(base.position,-1)));
        auto d=rotate(inv,rotate(hand.orientation,{0,0,-1}));
        if(d.z>=-.02f||p.z+distance<.02f)return false;
        float t=(-distance-p.z)/d.z;
        if(t>9.f)return false;
        hit=add(p,mul(d,t));z=p.z;
        return true;
    }
    bool begin(const WindowPlacement& w,const XrPosef& base,const XrPosef& hand,bool movie,int cx,int cy){
        original=w;film=movie;sx=cx;sy=cy;stickZ=0;active=false;
        return contact(base,hand,w.distance,point,startZ);
    }
    bool update(WindowPlacement& w,const XrPosef& base,const XrPosef& hand,float push,float dt){
        XrVector3f p;float z;
        if(!contact(base,hand,original.distance,p,z))return false;
        float dx=p.x-point.x,dy=p.y-point.y;
        stickZ+=push*(film?1.55f:1.15f)*dt;
        float dz=startZ-z;
        if(!active && std::hypot(dx,dy)<.016f&&std::abs(dz)<.018f&&push==0)return true;
        active=true;
        w=original;
        if(sx&&sy){
            // Project the diagonal drag onto the active window aspect and hold the opposite corner.
            const float a=film?9.f/16.f:BROWSE_ASPECT;
            float delta=(dx*sx+dy*sy*a)/(1.f+a*a);
            w.width=std::clamp(w.width+delta,film?3.2f:1.65f,film?7.2f:4.85f);
            float change=(w.width-original.width)*.5f;
            w.move(sx*change,sy*change*a,0,film);
        }else{
            float arm=std::copysign(std::max(0.f,std::abs(dz)-.018f),dz);
            w.move(dx,dy,arm*(film?3.3f:2.6f)+stickZ,film);
            stickZ=w.distance-original.distance-arm*(film?3.3f:2.6f);
        }
        return true;
    }
};
inline XrPosef panelPose(const XrPosef& origin,int kind,WindowPlacement win={},Screen screen={}){
    if(isTallPanel(kind))return {origin.orientation,add(origin.position,rotate(origin.orientation,{win.x,win.y,-win.distance}))};
    float slope=kind==BAR?-std::clamp(.28125f*screen.width/screen.distance+.128f,.31f,.61f):
        kind==DISPLAY?-.21f:kind==TOOLS?-.08f:0.f;
    return offsetPose(origin,slope*PANEL_DISTANCE,-PANEL_DISTANCE);
}
inline void playlistDimensions(float filmWidth,float& outW,float& outH){
    outH=filmWidth*(9.f/16.f);
    outW=outH*(float(PLAYLIST_W)/float(PLAYLIST_H));
}
inline XrPosef playlistPose(const XrPosef& origin,const WindowPlacement& film){
    float plW,plH;playlistDimensions(film.width,plW,plH);
    const float gap=.04f*plH;
    const float x=film.x-.5f*film.width-gap-.5f*plW;
    return {origin.orientation,add(origin.position,rotate(origin.orientation,{x,film.y,-film.distance}))};
}
inline XrPosef settingsPose(const XrPosef& origin,const WindowPlacement& film){
    float sideW,sideH;playlistDimensions(film.width,sideW,sideH);
    const float gap=.04f*sideH;
    const float x=film.x+.5f*film.width+gap+.5f*sideW;
    return {origin.orientation,add(origin.position,rotate(origin.orientation,{x,film.y,-film.distance}))};
}
inline XrPosef dockPose(const XrPosef& origin,const WindowPlacement& film){
    const float filmH=film.width*(9.f/16.f);
    const float y=film.y-.5f*filmH-.14f*filmH;
    return {origin.orientation,add(origin.position,rotate(origin.orientation,{film.x,y,-(film.distance-.06f)}))};
}
struct Ray {
    XrVector3f start{},end{};
    bool visible=false,inside=false,press=false,held=false;
    float x=-1,y=-1;
    Target hit{};
    void projectRect(const XrPosef& plane,XrVector3f from,XrVector3f dir,const std::vector<Target>& targets,
                     float logicalW,float logicalH,float physicalWidth){
        auto inv=inverse(plane.orientation);
        auto p=rotate(inv,add(from,mul(plane.position,-1)));
        auto d=rotate(inv,dir);
        if(d.z>=-.01f || p.z<=.02f)return;
        float t=-p.z/d.z;
        if(t<=.02f)return;
        start=from;end=add(from,mul(dir,std::min(t,8.f)));
        visible=true;
        const float scale=logicalW/(physicalWidth>0?physicalWidth:1.f);
        x=logicalW*.5f+(p.x+t*d.x)*scale;
        y=logicalH*.5f-(p.y+t*d.y)*scale;
        inside=t<=8.f&&x>=0&&x<logicalW&&y>=0&&y<logicalH;
        if(!inside)return;
        for(auto& r:targets){
            if(x>=r.left && x<r.right && y>=r.top && y<r.bottom){hit=r;return;}
        }
    }
    void projectCylinder(const XrPosef& filmPose,float width,float distance,XrVector3f from,XrVector3f dir,
                         const std::vector<Target>& targets,float logicalW,float logicalH){
        const float aspect=logicalH>0.f?logicalW/logicalH:(16.f/9.f);
        const CurvedScreenSpec spec=computeCurvedScreen(width,distance,aspect);
        const XrVector3f cylCenter=add(filmPose.position,rotate(filmPose.orientation,{0.f,0.f,spec.centerOffsetZ}));
        const auto inv=inverse(filmPose.orientation);
        const auto p=rotate(inv,add(from,mul(cylCenter,-1)));
        const auto d=rotate(inv,dir);
        const CylinderHit ch=intersectCylinderRay(p.x,p.y,p.z,d.x,d.y,d.z,spec,10.f);
        if(!ch.hit)return;
        start=from;end=add(from,mul(dir,std::min(ch.t,10.f)));
        visible=true;
        x=ch.u*logicalW;
        y=ch.v*logicalH;
        inside=ch.inside&&x>=0.f&&x<logicalW&&y>=0.f&&y<logicalH;
        if(!inside)return;
        for(auto& r:targets){
            if(x>=r.left&&x<r.right&&y>=r.top&&y<r.bottom){hit=r;return;}
        }
    }
    void project(const XrPosef& plane,XrVector3f from,XrVector3f dir,const std::vector<Target>& targets,int kind,float width=0){
        projectRect(plane,from,dir,targets,PW,float(panelRows(kind)),width>0?width:panelWidth(kind));
    }
    bool corner(int rows=BROWSE_ROWS,int cols=PW) const {
        return visible && !hit.id && std::abs(std::abs(x-cols*.5f)-cols*.5f)<51.f
            && std::abs(std::abs(y-rows*.5f)-rows*.5f)<48.f;
    }
};






