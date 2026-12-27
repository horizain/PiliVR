#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "../native/panel_geometry.h"
#include "../native/disparity.h"
#include "../native/glass.h"
#include "GestureReplay.h"

using std::vector;
static long long rays=0;
static void simulate(int kind,const vector<Target>& targets,WindowPlacement win={}){
    const bool browse=isBrowseKind(kind);
    const float w=browse?win.width:panelWidth(kind);
    const float h=w*(browse?BROWSE_ASPECT:5.f/12.f);
    const int rows=browse?BROWSE_ROWS:640;
    for(int eye:{1920,2400,2880}){
        assert(panelPixels(eye,kind)==(browse?eye*7/8:eye*5/12));
        for(float yaw:{-1.1f,0.f,.78f}){
            XrPosef eyePose{{0,std::sin(yaw*.5f),0,std::cos(yaw*.5f)},{.12f,1.45f,-.53f}};
            auto plane=panelPose(eyePose,kind,win);
            for(float hand:{-.23f,.23f}){
                auto start=add(eyePose.position,rotate(eyePose.orientation,{hand,-.27f,-.34f}));
                auto cast=[&](float x,float y,int expected){
                    // Independent physical sub-image calculation, including the texture viewport.
                    float px=x*eye/1536.f,py=y*panelPixels(eye,kind)/rows;
                    XrVector3f point{(px/eye-.5f)*w,(.5f-py/panelPixels(eye,kind))*h,0.f};
                    auto world=add(plane.position,rotate(plane.orientation,point));
                    auto d=add(world,mul(start,-1));
                    auto dir=mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z));
                    Ray r;
                    r.project(plane,start,dir,targets,kind,w);
                    assert(r.visible);
                    assert(r.inside==(x>=0 && y>=0 && x<1536 && y<rows));
                    assert(std::abs(r.x-x)<.02 && std::abs(r.y-y)<.02);
                    assert(r.hit.id==expected);
                    ++rays;
                };
                for(auto& b:targets){
                    cast((b.left+b.right)*.5f,(b.top+b.bottom)*.5f,b.id);
                    cast(b.left+2.f,b.top+2.f,b.id);
                    cast(b.right-2.f,b.bottom-2.f,b.id);
                }
                cast(-1,rows*.5f,0);cast(1537,rows*.5f,0);
                cast(768,-1,0);cast(768,rows+1.f,0);
                Ray backwards;
                backwards.project(plane,start,rotate(eyePose.orientation,{0,0,1}),targets,kind);
                assert(!backwards.inside && !backwards.visible);
            }
        }
    }
}
static void manipulate(){
    for(bool film:{false,true})for(int left:{-1,1}){
        WindowPlacement base{0,0,film?3.1f:2.05f,film?5.2f:2.9f};
        XrPosef view{{0,0,0,1},{.1f,1.7f,.22f}};
        XrPosef hand{{0,0,0,1},{.1f+left*.25f,1.4f,-.25f}};
        WindowDrag g;
        WindowPlacement w=base;
        assert(g.begin(w,view,hand,film,0,0));
        auto pull=hand;
        pull.position.z+=.13f;
        assert(g.update(w,view,pull,0,.01f));
        assert(w.distance<base.distance&&w.width==base.width);
        assert(g.update(w,view,hand,1,.01f)&&w.distance>base.distance);
        assert(g.update(w,view,hand,-1,.03f)&&w.distance<base.distance);
        for(int sx:{-1,1})for(int sy:{-1,1}){
            w=base;
            assert(g.begin(w,view,hand,film,sx,sy));
            auto h=hand;h.position.x+=sx*.4f;h.position.y+=sy*.3f;
            assert(g.update(w,view,h,0,.01f));
            const float aspect=film?9.f/16.f:float(BROWSE_ROWS)/float(PW);
            const float expected=(.4f+.3f*aspect)/(1.f+aspect*aspect);
            assert(std::abs(w.width-base.width-expected)<.03f&&w.distance==base.distance);
            assert(std::abs((w.x-.5f*sx*w.width)-(base.x-.5f*sx*base.width))<.0001f);
            assert(std::abs((w.y-base.y)-sy*(w.width-base.width)*.5f*aspect)<.001f);
            assert(g.update(w,view,h,0,.01f)&&std::abs(w.width-base.width-expected)<.03f);
        }
    }
    assert(WindowDrag::vertical({0,.12f})==0&&WindowDrag::vertical({1,.5f})==0);
    assert(WindowDrag::vertical({0,-1.f})<-.99f);
    Glass g;Ray r{};
    g.assign({{-210,100,173,260,245}},TOOLS,0);
    g.update(0,r,false);assert(g.active==1&&g.rects[0]==180.f);
    g.assign({{-210,400,173,560,245}},TOOLS,100);
    g.update(87500100,r,false);assert(std::abs(g.rects[0]-330.f)<.001f);
    g.assign({{-210,100,173,260,245}},TOOLS,87500100);
    g.update(87500100,r,false);assert(std::abs(g.rects[0]-330.f)<.001f);
    g.update(300000000,r,false);assert(g.rects[0]==180.f&&!g.update(400000000,r,false));
    r.inside=true;r.x=812;r.y=301;
    assert(g.update(430000000,r,true)&&g.x>485.f);
    std::cout<<"PASS either hand, push and pull, four corners, 16:9 fixed opposite, lens reversal, stationary cost\n";
}
static void stereoSurface(){
    Disparity filter;
    float prev=-1.f;
    for(int i=0;i<=1000;i++){
        float z=Disparity::remap(i/1000.f);
        assert(z>=0.f&&z<=1.f&&z>=prev);
        prev=z;
    }
    assert(Disparity::remap(0.f)==.5f&&Disparity::remap(1.f)==1.f);
    assert(Disparity::remap(.6f)>Disparity::remap(.4f));
    for(int w:{320,384,512}){
        int h=w==320?192:(w==384?224:288);
        vector<float> src(w*h);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++)
            src[y*w+x]=y==h/3?.98f:((x>w/2)^(y>h/2)?.02f:.94f);
        assert(filter.prepare(src.data(),w,h,0)==src.data());
        for(float aspect:{9.f/16,16.f/9,1920.f/816})for(int level:{1,2,3})for(int scale:{8000,10000,12500}){
            float s=eyeShift(level,scale);
            auto d=filter.prepare(src.data(),w,h,s,aspect);
            for(int i=0;i<w*h;i++){
                assert(d[i]>=0&&d[i]<=1);
                if(i%w==0||i%w==w-1)assert(d[i]==.5f);
                if(i%w)assert(std::abs(d[i]-d[i-1])*s*w<.4201f);
                if(i>=w)assert(std::abs(d[i]-d[i-w])*s*h*aspect<.5201f);
            }
        }
    }
    std::cout<<"PASS 81 stereo surfaces, polarity, borders, shear, 2D bypass\n";
}
static void warp(){
    int folded=0,old=0;
    Disparity filter;
    for(int w:{320,384,512})for(int level:{1,2,3})for(int scale:{8000,10000,12500})
      for(float space:{1.f,1.35f}){
        vector<float> z(4*w,0.f);
        for(int i=0;i<w;i++){
            z[i]=i>w/3&&i<2*w/3?1.f:0.f;
            z[w+i]=float(i)/(w-1);
            z[2*w+i]=(i%7<2)?.94f:.07f;
        }
        float shift=eyeShift(level,scale);
        auto d=filter.prepare(z.data(),w,4,shift,16.f/9,space);
        // Enhanced depth is intentionally capped to a safe physical cone.
        // The monotone foreground/background polarity remains the contract.
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        assert(d[w/2]>.5f&&d[w/2]<=.5f+halfLimit+1.e-4f);
        assert(d[w/5]<=.5f&&d[w/5]>=.5f-halfLimit-1.e-4f);
        for(int y=0;y<4;y++)for(int i=1;i<w;i++){
            int n=y*w+i;
            assert(d[n]>=0&&d[n]<=1.f&&std::isfinite(d[n]));
            if(y==3)assert(d[n]==.5f);
            float slope=std::abs(d[n]-d[n-1])*shift*w;
            if(slope>=1)folded++;
            assert(slope<.4201f);
            if(std::abs(z[n]-z[n-1])*shift*w>=1)old++;
        }
    }
    assert(folded==0&&old>0);
    std::cout<<"PASS 27 depth/strength/baseline cases, synthetic inversions (same shift): "<<old<<" raw, "<<folded<<" bounded\n";
}
static void multiQuadGeometry(){
    assert(HIDDEN==0&&BAR==1&&BROWSE==6&&BROWSE_HOME==8);
    assert(THEATER_DUAL==9&&THEATER_SINGLE==10);
    assert(BROWSE_ROWS==1344&&BROWSE_ASPECT==float(BROWSE_ROWS)/float(PW));
    assert(BROWSE_ASPECT==7.f/8.f);
    assert(PLAYLIST_W==420&&PLAYLIST_H==820&&SETTINGS_W==420&&SETTINGS_H==820);
    assert(IPD_TRACK==197&&EDGE_FADE_TRACK==198&&SPACE_DEPTH_TRACK==199&&PLAYLIST_SCROLL_EVENT==193);
    assert(isTheaterKind(THEATER_DUAL)&&isTheaterKind(THEATER_SINGLE)&&!isTheaterKind(BAR));
    assert(isDualPaneKind(THEATER_DUAL)&&!isDualPaneKind(THEATER_SINGLE));
    assert(!isTallPanel(LIST)&&isTallPanel(BROWSE)&&isTallPanel(BROWSE_HOME));
    assert(panelRows(THEATER_DUAL)==PH&&panelRows(THEATER_SINGLE)==PH);
    assert(panelPixels(2400,THEATER_DUAL)==1000&&panelPixels(2400,BROWSE)==2100&&panelRows(BROWSE_HOME)==BROWSE_ROWS);
    assert(panelPixels(1920,BROWSE)==1680&&panelPixels(2880,BROWSE)==2520);
    for(int k:{BAR,TOOLS,DISPLAY,HIDDEN,THEATER_DUAL,THEATER_SINGLE})
        assert(windowSpec(k).filmVisible);
    for(int k:{BROWSE_HOME,BROWSE,LIST,CALIBRATION,LOADING})
        assert(!windowSpec(k).filmVisible);
    assert(windowSpec(THEATER_DUAL).hasSettings&&windowSpec(THEATER_SINGLE).hasSettings);
    for(int k:{BAR,TOOLS,DISPLAY,HIDDEN,BROWSE,BROWSE_HOME,LIST})
        assert(!windowSpec(k).hasSettings);

    const XrPosef origin{{0,.173648f,0,.984808f},{.35f,1.4f,-.2f}};
    const WindowPlacement film{.42f,-.18f,3.4f,5.6f};
    float plW=0,plH=0;playlistDimensions(film.width,plW,plH);
    assert(plH==film.width*(9.f/16.f));
    assert(std::abs(plW*(float(PLAYLIST_H)/float(PLAYLIST_W))-plH)<1e-4f);
    auto plPlane=playlistPose(origin,film),setPlane=settingsPose(origin,film),dPlane=dockPose(origin,film);
    auto localOf=[&](const XrPosef& pose){
        return rotate(inverse(origin.orientation),add(pose.position,mul(origin.position,-1)));
    };
    const float gap=.04f*plH;
    auto plLocal=localOf(plPlane);
    const float expectedX=film.x-.5f*film.width-gap-.5f*plW;
    assert(std::abs(plLocal.x-expectedX)<1e-4f&&std::abs(plLocal.y-film.y)<1e-4f);
    assert(std::abs(plLocal.z+film.distance)<1e-4f);
    assert(std::abs(plH-film.width*9.f/16.f)<1e-5f); // exact equal height with film pane
    auto setLocal=localOf(setPlane);
    const float expectedSetX=film.x+.5f*film.width+gap+.5f*plW;
    assert(std::abs(setLocal.x-expectedSetX)<1e-4f&&std::abs(setLocal.y-film.y)<1e-4f);
    assert(std::abs(setLocal.z+film.distance)<1e-4f);
    assert(std::abs((plLocal.x-film.x)+(setLocal.x-film.x))<1e-4f); // mirror symmetry around film.x
    auto dLocal=localOf(dPlane);
    const float filmH=film.width*(9.f/16.f);
    assert(std::abs(dLocal.x-film.x)<1e-4f); // dock centered with film
    assert(std::abs(dLocal.y-(film.y-.5f*filmH-.14f*filmH))<1e-4f);
    assert(std::abs(dLocal.z+(film.distance-.06f))<1e-4f);

    const vector<Target> plTargets{{11,20,30,200,210},{12,20,260,200,440}};
    const vector<Target> setTargets{{31,20,30,200,210},{32,20,260,200,440}};
    const vector<Target> dTargets{{21,50,40,700,600},{22,800,60,1480,580}};
    for(float yaw:{-.9f,0.f,1.05f}){
        XrPosef head{{0,std::sin(yaw*.5f),0,std::cos(yaw*.5f)},{.1f,1.6f,.3f}};
        auto start=add(head.position,rotate(head.orientation,{-.2f,-.25f,-.3f}));
        auto castRect=[&](const XrPosef& plane,float lw,float lh,float pw,float x,float y,int expected,
                          const vector<Target>& targets){
            const float s=lw/pw;
            auto world=add(plane.position,rotate(plane.orientation,{(x-lw*.5f)/s,(lh*.5f-y)/s,0.f}));
            auto d=add(world,mul(start,-1));
            Ray r;r.projectRect(plane,start,mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z)),targets,lw,lh,pw);
            assert(r.visible&&r.inside&&std::abs(r.x-x)<.02f&&std::abs(r.y-y)<.02f&&r.hit.id==expected);
            ++rays;
        };
        for(auto& b:plTargets){
            castRect(plPlane,PLAYLIST_W,PLAYLIST_H,plW,(b.left+b.right)*.5f,(b.top+b.bottom)*.5f,b.id,plTargets);
            castRect(plPlane,PLAYLIST_W,PLAYLIST_H,plW,b.left+1,b.top+1,b.id,plTargets);
            castRect(plPlane,PLAYLIST_W,PLAYLIST_H,plW,b.right-1,b.bottom-1,b.id,plTargets);
        }
        for(auto& b:setTargets){
            castRect(setPlane,SETTINGS_W,SETTINGS_H,plW,(b.left+b.right)*.5f,(b.top+b.bottom)*.5f,b.id,setTargets);
            castRect(setPlane,SETTINGS_W,SETTINGS_H,plW,b.left+1,b.top+1,b.id,setTargets);
            castRect(setPlane,SETTINGS_W,SETTINGS_H,plW,b.right-1,b.bottom-1,b.id,setTargets);
        }
        for(auto& b:dTargets){
            castRect(dPlane,PW,PH,film.width,(b.left+b.right)*.5f,(b.top+b.bottom)*.5f,b.id,dTargets);
            castRect(dPlane,PW,PH,film.width,b.left+1,b.top+1,b.id,dTargets);
            castRect(dPlane,PW,PH,film.width,b.right-1,b.bottom-1,b.id,dTargets);
        }
        // Just outside the physical playlist and dock quads.
        for(auto xy:vector<std::pair<float,float>>{{-2,410},{float(PLAYLIST_W+2),410},{210,-2},{210,float(PLAYLIST_H+2)}}){
            const float s=PLAYLIST_W/plW;
            auto world=add(plPlane.position,rotate(plPlane.orientation,{(xy.first-210.f)/s,(410.f-xy.second)/s,0.f}));
            auto d=add(world,mul(start,-1));
            Ray r;r.projectRect(plPlane,start,mul(d,1.f/std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z)),plTargets,PLAYLIST_W,PLAYLIST_H,plW);
            assert(!r.inside);
        }
    }
    std::cout<<"PASS multi-quad WindowSpec, equal-height playlist/dock placement, arbitrary-aspect ray projection\n";
}
static void curvedFilmProjection(){
    const WindowPlacement film{0,0,3.1f,5.2f};
    const XrPosef origin{{0,0,0,1},{0,0,0}};
    const XrPosef filmPose=film.pose(origin);
    const float logicalH=float(videoHeight(PW));
    const CurvedScreenSpec spec=computeCurvedScreen(film.width,film.distance,float(PW)/logicalH);

    Ray centerRay;
    centerRay.projectCylinder(filmPose,film.width,film.distance,{0,0,0},{0,0,-1},{},PW,logicalH);
    assert(centerRay.visible&&centerRay.inside);
    assert(std::abs(centerRay.x-PW*.5f)<1e-3f&&std::abs(centerRay.y-logicalH*.5f)<1e-3f);

    for(float fraction:{-.8f,-.4f,.35f,.85f}){
        const float theta=fraction*spec.centralAngle*.5f;
        const XrVector3f onArc{spec.radius*std::sin(theta),0.f,-film.distance+spec.radius*(1.f-std::cos(theta))};
        const XrVector3f from{0,.05f,.2f};
        auto d=add(onArc,mul(from,-1.f));
        const float len=std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z);
        Ray r;r.projectCylinder(filmPose,film.width,film.distance,from,mul(d,1.f/len),{},PW,logicalH);
        const float expectedX=(.5f+theta/spec.centralAngle)*PW;
        assert(r.visible&&r.inside);
        assert(std::abs(r.x-expectedX)<.05f&&std::abs(r.y-logicalH*.5f)<.05f);
        Ray flat;flat.projectRect(filmPose,from,mul(d,1.f/len),{},PW,logicalH,film.width);
        assert(flat.visible&&std::abs(flat.x-r.x)>1.f);
        ++rays;
    }

    for(float outside:{-1.3f,1.3f}){
        const float theta=outside*spec.centralAngle*.5f;
        const XrVector3f onArc{spec.radius*std::sin(theta),0.f,-film.distance+spec.radius*(1.f-std::cos(theta))};
        Ray r;r.projectCylinder(filmPose,film.width,film.distance,{0,0,0},mul(onArc,1.f/std::sqrt(onArc.x*onArc.x+onArc.z*onArc.z)),{},PW,logicalH);
        assert(r.visible&&!r.inside);
        ++rays;
    }
    Ray back;back.projectCylinder(filmPose,film.width,film.distance,{0,0,0},{0,0,1},{},PW,logicalH);
    assert(!back.visible&&!back.inside);

    auto aimDir=[](float yaw){
        return XrQuaternionf{0,std::sin(yaw*.5f),0,std::cos(yaw*.5f)};
    };
    Replay curved;curved.g.film=film;curved.hand[0].valid=true;curved.hand[0].pose={{0,0,0,1},{0,0,0}};
    curved.g.update(curved,origin,curved.screen,THEATER_SINGLE,{},-1,-1,0,{},false,false,{},false,true);
    assert(curved.g.rays[0].visible&&curved.g.rays[0].inside);
    assert(std::abs(curved.g.rays[0].x-PW*.5f)<.5f);
    assert(std::abs(curved.g.rays[0].y-logicalH*.5f)<.5f);
    curved.hand[0].pose.orientation=aimDir(.35f);
    curved.g.update(curved,origin,curved.screen,THEATER_SINGLE,{},-1,-1,0,{},false,false,{},false,true);
    assert(curved.g.rays[0].visible&&curved.g.rays[0].inside&&curved.g.rays[0].x<PW*.5f);
    curved.hand[0].pose.orientation=aimDir(-1.4f);
    curved.g.update(curved,origin,curved.screen,THEATER_SINGLE,{},-1,-1,0,{},false,false,{},false,true);
    assert(!curved.g.rays[0].inside);

    Replay flatR;flatR.g.film=film;flatR.hand[0].valid=true;flatR.hand[0].pose={{0,0,0,1},{0,0,0}};
    flatR.g.update(flatR,origin,flatR.screen,THEATER_SINGLE,{},-1,-1,0,{},false,false,{},false,false);
    assert(flatR.g.rays[0].visible&&std::abs(flatR.g.rays[0].x-PW*.5f)<1e-3f);

    for(int kind:{BAR,HIDDEN}){
        Replay barR;barR.g.film=film;barR.hand[1].valid=true;barR.hand[1].pose={{0,0,0,1},{0,0,0}};
        barR.g.update(barR,origin,barR.screen,kind,{},-1,-1,0,{},false,false,{},false,true);
        assert(barR.actions.empty());
    }
    std::cout<<"PASS curved film cylinder ray projection, arc offsets, outside-arc miss, curved Gestures update\n";
}
int main(int argc,char** argv){
    manipulate();warp();stereoSurface();replay();multiQuadGeometry();curvedFilmProjection();
    std::ifstream input(argc>1?argv[1]:"build/targets-v050.txt");
    if(!input&&argc==1)input.open("player/build/targets-v050.txt");
    assert(input.good());
    std::string line;
    int sets=0;
    while(std::getline(input,line)){
        std::istringstream ss(line);
        vector<Target> boxes;
        Target box{};
        while(ss>>box.id>>box.left>>box.top>>box.right>>box.bottom)boxes.push_back(box);
        assert(!boxes.empty());
        simulate(BROWSE,boxes);
        simulate(BROWSE_HOME,boxes);
        simulate(BROWSE,boxes,{-.22f,.26f,1.55f,1.65f});
        simulate(BROWSE,boxes,{.7f,-.44f,3.65f,4.85f});
        ++sets;
    }
    assert(sets>=22);
    std::ifstream cinema("build/cinema-targets-v050.txt");
    if(!cinema)cinema.open("player/build/cinema-targets-v050.txt");
    assert(cinema.good());
    for(int kind:{BAR,TOOLS}){
        assert(std::getline(cinema,line));
        std::istringstream ss(line);
        vector<Target> boxes;
        Target b{};
        while(ss>>b.id>>b.left>>b.top>>b.right>>b.bottom)boxes.push_back(b);
        assert(boxes.size()==(kind==BAR?8:22)); // Includes separate motion and display rows.
        if(kind==TOOLS)for(int id:{160,161,162,175,176})
            assert(std::count_if(boxes.begin(),boxes.end(),[&](const Target& t){return t.id==id;})==1);
        simulate(kind,boxes);
    }
    // Screen editor in Hud.screen, including the playback refresh row.
    simulate(DISPLAY,{{1920,306,134,672,210},{2400,691,134,1057,210},{2880,1076,134,1442,210},
                      {111,306,258,416,328},{116,441,260,1157,326},{112,1180,258,1290,328},
                      {113,306,342,416,412},{117,441,344,1157,410},{114,1180,342,1290,412},
                      {182,306,426,672,494},{183,691,426,1057,494},{184,1076,426,1442,494},
                      {107,94,525,279,599},{115,986,525,1180,599},{106,1194,525,1444,599}});
    for(int kind:{BAR,LIST,CALIBRATION,TOOLS}){
        simulate(kind,{{1,40,10,1496,90},{2,76,469,248,545},{3,1292,469,1456,545},
                       {4,70,352,1466,411},{5,1060,535+15,1440,626}});
    }
    std::cout<<"PASS native geometry: "<<sets<<" distinct browse layouts, 5 HUD modes, "<<rays<<" projected test rays\n";
}



