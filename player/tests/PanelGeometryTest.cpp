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
    const float h=w*(browse?3.f/4.f:5.f/12.f);
    const int rows=browse?BROWSE_ROWS:640;
    for(int eye:{1920,2400,2880}){
        assert(panelPixels(eye,kind)==(browse?eye*3/4:eye*5/12));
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
            const float aspect=film?9.f/16.f:3.f/4.f;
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
int main(int argc,char** argv){
    manipulate();warp();stereoSurface();replay();
    assert(argc==2);
    std::ifstream input(argv[1]);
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
    for(int kind:{BAR,TOOLS}){
        assert(std::getline(cinema,line));
        std::istringstream ss(line);
        vector<Target> boxes;
        Target b{};
        while(ss>>b.id>>b.left>>b.top>>b.right>>b.bottom)boxes.push_back(b);
        assert(boxes.size()==(kind==BAR?8:19)); // 3 legacy depth tiers + 3 subtitle targets
        simulate(kind,boxes);
    }
    for(int kind:{BAR,LIST,CALIBRATION,DISPLAY,TOOLS}){
        simulate(kind,{{1,40,10,1496,90},{2,76,469,248,545},{3,1292,469,1456,545},
                       {4,70,352,1466,411},{5,1060,535+15,1440,626}});
    }
    std::cout<<"PASS native geometry: "<<sets<<" distinct browse layouts, 5 HUD modes, "<<rays<<" projected test rays\n";
}



