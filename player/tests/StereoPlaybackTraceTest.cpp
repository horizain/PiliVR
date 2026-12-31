// Reconstruct depth availability and submission identities from a monotonic event stream.
// No sleeps, GL, model weights or private media are needed. Timestamps are nanoseconds.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include "async_depth.h"

namespace {
using Key = std::pair<int64_t,int64_t>;
using Values = std::array<int64_t,8>;
struct Request {
    int64_t pts, captured;
    bool started=false, ready=false;
};
void check(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(why);
}
void replay(std::istream& in) {
    std::map<Key,Request> requests;
    std::map<int64_t,Values> produced;
    int64_t last=0, lastXR=0, lastGen=0, selectedPts=0, selectedWeight=-1;
    int selected=0, received=0, flat=0, inputs=0, xr=0, expired=0, missing=0, outputs=0;
    int64_t firstFlat=-1, initial=0;
    std::string line;
    while(std::getline(in,line)){
        std::istringstream s(line);
        int64_t t=0;
        std::string code,extra;
        Values x{};
        check((s>>t>>code) && t>=last,"disordered event clock");
        last=t;
        for(auto& value:x) check(bool(s>>value),"truncated event");
        check(!(s>>extra),"unexpected columns");
        const Key key{x[0],x[1]};
        if(code=="G"){
            check(x[0]>lastGen,"generation not advanced");
            lastGen=x[0];
        }else if(code=="L"){
            if(!initial) initial=t;
            ++inputs;
        }else if(code=="J"){
            check(lastGen==x[0] && x[3]<=t,"bad capture time or generation");
            check(requests.emplace(key,Request{x[2],x[3]}).second,"duplicate request");
        }else if(code=="B" || code=="D"){
            auto& r=requests.at(key);
            check(r.pts==x[2] && r.captured==x[code=="B"?3:4],"request identity changed");
            if(code=="B"){
                check(!r.started,"duplicate start");
                r.started=true;
            }else{
                check(r.started && !r.ready,"completion without start");
                r.ready=x[3]!=0;
            }
        }else if(code=="S"){
            pilivr::DepthFrame d;
            d.ok=x[4]&2;
            d.w=518; d.h=294; d.pts=x[5]; d.capturedNs=x[6];
            if(d.ok){
                auto& r=requests.at({x[2],x[3]});
                check(r.ready && r.pts==d.pts && r.captured==d.capturedNs,"selected unavailable depth");
                // A staged cut can consume its held image just before the new generation starts.
                check(x[2]==lastGen || ((x[4]&8) && x[2]+1==lastGen),"wrong shot");
                if(x[4]&1)++received;
            }
            float age=0;
            auto w=pilivr::DepthTimeline::weight(d,518,294,x[0],x[1],x[4]&4,age);
            selectedWeight=std::llround(w*1e6);
            check(x[1]<=t && std::abs(selectedWeight-x[7])<=1,"depth weight differs");
            selectedPts=x[0];
            ++selected;
            expired+=!w && d.ok;
            missing+=!d.ok;
        }else if(code=="R"){
            check(x[0]==selectedPts && std::abs(selectedWeight-x[7])<=1,"render used wrong selection");
            check(x[2] || selectedWeight>0,"stereo without depth");
            if(x[2]){
                ++flat;
                if(firstFlat<0 && t-initial>=3350000000LL)firstFlat=x[0];
            }
            ++outputs;
        }else if(code=="P"){
            check(produced.emplace(x[0],x).second && t>=x[5],"invalid publish");
        }else if(code=="X"){
            check(x[0]>lastXR && produced.at(x[0])==x,"XR submission differs from publish");
            ++xr;
            lastXR=x[0];
        }else throw std::runtime_error("unknown event");
    }
    check(inputs && selected && outputs && xr,"trace missing required events");
    std::cout<<"inputs="<<inputs<<" selections="<<selected<<" fresh="<<received
             <<" expired="<<expired<<" missing="<<missing<<" sources="<<outputs
             <<" flat="<<flat<<" firstSteadyFlatPts="<<firstFlat<<" xr="<<xr<<"\n";
}
constexpr const char* sample=R"(1 G 1 0 0 0 0 0 0 0
2 L 10 10 1 1 1 0 0 0
3 J 1 1 10 2 0 1 0 0
4 B 1 1 10 2 0 0 0 0
5 D 1 1 10 1 2 0 0 0
6 S 10 6 1 1 3 10 2 1000000
7 R 10 2 0 0 0 0 10 1000000
8 P 1 10 1 1 1 2 0 0
9 X 1 10 1 1 1 2 0 0
200000010 L 200000020 200000020 2 1 1 0 0 0
200000011 S 200000020 200000011 1 1 2 10 2 0
200000012 R 200000020 200000010 1 0 0 0 10 0
)";
}
int main(int argc,char** argv) try {
    if(argc==2){
        std::ifstream in(argv[1]);
        check(in.good(),"trace unavailable");
        replay(in);
        return 0;
    }
    check(argc==1,"expected optional trace path");
    std::istringstream ok(sample);
    replay(ok);
    for(const auto& err:std::vector<std::pair<std::string,std::string>>{
            {"5 D","5 B"},{"2 1000000","2 0"},{"9 X 1 10","9 X 1 12"},
            {"6 S","6 G 2 0 0 0 0 0 0 0\n6 S"},{"1 1 3 10 2","1 1 3 10 4"}}){
        std::string s(sample);
        s.replace(s.find(err.first),err.first.size(),err.second);
        std::istringstream bad(s);
        try{replay(bad);}catch(const std::exception&){continue;}
        throw std::runtime_error("corrupted trace accepted");
    }
    std::cout<<"PASS playback trace controls\n";
    return 0;
}catch(const std::exception& e){
    std::cerr<<"Trace rejected: "<<e.what()<<"\n";
    return 1;
}
