// Offline-only: use the player's shading, screen window and audit passes with
// explicit inverse sampling coordinates. No Android entry points.
#include "Da2Sbs.cpp"
#include <array>

namespace {
constexpr int W=1920,H=1080,SW=2*W;
constexpr float pixel=192.f/65535.f;
constexpr float gx=Disparity::kLipDx;
constexpr float expand=gx/(1.f+gx), compress=gx/(1.f-gx);
constexpr float vertical=Disparity::kLipDy/(1.f-gx);

GLuint mapped(const char* src){
    std::string s(src);
    const auto first=s.find("float finalX = p.x");
    const auto last=s.find("float clampedX =",first);
    require(first!=std::string::npos && last!=std::string::npos,"Update layer shader anchors");
    s.replace(first,last-first,R"glsl(
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    pixel.y=textureSize(depthMap,0).y-1-pixel.y;
    float du=texelFetch(depthMap,pixel,0).r/float(textureSize(movie,0).x);
    float finalX=p.x+du,finalY=p.y,finalDisp=du/s;
    )glsl");
    return program(s.c_str());
}

struct Edge {
    float x, nearD, farD, weight;
    int sign;  // +1 = foreground on the right
};

float ramp(float v){
    v=std::clamp(v,0.f,1.f);
    return v*v*(3.f-2.f*v);
}

// Locate a depth discontinuity, retaining both plateaux. A broad ramp or a
// fine line with no evidence for a background on both sides stays in E4.
std::vector<Edge> split(const float* d,const float* anchors,int count,int y){
    constexpr int r=12;
    std::vector<Edge> edges;
    for(int x=72;x<W-72;x++){
        const float span=d[x+r]-d[x-r];
        if(std::abs(span)<4) continue;
        const int sign=span>0?1:-1;
        if(std::abs(span)<std::abs(d[x+r-1]-d[x-r-1]) ||
           std::abs(span)<=std::abs(d[x+r+1]-d[x-r+1])) continue;
        float a=0,b=0;
        for(int k=16;k<=24;k++){
            a+=d[x-sign*k]/9; b+=d[x+sign*k]/9;
        }
        const float gap=b-a;
        if(gap<4) continue;
        const float half=.5f*(a+b);
        // Interpolate the half-height position on the frozen 518 surface.
        int p=x-r;
        while(p<x+r && sign*(d[p+1]-half)<0) ++p;
        if(p==x+r || sign*(d[p]-half)>0 || std::abs(d[p+1]-d[p])<1.e-5f) continue;
        float center=p+(half-d[p])/(d[p+1]-d[p]);
        const float contamination=std::abs(d[x+sign*26]-b)+std::abs(d[x-sign*26]-a);
        float confidence=ramp((gap-4)/6)*ramp((std::abs(span)/gap-.4f)/.4f)
                         *(1-ramp(contamination/gap));
        if(confidence<.01f) continue;
        if(!edges.empty() && center-edges.back().x<24){
            if(gap*confidence <= (edges.back().nearD-edges.back().farD)*edges.back().weight) continue;
            edges.pop_back();
        }
        // Optional diagnostic only: supply a few RGB silhouette locations.
        // Never infer depth from the annotations or use them in automatic mode.
        for(int j=0;j<count;j++){
            const float* mark=anchors+3*j;
            if(int(mark[2])==sign && std::abs(mark[0]-center)<28.f)
                center+=ramp(1-std::abs(mark[1]-y)/24.f)*(mark[0]-center);
        }
        edges.push_back({center,b,a,confidence,sign});
    }
    return edges;
}

// Construct a foreground-first piecewise projection. t is signed distance
// from the projected foreground contour. On the newly visible side stretch
// the closest background strip, never blend two RGB surfaces.
float sample(const Edge& edge,int eye,float x,bool guarded){
    const float gap=edge.nearD-edge.farD;
    const float t=edge.sign*(x-edge.x-eye*edge.nearD);
    if(t>=0) return -eye*edge.nearD;
    const bool reveal=eye*edge.sign>0;
    // On the hidden side, a hard z-composite skips a strip of source pixels.
    // The guarded variant absorbs this jump on the background side.
    const float amount=reveal ? std::min(gap,-t*expand) :
                        guarded ? std::min(gap,-t*compress) : gap;
    return -eye*(edge.nearD-amount);
}

// Continuous envelope of inverse offsets. Combining the upper and lower
// envelopes cannot break a bound already imposed in the other dimension.
void sweep(float* hi,float* lo,int n,int stride,float down,float up){
    for(int i=stride;i<n*stride;i+=stride){
        hi[i]=std::max(hi[i],hi[i-stride]-down);
        lo[i]=std::min(lo[i],lo[i-stride]+up);
    }
    for(int i=(n-2)*stride;i>=0;i-=stride){
        hi[i]=std::max(hi[i],hi[i+stride]-up);
        lo[i]=std::min(lo[i],lo[i+stride]+down);
    }
}

void constrain(float* coord){
    std::vector<float> hi(coord,coord+SW*H);
    for(int y=0;y<H;y++)for(int j=0;j<2;j++){
        int i=SW*y+W*j;
        sweep(hi.data()+i,coord+i,W,1,expand,compress);
    }
    for(int x=0;x<SW;x++) sweep(hi.data()+x,coord+x,H,SW,vertical,vertical);
    for(int i=0;i<SW*H;i++) coord[i]=.5f*(coord[i]+hi[i]);
}
}

extern "C" int startLayers() try{
    require(startReplay(518,294,W,1)==0,"Replay setup");
    auto& r=*replay;
    glDeleteProgram(r.mainProgram);glDeleteProgram(r.diagnostic);
    r.mainProgram=mapped(stereo2dSrc);
    r.diagnostic=mapped(auditSrc);
    glDeleteTextures(1,&r.zip.depth);
    r.zip.depth=makeTexture(SW,H,GL_R32F);
    return 0;
}catch(const std::exception& e){LOGE("%s",e.what());return -1;}

// pre is the remapped, pre-limit E4 surface resized to the source grid.
// The reference inverse map also supplies the unchanged parts of each eye.
extern "C" int layerPlan(const float* pre,const uint16_t* ref,float shift,float conv,
                         const float* marks,int count,float* coord,int* stats) try{
    require(shift>0 && std::isfinite(shift) && std::isfinite(conv),"Invalid stereo parameters");
    std::array<float,W> d{},hard{},weight{},near{};
    std::fill_n(stats,6,0);
    for(int y=0;y<H;y++){
        for(int x=0;x<W;x++)
            d[x]=W*shift*comfortableDisparityOffset(pre[y*W+x]-.5f-conv,shift);
        auto edges=count<0?std::vector<Edge>{}:split(d.data(),marks,count,y);
        stats[0]+=int(edges.size());
        for(int j=0;j<2;j++){
            int eye=j?-1:1,at=y*SW+j*W;
            for(int x=0;x<W;x++) hard[x]=coord[at+x]=(ref[at+x]-32767.5f)*pixel;
            weight.fill(0);
            near.fill(-100);
            for(const auto& e:edges){
                const float center=e.x+eye*e.nearD;
                const float gap=e.nearD-e.farD;
                const float band=gap/(e.sign*eye>0?expand:compress);
                const float radius=band+32;
                for(int x=std::max(48,int(center-radius));x<std::min(W-48,int(center+radius+1));x++){
                    float t=e.sign*(x-center);
                    float a=e.weight*ramp((t+band+32)/32)*ramp((38-t)/24)
                             *ramp((std::min(x,W-1-x)-48)/40.f);
                    if(a<=0) continue;
                    // Resolve overlapping strips without summing displacements.
                    if(a<weight[x] || (a==weight[x] && e.nearD<=near[x]))continue;
                    near[x]=e.nearD;
                    weight[x]=a;
                    const float old=(ref[at+x]-32767.5f)*pixel;
                    hard[x]=old+a*(sample(e,eye,x,false)-old);
                    coord[at+x]=old+a*(sample(e,eye,x,true)-old);
                }
            }
            for(int x=1;x<W;x++){
                stats[1]+=weight[x]>.5f;
                float step=1+hard[x]-hard[x-1];
                stats[2]+=step<-.005f;
                stats[3]+=step<.5f || step>2.f;
            }
        }
    }
    constrain(coord);
    for(int i=0;i<SW*H;i++){
        const float old=(ref[i]-32767.5f)*pixel;
        stats[4]+=std::abs(coord[i]-old)>1;
        stats[5]+=std::abs(coord[i]-old)>8;
    }
    return 0;
}catch(const std::exception& e){LOGE("%s",e.what());return -1;}

extern "C" int drawLayers(const uint8_t* rgb,const float* coords,float shift,
                          uint8_t* pixels,uint8_t* audit) try{
    auto& r=*replay;
    r.source.upload(rgb);
    glBindTexture(GL_TEXTURE_2D,r.zip.depth);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,SW,H,GL_RED,GL_FLOAT,coords);
    r.draw(shift,0,pixels,audit);
    return 0;
}catch(const std::exception& e){LOGE("%s",e.what());return -1;}
