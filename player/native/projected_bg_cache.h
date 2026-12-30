#pragma once
#include <GLES3/gl31.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace pilivr {

struct ProjectedBgInputs {
    GLuint rgb=0,layeredDepth=0,overlayMask=0,reverseFlow=0;
    int rgbW=0,rgbH=0,depthW=0,depthH=0;
    int64_t pts=-1; // nanoseconds
    bool reset=false,cut=false,ldi=false,realDepth=true,flowMatchesPair=false;
    // Normalized active image bounds, excluding decoder letterbox bars.
    std::array<float,4> active{0.f,0.f,1.f,1.f};
};

class ProjectedBgCache {
    GLuint bgColor[2]{},bgGeom[2]{},bgTime[2]{};
    GLuint fgSeeds=0,coarse[2]{},fgMask=0;
    GLuint pScene=0,pCoarse=0,pSpread=0,pMask=0;
    GLuint pRegistration=0,pUpdate=0,registration=0;
    int width=0,height=0,depthW=0,depthH=0;
    bool depthResolution=false;
    uint64_t generation=0;
    int64_t lastPts=-1,epochPts=-1;
    GLuint lastTick=0;
    bool hasPublished=false,resetPending=false;
    int activeSlot=0;
    int lastRgbW=0,lastRgbH=0,lastDepthW=0,lastDepthH=0;

    static constexpr char kHeader[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(binding=0) uniform highp sampler2D uRgb;
layout(binding=1) uniform highp sampler2D uLayeredDepth;
layout(binding=2) uniform highp sampler2D uPrevColor;
layout(binding=3) uniform highp sampler2D uPrevGeom;
layout(binding=4) uniform highp sampler2D uOverlayMask;
layout(location=0) uniform ivec2 uCacheSize;
layout(location=1) uniform vec4 uActive;
layout(location=2) uniform int uHasOverlay;
const int Bootstrap=0, Registered=1, InsufficientEvidence=2, MotionRejected=3, CutOrReset=4;
struct RegOut {
    float bgP55,regValid,regConf;
    int state,suspendCount;
    float sceneFar;
    int pad0,pad1;
};
layout(std430,binding=0) buffer Registration { RegOut reg; };

bool inActive(vec2 uv){
    return all(greaterThanEqual(uv,uActive.xy)) && all(lessThan(uv,uActive.zw));
}
bool isOverlay(vec2 uv){
    if(uHasOverlay==0)return false;
    ivec2 dims=textureSize(uOverlayMask,0);
    return texelFetch(uOverlayMask,clamp(ivec2(uv*vec2(dims)),ivec2(0),dims-1),0).r>0.0;
}
vec4 cameraDepthAt(ivec2 p,ivec2 dims){
    return texelFetch(uLayeredDepth,clamp(p,ivec2(0),dims-1),0);
}
bool validDepth(vec4 raw){
    return raw.a>1.5 && raw.b>=0.0 && raw.b<=1.0 && raw.g>=0.0 && raw.g<=1.0;
}
)glsl";

    static constexpr char kScene[]=R"glsl(
layout(local_size_x=16,local_size_y=16) in;
layout(location=3) uniform int uHasHistory;
layout(location=4) uniform int uForceReset;
shared uint hist[128];
shared uint count;

void main(){
    uint lane=gl_LocalInvocationIndex;
    if(lane<128u)hist[lane]=0u;
    if(lane==0u)count=0u;
    barrier();
    ivec2 dims=textureSize(uLayeredDepth,0);
    for(uint i=lane;i<576u;i+=256u){
        vec2 uv=(vec2(i%32u,i/32u)+0.5)/vec2(32.0,18.0);
        vec4 raw=cameraDepthAt(ivec2(uv*vec2(dims)),dims);
        if(!validDepth(raw) || !inActive(uv) || isOverlay(uv))continue;
        atomicAdd(hist[min(uint(raw.b*128.0),127u)],1u);
        atomicAdd(count,1u);
    }
    barrier();
    if(lane==0u){
        if(uHasHistory==0){
            reg.state=uForceReset!=0?CutOrReset:Bootstrap;
            reg.suspendCount=0;
            reg.regValid=0.0;
            reg.regConf=0.0;
        }
        uint farRank=(18u*count+99u)/100u,p55Rank=(55u*count+99u)/100u;
        reg.sceneFar=0.0;
        reg.bgP55=-1.0;
        uint n=0u;
        if(count>0u){
            for(int b=0;b<128;++b){
                n+=hist[b];
                if(n>=farRank){reg.sceneFar=float(b+1)/128.0;farRank=count+1u;}
                if(n>=p55Rank){reg.bgP55=float(b+1)/128.0;break;}
            }
        }
    }
}
)glsl";

    static constexpr char kCoarse[]=R"glsl(
layout(local_size_x=8,local_size_y=8) in;
layout(rgba8,binding=0) writeonly uniform highp image2D uSeedsOut;
layout(rgba16f,binding=1) writeonly uniform highp image2D uCoarseOut;
// Interleave the four cells so each rank iteration reads adjacent (depth, seed) pairs.
shared vec2 seedTile[64];

bool hasFarPair(ivec2 p,ivec2 dims,ivec2 stride,ivec2 lo,ivec2 hi,float nearDepth){
    float previous=2.0;
    for(int i=0;i<8;++i){
        p+=stride;
        if(any(lessThan(p,lo)) || any(greaterThanEqual(p,hi)))break;
        vec4 raw=cameraDepthAt(p,dims);
        vec2 uv=(vec2(p)+0.5)/vec2(dims);
        float d=validDepth(raw) && !isOverlay(uv)?raw.b:2.0;
        if(nearDepth>max(previous,d)+0.055)return true;
        previous=d;
    }
    return false;
}

vec2 depthAndSeed(ivec2 p,ivec2 dims){
    if(any(greaterThanEqual(p,dims)))return vec2(-1.0,0.0);
    vec2 uv=(vec2(p)+0.5)/vec2(dims);
    vec4 raw=cameraDepthAt(p,dims);
    if(!validDepth(raw) || !inActive(uv) || isOverlay(uv)){
        imageStore(uSeedsOut,p,vec4(0.0));
        return vec2(-1.0,0.0);
    }
    bool expanded=raw.g-raw.b>0.025;
    bool seed=expanded;
    if(!seed && raw.b>0.055){
        int rH=clamp(int(round(0.11*float(dims.x))),32,64);
        int rU=clamp(int(round(0.19*float(dims.y))),32,64);
        int sH=max(1,rH/8),sU=max(1,rU/8);
        ivec2 lo=ivec2(ceil(uActive.xy*vec2(dims)-0.5));
        ivec2 hi=ivec2(ceil(uActive.zw*vec2(dims)-0.5));
        bool left=hasFarPair(p,dims,ivec2(-sH,0),lo,hi,raw.b);
        bool right=hasFarPair(p,dims,ivec2(sH,0),lo,hi,raw.b);
        seed=left && right;
        if(!seed && (left || right))
            seed=hasFarPair(p,dims,ivec2(0,-sU),lo,hi,raw.b);
    }
    imageStore(uSeedsOut,p,vec4(float(seed),float(expanded),0.0,1.0));
    return vec2(raw.b,float(seed));
}

void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy),dims=textureSize(uLayeredDepth,0);
    ivec2 local=ivec2(gl_LocalInvocationID.xy);
    int cell=2*(local.y/4)+local.x/4;
    int index=4*(local.y%4)+local.x%4;
    vec2 cur=depthAndSeed(p,dims);
    seedTile[4*index+cell]=cur;
    barrier();
    if(any(greaterThanEqual(p,dims)))return;
    if(cur.x<0.0 && index!=0)return;

    // Rank candidates in parallel. Raster order breaks ties exactly as in
    // the stable sort, so only the lane for depths[n/2] writes a valid cell.
    int n=0,rank=0;
    float anchorLimit=reg.sceneFar+0.12;
    float seeds=0.0,anchors=0.0,compatibleSeeds=0.0;
    for(int i=0;i<16;++i){
        vec2 s=seedTile[4*i+cell];
        if(s.x<0.0)continue;
        ++n;
        rank+=int(s.x<cur.x || (s.x==cur.x && i<index));
        seeds+=s.y;
        anchors+=float(s.y<0.5 && s.x<=anchorLimit);
        compatibleSeeds+=float(s.y>=0.5 && abs(s.x-cur.x)<=0.045);
    }
    if(n==0){
        // Only the top-left lane remains for an entirely invalid cell.
        imageStore(uCoarseOut,p/4,vec4(0.0,-1.0,0.0,0.0));
    }else if(cur.x>=0.0 && rank==n/2){
        imageStore(uCoarseOut,p/4,vec4(seeds/float(n),cur.x,anchors/float(n),
                                      float(compatibleSeeds/float(n)>=0.25)));
    }
}
)glsl";

    static constexpr char kSpread[]=R"glsl(
layout(local_size_x=64) in;
layout(binding=9) uniform highp sampler2D uCoarse;
layout(rgba16f,binding=0) writeonly uniform highp image2D uCoarseOut;
layout(location=3) uniform int uVertical;

// One group stages a full row or column at player depth resolutions.
// Larger textures use segments with the same search halo.
const int span=48,segment=256;
shared vec4 line[segment+2*span];
shared uint hasSeed;

void main(){
    ivec2 dims=textureSize(uCoarse,0);
    ivec2 axis=uVertical!=0?ivec2(0,1):ivec2(1,0);
    int length=uVertical!=0?dims.y:dims.x;
    int first=int(gl_WorkGroupID.x)*segment;
    int start=max(0,first-span);
    int end=min(length,first+segment+span);
    int count=end-start;
    ivec2 origin=int(gl_WorkGroupID.y)*axis.yx;
    int lane=int(gl_LocalInvocationIndex);
    if(lane==0)hasSeed=0u;
    barrier();
    bool seeded=false;
    for(int i=lane;i<count;i+=64){
        vec4 cell=texelFetch(uCoarse,origin+(start+i)*axis,0);
        line[i]=cell;
        seeded=seeded || cell.a>=0.5;
    }
    if(seeded)atomicOr(hasSeed,1u);
    barrier();
    for(int x=first+lane;x<min(length,first+segment);x+=64){
        int at=x-start;
        vec4 cell=line[at];
        if(cell.g>=0.0 && cell.a<0.5){
            bool needsAnchor=cell.b<=0.5 && cell.g<=reg.sceneFar+0.155;
            if(hasSeed!=0u || needsAnchor){
                for(int side=-1;side<=1;side+=2){
                    float prev=cell.g;
                    for(int j=1;j<=span;++j){
                        int q=at+j*side;
                        if(q<0 || q>=count)break;
                        vec4 nb=line[q];
                        if(nb.g<0.0 || abs(nb.g-prev)>0.045 ||
                           nb.g<cell.g-0.055 || (nb.b>0.5 && nb.g<cell.g-0.030))break;
                        if(nb.a>0.5){
                            if(cell.g>=nb.g-0.045)cell.a=1.0;
                            break;
                        }
                        if(needsAnchor && nb.b>0.5 && nb.g<=reg.sceneFar+0.12 && abs(cell.g-nb.g)<=0.035)
                            cell.b=1.0;
                        prev=nb.g;
                    }
                    if(cell.a>0.5)break;
                }
            }
        }
        imageStore(uCoarseOut,origin+x*axis,cell);
    }
}
)glsl";

    static constexpr char kMask[]=R"glsl(
layout(local_size_x=8,local_size_y=8) in;
layout(binding=8) uniform highp sampler2D uSeeds;
layout(binding=9) uniform highp sampler2D uCoarse;
layout(rgba8,binding=0) writeonly uniform highp image2D uMaskOut;
// Negated minima let component-wise max reduce both ends of the depth range.
shared vec4 tile[144]; // 12x12: -depth, depth, foreground, expanded
shared vec4 rows[96];  //  8x12: -min3, max3, max5, anyForeground5

vec4 depthAndFg(ivec2 p,ivec2 dims){
    p=clamp(p,ivec2(0),dims-1);
    vec4 f=texelFetch(uSeeds,p,0);
    // Neither depth extremum can select an invalid neighbor over a valid one.
    if(f.a==0.0)return vec4(-2.0,-1.0,0.0,0.0);
    float d=cameraDepthAt(p,dims).b;
    vec4 cell=texelFetch(uCoarse,p/4,0);
    bool compatible=abs(d-cell.g)<=0.045;
    bool foreground=f.r>=0.5 || (compatible && cell.a>=0.5);
    bool unknown=d>reg.sceneFar+0.12 && !(compatible && cell.b>0.5);
    return vec4(-d,d,float(foreground || unknown),f.g);
}

void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy),dims=textureSize(uLayeredDepth,0);
    ivec2 local=ivec2(gl_LocalInvocationID.xy);
    ivec2 origin=p-local-2;
    for(int i=int(gl_LocalInvocationIndex);i<144;i+=64)
        tile[i]=depthAndFg(origin+ivec2(i%12,i/12),dims);
    barrier();
    for(int i=int(gl_LocalInvocationIndex);i<96;i+=64){
        int at=(i/8)*12+i%8+2;
        vec3 inner=max(tile[at-1].xyz,max(tile[at].xyz,tile[at+1].xyz));
        vec2 outer=max(inner.yz,max(tile[at-2].yz,tile[at+2].yz));
        rows[i]=vec4(inner.xy,outer);
    }
    barrier();
    if(any(greaterThanEqual(p,dims)))return;
    vec3 cur=tile[(local.y+2)*12+local.x+2].yzw;
    int at=(local.y+2)*8+local.x;
    vec4 inner=max(rows[at-8],max(rows[at],rows[at+8]));
    vec2 outer=max(inner.zw,max(rows[at-16].zw,rows[at+16].zw));
    // Only write exclusion uses the 5x5 moat. Mixed and architecture use 3x3.
    float lo=-inner.x,hi=inner.y;
    bool exclude=outer.y>=0.5 || outer.x-cur.x>=0.035;
    bool mixed=cur.z>=0.5 || hi-cur.x>=0.035;
    bool arch=cur.x>=0.0 && cur.y<0.5 && !mixed && hi-lo>=0.025;
    imageStore(uMaskOut,p,vec4(cur.y,float(exclude),float(mixed),float(arch)));
}
)glsl";

    static constexpr char kRegistration[]=R"glsl(
layout(local_size_x=16,local_size_y=16) in;
layout(binding=5) uniform highp sampler2D uReverseFlow;
layout(binding=6) uniform highp sampler2D uFgMask;
layout(location=3) uniform int uHasConsecutiveFlow;

shared uint errorHist[32];
shared uint counts[8];

vec2 gridUv(uint i){
    return (vec2(i%32u,i/32u)+0.5)/vec2(32.0,18.0);
}
float err2(vec3 d){return dot(d,d);}
vec3 rgbAt(vec2 uv){return textureLod(uRgb,uv,0.0).rgb;}

void main(){
    uint lane=gl_LocalInvocationIndex;
    if(lane<32u)errorHist[lane]=0u;
    if(lane<8u)counts[lane]=0u;
    barrier();

    ivec2 dims=textureSize(uLayeredDepth,0);
    for(uint i=lane;i<576u;i+=256u){
        vec2 uv=gridUv(i);
        ivec2 dp=ivec2(uv*vec2(dims));
        vec4 raw=cameraDepthAt(dp,dims);
        vec4 mask=texelFetch(uFgMask,dp,0);
        if(!validDepth(raw) || !inActive(uv) || isOverlay(uv) ||
           mask.r>=0.5 || mask.b>=0.5)continue;
        float lo=raw.b,hi=raw.b;
        for(int y=-1;y<=1;++y){
            for(int x=-1;x<=1;++x){
                float d=cameraDepthAt(dp+ivec2(x,y),dims).b;
                lo=min(lo,d);
                hi=max(hi,d);
            }
        }
        if(hi-lo>=0.025)continue;
        ivec2 cp=ivec2(uv*vec2(uCacheSize));
        vec4 prev=texelFetch(uPrevGeom,cp,0);
        if(prev.a<=0.1 || prev.g>=30.0 || prev.b>=0.012 || abs(raw.b-prev.r)>0.045)continue;

        vec2 invCache=1.0/vec2(uCacheSize);
        vec2 cacheUv=(vec2(cp)+0.5)*invCache;
        vec3 cur=rgbAt(cacheUv);
        vec3 prevCenter=texelFetch(uPrevColor,cp,0).rgb;
        float e2Max=err2(cur-prevCenter);
        float gradCur=0.0,gradPrev=0.0;
        const ivec2 neighbors[4]=ivec2[4](ivec2(-1,0),ivec2(1,0),ivec2(0,-1),ivec2(0,1));
        for(int n=0;n<4;++n){
            ivec2 nb=clamp(cp+neighbors[n],ivec2(0),uCacheSize-1);
            vec4 prevNbGeom=texelFetch(uPrevGeom,nb,0);
            if(prevNbGeom.a<=0.1 || prevNbGeom.g>=30.0 || prevNbGeom.b>=0.012 ||
               abs(prevNbGeom.r-prev.r)>0.045)continue;
            vec3 curNb=rgbAt((vec2(nb)+0.5)*invCache);
            vec3 prevNb=texelFetch(uPrevColor,nb,0).rgb;
            gradCur=max(gradCur,err2(curNb-cur));
            gradPrev=max(gradPrev,err2(prevNb-prevCenter));
            e2Max=max(e2Max,err2(curNb-prevNb));
        }
        float gradE2=max(gradCur,gradPrev);
        uint region=1u<<((i%32u)/8u+4u*((i/32u)/6u));
        atomicAdd(counts[1],1u);
        atomicOr(counts[2],region);
        // Bins 0..30 resolve the median below the registration threshold.
        atomicAdd(errorHist[min(uint(e2Max*(31.0/0.003)),31u)],1u);
        if(e2Max<0.020)atomicAdd(counts[3],1u);

        if(gradE2>0.004){
            atomicAdd(counts[4],1u);
            atomicOr(counts[5],region);
            if(e2Max<=0.56*max(gradE2,1e-4)+0.002)atomicAdd(counts[6],1u);
        }
        if(uHasConsecutiveFlow!=0){
            vec2 flow=textureLod(uReverseFlow,uv,0.0).rg;
            // QCOM vectors are in guide pixels, eight per flow texel.
            vec2 cacheFlow=flow*vec2(uCacheSize)/(8.0*vec2(textureSize(uReverseFlow,0)));
            if(all(lessThanEqual(abs(flow),vec2(128.0))) && dot(cacheFlow,cacheFlow)<=0.5625)
                atomicAdd(counts[7],1u);
        }
    }
    barrier();
    if(lane==0u){
        uint n=counts[1];
        reg.regValid=0.0;
        reg.regConf=0.0;
        bool rgbMoved=n>=32u && counts[3]*10u<9u*n;
        bool edgesMoved=counts[4]>=12u && counts[6]*2u<=counts[4];
        bool flowMoved=uHasConsecutiveFlow!=0 && n>=32u && counts[7]*2u<=n;
        if(rgbMoved || edgesMoved || flowMoved){
            reg.state=MotionRejected;
            reg.suspendCount=0;
            return;
        }
        if(n>=96u && bitCount(counts[2])>=6 && counts[4]>=12u && bitCount(counts[5])>=3){
            uint rank=n/2u+1u;
            for(int b=0;b<31;++b){
                if(rank<=errorHist[b]){
                    float medE2=float(b)*(0.003/31.0);
                    reg.state=Registered;
                    reg.regValid=1.0;
                    reg.regConf=clamp(1.0-medE2/0.003,0.35,1.0);
                    reg.suspendCount=0;
                    return;
                }
                rank-=errorHist[b];
            }
        }
        reg.suspendCount+=1;
        reg.state=reg.suspendCount<=3?InsufficientEvidence:MotionRejected;
        if(reg.state==MotionRejected)reg.suspendCount=0;
    }
}
)glsl";

    static constexpr char kUpdate[]=R"glsl(
layout(local_size_x=8,local_size_y=8) in;
layout(binding=6) uniform highp sampler2D uFgMask;
layout(binding=7) uniform highp usampler2D uPrevTime;
layout(rgba8,binding=0) writeonly uniform highp image2D uColorOut;
layout(rgba16f,binding=1) writeonly uniform highp image2D uGeomOut;
layout(r32ui,binding=2) writeonly uniform highp uimage2D uTimeOut;
layout(location=3) uniform uint uCurTick;
layout(location=4) uniform uint uLastTick;
layout(location=5) uniform float uFrameSec;

float ageFromTick(uint curTick,uint obsTick){
    return float((curTick-obsTick)&0xffffu)/128.0;
}

void observe(ivec2 at,out vec4 col,out vec4 geom,out uint tick){
    vec2 uv=(vec2(at)+0.5)/vec2(uCacheSize);
    ivec2 dims=textureSize(uLayeredDepth,0);
    ivec2 dp=clamp(ivec2(uv*vec2(dims)),ivec2(0),dims-1);
    vec4 raw=cameraDepthAt(dp,dims),mask=texelFetch(uFgMask,dp,0);
    float dCur=raw.b;
    bool depthOk=validDepth(raw) && inActive(uv),overlay=isOverlay(uv);
    bool eligible=depthOk && !overlay && mask.r<0.5 && mask.b<0.5;
    bool clean=eligible && mask.g<0.5 && mask.a<0.5;
    bool arch=eligible && mask.a>=0.5;
    col=vec4(0.0);
    geom=vec4(0.0,1000.0,0.0,0.0);
    tick=uCurTick;

    bool registered=reg.state==Registered,suspended=reg.state==InsufficientEvidence;
    if(!registered && !suspended){
        // A rejected scene starts fresh, just like bootstrap.
        if(clean || arch){
            col=vec4(textureLod(uRgb,uv,0.0).rgb,0.0);
            geom=vec4(dCur,0.0,0.0,arch?0.07:0.34);
        }
        return;
    }

    vec4 prev=texelFetch(uPrevGeom,at,0);
    vec3 prevRgb=texelFetch(uPrevColor,at,0).rgb;
    uint obs=texelFetch(uPrevTime,at,0).r;
    float age=ageFromTick(uCurTick,obs);
    // Preserve the single-frame diagnostic age to sub-tick precision.
    // All hold and quarantine decisions still use the integer observation clock.
    float displayAge=obs==uLastTick?uFrameSec:age;
    if(suspended){
        col=vec4(prevRgb,0.0);
        geom=vec4(prev.r,prev.g>=1000.0?prev.g:displayAge,prev.b,prev.a);
        tick=obs;
        return;
    }

    bool prevValid=prev.a>0.0 && prev.g<=30.0 && age<=30.0 && prev.b<0.012;
    float delta=dCur-prev.r;
    bool sameDepth=abs(delta)<=(arch?0.015:0.045);
    bool quarantine=prev.a<=0.1 && prev.b>=0.012 && prev.g<=1.5;
    if(quarantine && (age<1.5 || prev.g<1.5)){
        geom=vec4(0.0,displayAge,prev.b,0.0);
        tick=obs;
        return;
    }

    bool witness=eligible && prevValid && prev.a>=0.95 && abs(delta)<=0.035;
    bool canUpdate=clean || (arch && (!witness || mask.g<0.5));
    if(canUpdate && prevValid && sameDepth){
        vec3 cur=textureLod(uRgb,uv,0.0).rgb;
        vec3 residual=cur-prevRgb;
        float e2=dot(residual,residual),variance=mix(prev.b,e2,0.20);
        if(e2>0.12 || variance>0.012){
            geom=vec4(0.0,0.0,max(variance,0.02),0.0);
            return;
        }
        if(!arch || (e2<0.008 && variance<0.006)){
            float maturity=min(1.0,prev.a+(arch?0.07:0.34));
            float rgbRate=arch?(maturity>=0.95?0.25:0.15):(maturity>=0.95?0.55:0.50);
            float trust=reg.regConf*(1.0-smoothstep(0.004,0.025,e2));
            col=vec4(mix(prevRgb,cur,rgbRate),!arch || maturity>=0.95?trust:0.0);
            geom=vec4(mix(prev.r,dCur,arch?0.15:0.35),0.0,variance,maturity);
            return;
        }
    }else if(witness){
        vec3 residual=textureLod(uRgb,uv,0.0).rgb-prevRgb;
        float e2=dot(residual,residual);
        if(e2<0.020){
            col=vec4(prevRgb,reg.regConf*(1.0-smoothstep(0.004,0.025,e2)));
            geom=vec4(prev.r,0.0,prev.b,prev.a);
            return;
        }
    }else if((clean || arch) && (!prevValid || delta< -0.045)){
        col=vec4(textureLod(uRgb,uv,0.0).rgb,0.0);
        geom=vec4(dCur,0.0,0.0,arch?0.07:0.34);
        return;
    }

    bool hidden=depthOk && !overlay && (delta>0.045 || mask.r>=0.5);
    if(prevValid && (hidden ? age<=30.0 : !overlay && abs(delta)<=0.045 && age<1.0)){
        col=vec4(prevRgb,0.0);
        geom=vec4(prev.r,displayAge,prev.b,prev.a);
        tick=obs;
    }else if(prev.a>0.0 && hidden){
        // Retain the expiry age for diagnostics, with no reusable history.
        geom.g=displayAge;
    }
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(at,uCacheSize)))return;
    vec4 col,geom;
    uint tick;
    observe(at,col,geom,tick);
    imageStore(uColorOut,at,col);
    imageStore(uGeomOut,at,geom);
    imageStore(uTimeOut,at,uvec4(tick,0u,0u,0u));
}
)glsl";

    static GLuint compile(const char* body){
        GLuint shader=glCreateShader(GL_COMPUTE_SHADER);
        const char* parts[]={kHeader,body};
        glShaderSource(shader,2,parts,nullptr);
        glCompileShader(shader);
        GLint ok=0;
        glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        GLuint program=0;
        if(ok){
            program=glCreateProgram();
            glAttachShader(program,shader);
            glLinkProgram(program);
            glGetProgramiv(program,GL_LINK_STATUS,&ok);
            if(!ok){
                char log[2048]{};
                glGetProgramInfoLog(program,sizeof(log),nullptr,log);
                reportError(log);
                glDeleteProgram(program);
                program=0;
            }
        }else{
            char log[2048]{};
            glGetShaderInfoLog(shader,sizeof(log),nullptr,log);
            reportError(log);
        }
        glDeleteShader(shader);
        return program;
    }

    static void reportError(const char* log){
#ifdef LOGE
        LOGE("ProjectedBgCache: %s",log);
#else
        std::fprintf(stderr,"ProjectedBgCache: %s\n",log);
#endif
    }

    static void allocate(GLuint* tex,int count,GLenum format,GLint filter,int w,int h){
        glGenTextures(count,tex);
        for(int slot=0;slot<count;++slot){
            glBindTexture(GL_TEXTURE_2D,tex[slot]);
            glTexStorage2D(GL_TEXTURE_2D,1,format,w,h);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,filter);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,filter);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        }
        glBindTexture(GL_TEXTURE_2D,0);
    }

    void releaseTextures(){
        for(auto* pair:{bgColor,bgGeom,bgTime,coarse}){
            glDeleteTextures(2,pair);
            std::fill_n(pair,2,0);
        }
        glDeleteTextures(1,&fgSeeds);
        glDeleteTextures(1,&fgMask);
        fgSeeds=fgMask=0;
        width=height=depthW=depthH=0;
    }

    bool prepare(int w,int h,int dw,int dh){
        if(pUpdate && registration && w==width && h==height && dw==depthW && dh==depthH)return true;
        if(!pScene)pScene=compile(kScene);
        if(!pCoarse)pCoarse=compile(kCoarse);
        if(!pSpread)pSpread=compile(kSpread);
        if(!pMask)pMask=compile(kMask);
        if(!pRegistration)pRegistration=compile(kRegistration);
        if(!pUpdate)pUpdate=compile(kUpdate);
        if(!pScene || !pCoarse || !pSpread || !pMask || !pRegistration || !pUpdate)return false;
        if(!registration){
            glGenBuffers(1,&registration);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,registration);
            glBufferData(GL_SHADER_STORAGE_BUFFER,32,nullptr,GL_DYNAMIC_COPY);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        }
        if(w!=width || h!=height || dw!=depthW || dh!=depthH){
            releaseTextures();
            glActiveTexture(GL_TEXTURE0);
            allocate(bgColor,2,GL_RGBA8,GL_LINEAR,w,h);
            allocate(bgGeom,2,GL_RGBA16F,GL_NEAREST,w,h);
            allocate(bgTime,2,GL_R32UI,GL_NEAREST,w,h);
            allocate(&fgSeeds,1,GL_RGBA8,GL_NEAREST,dw,dh);
            allocate(&fgMask,1,GL_RGBA8,GL_NEAREST,dw,dh);
            allocate(coarse,2,GL_RGBA16F,GL_NEAREST,(dw+3)/4,(dh+3)/4);
            width=w;
            height=h;
            depthW=dw;
            depthH=dh;
        }
        return noGlErrors();
    }

    static bool noGlErrors(){
        bool ok=true;
        for(GLenum err;(err=glGetError())!=GL_NO_ERROR;){
            char log[64];
            std::snprintf(log,sizeof(log),"GL error 0x%x",unsigned(err));
            reportError(log);
            ok=false;
        }
        return ok;
    }

public:
    explicit ProjectedBgCache(bool atDepthResolution=false):depthResolution(atDepthResolution){}
    ProjectedBgCache(const ProjectedBgCache&)=delete;
    ProjectedBgCache& operator=(const ProjectedBgCache&)=delete;
    ~ProjectedBgCache(){release();}

    void reset(){
        // Allocation stays reusable. Registration cannot read either slot
        // until a new seed is published, even if both still contain old data.
        resetPending=resetPending || hasPublished;
        lastPts=epochPts=-1;
        lastTick=0;
        hasPublished=false;
        activeSlot=0;
        lastRgbW=lastRgbH=lastDepthW=lastDepthH=0;
    }

    void release(){
        if(width)releaseTextures();
        if(registration)glDeleteBuffers(1,&registration);
        for(auto* program:{&pScene,&pCoarse,&pSpread,&pMask,&pRegistration,&pUpdate}){
            if(*program)glDeleteProgram(*program);
            *program=0;
        }
        registration=0;
        reset();
        resetPending=false;
    }

    bool update(const ProjectedBgInputs& in){
        if(in.ldi || !in.rgb || !in.layeredDepth || in.pts<0 ||
           in.rgbW<=0 || in.rgbH<=0 || in.depthW<=0 || in.depthH<=0){
            reset();
            return false;
        }
        if(in.reset || in.cut || in.rgbW!=lastRgbW || in.rgbH!=lastRgbH ||
           in.depthW!=lastDepthW || in.depthH!=lastDepthH)reset();
        if(hasPublished && in.pts==lastPts)return true;
        const double deltaSec=hasPublished?double(in.pts-lastPts)*1e-9:0.0;
        if(hasPublished && (deltaSec<=0.0 || deltaSec>0.5))reset();
        if(!in.realDepth)return false;

        constexpr double maxPixels=518400.0;
        int w=in.depthW,h=in.depthH;
        // Match the exact depth grid when it fits the existing RGB and area caps.
        if(!depthResolution || w>in.rgbW || h>in.rgbH || double(w)*h>maxPixels){
            double scale=std::min(1.0,std::sqrt(maxPixels/(double(in.rgbW)*in.rgbH)));
            if(depthResolution)scale=std::min({scale,double(w)/in.rgbW,double(h)/in.rgbH});
            w=std::max(1,int(std::floor(scale*in.rgbW+1e-8)));
            h=std::max(1,int(std::floor(scale*in.rgbH+1e-8)));
            if(w>=h)w=std::min(w,int(maxPixels)/h);
            else h=std::min(h,int(maxPixels)/w);
        }
        if(!prepare(w,h,in.depthW,in.depthH)){
            release();
            return false;
        }

        const int curSlot=1-activeSlot;
        const bool useFlow=hasPublished && in.flowMatchesPair && in.reverseFlow;
        if(epochPts<0)epochPts=in.pts;
        const double elapsedSec=std::max(0.0,double(in.pts-epochPts)*1e-9);
        const GLuint tick=GLuint(std::llround(elapsedSec*128.0))&0xffffu;
        const auto bind=[](int unit,GLuint texture){
            glActiveTexture(GL_TEXTURE0+unit);
            glBindTexture(GL_TEXTURE_2D,texture);
        };
        const GLuint inputs[]={in.rgb,in.layeredDepth,bgColor[activeSlot],bgGeom[activeSlot],
                              in.overlayMask,useFlow?in.reverseFlow:0,fgMask,bgTime[activeSlot],fgSeeds};
        for(int unit=0;unit<9;++unit)bind(unit,inputs[unit]);
        const auto useActive=[&](GLuint program){
            glUseProgram(program);
            glUniform4fv(1,1,in.active.data());
            glUniform1i(2,in.overlayMask!=0);
        };
        const auto dispatch=[](int dw,int dh,GLbitfield extraBarriers=0){
            glDispatchCompute((dw+7)/8,(dh+7)/8,1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT|extraBarriers);
        };
        const auto image=[](int unit,GLuint texture,GLenum format){
            glBindImageTexture(unit,texture,0,GL_FALSE,0,GL_WRITE_ONLY,format);
        };
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,registration);
        useActive(pScene);
        glUniform1i(3,hasPublished);
        glUniform1i(4,resetPending || in.reset || in.cut);
        glDispatchCompute(1,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        useActive(pCoarse);
        image(0,fgSeeds,GL_RGBA8);
        image(1,coarse[0],GL_RGBA16F);
        dispatch(depthW,depthH);
        const int cw=(depthW+3)/4,ch=(depthH+3)/4;
        glUseProgram(pSpread);
        for(int axis=0;axis<2;++axis){
            bind(9,coarse[axis]);
            image(0,coarse[1-axis],GL_RGBA16F);
            glUniform1i(3,axis);
            const int length=axis==0?cw:ch,lines=axis==0?ch:cw;
            glDispatchCompute((length+255)/256,lines,1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
        }
        bind(9,coarse[0]);
        glUseProgram(pMask);
        image(0,fgMask,GL_RGBA8);
        dispatch(depthW,depthH);

        if(hasPublished){
            useActive(pRegistration);
            glUniform2i(0,w,h);
            glUniform1i(3,useFlow);
            glDispatchCompute(1,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        useActive(pUpdate);
        glUniform2i(0,w,h);
        glUniform1ui(3,tick);
        glUniform1ui(4,lastTick);
        glUniform1f(5,hasPublished?float(deltaSec):0.f);
        image(0,bgColor[curSlot],GL_RGBA8);
        image(1,bgGeom[curSlot],GL_RGBA16F);
        image(2,bgTime[curSlot],GL_R32UI);
        // The next pScene can overwrite registration as soon as we reset.
        // Order those writes after pUpdate's reads, including on a seed.
        dispatch(w,h,GL_SHADER_STORAGE_BARRIER_BIT);
        image(2,0,GL_R32UI);
        image(0,0,GL_RGBA8);
        image(1,0,GL_RGBA16F);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
        for(int unit=9;unit>=0;--unit)bind(unit,0);
        lastTick=tick;
        activeSlot=curSlot;
        lastPts=in.pts;
        lastRgbW=in.rgbW;lastRgbH=in.rgbH;
        lastDepthW=in.depthW;lastDepthH=in.depthH;
        hasPublished=true;
        resetPending=false;
        ++generation;
        return true;
    }

    GLuint colorTex() const {return valid()?bgColor[activeSlot]:0;}
    GLuint geomTex() const {return valid()?bgGeom[activeSlot]:0;}
    GLuint foregroundMaskTex() const {return valid()?fgMask:0;}
    bool valid() const {return hasPublished;}
    bool matchesPts(int64_t pts) const {return valid() && lastPts==pts;}
    uint64_t gen() const {return generation;}
};

} // namespace pilivr
