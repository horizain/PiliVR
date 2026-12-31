#pragma once
#include <array>
#include <cstdint>
#include "disparity_gpu.h"
#include "motion_surface.h"
#include "projected_layers.h"

namespace pilivr {

// Inputs are camera-space surfaces. Resolve each endpoint at the requested
// optics with an exact first-crossing Z-buffer inverse, then transport the
// two visibility maps on a shared motion track for 2x midpoint frames.
// Physical occlusions jump cleanly over hidden background pixels (zero
// rubber-sheet compression halo), and visible background outside reveal gaps
// stays strictly undistorted (zero visible-wall jelly bending).
// R stays scalar for head motion, GB are the two inverse maps and A marks
// projected data. A second map carries per-eye reach and raw camera depth.
class StereoProjector {
    GLuint program=0,interp=0,targets[3]={};
    GLuint reachTargets[3]{},resolvedReach=0;
    int width=0,height=0;
    bool unavailable=false,wideInterval=false;
    GLuint resolvedView=0;
    GLuint donorProgram=0,donorTargets[2]{};
    GLuint donorClassify=0,donorSearch=0,donorWork=0,donorDispatch=0;
    std::array<float,4> donorProjection{};
    bool donorsReady=false,donorsUnavailable=false,compactUnavailable=false;
    GLuint revealTiles=0,revealIndirect=0,revealVao=0;
    struct Endpoint {
        GLuint depth=0,rgb=0,point=0;
        uint64_t version=0;
        int w=0,h=0;
        std::array<float,4> optics{};
        bool matches(const Endpoint& other) const {
            return version!=0 && version==other.version && depth==other.depth &&
                   rgb==other.rgb && point==other.point && w==other.w && h==other.h && optics==other.optics;
        }
    };
    Endpoint endpoints[2];
    int recentEndpoint=1;
    uint64_t endpointBuilds=0;

public:
    // Physical depth must have identical units on both rendering paths.
    static constexpr const char* projectionMath=R"glsl(
float projectComfort(float z){
    float t=z-.5-uProjection.y;
    float headroom=.22-.06*smoothstep(.032,.062,uProjection.z);
    if(t<-.20){
        float ex=-t-.20;
        return -.20-.14*ex/(.14+ex);
    }
    if(t>.28){
        float ex=t-.28;
        return .28+headroom*ex/(headroom+ex);
    }
    return t;
}
)glsl";
private:
    static constexpr const char* kernel=R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=2) in;
layout(binding=7) uniform highp sampler2D first;
layout(binding=8) uniform highp sampler2D cameraRgb;
layout(binding=9) uniform highp sampler2D pointMap;
layout(rgba16f,binding=0) writeonly uniform highp image2D viewMap;
layout(rgba16f,binding=1) writeonly uniform highp image2D reachMap;
layout(location=0) uniform vec4 uProjection;
layout(location=2) uniform ivec2 dims;
layout(location=3) uniform int hasGuideRgb;
layout(location=4) uniform int hasPointMap;
// PILI PROJECTION MATH

// Classify a run once in camera space, before either eye walks it. Both
// directions must see the same two materials, including at workgroup seams.
// The point texture stores 16 inward samples at each border. Reserve
// one sample past a run to measure its last plateau. The inverse walk
// reads up to 7 samples behind the crossing in addition to its radius.
const int maxBorderRun=14;
const int guard=maxBorderRun+4;
const int halo=guard+7;
const int pitch=64+2*(40+halo);
const float referenceK=20.;
const int maxRun=12;
const int OWNS_RIGHT=1;
const int OWNS_LEFT=2;
shared float raw[2*pitch],sDisp[2*pitch];
shared int spanAt[2*pitch];

vec3 rgbAt(float x,int y){
    vec2 size=vec2(textureSize(cameraRgb,0));
    vec2 uv=(vec2(x,float(y))+.5)/vec2(dims);
    vec2 inset=.5/size;
    return textureLod(cameraRgb,clamp(uv,inset,1.-inset),0.).rgb;
}
float linkEnergy(ivec2 p,int dir){
    vec3 delta=rgbAt(float(p.x+dir),p.y)-rgbAt(float(p.x),p.y);
    return dot(delta,delta);
}
// A guided sample owns only the link across the cut, in camera order.
int ownership(int j,int start,int dir){
    if(j==min(start,start+dir))return OWNS_RIGHT;
    if(j==max(start,start+dir))return OWNS_LEFT;
    return 0;
}
bool ownsLink(int a,int b){
    if(hasGuideRgb==0)return (spanAt[a]|spanAt[b])!=0;
    return (spanAt[min(a,b)]&OWNS_RIGHT)!=0 || (spanAt[max(a,b)]&OWNS_LEFT)!=0;
}
float rise(int j,int dir,float K){return K*(raw[j+dir]-raw[j]);}
// Always index a link from its background end, even on a backward walk.
// A bridge is one or two weak links bounded by the same two strong links.
bool linkConnected(int linkBase,int dir,float K){
    float a=rise(linkBase,dir,K);
    if(a>.35)return true;
    if(a<-.20)return false;
    float left=rise(linkBase-dir,dir,K),right=rise(linkBase+dir,dir,K);
    if(max(left,right)<=.35)return false;
    if(left<=.35){
        a=min(a,left);
        left=rise(linkBase-2*dir,dir,K);
    }else if(right<=.35){
        a=min(a,right);
        right=rise(linkBase+2*dir,dir,K);
    }
    return a>=-.20 && min(left,right)>.35 && (max(left,right)>.70 || a>.014*referenceK);
}
int walk(int j,int dir,int stepX,float K,int limit){
    // Depth-only maps use the original directional lookahead and budget.
    if(hasGuideRgb==0){
        for(int i=0;i<8;++i){
            float a=rise(j,stepX,K)*float(dir*stepX);
            if(a<=.35){
                float b=rise(j+stepX,stepX,K)*float(dir*stepX);
                if(a<-.20 || (b<=.70 && (b<-.20 || rise(j+2*stepX,stepX,K)*float(dir*stepX)<=.70)))break;
            }
            j+=stepX;
        }
        return j;
    }
    // Probe one extra link so even an endpoint rejects a truncated run.
    for(int i=0;i<=limit;++i){
        int linkBase=stepX==dir?j:j-dir;
        if(!linkConnected(linkBase,dir,K))break;
        j+=stepX;
    }
    return j;
}

// Only shorten a diffuse ramp when a sharp transition between the same
// two plateaus survives on BOTH sides of the row. Uniform analytic ramps
// have no such witness (even if the movie contains a high-contrast line).
bool supportedRow(ivec2 p,int dir,float B,float F,int dy){
    p.y+=dy;
    if(p.y<0 || p.y>=dims.y || p.x<1 || p.x>=dims.x-1)return false;
    float a=projectComfort(texelFetch(first,p,0).b);
    float b=projectComfort(texelFetch(first,p+ivec2(dir,0),0).b);
    return abs(a-B)<.035 && abs(b-F)<.035;
}

// Measure the depth change across a camera link or across its two
// shoulders. Keep the tie tolerance in depth units at either scale.
float depthRise(ivec2 p,int dir,int radius){
    return referenceK*(projectComfort(texelFetch(first,p+ivec2((radius+1)*dir,0),0).b)-
                       projectComfort(texelFetch(first,p-ivec2(radius*dir,0),0).b));
}
bool strongMatch(float g,float peak){
    return g>.35 && g>=.5*peak && g<=2.*peak;
}
// Search in both directions, including the weak bridges in the run.
// Do not let a missing sample outside the image stand in for evidence.
bool uniquePeak(ivec2 win,int dir,int radius,float gWin,out int tiedLink){
    tiedLink=-1;
    float top=radius==0?gWin:depthRise(win,dir,0),other=0.,third=0.;
    int topX=win.x,otherX=win.x;
    for(int side=-1;side<=1;side+=2){
        ivec2 q=win;
        for(int k=1;k<=maxRun;++k){
            q.x+=side*dir;
            int x=min(q.x,q.x+dir);
            if(x<0 || x>=dims.x-1)break;
            float g=depthRise(q,dir,0);
            if(g<-.20)break;
            if(radius!=0){
                if(x<radius || x+radius>=dims.x-1)return false;
                // A wider footprint must not hide another sharp crest.
                third=max(third,min(g,other));
                if(g>top){
                    other=top;
                    otherX=topX;
                    top=g;
                    topX=q.x;
                }else if(g>other){
                    other=g;
                    otherX=q.x;
                }
                g=depthRise(q,dir,radius);
            }
            if(g>=gWin-.001*referenceK)return false;
        }
    }
    if(abs(topX-win.x)>radius)return false;
    if(top-other>.001*referenceK)return true;
    // An isolated adjacent pair can continue a tied contour, never vote
    // for it. Report the pair only if the wider maximum was unique.
    if(abs(topX-otherX)==1 && top-third>.001*referenceK)
        tiedLink=min(topX,otherX);
    return false;
}

// At link resolution both rows must select the same unique maximum.
vec2 supportedPeaks(ivec2 a,ivec2 b,int dir,vec2 peaks){
    if(a.y<1 || a.y>=dims.y-1 || min(a.x,b.x)<1 || max(a.x,b.x)>=dims.x-1)return peaks;
    vec2 sum=peaks;
    float margin=abs(a.x-b.x)==1?.15:.05;
    float diffUp=0.;
    for(int dy=-1;dy<=1;dy+=2){
        vec2 g=vec2(depthRise(a+ivec2(0,dy),dir,0),depthRise(b+ivec2(0,dy),dir,0));
        if(!strongMatch(g.x,peaks.x) || !strongMatch(g.y,peaks.x))return peaks;
        float diff=g.x-g.y;
        if(abs(diff)<=margin*peaks.x)return peaks;
        if(dy<0)diffUp=diff;
        else if(diffUp*diff<=0.)return peaks;
        ivec2 win=(diff>0.?a:b)+ivec2(0,dy);
        int tiedLink;
        if(!uniquePeak(win,dir,0,max(g.x,g.y),tiedLink))return peaks;
        sum+=g;
    }
    return sum/3.;
}

// A resolved slope outside the run provides a second measurement of
// an extended silhouette. Choose the largest dyadic shoulder that fits
// on either side of its centre. Require the same unique maximum at that
// scale throughout the contour and on both confirming rows.
bool extendedSlope(int back,int front,int dir){
    float left=raw[back]-raw[back-2*dir],right=raw[front+2*dir]-raw[front];
    return max(left,right)*referenceK>.35 &&
           min(raw[back]-raw[back-dir],raw[front+dir]-raw[front])>.001;
}
bool supportedContour(ivec2 base,int back,int dir,int n,int m,int runner,float peak){
    int end=base.x+n*dir;
    if(base.y<1 || base.y>=dims.y-1 || min(base.x,end)<0 || max(base.x,end)>=dims.x)return false;
    int radius=n>=8?4:2;
    int win=0;
    float best=0.,next=0.;
    for(int k=0;k<n;++k){
        int t=back+k*dir;
        if(rise(t,dir,referenceK)<=.35)return false;
        float g=referenceK*(raw[t+(radius+1)*dir]-raw[t-radius*dir]);
        if(g>best){
            next=best;
            best=g;
            win=k;
        }else next=max(next,g);
    }
    if(best-next<=.001*referenceK)return false;
    // Both links must contribute to one colour transition. A single
    // texture edge cannot resolve overlapping depth steps.
    int a=base.x+m*dir,b=base.x+runner*dir;
    vec3 u=rgbAt(float(a+dir),base.y)-rgbAt(float(a),base.y);
    vec3 v=rgbAt(float(b+dir),base.y)-rgbAt(float(b),base.y);
    if(dot(u,v)<=0. || dot(u+v,u+v)<=.004)return false;
    ivec2 center=base+ivec2(win*dir,0);
    int x=min(center.x,center.x+dir);
    if(x<radius || x+radius>=dims.x-1)return false;
    // A tie can span two consecutive rows. Walk past at most one such
    // row, only for the same isolated pair and wide maximum. Both outer
    // rows must independently clear the tie band and agree in preference.
    bool adjacent=abs(m-runner)==1;
    float margin=(adjacent?.15:.05)*peak;
    float vote=0.;
    bool crossedTie=false;
    for(int dy=-1;dy<=1;dy+=2){
        for(int stepY=1;stepY<=2;++stepY){
            ivec2 q=center+ivec2(0,dy*stepY);
            if(q.y<0 || q.y>=dims.y)return false;
            float ga=depthRise(ivec2(a,q.y),dir,0);
            float gb=depthRise(ivec2(b,q.y),dir,0);
            float g=depthRise(q,dir,radius);
            if(!strongMatch(ga,peak) || !strongMatch(gb,peak) ||
               !strongMatch(depthRise(q,dir,0),peak) || !strongMatch(g/float(2*radius+1),peak) ||
               !strongMatch(g,best))return false;
            int tiedLink;
            bool unique=uniquePeak(q,dir,radius,g,tiedLink);
            if(abs(ga-gb)<=.001*referenceK){
                if(crossedTie || !adjacent || tiedLink!=min(a,b))return false;
                crossedTie=true;
                continue;
            }
            if(!unique)return false;
            float preference=abs(ga-gb)>margin?sign(ga-gb):0.;
            if(dy<0)vote=preference;
            else if(vote!=preference)return false;
            break;
        }
    }
    return true;
}

// The two halves of the point map both run inward. maxBorderRun + 1 = 15
// is the last possible sample. Legacy captures only have physical B.
float borderPoint(int x,int y,int dir,int i){
    if(hasPointMap==0)return projectComfort(texelFetch(first,ivec2(x+i*dir,y),0).b);
    int col=(dir>0?0:4)+i/4;
    return projectComfort(texelFetch(pointMap,ivec2(col,y),0)[i%4]);
}
// A physical jump must dominate the slopes on both flanks. A smooth
// transition can cross the absolute threshold while its shoulders are
// still a large fraction of the central rise. Measure both in point
// space, before the screen limit has spread the step into a ramp.
float isolatedStep(float jump,float shoulder){
    float relative=shoulder/max(jump,1.e-4);
    return smoothstep(.62,.82,jump)*(1.-smoothstep(.15,.33,relative));
}
float borderStepConfidence(int x,int y,int dir,int n,float K){
    int available=dir>0?dims.x-1-x:x;
    if(available<2)return 0.;
    float a=borderPoint(x,y,dir,0);
    float b=borderPoint(x,y,dir,1);
    float c=borderPoint(x,y,dir,2);
    // Support 1-column border cliffs (i=0) with continuous smoothstep confidence
    // to prevent FP16 boundary popping (P1-1).
    float best=isolatedStep(K*(min(b,c)-a),K*abs(c-b));
    for(int i=1;i<n && i+2<=available;++i){
        float d=borderPoint(x,y,dir,i+2);
        float w=isolatedStep(K*(min(c,d)-max(a,b)),K*max(abs(b-a),abs(d-c)));
        best=max(best,w);
        a=b;
        b=c;
        c=d;
    }
    return best;
}

void classifyRun(int j,ivec2 p,float K,int dir,inout float d,inout int run){
    // A screen-limited presentation ramp widens with shift. The compact
    // point map allows a longer walk only for a verified border step.
    bool nearBorder=hasGuideRgb!=0 && hasPointMap!=0 &&
                    (dir>0?p.x:dims.x-1-p.x)<=maxBorderRun;
    int limit=nearBorder?maxBorderRun:(hasGuideRgb!=0?maxRun:8);
    int back=walk(j,dir,-dir,K,limit),front=walk(j,dir,dir,K,limit);
    int n=abs(front-back);
    if(n==0 || n>limit)return;
    float B=raw[back],F=raw[front],jump=K*(F-B);
    const float minJump=.78;
    if(jump<minJump)return;
    // Screen limiting alone creates a ramp in G. Require an isolated
    // jump between two plateaus before snapping that ramp.
    float borderConf=1.;
    bool pointStep=false;
    int ex=p.x+back-j;
    if(hasGuideRgb!=0 && (ex==0 || ex==dims.x-1) && p.y>=0 && p.y<dims.y){
        vec4 e=texelFetch(first,ivec2(ex,p.y),0);
        if(e.g==.5 && e.b>e.g){
            borderConf=borderStepConfidence(ex,p.y,dir,n,K);
            if(borderConf<=.001)return;
            pointStep=hasPointMap!=0;
        }
    }
    if(n>maxRun && !pointStep)return;
    float before=rise(back-dir,dir,K),after=rise(front,dir,K);
    if(before>.35 || after>.35)return;
    int m=0,runner=0;
    float peak=0.,second=0.,slope=0.;
    for(int k=0;k<n;++k){
        float g=rise(back+k*dir,dir,K);
        if(g>peak){
            runner=m;
            second=peak;
            peak=g;
            m=k;
        }else if(g>second){
            runner=k;
            second=g;
        }
    }
    float a=rise(back,dir,K),b=rise(front-dir,dir,K);
    float lo=min(a,b),hi=max(a,b);
    bool balanced=n>=4 && lo>.35 && lo>.15*peak && lo>.65*hi && hi<.65*peak;
    bool contour=false;
    if(balanced && peak-second<=.001*referenceK){
        if(hasGuideRgb==0)return;
        ivec2 base=p+ivec2(back-j,0);
        // Select the measurement from this row alone. A rejected vote
        // cannot be retried at another scale.
        contour=extendedSlope(back,front,dir);
        if(contour){
            if(!supportedContour(base,back,dir,n,m,runner,peak))return;
        }else{
            vec2 g=supportedPeaks(base+ivec2(m*dir,0),base+ivec2(runner*dir,0),dir,vec2(peak,second));
            if(g.y>g.x)m=runner;
            peak=max(g.x,g.y);
            second=min(g.x,g.y);
            if(peak-second<=.001*referenceK)return;
        }
    }
    if(hasGuideRgb!=0){
        // An opposing cliff ends the local surface on that flank only.
        bool openBack=true,openFront=true;
        for(int k=0;k<3;++k){
            float sb=0.,sf=0.;
            if(openBack){
                int q=back-(k+1)*dir;
                float g=rise(q,dir,K);
                if(g<-.35){
                    // A connected tip can project the same shoulder into
                    // the gap. Do not snap it twice. A physical foreground
                    // across the valley owns a separate cliff at any width.
                    ivec2 tip=p+ivec2(q-j,0);
                    if(n>1 && abs(raw[q]-raw[back+dir])<.035 &&
                       tip.x>0 && tip.x<dims.x-1 && tip.y>=0 && tip.y<dims.y){
                        // RGB rejection can substitute the higher neighbor.
                        // Only a retained presentation tip duplicates the cut.
                        vec4 tipTex=texelFetch(first,tip,0);
                        if(abs(raw[q]-projectComfort(tipTex.g))<.001 &&
                           raw[q]>projectComfort(tipTex.b)+.075)return;
                    }
                    openBack=false;
                }else sb=max(0.,g);
            }
            if(openFront){
                float g=rise(front+k*dir,dir,K);
                if(g<-.35)openFront=false;
                else sf=max(0.,g);
            }
            slope+=max(sb,sf);
        }
    }else{
        for(int k=0;k<3;++k)
            slope+=max(0.,max(rise(back-(k+1)*dir,dir,K),rise(front+k*dir,dir,K)));
    }
    slope/=3.;
    bool broad=hasGuideRgb!=0 && n>=4 && jump>.13*referenceK &&
               peak>.028*referenceK && peak>1.50*slope && peak>1.02*jump/float(n);
    if(!broad && jump<=float(n)*slope*1.35+.45)return;
    bool compactRun=n<=3 && slope<=.20 && peak>=.40 && jump>=(n==2?.85:1.15);
    if(balanced && !broad){
        // RGB can confirm one isolated step on a slope, never break a tie.
        if(hasGuideRgb==0 || peak<=1.2 || second>.5*peak)return;
        int winner=back+m*dir;
        int bits=ownership(j,winner,dir);
        if(bits!=0 && linkEnergy(p+ivec2(winner-j,0),dir)>.025)run|=bits;
        return;
    }
    bool asymmetric=!contour && min(m,n-1-m)<=1 && max(m,n-1-m)>=4;
    bool anchored=false;
    float keep=0.;
    int cut=0;
    if(broad && asymmetric && peak>.04*referenceK){
        // A strong split cliff can have its colour break on either shoulder.
        cut=m;
        float energy=linkEnergy(p+ivec2(back+m*dir-j,0),dir);
        if(n>=6 && peak>.06*referenceK){
            float best=peak*peak*energy;
            for(int i=0;i<4;++i){
                int k=i<2?i:n-4+i;
                if(k==m)continue;
                float g=rise(back+k*dir,dir,K);
                if(g<.5*peak)continue;
                float e=linkEnergy(p+ivec2(back+k*dir-j,0),dir);
                if(g*g*e>best){
                    best=g*g*e;
                    cut=k;
                    energy=e;
                }
            }
        }
        // A flat two-link bridge is part of a split cliff. A rising
        // shoulder can support a weaker colour break if the peak explains
        // half the jump or the remaining slope is nearly uniform.
        int start=cut<n/2?cut+1:cut-2;
        float shoulder=K*(raw[back+(start+2)*dir]-raw[back+start*dir]);
        bool dominant=peak>=.5*jump;
        bool ramp=jump-peak>=.9*second*float(n-1);
        anchored=shoulder>.35 && energy>.025 && (dominant || ramp || energy>=.16);
        if(anchored)
            keep=smoothstep(.04,.06,peak/referenceK)*smoothstep(.025,dominant?.08:.16,energy);
    }
    if(hasGuideRgb!=0 && !anchored){
        // Pick the physical half-cell. Never search outside the depth run.
        cut=0;
        for(int k=1;k<n;++k)
            if(raw[back+dir*k]<.5*(B+F)-.0005)cut=k;
        float x=float(p.x+back-j);
        vec3 c0=rgbAt(x,p.y),axis=rgbAt(float(p.x+front-j),p.y)-c0;
        float contrast=dot(axis,axis);
        if(n>1 && jump>1.2){
            if(contrast>.025){
                int k=clamp(cut,0,n-1);
                vec3 sampleB=rgbAt(x+float(dir*k),p.y)-c0;
                vec3 sampleF=rgbAt(x+float(dir*(k+1)),p.y)-c0;
                if(dot(sampleB,axis)>.5*contrast)cut=max(0,k-1);
                else if(dot(sampleF,axis)<.5*contrast)cut=min(n-1,k+1);
            }
        }
    }
    // A clipped ramp can be perfectly linear at high strength. Its point
    // samples already supply the step evidence missing from the G slopes.
    if(!pointStep && !broad && n>=2 && !compactRun && (peak<=.55 || peak<.28*jump)){
        ivec2 base=p+ivec2(back+dir*cut-j,0);
        if(hasGuideRgb==0 || jump<2.0 ||
           !supportedRow(base,dir,B,F,-5) || !supportedRow(base,dir,B,F,5))return;
    }
    int u=(j-back)*dir;
    float snapW=1.;
    if(!anchored){
        // Continuous ramp & border gate replaces hard binary snap
        // (eliminates P1-1/P1-2 FP16 popping without breaking dark-on-dark R36 geometry).
        float jumpGate=smoothstep(.78,.86,jump);
        float peakGate=smoothstep(.35,.42,peak);
        snapW=borderConf*jumpGate*peakGate;
        d=mix(d,u<=cut?B:F,snapW);
    }else{
        // Reconstruct only the long shoulder from its third sample.
        bool longFront=n-1-cut>cut;
        int donor=longFront?min(n,cut+3):max(0,cut-2);
        bool inShoulder=longFront?(u>cut && u<donor):(u<=cut && u>donor);
        if(inShoulder){
            // Leave one float step at unit depth per link, so even full
            // confidence preserves strict order on a strictly rising ramp.
            const float unit=exp2(-23.);
            float target=raw[back+donor*dir]+float(u-donor)*unit;
            // A weak bridge may have a small dip between the endpoints.
            if(!longFront && u==cut-1)d=clamp(d,target,raw[j+dir]-unit);
            if(longFront && u==cut+2)d=clamp(d,raw[j-dir]+unit,target);
            d=mix(d,target,keep);
        }
    }
    if(anchored || snapW>.25)
        run|=hasGuideRgb!=0?ownership(j,back+cut*dir,dir):n;
}

void classify(int j,ivec2 p,float K,out float d,out int run){
    d=raw[j];
    run=0;
    float l=rise(j,-1,K),r=rise(j,1,K);
    int dir=abs(l)>abs(r)?-1:1;
    if(max(abs(l),abs(r))<=.35){
        // The middle of a two-link bridge sees its bounding links here.
        l=rise(j-1,-1,K);
        r=rise(j+1,1,K);
        if(l*r>=0. || (hasGuideRgb==0 && max(abs(l),abs(r))<=.70) || min(abs(l),abs(r))<=.35)return;
    }
    bool sharedEnd=false;
    if(hasGuideRgb==0){
        if((dir<0?l:r)<0.)dir=-dir;
    }else{
        // Both outward rises have the same sign at a shared extremum.
        // Each run keeps the endpoint at raw[j] and contributes its bits.
        int dirL=l>0.?-1:1,dirR=r>0.?1:-1;
        dir=abs(l)>abs(r)?dirL:dirR;
        sharedEnd=dirL!=dirR && min(abs(l),abs(r))>.35;
    }
    for(int i=0;i<(sharedEnd?2:1);++i)
        classifyRun(j,p,K,i==0?dir:-dir,d,run);
}

bool nearCoverage(float u,int y,int dir,float rel){
    if(hasGuideRgb==0)return rel<=.5;
    vec3 c0=rgbAt(u,y),axis=rgbAt(u+float(dir),y)-c0;
    float contrast=dot(axis,axis);
    if(contrast<=.004)return rel<=.5;

    // Native pixel boundaries are integers. Only compare neighbours
    // whose shared boundary lies between the two camera-grid centres.
    ivec2 rgbDims=textureSize(cameraRgb,0);
    int a=int(round(u)),b=a+dir;
    int uMin=min(a,b),uMax=max(a,b);
    int den=2*dims.x;
    int numLo=(2*uMin+1)*rgbDims.x;
    int numHi=(2*uMax+1)*rgbDims.x;
    int lo=max(1,numLo>0?(numLo+den-1)/den:0);
    int hi=min(rgbDims.x-1,numHi>=0?numHi/den:-1);
    int row=clamp(((2*y+1)*rgbDims.y)/(2*dims.y),0,rgbDims.y-1);
    if(lo<=hi){
        // Compare ties to the final maximum, not to a moving tolerance.
        float best=.004;
        int edgeSum=0,tieCount=0;
        for(int pass=0;pass<2;++pass){
            vec3 prev=texelFetch(cameraRgb,ivec2(lo-1,row),0).rgb;
            for(int x=lo;x<=hi;++x){
                vec3 cur=texelFetch(cameraRgb,ivec2(x,row),0).rgb;
                vec3 delta=cur-prev;
                float energy=dot(delta,delta);
                if(dot(delta,axis)*float(dir)>0.){
                    if(pass==0)best=max(best,energy);
                    else if(best-energy<=1e-5*max(1.,best)){
                        edgeSum+=x;
                        ++tieCount;
                    }
                }
                prev=cur;
            }
            if(best<=.004)break;
        }
        if(tieCount>0){
            // Subtract the camera centre from the centroid before rounding.
            // Mirrored links then have identical numerators and denominators.
            int origin=dir>0?numLo:numHi;
            int distance=(edgeSum*den-tieCount*origin)*dir;
            return rel<=float(distance)/float(2*rgbDims.x*tieCount);
        }
    }
    return dot(rgbAt(u+float(dir)*rel,y)-c0,axis)<=.5*contrast;
}

vec2 firstCrossing(ivec2 p,int cx,int dir,int radius,float phase,float K){
    int k=-radius;
    for(;k<radius;++k){
        int j=cx+k*dir;
        float rel=phase-float(k)-K*sDisp[j];
        if(rel<=0.)break;
        // The projected near sample covers half a cell past its center.
        // There is only one ambiguous grid point in this unit interval.
        if(rel<1. && (sDisp[j]-sDisp[j+dir])*K>1.2 && ownsLink(j,j+dir) &&
           nearCoverage(float(p.x+k*dir),p.y,dir,rel))return vec2(sDisp[j],0.);
    }
    int j=cx+k*dir;
    float B=sDisp[j-dir],F=sDisp[j];
    float t=phase-float(k);
    float f=clamp((K*F-t)/max(1.+K*(F-B),1e-5),0.,1.);
    float dCont=mix(F,B,f);
    if(K*(F-B)>.75 && ownsLink(j-dir,j)){
        // Local origin is the first foreground sample. Hold the last
        // clean exterior coordinate until the near ray catches up.
        float q=clamp(-1.,t-K*F,t-K*B);
        float dDisc=(t-q)/K;
        // Prefer a stable exterior over the last mixed depth texel.
        float bExt=B;
        for(int i=2;i<=7;++i){
            float v=sDisp[j-i*dir];
            if(v>bExt+.025 || v<bExt-.075)break;
            bExt=min(bExt,v);
        }
        // Smoothly ramp disocclusion entry across K*(F-B) in [0.75, 0.92] so a
        // single FP16 step never pops from zero reveal to full cliff reach while
        // preserving exact R10 background geometry at >= 0.95.
        float wDisc=smoothstep(.75,.92,K*(F-B));
        return mix(vec2(dCont,0.),vec2(dDisc,max(0.,dDisc-bExt)),wDisc);
    }
    float d=dCont;
    float reach=0.;
    if(hasGuideRgb==0 && spanAt[j-dir]>1){
        for(int i=1;i<=spanAt[j-dir];++i){
            int u=j-i*dir;
            if((sDisp[u]-sDisp[u-dir])*K>.75){
                reach=max(0.,d-sDisp[u-dir]);
                break;
            }
        }
    }
    return vec2(d,reach);
}
vec2 inverseShift(ivec2 p,int cx,int dir,int radius,float K){
    vec2 a=firstCrossing(p,cx,dir,radius,-.25,K);
    vec2 b=firstCrossing(p,cx,dir,radius, .25,K);
    // Phase averaging is safe only on the same continuous branch.
    if((a.x-b.x)*K>=1.2 || abs(a.y-b.y)*K>.55)return firstCrossing(p,cx,dir,radius,0.,K);
    return .5*(a+b);
}
void main(){
    ivec2 origin=ivec2(gl_WorkGroupID.xy)*ivec2(64,2);
    ivec2 local=ivec2(gl_LocalInvocationID.xy);
    float kL=(uProjection.x-uProjection.w)*float(dims.x);
    float kR=(uProjection.x+uProjection.w)*float(dims.x);
    // Keep guided topology independent of the requested optical strength.
    float classificationK=hasGuideRgb!=0?referenceK:uProjection.x*float(dims.x);
    int radius=min(40,int(ceil(.6*max(kL,kR)))+2);
    int pad=radius+halo;
    int cols=64+2*pad;
    int lane=int(gl_LocalInvocationIndex);
    for(int n=lane;n<2*cols;n+=128){
        int row=n/cols,col=n-row*cols;
        ivec2 at=clamp(origin+ivec2(col-pad,row),ivec2(0),dims-1);
        vec4 v=texelFetch(first,at,0);
        // G carries the screen limit and connected tips. Old captures
        // may also contain a lateral dilation. Use physical material at
        // those expanded flanks, keeping isolated presentation ridges.
        float depth=min(v.g,v.b);
        if(at.x>0 && at.x+1<dims.x){
            float l=texelFetch(first,at-ivec2(1,0),0).b;
            float r=texelFetch(first,at+ivec2(1,0),0).b;
            if(max(l,r)<v.g-.075){
                depth=v.g;
                // A one-sample tip owns its footprint only when supported
                // by local RGB. Reject detached coverage of a nearby ridge.
                if(hasGuideRgb!=0){
                    vec3 c=rgbAt(float(at.x),at.y);
                    vec3 a=c-rgbAt(float(at.x-1),at.y),b=c-rgbAt(float(at.x+1),at.y);
                    if(min(dot(a,a),dot(b,b))<.015)depth=max(l,r);
                }
            }
        }
        raw[row*pitch+col]=projectComfort(depth);
    }
    memoryBarrierShared();
    barrier();
    for(int n=lane;n<2*cols;n+=128){
        int row=n/cols,col=n-row*cols;
        int j=row*pitch+col;
        float d=raw[j];
        int run=0;
        if(col>=guard && col<cols-guard)
            classify(j,origin+ivec2(col-pad,row),classificationK,d,run);
        sDisp[j]=d;
        spanAt[j]=run;
    }
    memoryBarrierShared();
    barrier();
    ivec2 pos=origin+local;
    if(any(greaterThanEqual(pos,dims)))return;
    int cx=local.y*pitch+pad+local.x;
    vec4 v=texelFetch(first,pos,0);
    if(v.a<=1.5){
        imageStore(viewMap,pos,v);
        imageStore(reachMap,pos,vec4(0.0));
        return;
    }
    vec2 l=inverseShift(pos,cx,1,radius,kL);
    vec2 r=inverseShift(pos,cx,-1,radius,kR);
    imageStore(viewMap,pos,vec4(v.r,l.x+uProjection.y,r.x+uProjection.y,-1.0));
    imageStore(reachMap,pos,vec4(l.y,r.y,v.b,1.0));
}
)glsl";
    static constexpr const char* interval=R"glsl(#version 310 es
#ifdef PILI_INTERVAL_64
layout(local_size_x=64) in;
shared vec4 sPair[192];
shared vec4 sReach[192];
#else
layout(local_size_x=256) in;
shared vec4 sPair[384];
shared vec4 sReach[384];
#endif
layout(binding=7) uniform highp sampler2D a;
layout(binding=8) uniform highp sampler2D b;
layout(binding=9) uniform highp sampler2D tracks;
layout(binding=10) uniform highp sampler2D reachA;
layout(binding=11) uniform highp sampler2D reachB;
layout(rgba16f,binding=0) writeonly uniform highp image2D viewMap;
layout(rgba16f,binding=1) writeonly uniform highp image2D reachMap;
layout(location=0) uniform vec4 uProjection; // projected shift, convergence, comfort shift, head parallax x
layout(location=1) uniform float time;
layout(location=2) uniform ivec2 dims;
// PILI_GUIDE_TRACK

float canonicalFraction(float f){return abs(f-.5)<=.002?.5:f;}
bool chooseSecond(float f,float d0,float d1){
    float cf=canonicalFraction(f);
    return cf>.5 || (cf==.5 && d1>d0);
}
vec2 tangent(vec2 p,vec2 q){
    return .5*(sign(p)+sign(q))*min(abs(p),abs(q));
}
vec2 eyeTexel(highp sampler2D tex,highp sampler2D reachTex,ivec2 p,int eye){
    p=clamp(p,ivec2(0),dims-1);
    vec4 view=texelFetch(tex,p,0),reach=texelFetch(reachTex,p,0);
    return vec2(view[eye+1],reach[eye]);
}
// PILI_HORIZONTAL_CLIFF
vec2 sampleRow(highp sampler2D tex,highp sampler2D reachTex,ivec2 p,float f,int eye,float scale){
    vec2 d0=eyeTexel(tex,reachTex,p,eye);
    vec2 d1=eyeTexel(tex,reachTex,p+ivec2(1,0),eye);
    if(all(equal(d0,d1)))return d0;
    vec2 prev=eyeTexel(tex,reachTex,p-ivec2(1,0),eye);
    vec2 next=eyeTexel(tex,reachTex,p+ivec2(2,0),eye);
    float side=eye==0?1.:-1.;
    vec2 dl=d0-prev,delta=d1-d0,dr=next-d1;
    float drop=-side*scale*delta.x,before=-side*scale*dl.x,after=-side*scale*dr.x;
    if(horizontalCliff(drop,before,after))return chooseSecond(f,d0.x,d1.x)?d1:d0;
    // Use the span slope itself if the adjacent tangent crosses an occlusion.
    vec2 m0=horizontalCliff(before,0.,drop)?delta:tangent(dl,delta);
    vec2 m1=horizontalCliff(after,drop,0.)?delta:tangent(delta,dr);
    return mix(d0,d1,f)+f*(1.-f)*mix(m0-delta,delta-m1,f);
}
vec2 sampleEye(highp sampler2D tex,highp sampler2D reachTex,vec2 uv,int eye,float scale){
    vec2 grid=uv*vec2(dims)-.5;
    ivec2 p=ivec2(floor(grid));
    vec2 f=fract(grid);
    // A stationary track lands exactly on the source grid. Avoid visiting
    // neighbours with zero coverage, including FP32 rounding at its centres.
    if(all(lessThan(abs(grid-round(grid)),vec2(1e-4))))
        return eyeTexel(tex,reachTex,ivec2(round(grid)),eye);
    vec2 row0=sampleRow(tex,reachTex,p,f.x,eye,scale);
    vec2 row1=sampleRow(tex,reachTex,p+ivec2(0,1),f.x,eye,scale);
    float jump=abs(row1.x-row0.x)*scale;
    bool cliff=jump>1.6;
    if(!cliff && jump>1.2){
        float before=sampleRow(tex,reachTex,p-ivec2(0,1),f.x,eye,scale).x;
        float after=sampleRow(tex,reachTex,p+ivec2(0,2),f.x,eye,scale).x;
        cliff=jump>max(abs(before-row0.x),abs(after-row1.x))*scale+.35;
    }
    return cliff?(chooseSecond(f.y,row0.x,row1.x)?row1:row0):mix(row0,row1,f.y);
}
vec3 cameraMaterial(highp sampler2D tex,highp sampler2D reachTex,vec2 uv){
    vec4 rm=textureLod(reachTex,uv,0.);
    return vec3(textureLod(tex,uv,0.).r,rm.ba);
}
bool temporalSecond(float da,float db,float wb,bool cameraConflict){
    if(wb<min(time,.25)-.12)return false;
    if(wb>max(time,.75)+.12)return true;
    if(abs(wb-time)>.20)return wb>time;
    if(cameraConflict && abs(wb-time)>.08)return db<da;
    return chooseSecond(time,da,db);
}
vec2 transportEye(vec2 va,vec2 vb,float scale,float wb,bool cameraConflict,vec2 uv,int eye){
    if(abs(va.x-vb.x)*scale<=1.2)return mix(va,vb,time);
    // A camera track at the eye pixel can belong to the wall. Test the
    // nearer branch at its camera coordinate before choosing an endpoint.
    float side=eye==0?1.:-1.;
    float dx=side*scale*(max(va.x,vb.x)-uProjection.y)/float(dims.x);
    vec2 q=uv-vec2(dx,0.);
    if(q.x>=0. && q.x<=1.){
        vec4 tr=sampleGuideTrack(tracks,q,time);
        vec2 pa=uv-2.*time*tr.xy,pb=uv+2.*(1.-time)*tr.xy;
        // Only retry on a two-sided track. Translate the eye pixel, not q.
        if(tr.w>.5 && all(lessThanEqual(max(abs(pa-.5),abs(pb-.5)),vec2(.5)))){
            vec2 aa=sampleEye(a,reachA,pa,eye,scale);
            vec2 bb=sampleEye(b,reachB,pb,eye,scale);
            if(abs(aa.x-bb.x)*scale<=1.2)return mix(aa,bb,time);
            return chooseSecond(time,aa.x,bb.x)?bb:aa;
        }
    }
    return temporalSecond(va.x,vb.x,wb,cameraConflict)?vb:va;
}

void transport(vec2 uv,vec2 scaleLR,out vec4 view,out vec4 reach){
    vec4 tr=sampleGuideTrack(tracks,uv,time);
    vec2 posA,posB;
    bvec2 valid=guideEndpoints(uv,time,0,tr.xyz,posA,posB);
    bool takeA=valid.x && !valid.y,takeB=valid.y && !valid.x;
    vec3 camA=takeB?vec3(0.):cameraMaterial(a,reachA,posA);
    vec3 camB=takeA?vec3(0.):cameraMaterial(b,reachB,posB);
    bool projectedA=camA.z>.5,projectedB=camB.z>.5;
    if(!takeA && !takeB && projectedA!=projectedB){
        takeA=projectedA;
        takeB=projectedB;
    }
    if(!projectedA && !projectedB){
        view=takeA?textureLod(a,posA,0.):takeB?textureLod(b,posB,0.)
            :mix(textureLod(a,posA,0.),textureLod(b,posB,0.),tr.z);
        reach=vec4(0.);
        return;
    }
    vec4 va=vec4(0.),vb=vec4(0.);
    if(!takeB)va=vec4(sampleEye(a,reachA,posA,0,scaleLR.x),sampleEye(a,reachA,posA,1,scaleLR.y));
    if(!takeA)vb=vec4(sampleEye(b,reachB,posB,0,scaleLR.x),sampleEye(b,reachB,posB,1,scaleLR.y));
    bool cameraConflict=abs(camA.y-camB.y)>.075;
    vec3 cam=takeA?camA:takeB?camB:cameraConflict
        ?(temporalSecond(camA.y,camB.y,tr.z,true)?camB:camA):mix(camA,camB,tr.z);
    vec2 l=takeA?va.xy:takeB?vb.xy:transportEye(va.xy,vb.xy,scaleLR.x,tr.z,cameraConflict,uv,0);
    vec2 r=takeA?va.zw:takeB?vb.zw:transportEye(va.zw,vb.zw,scaleLR.y,tr.z,cameraConflict,uv,1);
    view=vec4(cam.x,l.x,r.x,-1.);
    reach=vec4(l.y,r.y,cam.yz);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    int lane=int(gl_LocalInvocationID.x);
    float scaleL=(uProjection.x-uProjection.w)*float(dims.x);
    float scaleR=(uProjection.x+uProjection.w)*float(dims.x);
    vec2 scaleLR=vec2(scaleL,scaleR);
    int span=min(64,int(ceil(0.90*max(scaleL,scaleR)))+2);
    int first=int(gl_WorkGroupID.x*gl_WorkGroupSize.x);
#ifdef PILI_INTERVAL_64
    int start=first-span;
    for(int n=lane;n<64+span*2;n+=64){
        int col=clamp(start+n,0,dims.x-1);
#else
    // Transport each edge texel just once. Replicate it at read time below.
    int start=max(0,first-span);
    int count=min(dims.x,first+256+span)-start;
    for(int n=lane;n<count;n+=256){
        int col=start+n;
#endif
        vec2 uv=(vec2(col,y)+.5)/vec2(dims);
        vec4 view,reach;
        transport(uv,scaleLR,view,reach);
        sPair[n]=view;
        sReach[n]=reach;
    }
    memoryBarrierShared();
    barrier();
    if(x>=dims.x || y>=dims.y)return;
    int j=x-start;
    vec4 v=sPair[j];
    vec4 material=sReach[j];
    if(v.a>=0.0){
        imageStore(viewMap,ivec2(x,y),v);
        imageStore(reachMap,ivec2(x,y),vec4(0.));
        return;
    }
    // Enforce ONLY exact fold-free monotonicity on the reveal side (slope 1.0:
    // d_L[j] >= d_L[j+i] - i, d_R[j] >= d_R[j-i] - i -> dq/dx >= 0 everywhere).
    // Never clamp the occlusion side (zero floating compression halo!) and
    // never spill past the gap onto visible background (zero wall bending!).
    vec2 advance=v.gb*scaleLR;
    for(int i=1;i<=span;i++){
#ifdef PILI_INTERVAL_64
        vec2 l=sPair[j-i].gb*scaleLR;
        vec2 r=sPair[j+i].gb*scaleLR;
#else
        vec2 l=sPair[max(0,j-i)].gb*scaleLR;
        vec2 r=sPair[min(count-1,j+i)].gb*scaleLR;
#endif
        advance=max(advance,vec2(r.x,l.y)-float(i));
    }
    vec2 limited=advance/scaleLR;
    vec2 reach=max(material.rg,vec2(0.))+max(limited-v.gb,vec2(0.));
    v.gb=limited;
    v.a=-1.0;
    imageStore(viewMap,ivec2(x,y),v);
    imageStore(reachMap,ivec2(x,y),vec4(reach,material.ba));
}
)glsl";

    // Specialize the combined fallback so tile activation and donorAt have
    // a single implementation shared by both dispatch paths.
    static constexpr const char* kDonorClassify="#version 310 es\n#define PILI_DONOR_CLASSIFY 1\n";
    static constexpr const char* kDonorSearch="#version 310 es\n#define PILI_DONOR_SEARCH 1\n";
    static constexpr const char* kSpatialDonor=R"glsl(#version 310 es
#ifdef PILI_DONOR_SEARCH
layout(local_size_x=64) in;
#else
layout(local_size_x=8,local_size_y=8) in;
#endif
precision highp float;
precision highp int;
layout(binding=7) uniform highp sampler2D viewMap;
layout(binding=8) uniform highp sampler2D reachMap;
layout(location=0) uniform vec4 uProjection;
layout(location=2) uniform ivec2 dims;
layout(rgba16f,binding=0) writeonly uniform highp image2D donorL;
layout(rgba16f,binding=1) writeonly uniform highp image2D donorR;
#ifndef PILI_DONOR_SEARCH
layout(std430,binding=0) writeonly buffer RevealTiles { uint tiles[]; };
struct DrawCommand {uint count,instanceCount,first,reserved;};
layout(std430,binding=1) buffer RevealIndirect {DrawCommand draw[2];};
shared uint tileActive;
#endif
#if defined(PILI_DONOR_CLASSIFY) || defined(PILI_DONOR_SEARCH)
layout(std430,binding=2) buffer DonorWork { uint work[]; };
// The first three words are the indirect dispatch command at offset zero.
layout(std430,binding=3) buffer DonorDispatch { uint groupsX,groupsY,groupsZ,donorCount; };
#endif

#ifdef PILI_DONOR_CLASSIFY
void enqueue(ivec2 p,uint e){
    uint idx=atomicAdd(donorCount,1u);
    work[idx]=uint(p.x)|(uint(p.y)<<12u)|(e<<24u);
    if((idx&63u)==0u)atomicAdd(groupsX,1u);
}
#else
layout(binding=9) uniform highp sampler2D cameraRgb;

// PILI PROJECTION MATH

ivec2 nearestAt(vec2 p){
    return clamp(ivec2(floor(p+0.5)),ivec2(0),dims-1);
}
float physicalDisp(vec2 p){
    ivec2 at=nearestAt(p);
    vec4 r=texelFetch(reachMap,at,0);
    return projectComfort(r.a>0.5?r.b:texelFetch(viewMap,at,0).r);
}
vec3 rgbAt(float x,int y){
    return textureLod(cameraRgb,(vec2(x,float(y))+0.5)/vec2(dims),0.0).rgb;
}
float err2(vec3 c){return dot(c,c);}

bool reprojectionOk(float x,int y,int e,float sideK,float disparity){
    float projectedX=x+sideK*disparity;
    if(projectedX<0.0 || projectedX>float(dims.x-1))return false;
    ivec2 at=nearestAt(vec2(projectedX,float(y)));
    vec4 reach=texelFetch(reachMap,at,0),view=texelFetch(viewMap,at,0);
    float visible=view[e+1]-uProjection.y;
    float reconstructedX=projectedX-sideK*visible;
    return view.a<0.0 && reach[e]<=0.008 && abs(visible-disparity)<=0.030 &&
           abs(reconstructedX-x)<=0.55;
}

struct Candidate {float dy,confidence;vec3 rgb;bool blocked;};
Candidate findDonor(ivec2 at,int e,int direction,float sideK,float wantX,float footprintX,
                    float bg,float anchorX,vec3 original,vec3 foreground){
    Candidate result=Candidate(0.0,0.0,vec3(0.0),false);
    bool hasPathBg=false,hasPathExt=false;
    vec3 lastPathBg=vec3(0.0),lastPathExt=vec3(0.0);
    float pathTrust=1.0;
    int cachedY=-1;
    float cachedPhys=0.0;
    vec3 cachedRgb=vec3(0.0);
    float contrast=err2(foreground-original);
    for(int j=1;j<=32;++j){
        int y=at.y+direction*j,nextY=y+direction;
        if(y<1 || y>=dims.y-1)break;
        bool searchRow=j<=12 || (j&1)==0;
        vec3 ext=lastPathExt;
        bool exteriorDepthOk=abs(physicalDisp(vec2(anchorX,float(y)))-bg)<=0.035;
        if(exteriorDepthOk){
            ext=rgbAt(anchorX,y);
            if(hasPathExt){
                float extStep=err2(ext-lastPathExt);
                pathTrust*=1.0-smoothstep(0.010,0.055,extStep);
                if(pathTrust<=1e-3){
                    result.blocked=true;
                    break;
                }
            }
            hasPathExt=true;
            lastPathExt=ext;
        }
        // A skipped depth row cannot carry its predecessor's samples forward.
        // Non-search rows still check the entire path and can seed the cache.
        float phys1=cachedY==y?cachedPhys:physicalDisp(vec2(wantX,float(y)));
        if(abs(phys1-bg)>0.035)continue;
        float phys2=physicalDisp(vec2(wantX,float(nextY)));
        vec3 cs=cachedY==y?cachedRgb:rgbAt(wantX,y);
        vec3 cc=rgbAt(wantX,nextY);
        float vDiff=err2(cs-cc);
        float bgStep=max(abs(phys2-bg)<=0.035?vDiff:0.0,
                         hasPathBg?err2(cs-lastPathBg):0.0);
        if(bgStep>0.010){
            pathTrust*=1.0-smoothstep(0.010,0.055,bgStep);
            if(pathTrust<=1e-3){
                result.blocked=true;
                break;
            }
        }
        hasPathBg=true;
        lastPathBg=cs;
        cachedY=nextY;
        cachedPhys=phys2;
        cachedRgb=cc;
        // Examine every row for barriers, including rows between search taps.
        if(!searchRow || !exteriorDepthOk || abs(phys2-bg)>0.035 ||
           !reprojectionOk(wantX,y,e,sideK,phys1))continue;
        if(footprintX!=wantX){
            float endDepth=physicalDisp(vec2(footprintX,float(y)));
            if(abs(endDepth-bg)>0.035 ||
               abs(physicalDisp(vec2(footprintX,float(nextY)))-bg)>0.035 ||
               !reprojectionOk(footprintX,y,e,sideK,endDepth))continue;
        }
        float fgThresh=max(1e-6,min(0.035,0.16*contrast));
        float fgDist=min(err2(cs-foreground),err2(cc-foreground));
        float fgGate=mix(1.0,smoothstep(0.75*fgThresh,1.25*fgThresh,fgDist),smoothstep(0.025,0.055,contrast));
        if(fgGate<=1e-3)continue;
        vec3 color=0.5*(cs+cc);
        float extMatch=1.0-smoothstep(0.008,0.055,err2(original-ext));
        float colorGate=mix(1.0-smoothstep(0.025,0.055,err2(color-original)),1.0,extMatch);
        if(colorGate<=1e-3)continue;
        float vStable=1.0-smoothstep(0.002,0.025,vDiff);
        float dConf=1.0-smoothstep(0.010,0.035,abs(phys1-bg));
        float confidence=vStable*dConf*fgGate*colorGate*min(pathTrust,0.15+0.85*extMatch);
        if(confidence<=max(0.05,result.confidence))continue;

        result.dy=float(direction*j);
        result.confidence=confidence;
        result.rgb=color;
        // Matching exterior color needs no further search. An independently
        // colored feature needs a stronger observation to avoid a blended rim.
        if(confidence>=0.95 || (confidence>=0.72 && err2(color-original)<=0.020))break;
    }
    return result;
}

float oneSidedStability(Candidate donor,ivec2 at,int eye,float sideK,float wantX,float bg){
    if(donor.dy==0.0 || abs(donor.dy)>28.0)return 0.0;
    int direction=donor.dy<0.0?-1:1;
    int y=at.y+int(donor.dy);
    if(y+4*direction<0 || y+4*direction>=dims.y)return 0.0;
    float stab=1.0;
    for(int k=2;k<=4;k+=2){
        int testY=y+k*direction;
        float d=physicalDisp(vec2(wantX,float(testY)));
        if(abs(d-bg)>0.035 || !reprojectionOk(wantX,testY,eye,sideK,d))return 0.0;
        stab=min(stab,1.0-smoothstep(0.004,0.012,err2(rgbAt(wantX,testY)-donor.rgb)));
        if(stab<=1e-3)return 0.0;
    }
    return stab;
}

vec4 donorAt(ivec2 at,int e,float visible,float reach,float sideK){
    float side=sign(sideK),x=float(at.x);
    float bg=visible-reach,extX=x-sideK*visible,wantX=x-sideK*bg;
    if(wantX<0. || wantX>float(dims.x-1))return vec4(0.,0.,0.,1.);
    float colorAnchor=extX;
    for(int i=1;i<=4;++i){
        float probe=extX-side*float(i);
        if(abs(physicalDisp(vec2(probe,at.y))-bg)<=.035){
            colorAnchor=probe;
            break;
        }
    }
    if(colorAnchor==extX)return vec4(0.,0.,0.,1.);
    vec3 original=rgbAt(colorAnchor,at.y);
    vec3 fg=rgbAt(extX+1.5*side,at.y);
    float footprintX=clamp(wantX+.55*side,0.,float(dims.x-1));
    Candidate upper=findDonor(at,e,-1,sideK,wantX,footprintX,bg,colorAnchor,original,fg);
    Candidate lower=findDonor(at,e, 1,sideK,wantX,footprintX,bg,colorAnchor,original,fg);
    float confidence=0.0;
    if(upper.dy!=0.0 && lower.dy!=0.0){
        float agree=1.0-smoothstep(0.006,0.030,err2(upper.rgb-lower.rgb));
        confidence=min(upper.confidence,lower.confidence)*agree;
    }else if(!upper.blocked && !lower.blocked){
        Candidate single=upper.dy!=0.0?upper:lower;
        float edgeSafe=1.0-smoothstep(0.004,0.020,err2(single.rgb-original));
        float stab=edgeSafe>0.0?oneSidedStability(single,at,e,sideK,wantX,bg):0.0;
        if(stab>0.0)
            confidence=0.55*single.confidence*edgeSafe*stab;
    }
    return vec4(upper.dy,lower.dy,confidence,bg);
}
#endif

#ifdef PILI_DONOR_SEARCH
void main(){
    uint idx=gl_GlobalInvocationID.x;
    if(idx>=donorCount)return;
    uint item=work[idx];
    ivec2 p=ivec2(item&4095u,(item>>12u)&4095u);
    int e=int(item>>24u);
    vec4 view=texelFetch(viewMap,p,0),reach=texelFetch(reachMap,p,0);
    float sideK=((e==0?uProjection.x:-uProjection.x)-uProjection.w)*float(dims.x);
    vec4 donor=donorAt(p,e,view[e+1]-uProjection.y,reach[e],sideK);
    if(e==0)imageStore(donorL,p,donor);
    else imageStore(donorR,p,donor);
}
#else
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    uint lane=gl_LocalInvocationIndex;
    if(lane==0u)tileActive=0u;
    memoryBarrierShared();
    barrier();
    if(all(lessThan(p,dims))){
        vec4 reach=texelFetch(reachMap,p,0);
        vec4 view=texelFetch(viewMap,p,0);
        vec2 below=texelFetch(viewMap,ivec2(p.x,min(p.y+1,dims.y-1)),0).gb;
        vec2 scale=(uProjection.x+vec2(-uProjection.w,uProjection.w))*float(dims.x);
        vec2 next=texelFetch(viewMap,ivec2(min(p.x+1,dims.x-1),p.y),0).gb;
        bvec2 vertical=greaterThan(abs(view.gb-below)*scale,vec2(1.349));
        bvec2 horizontal=greaterThan((view.gb-next)*scale*vec2(1.,-1.),vec2(1.199));
        uint activeBits=uint(reach.x>.008 || vertical.x || horizontal.x) |
                        (uint(reach.y>.008 || vertical.y || horizontal.y)<<1u);
        if(activeBits!=0u)atomicOr(tileActive,activeBits);
        vec4 leftDonor=vec4(0.0,0.0,0.0,1.0),rightDonor=leftDonor;
        if(reach.a>0.5){
#ifdef PILI_DONOR_CLASSIFY
            if(reach.x>.008)enqueue(p,0u);
            if(reach.y>.008)enqueue(p,1u);
#else
            float kL=(uProjection.x-uProjection.w)*float(dims.x);
            float kR=(-uProjection.x-uProjection.w)*float(dims.x);
            if(reach.x>.008)leftDonor=donorAt(p,0,view.g-uProjection.y,reach.x,kL);
            if(reach.y>.008)rightDonor=donorAt(p,1,view.b-uProjection.y,reach.y,kR);
#endif
        }
        imageStore(donorL,p,leftDonor);
        imageStore(donorR,p,rightDonor);
    }
    memoryBarrierShared();
    barrier();
    if(lane==0u && tileActive!=0u){
        uvec2 tile=gl_WorkGroupID.xy;
        uint packedTile=tile.x|(tile.y<<16u);
        uint capacity=gl_NumWorkGroups.x*gl_NumWorkGroups.y;
        for(uint s=0u;s<2u;++s){
            if((tileActive&(1u<<s))!=0u)
                tiles[s*capacity+atomicAdd(draw[s].instanceCount,1u)]=packedTile;
        }
    }
}
#endif
)glsl";

    static GLuint compileProjection(const char* source,const char* label,const char* header=nullptr){
        std::string shader(source);
        const std::string marker="// PILI PROJECTION MATH";
        shader.replace(shader.find(marker),marker.size(),projectionMath);
        return DisparityGpu::compileCompute(shader.c_str(),label,header);
    }
    void compileInterval(){
        GLint invocations=0,maxX=0,sharedBytes=0;
        glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS,&invocations);
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE,0,&maxX);
        glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE,&sharedBytes);
        const auto shader=withHorizontalCliff(withGuideTrack(interval));
        if(invocations>=256 && maxX>=256 && sharedBytes>=12288)
            interp=DisparityGpu::compileCompute(shader.c_str(),"stereoInterval256");
        wideInterval=interp!=0;
        if(!interp)
            interp=DisparityGpu::compileCompute(shader.c_str(),"stereoInterval64",
                                               "#version 310 es\n#define PILI_INTERVAL_64 1\n");
    }
    void clearDonorWork(){
        glDeleteBuffers(1,&donorWork);
        glDeleteBuffers(1,&donorDispatch);
        donorWork=donorDispatch=0;
    }
    bool allocateDonorWork(){
        // Two entries per pixel suffice even when both eyes are entirely active.
        // Reject grids that cannot be packed or dispatched in a single X dimension.
        if(width>4096 || height>4096)return false;
        const GLuint capacity=2u*GLuint(width)*GLuint(height);
        GLint maxGroups=0;
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT,0,&maxGroups);
        if((capacity+63u)/64u>GLuint(maxGroups))return false;
        if(!donorClassify)donorClassify=compileProjection(kSpatialDonor,"stereoDonorClassify",kDonorClassify);
        if(!donorSearch)donorSearch=compileProjection(kSpatialDonor,"stereoDonorSearch",kDonorSearch);
        if(!donorClassify || !donorSearch)return false;
        DisparityGpu::allocBuf(donorWork,capacity*sizeof(GLuint));
        DisparityGpu::allocBuf(donorDispatch,4*sizeof(GLuint),GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR || !donorWork || !donorDispatch){
            clearDonorWork();
            return false;
        }
        return true;
    }
    void clearDonorTargets(){
        glDeleteTextures(2,donorTargets);
        donorTargets[0]=donorTargets[1]=0;
        clearDonorWork();
        compactUnavailable=false;
        glDeleteBuffers(1,&revealTiles);
        glDeleteBuffers(1,&revealIndirect);
        glDeleteVertexArrays(1,&revealVao);
        revealTiles=revealIndirect=revealVao=0;
        donorsReady=false;
    }
    void clearTargets(){
        for(auto* group:{targets,reachTargets}){
            if(group[0] || group[1] || group[2])glDeleteTextures(3,group);
            for(int i=0;i<3;++i)group[i]=0;
        }
        clearDonorTargets();
        endpoints[0]=endpoints[1]={};
        recentEndpoint=1;
        resolvedReach=resolvedView=0;
        width=height=0;
    }
    bool allocate(int w,int h){
        if(w!=width || h!=height){
            clearTargets();
            width=w;
            height=h;
        }
        glActiveTexture(GL_TEXTURE9);
        const auto storage=[](GLuint& texture,GLenum format,GLint filter,int w,int h){
            if(texture)return true;
            glGenTextures(1,&texture);
            if(!texture)return false;
            glBindTexture(GL_TEXTURE_2D,texture);
            glTexStorage2D(GL_TEXTURE_2D,1,format,w,h);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,filter);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,filter);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            return glGetError()==GL_NO_ERROR;
        };
        for(int i=0;i<3;++i){
            if(!storage(targets[i],GL_RGBA16F,GL_LINEAR,w,h) || !storage(reachTargets[i],GL_RGBA16F,GL_LINEAR,w,h))return false;
        }
        glBindTexture(GL_TEXTURE_2D,0);
        return true;
    }
public:
    StereoProjector()=default;
    StereoProjector(const StereoProjector&)=delete;
    StereoProjector& operator=(const StereoProjector&)=delete;
    ~StereoProjector(){release();}
    void release(){
        clearTargets();
        if(interp)glDeleteProgram(interp);
        if(program)glDeleteProgram(program);
        if(donorProgram)glDeleteProgram(donorProgram);
        if(donorClassify)glDeleteProgram(donorClassify);
        if(donorSearch)glDeleteProgram(donorSearch);
        donorProgram=donorClassify=donorSearch=0;
        donorsUnavailable=false;
        wideInterval=false;
        interp=program=0;
        unavailable=false;
    }
    GLuint reachTexture() const {return resolvedReach;}

    GLuint donorTexture(int eye) const {return donorsReady?donorTargets[eye]:0;}
    GLuint revealTilesBuffer() const {return donorsReady?revealTiles:0;}
    GLuint revealIndirectBuffer() const {return donorsReady?revealIndirect:0;}
    uint64_t endpointBuildCount() const {return endpointBuilds;}

    void bindRevealTiles() const {
        glBindVertexArray(revealVao);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,revealTilesBuffer());
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER,revealIndirectBuffer());
    }

    void drawRevealTiles(int stream,GLint gridLocation,GLint strideLocation,GLint streamLocation) const {
        glUniform2i(gridLocation,width,height);
        glUniform1ui(strideLocation,GLuint((width+7)/8)*GLuint((height+7)/8));
        glUniform1ui(streamLocation,GLuint(stream));
        // GLES names the indirect instanced entry point glDrawArraysIndirect.
        glDrawArraysIndirect(GL_TRIANGLES,reinterpret_cast<const void*>(uintptr_t(stream)*4*sizeof(GLuint)));
    }

    static void unbindRevealTiles(){
        glBindVertexArray(0);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER,0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
    }

    // Use the resolved camera-space color. A midpoint calls this after rendering
    // that color from the same guide that transported its view and reach maps.
    bool resolveDonors(GLuint cameraRgb){
        donorsReady=false;
        if(!cameraRgb || !resolvedView || donorsUnavailable)return false;
        glActiveTexture(GL_TEXTURE7);
        const auto disableDonors=[&](){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            glBindTexture(GL_TEXTURE_2D,0);
            glActiveTexture(GL_TEXTURE0);
            clearDonorTargets();
            donorsUnavailable=true;
            LOGE("STEREO donor setup unavailable, using full reveal");
            return false;
        };
        const unsigned cols=(width+7)/8,rows=(height+7)/8;
        if(!donorTargets[0]){
            glGenTextures(2,donorTargets);
            for(GLuint texture:donorTargets){
                glBindTexture(GL_TEXTURE_2D,texture);
                glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,width,height);
                glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
                glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
                glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            }
            // Both the combined and compact classification shaders require
            // backed RevealTiles and RevealIndirect storage blocks.
            glGenBuffers(1,&revealTiles);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,revealTiles);
            glBufferData(GL_SHADER_STORAGE_BUFFER,2*GLsizeiptr(cols)*rows*sizeof(GLuint),nullptr,GL_DYNAMIC_COPY);
            glGenBuffers(1,&revealIndirect);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,revealIndirect);
            glBufferData(GL_SHADER_STORAGE_BUFFER,8*sizeof(GLuint),nullptr,GL_DYNAMIC_DRAW);
            glGenVertexArrays(1,&revealVao);
            if(glGetError()!=GL_NO_ERROR || !donorTargets[0] || !donorTargets[1] ||
               !revealTiles || !revealIndirect || !revealVao)return disableDonors();
        }
        if(!donorWork && !compactUnavailable)
            compactUnavailable=!allocateDonorWork();
        const bool compact=donorWork && donorDispatch;
        if(!compact && !donorProgram){
            donorProgram=compileProjection(kSpatialDonor,"stereoSpatialDonor");
            if(!donorProgram)return disableDonors();
        }
        // Previous eyes may still sample the donors and read the tile list,
        // even when an endpoint cache hit skipped all projection dispatches.
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        const GLuint commands[]={6,0,0,0,6,0,0,0};
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,revealIndirect);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,sizeof(commands),commands);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,revealTiles);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,revealIndirect);
        if(compact){
            const GLuint command[]={0,1,1,0}; // dispatch XYZ followed by donorCount
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,donorDispatch);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,sizeof(command),command);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,donorWork);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,donorDispatch);
        }
        const GLuint inputs[]={resolvedView,resolvedReach,cameraRgb};
        for(int i=0;i<3;++i){
            glActiveTexture(GL_TEXTURE7+i);
            glBindTexture(GL_TEXTURE_2D,inputs[i]);
        }
        const auto useDonorProgram=[&](GLuint id){
            glUseProgram(id);
            glUniform4fv(0,1,donorProjection.data());
            glUniform2i(2,width,height);
        };
        for(int i=0;i<2;++i)
            glBindImageTexture(i,donorTargets[i],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        useDonorProgram(compact?donorClassify:donorProgram);
        glDispatchCompute(cols,rows,1);
        if(compact){
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_COMMAND_BARRIER_BIT|
                            GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            useDonorProgram(donorSearch);
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,donorDispatch);
            glDispatchComputeIndirect(0);
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,0);
        }
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|
                        GL_SHADER_STORAGE_BARRIER_BIT|GL_COMMAND_BARRIER_BIT|GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,0);
        for(int i=0;i<2;++i)
            glBindImageTexture(i,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        for(int unit=9;unit>=7;--unit){
            glActiveTexture(GL_TEXTURE0+unit);
            glBindTexture(GL_TEXTURE_2D,0);
        }
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(0);
        donorsReady=glGetError()==GL_NO_ERROR;
        donorsUnavailable=!donorsReady;
        if(donorsUnavailable)LOGE("STEREO spatial donor pass unavailable");
        return donorsReady;
    }

    // For intervals the guide, phase and both input pairs must already use
    // the same canonical source order. Texture units 7..11 and images 0..1 are scratch.
    bool midpoint() const {return resolvedView && resolvedView==targets[2];}

    GLuint resolve(GLuint a,float shift,float conv,GLuint b=0,GLuint guide=0,float phase=0.f,
                   float cropScale=1.f,GLuint rgbA=0,GLuint rgbB=0,float hpX=0.f,
                   uint64_t verA=0,uint64_t verB=0,GLuint pointA=0,GLuint pointB=0){
        resolvedReach=resolvedView=0;
        donorsReady=false;
        if(!a || !(shift>0.f) || unavailable ||
           !(std::isfinite(cropScale) && cropScale>0.f && cropScale<=1.f))return 0;
        const float projectionShift=shift*cropScale;
        const float comfortShift=shift;
        const float maxHpX=std::min(shift*0.32f,std::max(0.f,0.054f-shift));
        const float hpProj=(std::isfinite(hpX)?std::clamp(hpX,-maxHpX,maxHpX):0.f)*cropScale;
        if(!(projectionShift>0.f))return 0;
        const bool between=b && guide && phase>0.f && phase<1.f;
        if(!program)program=compileProjection(kernel,"stereoProjector");
        if(between && !interp)compileInterval();
        if(!program || (between && !interp)){
            unavailable=true;
            return 0;
        }
        const GLuint source=b && phase>=1.f?b:a;
        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_2D,source);
        GLint w=0,h=0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&w);
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_HEIGHT,&h);
        // Shared scanline halo fits radius <= 40 on each side of the 64-wide tile.
        if(w>1024 || (w>0 && !(0.60f*(projectionShift+std::abs(hpProj))*float(w)<=38.f))){
            glBindTexture(GL_TEXTURE_2D,0);
            glActiveTexture(GL_TEXTURE0);
            return 0;
        }
        const bool reuseTargets=w==width && h==height;
        if(w<1 || h<1 || !allocate(w,h)){
            glActiveTexture(GL_TEXTURE7);glBindTexture(GL_TEXTURE_2D,0);
            glActiveTexture(GL_TEXTURE0);
            release();
            LOGE("STEREO projection storage unavailable, keeping scalar depth");
            unavailable=true;
            return 0;
        }
        const auto bind=[&](unsigned unit,GLuint texture){
            glActiveTexture(GL_TEXTURE0+unit);
            glBindTexture(GL_TEXTURE_2D,texture);
        };
        const auto setProjection=[&](GLuint id){
            glUseProgram(id);
            glUniform4f(0,projectionShift,conv,comfortShift,hpProj);
            glUniform2i(2,w,h);
        };
        const auto barrier=[](){
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        };
        const GLuint groups=(GLuint(w)+63u)/64u;
        const bool takeB=b && phase>=1.f;
        const std::array<float,4> optics{projectionShift,conv,comfortShift,hpProj};
        const Endpoint requested[2]={{source,takeB?rgbB:rgbA,takeB?pointB:pointA,takeB?verB:verA,w,h,optics},
                                     {b,rgbB,pointB,verB,w,h,optics}};
        const int count=between?2:1;
        int slots[2]={-1,-1};
        for(int i=0;i<count;++i){
            for(int slot=0;slot<2;++slot)
                if(endpoints[slot].matches(requested[i]))slots[i]=slot;
        }
        // A midpoint overwrites slot 2 even if both endpoints are cached.
        if(reuseTargets && (between || slots[0]<0))
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        for(int i=0;i<count;++i){
            if(slots[i]>=0)continue;
            if(i==1 && endpoints[slots[0]].matches(requested[1])){
                slots[1]=slots[0];
                continue;
            }
            int slot=1-recentEndpoint;
            if(requested[0].version==0 && requested[1].version==0)slot=i;
            else if(slots[1-i]>=0)slot=1-slots[1-i];
            slots[i]=slot;
            recentEndpoint=slot;
            const auto& input=requested[i];
            bind(7,input.depth);
            bind(8,input.rgb);
            bind(9,input.point);
            setProjection(program);
            glUniform1i(3,input.rgb!=0);
            glUniform1i(4,input.point!=0);
            glBindImageTexture(0,targets[slot],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(1,reachTargets[slot],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(groups,(GLuint(h)+1u)/2u,1);
            barrier();
            endpoints[slot]=input;
            ++endpointBuilds;
        }
        if(between){
            bind(9,guide);
            bind(7,targets[slots[0]]);
            bind(8,targets[slots[1]]);
            bind(10,reachTargets[slots[0]]);
            bind(11,reachTargets[slots[1]]);
            setProjection(interp);
            glUniform1f(1,phase);
            glBindImageTexture(0,targets[2],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(1,reachTargets[2],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(wideInterval?(GLuint(w)+255u)/256u:groups,GLuint(h),1);
            barrier();
        }
        glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        for(int i=11;i>=7;--i){glActiveTexture(GL_TEXTURE0+i);glBindTexture(GL_TEXTURE_2D,0);}
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(0);
        if(glGetError()!=GL_NO_ERROR){
            LOGE("STEREO camera projection unavailable, keeping scalar depth");
            unavailable=true;return 0;
        }
        const int result=between?2:slots[0];
        resolvedReach=reachTargets[result];
        resolvedView=targets[result];
        donorProjection=optics;
        recentEndpoint=between?slots[1]:slots[0];
        if(!between)resolveDonors(requested[0].rgb);
        return resolvedView;
    }
};

} // namespace pilivr
