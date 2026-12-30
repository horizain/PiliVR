#pragma once
#include <string>
#include <string_view>

namespace pilivr {

// Compiled into both eye programs (ordinary and guided variants). The
// same projected texture must identify the same source pixel in every pass.
inline constexpr char kProjectedLayers[]=R"glsl(
// Each channel contains an inverse of the projected source scanline.
// Negative alpha distinguishes this from scalar and full LDI surfaces.
// Compose the shared head transform *before* the two eye projections.
// Scaling an already projected offset would change the sampling bounds
// independently for the two eyes.
vec2 headSample(vec2 p,vec4 rect,float depth,float hpX,float hpY){
    float z=comfortableDisp(depth-.5-convBase,offset);
    return clamp(p+vec2(hpX,-hpY)*rect.zw*z,rect.xy,rect.xy+rect.zw);
}
float visibleOffset(vec3 layers){
    return (eye==0?layers.x:layers.y)-convBase;
}
float err2(vec3 c){return dot(c,c);}

// Trim the base shader from the reach helpers through the horizontal cliff marker.
float eyeReachAt(highp sampler2D reachMap,vec2 uv){
    vec2 reach=textureLod(reachMap,uv,0.).rg;
    return eye==0?reach.x:reach.y;
}
bool insideCrop(vec2 uv,vec4 rect){
    return all(greaterThanEqual(uv,rect.xy)) && all(lessThanEqual(uv,rect.xy+rect.zw));
}
float rawCameraDepth(highp sampler2D surface,highp sampler2D reachMap,int hasReachMap,vec2 uv){
    vec4 rf=textureLod(reachMap,uv,0.);
    return hasReachMap!=0 && rf.a>.5?rf.b:textureLod(surface,uv,0.).r;
}
#ifndef PILI_DONOR_ONLY_REVEAL
bool cleanDonor(highp sampler2D surface,highp sampler2D reachMap,vec2 uv,float dBg,out float dm){
    vec3 m=textureLod(surface,uv,0.).gba;
    dm=visibleOffset(m);
    return eyeReachAt(reachMap,uv)<=.01 && abs(dm-dBg)<=.035 && abs(m.x-m.y)<=.035;
}
#endif

bool bgCacheFootprint(highp sampler2D geom,vec2 want,float dBg,ivec2 dims,
                      out ivec2 i0,out vec4 weights,out float coverage,out float total){
    vec2 fc=want*vec2(dims)-0.5;
    i0=ivec2(floor(fc));
    vec2 f=clamp(fc-vec2(i0),0.0,1.0);
    weights=vec4(0.0);
    coverage=0.0;
    total=0.0;
    for(int y=0;y<2;++y){
        for(int x=0;x<2;++x){
            ivec2 at=clamp(i0+ivec2(x,y),ivec2(0),dims-1);
            vec4 g=texelFetch(geom,at,0);
            if(!(g.a>=0.95 && g.g<=30.0 && g.b<=0.012))continue;
            float diff=abs(comfortableDisp(g.r-0.5-convBase,offset)-dBg);
            if(diff>0.045)continue;
            float w=(x==0?1.0-f.x:f.x)*(y==0?1.0-f.y:f.y);
            float ageW=1.0-smoothstep(15.0,30.0,g.g);
            float depthW=1.0-smoothstep(0.020,0.045,diff);
            float varW=1.0-smoothstep(0.004,0.012,g.b);
            float cw=w*ageW*depthW*varW;
            weights[2*y+x]=cw;
            total+=cw;
            coverage+=w;
        }
    }
    return coverage>0.25 && total>1e-4;
}

bool blendBgCache(highp sampler2D col,ivec2 dims,ivec2 i0,vec4 weights,float coverage,float total,
                  float trust,out vec3 tempCol,out float tempW){
    vec3 colSum=vec3(0.0);
    for(int y=0;y<2;++y){
        for(int x=0;x<2;++x){
            float weight=weights[2*y+x];
            if(weight>0.0){
                ivec2 at=clamp(i0+ivec2(x,y),ivec2(0),dims-1);
                colSum+=weight*texelFetch(col,at,0).rgb;
            }
        }
    }
    tempCol=colSum/total;
    float extLock=smoothstep(0.20,0.65,trust);
    float covW=smoothstep(0.25,0.50,coverage);
    tempW=clamp((total/max(coverage,1e-4))*extLock*covW,0.0,1.0);
    return true;
}

float cameraDispAt(highp sampler2D surface,highp sampler2D reachMap,int hasReachMap,vec2 p){
    return comfortableDisp(rawCameraDepth(surface,reachMap,hasReachMap,p)-0.5-convBase,offset);
}

// Direct callers can supply a specific witness, which must itself be fresh.
bool sampleBgCache(highp sampler2D col,highp sampler2D geom,vec2 want,vec2 extPos,
                   float dBg,vec4 rect,out vec3 tempCol,out float tempW){
    tempCol=vec3(0.0);
    tempW=0.0;
    if(!insideCrop(want,rect) || !insideCrop(extPos,rect))return false;
    ivec2 dims=textureSize(geom,0);
    ivec2 at=clamp(ivec2(extPos*vec2(dims)),ivec2(0),dims-1);
    vec4 g=texelFetch(geom,at,0),c=texelFetch(col,at,0);
    ivec2 base;
    vec4 weights;
    float coverage,total;
    if(!(g.a>=0.95 && g.g<=0.001 && c.a>0.20) ||
       !bgCacheFootprint(geom,want,dBg,dims,base,weights,coverage,total))return false;
    return blendBgCache(col,dims,base,weights,coverage,total,c.a,tempCol,tempW);
}

bool sampleBgCache(highp sampler2D col,highp sampler2D geom,vec2 want,vec2 source,
                   vec2 stepX,highp sampler2D surface,highp sampler2D reachMap,int hasReachMap,
                   float dBg,vec4 rect,out vec3 tempCol,out float tempW){
    tempCol=vec3(0.0);
    tempW=0.0;
    if(!insideCrop(want,rect))return false;
    ivec2 dims=textureSize(geom,0);
    ivec2 base;
    vec4 weights;
    float coverage,total;
    if(!bgCacheFootprint(geom,want,dBg,dims,base,weights,coverage,total))return false;
    ivec2 depthDims=textureSize(surface,0);
    for(int j=1;j<=6;++j){
        vec2 probe=source-float(j)*stepX;
        if(!insideCrop(probe,rect))break;
        ivec2 dp=clamp(ivec2(probe*vec2(depthDims)),ivec2(0),depthDims-1);
        vec4 reach=texelFetch(reachMap,dp,0);
        float physical=hasReachMap!=0 && reach.a>0.5?reach.b:texelFetch(surface,dp,0).r;
        if(abs(comfortableDisp(physical-0.5-convBase,offset)-dBg)>0.035)break;
        ivec2 at=clamp(ivec2(probe*vec2(dims)),ivec2(0),dims-1);
        vec4 g=texelFetch(geom,at,0),c=texelFetch(col,at,0);
        if(g.a<0.95)continue;
        if(g.g<=0.001 && c.a>0.20)
            return blendBgCache(col,dims,base,weights,coverage,total,c.a,tempCol,tempW);
        // The first background texel may include the silhouette footprint.
        // A stale or contradicted witness any farther out blocks the path.
        if(j==1 && g.g>0.001 && g.g<1.0 && c.a<=0.05)continue;
        if(g.g>0.001 || c.a<=0.05)break;
    }
    return false;
}

#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_GUIDED_EYES)
vec4 spatialDonorAt(ivec2 at){
    return eye==0?texelFetch(donorL,at,0):texelFetch(donorR,at,0);
}
#endif

vec3 correctExteriorFringe(highp sampler2D img,highp sampler2D surface,highp sampler2D reachMap,
                          int hasReachMap,vec2 source,vec2 stepX,float stepY,vec4 rect,
                          float dBg,vec3 original,vec3 frontRef,vec3 baseCol){
    vec2 p2=source-2.0*stepX,p3=source-3.0*stepX;
    if(!insideCrop(source,rect) || !insideCrop(p2,rect) || !insideCrop(p3,rect))return baseCol;
    float d2=cameraDispAt(surface,reachMap,hasReachMap,p2);
    float d3=cameraDispAt(surface,reachMap,hasReachMap,p3);
    if(abs(d2-dBg)>0.025 || abs(d3-dBg)>0.025)return baseCol;
    vec3 c2=textureLod(img,p2,0.0).rgb,c3=textureLod(img,p3,0.0).rgb;
    if(err2(c2-c3)>=0.015)return baseCol;

    vec3 bg=0.6*c2+0.4*c3;
    vec3 axis=frontRef-bg;
    float span=dot(axis,axis);
    float diffBg=err2(original-bg);
    float alpha=clamp(dot(original-bg,axis)/max(span,1e-4),0.0,1.0);
    float residual=err2(original-mix(bg,frontRef,alpha));
    bool mixtureMatch=span>0.025 && alpha>0.06 && alpha<0.80 &&
                      diffBg>0.004 && residual<0.20*diffBg+0.001;
    if(!mixtureMatch)return baseCol;

    // A matching contrast pair on an adjacent background row is evidence
    // that the exterior edge belongs to the scene.
    const float rows[4]=float[4](-1.0,1.0,-4.0,4.0);
    for(int i=0;i<4;++i){
        vec2 dy=vec2(0.0,rows[i]*stepY);
        if(!insideCrop(source+dy,rect) || !insideCrop(p2+dy,rect))continue;
        if(abs(cameraDispAt(surface,reachMap,hasReachMap,source+dy)-dBg)>0.035)continue;
        vec3 sAtRow=textureLod(img,source+dy,0.0).rgb;
        vec3 p2AtRow=textureLod(img,p2+dy,0.0).rgb;
        if(max(err2(sAtRow-original),err2(p2AtRow-c2))<0.25*diffBg)return baseCol;
    }

    float dSrc=cameraDispAt(surface,reachMap,hasReachMap,source);
    vec3 midway=textureLod(img,source-0.5*stepX,0.0).rgb;
    float midAlpha=dot(midway-bg,axis)/span;
    float midDiff=err2(midway-bg);
    bool sameMixture=midAlpha>0.03 && midAlpha<0.80 &&
                     err2(midway-mix(bg,frontRef,midAlpha))<0.20*midDiff+0.001;
    vec3 cOrig=original-vec3(dot(original,vec3(0.333333)));
    vec3 cBg=bg-vec3(dot(bg,vec3(0.333333)));
    vec3 cFg=frontRef-vec3(dot(frontRef,vec3(0.333333)));
    bool chromaCue=err2(cOrig-cBg)>0.0003 && dot(cOrig-cBg,cFg-cBg)>0.0002;
    if(dSrc<=dBg+0.012 && !(sameMixture && chromaCue))return baseCol;
    float fringeW=1.0-smoothstep(0.001,0.20*diffBg+0.001,residual);
    return mix(baseCol,bg,0.75*fringeW);
}

#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_GUIDED_EYES)
float donorColorSafety(vec3 value,vec3 exterior,vec3 foreground){
    float contrast=err2(foreground-exterior);
    float thresh=max(1e-6,min(0.035,0.16*contrast));
    return mix(1.0,smoothstep(0.75*thresh,1.25*thresh,err2(value-foreground)),
               smoothstep(0.025,0.055,contrast));
}
#endif

#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_GUIDED_EYES)
bool useSpatialDonors(){
#ifdef PILI_DONOR_ONLY_REVEAL
    return true;
#else
    return hasDonorMap!=0;
#endif
}

// Confidence smoothing cannot invent a path. Match the actual donor
// rows (not the relative offsets) and leave a rejected center untouched.
float compatibleConfidence(vec4 center,ivec2 at,ivec2 grid,float K){
    float sum=2.*center.z,total=2.;
    for(int j=-1;j<=1;j+=2){
        ivec2 p=at+ivec2(0,j);
        if(p.y<0 || p.y>=grid.y)continue;
        vec4 tap=spatialDonorAt(p);
        if(tap.z<=.01 || abs(tap.w-center.w)*K>.20 || abs(tap.w-center.w)>.012)continue;
        if(any(notEqual(sign(tap.xy),sign(center.xy))))continue;
        vec2 delta=tap.xy+float(j)-center.xy;
        if((center.x!=0. && delta.x!=0.) || (center.y!=0. && delta.y!=0.))continue;
        sum+=tap.z;
        total+=1.;
    }
    return sum/total;
}

bool donorVisible(vec2 want,float row,vec4 rect,float bg,float scale,ivec2 grid){
    vec2 uv=vec2(want.x,row);
    if(!insideCrop(uv,rect))return false;
    ivec2 p=clamp(ivec2(uv*vec2(grid)),ivec2(0),grid-1);
    float z=texelFetch(reachMap,p,0).b;
    float d=comfortableDisp(z-.5-convBase,offset);
    if(abs(d-bg)>.035)return false;
    uv.x+=(eye==0?scale:-scale)*d;
    if(!insideCrop(uv,rect))return false;
    p=clamp(ivec2(uv*vec2(grid)),ivec2(0),grid-1);
    vec3 v=texelFetch(depthMap,p,0).gba;
    float error=abs(visibleOffset(v)-d);
    return v.z<0. && texelFetch(reachMap,p,0)[eye]<=.008 && error<.03 && error*scale*float(grid.x)<=.55;
}

void sampleSpatialDonor(highp sampler2D img,vec4 donor,ivec2 at,ivec2 grid,vec2 dst,vec2 want,
                        vec4 rect,float bg,float scale,vec3 donorExterior,vec3 donorForeground,
                        inout vec3 spatialFill,inout float spatialW){
    // Borrow only from a covering cell when the nearest one has no
    // reveal. A failed search on a valid plane can indicate a barrier.
    if(donor.z<=.01 && donor.w>.5){
        int other=int(floor(dst.x*float(grid.x)-0.5));
        if(other==at.x)++other;
        if(other>=0 && other<grid.x){
            at.x=other;
            donor=spatialDonorAt(at);
        }
    }
    if(donor.z>0.01 && (donor.x!=0.0 || donor.y!=0.0)){
        float K=scale*float(grid.x);
        if(abs(donor.w-bg)>.025 || K*abs(donor.w-bg)>.55)return;
        vec2 rows=dst.y+donor.xy/float(grid.y);
        if(donor.x!=0. && !donorVisible(want,rows.x,rect,bg,scale,grid))return;
        if(donor.y!=0. && !donorVisible(want,rows.y,rect,bg,scale,grid))return;
        donor.z=compatibleConfidence(donor,at,grid,K);
        // The depth cell validated its center. At native resolution
        // a sub-texel ray can still touch the silhouette of the donor row.
        if(donor.x!=0.0 && donor.y!=0.0){
            vec3 upper=textureLod(img,vec2(want.x,rows.x),0.0).rgb;
            vec3 lower=textureLod(img,vec2(want.x,rows.y),0.0).rgb;
            float agreement=1.0-smoothstep(0.006,0.030,err2(upper-lower));
            float safe=min(donorColorSafety(upper,donorExterior,donorForeground),
                           donorColorSafety(lower,donorExterior,donorForeground));
            if(safe>1e-3){
                spatialFill=mix(upper,lower,abs(donor.x)/(abs(donor.x)+abs(donor.y)));
                spatialW=min(donor.z,agreement)*safe;
            }
        }else{
            vec3 value=textureLod(img,vec2(want.x,donor.x!=0.0?rows.x:rows.y),0.0).rgb;
            float continuity=1.0-smoothstep(0.004,0.020,err2(value-donorExterior));
            float safe=donorColorSafety(value,donorExterior,donorForeground);
            if(safe>1e-3){
                spatialFill=value;
                spatialW=min(donor.z,0.55*continuity)*safe;
            }
        }
    }
}
#endif

#ifndef PILI_DONOR_ONLY_REVEAL
void scanBackgroundDonors(highp sampler2D img,highp sampler2D surface,highp sampler2D reachMap,
                       vec2 dims,vec2 dst,vec2 source,vec2 stepX,vec2 want,vec4 rect,float dBg,vec3 baseCol,vec3 c1,
                       inout vec3 spatialFill,inout float spatialW){
    vec3 sideCol[2]=vec3[2](baseCol,baseCol);
    float sideConf[2]=float[2](0.0,0.0);
    float sideDist[2]=float[2](1e4,1e4);
    bool sideFound[2]=bool[2](false,false);
    vec2 dstCol=clamp(dst,vec2(0.002),vec2(0.998));
    const float kSteps[7]=float[7](2.0,6.0,13.0,23.0,36.0,52.0,70.0);

    for(int si=0;si<2;++si){
        float dirY=si==0?-1.0:1.0;
        for(int k=0;k<7;++k){
            float j=kSteps[k];
            float py=dstCol.y+dirY*j/dims.y;
            float py2=py+dirY*2.0/dims.y;
            float py3=py+dirY*4.0/dims.y;
            if(py<0.015 || py>0.985)break;
            if(py2<0.01 || py2>0.99 || py3<0.01 || py3>0.99)break;
            if(!insideCrop(vec2(want.x,py),rect) || !insideCrop(vec2(want.x,py3),rect))continue;
            float dm,dm2,dm3;
            if(!cleanDonor(surface,reachMap,vec2(dstCol.x,py),dBg,dm) ||
               !cleanDonor(surface,reachMap,vec2(dstCol.x,py2),dBg,dm2) ||
               !cleanDonor(surface,reachMap,vec2(dstCol.x,py3),dBg,dm3))continue;
            vec3 cs=textureLod(img,vec2(want.x,py2),0.0).rgb;
            vec3 cc=textureLod(img,vec2(want.x,py3),0.0).rgb;
            float extX=clamp(source.x-stepX.x,rect.x,rect.x+rect.z);
            vec3 extAtDonor=textureLod(img,vec2(extX,py2),0.0).rgb;
            float vDiff=err2(cs-cc);
            float extMatch=1.0-smoothstep(0.008,0.055,err2(c1-extAtDonor));
            vec3 sideColor=0.5*(cs+cc);
            float colorGate=mix(1.0-smoothstep(0.025,0.055,err2(sideColor-baseCol)),1.0,extMatch);
            if(colorGate<=1e-3)continue;
            float vStable=1.0-smoothstep(0.002,0.025,vDiff);
            float dConf=1.0-smoothstep(0.010,0.035,abs(dm2-dBg));
            float conf=vStable*dConf*colorGate*(0.15+0.85*extMatch);
            if(conf<=0.05)continue;
            sideFound[si]=true;
            sideCol[si]=sideColor;
            sideConf[si]=conf;
            sideDist[si]=j;
            break;
        }
    }

    if(sideFound[0] && sideFound[1]){
        float agree=1.0-smoothstep(0.006,0.030,err2(sideCol[0]-sideCol[1]));
        float wDn=sideDist[0]/max(sideDist[0]+sideDist[1],1e-4);
        spatialFill=mix(sideCol[0],sideCol[1],wDn);
        spatialW=min(sideConf[0],sideConf[1])*agree;
    }
}

#endif

// A narrow mark is visible on its own ray but is not representative
// of the hidden wall. Look for the same material on BOTH sides in
// native RGB pixels. A silhouette has the near surface on one side.
float markConfidence(highp sampler2D img,vec2 uv,vec4 rect,vec3 raw,vec3 exterior,out vec3 wall){
    vec2 dx=vec2(1.5/float(textureSize(img,0).x),0.);
    wall=exterior;
    float contrast=err2(raw-exterior);
    if(contrast<=.004 || !insideCrop(uv-dx,rect) || !insideCrop(uv+dx,rect))return 0.;
    vec3 a=textureLod(img,uv-dx,0.).rgb,b=textureLod(img,uv+dx,0.).rgb;
    wall=.5*(a+b);
    float error=max(err2(a-b),err2(wall-exterior));
    float tolerance=min(.008,.2*contrast);
    return smoothstep(.004,.012,contrast)*(1.-smoothstep(.25*tolerance,tolerance,error));
}

// Gather only compatible background. A dark silhouette in the held
// footprint must never become a long, constant-colour fill.
vec3 localExterior(highp sampler2D img,highp sampler2D surface,highp sampler2D rm,
                   vec2 source,vec2 stepX,float dy,vec4 rect,float bg,vec3 anchor,vec3 front,bool useNative){
    // A depth-grid step can skip over a thin, independent RGB boundary.
    // Prefer a contiguous three-pixel footprint on the first exterior ray.
    vec2 pix=stepX*float(textureSize(surface,0).x)/float(textureSize(img,0).x);
    vec2 mid=source-stepX;
    vec2 a=mid+pix,b=mid-pix;
    if(useNative && insideCrop(a,rect) && insideCrop(b,rect)){
        vec3 m=textureLod(img,mid,0.).rgb;
        vec3 s=textureLod(img,a,0.).rgb;
        vec3 t=textureLod(img,b,0.).rgb;
        float fit=max(err2(s-m),err2(t-m));
        float dev=abs(cameraDispAt(surface,rm,1,mid)-bg);
        if((dev<=.035 || (dev<.085 && err2(m-textureLod(img,source,0.).rgb)<.004)) &&
           fit<.004 && err2(m-front)>max(.004,.25*err2(anchor-front))){
            // A one-row stripe can be flat across all three taps. Check both native
            // 1-row and fractional-scale 2-row/depth-grid vertical neighbors so
            // 1.25x/1.5x fractional scaling cannot leak a 1-row stripe (P1-4).
            float imgRow=1./float(textureSize(img,0).y);
            float wideRow=max(2.*imgRow,1./float(textureSize(surface,0).y));
            vec2 row=vec2(0.,imgRow),rowW=vec2(0.,wideRow);
            vec3 up=textureLod(img,clamp(mid-row,rect.xy,rect.xy+rect.zw),0.).rgb;
            vec3 down=textureLod(img,clamp(mid+row,rect.xy,rect.xy+rect.zw),0.).rgb;
            vec3 upW=textureLod(img,clamp(mid-rowW,rect.xy,rect.xy+rect.zw),0.).rgb;
            vec3 downW=textureLod(img,clamp(mid+rowW,rect.xy,rect.xy+rect.zw),0.).rgb;
            bool ok1=err2(up-down)>=.004 || min(err2(up-m),err2(down-m))<=.008;
            bool okW=err2(upW-downW)>=.004 || min(err2(upW-m),err2(downW-m))<=.008;
            if(ok1 && okW)
                return .25*(s+2.*m+t);
        }
    }
    vec3 sum=vec3(0.);
    float weight=0.;
    float contrast=err2(front-anchor);
    for(int j=-1;j<=1;++j){
        vec2 row=source+vec2(0.,float(j)*dy);
        for(int i=1;i<=7;++i){
            vec2 tap=row-stepX*float(i);
            if(!insideCrop(tap,rect))break;
            float depth=cameraDispAt(surface,rm,1,tap);
            if(abs(depth-bg)>.075)break;
            if(abs(depth-bg)>.045)continue;
            vec3 c=textureLod(img,tap,0.).rgb;
            if(contrast>.015 && err2(c-front)<.25*contrast)break;
            float fraction=dot(c-anchor,front-anchor)/max(contrast,.004);
            float w=1.-smoothstep(.01,.06,err2(c-anchor));
            if(contrast>.08 && abs(fraction)<.30 && err2(c-anchor)<.32)w=1.;
            w*=j==0?1.:.7;
            sum+=c*w;
            weight+=w;
        }
    }
    return weight>.5?sum/weight:anchor;
}

// At the far end of a reveal the inverse can already be on the background
// while the native RGB footprint still straddles the foreground.
vec3 farExterior(highp sampler2D img,highp sampler2D surface,highp sampler2D rm,
                 ivec2 inward,vec2 dst,vec2 source,vec2 stepX,vec4 rect,
                 float bg,float reach,vec3 original){
    if(inward.x<0 || inward.x>=textureSize(rm,0).x)return original;
    // On a diagonal a fractional reach may come from the other bilinear row.
    if(texelFetch(rm,inward,0)[eye]<=.008 && (reach<=0. || eyeReachAt(rm,dst+stepX)<=.008))
        return original;
    vec2 inner=source+1.5*stepX,outer=source-stepX;
    if(!insideCrop(inner,rect) || !insideCrop(outer,rect) ||
       cameraDispAt(surface,rm,1,inner)<=bg+.075 ||
       abs(cameraDispAt(surface,rm,1,outer)-bg)>.025)return original;
    vec3 front=textureLod(img,inner,0.).rgb;
    vec3 exterior=textureLod(img,outer,0.).rgb;
    vec3 raw=textureLod(img,source,0.).rgb;
    float diff=err2(raw-exterior);
    if(diff<=.004 || err2(front-exterior)<=.004 || err2(raw-front)>=.75*diff)return original;
    // Stop before crossing a second RGB boundary. At zero reach require
    // the halfway ray to favor the exterior, preserving visible marks.
    vec3 halfway=textureLod(img,source-.5*stepX,0.).rgb;
    float error=err2(halfway-exterior);
    if(error>=.5*diff || (reach<=0. && error>=err2(halfway-front)))return original;
    vec3 wall;
    float mark=markConfidence(img,source,rect,raw,exterior,wall);
    return mix(exterior,original,mark);
}

vec3 extendBackground(highp sampler2D img,highp sampler2D surface,vec2 dst,vec2 source,
                      vec3 original,vec3 layer,float scale,highp sampler2D rm,
                      int hasReachMap,float eyeReach,vec4 rect){
    if(layer.z>=0. || hasReachMap==0)return original;
    float side=eye==0?1.:-1.;
    ivec2 grid=textureSize(surface,0);
    vec2 dims=vec2(grid),stepX=vec2(side/dims.x,0.);
    float K=scale*dims.x;
    float visible=visibleOffset(layer),dBg=visible-eyeReach;
    ivec2 at=clamp(ivec2(floor(dst*dims)),ivec2(0),grid-1);
    if(eyeReach<=.008)
        return farExterior(img,surface,rm,at+ivec2(int(side),0),dst,source,stepX,rect,dBg,eyeReach,original);
    vec3 nextL=textureLod(surface,clamp(dst+stepX,rect.xy,rect.xy+rect.zw),0.).gba;
    float advance=1.-K*(visibleOffset(nextL)-visible);
    bool rim=advance>.12;
    // Reach goes to zero abruptly at the near rim. Interpolating it
    // through that endpoint would move the background towards the viewer.
    if(rim){
        ivec2 back=clamp(at-ivec2(int(side),0),ivec2(0),grid-1);
        float r=texelFetch(rm,back,0)[eye];
        float d=visibleOffset(texelFetch(surface,back,0).gba);
        if(r>.008 && abs(d-visible)*K<1.7)dBg=min(dBg,d-r);
    }
    // Transport can leave a single far sample inside a moving near
    // surface. A real held gap cannot have the near material immediately
    // on both sides and at the same native camera ray. Verify all three
    // before using that continuation. Leave the inverse and reach intact.
    float outer=visibleOffset(textureLod(surface,clamp(dst-1.5*stepX,rect.xy,rect.xy+rect.zw),0.).gba);
    if((outer-dBg)*K>2. && outer>=visible-.025){
        float inner=visibleOffset(textureLod(surface,clamp(dst+1.5*stepX,rect.xy,rect.xy+rect.zw),0.).gba);
        float nearDisp=max(inner,outer);
        vec2 nearRay=dst-vec2(side*scale*nearDisp,0.);
        if(abs(inner-outer)*K<.65 && insideCrop(nearRay,rect) &&
           abs(cameraDispAt(surface,rm,1,nearRay)-nearDisp)<.035)
            return textureLod(img,nearRay,0.).rgb;
    }
    vec2 want=dst-vec2(side*scale*dBg,0.);
    if(!insideCrop(want,rect))return original;
    vec2 outside=clamp(source-stepX,rect.xy,rect.xy+rect.zw);
    float best=abs(cameraDispAt(surface,rm,1,outside)-dBg);
    for(int i=2;i<=4 && best>.035;++i){
        vec2 probe=clamp(source-float(i)*stepX,rect.xy,rect.xy+rect.zw);
        float error=abs(cameraDispAt(surface,rm,1,probe)-dBg);
        if(error<best){best=error;outside=probe;}
        if(error>.085)break;
    }
    vec3 anchor=textureLod(img,outside,0.).rgb;
    vec2 frontPos=clamp(source+1.5*stepX,rect.xy,rect.xy+rect.zw);
    vec3 front=textureLod(img,frontPos,0.).rgb;
    float F=rim?visibleOffset(textureLod(surface,clamp(dst+2.*stepX,rect.xy,rect.xy+rect.zw),0.).gba):visible;
    vec3 observed=textureLod(img,want,0.).rgb;
    float dWant=cameraDispAt(surface,rm,1,want);
    float contrast=err2(front-anchor);
    // Require a clean camera footprint, not just a far depth at a mixed edge.
    bool direct=abs(dWant-dBg)<.020 && abs(cameraDispAt(surface,rm,1,want+.5*stepX)-dBg)<.025 &&
                eyeReachAt(rm,dst)>.008 && (contrast<.004 || err2(observed-front)>.25*contrast);
    vec3 temporal=vec3(0.);
    float history=0.;
    if(!direct && hasBgCache!=0)
        sampleBgCache(bgCacheCol,bgCacheGeom,want,source,stepX,surface,rm,1,dBg,rect,temporal,history);
    vec3 background=direct?observed:temporal;
    if(!direct && history<.999){
        vec3 fill=anchor;
        float weight=0.;
#if !defined(PILI_PROJECTED_EYES) && !defined(PILI_GUIDED_EYES)
        if(useSpatialDonors()){
            vec4 donor=spatialDonorAt(at);
            sampleSpatialDonor(img,donor,at,grid,dst,want,rect,dBg,scale,anchor,front,fill,weight);
        }
#ifndef PILI_DONOR_ONLY_REVEAL
        else
#endif
#endif
#ifndef PILI_DONOR_ONLY_REVEAL
        {
            scanBackgroundDonors(img,surface,rm,dims,dst,source,stepX,want,rect,dBg,anchor,anchor,fill,weight);
        }
#endif
        vec3 base=anchor;
        if(weight<.999){
            base=localExterior(img,surface,rm,source,stepX,1./dims.y,rect,dBg,anchor,front,
                               !rim || K*(F-visible)>.8);
            // Preserve verified architectural marks. Correct only an
            // unsupported mixed fringe, never an independent exterior edge.
            vec3 rawOriginal=textureLod(img,source,0.0).rgb;
            if(abs(cameraDispAt(surface,rm,1,source)-dBg)<=.025 &&
               err2(rawOriginal-anchor)>.004 && contrast<.025 &&
               cameraDispAt(surface,rm,1,frontPos)<=dBg+.075){
                base=correctExteriorFringe(img,surface,rm,1,source,stepX,1./dims.y,
                                           rect,dBg,rawOriginal,observed,original);
            }
            // An isolated mark belongs to its visible ray only. Continue
            // the flanking material into the gap, unless a donor wins.
            vec3 wall;
            float mark=markConfidence(img,outside,rect,anchor,rawOriginal,wall);
            base=mix(base,wall,mark);
        }
        background=mix(mix(base,fill,weight),temporal,history);
    }
    // With a coarse depth grid, the half-cell test in 'direct' can
    // straddle a silhouette even though the native wall ray is visible.
    // Restore an isolated mark only at its own background coordinate.
    float visibleWall=1.-smoothstep(.010,.025,abs(dWant-dBg));
    if(!direct && visibleWall>0.){
        vec3 wall;
        float mark=markConfidence(img,want,rect,observed,anchor,wall);
        background=mix(background,observed,visibleWall*mark);
    }
    // The interior contains no foreground. At the rim continue the
    // near ray and substitute just the old background part of its RGB.
    if(!rim)return background;
    if(F<visible-.025 || F<dBg+.025)return original;
    if(K*(F-visible)>.8)return background;
    vec2 ray=clamp(dst-vec2(side*scale*F,0.),rect.xy,rect.xy+rect.zw);
    vec3 c=textureLod(img,ray,0.).rgb;
    // The extrapolated near ray can still land on the wall. A mark
    // there cannot also be foreground coverage at the opposite rim.
    float behind=1.-smoothstep(.010,.025,abs(cameraDispAt(surface,rm,1,ray)-dBg));
    if(behind>0.){
        vec3 wall;
        float mark=markConfidence(img,ray,rect,c,background,wall);
        c=mix(c,background,behind*mark);
    }
    if(contrast<.004)return mix(background,c,smoothstep(.25,.85,advance));
    float alpha=clamp(dot(c-anchor,front-anchor)/contrast,0.,1.);
    vec3 residual=c-mix(anchor,front,alpha);
    float trust=1.-smoothstep(.04,.20,err2(residual)/contrast);
    vec3 matte=mix(background,front,alpha)+residual*smoothstep(0.,.4,alpha);
    return mix(mix(background,c,smoothstep(.25,.85,advance)),clamp(matte,0.,1.),trust);
}

// Classify at native movie resolution on the near continuation. The
// other endpoint is sampled along its own ray, never across hidden RGB.
float horizontalOwnership(vec2 center,vec4 rect,float start,ivec2 dims,float dirX,
                          float fx,float span,float da,float db,out vec3 unmix){
    unmix=vec3(0.);
    if(fx<=0. || fx>=1.)return clamp(fx,0.,1.);
    float x0=(start+.5)/float(dims.x)+dirX*max(da,db);
    vec3 c0=textureLod(movie,clamp(vec2(x0,center.y),rect.xy,rect.xy+rect.zw),0.).rgb;
    vec3 c1=textureLod(movie,clamp(vec2(x0+span/float(dims.x),center.y),rect.xy,rect.xy+rect.zw),0.).rgb;
    vec2 nearUv=clamp(center+vec2(dirX*max(da,db),0.),rect.xy,rect.xy+rect.zw);
    vec3 c=textureLod(movie,nearUv,0.).rgb;
    vec3 axis=c1-c0;
    float contrast=dot(axis,axis);
    float t=clamp(dot(c-c0,axis)/max(contrast,1e-4),0.,1.);
    vec3 residual=c-mix(c0,c1,t);
    float prior=1.-smoothstep(.40,.75,abs(t-fx));
    // Exact endpoint colours also occur on a very oblique edge. Fade
    // out the positional prior on those independently witnessed rays.
    float match=1.-smoothstep(.001,.025,min(err2(c-c0),err2(c-c1)));
    float trust=smoothstep(.004,.025,contrast)*
                (1.-smoothstep(.04,.20,err2(residual)/max(contrast,.004)))*max(prior,match);
    float w=mix(smoothstep(.15,.85,fx),smoothstep(.15,.85,t),trust);
    // Replace the mixed near contribution with the unmixed endpoint
    // plus its fit residual, weighted exactly once by native coverage.
    float alpha=da>db?1.-w:w;
    vec3 oldBg=da>db?c1:c0;
    vec3 newBg=textureLod(movie,clamp(center+vec2(dirX*min(da,db),0.),rect.xy,rect.xy+rect.zw),0.).rgb;
    // When both exterior rays already agree, retain the native mixture
    // exactly. Otherwise remove only the original backdrop.
    float same=1.-smoothstep(.002,.012,err2(newBg-oldBg));
    unmix=alpha*trust*(1.-same)*((da>db?c0:c1)-mix(c0,c1,t));
    return mix(w,da>db?0.:1.,same*trust);
}

float verticalOwnership(vec2 center,vec4 rect,ivec2 cell,ivec2 dims,float dirX,float projFy,float dRow0,float dRow1){
    bool near0=dRow0>=dRow1;
    float x0=center.x+dirX*dRow0;
    float x1=center.x+dirX*dRow1;
    float xNear=clamp(near0?x0:x1,rect.x,rect.x+rect.z);
    float y0=clamp((float(clamp(cell.y,0,dims.y-1))+.5)/float(dims.y),rect.y,rect.y+rect.w);
    float y1=clamp((float(clamp(cell.y+1,0,dims.y-1))+.5)/float(dims.y),rect.y,rect.y+rect.w);
    vec3 ref0=textureLod(movie,vec2(xNear,y0),0.).rgb;
    vec3 ref1=textureLod(movie,vec2(xNear,y1),0.).rgb;
    vec3 cur=textureLod(movie,vec2(xNear,center.y),0.).rgb;
    vec3 axis=ref1-ref0;
    float contrast=dot(axis,axis);
    float t=clamp(dot(cur-ref0,axis)/max(contrast,1e-4),0.,1.);
    vec3 residual=cur-mix(ref0,ref1,t);
    float colorTrust=smoothstep(.004,.025,contrast);
    float fitTrust=1.-smoothstep(.04,.20,err2(residual)/max(contrast,.004));
    float priorTrust=1.-smoothstep(.40,.75,abs(t-projFy));
    float trust=colorTrust*fitTrust*priorTrust;
    return mix(smoothstep(.15,.85,projFy),smoothstep(.15,.85,t),trust);
}

// BEGIN HORIZONTAL CLIFF
bool horizontalCliff(float drop,float before,float after){
    return drop>1.2 && drop>max(0.0,max(before,after))+0.35;
}
// END HORIZONTAL CLIFF

// Separable 1D occlusion-safe projection lookup:
//  - When a row disparity drop is concentrated relative to its flanks,
//    snap across the jump at f.x=0.5 for geometry
//    (q jumps strictly FORWARD, never backward!) and keep both clean endpoints for
//    occlusion-free AA color compositing.
//  - On non-occlusion spans (including reveal ramps), interpolate linearly across f.x.
//  - Blend row 0 and row 1 with fixed f.y -> convex combination of two monotone rows
//    is guaranteed monotonically non-decreasing everywhere with zero cell-boundary seams.
void evalRowProjected(highp sampler2D depthMap,ivec2 pI0,ivec2 dims,
                      vec3 v0,vec3 v1,float fx,float side,float pxScale,
                      out float rowDisp,out vec3 layerA,out vec3 layerB,out float blendB,out bool isOcc){
    float d0=visibleOffset(v0),d1=visibleOffset(v1);
    float occDrop=side*(d0-d1)*pxScale;
    isOcc=false;
    if(occDrop>1.2){
        float dPrev=visibleOffset(texelFetch(depthMap,clamp(pI0-ivec2(1,0),ivec2(0),dims-1),0).gba);
        float dNext=visibleOffset(texelFetch(depthMap,clamp(pI0+ivec2(2,0),ivec2(0),dims-1),0).gba);
        float before=side*(dPrev-d0)*pxScale;
        float after=side*(d1-dNext)*pxScale;
        isOcc=horizontalCliff(occDrop,before,after);
    }
    if(isOcc){
        // Snap strictly at fx=0.5 -> continuous at cell boundaries fx=0 (d0) & fx=1 (d1),
        // jumping strictly forward in source coordinate q with zero backward fold!
        rowDisp=(fx<0.5)?d0:d1;
        layerA=v0;
        layerB=v1;
        blendB=smoothstep(0.15,0.85,fx);
    }else{
        vec3 vm=mix(v0,v1,fx);
        rowDisp=mix(d0,d1,fx);
        layerA=vm;
        layerB=vm;
        blendB=0.0;
    }
}
)glsl";

inline constexpr char kSparseRevealVertex[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(std430,binding=0) readonly buffer RevealTiles { uint tiles[]; };
uniform ivec2 revealGrid;
uniform uint revealEyeStride;
uniform uint revealStream;
uniform vec4 sourceRect;
uniform vec2 headParallax;
uniform float offset;
out highp vec2 uv;

void main(){
    uint tile=tiles[revealStream*revealEyeStride+uint(gl_InstanceID)];
    vec2 origin=8.0*vec2(tile&65535u,tile>>16u);
    const vec2 corners[6]=vec2[6](vec2(0,1),vec2(1,1),vec2(0,0),
                                 vec2(0,0),vec2(1,1),vec2(1,0));
    // Cover the adjacent far cell, bilinear footprint and vertical head shift.
    float hp=min(abs(headParallax.y),offset*0.25);
    float padY=hp>1e-6?max(2.5,1.0+0.5*hp*sourceRect.w*float(revealGrid.y)):0.60;
    vec2 pad=vec2(1.60,padY);
    vec2 camera=(origin-pad+corners[gl_VertexID]*(8.0+2.0*pad))/vec2(revealGrid);
    vec2 viewport=clamp((camera-sourceRect.xy)/sourceRect.zw,0.0,1.0);
    uv=vec2(viewport.x,1.0-viewport.y);
    gl_Position=vec4(uv*2.0-1.0,0.0,1.0);
}
)glsl";

inline std::string donorRevealShader(std::string shader){
    const auto versionEnd=shader.find('\n');
    shader.replace(0,versionEnd+1,
        "#version 310 es\n#define PILI_PROJECTED_REVEAL 1\n#define PILI_DONOR_ONLY_REVEAL 1\n");
    return shader;
}

// Use the same classifier in the interval compute shader. Keeping its
// definition in the fragment source also lets offline replay extract it verbatim.
inline std::string withHorizontalCliff(std::string src){
    constexpr std::string_view token="// PILI_HORIZONTAL_CLIFF";
    constexpr std::string_view layers=kProjectedLayers;
    constexpr auto start=layers.find("bool horizontalCliff(");
    constexpr auto end=layers.find("// END HORIZONTAL CLIFF",start);
    const auto pos=src.find(token);
    if(pos!=std::string::npos)src.replace(pos,token.size(),layers.substr(start,end-start));
    return src;
}

inline std::string projectedShader(std::string src){
    constexpr char token[]="// PILI_PROJECTED_LAYERS";
    const auto pos=src.find(token);
    if(pos!=std::string::npos) src.replace(pos,sizeof(token)-1,kProjectedLayers);
    return src;
}

} // namespace pilivr
