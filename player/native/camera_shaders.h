#pragma once

// All textures in these passes are in decoder coordinates. Only the last
// vertex shader flips Y. Neither history nor the matte depends on an eye.
namespace pilivr::camera {

// Bound the two depth plateaux across a potential disocclusion. A long smooth
// gradient by itself is not an edge. Track the strongest local rise as well
// as the total range. Stage a horizontal strip once for the whole workgroup.
inline constexpr char bounds[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=64) in;
layout(binding=0) uniform highp sampler2D depthMap;
layout(binding=1) uniform highp sampler2D movie;
layout(rgba16f,binding=0) writeonly uniform highp image2D field;
layout(location=0) uniform int radius;
const int pad=32+2; // maximum radius and the two neighbours for sectionDepth
const float fullEdgeSpan=.14;
// A depth sample and three luma observations on the same camera column.
shared vec4 strip[64+2*pad];
shared float sectionDepth[64+2*pad];
float luma(vec2 p){
    return dot(textureLod(movie,p,0.).rgb,vec3(.25,.5,.25));
}
// Reject an isolated reversal inside a ramp when finding the support
// interval. Neither a thin feature nor its physical depth is removed
// from the range, slope measurements or the actual plateau fit.
float medianDepth(int i){
    vec2 a=vec2(strip[i-2].x,strip[i+1].x);
    vec2 b=vec2(strip[i-1].x,strip[i+2].x);
    vec2 low=min(a,b),high=max(a,b);
    float l=max(low.x,low.y),h=min(high.x,high.y);
    return clamp(strip[i].x,min(l,h),max(l,h));
}
// A single edge has one orientation. In a trough both directions may
// climb, even though neither starts with a descent. Use the first
// resolved excursion on either side to orient the section. Stop before
// the return slope on each side, including a return across a thin ridge.
ivec2 connectedSection(int center){
    vec2 low=vec2(sectionDepth[center]),high=low;
    vec2 relief=vec2(0.);
    ivec2 up=ivec2(radius+1),down=up;
    for(int k=1;k<=radius;k++){
        vec2 v=vec2(sectionDepth[center-k],sectionDepth[center+k]);
        low=min(low,v);
        high=max(high,v);
        // Largest ordered rise and fall along increasing camera X.
        // Walking left reverses the order of the two samples.
        relief=max(relief,max(high-v,v.yx-low.yx));
        up=mix(up,min(up,ivec2(k)),greaterThan(v-low,vec2(.055)));
        down=mix(down,min(down,ivec2(k)),greaterThan(high-v,vec2(.055)));
    }
    // The extremal samples can straddle the centre. A small ripple on
    // one lip must not cut off the other lip. Confirm a return across
    // the midpoint, or an independently resolved edge, before using the
    // original onset distances to exclude an intervening surface.
    relief=max(relief,high.yx-low);
    if(min(relief.x,relief.y)<min(.5*max(relief.x,relief.y),fullEdgeSpan))
        return ivec2(-radius,radius);
    // A positive slope falls to the left and rises to the right.
    int positive=min(down.x,up.y),negative=min(up.x,down.y);
    if(positive==negative){
        if(positive>radius)return ivec2(-radius,radius);
        float diff=sectionDepth[center+positive]-sectionDepth[center-positive];
        // In the middle of a thin slot (or strip), accept both lips,
        // but still stop at the next reversal beyond each lip.
        if(abs(diff)<.055){
            ivec2 stop=up.x==positive?down:up;
            return ivec2(1-stop.x,stop.y-1);
        }
        if(diff>0.)negative++;else positive++;
    }
    return positive<negative?ivec2(1-up.x,down.y-1):ivec2(1-down.x,up.y-1);
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy),size=imageSize(field);
    int lane=int(gl_LocalInvocationIndex);
    vec2 texel=1./vec2(size),dy=vec2(0.,5.*texel.y);
    for(int i=lane;i<64+2*pad;i+=64){
        int x=clamp(p.x-lane+i-pad,0,size.x-1);
        vec2 q=(vec2(x,p.y)+.5)*texel;
        strip[i]=vec4(texelFetch(depthMap,ivec2(x,p.y),0).b,
                      luma(q-dy),luma(q),luma(q+dy));
    }
    barrier();
    for(int i=lane+2;i<64+2*pad-2;i+=64)sectionDepth[i]=medianDepth(i);
    barrier();
    if(p.x>=size.x)return;
    int center=lane+pad;
    float z=strip[center].x,lo=z,hi=z,rise=0.;
    // The same support must determine the range, ramp test and both
    // weighted plateaux. A hidden third surface must not move the pivot.
    ivec2 section=connectedSection(center);
    float step2=0.,localStep=0.,line=0.;
    vec2 travel=vec2(0.);
    float prev=strip[center+section.x].x;
    for(int k=section.x;k<=section.y;k++){
        vec4 current=strip[center+k];
        float v=current.x,delta=v-prev;
        float radiusFraction=abs(float(k))/float(radius);
        if(k>=section.x+2){
            // Use the same centred two-texel footprint for RGB and depth.
            // A subpixel shift can split a contrast over adjacent samples.
            float local=1.-smoothstep(.40,.75,abs(float(k)-1.)/float(radius));
            vec4 change=current-strip[center+k-2];
            step2=max(step2,abs(change.x));
            localStep=max(localStep,local*abs(change.x));
            travel+=.5*local*max(vec2(change.x,-change.x),vec2(0.));
            // Minimum signed contrast across the three rows, either polarity.
            vec3 c=change.yzw;
            float aligned=max(min(c.x,min(c.y,c.z)),-max(c.x,max(c.y,c.z)));
            line=max(line,local*aligned);
        }
        rise=max(rise,abs(delta)*(1.-smoothstep(.70,1.,radiusFraction)));
        lo=min(lo,v);hi=max(hi,v);
        prev=v;
    }
    float rangeX=hi-lo;
    // Cover horizontal contours as well as vertical ones. The maximum
    // vertical head offset is one quarter of the horizontal parallax.
    vec4 crossSection;
    vec2 pos=(vec2(p)+.5)/vec2(size);
    vec2 stepY=vec2(0.,1./float(size.y));
    crossSection=vec4(textureLod(depthMap,pos-stepY*5.,0.).b,
                      textureLod(depthMap,pos-stepY*2.,0.).b,
                      textureLod(depthMap,pos+stepY*2.,0.).b,
                      textureLod(depthMap,pos+stepY*5.,0.).b);
    vec2 extrema=vec2(min(crossSection.x,crossSection.y),max(crossSection.x,crossSection.y));
    vec2 other=vec2(min(crossSection.z,crossSection.w),max(crossSection.z,crossSection.w));
    float vertical=max(max(abs(crossSection.y-z),abs(crossSection.z-z)),
                       max(abs(crossSection.x-crossSection.y),abs(crossSection.w-crossSection.z)));
    // Gentle ramps need no colour evidence. For a less diffuse transition
    // merge only across a continuous image edge. A rise AND a fall within
    // the footprint describe a thin surface, not a single sloping plane.
    float spanX=max(rangeX,.001);
    float gentle=1.-smoothstep(.125,.20,max(step2,vertical)/spanX);
    float support=max(gentle,smoothstep(.06,.18,line));
    float turn=min(travel.x,travel.y)/spanX;
    float broad=smoothstep(.08,.16,rangeX)*support*(1.-smoothstep(.12,.35,turn))*
        (1.-smoothstep(.50,.70,max(localStep,vertical)/spanX));
    float across=smoothstep(.045,.15,vertical);
    lo=min(lo,mix(z,min(extrema.x,other.x),across));
    hi=max(hi,mix(z,max(extrema.y,other.y),across));
    rise=max(rise,.54*vertical);
    float edge=smoothstep(.065,fullEdgeSpan,hi-lo)*smoothstep(.024,.058,rise);
    if(edge>0.){
        // Reconstruct BOTH surfaces in the camera. A categorical choice
        // of a winning link here would change the depth of the entire
        // footprint when two nearby edges exchange order.
        float pivot=.5*(lo+hi);
        float margin=.17*(hi-lo);
        // Samples on the transition bias the estimate of BOTH plateaux
        // towards the middle. Prefer support on the flat side of each lip.
        float span=hi-lo;
        vec2 total=vec2(0.),weight=vec2(0.);
        for(int k=section.x;k<=section.y;k++){
            float d=strip[center+k].x;
            float t=float(k)/float(radius);
            float spatial=(1.-t*t)/(1.+.13*float(k*k));
            vec2 offset=vec2(pivot-d,d-pivot);
            vec2 confidence=smoothstep(vec2(0.),vec2(margin),offset);
            confidence*=mix(vec2(.05),vec2(1.),smoothstep(vec2(.18*span),vec2(.48*span),offset));
            weight+=spatial*confidence;
            total+=spatial*confidence*d;
        }
        for(int k=0;k<4;++k){
            float v=crossSection[k];
            vec2 offset=vec2(pivot-v,v-pivot);
            vec2 confidence=smoothstep(vec2(0.),vec2(margin),offset);
            confidence*=mix(vec2(.05),vec2(1.),smoothstep(vec2(.18*span),vec2(.48*span),offset));
            float spatial=across*(k==1 || k==2?.54:.22);
            weight+=spatial*confidence;
            total+=spatial*confidence*v;
        }
        vec2 layers=total/max(weight,vec2(.0001));
        edge*=smoothstep(.0,.055,min(weight.r,weight.g));
        if(edge>.01){lo=layers.r;hi=layers.g;}
        else{lo=z;hi=z;edge=0.;}
    }else{lo=z;hi=z;}
    imageStore(field,p,vec4(lo,hi,z,edge*(1.-broad)));
}
)glsl";

// Extend paired depth into both plateaux. Transfer only when the observed
// material matches a flank. R is the background behind an occluder, not
// the nearest depth. A remains zero on single surfaces. A nonzero G-R
// records support for classifying background observations even there.
inline constexpr char extend[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D field;
layout(location=0) uniform ivec2 stride;
layout(location=1) uniform int resolveSlope;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
float pairSupport(vec2 layers,vec4 n){
    vec2 err=abs(n.rg-layers);
    return n.a*(1.-smoothstep(.04,.12,max(err.x,err.y)));
}
// The horizontal fits in bounds can disagree on successive rows. Use the
// second strongest compatible row, so an isolated fit cannot seed stripes.
// Only confidence travels across the footprint, never depth or colour.
vec4 resolveSurface(vec4 v,ivec2 i,ivec2 size){
    if(v.g-v.r<.055)return v;
    float best=0.,support=0.;
    // Visit every row in the vertical footprint plus one for confirmation.
    // Work outwards so coherent edges finish after two rows. Clamped copies
    // of the first or last row would count the same observation twice.
    for(int k=0;k<=2*(stride.y+1);++k){
        int j=(k+1)/2;
        ivec2 q=i+ivec2(0,(k&1)==0?j:-j);
        if(q.y<0 || q.y>=size.y)continue;
        float s=k==0?v.a:pairSupport(v.rg,texelFetch(field,q,0));
        if(s<.82 && i.x>0 && i.x+1<size.x){
            // Bridge a one-column dropout only between agreeing flanks.
            float l=pairSupport(v.rg,texelFetch(field,q-ivec2(1,0),0));
            float r=pairSupport(v.rg,texelFetch(field,q+ivec2(1,0),0));
            s=max(s,min(l,r));
        }
        support=max(support,min(best,s));
        best=max(best,s);
        if(support>=.82){
            if(v.a<.95)v.a=1.;
            return v;
        }
    }
    float pair=smoothstep(.05,.82,support);
    if(pair<1.){
        // A box filter limits the slope of an ambiguous inverse map.
        // Sample symmetrically in camera coordinates, before eye offsets.
        float z=0.;
        int stepX=max(1,(stride.x+3)/6);
        for(int k=-3;k<=3;++k)
            z+=texelFetch(field,clamp(i+ivec2(k*stepX,0),ivec2(0),size-1),0).b;
        v.rgb=mix(vec3(z/7.),v.rgb,pair);
    }
    v.a=pair;
    return v;
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec4 v=texelFetch(field,i,0);
    if(resolveSlope!=0)v=resolveSurface(v,i,size);
    if(v.a<.95){
        vec2 sums=vec2(0.),weights=vec2(0.);
        float evidence=0.;
        for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
            if(k==0 && j==0)continue;
            ivec2 q=clamp(i+ivec2(k,j)*stride,ivec2(0),size-1);
            vec4 n=texelFetch(field,q,0);
            float span=max(n.g-n.r,0.);
            vec2 diff=abs(n.gr-v.b);
            float limit=.04+.18*span;
            vec2 weight=1.-smoothstep(vec2(.025),vec2(limit),diff);
            // A path may already have crossed to the other lip of this
            // pair. Reject an intervening surface unrelated to either lip
            // or the local material, even if the endpoints agree.
            float mid=texelFetch(field,i+(q-i)/2,0).b;
            vec2 lip=abs(n.rg-mid);
            float mismatch=min(abs(mid-v.b),min(lip.x,lip.y));
            weight*=(1.-smoothstep(.025,limit,mismatch))*smoothstep(.055,.125,span);
            evidence+=weight.r+weight.g;
            if(k*k+j*j==2)weight*=.5;
            sums+=n.rg*weight;
            weights+=weight;
        }
        // Normalize the two roles together. Supply missing evidence from
        // the local plane up to one full vote. Distance only ranks votes:
        // a lone exact diagonal match can still carry its complete pair.
        vec2 delta=(sums-v.b*weights)*(min(1.,evidence)/max(.01,weights.r+weights.g));
        vec2 pair=v.bb+vec2(min(0.,delta.r),max(0.,delta.g));
        v.rg=mix(pair,v.rg,smoothstep(.0,.85,v.a));
    }
    imageStore(result,i,v);
}
)glsl";

// Smooth compatible pairs as a unit. The same nonnegative weights for
// both plateaux preserve their order even as the separation tends to zero.
inline constexpr char stabilize[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D field;
layout(location=0) uniform int radius;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
layout(rgba16f,binding=1) writeonly uniform highp image2D interiorMap;
// Both eyes need the same local reference on a small, rounded foreground.
// Keep it separate from geometry. This correction can move texture inside
// an opaque surface but never its silhouette, registration or visibility.
vec2 interiorOffset(ivec2 i,ivec2 size,vec4 v){
    float span=v.g-v.r;
    if(span<=.055)return vec2(0.);
    float interior=smoothstep(.055,.125,span)*smoothstep(.60,.90,(v.b-v.r)/span);
    if(interior<=0.)return vec2(0.);
    float total=v.g,weight=1.,lo=v.g,hi=v.g;
    for(int signX=-1;signX<=1;signX+=2){
        float link=1.,side=0.,edge=0.;
        // A bounded subject has a background on both sides. The full
        // fitting band is also the maximum extent of this search.
        for(int k=1;k<=2*radius;k++){
            int x=i.x+signX*k;
            if(x<0 || x>=size.x)break;
            vec2 n=texelFetch(field,ivec2(x,i.y),0).gb;
            float a=smoothstep(.28,.52,(n.y-v.r)/span);
            float taper=1.-smoothstep(1.5*float(radius),2.*float(radius),float(k));
            edge=max(edge,link*(1.-a)*taper);
            link=min(link,a);
            if(link<=0.)break;
            float z=mix(v.g,n.x,link);
            lo=min(lo,z);
            hi=max(hi,z);
            if(hi-lo>=.09)return vec2(0.);
            total+=link*n.x;
            side+=link;
        }
        // Fade the correction out at either side of the subject. Leave
        // the outer two depth texels and thin features untouched.
        interior*=edge*smoothstep(2.,4.,side);
        if(interior<=0.)return vec2(0.);
        weight+=side;
    }
    return (total/weight-v.gb)*interior*(1.-smoothstep(.04,.09,hi-lo));
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec4 v=texelFetch(field,i,0);
    if(v.a>0. && v.g>v.r){
        vec2 z=v.rg;
        float weight=1.;
        for(int y=-2;y<=2;++y){
            if(y==0)continue;
            vec4 n=texelFetch(field,clamp(i+ivec2(0,y),ivec2(0),size-1),0);
            vec2 err=abs(n.rg-v.rg);
            float w=(abs(y)==1?.8:.42)*n.a*(1.-smoothstep(.03,.09,max(err.x,err.y)));
            z+=w*n.rg;
            weight+=w;
        }
        v.rg=z/weight;
    }
    imageStore(result,i,v);
    imageStore(interiorMap,i,vec4(interiorOffset(i,size,v),0.,0.));
}
)glsl";

// Pre-multiplied foreground in source pixels. Only a narrow transition
// needs a colour solve. At a saturated silhouette against a neutral wall,
// brightness is a nuisance variable. Fit chroma first, falling back to
// luminance when the two materials have nearly the same chromaticity.
inline constexpr char matte[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D movie;
layout(binding=1) uniform highp sampler2D field;
layout(rgba8,binding=0) writeonly uniform highp image2D result;

vec3 chroma(vec3 c){return c-vec3(dot(c,vec3(.25,.5,.25)));}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 p=(vec2(i)+.5)/vec2(size);
    vec4 d=textureLod(field,p,0.);
    float span=max(.001,d.g-d.r),t=(d.b-d.r)/span;
    float prior=smoothstep(.28,.52,t);
    vec3 c=texelFetch(movie,i,0).rgb;
    // No absolute scene-depth cut. A single surface has no independently
    // composited foreground. The eye takes its colour straight from RGB.
    float a=prior;
    if(d.a<=.01){
        // Continue premultiplied coverage through the filter footprint
        // of the last subpixel edge. Pure single layers have zero span.
        imageStore(result,i,span>.04?vec4(c*a,a):vec4(0.));
        return;
    }
    vec2 pixel=1./vec2(textureSize(field,0));
    vec2 dx=vec2(1.3*pixel.x,0.),dy=vec2(0.,1.3*pixel.y);
    vec2 grad=vec2(textureLod(field,p+dx,0.).b-textureLod(field,p-dx,0.).b,
                   textureLod(field,p+dy,0.).b-textureLod(field,p-dy,0.).b);
    float delta=length(grad);
    vec3 premul=c*a;
    if(delta>max(.025,.30*span)){
        vec2 normal=pixel*(grad/delta);
        vec2 arm=1.85*normal;
        vec3 f=textureLod(movie,p+arm,0.).rgb;
        vec3 b=textureLod(movie,p-arm,0.).rgb;
        vec3 diff=f-b,cc=chroma(diff);
        float contrast=dot(diff,diff),energy=dot(cc,cc);
        float relative=energy/max(contrast,.0001);
        float mixChroma=max(smoothstep(.02,.10,energy),
                            smoothstep(.3,.9,relative)*smoothstep(.001,.012,energy));
        vec3 axis=mix(diff/max(.0001,contrast),cc/max(.0001,energy),mixChroma);
        vec3 weights=vec3(.25,.5,.25);
        // Keep chroma orthogonal to changes in the brightness of a wall.
        axis-=weights*(cc.x+cc.y+cc.z)*mixChroma/max(.0001,energy);
        vec3 inner=textureLod(movie,p+.60*normal,0.).rgb;
        vec3 outer=textureLod(movie,p-.60*normal,0.).rgb;
        float fi=clamp(dot(inner-b,axis),0.,1.);
        float fo=clamp(dot(outer-b,axis),0.,1.);
        float fit=clamp(dot(c-b,axis),0.,1.);
        // Only a connected transition in the direction of the depth
        // gradient can move the contour. Reject an isolated dark rim or
        // an interior highlight with the opposite ordering.
        fit=clamp(fit,min(fo,fi),max(fo,fi));
        float support=smoothstep(-.03,.5,fi-fo);
        // If both neighbours are a single pure material there is no
        // transition at this pixel. Keep it pure on its own side.
        float agreement=mix(1.-max(fi,fo),min(fi,fo),step(.5,prior));
        support=max(support,smoothstep(.76,.98,agreement));
        float confidence=smoothstep(.002,.018,contrast)*smoothstep(.30,.60,delta/span);
        confidence*=support;
        float reach=smoothstep(.60,1.,delta/span)*smoothstep(.035,.16,contrast);
        float band=smoothstep(.08,.32,t)*(1.-smoothstep(.48,.75,t));
        confidence*=mix(band,1.,reach);
        a=mix(prior,fit,confidence);
        // Borrowing the colour from inside a textured subject at high
        // coverage creates a second chroma edge. Solve C = aF + (1-a)B
        // directly in premultiplied space. At low coverage or when only
        // chroma is reliable, retain the fitted foreground as the prior.
        vec3 separated=clamp(c-(1.-a)*b,vec3(0.),vec3(a));
        float solve=a*a/(a*a+(1.-a)*(1.-a));
        solve=mix(solve,smoothstep(.78,.995,a),mixChroma);
        premul=mix(c*a,mix(f*a,separated,solve),confidence);
    }
    imageStore(result,i,vec4(premul,a));
}
)glsl";

// Score integer translations between consecutive source frames. The
// 128 anchors live on a fixed source lattice, independent of the colour
// cache, its phase and the inferred layers. Search +/-24 native pixels on
// a four-pixel lattice, then refine at native resolution.
// Keep the residual half-resolution phase on the GPU. An odd-pixel pan
// must not apply a half-texel blur to carried colour every frame.
inline constexpr char search[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=128) in;
layout(binding=0) uniform highp sampler2D movie;
layout(binding=1) uniform highp sampler2D depthMap;
layout(binding=4) uniform highp sampler2D overlay;
layout(location=0) uniform int coarse;
layout(location=2) uniform vec4 activeRect;
layout(location=3) uniform int hasOverlay;
struct Anchor {vec4 position;vec4 colour;};
layout(std430,binding=0) buffer Fit {vec4 phase;ivec4 grid;Anchor anchors[128];vec2 scores[];};
shared vec2 scratch[128];
void main(){
    int i=int(gl_LocalInvocationIndex);
    ivec2 j=ivec2(gl_WorkGroupID.xy);
    vec4 old=anchors[i].position;
    ivec2 offset=coarse!=0?(j-6)*4:grid.zw+j-3;
    vec2 rc=1./vec2(textureSize(movie,0));
    vec2 p=old.xy+vec2(offset)*rc;
    // A newly covering object must not vote for the motion of the wall.
    float weight=old.w>0. && all(greaterThanEqual(p,activeRect.xy)) &&
                 all(lessThan(p,activeRect.zw)) &&
                 (hasOverlay==0 || textureLod(overlay,p,0.).r<.01) &&
                 abs(textureLod(depthMap,p,0.).b-old.z)<.012?1.:0.;
    vec3 now;
    if(coarse!=0){
        vec2 d=rc*1.2;
        now=.25*(textureLod(movie,p-d,0.).rgb+textureLod(movie,p+d,0.).rgb+
                 textureLod(movie,p+vec2(d.x,-d.y),0.).rgb+textureLod(movie,p+vec2(-d.x,d.y),0.).rgb);
    }else now=textureLod(movie,p,0.).rgb;
    vec3 diff=abs(anchors[i].colour.rgb-now);
    float error=min(.120,dot(diff,vec3(.25,.50,.25)));
    scratch[i]=weight*vec2(error,1.);
    for(int stride=64;stride>0;stride/=2){
        barrier();
        if(i<stride)scratch[i]+=scratch[i+stride];
    }
    if(i==0)scores[j.x+j.y*(coarse!=0?13:7)]=scratch[0];
}
)glsl";

inline constexpr char registration[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=128) in;
layout(binding=0) uniform highp sampler2D movie;
layout(binding=1) uniform highp sampler2D depthMap;
layout(binding=4) uniform highp sampler2D overlay;
struct Anchor {vec4 position;vec4 colour;};
layout(std430,binding=0) buffer Fit {vec4 phase;ivec4 grid;Anchor anchors[128];vec2 scores[];};
layout(location=0) uniform vec4 dims;
layout(location=1) uniform int passIndex;
layout(location=2) uniform vec4 activeRect;
layout(location=3) uniform int hasOverlay;
shared float depths[128];
float cost(int j){
    vec2 c=scores[j];
    return c.y>=12.?c.x/c.y:1.;
}
void solve(){
    ivec2 shift=ivec2(0),motion=ivec2(0);
    vec2 frac=vec2(0.);
    bool valid=false;
    float best=1.;
    if(passIndex!=0){
        int side=passIndex==1?13:7;
        ivec2 at=ivec2(side/2);
        best=cost((side*side)/2);
        for(int j=0;j<side*side;j++){
            float err=cost(j);
            if(err<best){best=err;at=ivec2(j%side,j/side);}
        }
        if(passIndex==1){
            grid.zw=(at-6)*4;
            return;
        }
        float second=1.;
        for(int j=0;j<49;j++){
            ivec2 delta=abs(ivec2(j%7,j/7)-at);
            if(delta.x+delta.y>=2)second=min(second,cost(j));
        }
        motion=grid.zw+at-3;
        // On a flat stationary wall there may be no distinguishable
        // runner-up. Only accept the static tie at sub-code-value error.
        float stationary=all(equal(grid.zw,ivec2(0)))?cost(24):1.;
        if(stationary<.002 && stationary<=best+.0003){
            motion=ivec2(0);
            valid=true;
        }else valid=best<.033 && second>best*1.12+.0007;
        if(valid){
            vec2 pos=phase.xy+vec2(motion)/dims.xy;
            shift=ivec2(round(pos*dims.zw));
            frac=pos-vec2(shift)/dims.zw;
        }
    }
    grid=ivec4(shift,motion);
    phase=vec4(frac,valid?1.:0.,best);
}
void main(){
    int i=int(gl_LocalInvocationIndex);
    if(i==0)solve();
    if(passIndex==1)return; // fine search still needs the previous frame

    vec2 st=(vec2(i%16,i/16)+vec2(.18,.21)+.61*fract(vec2(29.731,11.179)*float(i)))/vec2(16.,8.);
    vec2 p=(floor(st*dims.zw)+.5)/dims.zw;
    bool inside=all(greaterThanEqual(p,activeRect.xy)) && all(lessThan(p,activeRect.zw)) &&
                (hasOverlay==0 || textureLod(overlay,p,0.).r<.01);
    float z=textureLod(depthMap,p,0.).b;
    depths[i]=inside?z:-1.;
    barrier();
    // Prefer the farther half of the visible scene. Keep all ties on a
    // flat wall, allowing the same physical depth tolerance as search.
    int visible=0,farther=0;
    for(int j=0;j<128;++j){
        if(depths[j]>=0.){
            ++visible;
            if(depths[j]+.012<z)++farther;
        }
    }
    bool usePoint=inside && 2*farther<visible;
    anchors[i].position=vec4(p,z,usePoint?1.:0.);
    anchors[i].colour=textureLod(movie,p,0.);
}
)glsl";

// Only clear, current observations can reset age to 1. All carried samples
// age by media time. Never copy the reconstructed pyramid into history.
inline constexpr char observe[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D movie;
layout(binding=1) uniform highp sampler2D previous;
layout(binding=2) uniform highp sampler2D front;
layout(binding=3) uniform highp sampler2D field;
layout(binding=4) uniform highp sampler2D overlay;
layout(binding=5) uniform highp sampler2D pending;
layout(std430,binding=0) readonly buffer Fit {vec4 phase;ivec4 grid;};
layout(location=0) uniform vec4 activeRect;
layout(location=1) uniform float elapsed;
layout(location=2) uniform int hasOverlay;
layout(rgba8,binding=0) writeonly uniform highp image2D result;
layout(rgba8,binding=1) writeonly uniform highp image2D proposal;
float change(vec3 a,vec3 b){
    vec3 delta=abs(a-b);
    return max(delta.r,max(delta.g,delta.b));
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 p=(vec2(i)+.5)/vec2(size)+phase.xy;
    vec4 d=textureLod(field,p,0.);
    bool inside=all(greaterThanEqual(p,activeRect.xy)) && all(lessThan(p,activeRect.zw));
    float gap=d.g-d.r;
    bool background=gap>.055 && abs(d.b-d.r)<.012+.12*gap;
    bool uncovered=inside && background && textureLod(front,p,0.).a<.005 &&
                   (hasOverlay==0 || textureLod(overlay,p,0.).r<.01);
    if(uncovered && d.a>.01){
        vec2 guard=vec2(.85,0.)/vec2(textureSize(field,0));
        uncovered=max(textureLod(front,p+guard,0.).a,textureLod(front,p-guard,0.).a)<.01;
    }
    // Reproject both grids with the same integer displacement. First
    // exposure, a cut or a failed registration has no prior to confirm.
    ivec2 q=i-grid.xy;
    bool tracked=inside && phase.z>.5 && all(greaterThanEqual(q,ivec2(0))) && all(lessThan(q,size));
    vec4 value=tracked?texelFetch(previous,q,0):vec4(0.);
    vec4 next=vec4(0.);
    // A rejected replacement does not refresh the original observation.
    value.a=max(value.a-elapsed,0.);
    if(value.a<.003)value=vec4(0.);
    if(uncovered){
        vec4 current=vec4(textureLod(movie,p,0.).rgb,1.);
        // A large colour jump over recent evidence needs two consecutive
        // visible samples. A tentative colour may be displayed at its
        // own location but must not propagate into a hole or into history.
        if(value.a>.5 && change(current.rgb,value.rgb)>.12){
            vec4 trial=texelFetch(pending,q,0);
            if(trial.a>.5 && change(current.rgb,trial.rgb)<.06)value=current;
            else next=current;
        }else{
            value=current;
        }
    }
    imageStore(result,i,value);
    imageStore(proposal,i,next);
}
)glsl";

// Pull colours weighted by validity, then push the normalized colour down.
// Presence and age have separate semantics. Never darken a valid texel as
// it gets older, and never treat missing black as a colour observation.
inline constexpr char pull[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D fine;
layout(rgba8,binding=0) writeonly uniform highp image2D coarse;
vec4 fetchValid(ivec2 i){
    vec4 v=texelFetch(fine,min(i,textureSize(fine,0)-1),0);
    return vec4(v.rgb,step(.001,v.a));
}
void main(){
    ivec2 q=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(q,imageSize(coarse))))return;
    ivec2 p=2*q;
    vec4 v=fetchValid(p)+fetchValid(p+ivec2(1,0))+fetchValid(p+ivec2(0,1))+fetchValid(p+1);
    imageStore(coarse,q,v/max(v.a,1.));
}
)glsl";

inline constexpr char push[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D fine;
layout(binding=1) uniform highp sampler2D coarse;
layout(binding=2) uniform highp sampler2D field;
layout(std430,binding=0) readonly buffer Fit {vec4 phase;ivec4 grid;};
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
layout(binding=3) uniform highp sampler2D exposed;
layout(location=0) uniform int finalLevel;
// Stage availability, not colours, for 12 texels to the left and right
// and two rows above and below an 8x8 group. A zero-valued colour may
// be a perfectly good observation. Only its validity channel matters.
shared uint occupied[48];
void stageMask(ivec2 size){
    int id=int(gl_LocalInvocationIndex);
    if(id>=48)return;
    ivec2 start=8*ivec2(gl_WorkGroupID.xy)+ivec2((id%4)*8-12,id/4-2);
    uint bits=0u;
    for(int i=0;i<8;++i){
        ivec2 p=start+ivec2(i,0);
        if(all(greaterThanEqual(p,ivec2(0))) && all(lessThan(p,size))
            && texelFetch(fine,p,0).a>.001)bits|=1u<<i;
    }
    occupied[id]=bits;
}
vec4 contactColour(ivec2 i,ivec2 size,vec4 fallback){
    vec2 delta=1./vec2(size);
    vec2 p=(vec2(i)+.5)*delta+phase.xy;
    vec4 surface=textureLod(field,p,0.);
    if(surface.g-surface.r<.04 || surface.a<.01)return fallback;
    vec3 sum=vec3(0.);
    float total=0.,trust=0.;
    int x=int(gl_LocalInvocationID.x)+12;
    uint left=(1u<<x)-1u;
    for(int y=-2;y<=2;++y){
        int row=4*(int(gl_LocalInvocationID.y)+y+2);
        uint mask=occupied[row]|(occupied[row+1]<<8)|(occupied[row+2]<<16)|(occupied[row+3]<<24);
        // Stop at the first guarded observation on each side. A second
        // colour boundary further along the wall must not bleed into a gap.
        ivec2 nearest=ivec2(findMSB(mask&left),findLSB(mask&~left));
        for(int side=0;side<2;++side){
            int dx=nearest[side]-x;
            if(nearest[side]<0 || abs(dx)>12)continue;
            vec2 d=vec2(dx,y);
            vec4 witness=texelFetch(fine,i+ivec2(dx,y),0);
            float back=textureLod(field,p+d*delta,0.).r;
            float fit=1.-smoothstep(.025,.10,abs(back-surface.r));
            float distance2=dot(d,d);
            float weight=fit*witness.a*exp2(-.125*distance2);
            sum+=weight*witness.rgb;
            total+=weight;
            trust=max(trust,fit*(1.-smoothstep(100.,169.,distance2)));
        }
    }
    if(total<1.e-8)return fallback;
    // Always mark this as inferred, even if the pyramid had no support.
    return mix(fallback,vec4(.5*sum/total,.5),trust);
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy);
    if(finalLevel!=0)stageMask(imageSize(result));
    barrier();
    if(any(greaterThanEqual(i,imageSize(result))))return;
    vec4 v=texelFetch(fine,i,0);
    // Observation replacement can take two frames. A pending sample was
    // already verified as visible *now*. Keep its old colour for future
    // holes, but never paint that old colour over the exposed surface.
    // Do this only after the pull, outside the history and donor paths.
    if(finalLevel!=0 && v.a>0. && v.a<.999){
        vec4 now=texelFetch(exposed,i,0);
        if(now.a>.5)v=now;
    }
    if(v.a<.001){
        vec2 p=(vec2(i)+.5)*.5/vec2(textureSize(coarse,0));
        v=textureLod(coarse,p,0.);
        // Premultiply by confidence. Interpolating through a void
        // discounts distant observations at every doubling of scale.
        if(v.a>0.){
            float weight=finalLevel!=0?.5:max(.0005,.18*v.a);
            v=vec4(v.rgb*(weight/v.a),weight);
        }
        if(finalLevel!=0)v=contactColour(i,imageSize(result),v);
    }else{
        // Preserve which source pixels were genuinely observed, including
        // the colour uncertainty on the far side of a soft silhouette.
        float weight=finalLevel!=0 && v.a<.999?.5:1.;
        v=vec4(v.rgb*weight,weight);
    }
    imageStore(result,i,v);
}
)glsl";

inline constexpr char vertex[]=R"glsl(#version 310 es
out highp vec2 uv;
void main(){
    vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(p*2.-1.,0.,1.);
    uv=vec2(p.x,1.-p.y);
}
)glsl";

// One triangle per eye. In homogeneous regions refine a single continuous
// inverse once. Inside the disocclusion band evaluate two independent
// depths, then composite pre-multiplied colour.
inline constexpr char eyes[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
in highp vec2 uv;
layout(location=0) out vec4 color;
layout(binding=0) uniform highp sampler2D movie;
layout(binding=1) uniform highp sampler2D field;
layout(binding=2) uniform highp sampler2D front;
layout(binding=3) uniform highp sampler2D clean;
layout(binding=4) uniform highp sampler2D original;
layout(binding=5) uniform highp sampler2D interiorMap;
layout(std140,binding=1) uniform Fit {vec4 phase;};
layout(location=0) uniform vec4 rect;
layout(location=1) uniform vec4 uProjection;
layout(location=2) uniform vec2 parallax;
layout(location=3) uniform vec2 edgeFade;
layout(location=4) uniform vec2 origin;
layout(location=5) uniform vec4 activeRect;
// PILI PROJECTION MATH
vec2 bound(vec2 p){return clamp(p,max(rect.xy,activeRect.xy),min(rect.xy+rect.zw,activeRect.zw));}
float colourDistance(vec3 a,vec3 b){
    vec3 d=abs(a-b);
    return max(d.r,max(d.g,d.b));
}
// A trough in estimated depth can split one surface into two lobes. Test
// their premultiplied colour, never the colour of a transparent texel.
float sameMaterial(vec2 q,vec3 c){
    if(q.x<rect.x || q.x>rect.x+rect.z)return 0.;
    vec4 s=textureLod(front,q,0.);
    float error=colourDistance(s.rgb,s.a*c);
    return smoothstep(.40,.85,s.a)*(1.-smoothstep(.04,.10,error));
}
float flank(vec2 p,vec2 stepUV,vec3 c){
    float nearPair=max(sameMaterial(p+stepUV,c),sameMaterial(p+2.*stepUV,c));
    if(nearPair>=1.)return nearPair;
    return max(nearPair,max(sameMaterial(p+3.*stepUV,c),sameMaterial(p+4.*stepUV,c)));
}
// PILI EDGE ASSIST
vec3 resolvedBackground(vec2 p,vec2 f,vec2 b,vec3 visible,vec4 wall){
    vec3 saved=wall.rgb/wall.a;
    // Do not replace a fresh observation.
    if(wall.a>=.99)return saved;
    float conflict=smoothstep(.06,.14,colourDistance(visible,saved));
    if(conflict<=0.)return saved;
    vec3 here=textureLod(movie,f,0.).rgb;
    float variation=colourDistance(here,visible);
    if(variation>=.09)return saved;
    variation=max(variation,colourDistance(here,textureLod(movie,p,0.).rgb));
    variation=max(variation,colourDistance(here,textureLod(movie,.5*(f+b),0.).rgb));
    float continuous=1.-smoothstep(.035,.09,variation);
    if(continuous<=0.)return saved;
    // In a depth notch the far ray can hit the opaque part of the very
    // same material as the near ray. With no image edge between the rays
    // the fill would cut a hole through it, even on a cold frame.
    float supported=sameMaterial(b,here);
    vec2 dx=vec2(3./float(textureSize(field,0).x),0.);
    if(phase.z>.5 && supported<1.)
        supported=max(supported,min(flank(f,-dx,here),flank(f,dx,here)));
    return mix(saved,here,conflict*continuous*supported);
}
vec3 projectPicture(vec2 p,vec2 ray,out float z){
#ifdef PILI_EDGE_ASSIST
    // The map describes the source, not the monitor pixel. Refine both
    // eyes on this same bounded surface. Sampling only at p makes a
    // slanted feature drift in the same direction in both eyes.
    float base=projectComfort(textureLod(surfaceMap,p,0.).r);
    base=projectComfort(textureLod(surfaceMap,bound(p+ray*base),0.).r);
    base=projectComfort(textureLod(surfaceMap,bound(p+ray*base),0.).r);
#ifdef PILI_SURFACE_ONLY
    const float layers=0.;
#else
    float layers=singleRay!=0?0.:texelFetch(motionState,ivec2(0),0).r;
#endif
    if(layers<.001){
        z=base;
        return textureLod(movie,bound(p+ray*z),0.).rgb;
    }
#endif
    vec4 g=textureLod(field,p,0.);
    z=projectComfort(g.b);
    // The map checks the source. Check the other end of the inverse
    // too: an opaque hit across a contour is not an interior reprojection.
    float inside=smoothstep(.60,.90,(g.b-g.r)/max(.001,g.g-g.r));
    vec3 rgb;
    if(g.a<=.01 || g.g-g.r<.04){
        vec2 q=bound(p+ray*z);
        z=projectComfort(textureLod(field,q,0.).b+inside*textureLod(interiorMap,q,0.).g);
        rgb=textureLod(movie,bound(p+ray*z),0.).rgb;
#ifdef PILI_EDGE_ASSIST
        projectEdges(p,ray,g.r,rgb,z);
        if(layers<.999){
            z=mix(base,z,layers);
            rgb=mix(textureLod(movie,bound(p+ray*z),0.).rgb,rgb,smoothstep(.76,1.,layers));
        }
#endif
    }else{
        // Each layer refines its own inverse at its own source position.
        // Both eyes use the same camera-space surface evidence.
        vec2 f=bound(p+ray*projectComfort(g.g));
        vec2 b=bound(p+ray*projectComfort(g.r));
        vec4 nf=textureLod(field,f,0.);
        vec4 nb=textureLod(field,b,0.);
        float span=g.g-g.r;
        // A second sample may leave the band or hit another material.
        // Refine only within the original layer, with a continuous guard.
        vec2 error=abs(vec2(nb.r,nf.g)-g.rg);
        vec2 trust=1.-smoothstep(vec2(.14*span),vec2(.42*span),error);
        vec2 pair=mix(g.rg,vec2(nb.r,nf.g),trust);
        float nearD=projectComfort(pair.g),farD=projectComfort(pair.r);
#ifdef PILI_EDGE_ASSIST
        // Bring sampling positions together before withdrawing the far
        // layer. Fading two fully separated pictures leaves a double edge.
        nearD=mix(base,nearD,layers);
        farD=mix(base,farD,layers);
#endif
        f=bound(p+ray*nearD);
        b=bound(p+ray*farD);
        vec4 fore=textureLod(front,f,0.);
        vec4 df=textureLod(field,f,0.);
        if(df.a<.3){
            float a=smoothstep(.30,.60,(df.b-g.r)/span);
            vec4 plateau=vec4(textureLod(movie,f,0.).rgb*a,a);
            fore=mix(plateau,fore,smoothstep(.01,.30,df.a));
        }
        if(fore.a>.999){
            float dz=inside*textureLod(interiorMap,f,0.).r;
            float detail=projectComfort(pair.g+trust.y*dz);
#ifdef PILI_EDGE_ASSIST
            detail=mix(base,detail,layers);
#endif
            rgb=textureLod(movie,bound(p+ray*detail),0.).rgb;
        }else{
            vec3 back=textureLod(movie,b,0.).rgb;
            vec4 db=textureLod(field,b,0.);
            bool covered=db.b>pair.r+.25*span || textureLod(front,b,0.).a>.001;
            vec4 wall=textureLod(clean,b-phase.xy,0.);
            // A fine RGB edge can extend past the depth contour. Keep
            // the guarded background there even when coverage misses it.
            if(wall.a>.001 && (covered || (db.a>.1 && wall.a<.99)))
                back=resolvedBackground(p,f,b,back,wall);
#ifdef PILI_EDGE_ASSIST
            if(phase.z>.5 && wall.a>.001)
                back=assistedFill(p,f,b,df,db,pair,span,wall,back,fore);
#endif
            rgb=fore.rgb+(1.-fore.a)*back;
        }
        z=mix(farD,nearD,fore.a);
#ifdef PILI_EDGE_ASSIST
        if(layers<.999){
            // Do not alpha blend two complete exposures while changing
            // projection. Keep a single ray through a transitional matte.
            rgb=mix(textureLod(movie,bound(p+ray*z),0.).rgb,rgb,smoothstep(.70,1.,layers));
        }
        if(layers>.8){
            vec3 edge=rgb;
            float edgeZ=z;
            projectEdges(p,ray,g.r,edge,edgeZ);
            float amount=smoothstep(.8,1.,layers);
            rgb=mix(rgb,edge,amount);
            z=mix(z,edgeZ,amount);
        }
#endif
    }
    return rgb;
}
void main(){
    vec2 p=rect.xy+uv*rect.zw;
    vec2 fade=smoothstep(vec2(0.),edgeFade,min(uv,1.-uv));
    float alpha=fade.x*fade.y;
    // Bars are part of the decoded picture, including burned-in captions.
    // Keep them at zero disparity and out of the background fill path.
    if(any(lessThan(p,activeRect.xy)) || any(greaterThanEqual(p,activeRect.zw))){
        color=vec4(textureLod(original,p,0.).rgb*alpha,alpha);
        return;
    }
    float offset=uProjection.x;
    vec2 ray=vec2(offset+parallax.x,-parallax.y)*rect.zw;
#ifdef PILI_EDGE_ASSIST
    // Burned-in lettering is part of the source. Bring the two sampling
    // positions together around it. Blending shifted and unshifted RGB
    // here can make a second image of every edge behind the text.
    if(captionRect.z>captionRect.x){
        vec2 d=max(max(captionRect.xy-p,p-captionRect.zw),vec2(0.));
        if(max(d.x,d.y)<=0.){
            color=vec4(textureLod(original,p,0.).rgb*alpha,alpha);
            return;
        }
        vec2 width=max(vec2(.025,.035),vec2(1.8*(abs(offset)+abs(parallax.x)),abs(offset)));
        ray*=smoothstep(0.,1.,length(d/(width*rect.zw)));
    }
#endif
    float z;
    vec3 rgb=projectPicture(p,ray,z);
    float x=p.x+ray.x*z;
    float outside=abs(x-clamp(x,rect.x,rect.x+rect.z))/max(rect.z,1.e-4);
    float distanceToEdge=offset<0.?uv.x:1.-uv.x;
    float margin=max(abs(offset+parallax.x),abs(offset))*max(z,0.);
    float mask=1.-smoothstep(.0,.008,max(outside,margin-distanceToEdge));
    float noise=fract(52.9829189*fract(dot(floor(gl_FragCoord.xy-origin),vec2(.06711056,.00583715))))-.5;
    rgb=clamp(mask*(rgb+noise/255.),0.,1.);
    color=vec4(rgb*alpha,alpha);
}
)glsl";

} // namespace pilivr::camera
