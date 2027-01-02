#pragma once

// One shared projection for every 518 frame. The full 518 x 294 recurrent
// material drives a 259 x 147 displacement grid, independent of pose and
// strength. History stabilizes depth only. Eye colours are always sampled
// from the current picture, even if two pictures share a depth estimate.
namespace pilivr::camera {

// Preserve the depth of a narrow subject. A tilted average is less
// sensitive to a single hot depth texel than a hard maximum.
inline constexpr char warpHorizontal[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D material;
layout(binding=1) uniform highp sampler2D movie;
layout(location=0) uniform vec4 rect;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;

float luma(vec2 p){
    return dot(textureLod(movie,p,0.).rgb,vec3(.25,.5,.25));
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 stepUV=1./vec2(size);
    vec2 lo=rect.xy+.25*stepUV,hi=rect.zw-.25*stepUV;
    vec2 p=clamp((vec2(i)+.5)*stepUV,lo,hi);
    vec2 dx=vec2(stepUV.x,0.);
    vec2 sum=vec2(0.);
    // The near-biased mean helps at silhouettes. Also carry its lower
    // bound, so a row of solid foreground can survive vertical smoothing.
    float farthest=1.;
    for(int k=-8;k<=8;++k){
        float x=float(k)*.75;
        float z=textureLod(material,clamp(p+dx*x,lo,hi),0.).b;
        sum+=exp2(-.032*x*x+21.*(z-.75))*vec2(1.,z);
        farthest=min(farthest,z);
    }
    float raw=textureLod(material,p,0.).b;
    float c=luma(p);
    float edge=max(abs(luma(max(lo,p-.77*dx))-c),abs(luma(min(hi,p+.77*dx))-c));
    imageStore(result,i,vec4(sum.y/sum.x,raw,edge,farthest));
}
)glsl";

// Let untextured regions accommodate more of the horizontal disparity
// gradient. Across a vertical line the eye shifts should vary much less.
// Measure changes in the original material, before the near bias. Both
// flanks of a slanted limb contribute even when their signs are opposite.
// Strong depth transitions can separate a subject from the wall above
// it. Discount small variations within a mixed-depth neighbourhood.
inline constexpr char warpSupport[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D profile;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec4 here=texelFetch(profile,i,0);
    int nextY=min(i.y+1,size.y-1);
    float change=0.,spread=0.,peak=0.;
    vec2 contrast=vec2(0.);
    for(int k=-10;k<=10;++k){
        int x=clamp(i.x+2*k,0,size.x-1);
        vec3 a=texelFetch(profile,ivec2(x,i.y),0).rgb;
        vec3 b=texelFetch(profile,ivec2(x,nextY),0).rgb;
        float delta=a.g-b.g;
        change+=abs(delta);
        peak=max(peak,abs(delta));
        spread=max(spread,max(abs(a.g-here.g),abs(b.g-here.g)));
        if(abs(k)<=6)contrast+=exp2(-.36*float(k*k))*vec2(1.,.5*(a.b+b.b));
    }
    float edge=max(here.b,contrast.y/contrast.x);
    float seam=change/21.*min(1.,peak/max(1.e-5,spread));
    float stepX=.004+.033/(1.+25.*edge);
    float stepY=.00045+seam;

    // Use vertical support before propagating a near value. Otherwise
    // a raised hand can drag an entire stationary post towards the viewer.
    vec2 sum=vec2(0.);
    // Use the same +/-6 cell footprint as the horizontal profile. The
    // wider vertical filter below can include the wall on both sides of
    // a raised arm. A single isolated near row must not set the bound.
    float supported=0.;
    for(int k=-12;k<=12;++k){
        ivec2 j=ivec2(i.x,clamp(i.y+2*k,0,size.y-1));
        vec4 neighbour=texelFetch(profile,j,0);
        sum+=exp2(-.016*float(k*k))*vec2(1.,neighbour.r);
        if(abs(k)<=3)supported+=neighbour.a/7.;
    }
    // Never push this bound into a row that also sees background.
    imageStore(result,i,vec4(min(here.r,sum.y/sum.x),stepX,stepY,min(here.a,supported)));
}
)glsl";

// Propagate the nearest supported surface, paying the slope cost of each
// link crossed. The first vertical pass also averages the horizontal
// costs. After horizontal propagation, restore vertical continuity along
// visible edges. Each eye samples the same final field.
// After transporting history, limit vertical shear (3) then horizontal
// compression (2) on the display map. Depth spans at most .5 and the
// smaller slope is .037, so locations beyond 13 links cannot contribute.
inline constexpr char warpEnvelope[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D field;
layout(location=0) uniform int pass;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec4 pixel=texelFetch(field,i,0);
    vec3 here=pixel.rgb;
    if(pass>=2){
        ivec2 axis=pass==2?ivec2(1,0):ivec2(0,1);
        // A moving object can travel farther than the wall behind it.
        // Limit vertical jumps by trimming the nearer side only. Raising
        // the wall to meet the hand would bend a stationary upright line.
        // The final symmetric X projection preserves the Y bound.
        float slope=pass==2?.037:.05;
        float upper=here.x,lower=here.x;
        for(int k=1;k<=13;++k){
            float cost=slope*float(k);
            float a=texelFetch(field,max(ivec2(0),i-k*axis),0).r;
            float b=texelFetch(field,min(size-1,i+k*axis),0).r;
            upper=max(upper,max(a,b)-cost);
            lower=min(lower,min(a,b)+cost);
        }
        imageStore(result,i,vec4(pass==2?.5*(upper+lower):lower,here.gb,1.));
        return;
    }
    float z=here.x;
    vec2 crossSlope=vec2(1.,here.y);
    ivec2 delta=pass==1?ivec2(1,0):ivec2(0,1);
    // At 259 x 147 this covers the full height and exceeds the
    // distance to the horizontal cost limit (.5 / .004).
    for(int s=-1;s<=1;s+=2){
        float cost=0.;
        vec3 prev=here;
        for(int k=1;k<=147;++k){
            ivec2 j=i+s*k*delta;
            if(any(lessThan(j,ivec2(0)))||any(greaterThanEqual(j,size)))break;
            vec3 v=texelFetch(field,j,0).rgb;
            if(pass==1)cost+=.5*(prev.g+v.g);
            else{
                cost+=s>0?prev.b:v.b;
                if(k<=9)crossSlope+=exp2(-.08*float(k*k))*vec2(1.,v.g);
            }
            if(cost>.5)break;
            z=max(z,v.r-cost);
            prev=v;
        }
    }
    imageStore(result,i,vec4(z,crossSlope.y/crossSlope.x,here.b,pixel.a));
}
)glsl";

// Transport only a local depth residual. RGB is a test for whether this
// corner of the scene is still present, never a source for eye colour.
inline constexpr char warpTemporal[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D spatial;
layout(binding=1) uniform highp sampler2D movie;
layout(binding=2) uniform highp sampler2D previous;
layout(location=0) uniform vec4 rect;
layout(location=1) uniform float elapsed;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
layout(rgba16f,binding=1) writeonly uniform highp image2D nextFrame;
vec3 sampleRGB(ivec2 i,vec2 stepUV){
    vec2 p=(vec2(i)+.5)*stepUV;
    return textureLod(movie,clamp(p,rect.xy+.25*stepUV,rect.zw-.25*stepUV),0.).rgb;
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 stepUV=1./vec2(size);
    vec4 here=texelFetch(spatial,i,0);
    float d=here.x,transient=0.;
    if(elapsed>0.){
        vec4 sum=vec4(0.);
        for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y){
            ivec2 j=clamp(i+ivec2(x,y),ivec2(0),size-1);
            vec4 past=texelFetch(previous,j,0);
            vec3 diff=abs(sampleRGB(j,stepUV)-past.rgb);
            float agree=1.-smoothstep(.016,.075,max(diff.x,max(diff.y,diff.z)));
            float error=past.a-texelFetch(spatial,j,0).r;
            // Only an unregistered sample needs the motion bound. Clipping
            // a matched residual lets a changing foreground pull a still wall.
            sum+=exp2(-.42*float(x*x+y*y))*vec4(1.,agree,agree*error,clamp(error,-.115,.115));
        }
        // Only matching colour can carry a depth correction into history.
        // During motion, soften a step over one nominal 30 Hz depth interval.
        // Keep this contribution out of nextFrame so that stopping motion
        // cannot move a stationary picture.
        float keep=smoothstep(.06,.76,sum.y/sum.x);
        d+=exp2(-elapsed/.42)*sum.z/max(.05,sum.y)*keep;
        transient=exp2(-elapsed*30.)*sum.w/sum.x*(1.-keep);
    }
    // The foreground bound belongs to this exposure. Apply it before
    // the final horizontal slope limit and keep it out of history.
    imageStore(result,i,vec4(clamp(d+transient,max(.5,here.a),1.),here.gba));
    imageStore(nextFrame,i,vec4(sampleRGB(i,stepUV),d));
}
)glsl";

} // namespace pilivr::camera
