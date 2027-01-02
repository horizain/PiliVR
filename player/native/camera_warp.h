#pragma once

// A single-valued inverse map for frames where depth cannot reliably
// separate foreground and background. Work at half the material resolution
// in each dimension. The eyes share the same physical depth, never RGB.
namespace pilivr::camera {

// Bias the horizontal footprint toward the nearer surface. A plain blur
// would drag a narrow finger towards the wall. Use a soft maximum so the
// winning sample can move across grid boundaries without switching rays.
inline constexpr char warpHorizontal[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D material;
layout(binding=1) uniform highp sampler2D movie;
layout(location=0) uniform vec4 rect;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 stepUV=1./vec2(textureSize(material,0));
    vec2 lo=rect.xy+.5*stepUV,hi=rect.zw-.5*stepUV;
    vec2 p=clamp((vec2(i)+.5)/vec2(size),lo,hi);
    vec2 sum=vec2(0.);
    for(int j=-12;j<=12;++j){
        float x=float(j)*(5./12.);
        vec2 q=vec2(clamp(p.x+x*stepUV.x*5.3,lo.x,hi.x),p.y);
        float d=textureLod(material,q,0.).b;
        float weight=exp2(-.7213475*x*x)*exp2(36.*(d-.75));
        sum+=weight*vec2(1.,d);
    }
    // 6.015907 is the sum of the spatial kernel for a flat surface.
    float nearZ=log2(max(sum.x/6.015907,1.e-9))/36.+.75;
    float mean=sum.y/max(sum.x,1.e-9);
    vec2 dx=vec2(stepUV.x*1.6,0.);
    // Preserve the local material depth and both edge polarities in
    // the unused channels of the horizontal pass.
    float d=textureLod(material,p,0.).b;
    vec3 left=textureLod(movie,clamp(p-dx,lo,hi),0.).rgb;
    vec3 right=textureLod(movie,clamp(p+dx,lo,hi),0.).rgb;
    float diff=dot(right-left,vec3(.25,.5,.25));
    vec2 edge=smoothstep(vec2(.027),vec2(0.095),vec2(diff,-diff));
    imageStore(result,i,vec4(mix(nearZ,mean,.54),d,edge));
}
)glsl";

// On a door frame a moving arm only interrupts a short section.
// A long run of the same contrast polarity across both ends of the
// picture is stronger evidence than intermittent texture. Estimate
// depth from the whole column so the rest of the post stays still.
inline constexpr char warpPosts[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8) in;
layout(binding=0) uniform highp sampler2D horizontal;
layout(location=0) uniform vec4 rect;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
layout(binding=1) uniform highp sampler2D previous;
layout(location=1) uniform float elapsed;
void main(){
    int i=int(gl_GlobalInvocationID.x);
    ivec2 size=textureSize(horizontal,0);
    if(i>=size.x)return;
    vec2 margin=.25/vec2(size);
    float x=clamp((float(i)+.5)/float(size.x),rect.x+margin.x,rect.z-margin.x);
    vec4 edges=vec4(0.),vote=vec4(0.);
    vec2 prev=vec2(0.);
    vec2 longest=vec2(0.),run=vec2(0.);
    vec2 relaxed=vec2(0.),best=vec2(0.);
    vec4 ends=vec4(0.);
    float totalDepth=0.;
    vec2 cover=vec2(0.);
    for(int k=0;k<49;++k){
        float y=(float(k)+.5)/49.;
        vec2 p=vec2(x,mix(rect.y+margin.y,rect.w-margin.y,y));
        vec4 a=textureLod(horizontal,p,0.);
        float z=mix(a.r,a.g,.28);
        if(k>=3&&k<16)ends.xy+=vec2(z,z*z);
        if(k>=33&&k<46)ends.zw+=vec2(z,z*z);
        totalDepth+=z;
        float weight=exp2(6.7*(a.r-.75));
        vec2 evidence=a.ba;
        vec2 adjacent=min(evidence,prev);
        run=mix(vec2(0.),run+1.,smoothstep(vec2(.12),vec2(0.35),evidence));
        longest=max(longest,run);
        edges+=vec4(adjacent*(1.-y),adjacent*y);
        prev=evidence;
        float line=max(a.b,a.a);
        vote+=vec4(weight,weight*a.r,line,line*a.g);
        // A tilted post can cross a grid column. Use neighbouring
        // samples for continuity only. Keep the original depth vote.
        vec2 du=vec2(1.35/float(size.x),0.);
        vec2 envelope=max(textureLod(horizontal,clamp(p-du,rect.xy+margin,rect.zw-margin),0.).ba,
                          textureLod(horizontal,clamp(p+du,rect.xy+margin,rect.zw-margin),0.).ba);
        vec2 credit=smoothstep(vec2(.15),vec2(.67),max(a.ba,envelope*0.9));
        relaxed=(relaxed+1.)*credit;
        float runLength=max(relaxed.x,relaxed.y);
        if(runLength>max(best.x,best.y))cover=vec2(y-(runLength-.5)/49.,y);
        best=max(best,relaxed);
    }
    edges*=2./49.;
    vec2 support=mix(.5*(edges.xy+edges.zw),min(edges.xy,edges.zw),0.96);
    vec2 strength=smoothstep(vec2(0.12),vec2(0.24),support);
    strength*=mix(vec2(.25),vec2(1.),smoothstep(vec2(4.),vec2(10.),longest));
    float confidence=max(strength.x,strength.y);
    float depth=vote.y/vote.x,observed=vote.w/max(.001,vote.z);
    float anchor=mix(depth,clamp(observed,depth-.086,depth+.046),0.22);
    vec2 rails=smoothstep(vec2(8.0),vec2(18.0),longest);
    rails*=mix(vec2(0.41),vec2(1.),smoothstep(vec2(.065),vec2(.27),support));
    vec2 upright=smoothstep(vec2(8.0),vec2(15.0),best);
    upright*=mix(vec2(0.85),vec2(1.),smoothstep(vec2(.035),vec2(.14),support));
    float postSupport=max(upright.x,upright.y);
    ivec2 tail=ivec2(i,size.y);
    // Intersections with another plane can look like one straight
    // high-contrast line. Replace one anchor by two only when both
    // ends have consistent but very different material depth.
    ends/=13.;
    float variance=max(0.,ends.y-ends.x*ends.x)+max(0.,ends.w-ends.z*ends.z);
    float gap=ends.x-ends.z;
    float splitWeight=smoothstep(0.14,0.25,abs(gap))*(1.-smoothstep(.0025,0.016,variance));
    // For two approximately uniform planes the column mean gives
    // the length occupied by the top one. Discount the split when
    // one uninterrupted edge crosses that boundary.
    float t=clamp((totalDepth/49.-ends.z)*sign(gap)/max(abs(gap),.001),.26,.74);
    float continuous=smoothstep(11.0,22.0,max(best.x,best.y));
    float inner=min(t-cover.x,cover.y-t);
    continuous*=smoothstep(.027,0.1,inner);
    vec4 cur=vec4(confidence,anchor,max(postSupport,max(rails.x,rails.y)),continuous);
    splitWeight*=1.-0.8*continuous;
    vec2 chance=edges.xy+edges.zw;
    float skew=chance.x>chance.y?edges.x-edges.z:edges.y-edges.w;
    t=clamp(t+0.09*clamp(skew,-1.,1.),.16,.84);
    // The two records occupy the rows following the image.
    // Invalidate each independently on depth change. elapsed == 0
    // also resets them on a cut, duplicate or projection change.
    vec4 ramp=vec4(ends.x,ends.z,t,splitWeight);
    ivec2 slot=tail+ivec2(0,1);
    if(elapsed>0.){
        vec4 known=texelFetch(previous,slot,0);
        vec2 delta=abs(ramp.xy-known.xy);
        float rateR=exp2(-elapsed/0.14)*(1.-smoothstep(.041,.20,max(delta.x,delta.y)));
        ramp=mix(ramp,known,rateR);
        vec4 was=texelFetch(previous,tail,0);
        vec4 rate=vec4(0.54,1.,1.,1.);
        float stable=1.-smoothstep(.055,.31,abs(was.y-cur.y));
        float weight=exp2(-elapsed/0.23)*stable;
        cur=mix(cur,was,rate*weight);
    }
    imageStore(result,slot,ramp);
    imageStore(result,tail,cur);
}
)glsl";

// Long vertical support stabilizes backgrounds behind moving hands. A
// second, shorter footprint retains volume on faces and curved outlines.
inline constexpr char warpVertical[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D horizontal;
layout(binding=1) uniform highp sampler2D posts;
layout(location=0) uniform vec4 rect;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 stepUV=.5/vec2(size);
    vec2 lo=rect.xy+.5*stepUV,hi=rect.zw-.5*stepUV;
    vec2 p=clamp((vec2(i)+.5)/vec2(size),lo,hi);
    vec2 wide=vec2(0.),peak=vec2(0.),detail=vec2(0.);

    for(int j=-30;j<=30;++j){
        float y=float(j)*.1;
        vec2 q=vec2(p.x,clamp(p.y+stepUV.y*y*28.,lo.y,hi.y));
        float d=textureLod(horizontal,q,0.).r;

        float weight=exp2(-.7213475*y*y);
        wide+=weight*exp2(5.1*(d-.75))*vec2(1.,d);
        peak+=weight*exp2(13.*(d-.75))*vec2(1.,d);
    }
    for(int j=-8;j<=8;++j){
        float y=float(j)*.48;
        vec2 q=vec2(p.x,clamp(p.y+stepUV.y*y*3.55,lo.y,hi.y));
        float d=textureLod(horizontal,q,0.).r;
        detail+=exp2(-.7213475*y*y+14.*(d-.75))*vec2(1.,d);
    }
    float local=detail.y/detail.x;
    float z=mix(wide.y/wide.x,local,.085);
    z=mix(z,max(z,min(peak.y/peak.x,local)),.035);
    // Give the line a footprint wider than the inverse sampling
    // radius. Very near features still have their own relief.
    float line=0.,solid=0.;
    vec3 sum=vec3(0.);
    for(int k=-8;k<=8;++k){
        ivec2 j=ivec2(clamp(i.x+k,0,size.x-1),size.y);
        vec4 post=texelFetch(posts,j,0);
        float x=float(k)/2.5;
        float weight=exp2(-.7213475*x*x);
        float radius=max(abs(float(k))-2.6,0.);
        float s=post.z*exp2(-.22*radius*radius);
        line=max(line,s);
        solid=max(solid,post.w*exp2(-.14*radius*radius));
        sum+=weight*vec3(1.,post.x,post.x*post.y);
    }
    float strength=smoothstep(0.085,0.35,sum.y/sum.x)*0.94;
    float columnDepth=texelFetch(posts,ivec2(i.x,size.y),0).g;
    float supportTotal=smoothstep(.004,.28,sum.y);
    float anchor=mix(columnDepth,sum.z/max(.004,sum.y),.35*supportTotal);
    vec4 ramp=texelFetch(posts,ivec2(i.x,size.y+1),0);
    float pos=(p.y-rect.y)/max(1.e-6,rect.w-rect.y);
    float u=smoothstep(ramp.z-.045,ramp.z+.045,pos);
    float span=mix(ramp.x,ramp.y,mix(u,.5,0.12));
    float cert=ramp.w*0.78*(1.-smoothstep(.18,.68,solid));
    anchor=mix(anchor,span,cert);
    float raw=texelFetch(horizontal,i,0).g;
    strength*=1.-0.28*smoothstep(.7,.9,raw);
    strength*=1.-0.88*smoothstep(0.17,0.39,abs(anchor-z));
    z+=strength*clamp(anchor-z,-0.22,0.22);
    line=mix(line,max(line,smoothstep(.24,.84,solid)),0.66);
    imageStore(result,i,vec4(z,0.,anchor,line));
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
    float d=here.x;
    if(elapsed>0.){
        vec3 sum=vec3(0.);
        for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y){
            ivec2 j=clamp(i+ivec2(x,y),ivec2(0),size-1);
            vec4 past=texelFetch(previous,j,0);
            vec3 diff=abs(sampleRGB(j,stepUV)-past.rgb);
            float agree=1.-smoothstep(.016,.075,max(diff.x,max(diff.y,diff.z)));
            float error=clamp(past.a-texelFetch(spatial,j,0).r,-.115,.115);
            sum+=exp2(-.42*float(x*x+y*y))*vec3(1.,agree,agree*error);
        }
        d+=exp2(-elapsed/.42)*sum.z/max(.05,sum.y)*smoothstep(.06,.76,sum.y/sum.x);
    }
    imageStore(result,i,vec4(d,0.,here.ba));
    imageStore(nextFrame,i,vec4(sampleRGB(i,stepUV),d));
}
)glsl";

// Combine a lower and upper envelope. Each envelope has a bounded
// derivative, so both eyes can sample the field without folding lines back
// on themselves. A tap whose cost exceeds the entire depth range (.5)
// cannot affect either envelope. Two 1D passes cover the full rectangle.
inline constexpr char warpLimitX[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D distances;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 range=vec2(1.,.5);
    // A second interval limits bending near a verified post. Carry
    // both limits through the same bounded passes as the main field.
    vec2 guide=vec2(.5,1.);
    for(int k=-18;k<=18;++k){
        ivec2 j=ivec2(clamp(i.x+k,0,size.x-1),i.y);
        vec4 v=texelFetch(distances,j,0);
        float z=clamp(v.x,.5,1.);
        float cost=abs(float(k))*.027;
        range.x=min(range.x,z+cost);
        range.y=max(range.y,z-cost);
        float margin=cost+mix(.5,0.023,smoothstep(.28,.78,v.a));
        guide.x=max(guide.x,v.b-margin);
        guide.y=min(guide.y,v.b+margin);
    }
    imageStore(result,i,vec4(range,guide));
}
)glsl";

inline constexpr char warpLimitY[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D envelopes;
layout(rgba16f,binding=0) writeonly uniform highp image2D result;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(result);
    if(any(greaterThanEqual(i,size)))return;
    vec2 range=vec2(1.,.5);
    vec2 guide=vec2(.5,1.);
    for(int k=-32;k<=32;++k){
        ivec2 j=ivec2(i.x,clamp(i.y+k,0,size.y-1));
        vec4 limits=texelFetch(envelopes,j,0);
        vec2 z=limits.xy;
        float cost=abs(float(k))*0.019;
        float wallCost=abs(float(k))*0.015625;
        guide.x=max(guide.x,limits.z-wallCost);
        guide.y=min(guide.y,limits.w+wallCost);
        range.x=min(range.x,z.x+cost);
        range.y=max(range.y,z.y-cost);
    }
    float z=mix(range.x,range.y,.57);
    // Clamp to a feasible interval. Where incompatible posts overlap,
    // use the middle of the conflict without choosing a different ray.
    z=.5*(min(guide.y,max(guide.x,z))+max(guide.x,min(guide.y,z)));
    imageStore(result,i,vec4(z,0.,0.,1.));
}
)glsl";

// One shared confidence for both eyes. Stratify the samples so a thin
// moving line cannot switch a complete frame by crossing a grid column.
// Use colour and depth together. A moving subtitle over a stable depth
// field, or noisy depth on a still picture, should not trigger a change.
inline constexpr char warpActivity[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D material;
layout(binding=1) uniform highp sampler2D movie;
layout(binding=2) uniform highp sampler2D lastState;
layout(binding=3) uniform highp sampler2D lastSamples;
layout(location=0) uniform float elapsed;
layout(location=1) uniform vec4 rect;
layout(rgba16f,binding=0) writeonly uniform highp image2D state;
layout(rgba16f,binding=1) writeonly uniform highp image2D samples;
layout(std430,binding=1) writeonly buffer Choice { highp uint sleeping; };
layout(location=2) uniform int probe;
shared highp vec3 block[128];
void main(){
    int idx=int(gl_LocalInvocationIndex);
    vec3 count=vec3(0.);
    for(int k=idx;k<4096;k+=128){
        ivec2 ij=ivec2(k%64,k/64);
        vec2 jitter=fract(.5+vec2(ij.yx)*vec2(.61803399,.41421356));
        vec2 p=mix(rect.xy,rect.zw,(vec2(ij)+jitter)/64.);
        vec4 cur=vec4(textureLod(movie,p,0.).rgb,textureLod(material,p,0.).b);
        if(elapsed>0.){
            vec4 diff=abs(texelFetch(lastSamples,ij,0)-cur);
            float c=smoothstep(.036,.10,max(diff.r,max(diff.g,diff.b)));
            float z=smoothstep(.023,.089,diff.a);
            count+=vec3(c,z,c*z);
        }
        imageStore(samples,ij,cur);
    }
    block[idx]=count;
    barrier();
    for(int k=64;k>0;k/=2){
        if(idx<k)block[idx]+=block[idx+k];
        barrier();
    }
    if(idx==0){
        vec3 dev=block[0]/4096.;
        float weight=1.,activity=0.;
        if(elapsed>0.){
            vec4 last=texelFetch(lastState,ivec2(0),0);
            // A local change in brightness is not enough to invalidate the
            // whole background. Compare colour changes that also move in
            // depth with the remaining colour changes. Keep broad camera
            // motion responsive even when the overlap is sparse.
            float joint=dev.z;
            float colourOnly=max(0.,dev.x-joint);
            float coupled=min(1.,joint/max(colourOnly,1./4096.));
            float motion=joint*max(dev.x,coupled)*clamp(.0333/elapsed,.35,2.);
            activity=mix(min(.048,motion),last.z,exp2(-elapsed/.10));
            // After a release the colour history will stop advancing.
            // Only a fresh shot can safely start observing the wall again.
            if(activity>.005 || last.x<1.)weight=max(0.,last.x-elapsed/.135);
        }
        imageStore(state,ivec2(0),vec4(weight,dev.x,activity,dev.z));
        if(probe!=0)sleeping=weight<=0.?1u:0u;
    }
}
)glsl";

} // namespace pilivr::camera
