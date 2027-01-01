#pragma once
#include <string>

// Optional DA2 518 repair, real frames only. Visibility steers disoccluded
// background colour. Upright boundaries and thin coloured extensions may
// choose a different local projection plane at draw time. Do not write any
// of these corrections to depth, the matte, cached colours or registration.
// The eye baseline and convergence are unchanged.
namespace pilivr::camera {

// Never carry a contour over a cut, seek, repeated timestamp, long gap or
// disabled interval. prepare() already supplies zero elapsed time on a cut.
inline float structureInterval(bool ready,float dt){
    return ready && dt>0.f && dt<=.085f?dt:0.f;
}

// RG holds (confidence * depth, confidence), BA a two-sided luminance
// signature for validating history. This pass never stores old RGB. The
// filter targets long upright edges with a broad, moderately distant plane
// on one side. Reject steep depth jumps, thin stripes and non-picture bars.
// A separate RGBA8 grid stores premultiplied RG chroma differences,
// B foreground depth and A confidence for the current frame only.
inline constexpr char structure[]=R"glsl(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp sampler2D field;
layout(binding=1) uniform highp sampler2D original;
layout(binding=2) uniform highp sampler2D prior;
layout(binding=3) uniform highp sampler2D offsets;
layout(rgba16f,binding=2) writeonly uniform highp image2D augmented;
layout(rgba16f,binding=0) writeonly uniform highp image2D dest;
layout(rgba8,binding=1) writeonly uniform highp image2D ribbons;
float delta(vec3 a,vec3 b){
    vec3 d=abs(a-b);
    return max(d.r,max(d.g,d.b));
}
layout(location=0) uniform float dt;
layout(location=1) uniform vec4 activeRect;
// Four hidden ReLU units distilled from the horizontal derivative of
// the two RowFlow inverse maps. Use mirrored inputs and a shared network,
// so reflecting the scene exchanges the eyes exactly. Uniform depth has
// zero directional response. The magnitude only affects background fill.
float compressRow(vec4 left,vec4 right){
    const mat4 a=mat4(
        vec4(0.5560517,-0.5056242,-0.3369317,-0.8176144),
        vec4(0.991897,-0.0679232,-0.9797497,-0.4478872),
        vec4(-0.0167574,0.3076842,-1.4711441,-0.2370737),
        vec4(0.9750972,-1.1150752,-0.5530126,-0.0474161));
    const mat4 b=mat4(
        vec4(0.0479112,0.4899206,0.4875098,0.5050203),
        vec4(-1.8868719,-0.044255,0.4409323,-1.3739173),
        vec4(-0.6602407,1.0943882,0.4247444,-0.0174766),
        vec4(0.0955548,0.4950635,-0.6323435,-0.3246805));
    return dot(max(a*left+b*right+vec4(0.1679884,-0.009229,0.1177245,0.4084756),vec4(0.)),
               vec4(-0.5410283,0.3309843,0.6366785,-0.7937722))+0.3401704;
}
float columnDepth(ivec2 i,int dx,int w){
    return texelFetch(field,ivec2(clamp(i.x+dx,0,w-1),i.y),0).b;
}
float visibility(ivec2 i,ivec2 size,vec4 v){
    if(v.g-v.r<=.04 || v.a<=.01)return 0.;
    int w=size.x;
    vec4 a=vec4(columnDepth(i,-11,w), columnDepth(i,-7,w),
                columnDepth(i,-4,w), columnDepth(i,-2,w))-v.b;
    vec4 b=vec4(columnDepth(i,2,w), columnDepth(i,4,w),
                columnDepth(i,7,w), columnDepth(i,11,w))-v.b;
    vec2 slope=vec2(compressRow(a,b),compressRow(b.wzyx,a.wzyx));
    vec2 conf=clamp(slope,0.,.75);
    return conf.x-conf.y;
}
// A depth notch can split one object into two. Require compatible
// foreground on both sides without crossing a visible colour edge.
float enclosed(ivec2 i,ivec2 size,vec4 v){
    float span=v.g-v.r;
    if(span<=.055 || v.a<=.01 || v.b>=mix(v.r,v.g,.60))return 0.;
    vec2 pixel=1./vec2(size);
    vec3 c=textureLod(original,(vec2(i)+.5)*pixel,0.).rgb;
    float cover=1.;
    for(int side=-1;side<=1;side+=2){
        float link=1.,support=0.;
        for(int k=1;k<=6;k++){
            ivec2 q=i+ivec2(side*k,0);
            if(q.x<0 || q.x>=size.x)break;
            vec3 error=abs(textureLod(original,(vec2(q)+.5)*pixel,0.).rgb-c);
            link=min(link,1.-smoothstep(.045,.11,max(error.r,max(error.g,error.b))));
            if(link<=support)break;
            float depth=texelFetch(field,q,0).b;
            support=max(support,min(link,smoothstep(.24,.46,(depth-v.r)/span)));
        }
        cover=min(cover,support);
        if(cover<=0.)break;
    }
    return cover*smoothstep(.01,.30,v.a);
}

float luma(vec3 v){return dot(v,vec3(.25,.50,.25));}
vec3 readColour(vec2 q){return textureLod(original,q,0.).rgb;}
float depthAt(vec2 q){return textureLod(field,q,0.).b;}
float consistency(vec2 a,vec2 b,vec3 l,vec3 r,vec2 dy){
    vec3 p=readColour(a+dy),q=readColour(b+dy);
    float error=max(delta(p,l),delta(q,r));
    return (1.-smoothstep(.07,.22,error))*smoothstep(.07,.16,delta(p,q));
}
// A plane must continue on the same side at two longer radii. Matching
// colour on one side and matching depth on the other is insufficient.
float solid(vec2 q,vec2 dx,vec3 colour,float z){
    vec2 m=q+.8*dx,o=q+1.65*dx;
    float err=max(delta(colour,readColour(m)),delta(colour,readColour(o)));
    float zm=depthAt(m),zo=depthAt(o);
    float trend=max(abs(zm-zo),.55*abs(z-zm));
    return (1.-smoothstep(.065,.165,err))*(1.-smoothstep(.035,.085,trend))*
           smoothstep(.56,.635,min(zm,zo))*(1.-smoothstep(.76,.82,max(zm,zo)));
}
// Only source texels exhibiting a chromatic ridge inspect the flanks.
// An anchor is closer to the viewer, near its depth plateau, and matches
// both the colour and the intervening material. Hue is measured in RGB.
vec2 chroma(vec3 c){return c.rb-c.gg;}
float chromaRange(vec2 u){return max(max(abs(u.x),abs(u.y)),abs(u.x-u.y));}
float agreement(vec2 p,vec2 key){
    return 1.-smoothstep(.06,.105,chromaRange(chroma(readColour(p))-key));
}
void anchor(vec2 p,vec2 q,vec2 key,float z,float penalty,vec2 dy,inout vec4 found){
    if(any(lessThan(q,activeRect.xy)) || any(greaterThan(q,activeRect.zw)))return;
    vec4 v=textureLod(field,q,0.);
    float a=smoothstep(.78,.88,v.b)*(1.-smoothstep(.03,.10,v.g-v.b));
    // Another surface can have the same chroma. Reject a large depth
    // gap both between the endpoints and within the connecting path.
    float loss=v.b-z;
    a*=smoothstep(.015,.075,loss)*(1.-smoothstep(.18,.25,loss))*penalty;
    if(a<=0.)return;
    vec2 c=chroma(readColour(q));
    a*=(1.-smoothstep(.043,.102,chromaRange(c-key)))*smoothstep(.074,.116,chromaRange(c));
    a*=.72+.28*smoothstep(.82,.96,v.b);
    if(a<=found.w)return;
    vec2 m=.5*(p+q);
    float between=depthAt(m);
    float jump=max(abs(between-z),abs(between-v.b));
    a*=1.-smoothstep(.135,.20,jump);
    if(a<=found.w)return;
    // Similar hue alone cannot link a dark object to a reflection.
    vec3 start=readColour(p),end=readColour(q);
    a*=1.-smoothstep(.14,.25,delta(start,end));
    vec3 expected=.5*(start+end);
    float drift=delta(expected,readColour(m));
    float bridge=max(agreement(m,key),max(agreement(m-dy,key),agreement(m+dy,key)));
    a*=bridge*(1.-smoothstep(.11,.22,drift));
    if(a>found.w)found=vec4(c,v.b,a);
}
vec4 thinAnchor(vec2 p,vec2 pixel){
    vec2 dy=vec2(0.,pixel.y*4.5);
    if(any(lessThan(p-dy,activeRect.xy)) || any(greaterThan(p+dy,activeRect.zw)))return vec4(0.);
    vec2 c=chroma(readColour(p));
    float sat=chromaRange(c);
    if(sat<.07)return vec4(0.);
    vec2 top=chroma(readColour(p-dy)),bottom=chroma(readColour(p+dy));
    float support=smoothstep(.012,.060,sat-max(chromaRange(top),chromaRange(bottom)));
    support*=smoothstep(.064,.116,min(chromaRange(c-top),chromaRange(c-bottom)));
    if(support<=0.)return vec4(0.);
    // Do not treat a marking or reflection on a plane as an
    // extension. At least one side must recede from this sample.
    float z=depthAt(p),up=depthAt(p-dy),dn=depthAt(p+dy);
    support*=smoothstep(.002,.03,z-min(up,dn));
    if(support<=0.)return vec4(0.);
    vec4 found=vec4(0.);
    for(int s=-1;s<=1;s+=2){
        for(int k=0;k<3;k++){
            float n=6.+6.*float(k);
            vec2 q=p+pixel*vec2(n*float(s),0.);
            vec2 side=pixel*vec2(0.,.25*n);
            float fade=1.-.045*float(k);
            anchor(p,q,c,z,fade,.25*dy,found);
            anchor(p,q-side,c,z,fade,.25*dy,found);
            anchor(p,q+side,c,z,fade,.25*dy,found);
        }
    }
    // A thin extension must have background beyond it on both sides.
    found.w*=support*smoothstep(.03,.105,found.z-max(up,dn));
    return found;
}
// Cover both eye projections with one shared tile, seven horizontal cells
// either side, one vertical cell for filtering. All invocations participate,
// including the padding at the right and bottom of a non-multiple-of-8 grid.
shared vec4 localTips[220];
vec4 spreadTip(ivec2 i,vec2 pixel){
    ivec2 local=ivec2(gl_LocalInvocationID.xy);
    ivec2 corner=i-local-ivec2(7,1);
    for(int j=int(gl_LocalInvocationIndex);j<220;j+=64){
        ivec2 at=corner+ivec2(j%22,j/22);
        localTips[j]=thinAnchor((vec2(at)+.5)*pixel,pixel);
    }
    barrier();
    vec4 v=vec4(0.);
    for(int y=0;y<3;y++)for(int x=0;x<15;x++){
        vec4 q=localTips[(local.y+y)*22+local.x+x];
        q.a*=1.-.015*float(abs(x-7))-.18*float(abs(y-1));
        if(q.a>v.a)v=q;
    }
    float a=smoothstep(.025,.38,v.a);
    return vec4((.5+.5*v.xy)*a,v.z*a,a);
}

vec4 uprightPlane(vec2 p,vec2 pixel){
    vec2 dx=vec2(pixel.x*6.,0.),dy=vec2(0.,pixel.y*3.);
    vec2 a=p-dx,b=p+dx;
    vec3 l=readColour(a),r=readColour(b);
    float edge=smoothstep(.095,.185,delta(l,r));
    if(edge<=0.)return vec4(0.);
    float up=min(consistency(a,b,l,r,-dy),consistency(a,b,l,r,-3.*dy));
    float dn=min(consistency(a,b,l,r,dy),consistency(a,b,l,r,3.*dy));
    float weight=edge*max(up,dn);
    float au=depthAt(a-2.*dy),bu=depthAt(b-2.*dy);
    float ad=depthAt(a+2.*dy),bd=depthAt(b+2.*dy);
    float t=(up+.001)/(up+dn+.002);
    float za=mix(depthAt(a),mix(ad,au,t),.5),zb=mix(depthAt(b),mix(bd,bu,t),.5);
    float z=max(za,zb);
    float ls=solid(a,-dx,l,za),rs=solid(b,dx,r,zb);
    weight*=max(ls,rs);
    weight*=1.-smoothstep(.22,.30,abs(za-zb));
    vec2 local=textureLod(field,p,0.).rg;
    weight*=1.-smoothstep(.26,.35,local.y-local.x);
    // A nearer material in the middle can occlude a straight edge.
    // Do not extend the background plane across that foreground.
    weight*=1.-smoothstep(.045,.115,depthAt(p)-z);
    float tied=1.-smoothstep(.015,.04,abs(z-local.y));
    z=mix(z,local.y,tied);
    return vec4(weight*z,weight,luma(l),luma(r));
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy),size=imageSize(dest);
    vec2 pixel=1./vec2(size);
    vec4 ribbon=spreadTip(i,pixel);
    if(any(greaterThanEqual(i,size)))return;
    // Preserve the existing stabilized surface and both offset channels
    // bit for bit. Extra shader arithmetic in the original stabilization
    // pass changes FP16 rounding on Adreno, even when the cue is disabled.
    vec4 surface=texelFetch(field,i,0);
    vec2 offset=texelFetch(offsets,i,0).rg;
    vec2 evidence=vec2(visibility(i,size,surface),enclosed(i,size,surface));
    imageStore(augmented,i,vec4(offset,evidence));
    vec2 p=(vec2(i)+.5)*pixel;
    vec2 guard=vec2(16.,9.)*pixel;
    if(any(lessThan(p-guard,activeRect.xy)) || any(greaterThan(p+guard,activeRect.zw))){
        imageStore(ribbons,i,vec4(0.));
        imageStore(dest,i,vec4(0.));
        return;
    }
    imageStore(ribbons,i,ribbon);
    vec4 v=uprightPlane(p,pixel);
    if(dt>0. && v.y>.01){
        vec4 prev=texelFetch(prior,i,0);
        if(prev.y>.01){
            vec2 deltaY=abs(prev.zw-v.zw);
            float trust=1.-smoothstep(.012,.045,max(deltaY.x,deltaY.y));
            float depth=v.x/v.y,before=prev.x/prev.y;
            trust*=1.-smoothstep(.045,.11,abs(depth-before));
            float memory=trust*exp2(-dt/.12); // 120 ms half-life
            v.y=mix(v.y,prev.y,memory);
            v.x=v.y*mix(depth,before,memory);
        }
    }
    imageStore(dest,i,v);
}
)glsl";

inline constexpr char edgeResolve[]=R"glsl(
#define PILI_EDGE_ASSIST 1
layout(binding=6) uniform highp sampler2D observed;
layout(binding=7) uniform highp sampler2D structureMap;
layout(binding=8) uniform highp sampler2D ribbons;
layout(binding=9) uniform highp sampler2D surfaceMap;
layout(binding=10) uniform highp sampler2D motionState;
layout(location=6) uniform int singleRay;
layout(location=7) uniform vec4 captionRect;
vec2 chroma(vec3 c){return c.rb-c.gg;}
float chromaRange(vec2 u){return max(max(abs(u.x),abs(u.y)),abs(u.x-u.y));}
float agree(vec3 c,vec2 key){
    return 1.-smoothstep(.042,.098,chromaRange(chroma(c)-key));
}
float affinity(vec2 p,vec2 dy,vec2 key){
    float here=agree(textureLod(original,p,0.).rgb,key);
    float up=agree(textureLod(original,bound(p-dy),0.).rgb,key);
    float dn=agree(textureLod(original,bound(p+dy),0.).rgb,key);
    return max(here,max(up,dn));
}
float coloured(vec3 s,vec2 key){
    vec2 c=chroma(s);
    float scale=dot(c,key)/max(.001,dot(key,key));
    float offAxis=chromaRange(c-scale*key);
    return smoothstep(.04,.50,scale)*(1.-smoothstep(.04,.10,offAxis));
}

// If a narrow feature leaves a hole, look for the actual background at
// the same column, just above or below. Suppress both sides of a mixed edge.
vec3 exposed(vec2 p,vec2 dy,vec2 ray,vec2 key,vec3 fallback,float farDepth){
    vec2 a=textureLod(structureMap,bound(p-dy),0.).rg;
    vec2 b=textureLod(structureMap,bound(p+dy),0.).rg;
    vec2 plate=a+b;
    float wallDepth=mix(farDepth,plate.x/max(.001,plate.y),smoothstep(.05,.75,plate.y));
    vec2 q=bound(p+ray*projectComfort(wallDepth));
    vec3 up=textureLod(original,bound(q-dy),0.).rgb;
    vec3 dn=textureLod(original,bound(q+dy),0.).rgb;
    float u=1.-coloured(up,key),v=1.-coloured(dn,key);
    vec3 visible=(up*u+dn*v)/max(.001,u+v);
    float agreeWall=1.-smoothstep(.055,.160,colourDistance(up,dn));
    float valid=max(agreeWall,max(u,v)-min(u,v));
    return mix(fallback,visible,valid*smoothstep(.15,.82,u+v));
}

void projectEdges(vec2 p,vec2 ray,float farDepth,inout vec3 rgb,inout float z){
    // One depth for both views. Skip subpixel disagreements and
    // always sample the current frame inside the active picture.
    vec2 edge=textureLod(structureMap,p,0.).rg;
    if(edge.y>.001){
        float layer=projectComfort(edge.x/edge.y);
        float d=abs(layer-z)*abs(ray.x)*float(textureSize(movie,0).x);
        edge.y*=smoothstep(.55,2.,d);
        rgb=mix(rgb,textureLod(movie,bound(p+ray*layer),0.).rgb,edge.y);
        z=mix(z,layer,edge.y);
    }
    // A narrow, connected detail can overhang the depth contour. Only
    // replace pixels supported by its colour in this or the proposed ray.
    vec4 tip=textureLod(ribbons,p,0.);
    if(tip.a>.05){
        vec2 key=2.*tip.rg/tip.a-1.;
        float layer=projectComfort(tip.b/tip.a);
        vec2 f=bound(p+layer*ray),b=bound(p+z*ray);
        vec3 fg=textureLod(movie,f,0.).rgb;
        vec2 dy=vec2(0.,5.5/float(textureSize(field,0).y));
        float reach=coloured(fg,key),old=coloured(rgb,key);
        float footprint=abs(ray.x)*float(textureSize(movie,0).x);
        float a=smoothstep(.035,.52,tip.a)*smoothstep(1.,8.,footprint);
        // A full near hit at the anchor depth already has the right
        // material. Replacing it can punch holes in sleeves and garments.
        float deviation=abs(tip.b/tip.a-textureLod(field,f,0.).b);
        float established=smoothstep(.65,.99,textureLod(front,f,0.).a);
        a*=1.-established*(1.-smoothstep(.025,.08,deviation));
        float paint=smoothstep(.015,.61,reach);
        float due=max(affinity(b,.15*dy,key),affinity(p,.15*dy,key));
        float restore=max(smoothstep(.005,.45,old),due*(1.-established));
        if(restore>0. && paint<1.){
            vec3 cover=exposed(p,dy,ray,key,fg,farDepth);
            rgb=mix(rgb,cover,a*restore);
        }
        z=mix(z,layer,paint*a);
        rgb=mix(rgb,fg,a*paint);
    }
}

// The near and far ray delimit a narrow region in the *source*. Locate
// its transition with a fixed number of taps. Filter just outside the
// silhouette so a mixed foreground sample cannot stretch along a row.
vec3 contact(vec2 f,vec2 b,vec2 z,float farDepth,float span,vec3 fallback,out vec2 q){
    float lo=0.,hi=1.;
    for(int i=0;i<3;++i){
        float t=.5*(lo+hi);
        float depth=(textureLod(field,mix(b,f,t),0.).b-farDepth)/span;
        if(depth<.32){hi=t;z.x=depth;}else{lo=t;z.y=depth;}
    }
    float t=mix(lo,hi,clamp((z.y-.32)/max(.001,z.y-z.x),0.,1.));
    vec2 dx=vec2(1./float(textureSize(field,0).x),0.);
    q=bound(mix(b,f,.86*t+.09)+sign(f.x-b.x)*dx);
    vec3 a=textureLod(original,bound(q-.32*dx),0.).rgb;
    vec3 c=textureLod(original,bound(q+.32*dx),0.).rgb;
    return mix(.5*(a+c),fallback,smoothstep(.02,.24,textureLod(front,q,0.).a));
}
// Keep a narrow horizontal feature only if the wall agrees above and
// below, and the feature itself continues along this row.
float thinDetail(vec2 q,float side,vec3 edge,vec3 saved,vec3 here,vec3 mid){
    vec2 pixel=1./vec2(textureSize(field,0));
    vec3 up=textureLod(original,bound(q-vec2(0.,pixel.y)),0.).rgb;
    vec3 dn=textureLod(original,bound(q+vec2(0.,pixel.y)),0.).rgb;
    vec3 outwards=textureLod(original,bound(q+vec2(side*.75*pixel.x,0.)),0.).rgb;
    float wall=max(colourDistance(up,saved),colourDistance(dn,saved));
    float contrast=max(colourDistance(up,edge),colourDistance(dn,edge));
    float across=min(colourDistance(mid,edge),colourDistance(here,edge));
    return smoothstep(.06,.17,contrast)*(1.-smoothstep(.05,.15,wall))*
        (1.-smoothstep(.035,.14,colourDistance(outwards,edge)))*(1.-smoothstep(.035,.13,across));
}
vec3 assistedFill(vec2 p,vec2 f,vec2 b,vec4 df,vec4 db,vec2 pair,float span,vec4 wall,vec3 back,vec4 fore){
    vec2 z=(vec2(df.b,db.b)-pair.r)/span;
    float gap=smoothstep(2.,6.,abs(f.x-b.x)*float(textureSize(original,0).x));
    gap*=1.-smoothstep(.10,.28,-z.x);
    float clear=1.-smoothstep(.06,.45,fore.a);
    float inferred=1.-smoothstep(.55,.99,wall.a);
    if(gap<=0. || (clear<=0. && inferred<=0.))return back;

    float side=sign(f.x-b.x);
    float slope=-side*textureLod(interiorMap,.5*(f+b),0.).b;
    float opening=smoothstep(.12,.48,slope),closing=smoothstep(.14,.34,-slope);
    float filled=textureLod(interiorMap,f,0.).a;
    filled*=max(1.-smoothstep(.22,.38,z.x),closing)*max(clear,inferred*closing);
    vec3 here=textureLod(original,f,0.).rgb;
    vec3 rgb=back;
    if(clear>0.){
        vec3 there=textureLod(original,b,0.).rgb;
        vec3 mid=textureLod(original,.5*(f+b),0.).rgb;
        vec3 saved=wall.rgb/wall.a;
        vec4 nearObs=textureLod(observed,f-phase.xy,0.);
        float change=colourDistance(nearObs.rgb,here);
        float conflict=colourDistance(here,saved);
        if(opening>0.){
            vec4 old=textureLod(observed,b-phase.xy,0.);
            vec2 dx=vec2(1./float(textureSize(field,0).x),0.);
            vec3 outer=textureLod(original,bound(f+side*2.*dx),0.).rgb;
            // A registered far strip can match the foreground exactly.
            // Restore the held wall only if the strip continues outwards.
            float seen=smoothstep(.6,.96,nearObs.a)*(1.-smoothstep(.04,.10,change));
            float farStrip=seen*(1.-smoothstep(.12,.42,z.x))*(1.-smoothstep(.035,.10,colourDistance(outer,here)));
            float age=smoothstep(.10,.55,old.a);
            float keep=farStrip*age*smoothstep(.10,.24,conflict);
            if(keep>0. && inferred>0. && colourDistance(back,saved)>.02){
                float pinned=min(flank(f,-3.*dx,here),flank(f,3.*dx,here));
                rgb=mix(rgb,saved,opening*keep*inferred*(1.-pinned));
            }
            if(inferred>0. && (db.a>.1 || z.y>.25)){
                vec2 q;
                vec3 edge=contact(f,b,z,pair.r,span,rgb,q);
                // Most edge colours should agree with the local gamut.
                // A verified fine line has two additional wall witnesses.
                vec3 limit=clamp(edge,min(here,there),max(here,there));
                float valid=1.-smoothstep(.04,.14,colourDistance(edge,limit));
                valid*=1.-smoothstep(.115,.225,colourDistance(edge,saved));
                valid*=(1.-smoothstep(.60,.92,old.a))*(1.-keep);
                float line=thinDetail(q,side,edge,saved,here,mid);
                rgb=mix(rgb,edge,opening*inferred*max(valid,line));
                float stale=farStrip*age*(1.-smoothstep(.76,1.,old.a));
                rgb=mix(rgb,here,opening*inferred*stale*(1.-smoothstep(.13,.20,conflict))*(1.-keep));
                // On a smooth wall a stale sample can draw a second
                // silhouette. Check the next outward texel before using
                // the current frame at the boundary.
                vec3 next=textureLod(original,bound(q+side*dx),0.).rgb;
                float plain=1.-smoothstep(.022,.067,colourDistance(next,edge));
                plain*=1.-smoothstep(.078,.175,colourDistance(here,edge));
                plain*=1.-smoothstep(.095,.175,colourDistance(saved,edge));
                rgb=mix(rgb,edge,opening*inferred*plain*farStrip*(1.-keep));
            }
            // New foreground over a recently exposed background.
            float moving=farStrip*age*(1.-smoothstep(.965,1.,old.a))*(1.-smoothstep(.10,.35,z.y));
            moving*=smoothstep(.04,.105,colourDistance(there,old.rgb))*(1.-smoothstep(.07,.13,colourDistance(here,old.rgb)));
            rgb=mix(rgb,here,opening*moving);
            // At the outer edge the far ray may still see the actual
            // background. Keep that sample if the strip is continuous.
            float layer=1.-smoothstep(.15,.46,z.y);
            float match=1.-smoothstep(.065,.13,colourDistance(mid,there));
            match*=1.-smoothstep(.10,.17,colourDistance(here,there));
            vec3 plate=textureLod(original,bound(b+side*dx),0.).rgb;
            float supported=1.-smoothstep(.035,.095,colourDistance(plate,there));
            rgb=mix(rgb,there,layer*match*supported*inferred*farStrip*opening*(1.-keep));
        }
        // Do not paint a stale colour inside an unbroken moving surface.
        float error=max(colourDistance(here,there),colourDistance(here,mid));
        error=max(error,colourDistance(here,textureLod(original,p,0.).rgb));
        float uniformRay=(1.-smoothstep(.025,.065,error))*smoothstep(.045,.105,conflict);
        float changed=smoothstep(.4,.94,nearObs.a)*smoothstep(.04,.11,change);
        rgb=mix(rgb,here,inferred*uniformRay*max(changed,1.-opening));
    }
    rgb=mix(back,rgb,clear);
    return mix(back,mix(rgb,here,filled),gap);
}
)glsl";

inline std::string withEdgeAssist(std::string program,bool surfaceOnly=false){
    constexpr char marker[]="// PILI EDGE ASSIST";
    const auto pos=program.find(marker);
    if(pos==std::string::npos)return {};
    program.replace(pos,sizeof(marker)-1,edgeResolve);
    if(surfaceOnly)program.insert(pos,"#define PILI_SURFACE_ONLY 1\n");
    return program;
}

} // namespace pilivr::camera
