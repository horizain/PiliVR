#pragma once

namespace pilivr {

// Track unbounded camera material with depth and appearance matching.
inline constexpr char kSurfaceHistory[]=R"glsl(#version 310 es
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Raw { float raw[]; };
layout(std430,binding=1) readonly buffer Shape { float shaped[]; };
layout(std430,binding=2) readonly buffer Previous { vec4 prior[]; };
layout(std430,binding=3) writeonly buffer Current { vec4 surface[]; };
layout(binding=0) uniform highp sampler2D rgb;
layout(binding=1) uniform highp sampler2D forwardMap;
layout(binding=2) uniform highp sampler2D reverseMap;
layout(location=0) uniform ivec2 dims;
layout(location=1) uniform int useHistory;
layout(location=2) uniform int useFlow;
#ifdef CAMERA_MATERIAL_ONLY
layout(rgba16f,binding=0) writeonly uniform highp image2D material;
layout(std430,binding=4) writeonly buffer Diagnostic { float physical[]; };
#endif
// Cover the largest useful parallax footprint on a 518-wide map.
const int support=7;
// Inward candidates need their own support on both sides of the tile.
const int halo=2*support-1;
const int tile=64+2*halo;
shared float scene[tile],shape[tile];
shared vec3 colour[tile];
shared vec2 lifted[tile];
float norm2(vec3 c){return dot(c,c);}

// Find the last foreground sample, not a colour match to the centre.
// A shaded rim may be darker than *both* the object and the background.
// Continue the material up to a joint colour/depth break. Require the
// depth step to stand out over the slope on either side and never carry a
// maximum over a valley or a second boundary.
float proposedDepth(int x,int dir){
    float base=shape[x];
    float core=base,front=scene[x],back=front;
    float slope=0.;
    int coreAt=x,backAt=x;
    // Fit an ordered near/far pair on this scanline. Stop on either
    // side of a depth valley, including a one-texel gap between limbs.
    for(int k=1;k<=support;k++){
        int j=x-dir*k;
        float d=scene[j];
        if(d<front-.025)break;
        float delta=d-scene[j+dir];
        if(delta>.075 && norm2(colour[j]-colour[j+dir])>.012)break;
        slope=max(slope,delta);
        if(shape[j]>core){
            core=shape[j];
            coreAt=j;
        }
        front=max(front,d);
    }
    if(core<=base)return base;
    for(int k=1;k<=support;k++){
        int j=x+dir*k;
        float d=scene[j];
        if(d>back+.025)break;
        slope=max(slope,scene[j-dir]-d);
        if(d<back){
            back=d;
            backAt=j;
        }
    }
    float range=front-back;
    // A straight ramp spends one equal step per sample. At a boundary
    // the largest step explains a disproportionate share of the span.
    float edge=smoothstep(.08,.16,range)*smoothstep(.50,.70,slope/max(range,1e-4));
    float coverage=(scene[x]-back)/max(range,1.e-4);
    float material=smoothstep(.15,.48,coverage);
    vec3 cBack=colour[backAt];
    vec3 axis=colour[coreAt]-cBack;
    float contrast=norm2(axis);
    float fgColorTrust=0.;
    if(contrast>.012){
        float alphaColor=clamp(dot(colour[x]-cBack,axis)/contrast,0.,1.);
        float res=norm2(colour[x]-(cBack+alphaColor*axis));
        fgColorTrust=smoothstep(.012,.045,contrast)*
                     (1.-smoothstep(.08,.30,res/max(contrast,1e-4)))*
                     smoothstep(.45,.80,alphaColor);
    }
    return clamp(mix(base,core,edge*material*fgColorTrust),base,core);
}

// Take the inward minimum of the lift proposals up to the donor.
// On a monotone ramp the next window drops one term and adds a term
// no smaller than our donor, so the result cannot decrease.
float insideDepth(int x,int dir){
    int side=dir<0?0:1;
    float z=lifted[x][side];
    for(int k=1;k<support && z>shape[x];k++){
        int j=x-dir*k;
        if(shape[j]>=z)break;
        z=min(z,lifted[j][side]);
    }
    return max(shape[x],z);
}

// Recover narrow branches of a larger surface. Require a depth ridge
// bracketed by the same farther material on both sides of its normal.
// A single contour, a texture on a plane or a gap between two limbs
// cannot establish this ordering.
float connectedRidge(ivec2 p,int at,float z){
    if(p.x<3 || p.y<3 || p.x>=dims.x-3 || p.y>=dims.y-3)return z;
    vec3 c=colour[at];
    float here=scene[at];
    // A resolved step straight into a wider surface is its boundary,
    // never a separate ridge. Keep its original coverage decision.
    float boundary=smoothstep(.025,.075,max(scene[at-1],scene[at+1])-here);
    if(boundary>=1.)return z;
    // Skip interiors before looking outside the shared tile.
    float supportX=0.;
    for(int d=-3;d<=3;d++){
        float behind=smoothstep(.015,.025,here-scene[at+d]);
        float contrast=smoothstep(.001,.012,norm2(colour[at+d]-c));
        supportX=max(supportX,behind*contrast);
    }
    if(supportX<=0.)return z;
    float best=z;
    for(int dy=-1;dy<=1;dy++){
        ivec2 normal=ivec2(1,dy);
        vec3 a=c,b=c;
        float left=0.,right=0.;
        float leftWeight=0.,rightWeight=0.;
        for(int k=1;k<=3;k++){
            ivec2 l=p-k*normal,r=p+k*normal;
            vec3 ca=texelFetch(rgb,l,0).rgb,cb=texelFetch(rgb,r,0).rgb;
            float da=norm2(c-ca),db=norm2(c-cb);
            // Rank by supported contrast. A near tie in depth cannot
            // qualify a whole path merely by changing its ordering.
            float wl=smoothstep(.015,.025,here-raw[l.y*dims.x+l.x]);
            float wr=smoothstep(.015,.025,here-raw[r.y*dims.x+r.x]);
            if(da*wl>left*leftWeight){left=da;leftWeight=wl;a=ca;}
            if(db*wr>right*rightWeight){right=db;rightWeight=wr;b=cb;}
        }
        float contrast=min(left,right);
        if(contrast<=.001)continue;
        float valid=smoothstep(.001,.012,contrast)*(1.-smoothstep(.04,.25,norm2(a-b)/contrast));
        valid=min(valid,min(leftWeight,rightWeight));
        if(valid<=0.)continue;
        vec3 back=.5*(a+b);
        vec3 direction=c-back;
        float axis2=max(1.e-5,norm2(direction));
        vec3 axis=direction/axis2;
        for(int signY=-1;signY<=1;signY+=2){
            ivec2 step=signY*ivec2(-dy,1);
            float floorZ=here,visible=valid;
            for(int k=1;k<=support;k++){
                ivec2 q=p+k*step;
                if(any(lessThan(q,ivec2(0))) || any(greaterThanEqual(q,dims)))break;
                int i=q.y*dims.x+q.x;
                vec3 v=texelFetch(rgb,q,0).rgb-back;
                // Follow contrast, allowing shading but never a change
                // to the farther material or a second depth valley.
                float coverage=dot(v,axis);
                visible=min(visible,smoothstep(.15,.48,coverage));
                // A brighter core can lie beyond the tip on the same colour
                // axis. Reject perpendicular colour changes along the path.
                float residual=norm2(v-coverage*direction)/axis2;
                visible=min(visible,1.-smoothstep(.08,.30,residual));
                visible=min(visible,1.-smoothstep(.015,.025,floorZ-raw[i]));
                if(visible<=0.)break;
                floorZ=max(floorZ,raw[i]);
                // Reach beyond the three-sample cross section before
                // accepting a donor from the wider material.
                if(k<3)continue;
                float rise=smoothstep(.025,.075,shaped[i]-here);
                best=max(best,mix(z,shaped[i],visible*rise));
            }
        }
    }
    return mix(z,best,supportX*(1.-boundary));
}

void main(){
    int start=int(gl_WorkGroupID.x)*64;
    int lane=int(gl_LocalInvocationID.x);
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(p.y>=dims.y)return;
    for(int t=lane;t<tile;t+=64){
        int x=clamp(start+t-halo,0,dims.x-1);
        int k=p.y*dims.x+x;
        scene[t]=raw[k];
        shape[t]=shaped[k];
        colour[t]=texelFetch(rgb,ivec2(x,p.y),0).rgb;
    }
    memoryBarrierShared();
    barrier();
    for(int t=lane+support;t<tile-support;t+=64)
        lifted[t]=vec2(proposedDepth(t,-1),proposedDepth(t,1));
    memoryBarrierShared();
    barrier();
    if(p.x>=dims.x)return;
    int i=p.y*dims.x+p.x;
    int at=lane+halo;
    vec3 c=colour[at];
    float z=max(insideDepth(at,-1),insideDepth(at,1));
    float ridge=connectedRidge(p,at,z);
    float coverage=smoothstep(.025,.075,ridge-z);
    z=ridge;
    float observation=raw[i];
    vec2 size=vec2(dims);
    vec2 uv=(vec2(p)+.5)/size;
    vec2 q=vec2(p);
    bool valid=useHistory!=0;
    if(valid && useFlow!=0){
        vec2 scale=1./(8.*vec2(textureSize(reverseMap,0)));
        vec2 back=textureLod(reverseMap,uv,0.).xy;
        vec2 at=uv+scale*back;
        vec2 err=back+textureLod(forwardMap,at,0.).xy;
        valid=dot(err,err)<4. && dot(back,back)<4096.;
        q=at*size-.5;
    }
    float age=1.;
    if(valid && all(greaterThanEqual(q,vec2(0.))) && all(lessThanEqual(q,size-1.))){
        // Never average foreground and background to produce a fictitious
        // history sample. Select a matching member of the bilinear support.
        float best=1.e6;
        vec4 match=vec4(0.);
        for(int k=0;k<4;k++){
            ivec2 u=min(ivec2(q)+ivec2(k&1,k>>1),dims-1);
            vec4 prev=prior[u.y*dims.x+u.x];
            vec3 old=unpackUnorm4x8(floatBitsToUint(prev.z)).rgb;
            float dz=observation-prev.y;
            vec2 dp=q-vec2(u);
            float cost=norm2(c-old)+2.*dz*dz+.002*dot(dp,dp);
            if(cost<best){best=cost;match=prev;}
        }
        // Even a partial loss of edge support can leave stale lift above
        // a neighbour that already reset to the same fresh depth.
        float lift=z-observation,oldLift=match.x-match.y;
        float du=lift-oldLift;
        float trust=1.-smoothstep(.003,.025,best+2.*du*du);
        if(oldLift>lift)trust=0.;
        // Accumulate only geometry, never colour. A change of material
        // or an occlusion starts a fresh observation.
        age=min(6.,1.+trust*unpackHalf2x16(floatBitsToUint(match.w)).y);
        z=mix(z,match.x,1.-1./age);
    }
    // Share the existing 16-byte record. Age goes in the upper half
    // (always 1..6), so the packed float is finite and normal.
    float info=uintBitsToFloat(packHalf2x16(vec2(coverage,age)));
    surface[i]=vec4(z,observation,uintBitsToFloat(packUnorm4x8(vec4(c,.25))),info);
#ifdef CAMERA_MATERIAL_ONLY
    // RGB carries the same stabilized physical coordinate. Only B is
    // consumed by the dual-layer renderer. No scalar inverse is requested.
    float cameraZ=clamp(z,0.,1.);
    imageStore(material,p,vec4(vec3(cameraZ),2.));
    physical[i]=cameraZ;
#endif
}
)glsl";
} // namespace pilivr
