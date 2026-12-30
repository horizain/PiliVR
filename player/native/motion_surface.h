#pragma once
#include <string>

namespace pilivr {

// Keep zero as the encoded default for both newly linked eye programs
// and the three-argument interval decoder.
enum GuideEncoding { EncodedGuide=0, PredictionGuide=1, LegacyLdiGuide=2 };
inline constexpr char kGuideTrack[]=R"glsl(
vec4 sampleGuideTrack(highp sampler2D guide,vec2 uv,float t,int encoding){
    ivec2 sz=textureSize(guide,0);
    vec2 grid=uv*vec2(sz);
    ivec2 ij=clamp(ivec2(floor(grid)),ivec2(0),sz-1);
    vec3 n=texelFetch(guide,ij,0).rgb;
    // Only the encoded guide records two-sided eligibility as B = -1.
    // A conflicting tap must preserve the nearest track's eligibility.
    bool encoded=encoding==0;
    if(encoded && n.z!=-1.)return vec4(n,0.);
    vec4 nearest=encoded?vec4(n.xy,t,1.):vec4(n,0.);
    vec3 filtered=textureLod(guide,uv,0.).rgb;
    // Prediction stores a one-sided displacement. Only the interpolated
    // displacement, not each individual tap, must agree with the nearest.
    if(encoding==1){
        if(abs(filtered.z-t)>.001){
            vec2 err=(filtered.xy-n.xy)*vec2(960.,536.);
            if(dot(err,err)>.25)filtered=n;
        }
        return vec4(filtered,0.);
    }
    // LDI stores the actual blend.
    if(encoding==2 && abs(filtered.z-t)>.001)return nearest;

    ivec2 lo=ivec2(floor(grid-.5));
    for(int y=0;y<2;y++)for(int x=0;x<2;x++){
        ivec2 p=clamp(lo+ivec2(x,y),ivec2(0),sz-1);
        vec3 v=texelFetch(guide,p,0).rgb;
        vec2 d=(v.xy-n.xy)*vec2(sz);
        if(dot(d,d)>.25 || (encoded?v.z!=-1.:abs(v.z-n.z)>.001))return nearest;
    }
    return encoded?vec4(filtered.xy,t,1.):vec4(filtered,0.);
}
vec4 sampleGuideTrack(highp sampler2D guide,vec2 uv,float t){
    return sampleGuideTrack(guide,uv,t,0);
}

// The guide center and the output pixel can straddle a frame boundary.
// Recover at the actual sample position, after filtering displacement.
bvec2 guideEndpoints(vec2 p,float t,int encoding,inout vec3 track,out vec2 posA,out vec2 posB){
    // Prediction has no second endpoint. Even a clipped ray must stay
    // on the previous shot, with the sampler clamping its coordinates.
    if(encoding==1){
        vec2 center=p+(1.-2.*t)*track.xy;
        posA=center-track.xy;
        posB=center+track.xy;
        track.z=0.;
        return bvec2(true,false);
    }
    posA=p-2.*t*track.xy;
    posB=p+2.*(1.-t)*track.xy;
    bool va=all(lessThanEqual(abs(posA-.5),vec2(.5)));
    bool vb=all(lessThanEqual(abs(posB-.5),vec2(.5)));
    if(!va && !vb){posA=p;posB=p;track=vec3(0.,0.,t);}
    else if(!va)track.z=1.;
    else if(!vb)track.z=0.;
    return bvec2(va,vb);
}
)glsl";

inline std::string withGuideTrack(std::string source){
    constexpr char token[]="// PILI_GUIDE_TRACK";
    const auto pos=source.find(token);
    if(pos!=std::string::npos)source.replace(pos,sizeof(token)-1,kGuideTrack);
    return source;
}

// Produce one camera-space colour image at the requested instant.
inline const std::string kMotionSurface=withGuideTrack(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D A,B,guide;
uniform float phase;
uniform int guideEncoding;
in vec2 uv;
out vec4 color;

// PILI_GUIDE_TRACK
void main(){
    vec3 track=sampleGuideTrack(guide,uv,phase,guideEncoding).xyz;
    vec2 a,b;
    guideEndpoints(uv,phase,guideEncoding,track,a,b);
    vec3 ca=textureLod(A,a,0.).rgb,cb=textureLod(B,b,0.).rgb;
    color=vec4(mix(ca,cb,track.z),1.);
}
)glsl");

} // namespace pilivr
