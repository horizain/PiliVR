#pragma once
#ifdef __ANDROID__
#include "common.h"
#else
#include <EGL/egl.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#endif
#ifndef LOGI
#define LOGI(...) ((void)0)
#endif
#ifndef LOGE
#include <cstdio>
#define LOGE(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while(0)
#endif
#include "disparity.h"
#include "surface_history.h"
#include "temporal_depth.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Adreno 740 OpenGL ES 3.1 compute-shader port of Disparity::prepare().
// Preserves exact math parity with disparity.h (despike3x3, BT.709 guidedRGB r=2,
// chroma-aware 5-tap joint-bilateral snap, r=7 relief boost + smooth cubic S-curve,
// power remap, and bidirectional Lipschitz slope bounds) while eliminating the
// ~10.8 ms CPU pass and zero-copying guide/output textures directly on the GPU.
struct DisparityGpu {
    // 16 binary16 samples inward from each edge, four per RGBA16F texel.
    // ES 3.1 supports rgba16f image stores even without single-channel r16f stores.
    static constexpr int pointBorderWidth=8;
    DisparityGpu()=default;
    DisparityGpu(const DisparityGpu&)=delete;
    DisparityGpu& operator=(const DisparityGpu&)=delete;
    DisparityGpu(DisparityGpu&&)=delete;
    DisparityGpu& operator=(DisparityGpu&&)=delete;
    bool initialized=false;
    bool ok=false;
    int allocW=0,allocH=0;

    struct ProgLoc {
        GLint uW=-1, uH=-1, uGuide=-1, uExtra1=-1, uExtra2=-1, uExtra3=-1, uExtra4=-1;
    };
    GLuint pTemporal=0,pSurfaceHistory=0,pCameraHistory=0,pContinuousHistory=0;
    GLuint bSurfaceHistory[2]{};
    int surfaceSlot=0;
    bool surfaceValid=false;
    GLuint pDespike=0,pAlignDepth=0;
    GLuint pGuidedInitH4=0;
    GLuint pGuidedV4AB=0;
    GLuint pBoxR2AB=0;
    GLuint pChromaDistBlend=0,pChromaBilat=0;
    GLuint pBox7Relief=0;
    GLuint pCameraDepth=0;
    GLuint pSeed=0,pReconstruct=0,pShape=0,pLipH=0,pLipV=0;
    GLuint pNarrowProtect=0,pLipProtH=0,pLipProtV=0,pLipProtVImg=0;
    GLuint pDepthPropagate=0,pLipVImg=0;
    bool hasImgStore=false;

    ProgLoc lDespike, lGuidedInitH4, lGuidedV4AB, lBoxR2AB;
    ProgLoc lChromaDistBlend, lChromaBilat, lBox7Relief, lLipH, lLipV;
    ProgLoc lCameraDepth;
    ProgLoc lSeed, lReconstruct, lShape, lNarrowProtect, lLipProtH, lLipProtV, lLipProtVImg, lLipVImg;
    struct PropLoc {
        GLint uW=-1,uH=-1,uHalfLimit=-1;
        GLint uPrevDepth=-1,uCurGuide=-1,uPrevGuide=-1,uFwd=-1,uRev=-1;
    } lProp;
    struct TempLoc {
        GLint uW=-1, uH=-1, uGuide=-1, uReset=-1;
        GLint uFlow=-1, uFwd=-1, uRev=-1;
        GLint uAffine=-1, uPhoto=-1, uStiff=-1, uDisocc=-1, uPersist=-1, uPersistMinMag=-1;
        GLint uEdgeRel=-1, uEdgePhoto=-1;
    } lTemp;

    // Ping-pong temporal state SSBOs (vec4: prevDepth, prevY, prevCb, prevCr)
    GLuint bTempState[2]{};
    GLuint bTempPersist=0, bTempOut=0;
    int tempSlot=0;
    bool tempHasHistory=false;

    // Ring-buffered staging SSBOs prevent implicit GLES CPU stalls while Adreno
    // finishes the previous frame's compute & PBO texture upload.
    static constexpr int kRawSlots = 3;
    static constexpr int kOutSlots = 2;
    GLuint bRawRing[kRawSlots]{}, bOutRing[kOutSlots]{};
    int rawSlot = 0, outSlot = 0;
    GLuint bOutLast = 0;

    // Intermediate SSBOs (allocated for allocW*allocH)
    GLuint bClean=0,bVec4=0,bVec4Tmp=0,bAB=0,bABTmp=0;
    GLuint bDRD=0,bV=0,bBoxTmp=0;

    static GLuint compileCompute(const char* src,const char* name,const char* fullHeader=nullptr){
        (void)name;
        GLuint s=glCreateShader(GL_COMPUTE_SHADER);
#ifdef PILI_DA2_E8
        if(std::strcmp(name,"temporal")==0){
            const char* nl=std::strchr(src,'\n');
            const char* parts[]={"#version 310 es\n#define DA2_FLOW 1\n",nl?nl+1:src};
            glShaderSource(s,2,parts,nullptr);
        }else
#endif
        if(fullHeader){
            const char* nl=std::strchr(src,'\n');
            const char* parts[]={fullHeader,nl?nl+1:src};
            glShaderSource(s,2,parts,nullptr);
        }else
        glShaderSource(s,1,&src,nullptr);
        glCompileShader(s);
        GLint compiled=0;
        glGetShaderiv(s,GL_COMPILE_STATUS,&compiled);
        if(!compiled){
            char info[2048]{};
            glGetShaderInfoLog(s,sizeof(info),nullptr,info);
            LOGE("DisparityGpu compile error (%s): %s",name,info);
            glDeleteShader(s);
            return 0;
        }
        GLuint p=glCreateProgram();
        glAttachShader(p,s);
        glLinkProgram(p);
        glDeleteShader(s);
        GLint linked=0;
        glGetProgramiv(p,GL_LINK_STATUS,&linked);
        if(!linked){
            char info[2048]{};
            glGetProgramInfoLog(p,sizeof(info),nullptr,info);
            LOGE("DisparityGpu link error (%s): %s",name,info);
            glDeleteProgram(p);
            return 0;
        }
        return p;
    }

    static void allocBuf(GLuint& b,size_t bytes,GLenum usage=GL_DYNAMIC_COPY){
        if(!b) glGenBuffers(1,&b);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,b);
        glBufferData(GL_SHADER_STORAGE_BUFFER,GLsizeiptr(bytes),nullptr,usage);
    }

    bool init(){
        if(initialized) return ok;
        initialized=true;
        GLint maj=0,min=0;
        glGetIntegerv(GL_MAJOR_VERSION,&maj);
        glGetIntegerv(GL_MINOR_VERSION,&min);
        if(maj<3||(maj==3&&min<1)){
            LOGI("DisparityGpu skipped: GLES %d.%d < 3.1",maj,min);
            return false;
        }

        // Align the completed prediction directly from its RGB anchor to this
        // frame. Do not accumulate errors by repeatedly warping the last output.
        pAlignDepth=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(std430,binding=0) readonly buffer InputDepth { float src[]; };
layout(std430,binding=1) writeonly buffer AlignedDepth { float dst[]; };
layout(binding=0) uniform highp sampler2D fwd;
layout(binding=1) uniform highp sampler2D rev;
layout(binding=2) uniform highp sampler2D currentRgb;
layout(binding=3) uniform highp sampler2D overlay;
layout(location=0) uniform ivec2 dims;
layout(location=1) uniform int guideMode;
const vec2 px=1./vec2(960.,536.);
bool inside(vec2 q){return all(lessThan(abs(q-.5),vec2(.5)));}

// At a retreating silhouette the backward lookup lands on the old
// foreground. Verify its new position, then step behind the moving edge
// to a background track visible in both frames. Only transfer depth.
float revealedDepth(vec2 uv,vec2 q,vec2 f,vec2 r,float separation,float original){
    if(guideMode==0 || !(separation>4. && separation<48.))return original;
    vec2 moved=q+f*px;
    vec2 support=uv-(f+r)*(1.+6./separation)*px;
    if(!inside(moved)||!inside(support))return original;
    vec2 back=textureLod(rev,support,0.).rg;
    vec2 prev=support+back*px;
    if(!inside(prev)||!(length(back-r)<2.))return original;
    if(!(length(textureLod(fwd,prev,0.).rg+back)<2. &&
         length(textureLod(rev,moved,0.).rg+f)<2.5))return original;
    ivec2 s=min(ivec2(prev*vec2(dims)),dims-1);
    float farD=src[s.y*dims.x+s.x];
    if(!(original-farD>.075))return original;
    if(guideMode==2 && max(textureLod(overlay,uv,0.).r,textureLod(overlay,support,0.).r)>=.5)
        return original;
    vec3 here=textureLod(currentRgb,uv,0.).rgb;
    vec3 bg=here-textureLod(currentRgb,support,0.).rgb;
    vec3 fg=here-textureLod(currentRgb,moved,0.).rgb;
    float confidence=(1.-smoothstep(.002,.016,dot(bg,bg)))*smoothstep(.018,.075,dot(fg,fg));
    return mix(original,farD,confidence);
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,dims))) return;
    int i=p.y*dims.x+p.x;
    vec2 uv=(vec2(p)+0.5)/vec2(dims);
    vec2 r=textureLod(rev,uv,0.0).rg;
    vec2 q=uv+r*px;
    if(!(dot(r,r)<=16384.) || any(lessThan(q,vec2(0))) || any(greaterThan(q,vec2(1)))){
        dst[i]=src[i]; return;
    }
    vec2 f=textureLod(fwd,q,0.0).rg;
    float err=length(f+r);
    float limit=2.5+0.16*length(r);
    if(!(err<limit)){dst[i]=revealedDepth(uv,q,f,r,err,src[i]);return;}
    vec2 t=clamp(q*vec2(dims)-0.5,vec2(0),vec2(dims-1));
    ivec2 a=ivec2(t),b=min(a+1,dims-1);
    vec2 m=fract(t);
    float top=mix(src[a.y*dims.x+a.x],src[a.y*dims.x+b.x],m.x);
    float bottom=mix(src[b.y*dims.x+a.x],src[b.y*dims.x+b.x],m.x);
    dst[i]=mix(src[i],mix(top,bottom,m.y),1.0-err/limit);
}
)glsl","align_depth");

        // 1. despike3x3: raw(0) -> clean(1)
        pDespike=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { float rawD[]; };
layout(std430,binding=1) writeonly buffer OutB { float outD[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    float v=rawD[i];
    if(isnan(v)||isinf(v)) v=0.5;
    float q[8];
    int n=0,farCnt=0;
    if(y>0&&y<uH-1&&x>0&&x<uW-1){
        q[0]=rawD[i-uW-1]; q[1]=rawD[i-uW]; q[2]=rawD[i-uW+1];
        q[3]=rawD[i-1];                    q[4]=rawD[i+1];
        q[5]=rawD[i+uW-1]; q[6]=rawD[i+uW]; q[7]=rawD[i+uW+1];
        n=8;
        for(int k=0;k<8;k++){
            if(isnan(q[k])||isinf(q[k])) q[k]=v;
            farCnt+=int(abs(q[k]-v)>0.09);
        }
        if(farCnt<5){ outD[i]=v; return; }
    }else{
        for(int oy=-1;oy<=1;oy++){
            int ny=y+oy;
            if(ny<0||ny>=uH) continue;
            for(int ox=-1;ox<=1;ox++){
                if(ox==0&&oy==0) continue;
                int nx=x+ox;
                if(nx<0||nx>=uW) continue;
                float nv=rawD[ny*uW+nx];
                if(isnan(nv)||isinf(nv)) nv=v;
                q[n++]=nv;
                farCnt+=int(abs(nv-v)>0.09);
            }
        }
        if(n<5||farCnt<n-3){ outD[i]=v; return; }
    }
    for(int k=1;k<n;k++){
        float key=q[k];
        int j=k-1;
        while(j>=0&&q[j]>key){ q[j+1]=q[j]; j--; }
        q[j+1]=key;
    }
    float med=q[n/2];
    int nearCnt=0;
    for(int k=0;k<n;k++) nearCnt+=int(abs(q[k]-med)<0.045);
    outD[i]=(nearCnt>=max(4,n-3)&&abs(v-med)>0.09)?med:v;
}
)glsl","despike3x3");

        // 2+3a fused: guidedInit + horizontal r=2 box mean -> bVec4Tmp
        pGuidedInitH4=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InP { float pBuf[]; };
layout(std430,binding=1) writeonly buffer OutV4 { vec4 v4[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
vec4 tapV4(int x,int y,int row){
    vec3 c8=floor(texelFetch(uGuide,ivec2(x,y),0).rgb*255.0+0.5);
    float L=(0.2126*c8.x+0.7152*c8.y+0.0722*c8.z)*(1.0/255.0);
    float p=pBuf[row+x];
    return vec4(L,p,L*L,L*p);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int row=y*uW;
    vec4 s=tapV4(clamp(x-2,0,uW-1),y,row)
          +tapV4(clamp(x-1,0,uW-1),y,row)
          +tapV4(x,y,row)
          +tapV4(clamp(x+1,0,uW-1),y,row)
          +tapV4(clamp(x+2,0,uW-1),y,row);
    v4[row+x]=s*0.2;
}
)glsl","guidedInitH4");

        // 3b+4 fused: vertical r=2 box mean + guidedAB -> bAB (vec2)
        pGuidedV4AB=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InV4 { vec4 src[]; };
layout(std430,binding=1) writeonly buffer OutAB { vec2 ab[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec4 s=src[clamp(y-2,0,uH-1)*uW+x]
          +src[clamp(y-1,0,uH-1)*uW+x]
          +src[i]
          +src[clamp(y+1,0,uH-1)*uW+x]
          +src[clamp(y+2,0,uH-1)*uW+x];
    vec4 v=s*0.2;
    float mL=v.x, mP=v.y;
    float varL=max(0.0,v.z-mL*mL);
    float cov=v.w-mL*mP;
    float a=cov/(varL+0.0010);
    ab[i]=vec2(a,mP-a*mL);
}
)glsl","guidedV4AB");

        // 5a+5b fused: separable r=2 box mean on vec2(a,b) in one pass via shared tiles
        pBoxR2AB=compileCompute(R"glsl(#version 310 es
layout(local_size_x=16,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { vec2 src[]; };
layout(std430,binding=1) writeonly buffer OutB { vec2 dst[]; };
uniform int uW,uH;
shared vec2 sTile[240];
shared vec2 sHoriz[192];
void main(){
    int lx=int(gl_LocalInvocationID.x), ly=int(gl_LocalInvocationID.y);
    int lid=int(gl_LocalInvocationIndex);
    int baseX=int(gl_WorkGroupID.x)*16, baseY=int(gl_WorkGroupID.y)*8;
    for(int t=lid;t<240;t+=128){
        int ty=t/20, tx=t%20;
        int gx=clamp(baseX+tx-2,0,uW-1), gy=clamp(baseY+ty-2,0,uH-1);
        sTile[t]=src[gy*uW+gx];
    }
    memoryBarrierShared();
    barrier();
    for(int t=lid;t<192;t+=128){
        int hy=t/16, hx=t%16;
        int b=hy*20+hx;
        sHoriz[t]=(sTile[b]+sTile[b+1]+sTile[b+2]+sTile[b+3]+sTile[b+4])*0.2;
    }
    memoryBarrierShared();
    barrier();
    int x=baseX+lx, y=baseY+ly;
    if(x>=uW||y>=uH) return;
    int b=ly*16+lx;
    vec2 s=sHoriz[b]+sHoriz[b+16]+sHoriz[b+32]+sHoriz[b+48]+sHoriz[b+64];
    dst[y*uW+x]=s*0.2;
}
)glsl","boxR2AB");

        // 6a+6b fused: chromaDist + chromaBlend -> writes dRD (for bilat) and vBuf
        pChromaDistBlend=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InM { vec2 mAB[]; };
layout(std430,binding=1) readonly buffer InP { float pBuf[]; };
layout(std430,binding=2) writeonly buffer OutD { vec2 dRD[]; };
layout(std430,binding=3) writeonly buffer OutV { float vBuf[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
uniform float uChromaTrustScale;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    ivec3 c8=ivec3(floor(texelFetch(uGuide,ivec2(x,y),0).rgb*255.0+0.5));
    float L=(0.2126*float(c8.x)+0.7152*float(c8.y)+0.0722*float(c8.z))*(1.0/255.0);
    float dR=0.0, dD=0.0, dL=0.0, dU=0.0;
    const float kInv255Sq=(1.0/255.0)*(1.0/255.0);
    if(x+1<uW){
        ivec3 dr=c8-ivec3(floor(texelFetch(uGuide,ivec2(x+1,y),0).rgb*255.0+0.5));
        dR=float(dr.x*dr.x+dr.y*dr.y+dr.z*dr.z)*kInv255Sq;
    }
    ivec3 dd=c8-ivec3(floor(texelFetch(uGuide,ivec2(x,min(y+1,uH-1)),0).rgb*255.0+0.5));
    dD=float(dd.x*dd.x+dd.y*dd.y+dd.z*dd.z)*kInv255Sq;
    dRD[i]=vec2(dR,dD);
    if(x>0){
        ivec3 dl=c8-ivec3(floor(texelFetch(uGuide,ivec2(x-1,y),0).rgb*255.0+0.5));
        dL=float(dl.x*dl.x+dl.y*dl.y+dl.z*dl.z)*kInv255Sq;
    }
    if(y>0){
        ivec3 du=c8-ivec3(floor(texelFetch(uGuide,ivec2(x,y-1),0).rgb*255.0+0.5));
        dU=float(du.x*du.x+du.y*du.y+du.z*du.z)*kInv255Sq;
    }
    vec2 ab=mAB[i];
    float g=clamp(ab.x*L+ab.y,0.0,1.0);
    float maxE=max(max(dL,dR),max(dU,dD));
    float trust=clamp((maxE-0.035)*(1.0/0.12),0.0,1.0)*clamp(uChromaTrustScale,0.0,1.0);
    vBuf[i]=g+trust*(pBuf[i]-g);
}
)glsl","chromaDistBlend");

        // 6c. chromaBilat: vBuf(0), dRD(1) -> refined(2)
        pChromaBilat=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InV { float vBuf[]; };
layout(std430,binding=1) readonly buffer InD { vec2 dRD[]; };
layout(std430,binding=2) writeonly buffer OutR { float outR[]; };
uniform int uW,uH;
float fastExpNeg(float x){
    return 1.0/(1.0+x+0.5*x*x+0.166667*x*x*x);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int row=y*uW;
    int i=row+x;
    int xl=row+max(0,x-1);
    int xr=row+min(uW-1,x+1);
    int yu=max(0,y-1)*uW;
    int yd=min(uH-1,y+1)*uW;
    float dL=(x>0)?dRD[i-1].x:0.0;
    float dR=dRD[i].x;
    float dU=(y>0)?dRD[yu+x].y:0.0;
    float dD=dRD[i].y;
    float wL=fastExpNeg(dL*28.0);
    float wR=fastExpNeg(dR*28.0);
    float wU=fastExpNeg(dU*28.0)*0.7;
    float wD=fastExpNeg(dD*28.0)*0.7;
    float num=vBuf[i]+wL*vBuf[xl]+wR*vBuf[xr]+wU*vBuf[yu+x]+wD*vBuf[yd+x];
    float den=1.0+wL+wR+wU+wD;
    outR[i]=clamp(num/den,0.0,1.0);
}
)glsl","chromaBilat");

        // 7. Tiled 15x15 box mean + relief and remap. Camera geometry and
        // the width-limited scalar surface share this dispatch, not the halo gate.
        // Global SSBO reads drop from ~30/pixel to ~4/pixel (tile halo reuse).
        pBox7Relief=compileCompute(R"glsl(#version 310 es
layout(local_size_x=32,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InS { float src[]; };
layout(std430,binding=1) writeonly buffer OutCamera { float cameraB[]; };
layout(std430,binding=2) writeonly buffer OutRem { float remB[]; };
uniform int uW,uH;
uniform float uHalfLimit, uDepthScale;
uniform float uReliefGain, uSCurveGain;
shared float sSrc[1012];
shared float sHoriz[704];
float mapDepth(float v){
    float r=clamp(v,0.0,1.0);
    float c=r-0.5;
    r=clamp(r+uSCurveGain*c*(0.25-c*c),0.0,1.0);
    float d=0.5+0.5*((r>0.0)?pow(r,1.08):0.0);
    if(d>0.5) d=0.5+(d-0.5)*uDepthScale;
    d=clamp(d,0.5-uHalfLimit,0.5+uHalfLimit);
    return d;
}
void main(){
    int lx=int(gl_LocalInvocationID.x), ly=int(gl_LocalInvocationID.y);
    int lid=int(gl_LocalInvocationIndex);
    int baseX=int(gl_WorkGroupID.x)*32, baseY=int(gl_WorkGroupID.y)*8;
    for(int t=lid;t<1012;t+=256){
        int ty=t/46, tx=t%46;
        int gx=clamp(baseX+tx-7,0,uW-1), gy=clamp(baseY+ty-7,0,uH-1);
        sSrc[t]=src[gy*uW+gx];
    }
    memoryBarrierShared();
    barrier();
    for(int t=lid;t<704;t+=256){
        int hy=t/32, hx=t%32;
        int b=hy*46+hx;
        float s=0.0;
        for(int k=0;k<15;k++) s+=sSrc[b+k];
        sHoriz[t]=s*(1.0/15.0);
    }
    memoryBarrierShared();
    barrier();
    int x=baseX+lx, y=baseY+ly;
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    float s=0.0;
    for(int k=0;k<15;k++) s+=sHoriz[(ly+k)*32+lx];
    float m=s*(1.0/15.0);
    float v=src[i];
    if(isnan(v)||isinf(v)) v=0.5;
    if(isnan(m)||isinf(m)) m=v;
    float detail=v-m;
    float tCliff=clamp((abs(detail)-0.035)*(1.0/0.070),0.0,1.0);
    float cliffKeep=1.0-tCliff*tCliff*(3.0-2.0*tCliff);
    int cx=lx+7, cy=ly+7;
    float vL2=sSrc[cy*46+(cx-2)]; if(isnan(vL2)||isinf(vL2)) vL2=v;
    float vR2=sSrc[cy*46+(cx+2)]; if(isnan(vR2)||isinf(vR2)) vR2=v;
    float vU2=sSrc[(cy-2)*46+cx]; if(isnan(vU2)||isinf(vU2)) vU2=v;
    float vD2=sSrc[(cy+2)*46+cx]; if(isnan(vD2)||isinf(vD2)) vD2=v;
    float hRamp=((v-vL2)*(vR2-v)>0.0)?min(abs(v-vL2),abs(vR2-v)):0.0;
    float vRamp=((v-vU2)*(vD2-v)>0.0)?min(abs(v-vU2),abs(vD2-v)):0.0;
    float span=max(hRamp,vRamp);
    float tHalo=clamp((span-0.06)*(1.0/0.10),0.0,1.0);
    float haloKeep=1.0-tHalo*tHalo*(3.0-2.0*tHalo);
    float relief=uReliefGain*detail*cliffKeep;
    // A monotone limb profile can be a real depth step. Suppressing its
    // relief in the camera map also moves the occlusion boundary. Limit
    // only scalar relief and reuse the common result on flat regions.
    float d=mapDepth(v+relief);
    cameraB[i]=d;
    remB[i]=haloKeep==1. ? d : mapDepth(v+relief*haloKeep);
}
)glsl","box7Relief");

        // 7b. Bypass guided smoothing and relief around flat steps and troughs.
        // Preserve guided camera depth on broad slopes and curved boundaries.
        pCameraDepth=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer RawD { float rawD[]; };
layout(std430,binding=1) readonly buffer GuidedM { float guidedM[]; };
layout(std430,binding=2) writeonly buffer CamOut { float camOut[]; };
layout(std430,binding=3) readonly buffer Observation { float observed[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uPointBorder;
uniform int uWritePointBorder;
uniform int uW,uH;
uniform float uHalfLimit,uDepthScale,uSCurveGain;
// The relief box reaches seven rows. A straight edge moving up to
// 1.25 texels/row can travel ceil(7*1.25) more columns in that span.
const int radius=7,travel=9,reach=radius+travel;
const int support=8,halo=reach+support,stride=64+2*halo;
shared float sRow[3*stride];
shared vec2 sConf[64+2*radius];
shared vec2 sStep[64+2*reach]; // confidence and signed depth change from left to right
shared uint sHasStraight;

bool finiteDepth(float v){return !isnan(v) && !isinf(v);}
float cleanAt(int i){
    float v=rawD[i];
    return finiteDepth(v)?v:.5;
}
float neighborError(int i,float original){
    float v=observed[i];
    return finiteDepth(v)?abs(v-original):1.;
}
// Despiking can erase a limb exiting the frame. Restore a border observation
// only with support from an actual four-connected neighbor.
float cameraTap(int x,int y){
    int i=y*uW+x;
    float v=cleanAt(i);
    if(x>0 && x<uW-1 && y>0 && y<uH-1)return v;
    float original=observed[i];
    if(!finiteDepth(original))return v;
    float e=1.;
    if(x>0)e=min(e,neighborError(i-1,original));
    if(x+1<uW)e=min(e,neighborError(i+1,original));
    if(y>0)e=min(e,neighborError(i-uW,original));
    if(y+1<uH)e=min(e,neighborError(i+uW,original));
    return mix(v,original,1.-smoothstep(.008,.025,e));
}

float plateauRange(int j,int s){
    vec3 inner=vec3(sRow[stride+j+2*s],sRow[j+3*s],sRow[2*stride+j+3*s]);
    vec3 outer=vec3(sRow[stride+j+5*s],sRow[j+5*s],sRow[2*stride+j+5*s]);
    float innerHi=max(inner.x,max(inner.y,inner.z));
    float innerLo=min(inner.x,min(inner.y,inner.z));
    float outerHi=max(outer.x,max(outer.y,outer.z));
    float outerLo=min(outer.x,min(outer.y,outer.z));
    float full=max(innerHi,outerHi)-min(innerLo,outerLo);
    float inside=innerHi-innerLo;
    float second=smoothstep(.24,.40,outerLo-innerHi);
    return mix(full,inside,second);
}

// The first two taps are the trough floor. The opposite wall may start
// anywhere from offset 2 through 7, with no return to the floor.
float valleyConfidence(int j,int s){
    float A=sRow[stride+j-s],C=sRow[stride+j],B=sRow[stride+j+7*s];
    float hi=max(A,B)-C,lo=min(A,B)-C;
    if(hi<=.32 || lo<=.025)return 0.;
    float E=0.;
    for(int row=0;row<3;row++){
        int i=row*stride+j;
        E=max(E,max(abs(sRow[i-2*s]-A),abs(sRow[i-s]-A)));
        E=max(E,max(abs(sRow[i]-C),abs(sRow[i+s]-C)));
        E=max(E,max(abs(sRow[i+7*s]-B),abs(sRow[i+8*s]-B)));
        float previous=C;
        for(int k=2;k<=6;k++){
            float v=sRow[i+k*s];
            E=max(E,min(abs(v-C),abs(v-B)));
            E=max(E,max(previous-v,0.));
            previous=v;
        }
    }
    return smoothstep(.32,.40,hi)*smoothstep(.025,.09,lo)*(1.-smoothstep(.008,.025,E));
}

// The two radius-2 boxes, bilateral tap and despike can see six rows
// away. A clipped step can move up to four columns per three-row span.
// If it first appears in the outer span, require a flat intervening row.
vec2 clippedConfidence(int j,int s,int edgeRow,int flatRow,int x,int farY){
    float C=sRow[stride+j],L=sRow[edgeRow+j];
    bool farStep=abs(L-C)<.025;
    if(farStep){
        L=cameraTap(x,farY);
        flatRow=edgeRow;
    }
    if(abs(L-C)<=.32)return vec2(0.);
    float E=0.,previous=L;
    for(int k=0;k<=support;k++){
        int i=j+k*s;
        E=max(E,max(abs(sRow[stride+i]-C),abs(sRow[flatRow+i]-C)));
        float v=farStep?cameraTap(x+k*s,farY):sRow[edgeRow+i];
        E=max(E,k<4?min(abs(v-L),abs(v-C)):abs(v-C));
        E=max(E,sign(C-L)*(previous-v));
        previous=v;
    }
    float w=smoothstep(.32,.40,abs(L-C))*(1.-smoothstep(.008,.025,E));
    return vec2(w,float(s)*(C-L));
}

// Interpolate errors instead of depths. A missing tap contributes no
// evidence against a material that extends beyond the frame.
float farTap(int x,int y,float expected){
    if(x<0 || x>=uW)return 0.;
    return abs(cameraTap(x,y)-expected);
}
float farMaterialError(float x,int y,float expected){
    int ix=int(floor(x));
    return mix(farTap(ix,y,expected),farTap(ix+1,y,expected),fract(x));
}
// A receding straight edge keeps the material it just uncovered. If
// the three-row rim changes back, the extrapolation crossed a turn.
// Look across the relief diameter. From the three-row rim this is
// at most ceil(11*1.25) = 14 columns of straight travel.
float turnVeto(float rim,int y,int stepY,float travelX,float L,float R){
    if(travelX==0.)return 0.;
    float x=travelX<0.?rim:rim-1.;
    float expected=travelX<0.?R:L;
    float veto=0.;
    for(int d=6;d<=2*radius;d+=2){
        int row=y+stepY*d;
        if(row<0 || row>=uH)break;
        float err=farMaterialError(x,row,expected);
        // Keep the full veto through the fourth row of a diagonal V.
        // Decay quadratically so the bypass slows down as the moving
        // rim pulls farther from the guided depth at a fixed column.
        float t=1.-float(d-6)/12.;
        float weight=t*t;
        veto=max(veto,weight*smoothstep(.008,.025,err));
        if(veto>=weight)break;
    }
    return veto*min(1.,abs(travelX));
}

float cornerVeto(int cx,int y,int stepY,float deltaM,float rim,float L,float R){
    // The extrapolated three-row step can miss by more than two
    // columns at row ten. Let that row trigger a rim check, but give
    // it zero weight on its own so straight diagonals stay sharp.
    float veto=0.;
    bool checkTurn=false;
    for(int d=4;d<=10;d++){
        int row=y+stepY*d;
        if(row<0 || row>=uH)break;
        float p=float(cx)+deltaM*float(d)/3.;
        float err=max(farMaterialError(p-3.,row,L),farMaterialError(p+3.,row,R));
        float mismatch=smoothstep(.008,.025,err);
        checkTurn=checkTurn || mismatch>0.;
        // d-1 rows still support the step. Start feathering as soon as
        // the three-row stencil clears the corner and finish at row nine.
        float weight=1.-smoothstep(2.,9.,float(d-1));
        veto=max(veto,weight*mismatch);
        if(veto>=weight)break;
    }
    if(checkTurn && veto<1.)veto=max(veto,turnVeto(rim,y,stepY,deltaM,L,R));
    return veto;
}

// J > .32 and q > .72 on entry. A flat center-row step may be slanted.
// Check both materials beyond its possible travel at dy = 3, then reject
// corners using continuous occupancy instead of selecting a discrete slope.
float compactConfidence(int j,int cx,int y,float L,float R,float J,inout float conf){
    int i=stride+j;
    float E=min(abs(sRow[i]-L),abs(sRow[i]-R));
    for(int k=1;k<=support;k++){
        E=max(E,max(abs(sRow[i-k]-L),abs(sRow[i+k]-R)));
    }
    if(E>=.025)return 0.;

    int a=min(y,3),b=min(uH-1-y,3);
    float F=0.;
    for(int k=5;k<=6;k++){
        if(cx>=k){
            if(a>0)F=max(F,abs(sRow[j-k]-L));
            if(b>0)F=max(F,abs(sRow[2*stride+j-k]-L));
        }
        if(cx+k<uW){
            if(a>0)F=max(F,abs(sRow[j+k]-R));
            if(b>0)F=max(F,abs(sRow[2*stride+j+k]-R));
        }
    }

    // Integrate the same visible columns on all three rows. Replicated
    // border texels would count a single observation several times.
    int lo=max(-4,-cx),hi=min(4,uW-1-cx);
    vec3 M=vec3(0.);
    for(int k=lo;k<=hi;k++){
        vec3 v=vec3(sRow[j+k],sRow[i+k],sRow[2*stride+j+k]);
        M+=clamp((v-R)/(L-R),0.,1.);
    }
    float Mt=M.x,Mc=M.y,Mb=M.z;
    float bend=0.;
    if(a>0 && b>0){
        // Predict each side from the other. A straight crossing may
        // saturate one side, but a V turns back on both visible rows.
        float width=float(hi-lo+1);
        float top=Mc+(Mc-Mb)*float(a)/float(b);
        float bottom=Mc+(Mc-Mt)*float(b)/float(a);
        if(Mt==0.)top=max(top,0.);
        if(Mt==width)top=min(top,width);
        if(Mb==0.)bottom=max(bottom,0.);
        if(Mb==width)bottom=min(bottom,width);
        float curvature=min(abs(Mt-top)*float(b),abs(Mb-bottom)*float(a))/float(a+b);
        bend=smoothstep(.8,1.5,curvature);
    }
    if(F<.025 && bend<1.){
        // Two receding flanks (e.g. a radius-six arc) still veto fully.
        float top=cornerVeto(cx,y,-1,Mt-Mc,float(cx+lo)+Mt,L,R);
        float bottom=cornerVeto(cx,y,1,Mb-Mc,float(cx+lo)+Mb,L,R);
        float veto=min(1.,top+bottom);
        bend=max(bend,veto*(1.-smoothstep(.008,.025,F)));
    }

    float U=1.-smoothstep(.008,.025,E);
    conf*=1.-U*bend;
    return smoothstep(.32,.40,J)*(1.-smoothstep(.008,.025,max(E,F)))*(1.-bend);
}

float pointRemap(float v){
    float r=clamp(v,0.0,1.0);
    float c=r-0.5;
    r=clamp(r+uSCurveGain*c*(0.25-c*c),0.0,1.0);
    float d=0.5+0.5*((r>0.0)?pow(r,1.08):0.0);
    if(d>0.5) d=0.5+(d-0.5)*uDepthScale;
    return clamp(d,0.5-uHalfLimit,0.5+uHalfLimit);
}

// Each group of four has one writer. The shared halo already clamps the
// last group for narrow images, even when the two borders overlap.
void storePoints(int x,int y,int center,int dir,float d){
    vec4 points=vec4(d,pointRemap(sRow[center+dir]),
                      pointRemap(sRow[center+2*dir]),pointRemap(sRow[center+3*dir]));
    imageStore(uPointBorder,ivec2(x,y),points);
}

void main(){
    int lid=int(gl_LocalInvocationID.x);
    int baseX=int(gl_WorkGroupID.x)*64;
    int y=int(gl_GlobalInvocationID.y);
    if(y>=uH) return;
    if(lid==0)sHasStraight=0u;
    for(int t=lid;t<3*stride;t+=64){
        int row=t/stride,col=t-row*stride;
        int gy=clamp(y+(row-1)*3,0,uH-1);
        int gx=clamp(baseX+col-halo,0,uW-1);
        sRow[t]=cameraTap(gx,gy);
    }
    memoryBarrierShared();
    barrier();

    for(int c=lid;c<64+2*reach;c+=64){
        int cx=baseX+c-reach;
        int j=c+support;
        float conf=0.,valley=0.;
        vec2 edge=vec2(0.);
        if(cx>=0 && cx<uW){
            float L=sRow[stride+j-2],R=sRow[stride+j+2];
            float J=abs(L-R);
            if(J>.32){
                float q=abs(sRow[stride+j+1]-sRow[stride+j-1])/J;
                float T=plateauRange(j,-1)+plateauRange(j,1);
                // J-2*T already accounts for plateau variation. A second
                // T/J penalty discards real limb edges on sloping material.
                conf=smoothstep(.32,.40,J-2.*T)*smoothstep(.72,.80,q);
                if(q>.72)edge=vec2(compactConfidence(j,cx,y,L,R,J,conf),R-L);
            }
            valley=max(valleyConfidence(j,-1),valleyConfidence(j,1));
            if(uW>support && (cx==0 || cx==uW-1)){
                int s=cx==0?1:-1;
                vec2 top=clippedConfidence(j,s,0,2*stride,cx,max(0,y-6));
                vec2 bottom=clippedConfidence(j,s,2*stride,0,cx,min(uH-1,y+6));
                if(top.x>edge.x)edge=top;
                if(bottom.x>edge.x)edge=bottom;
            }
        }
        sStep[c]=edge;
        if(edge.x>0.)atomicOr(sHasStraight,1u);
        if(c>=travel && c<travel+64+2*radius)
            sConf[c-travel]=vec2(conf,max(edge.x,valley));
    }
    memoryBarrierShared();
    barrier();

    int x=baseX+lid;
    if(x>=uW) return;
    float a=0.;
    for(int k=-radius;k<=radius;++k){
        vec2 u=sConf[lid+radius+k]*(1.-smoothstep(vec2(5.,6.),vec2(8.),vec2(float(abs(k)))));
        a=max(a,max(u.x,u.y));
    }

    // A straight step intersects the 15x15 relief box exactly when a
    // corner facing the step reaches the other material. Check for a
    // continuous plateau all the way back to the current pixel.
    // Both step classifiers already checked the taps nearest the step.
    int center=stride+lid+halo;
    if(sHasStraight!=0u)for(int s=-1;s<=1;s+=2){
        int corner=x+s*radius;
        if(corner<0 || corner>=uW)continue;
        for(int k=radius;k<=reach && a<1.;++k){
            vec2 edge=sStep[lid+reach+s*k];
            if(edge.x<=a)continue;
            float same=sRow[center+s*(k-2)],other=same+float(s)*edge.y;
            float E=0.;
            for(int t=0;t<k-support;++t)
                E=max(E,abs(sRow[center+s*t]-same));
            float F=min(abs(cameraTap(corner,max(y-radius,0))-other),
                        abs(cameraTap(corner,min(y+radius,uH-1))-other));
            a=max(a,edge.x*(1.-smoothstep(.008,.025,max(E,F))));
        }
    }
    int i=y*uW+x;
    float v=sRow[center];
    float d=pointRemap(v),guided=guidedM[i];
    if(uWritePointBorder!=0){
        int right=uW-1-x;
        if(x<16 && x%4==0)storePoints(x/4,y,center,1,d);
        if(right<16 && right%4==0)storePoints(4+right/4,y,center,-1,d);
    }
    camOut[i]=finiteDepth(guided)?mix(guided,d,a):d;
}
)glsl","cameraDepth");

        // 8. Local width budget. See Disparity::reconstructRow.
        pSeed=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Mask { float mask[]; };
layout(std430,binding=1) buffer Marker { float marker[]; };
uniform int uW,uH;
uniform float uStep;
void main(){
    int y=int(gl_GlobalInvocationID.x);
    if(y>=uH) return;
    int lo=y*uW, hi=lo+uW-1;
    float z=mask[lo];
    marker[lo]=z;
    for(int i=lo+1;i<=hi;++i){
        z=min(mask[i],z+uStep);
        marker[i]=z;
    }
    for(int i=hi-1;i>=lo;--i){
        z=min(marker[i],z+uStep);
        marker[i]=z;
    }
}
)glsl","seed");

        // Preserve real vertical detail while limiting changes introduced
        // by the reconstruction itself. Reuse the two scalar scratch maps.
        pShape=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Mask { float mask[]; };
layout(std430,binding=1) buffer Layer { float layer[]; };
uniform int uW,uH;
uniform float uStep;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    if(x>=uW) return;
    int last=(uH-1)*uW+x;
    float z=layer[x],prev=mask[x];
    for(int i=x+uW;i<=last;i+=uW){
        float v=mask[i];
        z=min(layer[i],z+uStep+abs(v-prev));
        layer[i]=z;
        prev=v;
    }
    for(int i=last;i>=x;i-=uW){
        float v=mask[i];
        z=min(layer[i],z+uStep+abs(v-prev));
        layer[i]=z;
        prev=v;
    }
}
)glsl","shape");

        // Reconstruct *after* the vertical bound. In particular, neither
        // edge of a curved silhouette can independently change the width.
        pReconstruct=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Mask { float mask[]; };
layout(std430,binding=1) buffer Marker { float marker[]; };
layout(std430,binding=2) buffer Output { float dst[]; };
layout(std430,binding=3) writeonly buffer Layer { float layer[]; };
uniform int uW,uH;
void main(){
    int y=int(gl_GlobalInvocationID.x);
    if(y>=uH) return;
    int lo=y*uW, hi=lo+uW-1;
    float z=marker[lo];
    dst[lo]=z;
    for(int i=lo+1;i<=hi;++i){
        z=max(marker[i],min(z,mask[i]));
        dst[i]=z;
    }
    for(int i=hi;i>=lo;--i){
        z=max(dst[i],min(z,mask[i]));
        marker[i]=z;
        dst[i]=z;
        layer[i]=z;
    }
}
)glsl","reconstruct");

        // 9a. Lipschitz Horizontal (1 thread per row y)
        pLipH=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer UpperB { float upperB[]; };
layout(std430,binding=1) buffer SurfB { float surfB[]; };
uniform int uW,uH;
uniform float uDx;
void main(){
    int y=int(gl_GlobalInvocationID.x);
    if(y>=uH) return;
    int row=y*uW;
    float u=upperB[row];
    float s=surfB[row];
    for(int x=1;x<uW;x++){
        u=max(upperB[row+x],u-uDx);
        s=min(surfB[row+x],s+uDx);
        upperB[row+x]=u;
        surfB[row+x]=s;
    }
    u=upperB[row+uW-1];
    s=surfB[row+uW-1];
    for(int x=uW-2;x>=0;x--){
        u=max(upperB[row+x],u-uDx);
        s=min(surfB[row+x],s+uDx);
        upperB[row+x]=u;
        surfB[row+x]=s;
    }
}
)glsl","lipH");

        // 9b. Lipschitz Vertical + Combine -> bOut (copied GPU->GPU to GL_R16F via PBO)
        pLipV=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer UpperB { float upperB[]; };
layout(std430,binding=1) buffer SurfB { float surfB[]; };
uniform int uW,uH;
uniform float uDx,uDy;
// Same non-expansive blend as Disparity::combineEnvelopes.
float combineEnvelopes(float upper,float lower){
    const float knee=0.42;
    float gap=max(0.0,upper-lower);
    float t=min(gap,knee);
    return lower+(gap-t)+t*t*(0.5/knee);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    if(x>=uW) return;
    float u=upperB[x];
    float s=surfB[x];
    for(int y=1;y<uH;y++){
        int i=y*uW+x;
        u=max(upperB[i],u-uDy);
        s=min(surfB[i],s+uDy);
        upperB[i]=u;
        surfB[i]=s;
    }
    u=upperB[(uH-1)*uW+x];
    s=surfB[(uH-1)*uW+x];
    float room=uDx*float(min(x,uW-1-x));
    float val=clamp(combineEnvelopes(u,s),0.5-room,0.5+room);
    surfB[(uH-1)*uW+x]=val;
    for(int y=uH-2;y>=0;y--){
        int i=y*uW+x;
        u=max(upperB[i],u-uDy);
        s=min(surfB[i],s+uDy);
        upperB[i]=u;
        val=clamp(combineEnvelopes(u,s),0.5-room,0.5+room);
        surfB[i]=val;
    }
}
)glsl","lipV");

        const char* lipVStoreSrc=R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer UpperB { float upperB[]; };
layout(std430,binding=1) buffer SurfB { float surfB[]; };
#ifdef STORE_IMG
layout(rgba16f,binding=0) writeonly uniform highp image2D uOutImg;
#endif
uniform int uW,uH;
uniform float uDx,uDy;
float combineEnvelopes(float upper,float lower){
    const float knee=0.42;
    float gap=max(0.0,upper-lower);
    float t=min(gap,knee);
    return lower+(gap-t)+t*t*(0.5/knee);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    if(x>=uW) return;
    float u=upperB[x];
    float s=surfB[x];
    for(int y=1;y<uH;y++){
        int i=y*uW+x;
        u=max(upperB[i],u-uDy);
        s=min(surfB[i],s+uDy);
        upperB[i]=u;
        surfB[i]=s;
    }
    u=upperB[(uH-1)*uW+x];
    s=surfB[(uH-1)*uW+x];
    float room=uDx*float(min(x,uW-1-x));
    float val=clamp(combineEnvelopes(u,s),0.5-room,0.5+room);
    surfB[(uH-1)*uW+x]=val;
#ifdef STORE_IMG
    imageStore(uOutImg,ivec2(x,uH-1),vec4(val,0.0,0.0,1.0));
#endif
    for(int y=uH-2;y>=0;y--){
        int i=y*uW+x;
        u=max(upperB[i],u-uDy);
        s=min(surfB[i],s+uDy);
        upperB[i]=u;
        val=clamp(combineEnvelopes(u,s),0.5-room,0.5+room);
        surfB[i]=val;
#ifdef STORE_IMG
        imageStore(uOutImg,ivec2(x,y),vec4(val,0.0,0.0,1.0));
#endif
    }
}
)glsl";
        pLipVImg=compileCompute(lipVStoreSrc,"lipVImg","#version 310 es\n#define STORE_IMG 1\n");

        // Optical-flow depth propagation for decoupled cadence: soft multi-hypothesis
        // reverse-flow warp with FB + photometric confidence and local background
        // disocclusion recovery, snaps to current RGB edges, and leaves temporal
        // history untouched.
        pDepthPropagate=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) writeonly buffer OutUpper { float upperB[]; };
layout(std430,binding=1) writeonly buffer OutSurf { float surfB[]; };
uniform sampler2D uPrevDepth;
uniform sampler2D uCurGuide;
uniform sampler2D uPrevGuide;
uniform highp sampler2D uFwd;
uniform highp sampler2D uRev;
uniform int uW, uH;
uniform float uHalfLimit;

float fastExpNeg(float x){
    return 1.0/(1.0+x+0.5*x*x+0.166667*x*x*x);
}
float rgbDist2(vec3 a, vec3 b){
    vec3 d=a-b;
    return dot(d,d);
}
float samplePrevDepth(vec2 pUv){
    float d=textureLod(uPrevDepth,clamp(pUv,vec2(0.0),vec2(1.0)),0.0).r;
    if(isnan(d)||isinf(d)) d=0.5;
    return d;
}
void accumCand(vec2 pUv,float w,inout float wSum,inout float dSum,inout vec2 uvSum){
    if(!(w>0.0)) return;
    float d=samplePrevDepth(pUv);
    vec2 q=clamp(pUv,vec2(0.0),vec2(1.0));
    wSum+=w;
    dSum+=w*d;
    uvSum+=w*q;
}
vec2 neighborFlowCand(vec2 fUv,vec2 uv,vec2 refSize,vec3 cCur,out vec2 pUvC){
    vec2 r=textureLod(uRev,clamp(fUv,vec2(0.0),vec2(1.0)),0.0).rg;
    bool rOk=!any(isnan(r))&&!any(isinf(r))&&dot(r,r)<=16384.0;
    if(!rOk) r=vec2(0.0);
    vec2 pUv=uv+r/refSize;
    pUvC=clamp(pUv,vec2(0.0),vec2(1.0));
    bool inB=all(greaterThanEqual(pUv,vec2(0.0)))&&all(lessThanEqual(pUv,vec2(1.0)));
    vec2 f=textureLod(uFwd,pUvC,0.0).rg;
    bool fOk=!any(isnan(f))&&!any(isinf(f))&&dot(f,f)<=16384.0;
    float err=length(r+f);
    float mag=length(r)+length(f);
    float fb=(inB&&rOk&&fOk)?clamp(1.0-err/(2.5+0.08*mag),0.0,1.0):0.0;
    float eSq=rgbDist2(cCur,textureLod(uPrevGuide,pUvC,0.0).rgb);
    float w=(inB&&rOk)?fastExpNeg(eSq*140.0)*(0.20+0.80*fb):0.0;
    return vec2(eSq,w);
}
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec2 size=vec2(float(uW),float(uH));
    vec2 uv=(vec2(float(x),float(y))+0.5)/size;
    float minD=0.5-uHalfLimit, maxD=0.5+uHalfLimit;

    vec2 rev=textureLod(uRev,uv,0.0).rg;
    bool revOk=!any(isnan(rev))&&!any(isinf(rev))&&dot(rev,rev)<=16384.0;
    if(!revOk) rev=vec2(0.0);
    vec2 flowSize=vec2(textureSize(uRev,0));
    vec2 refSize=max(flowSize*8.0,vec2(1.0));
    vec2 prevUv=uv+rev/refSize;
    bool inBounds=all(greaterThanEqual(prevUv,vec2(0.0)))&&all(lessThanEqual(prevUv,vec2(1.0)));
    vec2 prevUvC=clamp(prevUv,vec2(0.0),vec2(1.0));

    vec2 fwd=textureLod(uFwd,prevUvC,0.0).rg;
    bool fwdOk=!any(isnan(fwd))&&!any(isinf(fwd))&&dot(fwd,fwd)<=16384.0;
    float err=length(rev+fwd);
    float mag=length(rev)+length(fwd);
    float fbConf=(inBounds&&revOk&&fwdOk)?clamp(1.0-err/(2.5+0.08*mag),0.0,1.0):0.0;

    vec3 cCur=texelFetch(uCurGuide,ivec2(x,y),0).rgb;
    vec3 cPrevW=textureLod(uPrevGuide,prevUvC,0.0).rgb;
    vec3 cPrev0=texelFetch(uPrevGuide,ivec2(x,y),0).rgb;
    float eW=length(cCur-cPrevW);
    float eWSq=rgbDist2(cCur,cPrevW);
    float e0Sq=rgbDist2(cCur,cPrev0);
    float photoConf=clamp(1.0-eW/0.22,0.0,1.0);
    float primaryTrust=fbConf*photoConf;
    float dW=samplePrevDepth(prevUvC);
    float d0=samplePrevDepth(uv);

    float dRec=dW;
    vec2 uvRec=prevUvC;
    if(primaryTrust<0.85){
        float wSum=0.0, dSum=0.0;
        vec2 uvSum=vec2(0.0);
        float minErrSq=e0Sq;
        float w0=fastExpNeg(e0Sq*140.0)*0.45;
        accumCand(uv,w0,wSum,dSum,uvSum);
        if(inBounds&&revOk){
            float wP=fastExpNeg(eWSq*140.0)*(0.35+0.65*fbConf);
            accumCand(prevUvC,wP,wSum,dSum,uvSum);
            minErrSq=min(minErrSq,eWSq);
        }
        vec2 invFlow=1.0/flowSize;
        vec2 qUv; vec2 nw;
        nw=neighborFlowCand(uv+vec2(invFlow.x,0.0),uv,refSize,cCur,qUv);
        minErrSq=min(minErrSq,nw.x); accumCand(qUv,nw.y,wSum,dSum,uvSum);
        nw=neighborFlowCand(uv-vec2(invFlow.x,0.0),uv,refSize,cCur,qUv);
        minErrSq=min(minErrSq,nw.x); accumCand(qUv,nw.y,wSum,dSum,uvSum);
        nw=neighborFlowCand(uv+vec2(0.0,invFlow.y),uv,refSize,cCur,qUv);
        minErrSq=min(minErrSq,nw.x); accumCand(qUv,nw.y,wSum,dSum,uvSum);
        nw=neighborFlowCand(uv-vec2(0.0,invFlow.y),uv,refSize,cCur,qUv);
        minErrSq=min(minErrSq,nw.x); accumCand(qUv,nw.y,wSum,dSum,uvSum);

        float disoccW=smoothstep(0.045,0.11,sqrt(minErrSq));
        if(disoccW>0.01){
            const ivec2 offs[6]=ivec2[6](ivec2(-5,0),ivec2(5,0),ivec2(-9,0),ivec2(9,0),ivec2(0,-4),ivec2(0,4));
            for(int k=0;k<6;k++){
                ivec2 qp=clamp(ivec2(x,y)+offs[k],ivec2(0),ivec2(uW-1,uH-1));
                vec2 nUv=(vec2(qp)+0.5)/size;
                vec3 cq=texelFetch(uPrevGuide,qp,0).rgb;
                float eqSq=rgbDist2(cCur,cq);
                float dq=samplePrevDepth(nUv);
                float bgPref=clamp(1.0-(dq-d0)*1.8,0.35,1.25);
                float wq=disoccW*fastExpNeg(eqSq*120.0)*bgPref*0.9;
                wSum+=wq;
                dSum+=wq*dq;
                uvSum+=wq*nUv;
            }
        }
        if(wSum>1e-5){
            dRec=dSum/wSum;
            uvRec=uvSum/wSum;
        }
    }

    float dBase=mix(dRec,dW,primaryTrust);
    vec2 sampleUv=mix(uvRec,prevUvC,primaryTrust);
    vec2 dxStep=vec2(1.0/size.x,0.0), dyStep=vec2(0.0,1.0/size.y);
    float dL=samplePrevDepth(sampleUv-dxStep);
    float dR=samplePrevDepth(sampleUv+dxStep);
    float dU=samplePrevDepth(sampleUv-dyStep);
    float dD=samplePrevDepth(sampleUv+dyStep);
    float wL=fastExpNeg(rgbDist2(cCur,texelFetch(uCurGuide,ivec2(max(x-1,0),y),0).rgb)*28.0)*0.45;
    float wR=fastExpNeg(rgbDist2(cCur,texelFetch(uCurGuide,ivec2(min(uW-1,x+1),y),0).rgb)*28.0)*0.45;
    float wU=fastExpNeg(rgbDist2(cCur,texelFetch(uCurGuide,ivec2(x,max(y-1,0)),0).rgb)*28.0)*0.45;
    float wD=fastExpNeg(rgbDist2(cCur,texelFetch(uCurGuide,ivec2(x,min(uH-1,y+1)),0).rgb)*28.0)*0.45;
    float dOut=(dBase+wL*dL+wR*dR+wU*dU+wD*dD)/(1.0+wL+wR+wU+wD);
    if(isnan(dOut)||isinf(dOut)) dOut=0.5;
    dOut=clamp(dOut,minD,maxD);
    upperB[i]=dOut;
    surfB[i]=dOut;
}
)glsl","depthPropagate");

        pSurfaceHistory=compileCompute(pilivr::kSurfaceHistory,"surfaceHistory");
        pCameraHistory=compileCompute(pilivr::kSurfaceHistory,"cameraHistory",
                                     "#version 310 es\n#define CAMERA_MATERIAL_ONLY 1\n");

#ifdef PILI_HYBRID_518
        pContinuousHistory=compileCompute(pilivr::kSurfaceHistory,"continuousHistory",
                "#version 310 es\n#define CAMERA_MATERIAL_ONLY 1\n#define CONTINUOUS_MATERIAL 1\n");
#endif

        // 9c. Adaptive bilateral narrow-foreground protection (single-pass shared-tile 1D)
        pNarrowProtect=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) readonly buffer BaseB { float baseB[]; };
layout(std430,binding=2) writeonly buffer ProtB { float protB[]; };
layout(std430,binding=3) writeonly buffer Edges { vec4 edges[]; };
layout(std430,binding=4) readonly buffer Camera { vec4 camera[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
uniform ivec4 uRadii;
uniform int uHasGuide;
uniform float uNarrowGain;
// A positive slope requests an unprojected surface for the view synthesis pass.
uniform float uBorderSlope;
shared float sRem[146];
shared float sTip[146];
shared vec3 sRgb[146];
float smoothGate(float e0,float e1,float x){
    float t=clamp((x-e0)/(e1-e0),0.0,1.0);
    return t*t*(3.0-2.0*t);
}
void main(){
    int y=int(gl_GlobalInvocationID.y);
    if(y>=uH) return;
    int rMax=uRadii.w;
    int baseX=int(gl_WorkGroupID.x)*64;
    int lx=int(gl_LocalInvocationID.x);
    int row=y*uW;
    // Up to 40 search texels and one coverage neighbour per side.
    int pad=rMax+1;
    int tileN=64+2*pad;
    for(int idx=lx;idx<tileN;idx+=64){
        int gx=clamp(baseX+idx-pad,0,uW-1);
        sRem[idx]=remB[row+gx];
        if(uBorderSlope>0.0){
            // The inverse projection uses three rows and bilinear
            // interpolation then takes the next row. Only a connected
            // ridge needs this extra footprint at the tip.
            float base=camera[row+gx].x,tip=base;
            for(int dy=-2;dy<=2;dy++){
                if(dy==0 || y+dy<0 || y+dy>=uH)continue;
                vec4 tap=camera[row+dy*uW+gx];
                float cover=unpackHalf2x16(floatBitsToUint(tap.w)).x;
                tip=max(tip,mix(base,tap.x,cover));
            }
            sTip[idx]=tip;
        }
        if(uHasGuide!=0) sRgb[idx]=texelFetch(uGuide,ivec2(gx,y),0).rgb;
    }
    memoryBarrierShared();
    barrier();
    int x=baseX+lx;
    if(x>=uW) return;
    int cx=lx+pad;
    int i=row+x;
    if(uBorderSlope>0.0){
        float physical=clamp(camera[i].x,0.0,1.0);
        float presentationDepth=max(camera[i].x,sTip[cx]);
        float room=uBorderSlope*float(min(x,uW-1-x));
        float present=min(presentationDepth,0.5+room);
        edges[i]=vec4(0.0,present,physical,2.0);
    }
    float d=sRem[cx];
    float minL=d, minR=d;
    int posL=cx, posR=cx;
    float wAcc=0.0;
    vec3 cCur=(uHasGuide!=0)?sRgb[cx]:vec3(0.0);
    for(int k=1;k<=rMax;k++){
        float vL=sRem[cx-k];
        if(vL<minL){ minL=vL; posL=cx-k; }
        float vR=sRem[cx+k];
        if(vR<minR){ minR=vR; posR=cx+k; }
        if(k==uRadii.x||k==uRadii.y||k==uRadii.z||k==uRadii.w){
            float dropL=max(0.0,d-minL);
            float dropR=max(0.0,d-minR);
            float biDrop=min(dropL,dropR);
            float sym=biDrop/max(max(dropL,dropR),1e-4);
            float w=smoothGate(0.055,0.13,biDrop)*smoothGate(0.40,0.80,sym);
            if(uHasGuide!=0){
                vec3 bgL=0.25*sRgb[posL-1]+0.50*sRgb[posL]+0.25*sRgb[posL+1];
                vec3 bgR=0.25*sRgb[posR-1]+0.50*sRgb[posR]+0.25*sRgb[posR+1];
                vec3 dL=cCur-bgL;
                vec3 dR=cCur-bgR;
                w*=smoothGate(0.018,0.085,min(dot(dL,dL),dot(dR,dR)));
            }
            wAcc=max(wAcc,w);
        }
    }
    float dl=sRem[cx-1];
    float dr=sRem[cx+1];
    float localSlope=max(abs(d-dl),abs(dr-d));
    float rampW=1.0-smoothGate(0.025,0.075,localSlope);
    float skirtW=smoothGate(-0.045,-0.008,d-max(dl,dr));
    float alpha=wAcc*rampW*skirtW;
    float sb=baseB[i];
    protB[i]=sb+uNarrowGain*alpha*max(0.0,d-sb);
}
)glsl","narrowProtect");

        // 9e. Horizontal Lipschitz Upper on narrow-foreground protected target
        pLipProtH=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer ProtB { float protB[]; };
uniform int uW,uH;
uniform float uDx;
void main(){
    int y=int(gl_GlobalInvocationID.x);
    if(y>=uH) return;
    int row=y*uW;
    float u=protB[row];
    for(int x=1;x<uW;x++){
        u=max(protB[row+x],u-uDx);
        protB[row+x]=u;
    }
    u=protB[row+uW-1];
    for(int x=uW-2;x>=0;x--){
        u=max(protB[row+x],u-uDx);
        protB[row+x]=u;
    }
}
)glsl","lipProtH");

        // 9f. Vertical Lipschitz Upper + merge max(s_base, u_prot) -> bOut (+ optional RGBA16F imageStore)
        const char* lipProtVSrc=R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer ProtB { float protB[]; };
layout(std430,binding=1) buffer SurfB { float surfB[]; };
#ifdef STORE_IMG
layout(std430,binding=2) readonly buffer Edges { vec4 edges[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uOutImg;
#endif
uniform int uW,uH;
uniform float uDx,uDy;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    if(x>=uW) return;
    float u=protB[x];
    for(int y=1;y<uH;y++){
        int i=y*uW+x;
        u=max(protB[i],u-uDy);
        protB[i]=u;
    }
    int last=(uH-1)*uW+x;
    u=protB[last];
    float room=uDx*float(min(x,uW-1-x));
    surfB[last]=clamp(max(surfB[last],u),0.5-room,0.5+room);
#ifdef STORE_IMG
    imageStore(uOutImg,ivec2(x,uH-1),vec4(surfB[last],edges[last].gba));
#endif
    for(int y=uH-2;y>=0;y--){
        int i=y*uW+x;
        u=max(protB[i],u-uDy);
        protB[i]=u;
        float val=clamp(max(surfB[i],u),0.5-room,0.5+room);
        surfB[i]=val;
#ifdef STORE_IMG
        imageStore(uOutImg,ivec2(x,y),vec4(val,edges[i].gba));
#endif
    }
}
)glsl";
        pLipProtV=compileCompute(lipProtVSrc,"lipProtV");
        pLipProtVImg=compileCompute(lipProtVSrc,"lipProtVImg","#version 310 es\n#define STORE_IMG 1\n");
        hasImgStore=(pLipProtVImg!=0);

        // 0. Temporal anti-flicker & zero-ghosting compute pass (Stage 3-4 on GPU)
        pTemporal=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InRaw { float rawD[]; };
layout(std430,binding=1) readonly buffer InPrev { vec4 prevState[]; };
layout(std430,binding=2) writeonly buffer OutCur { vec4 curState[]; };
layout(std430,binding=3) buffer PersistBuf { float persistBuf[]; };
layout(std430,binding=4) writeonly buffer OutStab { float stabD[]; };
uniform sampler2D uGuide;
uniform int uW, uH, uReset;
#ifdef DA2_FLOW
uniform highp sampler2D uFwd, uRev;
uniform int uFlow;

// QCOM stores ref -> target vectors in luma pixels (8x8 blocks).
// Only use correspondence that improves photometric agreement. History
// is immutable during this dispatch. Never sample the in-place persistBuf
// across pixels, since other invocations may already have updated it.
float photoError(vec3 a, vec3 b, float exposure, float chroma){
    vec3 diff=abs(a-b-vec3(exposure,0.,0.));
    return max(diff.x,chroma*max(diff.y,diff.z));
}
bool reproject(ivec2 xy, vec3 guide, float aligned, float exposure, float chroma, inout vec4 hist){
    vec2 size=vec2(uW,uH);
    vec2 uv=(vec2(xy)+0.5)/size;
    vec2 refSize=vec2(textureSize(uRev,0))*8.;
    vec2 back=textureLod(uRev,uv,0.).rg;
    vec2 delta=back*size/refSize;
    if(!(dot(delta,delta)>=0.36 && dot(back,back)<4096.)) return false;
    vec2 p=vec2(xy)+delta;
    if(any(lessThan(p,vec2(0.))) || any(greaterThan(p,size-1.))) return false;
    vec2 err=back+textureLod(uFwd,(p+0.5)/size,0.).rg;
    if(!(dot(err,err)<4.0)) return false;
    ivec2 a=ivec2(floor(p)), b=min(a+1,ivec2(uW-1,uH-1));
    vec2 t=fract(p);
    vec4 top=mix(prevState[a.y*uW+a.x],prevState[a.y*uW+b.x],t.x);
    vec4 bot=mix(prevState[b.y*uW+a.x],prevState[b.y*uW+b.x],t.x);
    vec4 prev=mix(top,bot,t.y);
    // Reject depth discontinuities, changed captions, and weak matches.
    float cost=photoError(guide,prev.yzw,exposure,chroma);
    if(!(abs(aligned-prev.x)<=0.065 && cost<=0.045 &&
         cost+0.012<photoError(guide,hist.yzw,exposure,chroma))) return false;
    hist=prev;
    return true;
}
#endif
// uAffine:  (affineScale, affineShift, expShift, panScale)
// uPhoto:   (lumaStaticTol, invLumaRange, chromaWeight, invDarkRef)
// uStiff:   (baseKeep, flatKeep, deadband, flatDeadband)
// uDisocc:  (disoccDepthDrop, disoccEdgeGrad, disoccKeepScale, invFlatRef)
// uPersist: (persistGain, persistDecay, persistRelease, staticMaxStep)
uniform vec4 uAffine, uPhoto, uStiff, uDisocc, uPersist;
uniform float uPersistMinMag;
// uEdgeRel: (edgeReleaseMax, edgeReleaseDepthGrad, edgeReleaseColorGrad, edgeReleaseMinDelta)
// uEdgePhoto: (lumaStaticTol, lumaMotionTol)
uniform vec4 uEdgeRel;
uniform vec2 uEdgePhoto;
float edgeSmoothstep(float e0,float e1,float x){
    float t=clamp((x-e0)/max(1e-6,e1-e0),0.0,1.0);
    return t*t*(3.0-2.0*t);
}

void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;

    vec3 rgb=texelFetch(uGuide,ivec2(x,y),0).rgb;
    float cy=dot(rgb,vec3(0.2126,0.7152,0.0722));
    float cb=rgb.b-cy;
    float cr=rgb.r-cy;
    float rawVal=rawD[i];
    float dRaw=(isnan(rawVal)||isinf(rawVal))?0.5:clamp(rawVal,0.0,1.0);

    if(uReset!=0){
        curState[i]=vec4(dRaw,cy,cb,cr);
        persistBuf[i]=0.0;
        stabD[i]=dRaw;
        return;
    }

    vec4 ps=prevState[i];
    if(any(isnan(ps))||any(isinf(ps))) ps=vec4(dRaw,cy,cb,cr);
    float dPrevUnwarped=ps.x;
#ifdef DA2_FLOW
    bool warped=false;
    if(uFlow!=0) warped=reproject(ivec2(x,y),vec3(cy,cb,cr),
        clamp(uAffine.x*dRaw+uAffine.y,0.,1.),uAffine.z,uPhoto.z,ps);
#endif
    float dPrev=ps.x;
    float py=ps.y;
    float pcb=ps.z;
    float pcr=ps.w;

    float ady=abs((cy-py)-uAffine.z);
    float dc=max(abs(cb-pcb),abs(cr-pcr));
    float photoDiff=max(ady,uPhoto.z*dc);

    float tMot=clamp((photoDiff-uPhoto.x)*uPhoto.y,0.0,1.0);
    float photoConf=1.0-tMot*tMot*(3.0-2.0*tMot);

    // Local luminance gradient for weak-texture detection
    vec3 rgbL=texelFetch(uGuide,ivec2(max(x-1,0),y),0).rgb;
    vec3 rgbU=texelFetch(uGuide,ivec2(x,max(y-1,0)),0).rgb;
    float yL=dot(rgbL,vec3(0.2126,0.7152,0.0722));
    float yU=dot(rgbU,vec3(0.2126,0.7152,0.0722));
    float grad=max(abs(cy-yL),abs(cy-yU));

    float darkW=clamp(1.0-cy*uPhoto.w,0.0,1.0);
    float flatW=clamp(1.0-grad*uDisocc.w,0.0,1.0);
    float fragile=max(flatW,darkW*0.85);

    float dAligned=clamp(uAffine.x*dRaw+uAffine.y,0.0,1.0);
    float delta=dAligned-dPrev;
    float absDelta=abs(delta);

    // Asymmetric disocclusion release on retreating foreground silhouettes
    bool isDisocc=false;
    if(delta < -uDisocc.x){
        int xL=max(x-1,0), xR=min(x+1,uW-1);
        int yU2=max(y-1,0), yD2=min(y+1,uH-1);
        float pGrad=max(
            max(abs(dPrevUnwarped-prevState[y*uW+xL].x), abs(dPrevUnwarped-prevState[y*uW+xR].x)),
            max(abs(dPrevUnwarped-prevState[yU2*uW+x].x), abs(dPrevUnwarped-prevState[yD2*uW+x].x)));
        if(photoDiff > uPhoto.x*0.55 || pGrad > uDisocc.y){
            isDisocc=true;
        }
    }

    float pState=persistBuf[i];
    if(isnan(pState)||isinf(pState)) pState=0.0;
    pState=clamp(pState,-1.0,1.0);
#ifdef DA2_FLOW
    if(warped) pState=0.;
#endif
    if(isDisocc){
        pState=-1.0;
    }else if(absDelta > uPersistMinMag){
        float dir=(delta>0.0)?1.0:-1.0;
        if(dir*pState >= 0.0){
            pState=clamp(pState+dir*uPersist.x,-1.0,1.0);
        }else{
            pState*=(1.0-uPersist.y);
        }
    }else{
        pState*=(1.0-uPersist.y*0.5);
    }
    float persistMag=abs(pState);

    float panScale=uAffine.w;
    float db=isDisocc ? 0.0 : (uStiff.z+fragile*(uStiff.w-uStiff.z))*photoConf*panScale;
    float effDelta=delta;
    if(db > 1e-6 && absDelta < db){
        float u=absDelta/db;
        effDelta=delta*(u*u);
    }

    if(!isDisocc && photoConf > 0.85 && panScale > 0.85 && persistMag < 0.70 && uPersist.w > 0.0){
        float maxS=uPersist.w*(1.0+0.5*persistMag);
        effDelta=clamp(effDelta,-maxS,maxS);
    }

    float targetKeep=uStiff.x+fragile*(uStiff.y-uStiff.x);
    float releaseFactor=1.0-uPersist.z*persistMag*persistMag;
    float keep=clamp(targetKeep*photoConf*releaseFactor*panScale,0.0,0.97);
    if(isDisocc) keep*=uDisocc.z;

    float outD=clamp(dPrev+(1.0-keep)*effDelta,0.0,1.0);

    int xL=max(x-1,0), xR=min(x+1,uW-1);
    int yUp=max(y-1,0), yDn=min(y+1,uH-1);
    int nbL=y*uW+xL, nbR=y*uW+xR, nbU=yUp*uW+x, nbD=yDn*uW+x;
    float rL=rawD[nbL], rR=rawD[nbR], rU=rawD[nbU], rD=rawD[nbD];
    rL=(isnan(rL)||isinf(rL))?0.5:clamp(rL,0.0,1.0);
    rR=(isnan(rR)||isinf(rR))?0.5:clamp(rR,0.0,1.0);
    rU=(isnan(rU)||isinf(rU))?0.5:clamp(rU,0.0,1.0);
    rD=(isnan(rD)||isinf(rD))?0.5:clamp(rD,0.0,1.0);
    float curDepthGrad=uAffine.x*max(max(abs(dRaw-rL),abs(dRaw-rR)),max(abs(dRaw-rU),abs(dRaw-rD)));
    float prevDepthGrad=max(
        max(abs(dPrevUnwarped-prevState[nbL].x),abs(dPrevUnwarped-prevState[nbR].x)),
        max(abs(dPrevUnwarped-prevState[nbU].x),abs(dPrevUnwarped-prevState[nbD].x)));
    int xL2=max(x-2,0), xR2=min(x+2,uW-1);
    float rL2=rawD[y*uW+xL2]; rL2=(isnan(rL2)||isinf(rL2))?0.5:clamp(rL2,0.0,1.0);
    float rR2=rawD[y*uW+xR2]; rR2=(isnan(rR2)||isinf(rR2))?0.5:clamp(rR2,0.0,1.0);
    float curDepthGrad2=uAffine.x*max(abs(dRaw-rL2),abs(dRaw-rR2));
    float prevDepthGrad2=max(abs(dPrevUnwarped-prevState[y*uW+xL2].x),abs(dPrevUnwarped-prevState[y*uW+xR2].x));
    float edgeGrad=max(max(curDepthGrad,prevDepthGrad),max(curDepthGrad2,prevDepthGrad2));

    vec3 rgbL2=texelFetch(uGuide,ivec2(xL,y),0).rgb;
    vec3 rgbR2=texelFetch(uGuide,ivec2(xR,y),0).rgb;
    vec3 rgbU2=texelFetch(uGuide,ivec2(x,yUp),0).rgb;
    vec3 rgbD2=texelFetch(uGuide,ivec2(x,yDn),0).rgb;
    float yL2=dot(rgbL2,vec3(0.2126,0.7152,0.0722));
    float yR2=dot(rgbR2,vec3(0.2126,0.7152,0.0722));
    float yU2=dot(rgbU2,vec3(0.2126,0.7152,0.0722));
    float yD2=dot(rgbD2,vec3(0.2126,0.7152,0.0722));
    float cbL=rgbL2.b-yL2, cbR=rgbR2.b-yR2, cbU=rgbU2.b-yU2, cbD=rgbD2.b-yD2;
    float crL=rgbL2.r-yL2, crR=rgbR2.r-yR2, crU=rgbU2.r-yU2, crD=rgbD2.r-yD2;
    float lumaGrad=max(max(abs(cy-yL2),abs(cy-yR2)),max(abs(cy-yU2),abs(cy-yD2)));
    float cbGrad=max(max(abs(cb-cbL),abs(cb-cbR)),max(abs(cb-cbU),abs(cb-cbD)));
    float crGrad=max(max(abs(cr-crL),abs(cr-crR)),max(abs(cr-crU),abs(cr-crD)));
    float colorGrad=lumaGrad+uPhoto.z*max(cbGrad,crGrad);

    float depthEdgeConf=edgeSmoothstep(uEdgeRel.y,uEdgeRel.y*2.8,edgeGrad);
    float colorEdgeConf=edgeSmoothstep(uEdgeRel.z,uEdgeRel.z*3.0,colorGrad);
    float deltaConf=edgeSmoothstep(uEdgeRel.w,uEdgeRel.w*3.5,absDelta);
    float persistConf=edgeSmoothstep(0.16,0.50,persistMag);
    float photoMove=edgeSmoothstep(uEdgePhoto.x*0.90,uEdgePhoto.x*2.20,photoDiff);
    float edgePhoto=edgeSmoothstep(uEdgePhoto.x*0.80,uEdgePhoto.x*2.00,photoDiff);
    float moveEvidence=max(
        photoMove*deltaConf,
        colorEdgeConf*edgePhoto*edgeSmoothstep(uEdgeRel.w*1.5,uEdgeRel.w*4.2,absDelta));
    float edgeShiftMove=edgeSmoothstep(0.028,0.075,absDelta)*persistConf*edgeSmoothstep(uEdgePhoto.x*0.55,uEdgePhoto.x*1.50,photoDiff);
    moveEvidence=max(moveEvidence,edgeShiftMove);
    float edgeRelease=clamp(depthEdgeConf*moveEvidence*uEdgeRel.x,0.0,1.0);

    outD=clamp(outD+edgeRelease*(dAligned-outD),0.0,1.0);
    persistBuf[i]=pState*(1.0-edgeRelease);
    curState[i]=vec4(outD,cy,cb,cr);
    stabD[i]=outD;
}
)glsl","temporal");

        ok = pTemporal && pDespike && pGuidedInitH4 && pGuidedV4AB && pBoxR2AB
          && pChromaDistBlend && pChromaBilat && pBox7Relief && pCameraDepth
          && pSeed && pReconstruct && pShape && pSurfaceHistory && pLipH && pLipV && pNarrowProtect && pLipProtH && pLipProtV
          && pDepthPropagate;
        if(ok){
            auto cacheLoc=[](GLuint p,const char* e1=nullptr,const char* e2=nullptr,const char* e3=nullptr,const char* e4=nullptr){
                ProgLoc l;
                l.uW=glGetUniformLocation(p,"uW");
                l.uH=glGetUniformLocation(p,"uH");
                l.uGuide=glGetUniformLocation(p,"uGuide");
                if(e1) l.uExtra1=glGetUniformLocation(p,e1);
                if(e2) l.uExtra2=glGetUniformLocation(p,e2);
                if(e3) l.uExtra3=glGetUniformLocation(p,e3);
                if(e4) l.uExtra4=glGetUniformLocation(p,e4);
                return l;
            };
            lDespike=cacheLoc(pDespike);
            lGuidedInitH4=cacheLoc(pGuidedInitH4);
            lGuidedV4AB=cacheLoc(pGuidedV4AB);
            lBoxR2AB=cacheLoc(pBoxR2AB);
            lChromaDistBlend=cacheLoc(pChromaDistBlend,nullptr,nullptr,nullptr,"uChromaTrustScale");
            lChromaBilat=cacheLoc(pChromaBilat);
            lBox7Relief=cacheLoc(pBox7Relief,"uHalfLimit","uDepthScale","uReliefGain","uSCurveGain");
            lCameraDepth=cacheLoc(pCameraDepth,"uHalfLimit","uDepthScale","uSCurveGain","uWritePointBorder");
            lSeed=cacheLoc(pSeed,"uStep");
            lReconstruct=cacheLoc(pReconstruct);
            lShape=cacheLoc(pShape,"uStep");
            lLipH=cacheLoc(pLipH,"uDx");
            lLipV=cacheLoc(pLipV,"uDx","uDy");
            lNarrowProtect=cacheLoc(pNarrowProtect,"uRadii","uHasGuide","uNarrowGain","uBorderSlope");
            lLipProtH=cacheLoc(pLipProtH,"uDx");
            lLipProtV=cacheLoc(pLipProtV,"uDx","uDy");
            if(pLipProtVImg) lLipProtVImg=cacheLoc(pLipProtVImg,"uDx","uDy");
            if(pLipVImg) lLipVImg=cacheLoc(pLipVImg,"uDx","uDy");
            if(pDepthPropagate){
                lProp.uW=glGetUniformLocation(pDepthPropagate,"uW");
                lProp.uH=glGetUniformLocation(pDepthPropagate,"uH");
                lProp.uHalfLimit=glGetUniformLocation(pDepthPropagate,"uHalfLimit");
                lProp.uPrevDepth=glGetUniformLocation(pDepthPropagate,"uPrevDepth");
                lProp.uCurGuide=glGetUniformLocation(pDepthPropagate,"uCurGuide");
                lProp.uPrevGuide=glGetUniformLocation(pDepthPropagate,"uPrevGuide");
                lProp.uFwd=glGetUniformLocation(pDepthPropagate,"uFwd");
                lProp.uRev=glGetUniformLocation(pDepthPropagate,"uRev");
            }

            lTemp.uW=glGetUniformLocation(pTemporal,"uW");
            lTemp.uH=glGetUniformLocation(pTemporal,"uH");
            lTemp.uGuide=glGetUniformLocation(pTemporal,"uGuide");
#ifdef PILI_DA2_E8
            lTemp.uFlow=glGetUniformLocation(pTemporal,"uFlow");
            lTemp.uFwd=glGetUniformLocation(pTemporal,"uFwd");
            lTemp.uRev=glGetUniformLocation(pTemporal,"uRev");
#endif
            lTemp.uReset=glGetUniformLocation(pTemporal,"uReset");
            lTemp.uAffine=glGetUniformLocation(pTemporal,"uAffine");
            lTemp.uPhoto=glGetUniformLocation(pTemporal,"uPhoto");
            lTemp.uStiff=glGetUniformLocation(pTemporal,"uStiff");
            lTemp.uDisocc=glGetUniformLocation(pTemporal,"uDisocc");
            lTemp.uPersist=glGetUniformLocation(pTemporal,"uPersist");
            lTemp.uPersistMinMag=glGetUniformLocation(pTemporal,"uPersistMinMag");
            lTemp.uEdgeRel=glGetUniformLocation(pTemporal,"uEdgeRel");
            lTemp.uEdgePhoto=glGetUniformLocation(pTemporal,"uEdgePhoto");

        }
        LOGI("DisparityGpu init %s (GLES %d.%d, GPU temporal=ON, imgStore=%s)",
             ok?"OK":"FAILED",maj,min,hasImgStore?"ON":"OFF");
        return ok;
    }

    bool ensureSize(int w,int h){
        if(w==allocW&&h==allocH) return true;
        while(glGetError()!=GL_NO_ERROR){}
        allocW=w; allocH=h;
        const size_t n=size_t(w)*size_t(h);
        for(int i=0;i<kRawSlots;++i) allocBuf(bRawRing[i],n*sizeof(float),GL_STREAM_DRAW);
        for(int i=0;i<kOutSlots;++i) allocBuf(bOutRing[i],n*sizeof(float),GL_DYNAMIC_COPY);
        rawSlot=0; outSlot=0; bOutLast=bOutRing[0];
        allocBuf(bClean,n*sizeof(float));
        allocBuf(bVec4,n*4*sizeof(float));
        allocBuf(bVec4Tmp,n*4*sizeof(float));
        allocBuf(bAB,n*2*sizeof(float));
        allocBuf(bABTmp,n*2*sizeof(float));
        allocBuf(bDRD,n*2*sizeof(float));
        allocBuf(bV,n*sizeof(float));
        allocBuf(bBoxTmp,n*sizeof(float));
        allocBuf(bTempState[0],n*4*sizeof(float));
        allocBuf(bTempState[1],n*4*sizeof(float));
        allocBuf(bTempPersist,n*sizeof(float));
        allocBuf(bTempOut,n*sizeof(float));
        tempSlot=0; tempHasHistory=false;
        surfaceValid=false;
        for(auto& b:bSurfaceHistory)allocBuf(b,n*4*sizeof(float));
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR){
            allocW=allocH=0;
            return false;
        }
        return true;
    }

    void resetTemporal(){
        surfaceValid=false;
        tempHasHistory=false;
    }

    // Check submission before publishing a frame. No GPU readback or fence wait.
    bool dispatchSucceeded(){
        const GLenum error=glGetError();
        if(error==GL_NO_ERROR) return true;
        LOGE("Disparity dispatch GL error 0x%x", unsigned(error));
        while(glGetError()!=GL_NO_ERROR){}
        resetTemporal();
        bOutLast=0;
        return false;
    }

    // The box-mean pass reuses bABTmp. Keep a longer-lived observation in
    // bTempOut when projected depth needs it after that pass.
    GLuint alignDepth(GLuint raw,int w,int h,GLuint fwd,GLuint rev,GLuint guide=0,GLuint mask=0,
                      GLuint destination=0){
        if(!pAlignDepth || !fwd || !rev) return raw;
        if(!destination)destination=bABTmp;
        glUseProgram(pAlignDepth);
        glUniform2i(0,w,h);
        glUniform1i(1,guide?(mask?2:1):0);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,fwd);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,rev);
        if(guide){glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,guide);}
        if(mask){glActiveTexture(GL_TEXTURE3);glBindTexture(GL_TEXTURE_2D,mask);}
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,raw);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,destination);
        glDispatchCompute((w+7)/8,(h+7)/8,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glActiveTexture(GL_TEXTURE0);
        return destination;
    }

    bool run(const float* rawDepth,GLuint guideTex,GLuint outDepthTex,int w,int h,float shift,float aspect,
             const pilivr::TemporalFrameParams* temporal=nullptr,
             GLuint forward=0, GLuint reverse=0,
             bool outRgba16f=false, DisparityPreset preset=DisparityPreset::standard(),
             GLuint overlayMaskTex=0,
             GLuint anchorFwd=0, GLuint anchorRev=0,
             GLuint outPointBorderTex=0,bool cameraOnly=false,bool continuous=false){
        if(!init()||!rawDepth||!outDepthTex||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(outRgba16f&&!hasImgStore) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        if(!ensureSize(w,h)) return false;
        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const GLuint gh=(GLuint(h)+63u)/64u;
        const GLuint gw=(GLuint(w)+63u)/64u;

        const bool projected = outRgba16f;
        const bool stabilize = temporal && temporal->enabled;

        // Ring-buffered orphan upload: avoids stalling CPU on in-flight GPU compute.
        GLuint bRaw = bRawRing[rawSlot];
        rawSlot = (rawSlot + 1) % kRawSlots;
        const GLuint bOut = bOutRing[outSlot];
        outSlot = (outSlot + 1) % kOutSlots;
        bOutLast = bOut;
        const GLsizeiptr rawBytes = GLsizeiptr(size_t(w)*size_t(h)*sizeof(float));
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bRaw);
        glBufferData(GL_SHADER_STORAGE_BUFFER,rawBytes,rawDepth,GL_STREAM_DRAW);
        bRaw=alignDepth(bRaw,w,h,anchorFwd,anchorRev,guideTex,overlayMaskTex,
                        projected && !stabilize ? bTempOut : bABTmp);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,guideTex);

        auto bindProg=[&](GLuint p,const ProgLoc& l){
            glUseProgram(p);
            glUniform1i(l.uW,w);
            glUniform1i(l.uH,h);
            if(l.uGuide>=0) glUniform1i(l.uGuide,0);
        };

        // 0. Optional GPU Temporal Stabilizer (chroma-aware + disocclusion release)
        GLuint despikeSrc = bRaw;
        if(stabilize){
            const auto& c = temporal->cfg;
            const int doReset = (temporal->reset || !tempHasHistory) ? 1 : 0;
            const int prevIdx = tempSlot;
            const int curIdx = tempSlot ^ 1;
            const float invLumaRange = 1.f / std::max(1e-4f, c.lumaMotionTol - c.lumaStaticTol);
            const float invDarkRef = 1.f / std::max(1e-4f, c.darkLumaRef);
            const float invFlatRef = 1.f / std::max(1e-4f, c.flatGradRef);

            glUseProgram(pTemporal);
            glUniform1i(lTemp.uW, w);
            glUniform1i(lTemp.uH, h);
            glUniform1i(lTemp.uGuide, 0);
            glUniform1i(lTemp.uReset, doReset);
#ifdef PILI_DA2_E8
            const bool flow=!doReset && forward && reverse;
            glUniform1i(lTemp.uFlow,flow);
            glUniform1i(lTemp.uFwd,flow ? 1 : 0);
            glUniform1i(lTemp.uRev,flow ? 2 : 0);
            if(flow){
                glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,forward);
                glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,reverse);
                glActiveTexture(GL_TEXTURE0);
            }
#endif
            glUniform4f(lTemp.uAffine, temporal->affineScale, temporal->affineShift, temporal->expShift, temporal->panScale);
            glUniform4f(lTemp.uPhoto, c.lumaStaticTol, invLumaRange, c.chromaWeight, invDarkRef);
            glUniform4f(lTemp.uStiff,c.baseKeep,c.flatKeep,c.deadband,c.flatDeadband);
            glUniform4f(lTemp.uDisocc, c.disoccDepthDrop, c.disoccEdgeGrad, c.disoccKeepScale, invFlatRef);
            glUniform4f(lTemp.uPersist, c.persistGain, c.persistDecay, c.persistRelease, c.staticMaxStep);
            glUniform1f(lTemp.uPersistMinMag, c.persistMinMag);
            glUniform4f(lTemp.uEdgeRel, c.edgeReleaseMax, c.edgeReleaseDepthGrad, c.edgeReleaseColorGrad, c.edgeReleaseMinDelta);
            glUniform2f(lTemp.uEdgePhoto, c.lumaStaticTol, c.lumaMotionTol);

            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bRaw);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bTempState[prevIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bTempState[curIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bTempPersist);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,bTempOut);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            tempSlot = curIdx;
            tempHasHistory = true;
            despikeSrc = bTempOut;
        }else{
            tempHasHistory = false;
        }

        // 1. despike3x3
        bindProg(pDespike,lDespike);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,despikeSrc);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bClean);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 2. guidedInit + boxR2H (vec4) -> bVec4Tmp
        // The continuous projection already estimates one surface per
        // sample. It has no foreground cutout to sharpen or extend.
        // Keep both temporal stages, despiking and the 15x15 relief.
        const bool simple=continuous && cameraOnly && projected && pContinuousHistory &&
            pCameraHistory && !outPointBorderTex;
        const GLuint refined=projected && !simple ? bAB : bClean;
        const GLuint scalarRem=bDRD;
        if(!simple){
            bindProg(pGuidedInitH4,lGuidedInitH4);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bVec4Tmp);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            // 3. boxR2V (vec4) + guidedAB -> bAB
            bindProg(pGuidedV4AB,lGuidedV4AB);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bVec4Tmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bAB);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            // 4. boxMeanR2 (vec2 a,b) fused -> bABTmp (mAB)
            bindProg(pBoxR2AB,lBoxR2AB);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bAB);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bABTmp);
            glDispatchCompute((GLuint(w)+15u)/16u,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            // 5. chromaDist + chromaBlend -> bDRD, bV (vBuf)
            bindProg(pChromaDistBlend,lChromaDistBlend);
            glUniform1f(lChromaDistBlend.uExtra4,preset.chromaTrustScale);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bABTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bClean);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bDRD);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bV);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            // 6. Reuse the spent vec2 coefficient buffers as scalar maps so
            // projected frames retain despiked depth in bClean through pass 7b.
            bindProg(pChromaBilat,lChromaBilat);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bDRD);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,refined);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*h*aspect);
        const float halfLimit=std::min(.5f,.068f/std::max(shift,1.e-6f));

        // 7. Pre-reconstruction camera guide and halo-limited scalar mask.
        bindProg(pBox7Relief,lBox7Relief);
        glUniform1f(lBox7Relief.uExtra1,halfLimit);
        glUniform1f(lBox7Relief.uExtra2,preset.depthScale);
        glUniform1f(lBox7Relief.uExtra3,preset.reliefGain);
        glUniform1f(lBox7Relief.uExtra4,preset.sCurveGain);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,refined);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bABTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,scalarRem);
        glDispatchCompute((GLuint(w)+31u)/32u,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7b. Produce camera depth before reconstruction overwrites bClean.
        if(projected && !simple){
            bindProg(pCameraDepth,lCameraDepth);
            glUniform1f(lCameraDepth.uExtra1,halfLimit);
            glUniform1f(lCameraDepth.uExtra2,preset.depthScale);
            glUniform1f(lCameraDepth.uExtra3,preset.sCurveGain);
            glUniform1i(lCameraDepth.uExtra4,outPointBorderTex!=0);
            // Keep a valid image descriptor even with writes disabled (SwiftShader).
            glBindImageTexture(0,outPointBorderTex?outPointBorderTex:outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bABTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,despikeSrc);
            glDispatchCompute(gw,GLuint(h),1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | (outPointBorderTex?GL_TEXTURE_FETCH_BARRIER_BIT:0));
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        }

        // Keep the same temporal history in either case. The continuous
        // field starts from the relief map instead of the lifted contour.
        // A camera-only frame does not need the six serial scanline passes
        // or the separate scalar width limiter. Preserve the full fallback.
        auto trackSurface=[&](bool direct){
            const bool track=temporal && temporal->enabled;
            const bool reuse=track && surfaceValid && !temporal->reset && !temporal->sceneCut;
            const bool flow=reuse && forward && reverse;
            glUseProgram(simple?pContinuousHistory:(direct?pCameraHistory:pSurfaceHistory));
            glUniform2i(0,w,h);
            glUniform1i(1,reuse);
            glUniform1i(2,flow);
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,flow?forward:guideTex);
            glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,flow?reverse:guideTex);
            glActiveTexture(GL_TEXTURE0);
            const GLuint material=simple?bABTmp:bBoxTmp;
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,material);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,material);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bSurfaceHistory[surfaceSlot]);
            surfaceSlot^=1;
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bSurfaceHistory[surfaceSlot]);
            if(direct){
                glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,bOut);
            }
            glDispatchCompute(gw,GLuint(h),1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|(direct?GL_TEXTURE_FETCH_BARRIER_BIT:0));
            if(direct){
                glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,0);
            }
            surfaceValid=track;
        };
        if(cameraOnly && projected && pCameraHistory){
            trackSurface(true);
            // A failed camera dispatch must take the same fallback as
            // the scalar path. Its texture may still contain the last shot.
            return dispatchSucceeded();
        }

        int rads[4];
        Disparity::narrowProtectRadii(dx,w,rads);

        // 8. Seed, shape and reconstruct share the scalar mask at binding 0.
        // Projected camera depth stays in bBoxTmp for surface history.
        auto reconstruct=[&](float support,GLuint destination){
            bindProg(pSeed,lSeed);
            glUniform1f(lSeed.uExtra1,Disparity::kWidthFraction/(support*w));
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,scalarRem);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bV);
            glDispatchCompute(gh,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            bindProg(pShape,lShape);
            glUniform1f(lShape.uExtra1,Disparity::kShapeSlope/(support*h*aspect));
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            bindProg(pReconstruct,lReconstruct);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,destination);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bClean);
            glDispatchCompute(gh,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        };
        reconstruct(Disparity::projectedSupportShift(shift),bOut);

        // 9a. Lipschitz Horizontal (1 thread per row)
        bindProg(pLipH,lLipH);
        glUniform1f(lLipH.uExtra1,dx);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glDispatchCompute(gh,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9b. Lipschitz Vertical + Combine -> bOut (s_base)
        bindProg(pLipV,lLipV);
        glUniform1f(lLipV.uExtra1,dx);
        glUniform1f(lLipV.uExtra2,dy);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glDispatchCompute(gw,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        if(projected)trackSurface(false);
        else surfaceValid=false;

        // 9c. Adaptive bilateral narrow-foreground lift target -> bV (bBoxTmp stays untouched)
        bindProg(pNarrowProtect,lNarrowProtect);
        glUniform4i(lNarrowProtect.uExtra1,rads[0],rads[1],rads[2],rads[3]);
        glUniform1i(lNarrowProtect.uExtra2,1);
        glUniform1f(lNarrowProtect.uExtra3,Disparity::kNarrowLiftGain);
        glUniform1f(lNarrowProtect.uExtra4,projected?dx:0.f);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bVec4Tmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,bSurfaceHistory[surfaceSlot]);
        glDispatchCompute(gw,GLuint(h),1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9d. Horizontal Lipschitz Upper on protected target (bV)
        bindProg(pLipProtH,lLipProtH);
        glUniform1f(lLipProtH.uExtra1,dx);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glDispatchCompute(gh,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9e. Vertical Lipschitz Upper + merge max(s_base, u_prot) -> bOut (+ imageStore when RGBA16F)
        if(projected&&hasImgStore){
            bindProg(pLipProtVImg,lLipProtVImg);
            glUniform1f(lLipProtVImg.uExtra1,dx);
            glUniform1f(lLipProtVImg.uExtra2,dy);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bVec4Tmp);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        }else{
            bindProg(pLipProtV,lLipProtV);
            glUniform1f(lLipProtV.uExtra1,dx);
            glUniform1f(lLipProtV.uExtra2,dy);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_PIXEL_BUFFER_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,bOut);
            glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RED,GL_FLOAT,nullptr);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        }
        return dispatchSucceeded();
    }

    // Decoupled-cadence propagation pass: warps prevDepth into the current frame's
    // guide/flow and writes a Lipschitz surface into outDepthTex without reading or
    // mutating temporal stabilizer state.
    bool propagateDepth(GLuint prevDepthTex, GLuint outDepthTex, GLuint curGuideTex, GLuint prevGuideTex,
                        GLuint fwdFlowTex, GLuint revFlowTex, int w, int h, float shift, float aspect,
                        bool outRgba16f = true){
        if(!init()||!pDepthPropagate||!prevDepthTex||!outDepthTex||!curGuideTex||!prevGuideTex
           ||!fwdFlowTex||!revFlowTex||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(outRgba16f&&!pLipVImg) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        if(!ensureSize(w,h)) return false;

        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const GLuint gh=(GLuint(h)+63u)/64u;
        const GLuint gw=(GLuint(w)+63u)/64u;
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*h*aspect);
        const float halfLimit=std::min(.5f,.068f/std::max(shift,1.e-6f));

        const GLuint bOut=bOutRing[outSlot];
        outSlot=(outSlot+1)%kOutSlots;
        bOutLast=bOut;

        while(glGetError()!=GL_NO_ERROR){}

        // 1. Flow warp + confidence blend + single-pass 5-tap bilateral edge snap.
        glUseProgram(pDepthPropagate);
        glUniform1i(lProp.uW,w);
        glUniform1i(lProp.uH,h);
        glUniform1f(lProp.uHalfLimit,halfLimit);
        const GLuint texes[5]={prevDepthTex,curGuideTex,prevGuideTex,fwdFlowTex,revFlowTex};
        const GLint samplers[5]={lProp.uPrevDepth,lProp.uCurGuide,lProp.uPrevGuide,lProp.uFwd,lProp.uRev};
        for(int i=0;i<5;++i){
            glActiveTexture(GL_TEXTURE0+i);
            glBindTexture(GL_TEXTURE_2D,texes[i]);
            glUniform1i(samplers[i],i);
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 2. Lipschitz Horizontal.
        glUseProgram(pLipH);
        glUniform1i(lLipH.uW,w);
        glUniform1i(lLipH.uH,h);
        glUniform1f(lLipH.uExtra1,dx);
        glDispatchCompute(gh,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 3. Lipschitz Vertical + Combine (+ imageStore into outDepthTex).
        if(outRgba16f&&pLipVImg){
            glUseProgram(pLipVImg);
            glUniform1i(lLipVImg.uW,w);
            glUniform1i(lLipVImg.uH,h);
            glUniform1f(lLipVImg.uExtra1,dx);
            glUniform1f(lLipVImg.uExtra2,dy);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        }else{
            glUseProgram(pLipV);
            glUniform1i(lLipV.uW,w);
            glUniform1i(lLipV.uH,h);
            glUniform1f(lLipV.uExtra1,dx);
            glUniform1f(lLipV.uExtra2,dy);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_PIXEL_BUFFER_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,bOut);
            glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RED,GL_FLOAT,nullptr);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        for(int i=4;i>=0;--i){
            glActiveTexture(GL_TEXTURE0+i);
            glBindTexture(GL_TEXTURE_2D,0);
        }
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(0);
        return glGetError()==GL_NO_ERROR;
    }

    // CPU fallback reuses the output of the failed dispatch. If that texture
    // itself lacked storage, a plain glTexSubImage2D would also silently fail.
    static bool uploadFallbackDepth(GLuint texture,int w,int h,const float* rgba){
        if(!texture || !rgba || w<=0 || h<=0) return false;
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,texture);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        GLint width=0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_WIDTH,&width);
        if(glGetError()!=GL_NO_ERROR) return false;
        if(!width){
            glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,w,h);
            if(glGetError()!=GL_NO_ERROR) return false;
        }
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_FLOAT,rgba);
        return glGetError()==GL_NO_ERROR;
    }

    // Optional low-frequency telemetry readback (called once every 3s for stats log).
    bool readback(std::vector<float>& dst,int w,int h){
        if(!ok||!bOutLast||w!=allocW||h!=allocH) return false;
        const size_t n=size_t(w)*size_t(h);
        dst.resize(n);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bOutLast);
        void* ptr=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,GLsizeiptr(n*sizeof(float)),GL_MAP_READ_BIT);
        if(!ptr){ glBindBuffer(GL_SHADER_STORAGE_BUFFER,0); return false; }
        std::memcpy(dst.data(),ptr,n*sizeof(float));
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        return true;
    }

    ~DisparityGpu(){
        GLuint progs[]={pAlignDepth,pTemporal,pSurfaceHistory,pCameraHistory,pContinuousHistory,pDespike,pGuidedInitH4,pGuidedV4AB,pBoxR2AB,
                        pChromaDistBlend,pChromaBilat,pBox7Relief,pCameraDepth,pSeed,pReconstruct,pShape,pLipH,pLipV,
                        pNarrowProtect,pLipProtH,pLipProtV,pLipProtVImg,
                        pDepthPropagate,pLipVImg};
        for(GLuint p:progs) if(p) glDeleteProgram(p);
        for(GLuint b:bRawRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bOutRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bSurfaceHistory) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bTempState) if(b) glDeleteBuffers(1,&b);
        if(bTempPersist) glDeleteBuffers(1,&bTempPersist);
        if(bTempOut) glDeleteBuffers(1,&bTempOut);
        GLuint bufs[]={bClean,bVec4,bVec4Tmp,bAB,bABTmp,bDRD,bV,bBoxTmp};
        for(GLuint b:bufs) if(b) glDeleteBuffers(1,&b);
    }
};
