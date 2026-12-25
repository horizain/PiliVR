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
struct LdiLookaheadInputs {
    int count = 0; // 0..3 future VOD frames (0 for Live / warm-up / cut-truncated)
    GLuint guideTex[3]{};    // 518x294 RGBA8 future guides (t+1, t+2, t+3)
    GLuint preDepthTex[3]{}; // 518x294 RGBA16F (R = remapped pre-Lipschitz depth from computePreDepth)
    GLuint fwdFlowTex[3]{};  // 120x67 RGBA16F QCOM forward flow (t->t+1, t+1->t+2, t+2->t+3; 0 allowed -> static)
};

struct DisparityGpu {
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
    GLuint pTemporal=0;
    GLuint pDespike=0;
    GLuint pGuidedInitH4=0;
    GLuint pGuidedV4AB=0;
    GLuint pBoxR2AB=0;
    GLuint pChromaDistBlend=0,pChromaBilat=0;
    GLuint pBox7Relief=0;
    GLuint pLipH=0,pLipV=0;
    GLuint pNarrowProtect=0,pLipProtH=0,pLipProtV=0,pLipProtVImg=0;
    GLuint pDepthPropagate=0,pLipVImg=0;
    GLuint pLdiDecompose=0,pLdiBgFg=0,pBuildBandRange=0;
    GLuint pStorePreDepth=0;
    bool hasImgStore=false;
    bool hasLdi=false;

    ProgLoc lDespike, lGuidedInitH4, lGuidedV4AB, lBoxR2AB;
    ProgLoc lChromaDistBlend, lChromaBilat, lBox7Relief, lLipH, lLipV, lStorePreDepth;
    ProgLoc lNarrowProtect, lLipProtH, lLipProtV, lLipProtVImg, lLipVImg;
    struct PropLoc {
        GLint uW=-1,uH=-1,uHalfLimit=-1;
        GLint uPrevDepth=-1,uCurGuide=-1,uPrevGuide=-1,uFwd=-1,uRev=-1;
    } lProp;
    struct LdiDecompLoc {
        GLint uW=-1,uH=-1,uDx=-1,uHasOverlay=-1,uReset=-1,uHasFlow=-1,uHasFwdFlow=-1;
        GLint uOverlayMask=-1,uRevFlow=-1,uFwdFlow=-1;
    } lLdiDecomp;
    struct LdiBgFgLoc {
        GLint uW=-1,uH=-1,uHasOverlay=-1,uReset=-1,uHasFlow=-1,uHasFwdFlow=-1;
        GLint uGuide=-1,uOverlayMask=-1,uRevFlow=-1,uFwdFlow=-1;
        GLint uFutCount=-1,uFutFlowMask=-1;
        GLint uFutGuide[3]{-1,-1,-1},uFutDepth[3]{-1,-1,-1},uFutFlow[3]{-1,-1,-1};
    } lLdiBgFg;
    struct BandRangeLoc {
        GLint uW=-1,uH=-1,uOffset=-1,uConvBase=-1,uHpX=-1,uFgTex=-1;
    } lBandRange;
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
    float fgScaleState=1.f;
    bool fgScaleHasHistory=false;

    // Lazy source-space local two-layer LDI SSBOs (allocated only when ldiEnabled=true)
    GLuint bLdiState[2]{}, bLdiTmp=0;
    GLuint bBgPoolA[2]{}, bBgPoolB[2]{};
    int ldiAllocW=0, ldiAllocH=0;
    int ldiSlot=0, bgPoolSlot=0;
    bool ldiHasHistory=false;
    uint64_t ldiSerial=0;
    // Cached band-range signature to avoid redundant dispatches when depth & pose are unchanged
    GLuint lastRangeTex=0, lastRangeFgTex=0;
    uint64_t lastRangeSerial=0;
    int lastRangeW=0, lastRangeH=0;
    float lastRangeShift=-1.f, lastRangeConv=-1.f, lastRangeHpX=0.f;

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

        // 7+8 fused: shared-memory tiled 15x15 box mean + relief/S-curve + remap -> bV(upper), bOut(surf)
        // Global SSBO reads drop from ~30/pixel to ~4/pixel (tile halo reuse).
        pBox7Relief=compileCompute(R"glsl(#version 310 es
layout(local_size_x=32,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InS { float src[]; };
layout(std430,binding=1) writeonly buffer OutU { float upperB[]; };
layout(std430,binding=2) writeonly buffer OutD { float surfB[]; };
layout(std430,binding=3) writeonly buffer OutRem { float remB[]; };
uniform int uW,uH;
uniform float uHalfLimit, uFgScale;
uniform float uReliefGain, uSCurveGain;
shared float sSrc[1012];
shared float sHoriz[704];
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
    float r=clamp(v+uReliefGain*detail*cliffKeep,0.0,1.0);
    float c=r-0.5;
    r=clamp(r+uSCurveGain*c*(0.25-c*c),0.0,1.0);
    float d=0.5+0.5*((r>0.0)?pow(r,1.30):0.0);
    if(d>0.5) d=0.5+(d-0.5)*uFgScale;
    d=clamp(d,0.5-uHalfLimit,0.5+uHalfLimit);
    upperB[i]=d;
    surfB[i]=d;
    remB[i]=d;
}
)glsl","box7Relief");

        // Stateless pre-Lipschitz depth store: bBoxTmp remB -> RGBA16F R channel.
        pStorePreDepth=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uPreDepthImg;
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    imageStore(uPreDepthImg,ivec2(x,y),vec4(remB[i],0.0,0.0,1.0));
}
)glsl","storePreDepth");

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

        // 9c. Adaptive bilateral narrow-foreground protection (single-pass shared-tile 1D)
        pNarrowProtect=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) readonly buffer BaseB { float baseB[]; };
layout(std430,binding=2) writeonly buffer ProtB { float protB[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
uniform ivec4 uRadii;
uniform int uHasGuide;
uniform float uNarrowGain;
shared float sRem[152];
shared vec3 sRgb[152];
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
    int pad=rMax+1;
    int tileN=64+2*pad;
    for(int idx=lx;idx<tileN;idx+=64){
        int gx=clamp(baseX+idx-pad,0,uW-1);
        sRem[idx]=remB[row+gx];
        if(uHasGuide!=0) sRgb[idx]=texelFetch(uGuide,ivec2(gx,y),0).rgb;
    }
    memoryBarrierShared();
    barrier();
    int x=baseX+lx;
    if(x>=uW) return;
    int cx=lx+pad;
    int i=row+x;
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
    imageStore(uOutImg,ivec2(x,uH-1),vec4(surfB[last],0.0,0.0,1.0));
#endif
    for(int y=uH-2;y>=0;y--){
        int i=y*uW+x;
        u=max(protB[i],u-uDy);
        protB[i]=u;
        float val=clamp(max(surfB[i],u),0.5-room,0.5+room);
        surfB[i]=val;
#ifdef STORE_IMG
        imageStore(uOutImg,ivec2(x,y),vec4(val,0.0,0.0,1.0));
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

        // L1. Source-space local two-layer LDI narrow-band decomposition, 3-layer conflict
        // gating, overlay-mask exclusion, seamless outer-seam depth continuity, and
        // geometry-only temporal smoothing (never smooths RGB).
        pLdiDecompose=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) readonly buffer SurfB { float surfB[]; };
layout(std430,binding=2) readonly buffer PrevLdi { vec4 prevLdi[]; };
layout(std430,binding=3) writeonly buffer CurLdi { vec4 curLdi[]; };
uniform highp sampler2D uOverlayMask;
uniform highp sampler2D uRevFlow;
uniform highp sampler2D uFwdFlow;
uniform int uW,uH,uHasOverlay,uReset,uHasFlow,uHasFwdFlow;
uniform float uDx;

float ldiSmooth(float e0,float e1,float x){
    float t=clamp((x-e0)/max(e1-e0,1e-5),0.0,1.0);
    return t*t*(3.0-2.0*t);
}

float rdRem(int x,int y){
    int cx=clamp(x,0,uW-1);
    int cy=clamp(y,0,uH-1);
    return remB[cy*uW+cx];
}

bool isOvPx(int x,int y){
    if(uHasOverlay==0) return false;
    int cx=clamp(x,0,uW-1);
    int cy=clamp(y,0,uH-1);
    return texelFetch(uOverlayMask,ivec2(cx,cy),0).r >= 0.5;
}

void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    float dBase=surfB[i];
    float dPre=remB[i];
    float room=uDx*float(min(x,uW-1-x));

    // Strict overlay isolation: masked HUD/caption pixels (and 2px collar) stay pure dBase.
    if(uHasOverlay!=0){
        for(int oy=-2;oy<=2;++oy){
            for(int ox=-2;ox<=2;++ox){
                if(isOvPx(x+ox,y+oy)){
                    curLdi[i]=vec4(dBase,dBase,dBase,0.0);
                    return;
                }
            }
        }
    }

    // Find dominant nearby depth-cliff peak in asymmetric local support (R_BG=9, R_FG=7).
    // Scoring by (contrast - 0.015*dist) + 2-of-3 plateau flatness prevents weak ramp shoulders
    // on curved limbs from hijacking the real silhouette cliff.
    float bestScore=-1.0;
    float bestDist=100.0;
    float bestNear=dPre;
    float bestFar=dPre;
    float bestContrast=0.0;
    for(int oy=-2;oy<=2;++oy){
        int maxOx=(oy==0)?9:((abs(oy)==1)?5:3);
        for(int ox=-maxOx;ox<=maxOx;++ox){
            int cx=x+ox, cy=y+oy;
            if(cx<2||cx>=uW-2||cy<2||cy>=uH-2) continue;
            float gx=rdRem(cx+1,cy)-rdRem(cx-1,cy);
            float gy=rdRem(cx,cy+1)-rdRem(cx,cy-1);
            float gMag=length(vec2(gx,gy));
            if(gMag<0.016) continue;
            vec2 nDir=vec2(gx,gy)/gMag;
            // Local gradient-peak check along normal prevents shoulder pixels from hijacking cliff center.
            int sx=(nDir.x>0.38)?1:((nDir.x<-0.38)?-1:0);
            int sy=(nDir.y>0.38)?1:((nDir.y<-0.38)?-1:0);
            float gP=length(vec2(rdRem(cx+sx+1,cy+sy)-rdRem(cx+sx-1,cy+sy),
                                 rdRem(cx+sx,cy+sy+1)-rdRem(cx+sx,cy+sy-1)));
            float gM=length(vec2(rdRem(cx-sx+1,cy-sy)-rdRem(cx-sx-1,cy-sy),
                                 rdRem(cx-sx,cy-sy+1)-rdRem(cx-sx,cy-sy-1)));
            if(gMag+1e-4 < max(gP,gM)*0.90) continue;
            float nArr[3], fArr[3];
            for(int k=0;k<3;++k){
                float stepR=4.0+2.0*float(k);
                int nx=clamp(int(floor(float(cx)+nDir.x*stepR+0.5)),0,uW-1);
                int ny=clamp(int(floor(float(cy)+nDir.y*stepR+0.5)),0,uH-1);
                int fx=clamp(int(floor(float(cx)-nDir.x*stepR+0.5)),0,uW-1);
                int fy=clamp(int(floor(float(cy)-nDir.y*stepR+0.5)),0,uH-1);
                nArr[k]=remB[ny*uW+nx];
                fArr[k]=remB[fy*uW+fx];
            }
            // 2-of-3 plateau agreement rejects blurry ramp shoulders while keeping thin limbs valid.
            float nFlat=min(abs(nArr[0]-nArr[1]),min(abs(nArr[1]-nArr[2]),abs(nArr[0]-nArr[2])));
            float fFlat=min(abs(fArr[0]-fArr[1]),min(abs(fArr[1]-fArr[2]),abs(fArr[0]-fArr[2])));
            if(nFlat>0.032 || fFlat>0.032) continue;
            // Median-of-3 plateau estimate resists blurry transition tails on real DA2 edges.
            float nearM=nArr[0]+nArr[1]+nArr[2]-min(nArr[0],min(nArr[1],nArr[2]))-max(nArr[0],max(nArr[1],nArr[2]));
            float farM =fArr[0]+fArr[1]+fArr[2]-min(fArr[0],min(fArr[1],fArr[2]))-max(fArr[0],max(fArr[1],fArr[2]));
            float contrast=nearM-farM;
            if(contrast<0.062) continue;
            float dist=length(vec2(float(ox),float(oy)));
            float score=contrast-0.015*dist;
            if(score>bestScore){
                bestScore=score;
                bestDist=dist;
                bestNear=nearM;
                bestFar=farM;
                bestContrast=contrast;
            }
        }
    }

    float dFg=dPre, dBg=dPre, conf=0.0;
    bool conflict=false;
    if(bestDist<=9.0 && bestContrast>=0.062){
        bool isFgSide=(dPre > 0.5*(bestNear+bestFar));
        float maxDist=isFgSide ? 7.0 : 9.0;
        if(bestDist<=maxDist){
            // Source-space 3-layer crossing conflict gate -> symmetric paired fallback.
            // Detects a true third plateau within +-8 px (strictly between [bestFar, bestNear]
            // OR >0.060 outside it on a flat third layer), without falsely breaking clean arms.
            float midLo=bestFar+0.024;
            float midHi=bestNear-0.024;
            int midCnt=0, midPlat=0, abovePlat=0, belowPlat=0;
            for(int ox=-9;ox<=9;++ox){
                int kx=clamp(x+ox,1,uW-2);
                float dk=remB[y*uW+kx];
                float locG=abs(remB[y*uW+kx+1]-remB[y*uW+kx-1]);
                if(midHi>midLo+0.015 && dk>midLo && dk<midHi){
                    ++midCnt;
                    if(locG<0.010) ++midPlat;
                }
                if(dk>bestNear+0.060 && locG<0.012) ++abovePlat;
                if(dk<bestFar-0.060 && locG<0.012) ++belowPlat;
            }
            if(midCnt>=7 || midPlat>=4 || abovePlat>=2 || belowPlat>=2){
                conflict=true;
            }else{
                // Keep BG fully un-dragged across [0..6.8] and rejoin dBase ONLY in the outer
                // feather [6.8..8.8]; on the FG side rejoin dBase across [3.5..6.8] so foreground
                // intervals never disconnect inside solid limbs/objects!
                if(!isFgSide){
                    float bgClean=mix(bestFar,min(dPre,bestFar+0.025),ldiSmooth(2.0,5.0,bestDist));
                    dBg=mix(bgClean,dBase,ldiSmooth(6.8,8.8,bestDist));
                    dFg=bestNear;
                }else{
                    float fgJoin=ldiSmooth(3.5,6.8,bestDist);
                    dFg=mix(bestNear,dBase,fgJoin);
                    dBg=bestFar;
                }
                float taper=1.0-ldiSmooth(maxDist-2.5,maxDist,bestDist);
                float cConf=ldiSmooth(0.062,0.135,bestContrast);
                conf=cConf*taper;
                if(dFg-dBg<0.032) conf=0.0;
            }
        }
    }

    // Geometry-only temporal smoothing & 1-frame hysteresis carry-over (never smooths RGB).
    if(uReset==0 && !conflict){
        vec2 pCoord=vec2(float(x),float(y));
        vec2 flowScale=vec2(float(uW)/960.0,float(uH)/536.0);
        bool flowOk=true;
        if(uHasFlow!=0){
            vec2 uvQ=(pCoord+0.5)/vec2(float(uW),float(uH));
            vec2 rv=textureLod(uRevFlow,uvQ,0.0).rg;
            if(any(isnan(rv))||any(isinf(rv))||max(abs(rv.x),abs(rv.y))>96.0){
                flowOk=false;
            }else{
                if(uHasFwdFlow!=0){
                    vec2 uvPrev=(pCoord+rv*flowScale+0.5)/vec2(float(uW),float(uH));
                    vec2 fv=textureLod(uFwdFlow,uvPrev,0.0).rg;
                    float fbErr=length(rv+fv);
                    float mag=length(rv)+length(fv);
                    if(any(isnan(fv))||any(isinf(fv))||fbErr>(2.2+0.10*mag)){
                        flowOk=false;
                    }
                }
                if(flowOk) pCoord+=rv*flowScale;
            }
        }
        int px=int(floor(pCoord.x+0.5));
        int py=int(floor(pCoord.y+0.5));
        if(flowOk && px>=0 && px<uW && py>=0 && py<uH){
            vec4 prev=prevLdi[py*uW+px];
            if(conf>0.03 && prev.w>0.05){
                float wFg=1.0-ldiSmooth(0.022,0.065,abs(prev.y-dFg));
                float wBg=1.0-ldiSmooth(0.025,0.075,abs(prev.z-dBg));
                dFg=mix(dFg,prev.y,0.52*wFg);
                dBg=mix(dBg,prev.z,0.52*wBg);
                conf=mix(conf,prev.w,0.48*min(wFg,wBg));
            }else if(conf<=0.03 && prev.w>0.18 && (prev.y-prev.z)>0.045){
                dFg=prev.y;
                dBg=prev.z;
                conf=0.55*prev.w;
            }
        }
    }

    if(conflict || conf<0.03){
        conf=0.0;
        dFg=dBase;
        dBg=dBase;
    }else{
        dFg=clamp(dFg,0.5-room,0.5+room);
        dBg=clamp(dBg,0.5-room,0.5+room);
        if(dFg<=dBg+0.025){
            conf=0.0;
            dFg=dBase;
            dBg=dBase;
        }
    }
    curLdi[i]=vec4(dBase,dFg,dBg,conf);
}
)glsl","ldiDecompose");

        // L2. Vertical silhouette coherence + vertical band_conf feather + VOD L1a future
        // lookahead + FB-consistent flow-aligned L1b background pool (with dynamic-BG guard) +
        // horizontal-first L2 hidden BG fill + strict rim-only 2D-normal FG color decontamination.
        pLdiBgFg=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) readonly buffer CurLdi { vec4 curLdi[]; };
layout(std430,binding=2) writeonly buffer FinalLdi { vec4 finalLdi[]; };
layout(std430,binding=3) readonly buffer PrevPoolA { vec4 prevPoolA[]; };
layout(std430,binding=4) readonly buffer PrevPoolB { vec2 prevPoolB[]; };
layout(std430,binding=5) writeonly buffer CurPoolA { vec4 curPoolA[]; };
layout(std430,binding=6) writeonly buffer CurPoolB { vec2 curPoolB[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uCtrlImg;
layout(rgba8,binding=1) writeonly uniform highp image2D uBgImg;
layout(rgba8,binding=2) writeonly uniform highp image2D uFgImg;
uniform highp sampler2D uGuide;
uniform highp sampler2D uOverlayMask;
uniform highp sampler2D uRevFlow;
uniform highp sampler2D uFwdFlow;
uniform highp sampler2D uFutGuide0, uFutGuide1, uFutGuide2;
uniform highp sampler2D uFutDepth0, uFutDepth1, uFutDepth2;
uniform highp sampler2D uFutFlow0, uFutFlow1, uFutFlow2;
uniform int uW,uH,uHasOverlay,uReset,uHasFlow,uHasFwdFlow,uFutCount,uFutFlowMask;

float sstep(float e0,float e1,float x){
    float t=clamp((x-e0)/max(e1-e0,1e-5),0.0,1.0);
    return t*t*(3.0-2.0*t);
}

float rdRem(int x,int y){
    return remB[clamp(y,0,uH-1)*uW+clamp(x,0,uW-1)];
}

vec3 rdGuide(int x,int y){
    return texelFetch(uGuide,ivec2(clamp(x,0,uW-1),clamp(y,0,uH-1)),0).rgb;
}

float localAlphaGeo(int x,int y,float dFg,float dBg){
    float d=rdRem(x,y);
    return clamp((d-dBg)/max(dFg-dBg,0.02),0.0,1.0);
}

// Tier L1a single future step j (sampler uniforms passed explicitly so GLSL ES 3.10
// never dynamically indexes sampler arrays). Unrolled via macro invocations.
#define PILI_L1A_TRY(J, GTEX, DTEX, FTEX) { \
    if(uFutCount>(J) && chainOk && !l1aHit){ \
        if((uFutFlowMask & (1<<(J)))!=0){ \
            vec2 fv=textureLod(FTEX,(fPos+0.5)/futSize,0.0).rg; \
            if(any(isnan(fv))||any(isinf(fv))||max(abs(fv.x),abs(fv.y))>96.0){ \
                chainOk=false; \
            }else{ \
                fPos+=fv*flowScale; \
            } \
        } \
        if(chainOk && fPos.x>=1.0 && fPos.x<=float(uW-2) && fPos.y>=1.0 && fPos.y<=float(uH-2)){ \
            vec2 uvFut=(fPos+0.5)/futSize; \
            float dFut=textureLod(DTEX,uvFut,0.0).r; \
            float invW=1.0/float(uW), invH=1.0/float(uH); \
            float dFL=textureLod(DTEX,uvFut-vec2(invW,0.0),0.0).r; \
            float dFR=textureLod(DTEX,uvFut+vec2(invW,0.0),0.0).r; \
            float dFU=textureLod(DTEX,uvFut-vec2(0.0,invH),0.0).r; \
            float dFD=textureLod(DTEX,uvFut+vec2(0.0,invH),0.0).r; \
            float gFut=max(abs(dFR-dFL),abs(dFD-dFU)); \
            if(!isnan(dFut) && !isinf(dFut) && abs(dFut-dBg)<0.080 && dFut<=dBg+0.045 && gFut<0.035){ \
                vec2 refFut=vec2(float(vx),float(y))+(fPos-baseCoord); \
                vec2 uvRefFut=clamp((refFut+0.5)/futSize,vec2(0.0),vec2(1.0)); \
                vec3 cRefFut=textureLod(GTEX,uvRefFut,0.0).rgb; \
                if(length(cRefFut-cRefCur)<=0.18){ \
                    l1aHit=true; \
                    l1aCol=textureLod(GTEX,uvFut,0.0).rgb; \
                } \
            } \
        } \
    } \
}

void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;

    vec4 c0=curLdi[i];
    float dBase=c0.x, dFg=c0.y, dBg=c0.z, conf=c0.w;

    // 1) 9-tap vertical silhouette coherence & smooth vertical feather (eliminates
    //    row-to-row shear notches while keeping conflict/overlay pixels strictly 0.0).
    if(conf>0.0){
        float wGeom=1.0, fgAcc=dFg, bgAcc=dBg;
        float wConf=1.0, cfAcc=conf;
        const float wts[8]=float[8](0.12,0.28,0.52,0.80,0.80,0.52,0.28,0.12);
        const int dys[8]=int[8](-4,-3,-2,-1,1,2,3,4);
        for(int k=0;k<8;++k){
            int ny=y+dys[k];
            if(ny<0||ny>=uH) continue;
            vec4 cn=curLdi[ny*uW+x];
            cfAcc+=wts[k]*cn.w;
            wConf+=wts[k];
            if(cn.w>0.0 && abs(cn.y-dFg)<0.055 && abs(cn.z-dBg)<0.055){
                fgAcc+=wts[k]*cn.y;
                bgAcc+=wts[k]*cn.z;
                wGeom+=wts[k];
            }
        }
        dFg=fgAcc/wGeom;
        dBg=bgAcc/wGeom;
        conf=clamp(cfAcc/wConf,0.0,1.0);
        if(conf<0.03 || dFg<=dBg+0.022){
            conf=0.0; dFg=dBase; dBg=dBase;
        }
    }

    vec4 finalCtrl=vec4(dBase,dFg,dBg,conf);
    finalLdi[i]=finalCtrl;
    imageStore(uCtrlImg,ivec2(x,y),finalCtrl);

    vec3 curRgb=rdGuide(x,y);
    float dPre=remB[i];
    bool isOv=(uHasOverlay!=0) && (texelFetch(uOverlayMask,ivec2(x,y),0).r >= 0.5);

    // 2) Causal real-pixel-only background pool update + dynamic-BG photometric guard.
    vec2 baseCoord=vec2(float(x),float(y));
    vec2 flowScale=vec2(float(uW)/960.0,float(uH)/536.0);
    vec2 pCoord=baseCoord;
    bool flowOk=true;
    if(uHasFlow!=0){
        vec2 uvQ=(baseCoord+0.5)/vec2(float(uW),float(uH));
        vec2 rv=textureLod(uRevFlow,uvQ,0.0).rg;
        if(any(isnan(rv))||any(isinf(rv))||max(abs(rv.x),abs(rv.y))>96.0){
            flowOk=false;
        }else{
            if(uHasFwdFlow!=0){
                vec2 uvPrev=(baseCoord+rv*flowScale+0.5)/vec2(float(uW),float(uH));
                vec2 fv=textureLod(uFwdFlow,uvPrev,0.0).rg;
                float fbErr=length(rv+fv);
                float mag=length(rv)+length(fv);
                if(any(isnan(fv))||any(isinf(fv))||fbErr>(2.2+0.10*mag)){
                    flowOk=false;
                }
            }
            if(flowOk) pCoord=baseCoord+rv*flowScale;
        }
    }

    vec4 prevA=vec4(0.0);
    vec2 prevB=vec2(1000.0,0.0); // (age, photoVar)
    bool prevValid=false;
    if(uReset==0 && (uHasFlow==0 || flowOk)){
        int px=int(floor(pCoord.x+0.5));
        int py=int(floor(pCoord.y+0.5));
        if(px>=0 && px<uW && py>=0 && py<uH){
            int pi=py*uW+px;
            prevA=prevPoolA[pi];
            prevB=prevPoolB[pi];
            prevValid=(prevB.x < 60.0);
        }
    }

    float dL=rdRem(x-1,y), dR=rdRem(x+1,y), dU=rdRem(x,y-1), dD=rdRem(x,y+1);
    float dGrad=max(abs(dR-dL),abs(dD-dU));
    float alphaGeo=(conf>0.0) ? clamp((dPre-dBg)/max(dFg-dBg,0.02),0.0,1.0) : 0.0;
    bool isCleanVisBg=(!isOv) && (conf<0.03 || alphaGeo<=0.06) && (dGrad<0.022);

    float pDiff=prevValid ? length(curRgb-prevA.rgb)*(1.0/1.73205) : 0.0;
    float newVar=prevValid ? mix(prevB.y,pDiff*pDiff,0.30) : 0.0;
    // Dynamic-background guard: reject rapidly flashing LEDs / moving crowds from pool write & borrow.
    bool dynReject=prevValid && ((isCleanVisBg && pDiff>0.13) || prevB.y>0.012);

    if(isCleanVisBg && !dynReject){
        curPoolA[i]=vec4(curRgb,dPre);
        curPoolB[i]=vec2(0.0,newVar);
    }else if(prevValid && !dynReject && !isOv && (uHasFlow==0 || flowOk)){
        curPoolA[i]=prevA;
        curPoolB[i]=vec2(min(prevB.x+1.0,1000.0),prevB.y);
    }else{
        curPoolA[i]=vec4(0.0);
        curPoolB[i]=vec2(1000.0,dynReject ? max(newVar,0.02) : 0.0);
    }

    if(conf<0.03){
        // Preserve solid premultiplied FG alpha=1.0 right outside the FG outer seam so
        // bilinear filtering in stereo2d never bleeds BG into solid foreground interiors.
        bool adjFg=false;
        const int ox4[4]=int[4](-1,1,0,0);
        const int oy4[4]=int[4](0,0,-1,1);
        for(int k=0;k<4;++k){
            int nx=clamp(x+ox4[k],0,uW-1);
            int ny=clamp(y+oy4[k],0,uH-1);
            vec4 cn=curLdi[ny*uW+nx];
            if(cn.w>=0.03 && dPre>0.5*(cn.y+cn.z)){ adjFg=true; break; }
        }
        imageStore(uBgImg,ivec2(x,y),vec4(curRgb,0.0));
        imageStore(uFgImg,ivec2(x,y),adjFg ? vec4(curRgb,1.0) : vec4(0.0));
        return;
    }

    // 3) Unified source-space hidden background fill (ONLY on occluded FG footprint + 1px seam!).
    float aNbMax=max(max(localAlphaGeo(x-1,y,dFg,dBg),localAlphaGeo(x+1,y,dFg,dBg)),
                     max(localAlphaGeo(x,y-1,dFg,dBg),localAlphaGeo(x,y+1,dFg,dBg)));
    float occScore=max(alphaGeo,0.75*aNbMax);
    vec3 bgCol=curRgb;
    float fillW=0.0;
    if(occScore>0.08){
        fillW=sstep(0.08,0.24,occScore);
        // Tier L1b: real observed causal pool pixel (if non-dynamic & depth-consistent).
        // FB-consistent flow unlocks long-window pool age (<=60 frames, ~2s at 30fps) and
        // bilinear interpolation across the 4 flow-aligned pool neighbors; otherwise age <= 4.
        float maxPoolAge=(uHasFlow!=0) ? 60.0 : 4.0;
        vec3 l1bCol=prevA.rgb;
        float l1bAge=prevB.x, l1bDepth=prevA.a, l1bVar=prevB.y;
        bool l1bPoolOk=prevValid;
        if(uHasFlow!=0){
            l1bPoolOk=false;
            if(flowOk && uReset==0){
                int x0=int(floor(pCoord.x)), y0=int(floor(pCoord.y));
                float fx=fract(pCoord.x), fy=fract(pCoord.y);
                vec3 cSum=vec3(0.0);
                float wSum=0.0, ageSum=0.0, dSum=0.0, vSum=0.0;
                for(int by=0;by<2;++by){
                    for(int bx=0;bx<2;++bx){
                        int nx=x0+bx, ny=y0+by;
                        if(nx<0||nx>=uW||ny<0||ny>=uH) continue;
                        vec4 pa=prevPoolA[ny*uW+nx];
                        vec2 pb=prevPoolB[ny*uW+nx];
                        float wb=(bx==0?(1.0-fx):fx)*(by==0?(1.0-fy):fy);
                        float ageOk=(pb.x<60.0 && pb.x<999.0)?1.0:0.0;
                        float varOk=(pb.y<0.012)?1.0:0.0;
                        float wDepth=1.0-sstep(0.045,0.095,abs(pa.a-dBg));
                        float w=wb*ageOk*varOk*wDepth;
                        if(w>0.0){
                            wSum+=w; cSum+=w*pa.rgb; ageSum+=w*pb.x; dSum+=w*pa.a; vSum+=w*pb.y;
                        }
                    }
                }
                if(wSum>0.08){
                    l1bCol=cSum/wSum; l1bAge=ageSum/wSum; l1bDepth=dSum/wSum; l1bVar=vSum/wSum;
                    l1bPoolOk=true;
                }
            }
        }
        bool l1bHit=l1bPoolOk && !dynReject && (l1bAge<=maxPoolAge) &&
                    (l1bVar<0.010) && (abs(l1bDepth-dBg)<0.085) && (l1bDepth<=dBg+0.045);

        // Tier L1a: VOD future real-pixel lookahead with chained forward flow,
        // future pre-depth consistency, and dynamic-BG photometric guard.
        bool l1aHit=false;
        vec3 l1aCol=curRgb;
        if(uFutCount>0 && !dynReject){
            vec2 fPos=baseCoord;
            vec2 futSize=vec2(float(uW),float(uH));
            bool chainOk=true;
            int vx=-1;
            for(int k=1;k<=24;++k){
                int qL=x-k, qR=x+k;
                bool okL=(qL>=0) && (localAlphaGeo(qL,y,dFg,dBg)<=0.06);
                bool okR=(qR<uW) && (localAlphaGeo(qR,y,dFg,dBg)<=0.06);
                if(okL||okR){
                    vx=(okL && (!okR || (dR-dL>=0.0))) ? qL : qR;
                    break;
                }
            }
            if(vx<0) vx=clamp(x+((x>uW/2)?-12:12),0,uW-1);
            vec3 cRefCur=rdGuide(vx,y);
            PILI_L1A_TRY(0, uFutGuide0, uFutDepth0, uFutFlow0)
            PILI_L1A_TRY(1, uFutGuide1, uFutDepth1, uFutFlow1)
            PILI_L1A_TRY(2, uFutGuide2, uFutDepth2, uFutFlow2)
        }

        if(l1aHit){
            bgCol=l1aCol;
        }else if(l1bHit){
            bgCol=l1bCol;
        }else{
            // Tier L2: nearest-first bidirectional horizontal continuation with 2-col BG average
            // (eliminates single-column dark rim speckles).
            bool found=false;
            for(int k=1;k<=24 && !found;++k){
                int qL=x-k, qR=x+k;
                bool okL=(qL>=0) && (localAlphaGeo(qL,y,dFg,dBg)<=0.06);
                bool okR=(qR<uW) && (localAlphaGeo(qR,y,dFg,dBg)<=0.06);
                if(okL || okR){
                    bool goLeft = okL && (!okR || (dR-dL >= 0.0));
                    int s1 = goLeft ? clamp(qL-1,0,uW-1) : clamp(qR+1,0,uW-1);
                    int s2 = goLeft ? clamp(qL-2,0,uW-1) : clamp(qR+2,0,uW-1);
                    vec3 c1=0.25*rdGuide(s1,y-1)+0.50*rdGuide(s1,y)+0.25*rdGuide(s1,y+1);
                    vec3 c2=0.25*rdGuide(s2,y-1)+0.50*rdGuide(s2,y)+0.25*rdGuide(s2,y+1);
                    bgCol=0.60*c1+0.40*c2;
                    found=true;
                }
            }
            if(!found){
                for(int k=2;k<=16 && !found;++k){
                    for(int sgn=-1;sgn<=1;sgn+=2){
                        int qy=y+sgn*k;
                        if(qy<0||qy>=uH) continue;
                        if(localAlphaGeo(x,qy,dFg,dBg)<=0.06){
                            bgCol=0.25*rdGuide(x-1,qy)+0.50*rdGuide(x,qy)+0.25*rdGuide(x+1,qy);
                            found=true;
                            break;
                        }
                    }
                }
            }
        }
    }
    imageStore(uBgImg,ivec2(x,y),vec4(bgCol,fillW));

    // 4) Strict rim-only 2D-normal FG color decontamination with C1-smooth matte ramp.
    vec2 grad2=vec2(dR-dL,dD-dU);
    float g2Len=length(grad2);
    vec2 nDir=(g2Len>1e-4) ? (grad2/g2Len) : vec2(1.0,0.0);
    float rimW=sstep(0.08,0.26,alphaGeo)*(1.0-sstep(0.62,0.78,alphaGeo));
    float alpha=sstep(0.08,0.78,alphaGeo);
    vec3 fgClean=curRgb;
    if(rimW>0.01){
        vec3 fRef=0.5*(rdGuide(int(floor(float(x)+nDir.x*2.5+0.5)),int(floor(float(y)+nDir.y*2.5+0.5)))+
                       rdGuide(int(floor(float(x)+nDir.x*4.0+0.5)),int(floor(float(y)+nDir.y*4.0+0.5))));
        vec3 bAnc=0.5*(rdGuide(int(floor(float(x)-nDir.x*2.5+0.5)),int(floor(float(y)-nDir.y*2.5+0.5)))+
                       rdGuide(int(floor(float(x)-nDir.x*4.0+0.5)),int(floor(float(y)-nDir.y*4.0+0.5))));
        vec3 bRef=mix(bAnc,bgCol,0.65*fillW);
        vec3 v=fRef-bRef;
        float v2=dot(v,v);
        float sepConf=sstep(0.008,0.040,v2);
        float aCol=(v2>1e-5) ? clamp(dot(curRgb-bRef,v)/v2,0.0,1.0) : alphaGeo;
        float resid=length(curRgb-mix(bRef,fRef,aCol));
        float lineConf=1.0-sstep(0.06,0.18,resid);
        float wCol=sepConf*lineConf*rimW;
        float aSafe=clamp(aCol,alphaGeo-0.22,alphaGeo+0.22);
        alpha=sstep(0.08,0.78,mix(alphaGeo,aSafe,wCol));
        vec3 fInv=(curRgb-(1.0-alpha)*bRef)/max(alpha,0.25);
        float invGate=sstep(0.18,0.65,alpha)*wCol;
        vec3 fEst=clamp(mix(fRef,fInv,invGate),0.0,1.0);
        fgClean=clamp(mix(curRgb,fEst,wCol),0.0,1.0);
    }
    imageStore(uFgImg,ivec2(x,y),vec4(fgClean*alpha,alpha));
}
#undef PILI_L1A_TRY
)glsl","ldiBgFg");

        // L3. Zero-DDR-atomic shared-memory row compute pass building pruned L/R search
        // bounds uBandRange (518x294 RGBA8, exact 0..255 codes) for stereo2d fragment shader.
        pBuildBandRange=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer FinalLdi { vec4 finalLdi[]; };
layout(rgba8,binding=0) writeonly uniform highp image2D uBandRange;
uniform highp sampler2D uFgTex;
uniform int uW,uH;
uniform float uOffset,uConvBase,uHpX;

shared uint sMinL[648];
shared uint sMaxL[648];
shared uint sMinR[648];
shared uint sMaxR[648];

float comfortableDisp(float rawOffset,float absOff){
    const float kFarKnee=0.12;
    const float kFarHeadroom=0.12;
    const float kNearKnee=0.22;
    float t=clamp((absOff-0.025)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.20-0.06*s;
    if(rawOffset<-kFarKnee){
        float ex=(-rawOffset-kFarKnee)/kFarHeadroom;
        return -(kFarKnee+kFarHeadroom*(ex/(1.0+ex)));
    }
    if(rawOffset>kNearKnee){
        float ex=(rawOffset-kNearKnee)/nearHeadroom;
        return kNearKnee+nearHeadroom*(ex/(1.0+ex));
    }
    return rawOffset;
}

void splatL(float x0,float x1,int uSrc){
    int lo=clamp(int(floor(min(x0,x1)))-1,0,uW-1);
    int hi=clamp(int(ceil(max(x0,x1)))+1,0,uW-1);
    for(int xd=lo;xd<=hi;++xd){
        uint rel=uint(clamp(uSrc-xd+128,1,254));
        atomicMin(sMinL[xd],rel);
        atomicMax(sMaxL[xd],rel);
    }
}

void splatR(float x0,float x1,int uSrc){
    int lo=clamp(int(floor(min(x0,x1)))-1,0,uW-1);
    int hi=clamp(int(ceil(max(x0,x1)))+1,0,uW-1);
    for(int xd=lo;xd<=hi;++xd){
        uint rel=uint(clamp(uSrc-xd+128,1,254));
        atomicMin(sMinR[xd],rel);
        atomicMax(sMaxR[xd],rel);
    }
}

void main(){
    int y=int(gl_WorkGroupID.y);
    if(y>=uH || uW>648) return;
    int lx=int(gl_LocalInvocationID.x);

    for(int x=lx;x<uW;x+=64){
        sMinL[x]=255u; sMaxL[x]=0u;
        sMinR[x]=255u; sMaxR[x]=0u;
    }
    memoryBarrierShared();
    barrier();

    float sL=-uOffset+uHpX;
    float sR= uOffset+uHpX;
    float fW=float(uW);
    int row=y*uW;

    for(int u=lx;u<uW-1;u+=64){
        vec4 c0=finalLdi[row+u];
        vec4 c1=finalLdi[row+u+1];
        if(max(c0.w,c1.w)<0.03) continue;
        float u0=float(u)+0.5;
        float u1=float(u+1)+0.5;
        float a0=texelFetch(uFgTex,ivec2(u,y),0).a;
        float a1=texelFetch(uFgTex,ivec2(u+1,y),0).a;
        // Foreground continuous interval projection (only where FG actually has coverage)
        if(max(a0,a1)>0.01 && abs(c1.y-c0.y)<=0.12){
            float d0=comfortableDisp(c0.y-0.5-uConvBase,uOffset);
            float d1=comfortableDisp(c1.y-0.5-uConvBase,uOffset);
            splatL(u0-sL*fW*d0,u1-sL*fW*d1,u);
            splatR(u0-sR*fW*d0,u1-sR*fW*d1,u);
        }
        // Background continuous interval projection (captures disoccluded BG zones too)
        if(abs(c1.z-c0.z)<=0.12){
            float d0=comfortableDisp(c0.z-0.5-uConvBase,uOffset);
            float d1=comfortableDisp(c1.z-0.5-uConvBase,uOffset);
            splatL(u0-sL*fW*d0,u1-sL*fW*d1,u);
            splatR(u0-sR*fW*d0,u1-sR*fW*d1,u);
        }
    }
    memoryBarrierShared();
    barrier();

    for(int x=lx;x<uW;x+=64){
        uint mnL=(sMinL[x]==255u)?0u:sMinL[x];
        uint mxL=(sMinL[x]==255u)?0u:sMaxL[x];
        uint mnR=(sMinR[x]==255u)?0u:sMinR[x];
        uint mxR=(sMinR[x]==255u)?0u:sMaxR[x];
        imageStore(uBandRange,ivec2(x,y),vec4(float(mnL),float(mxL),float(mnR),float(mxR))*(1.0/255.0));
    }
}
)glsl","buildBandRange");

        hasLdi = hasImgStore && pLdiDecompose && pLdiBgFg && pBuildBandRange && pStorePreDepth;

        ok = pTemporal && pDespike && pGuidedInitH4 && pGuidedV4AB && pBoxR2AB
          && pChromaDistBlend && pChromaBilat && pBox7Relief
          && pLipH && pLipV && pNarrowProtect && pLipProtH && pLipProtV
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
            lBox7Relief=cacheLoc(pBox7Relief,"uHalfLimit","uFgScale","uReliefGain","uSCurveGain");
            lLipH=cacheLoc(pLipH,"uDx");
            lLipV=cacheLoc(pLipV,"uDx","uDy");
            lNarrowProtect=cacheLoc(pNarrowProtect,"uRadii","uHasGuide","uNarrowGain");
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

            if(pStorePreDepth){
                lStorePreDepth=cacheLoc(pStorePreDepth);
            }
            if(hasLdi){
                lLdiDecomp.uW=glGetUniformLocation(pLdiDecompose,"uW");
                lLdiDecomp.uH=glGetUniformLocation(pLdiDecompose,"uH");
                lLdiDecomp.uDx=glGetUniformLocation(pLdiDecompose,"uDx");
                lLdiDecomp.uHasOverlay=glGetUniformLocation(pLdiDecompose,"uHasOverlay");
                lLdiDecomp.uReset=glGetUniformLocation(pLdiDecompose,"uReset");
                lLdiDecomp.uHasFlow=glGetUniformLocation(pLdiDecompose,"uHasFlow");
                lLdiDecomp.uHasFwdFlow=glGetUniformLocation(pLdiDecompose,"uHasFwdFlow");
                lLdiDecomp.uOverlayMask=glGetUniformLocation(pLdiDecompose,"uOverlayMask");
                lLdiDecomp.uRevFlow=glGetUniformLocation(pLdiDecompose,"uRevFlow");
                lLdiDecomp.uFwdFlow=glGetUniformLocation(pLdiDecompose,"uFwdFlow");

                lLdiBgFg.uW=glGetUniformLocation(pLdiBgFg,"uW");
                lLdiBgFg.uH=glGetUniformLocation(pLdiBgFg,"uH");
                lLdiBgFg.uHasOverlay=glGetUniformLocation(pLdiBgFg,"uHasOverlay");
                lLdiBgFg.uReset=glGetUniformLocation(pLdiBgFg,"uReset");
                lLdiBgFg.uHasFlow=glGetUniformLocation(pLdiBgFg,"uHasFlow");
                lLdiBgFg.uHasFwdFlow=glGetUniformLocation(pLdiBgFg,"uHasFwdFlow");
                lLdiBgFg.uGuide=glGetUniformLocation(pLdiBgFg,"uGuide");
                lLdiBgFg.uOverlayMask=glGetUniformLocation(pLdiBgFg,"uOverlayMask");
                lLdiBgFg.uRevFlow=glGetUniformLocation(pLdiBgFg,"uRevFlow");
                lLdiBgFg.uFwdFlow=glGetUniformLocation(pLdiBgFg,"uFwdFlow");
                lLdiBgFg.uFutCount=glGetUniformLocation(pLdiBgFg,"uFutCount");
                lLdiBgFg.uFutFlowMask=glGetUniformLocation(pLdiBgFg,"uFutFlowMask");
                for(int j=0;j<3;++j){
                    char nm[24];
                    std::snprintf(nm,sizeof(nm),"uFutGuide%d",j);
                    lLdiBgFg.uFutGuide[j]=glGetUniformLocation(pLdiBgFg,nm);
                    std::snprintf(nm,sizeof(nm),"uFutDepth%d",j);
                    lLdiBgFg.uFutDepth[j]=glGetUniformLocation(pLdiBgFg,nm);
                    std::snprintf(nm,sizeof(nm),"uFutFlow%d",j);
                    lLdiBgFg.uFutFlow[j]=glGetUniformLocation(pLdiBgFg,nm);
                }

                lBandRange.uW=glGetUniformLocation(pBuildBandRange,"uW");
                lBandRange.uH=glGetUniformLocation(pBuildBandRange,"uH");
                lBandRange.uOffset=glGetUniformLocation(pBuildBandRange,"uOffset");
                lBandRange.uConvBase=glGetUniformLocation(pBuildBandRange,"uConvBase");
                lBandRange.uHpX=glGetUniformLocation(pBuildBandRange,"uHpX");
                lBandRange.uFgTex=glGetUniformLocation(pBuildBandRange,"uFgTex");
            }
        }
        LOGI("DisparityGpu init %s (GLES %d.%d, GPU temporal=ON, imgStore=%s, LDI=%s)",
             ok?"OK":"FAILED",maj,min,hasImgStore?"ON":"OFF",hasLdi?"ON":"OFF");
        return ok;
    }

    bool ensureLdiSize(int w,int h){
        if(w==ldiAllocW&&h==ldiAllocH) return true;
        while(glGetError()!=GL_NO_ERROR){}
        ldiAllocW=w; ldiAllocH=h;
        const size_t n=size_t(w)*size_t(h);
        allocBuf(bLdiState[0],n*4*sizeof(float));
        allocBuf(bLdiState[1],n*4*sizeof(float));
        allocBuf(bLdiTmp,n*4*sizeof(float));
        allocBuf(bBgPoolA[0],n*4*sizeof(float));
        allocBuf(bBgPoolA[1],n*4*sizeof(float));
        allocBuf(bBgPoolB[0],n*2*sizeof(float));
        allocBuf(bBgPoolB[1],n*2*sizeof(float));
        ldiSlot=0; bgPoolSlot=0; ldiHasHistory=false;
        lastRangeSerial=0;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR){
            ldiAllocW=ldiAllocH=0;
            return false;
        }
        return true;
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
        fgScaleState=1.f; fgScaleHasHistory=false;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR){
            allocW=allocH=0;
            return false;
        }
        return true;
    }

    void resetTemporal(){
        tempHasHistory=false; fgScaleState=1.f; fgScaleHasHistory=false;
        ldiHasHistory=false; lastRangeSerial=0;
    }
    void resetLdi(){ ldiHasHistory=false; lastRangeSerial=0; }

    bool run(const float* rawDepth,GLuint guideTex,GLuint outDepthTex,int w,int h,float shift,float aspect,
             const pilivr::TemporalFrameParams* temporal=nullptr,
             GLuint forward=0, GLuint reverse=0,
             bool outRgba16f=false, DisparityPreset preset=DisparityPreset::standard(),
             bool ldiEnabled=false, GLuint overlayMaskTex=0,
             GLuint outBgTex=0, GLuint outFgTex=0,
             const LdiLookaheadInputs* lookahead=nullptr){
        if(!init()||!rawDepth||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(outRgba16f&&!hasImgStore) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        if(!ensureSize(w,h)) return false;
        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const GLuint gh=(GLuint(h)+63u)/64u;
        const GLuint gw=(GLuint(w)+63u)/64u;

        // Ring-buffered orphan upload: avoids stalling CPU on in-flight GPU compute.
        const GLuint bRaw = bRawRing[rawSlot];
        rawSlot = (rawSlot + 1) % kRawSlots;
        const GLuint bOut = bOutRing[outSlot];
        outSlot = (outSlot + 1) % kOutSlots;
        bOutLast = bOut;
        const GLsizeiptr rawBytes = GLsizeiptr(size_t(w)*size_t(h)*sizeof(float));
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bRaw);
        glBufferData(GL_SHADER_STORAGE_BUFFER,rawBytes,rawDepth,GL_STREAM_DRAW);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,guideTex);

        auto bindProg=[&](GLuint p,const ProgLoc& l){
            glUseProgram(p);
            glUniform1i(l.uW,w);
            glUniform1i(l.uH,h);
            if(l.uGuide>=0) glUniform1i(l.uGuide,0);
        };

        // 0. Optional GPU Temporal Stabilizer (chroma-aware + disocclusion release)
        if(temporal && temporal->reset){
            fgScaleState=1.f;
            fgScaleHasHistory=false;
        }
        GLuint despikeSrc = bRaw;
        if(temporal && temporal->enabled){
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
            glUniform4f(lTemp.uStiff, c.baseKeep, c.flatKeep, c.deadband, c.flatDeadband);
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

        // 6. chromaBilat -> bClean (reused as refined source)
        bindProg(pChromaBilat,lChromaBilat);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bClean);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*h*aspect);
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        const float targetFg=Disparity::computeFgScale(rawDepth,w,h);
        const bool fgCut=(temporal&&(temporal->reset||temporal->sceneCut));
        fgScaleState=Disparity::smoothFgScale(targetFg,fgScaleState,fgScaleHasHistory,fgCut);
        fgScaleHasHistory=true;
        const float effFgScale=std::clamp(fgScaleState*preset.depthScale,0.35f,1.0f);

        // 7. Shared-tile 15x15 box mean + relief + S-curve + remap -> bV (upper), bOut (surf), bBoxTmp (remCopy)
        bindProg(pBox7Relief,lBox7Relief);
        glUniform1f(lBox7Relief.uExtra1,halfLimit);
        glUniform1f(lBox7Relief.uExtra2,effFgScale);
        glUniform1f(lBox7Relief.uExtra3,preset.reliefGain);
        glUniform1f(lBox7Relief.uExtra4,preset.sCurveGain);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bOut);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bBoxTmp);
        glDispatchCompute((GLuint(w)+31u)/32u,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        int rads[4];
        Disparity::narrowProtectRadii(dx,w,rads);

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

        // 9c. Adaptive bilateral narrow-foreground lift target -> bV (bBoxTmp stays untouched)
        bindProg(pNarrowProtect,lNarrowProtect);
        glUniform4i(lNarrowProtect.uExtra1,rads[0],rads[1],rads[2],rads[3]);
        glUniform1i(lNarrowProtect.uExtra2,1);
        glUniform1f(lNarrowProtect.uExtra3,Disparity::narrowLiftGainForFg(effFgScale));
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bV);
        glDispatchCompute(gw,GLuint(h),1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9d. Horizontal Lipschitz Upper on protected target (bV)
        bindProg(pLipProtH,lLipProtH);
        glUniform1f(lLipProtH.uExtra1,dx);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glDispatchCompute(gh,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9e. Vertical Lipschitz Upper + merge max(s_base, u_prot) -> bOut (+ imageStore when RGBA16F)
        const bool runLdi = ldiEnabled && hasLdi && outRgba16f && outBgTex!=0 && outFgTex!=0 && w<=648 && ensureLdiSize(w,h);
        if(outRgba16f&&hasImgStore&&!runLdi){
            bindProg(pLipProtVImg,lLipProtVImg);
            glUniform1f(lLipProtVImg.uExtra1,dx);
            glUniform1f(lLipProtVImg.uExtra2,dy);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        }else if(runLdi){
            // Compute final d_base into bOut (SSBO only; pLdiBgFg writes packed RGBA16F uLdiCtrl).
            bindProg(pLipProtV,lLipProtV);
            glUniform1f(lLipProtV.uExtra1,dx);
            glUniform1f(lLipProtV.uExtra2,dy);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glDispatchCompute(gw,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            const int prevLdiIdx = ldiSlot;
            const int curLdiIdx = ldiSlot ^ 1;
            const int prevPoolIdx = bgPoolSlot;
            const int curPoolIdx = bgPoolSlot ^ 1;
            const int ldiReset = (!ldiHasHistory || (temporal && (temporal->reset || temporal->sceneCut))) ? 1 : 0;
            const int useFlow = (reverse!=0) ? 1 : 0;
            const int useFwdFlow = (forward!=0 && reverse!=0) ? 1 : 0;
            const int hasOv = (overlayMaskTex!=0) ? 1 : 0;

            int futCount=0, futFlowMask=0;
            GLuint futGuide[3]={guideTex,guideTex,guideTex};
            GLuint futDepth[3]={guideTex,guideTex,guideTex};
            GLuint futFlow[3]={guideTex,guideTex,guideTex};
            if(lookahead && lookahead->count>0){
                const int req=std::min(3,lookahead->count);
                for(int j=0;j<req;++j){
                    if(!lookahead->guideTex[j] || !lookahead->preDepthTex[j]) break;
                    futGuide[j]=lookahead->guideTex[j];
                    futDepth[j]=lookahead->preDepthTex[j];
                    if(lookahead->fwdFlowTex[j]){
                        futFlow[j]=lookahead->fwdFlowTex[j];
                        futFlowMask|=(1<<j);
                    }
                    futCount=j+1;
                }
            }

            if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,overlayMaskTex); }
            if(useFlow){ glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,reverse); }
            if(useFwdFlow){ glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,forward); }
            for(int j=0;j<3;++j){
                glActiveTexture(GL_TEXTURE4+j); glBindTexture(GL_TEXTURE_2D,futGuide[j]);
                glActiveTexture(GL_TEXTURE7+j); glBindTexture(GL_TEXTURE_2D,futDepth[j]);
                glActiveTexture(GL_TEXTURE10+j); glBindTexture(GL_TEXTURE_2D,futFlow[j]);
            }
            glActiveTexture(GL_TEXTURE0);

            // L1: Source-space narrow-band decomposition + conflict gating + temporal geometry smoothing
            glUseProgram(pLdiDecompose);
            glUniform1i(lLdiDecomp.uW,w);
            glUniform1i(lLdiDecomp.uH,h);
            glUniform1f(lLdiDecomp.uDx,dx);
            glUniform1i(lLdiDecomp.uHasOverlay,hasOv);
            glUniform1i(lLdiDecomp.uReset,ldiReset);
            glUniform1i(lLdiDecomp.uHasFlow,useFlow);
            glUniform1i(lLdiDecomp.uHasFwdFlow,useFwdFlow);
            glUniform1i(lLdiDecomp.uOverlayMask,hasOv ? 1 : 0);
            glUniform1i(lLdiDecomp.uRevFlow,useFlow ? 2 : 0);
            glUniform1i(lLdiDecomp.uFwdFlow,useFwdFlow ? 3 : 0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiState[prevLdiIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bLdiTmp);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            // L2: Vertical coherence/feather + L1a lookahead + causal L1b pool + L2 BG fill + rim FG decontam
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,guideTex);
            glUseProgram(pLdiBgFg);
            glUniform1i(lLdiBgFg.uW,w);
            glUniform1i(lLdiBgFg.uH,h);
            glUniform1i(lLdiBgFg.uHasOverlay,hasOv);
            glUniform1i(lLdiBgFg.uReset,ldiReset);
            glUniform1i(lLdiBgFg.uHasFlow,useFlow);
            glUniform1i(lLdiBgFg.uHasFwdFlow,useFwdFlow);
            glUniform1i(lLdiBgFg.uGuide,0);
            glUniform1i(lLdiBgFg.uOverlayMask,hasOv ? 1 : 0);
            glUniform1i(lLdiBgFg.uRevFlow,useFlow ? 2 : 0);
            glUniform1i(lLdiBgFg.uFwdFlow,useFwdFlow ? 3 : 0);
            glUniform1i(lLdiBgFg.uFutCount,futCount);
            glUniform1i(lLdiBgFg.uFutFlowMask,futFlowMask);
            for(int j=0;j<3;++j){
                glUniform1i(lLdiBgFg.uFutGuide[j],4+j);
                glUniform1i(lLdiBgFg.uFutDepth[j],7+j);
                glUniform1i(lLdiBgFg.uFutFlow[j],10+j);
            }
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bLdiTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiState[curLdiIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bBgPoolA[prevPoolIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,bBgPoolB[prevPoolIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,5,bBgPoolA[curPoolIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,6,bBgPoolB[curPoolIdx]);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(1,outBgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(2,outFgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(2,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            for(int j=2;j>=0;--j){
                glActiveTexture(GL_TEXTURE10+j); glBindTexture(GL_TEXTURE_2D,0);
                glActiveTexture(GL_TEXTURE7+j); glBindTexture(GL_TEXTURE_2D,0);
                glActiveTexture(GL_TEXTURE4+j); glBindTexture(GL_TEXTURE_2D,0);
            }
            if(useFwdFlow){ glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,0); }
            if(useFlow){ glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,0); }
            if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,0); }
            glActiveTexture(GL_TEXTURE0);

            ldiSlot = curLdiIdx;
            bgPoolSlot = curPoolIdx;
            ldiHasHistory = true;
            ++ldiSerial;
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
        return true;
    }

    // Stateless remapped pre-Lipschitz depth (stages 1..7 only, bBoxTmp -> outPreDepthTex RGBA16F R).
    // Never reads or mutates temporal/fgScale/LDI/pool history or bOutLast.
    bool computePreDepth(const float* rawDepth, GLuint guideTex, GLuint outPreDepthTex,
                         int w, int h, float shift, float aspect,
                         DisparityPreset preset = DisparityPreset::standard()){
        if(!init()||!pStorePreDepth||!rawDepth||!guideTex||!outPreDepthTex||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        while(glGetError()!=GL_NO_ERROR){}
        if(!ensureSize(w,h)) return false;
        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const int savedRawSlot=rawSlot;
        const GLuint bRaw=bRawRing[rawSlot];
        rawSlot=(rawSlot+1)%kRawSlots;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bRaw);
        glBufferData(GL_SHADER_STORAGE_BUFFER,GLsizeiptr(size_t(w)*size_t(h)*sizeof(float)),rawDepth,GL_STREAM_DRAW);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,guideTex);

        auto bindProg=[&](GLuint p,const ProgLoc& l){
            glUseProgram(p);
            glUniform1i(l.uW,w);
            glUniform1i(l.uH,h);
            if(l.uGuide>=0) glUniform1i(l.uGuide,0);
        };

        // 1. despike3x3
        bindProg(pDespike,lDespike);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bRaw);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bClean);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 2. guidedInit + boxR2H (vec4) -> bVec4Tmp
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

        // 4. boxMeanR2 (vec2 a,b) -> bABTmp
        bindProg(pBoxR2AB,lBoxR2AB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bAB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bABTmp);
        glDispatchCompute((GLuint(w)+15u)/16u,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 5. chromaDist + chromaBlend -> bDRD, bV
        bindProg(pChromaDistBlend,lChromaDistBlend);
        glUniform1f(lChromaDistBlend.uExtra4,preset.chromaTrustScale);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bABTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bV);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 6. chromaBilat -> bClean
        bindProg(pChromaBilat,lChromaBilat);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bClean);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7. 15x15 box + relief + S-curve + remap -> bBoxTmp (remB); surf scratch goes to bV/bAB, never bOutRing.
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        const float targetFg=Disparity::computeFgScale(rawDepth,w,h);
        const float effFgScale=std::clamp(Disparity::smoothFgScale(targetFg,1.f,false,true)*preset.depthScale,0.35f,1.0f);
        bindProg(pBox7Relief,lBox7Relief);
        glUniform1f(lBox7Relief.uExtra1,halfLimit);
        glUniform1f(lBox7Relief.uExtra2,effFgScale);
        glUniform1f(lBox7Relief.uExtra3,preset.reliefGain);
        glUniform1f(lBox7Relief.uExtra4,preset.sCurveGain);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bAB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bBoxTmp);
        glDispatchCompute((GLuint(w)+31u)/32u,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        glUseProgram(pStorePreDepth);
        glUniform1i(lStorePreDepth.uW,w);
        glUniform1i(lStorePreDepth.uH,h);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
        glBindImageTexture(0,outPreDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        glBindTexture(GL_TEXTURE_2D,0);
        glUseProgram(0);
        rawSlot=savedRawSlot;
        return glGetError()==GL_NO_ERROR;
    }

    // L3: Build pruned L/R search window texture uBandRange (RGBA8UI) for stereo2d.
    // Cached against (outRangeTex, fgTex, ldiSerial, shift, convBase, hpX) so static frames cost 0.00 ms.
    bool buildLdiBandRange(GLuint outRangeTex,GLuint fgTex,int w,int h,float shift,float convBase,float hpX){
        if(!hasLdi||!ldiHasHistory||!outRangeTex||!fgTex||w<=0||h<=0||w>648||w!=ldiAllocW||h!=ldiAllocH) return false;
        if(!std::isfinite(shift)||shift<=0.f) return false;
        if(outRangeTex==lastRangeTex && fgTex==lastRangeFgTex && ldiSerial==lastRangeSerial && w==lastRangeW && h==lastRangeH &&
           std::abs(shift-lastRangeShift)<1e-6f && std::abs(convBase-lastRangeConv)<1e-6f &&
           std::abs(hpX-lastRangeHpX)<1e-5f){
            return true;
        }
        glUseProgram(pBuildBandRange);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,fgTex);
        glUniform1i(lBandRange.uFgTex,0);
        glUniform1i(lBandRange.uW,w);
        glUniform1i(lBandRange.uH,h);
        glUniform1f(lBandRange.uOffset,shift);
        glUniform1f(lBandRange.uConvBase,convBase);
        glUniform1f(lBandRange.uHpX,hpX);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bLdiState[ldiSlot]);
        glBindImageTexture(0,outRangeTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glDispatchCompute(1,GLuint(h),1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        glBindTexture(GL_TEXTURE_2D,0);
        glUseProgram(0);
        lastRangeTex=outRangeTex; lastRangeFgTex=fgTex; lastRangeSerial=ldiSerial;
        lastRangeW=w; lastRangeH=h;
        lastRangeShift=shift; lastRangeConv=convBase; lastRangeHpX=hpX;
        return true;
    }

    // Decoupled-cadence propagation pass: warps prevDepth into the current frame's
    // guide/flow and writes a Lipschitz surface into outDepthTex without reading or
    // mutating temporal stabilizer state or fgScaleState.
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
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));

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
        GLuint progs[]={pTemporal,pDespike,pGuidedInitH4,pGuidedV4AB,pBoxR2AB,
                        pChromaDistBlend,pChromaBilat,pBox7Relief,pLipH,pLipV,
                        pNarrowProtect,pLipProtH,pLipProtV,pLipProtVImg,
                        pDepthPropagate,pLipVImg,
                        pLdiDecompose,pLdiBgFg,pBuildBandRange,pStorePreDepth};
        for(GLuint p:progs) if(p) glDeleteProgram(p);
        for(GLuint b:bRawRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bOutRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bTempState) if(b) glDeleteBuffers(1,&b);
        if(bTempPersist) glDeleteBuffers(1,&bTempPersist);
        if(bTempOut) glDeleteBuffers(1,&bTempOut);
        for(GLuint b:bLdiState) if(b) glDeleteBuffers(1,&b);
        if(bLdiTmp) glDeleteBuffers(1,&bLdiTmp);
        for(GLuint b:bBgPoolA) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bBgPoolB) if(b) glDeleteBuffers(1,&b);
        GLuint bufs[]={bClean,bVec4,bVec4Tmp,bAB,bABTmp,bDRD,bV,bBoxTmp};
        for(GLuint b:bufs) if(b) glDeleteBuffers(1,&b);
    }
};
