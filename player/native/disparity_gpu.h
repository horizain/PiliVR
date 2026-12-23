#pragma once
#include "common.h"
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
        GLint uW=-1, uH=-1, uGuide=-1, uExtra1=-1, uExtra2=-1;
    };
    GLuint pTemporal=0;
    GLuint pDespike=0;
    GLuint pGuidedInit=0;
    GLuint pBoxR2H4=0,pBoxR2V4=0;
    GLuint pGuidedAB=0;
    GLuint pBoxR2H2=0,pBoxR2V2=0;
    GLuint pChromaDist=0,pChromaBlend=0,pChromaBilat=0;
    GLuint pBox7H=0,pBox7V=0;
    GLuint pReliefRemap=0;
    GLuint pLipH=0,pLipV=0;
    GLuint pNarrowErode=0,pNarrowProtect=0,pLipProtH=0,pLipProtV=0;
    GLuint pStoreImg=0;
    ProgLoc lStoreImg;

    ProgLoc lDespike, lGuidedInit, lBoxR2H4, lBoxR2V4, lGuidedAB, lBoxR2H2, lBoxR2V2;
    ProgLoc lChromaDist, lChromaBlend, lChromaBilat, lBox7H, lBox7V, lReliefRemap, lLipH, lLipV;
    ProgLoc lNarrowErode, lNarrowProtect, lLipProtH, lLipProtV;
    struct TempLoc {
        GLint uW=-1, uH=-1, uGuide=-1, uReset=-1;
        GLint uFlow=-1, uFwd=-1, uRev=-1;
        GLint uAffine=-1, uPhoto=-1, uStiff=-1, uDisocc=-1, uPersist=-1, uPersistMinMag=-1;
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
    GLuint bDRD=0,bV=0,bBoxTmp=0,bUpper=0;

    static GLuint compileCompute(const char* src,const char* name){
        GLuint s=glCreateShader(GL_COMPUTE_SHADER);
#ifdef PILI_DA2_E8
        if(std::strcmp(name,"temporal")==0){
            const char* nl=std::strchr(src,'\n');
            const char* parts[]={"#version 310 es\n#define DA2_FLOW 1\n",nl?nl+1:src};
            glShaderSource(s,2,parts,nullptr);
        }else
#endif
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

        // 2. guidedInit: clean(0) + guideTex -> vec4(L, p, L*L, L*p)(1)
        pGuidedInit=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InP { float pBuf[]; };
layout(std430,binding=1) writeonly buffer OutV4 { vec4 v4[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec3 rgb=texelFetch(uGuide,ivec2(x,y),0).rgb;
    float L=dot(rgb,vec3(0.2126,0.7152,0.0722));
    float p=pBuf[i];
    v4[i]=vec4(L,p,L*L,L*p);
}
)glsl","guidedInit");

        // 3a. boxMeanR2 Horizontal (vec4)
        pBoxR2H4=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { vec4 src[]; };
layout(std430,binding=1) writeonly buffer OutB { vec4 dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int row=y*uW;
    vec4 s=src[row+clamp(x-2,0,uW-1)]
          +src[row+clamp(x-1,0,uW-1)]
          +src[row+x]
          +src[row+clamp(x+1,0,uW-1)]
          +src[row+clamp(x+2,0,uW-1)];
    dst[row+x]=s*0.2;
}
)glsl","boxR2H4");

        // 3b. boxMeanR2 Vertical (vec4)
        pBoxR2V4=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { vec4 src[]; };
layout(std430,binding=1) writeonly buffer OutB { vec4 dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    vec4 s=src[clamp(y-2,0,uH-1)*uW+x]
          +src[clamp(y-1,0,uH-1)*uW+x]
          +src[y*uW+x]
          +src[clamp(y+1,0,uH-1)*uW+x]
          +src[clamp(y+2,0,uH-1)*uW+x];
    dst[y*uW+x]=s*0.2;
}
)glsl","boxR2V4");

        // 4. guidedAB: vec4(mL,mP,mLL,mLP)(0) -> vec2(a,b)(1)
        pGuidedAB=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InV4 { vec4 m[]; };
layout(std430,binding=1) writeonly buffer OutAB { vec2 ab[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec4 v=m[i];
    float mL=v.x, mP=v.y;
    float varL=max(0.0,v.z-mL*mL);
    float cov=v.w-mL*mP;
    float a=cov/(varL+0.0010);
    ab[i]=vec2(a,mP-a*mL);
}
)glsl","guidedAB");

        // 5a. boxMeanR2 Horizontal (vec2)
        pBoxR2H2=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { vec2 src[]; };
layout(std430,binding=1) writeonly buffer OutB { vec2 dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int row=y*uW;
    vec2 s=src[row+clamp(x-2,0,uW-1)]
          +src[row+clamp(x-1,0,uW-1)]
          +src[row+x]
          +src[row+clamp(x+1,0,uW-1)]
          +src[row+clamp(x+2,0,uW-1)];
    dst[row+x]=s*0.2;
}
)glsl","boxR2H2");

        // 5b. boxMeanR2 Vertical (vec2)
        pBoxR2V2=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { vec2 src[]; };
layout(std430,binding=1) writeonly buffer OutB { vec2 dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    vec2 s=src[clamp(y-2,0,uH-1)*uW+x]
          +src[clamp(y-1,0,uH-1)*uW+x]
          +src[y*uW+x]
          +src[clamp(y+1,0,uH-1)*uW+x]
          +src[clamp(y+2,0,uH-1)*uW+x];
    dst[y*uW+x]=s*0.2;
}
)glsl","boxR2V2");

        // 6a. chromaDist: guideTex -> vec2(dR, dD)(0)
        pChromaDist=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) writeonly buffer OutD { vec2 dRD[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    vec3 c=texelFetch(uGuide,ivec2(x,y),0).rgb;
    float dR=0.0;
    if(x+1<uW){
        vec3 dr=c-texelFetch(uGuide,ivec2(x+1,y),0).rgb;
        dR=dot(dr,dr);
    }
    vec3 dd=c-texelFetch(uGuide,ivec2(x,min(y+1,uH-1)),0).rgb;
    float dD=dot(dd,dd);
    dRD[y*uW+x]=vec2(dR,dD);
}
)glsl","chromaDist");

        // 6b. chromaBlend: clean(0), mAB(1), dRD(2), guideTex -> vBuf(3)
        pChromaBlend=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InP { float pBuf[]; };
layout(std430,binding=1) readonly buffer InAB { vec2 mAB[]; };
layout(std430,binding=2) readonly buffer InD { vec2 dRD[]; };
layout(std430,binding=3) writeonly buffer OutV { float vBuf[]; };
uniform sampler2D uGuide;
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec3 rgb=texelFetch(uGuide,ivec2(x,y),0).rgb;
    float L=dot(rgb,vec3(0.2126,0.7152,0.0722));
    vec2 ab=mAB[i];
    float g=clamp(ab.x*L+ab.y,0.0,1.0);
    float dL=(x>0)?dRD[i-1].x:0.0;
    float dR=dRD[i].x;
    float dU=(y>0)?dRD[(y-1)*uW+x].y:0.0;
    float dD=dRD[i].y;
    float maxE=max(max(dL,dR),max(dU,dD));
    float trust=clamp((maxE-0.035)*(1.0/0.12),0.0,1.0);
    vBuf[i]=g+trust*(pBuf[i]-g);
}
)glsl","chromaBlend");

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

        // 7a. boxMean r=7 Horizontal
        pBox7H=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { float src[]; };
layout(std430,binding=1) writeonly buffer OutB { float dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int row=y*uW;
    float s=0.0;
    for(int k=-7;k<=7;k++) s+=src[row+clamp(x+k,0,uW-1)];
    dst[row+x]=s*(1.0/15.0);
}
)glsl","box7H");

        // 7b. boxMean r=7 Vertical
        pBox7V=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InB { float src[]; };
layout(std430,binding=1) writeonly buffer OutB { float dst[]; };
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    float s=0.0;
    for(int k=-7;k<=7;k++) s+=src[clamp(y+k,0,uH-1)*uW+x];
    dst[y*uW+x]=s*(1.0/15.0);
}
)glsl","box7V");

        // 8. relief + smooth cubic S-curve + remap + clamp -> upper(2), surf(3)
        pReliefRemap=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InS { float src[]; };
layout(std430,binding=1) readonly buffer InM { float mean7[]; };
layout(std430,binding=2) writeonly buffer OutU { float upperB[]; };
layout(std430,binding=3) writeonly buffer OutD { float surfB[]; };
uniform int uW,uH;
uniform float uHalfLimit, uFgScale;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    float v=src[i];
    if(isnan(v)||isinf(v)) v=0.5;
    float m=mean7[i];
    if(isnan(m)||isinf(m)) m=v;
    float r=clamp(v+0.24*(v-m),0.0,1.0);
    float c=r-0.5;
    r=clamp(r+0.35*c*(0.25-c*c),0.0,1.0);
    float d=0.5+0.5*((r>0.0)?pow(r,1.30):0.0);
    if(d>0.5) d=0.5+(d-0.5)*uFgScale;
    d=clamp(d,0.5-uHalfLimit,0.5+uHalfLimit);
    upperB[i]=d;
    surfB[i]=d;
}
)glsl","reliefRemap");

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

        // 9c. Multi-scale 1D horizontal flat erosion (shared-memory tiled; also preserves remapped d_rem copy)
        pNarrowErode=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InRem { float inRem[]; };
layout(std430,binding=1) writeonly buffer ErodeB { vec4 erode4[]; };
layout(std430,binding=2) writeonly buffer CopyRem { float remB[]; };
uniform int uW,uH;
uniform ivec4 uRadii;
shared float sRem[144];
void main(){
    int y=int(gl_GlobalInvocationID.y);
    if(y>=uH) return;
    int rMax=uRadii.w;
    int baseX=int(gl_WorkGroupID.x)*64;
    int lx=int(gl_LocalInvocationID.x);
    int row=y*uW;
    int tileN=64+2*rMax;
    for(int idx=lx;idx<tileN;idx+=64){
        int gx=clamp(baseX+idx-rMax,0,uW-1);
        sRem[idx]=inRem[row+gx];
    }
    barrier();
    int x=baseX+lx;
    if(x>=uW) return;
    int cx=lx+rMax;
    float mn=sRem[cx];
    int i=row+x;
    remB[i]=mn;
    vec4 res=vec4(mn);
    for(int k=1;k<=rMax;k++){
        mn=min(mn,min(sRem[cx-k],sRem[cx+k]));
        if(k==uRadii.x) res.x=mn;
        if(k==uRadii.y) res.y=mn;
        if(k==uRadii.z) res.z=mn;
        if(k==uRadii.w) res.w=mn;
    }
    erode4[i]=res;
}
)glsl","narrowErode");

        // 9d. Multi-scale 1D flat dilation + top-hat narrow-foreground lift target (shared-memory tiled)
        pNarrowProtect=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) readonly buffer BaseB { float baseB[]; };
layout(std430,binding=2) readonly buffer ErodeB { vec4 erode4[]; };
layout(std430,binding=3) writeonly buffer ProtB { float protB[]; };
uniform int uW,uH;
uniform ivec4 uRadii;
shared vec4 sErode[144];
float smoothTopHat(float th){
    float t=clamp((th-0.055)*(1.0/0.075),0.0,1.0);
    return t*t*(3.0-2.0*t);
}
void main(){
    int y=int(gl_GlobalInvocationID.y);
    if(y>=uH) return;
    int rMax=uRadii.w;
    int baseX=int(gl_WorkGroupID.x)*64;
    int lx=int(gl_LocalInvocationID.x);
    int row=y*uW;
    int tileN=64+2*rMax;
    for(int idx=lx;idx<tileN;idx+=64){
        int gx=clamp(baseX+idx-rMax,0,uW-1);
        sErode[idx]=erode4[row+gx];
    }
    barrier();
    int x=baseX+lx;
    if(x>=uW) return;
    int cx=lx+rMax;
    vec4 mx=sErode[cx];
    for(int k=1;k<=rMax;k++){
        vec4 eM=max(sErode[cx-k],sErode[cx+k]);
        if(k<=uRadii.x) mx.x=max(mx.x,eM.x);
        if(k<=uRadii.y) mx.y=max(mx.y,eM.y);
        if(k<=uRadii.z) mx.z=max(mx.z,eM.z);
        mx.w=max(mx.w,eM.w);
    }
    int i=row+x;
    float d=remB[i];
    float alpha=0.25*(smoothTopHat(max(0.0,d-mx.x))
                     +smoothTopHat(max(0.0,d-mx.y))
                     +smoothTopHat(max(0.0,d-mx.z))
                     +smoothTopHat(max(0.0,d-mx.w)));
    float sb=baseB[i];
    protB[i]=sb+alpha*max(0.0,d-sb);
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

        // 9f. Vertical Lipschitz Upper + merge max(s_base, u_prot) with border clamp
        pLipProtV=compileCompute(R"glsl(#version 310 es
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) buffer ProtB { float protB[]; };
layout(std430,binding=1) buffer SurfB { float surfB[]; };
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
    for(int y=uH-2;y>=0;y--){
        int i=y*uW+x;
        u=max(protB[i],u-uDy);
        protB[i]=u;
        surfB[i]=clamp(max(surfB[i],u),0.5-room,0.5+room);
    }
}
)glsl","lipProtV");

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
    persistBuf[i]=pState;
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
    curState[i]=vec4(outD,cy,cb,cr);
    stabD[i]=outD;
}
)glsl","temporal");

        ok = pTemporal && pDespike && pGuidedInit && pBoxR2H4 && pBoxR2V4 && pGuidedAB
          && pBoxR2H2 && pBoxR2V2 && pChromaDist && pChromaBlend && pChromaBilat
          && pBox7H && pBox7V && pReliefRemap && pLipH && pLipV
          && pNarrowErode && pNarrowProtect && pLipProtH && pLipProtV;
        if(ok){
            auto cacheLoc=[](GLuint p,const char* e1=nullptr,const char* e2=nullptr){
                ProgLoc l;
                l.uW=glGetUniformLocation(p,"uW");
                l.uH=glGetUniformLocation(p,"uH");
                l.uGuide=glGetUniformLocation(p,"uGuide");
                if(e1) l.uExtra1=glGetUniformLocation(p,e1);
                if(e2) l.uExtra2=glGetUniformLocation(p,e2);
                return l;
            };
            lDespike=cacheLoc(pDespike);
            lGuidedInit=cacheLoc(pGuidedInit);
            lBoxR2H4=cacheLoc(pBoxR2H4);
            lBoxR2V4=cacheLoc(pBoxR2V4);
            lGuidedAB=cacheLoc(pGuidedAB);
            lBoxR2H2=cacheLoc(pBoxR2H2);
            lBoxR2V2=cacheLoc(pBoxR2V2);
            lChromaDist=cacheLoc(pChromaDist);
            lChromaBlend=cacheLoc(pChromaBlend);
            lChromaBilat=cacheLoc(pChromaBilat);
            lBox7H=cacheLoc(pBox7H);
            lBox7V=cacheLoc(pBox7V);
            lReliefRemap=cacheLoc(pReliefRemap,"uHalfLimit","uFgScale");
            lLipH=cacheLoc(pLipH,"uDx");
            lLipV=cacheLoc(pLipV,"uDx","uDy");
            lNarrowErode=cacheLoc(pNarrowErode,"uRadii");
            lNarrowProtect=cacheLoc(pNarrowProtect,"uRadii");
            lLipProtH=cacheLoc(pLipProtH,"uDx");
            lLipProtV=cacheLoc(pLipProtV,"uDx","uDy");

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

            // Pure compute imageStore (SSBO -> GL_RGBA16F image2D): avoids both
            // Adreno's synchronous PBO unpack stall on non-aligned widths (e.g. 518)
            // and TBDR fragment-SSBO coherency artifacts.
            pStoreImg=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer SurfB { float surfB[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uOutImg;
uniform int uW,uH;
void main(){
    int x=int(gl_GlobalInvocationID.x), y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    imageStore(uOutImg, ivec2(x,y), vec4(surfB[y*uW+x],0.0,0.0,1.0));
}
)glsl","storeImg");
            if(pStoreImg) lStoreImg=cacheLoc(pStoreImg);
        }
        LOGI("DisparityGpu init %s (GLES %d.%d, GPU temporal=ON, imgStore=%s)",ok?"OK":"FAILED",maj,min,pStoreImg?"ON":"OFF");
        return ok;
    }

    void ensureSize(int w,int h){
        if(w==allocW&&h==allocH) return;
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
        allocBuf(bUpper,n*sizeof(float));
        allocBuf(bTempState[0],n*4*sizeof(float));
        allocBuf(bTempState[1],n*4*sizeof(float));
        allocBuf(bTempPersist,n*sizeof(float));
        allocBuf(bTempOut,n*sizeof(float));
        tempSlot=0; tempHasHistory=false;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
    }

    void resetTemporal(){ tempHasHistory=false; }

    bool run(const float* rawDepth,GLuint guideTex,GLuint outDepthTex,int w,int h,float shift,float aspect,
             const pilivr::TemporalFrameParams* temporal=nullptr,
             [[maybe_unused]] GLuint forward=0, [[maybe_unused]] GLuint reverse=0,
             bool outRgba16f=false){
        if(!init()||!rawDepth||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        ensureSize(w,h);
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

        // 2. guidedInit
        bindProg(pGuidedInit,lGuidedInit);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bVec4);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 3. boxMeanR2 (vec4)
        bindProg(pBoxR2H4,lBoxR2H4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bVec4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bVec4Tmp);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        bindProg(pBoxR2V4,lBoxR2V4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bVec4Tmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bVec4);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 4. guidedAB
        bindProg(pGuidedAB,lGuidedAB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bVec4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bAB);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 5. boxMeanR2 (vec2)
        bindProg(pBoxR2H2,lBoxR2H2);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bAB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bABTmp);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        bindProg(pBoxR2V2,lBoxR2V2);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bABTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bAB);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 6a. chromaDist
        bindProg(pChromaDist,lChromaDist);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bDRD);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 6b. chromaBlend
        bindProg(pChromaBlend,lChromaBlend);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bAB);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bV);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 6c. chromaBilat -> bClean (reused as refined source)
        bindProg(pChromaBilat,lChromaBilat);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bClean);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7. boxMean r=7 -> bBoxTmp -> bUpper (mean7)
        bindProg(pBox7H,lBox7H);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bBoxTmp);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        bindProg(pBox7V,lBox7V);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bUpper);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 8. relief + S-curve + remap + clamp -> bV (upper), bOut (surf)
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*h*aspect);
        const float halfLimit=std::min(.5f,.045f/std::max(shift,1.e-6f));
        const float fgScale=Disparity::computeFgScale(rawDepth,w,h);

        bindProg(pReliefRemap,lReliefRemap);
        glUniform1f(lReliefRemap.uExtra1,halfLimit);
        glUniform1f(lReliefRemap.uExtra2,fgScale);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bUpper);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bOut);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 8b. Multi-scale 1D flat erosion + copy remapped depth into bBoxTmp
        // (keeps bClean/bUpper intact and runs before pLipH modifies bV).
        int rads[4];
        Disparity::narrowProtectRadii(dx,w,rads);
        bindProg(pNarrowErode,lNarrowErode);
        glUniform4i(lNarrowErode.uExtra1,rads[0],rads[1],rads[2],rads[3]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bVec4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bBoxTmp);
        glDispatchCompute(gw,GLuint(h),1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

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

        // 9c. Multi-scale 1D flat dilation + top-hat narrow-foreground lift target -> bV
        bindProg(pNarrowProtect,lNarrowProtect);
        glUniform4i(lNarrowProtect.uExtra1,rads[0],rads[1],rads[2],rads[3]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bVec4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bV);
        glDispatchCompute(gw,GLuint(h),1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9d. Horizontal Lipschitz Upper on protected target (bV)
        bindProg(pLipProtH,lLipProtH);
        glUniform1f(lLipProtH.uExtra1,dx);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glDispatchCompute(gh,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 9e. Vertical Lipschitz Upper + merge max(s_base, u_prot) -> bOut
        bindProg(pLipProtV,lLipProtV);
        glUniform1f(lLipProtV.uExtra1,dx);
        glUniform1f(lLipProtV.uExtra2,dy);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bOut);
        glDispatchCompute(gw,1,1);
        glMemoryBarrier(GL_PIXEL_BUFFER_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);

        if(outRgba16f&&pStoreImg){
            bindProg(pStoreImg,lStoreImg);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bOut);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        }else{
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,bOut);
            glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RED,GL_FLOAT,nullptr);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        }
        return true;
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
        GLuint progs[]={pTemporal,pDespike,pGuidedInit,pBoxR2H4,pBoxR2V4,pGuidedAB,pBoxR2H2,pBoxR2V2,
                        pChromaDist,pChromaBlend,pChromaBilat,pBox7H,pBox7V,pReliefRemap,pLipH,pLipV,
                        pNarrowErode,pNarrowProtect,pLipProtH,pLipProtV,pStoreImg};
        for(GLuint p:progs) if(p) glDeleteProgram(p);
        for(GLuint b:bRawRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bOutRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bTempState) if(b) glDeleteBuffers(1,&b);
        if(bTempPersist) glDeleteBuffers(1,&bTempPersist);
        if(bTempOut) glDeleteBuffers(1,&bTempOut);
        GLuint bufs[]={bClean,bVec4,bVec4Tmp,bAB,bABTmp,bDRD,bV,bBoxTmp,bUpper};
        for(GLuint b:bufs) if(b) glDeleteBuffers(1,&b);
    }
};
