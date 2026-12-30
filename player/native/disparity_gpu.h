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
struct LdiLookaheadInputs {
    int count = 0; // 0..3 future VOD frames (0 for Live / warm-up / cut-truncated)
    GLuint guideTex[3]{};    // 518x294 RGBA8 future guides (t+1, t+2, t+3)
    GLuint preDepthTex[3]{}; // 518x294 RGBA16F (R = remapped pre-Lipschitz depth from computePreDepth)
    GLuint fwdFlowTex[3]{};  // 120x67 RGBA16F QCOM forward flow (t->t+1, t+1->t+2, t+2->t+3; 0 allowed -> static)
    GLuint revFlowTex[3]{};  // 120x67 RGBA16F QCOM reverse flow of future frames (t+1->t, etc; 0 allowed -> FB check off)
    GLuint overlayMaskTex[3]{}; // optional future overlay masks (t+1..t+3, 0 allowed)
    bool requireFlow = false;   // when true, missing fwdFlowTex[j] stops L1a chain (valid=0) instead of static identity
};

struct LdiStats {
    uint32_t activeBandPx = 0;       // 518x294 depth pixels with band_conf >= 0.03
    uint32_t conflictFallbackPx = 0; // 518x294 pixels forced to paired fallback by 3-layer conflict
    uint32_t activeTiles = 0;        // 32x32 color-grid tiles dispatched via glDispatchComputeIndirect
    uint32_t totalTiles = 0;         // total 32x32 tiles covering colorW x colorH
    uint32_t occPx = 0;              // occluded color pixels filled
    uint32_t l1aHits = 0;            // filled from VOD future lookahead (L1a)
    uint32_t l1bHits = 0;            // filled from BG-locked causal pool (L1b)
    uint32_t l2Hits = 0;             // filled from L2 horizontal continuation
    uint32_t bgAffineTier = 0;       // 0=Identity, 1=Translation, 2=Affine
};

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
    GLuint pTemporal=0,pSurfaceHistory=0;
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
    GLuint pLdiDecompose=0,pLdiVertCtrl=0,pUpdateBgPool=0,pBuildActiveTiles=0,pLdiBgFgSparse=0;
    GLuint pFitBgAffine=0,pBuildBandRange=0,pClearLdiOut=0;
    GLuint pStorePreDepth=0;
    GLuint pMidDepthInterp=0,pScaleMidAffine=0;
    bool hasImgStore=false;
    bool hasLdi=false;

    ProgLoc lDespike, lGuidedInitH4, lGuidedV4AB, lBoxR2AB;
    ProgLoc lChromaDistBlend, lChromaBilat, lBox7Relief, lLipH, lLipV, lStorePreDepth;
    ProgLoc lCameraDepth;
    ProgLoc lSeed, lReconstruct, lShape, lNarrowProtect, lLipProtH, lLipProtV, lLipProtVImg, lLipVImg;
    struct PropLoc {
        GLint uW=-1,uH=-1,uHalfLimit=-1;
        GLint uPrevDepth=-1,uCurGuide=-1,uPrevGuide=-1,uFwd=-1,uRev=-1;
    } lProp;
    struct LdiDecompLoc {
        GLint uW=-1,uH=-1,uDx=-1,uHasOverlay=-1,uReset=-1,uHasFlow=-1,uHasFwdFlow=-1;
        GLint uShift=-1,uOverlayMask=-1,uRevFlow=-1,uFwdFlow=-1;
    } lLdiDecomp;
    struct MidInterpLoc {
        GLint uW=-1,uH=-1,uPhase=-1,uPreDepthA=-1,uPreDepthB=-1,uCtrlA=-1,uCtrlB=-1,uMidGuide=-1;
    } lMidInterp;
    struct ScaleMidAffineLoc { GLint uPhase=-1,uHasBaseAff=-1; } lScaleMidAffine;
    struct FitBgAffineLoc {
        GLint uSlot=-1,uHasFlowA=-1,uHasFlowB=-1,uUseDepthTex=-1,uHasOverlay=-1,uW=-1,uH=-1,uAllowStaticId=-1;
        GLint uFlowA=-1,uFlowB=-1,uDepthTex=-1,uOverlayMask=-1;
    } lFitBgAffine;
    struct LdiVertCtrlLoc { GLint uW=-1,uH=-1; } lLdiVertCtrl;
    struct ClearLdiOutLoc { GLint uColorW=-1,uColorH=-1; } lClearLdiOut;
    struct UpdateBgPoolLoc {
        GLint uW=-1,uH=-1,uColorW=-1,uColorH=-1,uHasOverlay=-1,uReset=-1,uHasFlow=-1;
        GLint uColorGuide=-1,uCtrlTex=-1,uOverlayMask=-1,uBgPoolColPrev=-1,uBgPoolGeomPrev=-1,uPreDepthTex=-1;
    } lUpdateBgPool;
    struct BuildActiveTilesLoc { GLint uW=-1,uH=-1,uColorW=-1,uColorH=-1,uTileW=-1,uTileH=-1,uCtrlTex=-1; } lBuildTiles;
    struct LdiBgFgSparseLoc {
        GLint uW=-1,uH=-1,uColorW=-1,uColorH=-1,uHasOverlay=-1,uHasFlow=-1,uReset=-1,uFutCount=-1,uFutOvMask=-1;
        GLint uColorGuide=-1,uCtrlTex=-1,uOverlayMask=-1,uBgPoolColPrev=-1,uBgPoolGeomPrev=-1,uPreDepthTex=-1;
        GLint uFutGuide[3]{-1,-1,-1},uFutDepth[3]{-1,-1,-1},uFutOverlay[3]{-1,-1,-1};
    } lLdiSparse;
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

    // Lazy source-space local two-layer LDI SSBOs (allocated only when ldiEnabled=true)
    GLuint bLdiState[2]{}, bLdiTmp=0;
    GLuint tBgPoolCol[2]{}, tBgPoolGeom[2]{}, tPreDepth=0;
    GLuint bActiveTiles=0, bIndirectArgs=0, bBgAffine=0, bLdiStats=0;
    GLuint bStatsCopy[2]{};
    GLsync statsFence[2]{};
    bool statsInFlight[2]{};
    int statsSlot=0;
    LdiStats lastPolledStats{};
    bool hasPolledStats=false;
    bool lastRunHadLdi=false;
    int ldiAllocW=0, ldiAllocH=0;
    int colorAllocW=0, colorAllocH=0;
    bool poolColorFresh=false;
    int ldiSlot=0, bgPoolSlot=0;
    bool ldiHasHistory=false;
    uint64_t ldiSerial=0;
    // Midpoint LDI scratch (never aliases real-frame temporal/pool/stats state)
    GLuint bMidPre=0, bMidBase=0, bMidLdiTmp=0, bMidLdiFinal=0, bMidAffine=0, tMidPreDepth=0;
    GLuint bMidStats=0;
    // Cached band-range signature to avoid redundant dispatches when depth & pose are unchanged
    GLuint lastRangeTex=0, lastRangeFgTex=0;
    uint64_t lastRangeSerial=0;
    int lastRangeW=0, lastRangeH=0;
    float lastRangeShift=-1.f, lastRangeConv=-1.f, lastRangeHpX=0.f, lastRangeRectScale=1.f;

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

        // 7+8 fused: shared-memory tiled 15x15 box mean + relief/S-curve + remap -> bV(upper), bOut(surf)
        // Global SSBO reads drop from ~30/pixel to ~4/pixel (tile halo reuse).
        pBox7Relief=compileCompute(R"glsl(#version 310 es
layout(local_size_x=32,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer InS { float src[]; };
layout(std430,binding=1) writeonly buffer OutU { float upperB[]; };
layout(std430,binding=2) writeonly buffer OutD { float surfB[]; };
layout(std430,binding=3) writeonly buffer OutRem { float remB[]; };
uniform int uW,uH;
uniform float uHalfLimit, uDepthScale;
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
    float d=0.5+0.5*((r>0.0)?pow(r,1.08):0.0);
    if(d>0.5) d=0.5+(d-0.5)*uDepthScale;
    d=clamp(d,0.5-uHalfLimit,0.5+uHalfLimit);
    upperB[i]=d;
    surfB[i]=d;
    remB[i]=d;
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

        // 8. Local width budget. See Disparity::reconstructRow. Preserve
        // the original mask for optional full LDI and lookahead.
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
uniform float uShift;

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

    // Find dominant nearby depth-cliff peak in asymmetric local support.
    // Support scales with the current stereo shift so Enhanced mode locks onto
    // silhouette cliffs without pushing the LDI seam deep into curved bodies.
    int rFg = clamp(int(ceil(uShift * 0.32 * float(uW))) + 2, 7, 11);
    int rBg = clamp(rFg + 2, 9, 13);
    // Scoring by (contrast - 0.010*dist) + plateau flatness prevents weak ramp shoulders
    // on curved limbs from hijacking the real silhouette cliff.
    float bestScore=-1.0;
    float bestDist=100.0;
    float bestNear=dPre;
    float bestFar=dPre;
    float bestContrast=0.0;
    for(int oy=-2;oy<=2;++oy){
        int maxOx=(oy==0)?rBg:((abs(oy)==1)?min(rBg,8):4);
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
            float score=contrast-0.010*dist;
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
    if(bestDist<=float(rBg) && bestContrast>=0.060){
        bool isFgSide=(dPre > 0.5*(bestNear+bestFar));
        float maxDist=isFgSide ? float(rFg) : float(rBg);
        if(bestDist<=maxDist){
            // Source-space 3-layer crossing conflict gate -> symmetric paired fallback.
            // Detects a true third plateau strictly between [bestFar, bestNear] across
            // +-9 px, plus an outside third layer restricted to +-5 px (so an arm 7-9 px
            // away from the torso never falsely aborts LDI).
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
                // Preserve real 3D foreground curvature and rejoin dBase strictly
                // BEFORE conf starts tapering at maxDist-2.5 so mix(baseUv, ldiCol, wLdi)
                // never blends two horizontally misaligned edges (zero seam tearing).
                if(!isFgSide){
                    float bgClean=mix(bestFar,min(dPre,bestFar+0.020),ldiSmooth(2.0,4.5,bestDist));
                    dBg=mix(bgClean,dBase,ldiSmooth(float(rBg)-2.4,float(rBg)-0.2,bestDist));
                    dFg=bestNear;
                }else{
                    float fgRelief=mix(bestNear,max(dPre,bestNear-0.025),ldiSmooth(1.5,3.5,bestDist));
                    float fgJoin=ldiSmooth(2.0,max(2.5,float(rFg)-2.4),bestDist);
                    dFg=mix(fgRelief,dBase,fgJoin);
                    dBg=bestFar;
                }
                float taper=1.0-ldiSmooth(maxDist-2.4,maxDist,bestDist);
                float cConf=ldiSmooth(0.060,0.130,bestContrast);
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
                dFg=mix(dFg,prev.y,0.45*wFg);
                dBg=mix(dBg,prev.z,0.45*wBg);
                conf=mix(conf,prev.w,0.40*min(wFg,wBg));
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
    curLdi[i]=vec4(dBase,dFg,dBg,conflict ? -1.0 : conf);
}
)glsl","ldiDecompose");

        // L0. BG-locked 6-DOF affine solver (1 workgroup of 256 threads): estimates background
        // motion robust to moving foreground outliers and FB-inconsistent blocks.
        // Slot 0: cur->prev reverse BG affine (L1b). Slots 1..3: t->t+1, t+1->t+2, t+2->t+3 (L1a).
        // Stores normalized UV [0,1]^2 mapping in affA[k]=(a00,a01,tx,a10), affB[k]=(a11,ty,valid,tier).
        pFitBgAffine=compileCompute(R"glsl(#version 310 es
layout(local_size_x=256,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RemB { float remB[]; };
layout(std430,binding=1) buffer BgAffineB { vec4 affA[4]; vec4 affB[4]; };
layout(std430,binding=2) buffer LdiStatsB { uint stats[9]; };
uniform highp sampler2D uFlowA;
uniform highp sampler2D uFlowB;
uniform highp sampler2D uDepthTex;
uniform highp sampler2D uOverlayMask;
uniform int uSlot,uHasFlowA,uHasFlowB,uUseDepthTex,uHasOverlay,uW,uH,uAllowStaticId;

shared float sRed[256];
shared vec3 sCx, sCy;
shared float sMeanX, sMeanY, sCnt, sP55, sSeedX, sSeedY;
shared uint sHistD[64];
shared uint sHistX[128], sHistY[128];

float reduceSum(float v){
    uint lid=gl_LocalInvocationIndex;
    sRed[lid]=v;
    barrier();
    for(uint s=128u;s>0u;s>>=1u){
        if(lid<s) sRed[lid]+=sRed[lid+s];
        barrier();
    }
    float r=sRed[0];
    barrier();
    return r;
}

bool sampleBlockGeom(ivec2 fDim,int b,out float u,out float v,out float d,out float dGrad){
    int bx=b%fDim.x, by=b/fDim.x;
    u=(float(bx)+0.5)/float(fDim.x);
    v=(float(by)+0.5)/float(fDim.y);
    d=0.5; dGrad=0.0;
    if(uHasOverlay!=0 && textureLod(uOverlayMask,vec2(u,v),0.0).r>=0.5) return false;
    if(uUseDepthTex!=0){
        vec2 tx=1.0/vec2(textureSize(uDepthTex,0));
        vec2 uv=vec2(u,v);
        d=textureLod(uDepthTex,uv,0.0).r;
        float dL=textureLod(uDepthTex,uv-vec2(tx.x,0.0),0.0).r;
        float dR=textureLod(uDepthTex,uv+vec2(tx.x,0.0),0.0).r;
        float dU=textureLod(uDepthTex,uv-vec2(0.0,tx.y),0.0).r;
        float dD=textureLod(uDepthTex,uv+vec2(0.0,tx.y),0.0).r;
        dGrad=max(max(abs(d-dL),abs(d-dR)),max(abs(d-dU),abs(d-dD)));
    }else{
        int ix=clamp(int(u*float(uW)),0,uW-1);
        int iy=clamp(int(v*float(uH)),0,uH-1);
        d=remB[iy*uW+ix];
        float dL=remB[iy*uW+max(ix-1,0)];
        float dR=remB[iy*uW+min(ix+1,uW-1)];
        float dU=remB[max(iy-1,0)*uW+ix];
        float dD=remB[min(iy+1,uH-1)*uW+ix];
        dGrad=max(max(abs(d-dL),abs(d-dR)),max(abs(d-dU),abs(d-dD)));
    }
    if(isnan(d)||isinf(d)) return false;
    return true;
}

bool blockBase(ivec2 fDim,int b,out vec2 fA,out float u,out float v,out float d,out float dGrad){
    int bx=b%fDim.x, by=b/fDim.x;
    fA=vec2(0.0);
    if(!sampleBlockGeom(fDim,b,u,v,d,dGrad)) return false;
    vec2 fa=texelFetch(uFlowA,ivec2(bx,by),0).rg;
    if(any(isnan(fa))||any(isinf(fa))||max(abs(fa.x),abs(fa.y))>96.0) return false;
    fA=fa;
    if(uHasFlowB!=0){
        vec2 uvB=vec2(u,v)+fA/vec2(960.0,536.0);
        if(uvB.x<0.0||uvB.x>1.0||uvB.y<0.0||uvB.y>1.0) return false;
        vec2 fB=textureLod(uFlowB,uvB,0.0).rg;
        if(any(isnan(fB))||any(isinf(fB))) return false;
        float fbErr=length(fA+fB);
        float mag=length(fA)+length(fB);
        if(fbErr>2.2+0.10*mag) return false;
    }
    return true;
}

void main(){
    uint lid=gl_LocalInvocationIndex;
    if(lid<64u) sHistD[lid]=0u;
    if(lid<128u){ sHistX[lid]=0u; sHistY[lid]=0u; }
    ivec2 fDim=textureSize(uFlowA,0);
    if(uHasFlowA==0 || fDim.x<=0 || fDim.y<=0){
        if(lid==0u){
            float valid=(uAllowStaticId!=0)?1.0:0.0;
            affA[uSlot]=vec4(1.0,0.0,0.0,0.0);
            affB[uSlot]=vec4(1.0,0.0,valid,0.0);
            if(uSlot==0) stats[8]=0u;
        }
        return;
    }
    barrier();
    int n=fDim.x*fDim.y;

    // Pass 1a: p55 depth baseline via 64-bin shared histogram over all non-overlay finite depth blocks.
    for(int b=int(lid);b<n;b+=256){
        float u,v,d,dG;
        if(sampleBlockGeom(fDim,b,u,v,d,dG)){
            uint bin=uint(clamp(int(floor(d*64.0)),0,63));
            atomicAdd(sHistD[bin],1u);
        }
    }
    barrier();
    if(lid==0u){
        uint totD=0u;
        for(int i=0;i<64;++i) totD+=sHistD[i];
        float p55=0.5;
        if(totD>0u){
            uint targetRank=uint(floor(0.55*float(totD-1u)));
            uint cum=0u;
            for(int i=0;i<64;++i){
                cum+=sHistD[i];
                if(cum>targetRank){ p55=(float(i)+0.5)*(1.0/64.0); break; }
            }
        }
        sP55=p55;
    }
    barrier();
    float sP55Local=sP55;

    // Pass 1b: robust flow histogram (1-px bins over [-64,+63]) for 50%-breakdown median/mode seed.
    float cntF=0.0;
    for(int b=int(lid);b<n;b+=256){
        vec2 fA; float u,v,d,dG;
        if(blockBase(fDim,b,fA,u,v,d,dG) && d<=sP55Local+0.045 && dG<=0.022){
            uint binX=uint(clamp(int(floor(fA.x))+64,0,127));
            uint binY=uint(clamp(int(floor(fA.y))+64,0,127));
            atomicAdd(sHistX[binX],1u);
            atomicAdd(sHistY[binY],1u);
            cntF+=1.0;
        }
    }
    float nF=reduceSum(cntF);
    if(lid==0u){
        float tx0=0.0, ty0=0.0;
        if(nF>0.0){
            uint total=uint(nF+0.5);
            uint halfCnt=(total+1u)/2u;
            uint cumX=0u, cumY=0u;
            int medX=64, medY=64;
            bool gotX=false, gotY=false;
            for(int i=0;i<128;++i){
                cumX+=sHistX[i];
                cumY+=sHistY[i];
                if(!gotX && cumX>=halfCnt){ medX=i; gotX=true; }
                if(!gotY && cumY>=halfCnt){ medY=i; gotY=true; }
            }
            int supMedX=0, supMedY=0;
            for(int k=max(0,medX-2);k<=min(127,medX+2);++k) supMedX+=int(sHistX[k]);
            for(int k=max(0,medY-2);k<=min(127,medY+2);++k) supMedY+=int(sHistY[k]);
            int pkX=medX, pkY=medY, bestSupX=-1, bestSupY=-1;
            for(int c=0;c<128;++c){
                int sx=0, sy=0;
                for(int k=max(0,c-2);k<=min(127,c+2);++k){ sx+=int(sHistX[k]); sy+=int(sHistY[k]); }
                if(sx>bestSupX){ bestSupX=sx; pkX=c; }
                if(sy>bestSupY){ bestSupY=sy; pkY=c; }
            }
            int seedX=(bestSupX>supMedX)?pkX:medX;
            int seedY=(bestSupY>supMedY)?pkY:medY;
            tx0=float(seedX-64);
            ty0=float(seedY-64);
        }
        sSeedX=tx0;
        sSeedY=ty0;
    }
    barrier();
    float tx0=sSeedX, ty0=sSeedY;

    // Pass 2: flow-inlier normal equations around (tx0, ty0) within 3.5 px.
    float a0=0.0,a1=0.0,a2=0.0,a3=0.0,a4=0.0,a5=0.0,a6=0.0;
    float a7=0.0,a8=0.0,a9=0.0,a10=0.0,a11=0.0;
    for(int b=int(lid);b<n;b+=256){
        vec2 fA; float u,v,d,dG;
        if(!blockBase(fDim,b,fA,u,v,d,dG)) continue;
        if(d>sP55Local+0.045 || dG>0.022) continue;
        vec2 df=fA-vec2(tx0,ty0);
        if(dot(df,df)>12.25) continue;
        float du=u-0.5, dv=v-0.5;
        a0+=1.0; a1+=fA.x; a2+=fA.y;
        a3+=du*du; a4+=du*dv; a5+=du;
        a6+=dv*dv; a7+=dv;
        a8+=fA.x*du; a9+=fA.x*dv;
        a10+=fA.y*du; a11+=fA.y*dv;
    }
    float r0=reduceSum(a0), r1=reduceSum(a1), r2=reduceSum(a2), r3=reduceSum(a3);
    float r4=reduceSum(a4), r5=reduceSum(a5), r6=reduceSum(a6), r7=reduceSum(a7);
    float r8=reduceSum(a8), r9=reduceSum(a9), r10=reduceSum(a10), r11=reduceSum(a11);

    if(lid==0u){
        float S11=r0, sumFx=r1, sumFy=r2, Sxx=r3, Sxy=r4, Sx1=r5, Syy=r6, Sy1=r7;
        float Rfx1=r8, Rfx2=r9, Rfy1=r10, Rfy2=r11;
        float detM=S11*(Sxx*Syy-Sxy*Sxy)-Sx1*(Sx1*Syy-Sxy*Sy1)+Sy1*(Sx1*Sxy-Sxx*Sy1);
        float bx0=0.0,bx1=0.0,bx2=0.0, by0=0.0,by1=0.0,by2=0.0;
        if(r0>0.0){ bx0=sumFx/r0; by0=sumFy/r0; }
        if(abs(detM)>1e-4*max(S11*Sxx*Syy,1.0) && r0>=4.0){
            float d0x=sumFx*(Sxx*Syy-Sxy*Sxy)-Sx1*(Rfx1*Syy-Sxy*Rfx2)+Sy1*(Rfx1*Sxy-Sxx*Rfx2);
            float d1x=S11*(Rfx1*Syy-Sxy*Rfx2)-sumFx*(Sx1*Syy-Sxy*Sy1)+Sy1*(Sx1*Rfx2-Rfx1*Sy1);
            float d2x=S11*(Sxx*Rfx2-Rfx1*Sxy)-Sx1*(Sx1*Rfx2-Rfx1*Sy1)+sumFx*(Sx1*Sxy-Sxx*Sy1);
            float d0y=sumFy*(Sxx*Syy-Sxy*Sxy)-Sx1*(Rfy1*Syy-Sxy*Rfy2)+Sy1*(Rfy1*Sxy-Sxx*Rfy2);
            float d1y=S11*(Rfy1*Syy-Sxy*Rfy2)-sumFy*(Sx1*Syy-Sxy*Sy1)+Sy1*(Sx1*Rfy2-Rfy1*Sy1);
            float d2y=S11*(Sxx*Rfy2-Rfy1*Sxy)-Sx1*(Sx1*Rfy2-Rfy1*Sy1)+sumFy*(Sx1*Sxy-Sxx*Sy1);
            bx0=d0x/detM; bx1=d1x/detM; bx2=d2x/detM;
            by0=d0y/detM; by1=d1y/detM; by2=d2y/detM;
        }
        sCx=vec3(bx0,bx1,bx2);
        sCy=vec3(by0,by1,by2);
        sMeanX=(r0>0.0)?(sumFx/r0):0.0;
        sMeanY=(r0>0.0)?(sumFy/r0):0.0;
        sCnt=r0;
    }
    barrier();

    // Pass 3: exact RMS residuals over the exact inlier set.
    vec3 cx=sCx, cy=sCy;
    float mx=sMeanX, my=sMeanY;
    float idE=0.0, trE=0.0, afE=0.0;
    for(int b=int(lid);b<n;b+=256){
        vec2 fA; float u,v,d,dG;
        if(!blockBase(fDim,b,fA,u,v,d,dG)) continue;
        if(d>sP55Local+0.045 || dG>0.022) continue;
        vec2 df=fA-vec2(tx0,ty0);
        if(dot(df,df)>12.25) continue;
        float du=u-0.5, dv=v-0.5;
        idE+=fA.x*fA.x+fA.y*fA.y;
        float exT=fA.x-mx, eyT=fA.y-my;
        trE+=exT*exT+eyT*eyT;
        float exA=fA.x-(cx.x+cx.y*du+cx.z*dv);
        float eyA=fA.y-(cy.x+cy.y*du+cy.z*dv);
        afE+=exA*exA+eyA*eyA;
    }
    float tIdE=reduceSum(idE), tTrE=reduceSum(trE), tAfE=reduceSum(afE);

    if(lid==0u){
        float cnt=sCnt;
        float rmsId=sqrt(max(tIdE,0.0)/max(cnt,1.0));
        float rmsTr=sqrt(max(tTrE,0.0)/max(cnt,1.0));
        float rmsAf=sqrt(max(tAfE,0.0)/max(cnt,1.0));
        float a00=1.0,a01=0.0,tx=0.0,a10=0.0,a11=1.0,ty=0.0;
        uint tier=0u;
        if(cnt>=40.0 && rmsTr < rmsId*0.85-0.12){
            tx=sMeanX/960.0;
            ty=sMeanY/536.0;
            tier=1u;
        }
        float ca00=1.0+cx.y/960.0, ca01=cx.z/960.0;
        float ca10=cy.y/536.0, ca11=1.0+cy.z/536.0;
        float ctx=(cx.x-0.5*(cx.y+cx.z))/960.0, cty=(cy.x-0.5*(cy.y+cy.z))/536.0;
        float det=ca00*ca11-ca01*ca10;
        if(cnt>=120.0 && det>1e-6 && rmsAf < rmsTr*0.85-0.08 &&
           abs(ca00-1.0)<0.15 && abs(ca11-1.0)<0.15 && abs(ca01)<0.10 && abs(ca10)<0.10 &&
           abs(ctx)<0.25 && abs(cty)<0.25){
            a00=ca00; a01=ca01; tx=ctx;
            a10=ca10; a11=ca11; ty=cty;
            tier=2u;
        }
        float affValid=0.0;
        if(cnt>=40.0){
            affValid=(tier>=1u || rmsId<0.35)?1.0:0.5;
        }
        affA[uSlot]=vec4(a00,a01,tx,a10);
        affB[uSlot]=vec4(a11,ty,affValid,float(tier));
        if(uSlot==0) stats[8]=tier;
    }
}
)glsl","fitBgAffine");

        // L2a. 9-tap vertical silhouette coherence & band_conf feather on bLdiTmp (518x294).
        // Keeps conflict (packed w=-1) and overlay strictly at band_conf=0, writes final uLdiCtrl.
        pLdiVertCtrl=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer CurLdi { vec4 curLdi[]; };
layout(std430,binding=1) writeonly buffer FinalLdi { vec4 finalLdi[]; };
layout(std430,binding=2) buffer LdiStatsB { uint stats[9]; };
layout(std430,binding=3) readonly buffer RemB { float remB[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uCtrlImg;
layout(rgba16f,binding=1) writeonly uniform highp image2D uPreDepthImg;
uniform int uW,uH;
shared uint sAct[64];
shared uint sCfl[64];
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    uint lid=gl_LocalInvocationIndex;
    uint act=0u, cfl=0u;
    if(x<uW && y<uH){
        int i=y*uW+x;
        imageStore(uPreDepthImg,ivec2(x,y),vec4(remB[i],0.0,0.0,0.0));
        vec4 c0=curLdi[i];
        float dBase=c0.x, dFg=c0.y, dBg=c0.z, conf=c0.w;
        cfl=(conf < -0.5)?1u:0u;
        if(conf>0.0){
            float wGeom=1.0, fgAcc=dFg, bgAcc=dBg;
            float wConf=1.0, cfAcc=conf;
            const float wts[8]=float[8](0.12,0.28,0.52,0.80,0.80,0.52,0.28,0.12);
            const int dys[8]=int[8](-4,-3,-2,-1,1,2,3,4);
            for(int k=0;k<8;++k){
                int ny=y+dys[k];
                if(ny<0||ny>=uH) continue;
                vec4 cn=curLdi[ny*uW+x];
                cfAcc+=wts[k]*max(cn.w,0.0);
                wConf+=wts[k];
                if(cn.w>=0.03 && abs(cn.y-dFg)<0.055 && abs(cn.z-dBg)<0.055){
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
        }else{
            conf=0.0; dFg=dBase; dBg=dBase;
        }
        vec4 fc=vec4(dBase,dFg,dBg,conf);
        finalLdi[i]=fc;
        imageStore(uCtrlImg,ivec2(x,y),fc);
        if(conf>=0.03) act=1u;
    }
    sAct[lid]=act; sCfl[lid]=cfl;
    barrier();
    for(uint s=32u;s>0u;s>>=1u){
        if(lid<s){ sAct[lid]+=sAct[lid+s]; sCfl[lid]+=sCfl[lid+s]; }
        barrier();
    }
    if(lid==0u){
        atomicAdd(stats[0],sAct[0]);
        atomicAdd(stats[1],sCfl[0]);
    }
}
)glsl","ldiVertCtrl");

        // L2b. BG-locked causal background pool update at color resolution (colorW x colorH).
        // tBgPoolGeom stores (R=dBg, G=age, B=photoVar, A=valid).
        pUpdateBgPool=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) readonly buffer RawLdiB { vec4 rawLdi[]; };
layout(std430,binding=1) readonly buffer BgAffineB { vec4 affA[4]; vec4 affB[4]; };
layout(rgba8,binding=0) writeonly uniform highp image2D uPoolColOut;
layout(rgba16f,binding=1) writeonly uniform highp image2D uPoolGeomOut;
uniform highp sampler2D uColorGuide;
uniform highp sampler2D uCtrlTex;
uniform highp sampler2D uOverlayMask;
uniform highp sampler2D uBgPoolColPrev;
uniform highp sampler2D uBgPoolGeomPrev;
uniform highp sampler2D uPreDepthTex;
uniform int uW,uH,uColorW,uColorH,uHasOverlay,uReset,uHasFlow;

vec2 applyBg0(vec2 uv){
    vec4 a=affA[0], b=affB[0];
    return vec2(a.x*uv.x + a.y*uv.y + a.z, a.w*uv.x + b.x*uv.y + b.y);
}

vec4 sampleCtrlClean(vec2 uv){
    vec2 p=clamp(uv,vec2(0.0),vec2(1.0))*vec2(float(uW),float(uH))-0.5;
    p=clamp(p,vec2(0.0),vec2(float(uW-1),float(uH-1)));
    ivec2 i0=ivec2(floor(p));
    vec2 f=fract(p);
    ivec2 i1=min(i0+ivec2(1),ivec2(uW-1,uH-1));
    vec4 c00=texelFetch(uCtrlTex,i0,0);
    vec4 c10=texelFetch(uCtrlTex,ivec2(i1.x,i0.y),0);
    vec4 c01=texelFetch(uCtrlTex,ivec2(i0.x,i1.y),0);
    vec4 c11=texelFetch(uCtrlTex,i1,0);
    float w00=(1.0-f.x)*(1.0-f.y), w10=f.x*(1.0-f.y), w01=(1.0-f.x)*f.y, w11=f.x*f.y;
    float dBase=w00*c00.x+w10*c10.x+w01*c01.x+w11*c11.x;
    float conf=w00*c00.w+w10*c10.w+w01*c01.w+w11*c11.w;
    float aSum=0.0, fgAcc=0.0, bgAcc=0.0;
    if(c00.w>=0.03){ aSum+=w00; fgAcc+=w00*c00.y; bgAcc+=w00*c00.z; }
    if(c10.w>=0.03){ aSum+=w10; fgAcc+=w10*c10.y; bgAcc+=w10*c10.z; }
    if(c01.w>=0.03){ aSum+=w01; fgAcc+=w01*c01.y; bgAcc+=w01*c01.z; }
    if(c11.w>=0.03){ aSum+=w11; fgAcc+=w11*c11.y; bgAcc+=w11*c11.z; }
    if(aSum<1e-4) return vec4(dBase,dBase,dBase,0.0);
    return vec4(dBase,fgAcc/aSum,bgAcc/aSum,conf);
}

void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uColorW || y>=uColorH) return;
    vec2 uv=(vec2(float(x),float(y))+0.5)/vec2(float(uColorW),float(uColorH));
    vec3 curRgb=textureLod(uColorGuide,uv,0.0).rgb;
    vec4 ctrl=sampleCtrlClean(uv);
    float dFg=ctrl.y, dBg=ctrl.z, conf=ctrl.w;
    float dPre=textureLod(uPreDepthTex,uv,0.0).r;
    ivec2 dp=clamp(ivec2(uv*vec2(float(uW),float(uH))),ivec2(0),ivec2(uW-1,uH-1));
    float dL=texelFetch(uPreDepthTex,ivec2(max(dp.x-1,0),dp.y),0).r;
    float dR=texelFetch(uPreDepthTex,ivec2(min(dp.x+1,uW-1),dp.y),0).r;
    float dU=texelFetch(uPreDepthTex,ivec2(dp.x,max(dp.y-1,0)),0).r;
    float dD=texelFetch(uPreDepthTex,ivec2(dp.x,min(dp.y+1,uH-1)),0).r;
    float dGrad=max(abs(dR-dL),abs(dD-dU));
    bool isOv=(uHasOverlay!=0) && (textureLod(uOverlayMask,uv,0.0).r>=0.5);
    bool isConflict=(rawLdi[dp.y*uW+dp.x].w<-0.5);
    float alphaGeo=(conf>=0.03)?clamp((dPre-dBg)/max(dFg-dBg,0.02),0.0,1.0):0.0;
    bool isCleanVisBg=(!isOv) && !isConflict && (conf<0.03 || alphaGeo<=0.06) && (dGrad<0.022);

    float maxPoolAge=(uHasFlow!=0 && affB[0].z>0.75)?60.0:4.0;
    bool bgAffValid=(uHasFlow==0) || (affB[0].z>0.25);
    vec2 uvPrev=applyBg0(uv);
    bool inPrev=all(greaterThanEqual(uvPrev,vec2(0.0))) && all(lessThanEqual(uvPrev,vec2(1.0)));
    ivec2 pPrev=clamp(ivec2(floor(uvPrev*vec2(float(uColorW),float(uColorH)))),ivec2(0),ivec2(uColorW-1,uColorH-1));
    vec4 prevCol=inPrev?texelFetch(uBgPoolColPrev,pPrev,0):vec4(0.0);
    vec4 prevGeom=inPrev?texelFetch(uBgPoolGeomPrev,pPrev,0):vec4(0.0,1000.0,0.0,0.0);

    bool prevValid=(uReset==0) && bgAffValid && inPrev && (prevGeom.a>0.5) && (prevGeom.g<maxPoolAge) && (prevGeom.b<0.012);
    float pDiff=(prevValid && isCleanVisBg) ? length(curRgb-prevCol.rgb)*(1.0/1.73205) : 0.0;
    float newVar=prevValid ? (isCleanVisBg ? mix(prevGeom.b,pDiff*pDiff,0.30) : prevGeom.b) : 0.0;
    bool dynReject=prevValid && ((isCleanVisBg && pDiff>0.13) || prevGeom.b>0.012);

    vec4 colOut, geomOut;
    if(isCleanVisBg && !dynReject){
        float dStore=(conf>=0.03)?dBg:dPre;
        colOut=vec4(curRgb,1.0);
        geomOut=vec4(dStore,0.0,newVar,1.0);
    }else if(prevValid && !dynReject && !isOv){
        colOut=vec4(prevCol.rgb,1.0);
        geomOut=vec4(prevGeom.r,min(prevGeom.g+1.0,1000.0),newVar,1.0);
    }else{
        colOut=vec4(0.0);
        geomOut=vec4(0.0,1000.0,dynReject?max(newVar,0.02):0.0,0.0);
    }
    imageStore(uPoolColOut,ivec2(x,y),colOut);
    imageStore(uPoolGeomOut,ivec2(x,y),geomOut);
}
)glsl","updateBgPool");

        // L2c. Build compact list of active 32x32 color tiles and indirect dispatch args.
        pBuildActiveTiles=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) writeonly buffer ActiveTilesB { uvec2 activeTiles[]; };
layout(std430,binding=1) buffer IndirectB { uint indArgs[3]; };
layout(std430,binding=2) buffer LdiStatsB { uint stats[9]; };
uniform highp sampler2D uCtrlTex;
uniform int uW,uH,uColorW,uColorH,uTileW,uTileH;
void main(){
    int tx=int(gl_GlobalInvocationID.x);
    int ty=int(gl_GlobalInvocationID.y);
    if(tx==0 && ty==0) stats[3]=uint(uTileW*uTileH);
    if(tx>=uTileW || ty>=uTileH) return;
    float scaleU=float(uW)/float(uColorW), scaleV=float(uH)/float(uColorH);
    int x0=tx*32, x1=min((tx+1)*32,uColorW)-1;
    int y0=ty*32, y1=min((ty+1)*32,uColorH)-1;
    int uLo=clamp(int(floor(float(x0)*scaleU))-4,0,uW-1);
    int uHi=clamp(int(ceil(float(x1+1)*scaleU))+4,0,uW-1);
    int vLo=clamp(int(floor(float(y0)*scaleV))-4,0,uH-1);
    int vHi=clamp(int(ceil(float(y1+1)*scaleV))+4,0,uH-1);
    bool found=false;
    for(int v=vLo;v<=vHi && !found;++v){
        for(int u=uLo;u<=uHi;++u){
            if(texelFetch(uCtrlTex,ivec2(u,v),0).w>=0.03){ found=true; break; }
        }
    }
    if(found){
        uint slot=atomicAdd(indArgs[0],1u);
        activeTiles[slot]=uvec2(uint(tx),uint(ty));
        atomicAdd(stats[2],1u);
    }
}
)glsl","buildActiveTiles");

        // L2d. Sparse 32x32-tile LDI color evaluator dispatched via glDispatchComputeIndirect.
        // Evaluates L1a (BG-locked affine chained VOD lookahead), L1b (BG-locked causal pool),
        // L2 horizontal continuation, and rim-only FG decontamination at full colorW x colorH.
        pClearLdiOut=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(rgba8,binding=0) writeonly uniform highp image2D uBgOutImg;
layout(rgba8,binding=1) writeonly uniform highp image2D uFgOutImg;
uniform int uColorW,uColorH;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uColorW || y>=uColorH) return;
    imageStore(uBgOutImg,ivec2(x,y),vec4(0.0));
    imageStore(uFgOutImg,ivec2(x,y),vec4(0.0));
}
)glsl","clearLdiOut");

        pLdiBgFgSparse=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=1) readonly buffer BgAffineB { vec4 affA[4]; vec4 affB[4]; };
layout(std430,binding=2) readonly buffer ActiveTilesB { uvec2 activeTiles[]; };
layout(std430,binding=3) buffer LdiStatsB { uint stats[9]; };
layout(rgba8,binding=0) writeonly uniform highp image2D uBgImg;
layout(rgba8,binding=1) writeonly uniform highp image2D uFgImg;
uniform highp sampler2D uColorGuide;
uniform highp sampler2D uCtrlTex;
uniform highp sampler2D uOverlayMask;
uniform highp sampler2D uBgPoolColPrev;
uniform highp sampler2D uBgPoolGeomPrev;
uniform highp sampler2D uFutGuide0, uFutGuide1, uFutGuide2;
uniform highp sampler2D uFutDepth0, uFutDepth1, uFutDepth2;
uniform highp sampler2D uPreDepthTex;
uniform highp sampler2D uFutOverlay0, uFutOverlay1, uFutOverlay2;
uniform int uW,uH,uColorW,uColorH,uHasOverlay,uHasFlow,uReset,uFutCount,uFutOvMask;

shared uint sOcc[64], sL1a[64], sL1b[64], sL2[64];

float sstep(float e0,float e1,float x){
    float t=clamp((x-e0)/max(e1-e0,1e-5),0.0,1.0);
    return t*t*(3.0-2.0*t);
}

vec2 applyBg(int k,vec2 uv){
    vec4 a=affA[k], b=affB[k];
    return vec2(a.x*uv.x + a.y*uv.y + a.z, a.w*uv.x + b.x*uv.y + b.y);
}

float sampleRemB(vec2 uv){
    return textureLod(uPreDepthTex,clamp(uv,vec2(0.0),vec2(1.0)),0.0).r;
}

bool isOvAt(vec2 q){
    return (uHasOverlay!=0) && (textureLod(uOverlayMask,clamp(q,vec2(0.0),vec2(1.0)),0.0).r>=0.25);
}

vec3 sampleGuideUv(vec2 uv){
    return textureLod(uColorGuide,clamp(uv,vec2(0.0),vec2(1.0)),0.0).rgb;
}

float localAlphaAt(vec2 uv,float dFg,float dBg){
    float d=sampleRemB(uv);
    return clamp((d-dBg)/max(dFg-dBg,0.02),0.0,1.0);
}

#define PILI_L1A_TRY(J, GTEX, DTEX, OTEX) { \
    if(uFutCount>(J) && !l1aHit && l1aChainOk){ \
        if(affB[(J)+1].z<0.5){ l1aChainOk=false; } \
        else{ \
        uvFut=applyBg((J)+1,uvFut); \
        refUvFut=applyBg((J)+1,refUvFut); \
        if(all(greaterThanEqual(uvFut,vec2(0.0))) && all(lessThanEqual(uvFut,vec2(1.0)))){ \
            vec2 uvF=clamp(uvFut,vec2(0.001),vec2(0.999)); \
            bool futOv=((uFutOvMask & (1 << (J)))!=0) && (textureLod(OTEX,uvF,0.0).r>=0.25); \
            if(!futOv){ \
            float dFut=textureLod(DTEX,uvF,0.0).r; \
            float invW=1.0/float(uW), invH=1.0/float(uH); \
            float dFL=textureLod(DTEX,uvF-vec2(invW,0.0),0.0).r; \
            float dFR=textureLod(DTEX,uvF+vec2(invW,0.0),0.0).r; \
            float dFU=textureLod(DTEX,uvF-vec2(0.0,invH),0.0).r; \
            float dFD=textureLod(DTEX,uvF+vec2(0.0,invH),0.0).r; \
            float gFut=max(abs(dFR-dFL),abs(dFD-dFU)); \
            if(!isnan(dFut) && !isinf(dFut) && abs(dFut-dBg)<0.080 && dFut<=dBg+0.045 && gFut<0.035){ \
                vec2 uvRF=clamp(refUvFut,vec2(0.0),vec2(1.0)); \
                vec3 cRefFut=textureLod(GTEX,uvRF,0.0).rgb; \
                if(length(cRefFut-cRefCur)<=0.18){ \
                    l1aHit=true; \
                    l1aCol=textureLod(GTEX,uvF,0.0).rgb; \
                } \
            } \
            } \
        } \
        } \
    } \
}

vec4 sampleCtrlClean(vec2 uv){
    vec2 p=clamp(uv,vec2(0.0),vec2(1.0))*vec2(float(uW),float(uH))-0.5;
    p=clamp(p,vec2(0.0),vec2(float(uW-1),float(uH-1)));
    ivec2 i0=ivec2(floor(p));
    vec2 f=fract(p);
    ivec2 i1=min(i0+ivec2(1),ivec2(uW-1,uH-1));
    vec4 c00=texelFetch(uCtrlTex,i0,0);
    vec4 c10=texelFetch(uCtrlTex,ivec2(i1.x,i0.y),0);
    vec4 c01=texelFetch(uCtrlTex,ivec2(i0.x,i1.y),0);
    vec4 c11=texelFetch(uCtrlTex,i1,0);
    float w00=(1.0-f.x)*(1.0-f.y), w10=f.x*(1.0-f.y), w01=(1.0-f.x)*f.y, w11=f.x*f.y;
    float dBase=w00*c00.x+w10*c10.x+w01*c01.x+w11*c11.x;
    float conf=w00*c00.w+w10*c10.w+w01*c01.w+w11*c11.w;
    float aSum=0.0, fgAcc=0.0, bgAcc=0.0;
    if(c00.w>=0.03){ aSum+=w00; fgAcc+=w00*c00.y; bgAcc+=w00*c00.z; }
    if(c10.w>=0.03){ aSum+=w10; fgAcc+=w10*c10.y; bgAcc+=w10*c10.z; }
    if(c01.w>=0.03){ aSum+=w01; fgAcc+=w01*c01.y; bgAcc+=w01*c01.z; }
    if(c11.w>=0.03){ aSum+=w11; fgAcc+=w11*c11.y; bgAcc+=w11*c11.z; }
    if(aSum<1e-4) return vec4(dBase,dBase,dBase,0.0);
    return vec4(dBase,fgAcc/aSum,bgAcc/aSum,conf);
}

void main(){
    ivec2 tileXY=ivec2(activeTiles[gl_WorkGroupID.x])*32;
    ivec2 p=tileXY + ivec2(gl_WorkGroupID.yz)*8 + ivec2(gl_LocalInvocationID.xy);
    uint lid=gl_LocalInvocationIndex;
    uint nOcc=0u, nL1a=0u, nL1b=0u, nL2=0u;

    bool inB=(p.x<uColorW && p.y<uColorH);
    if(inB){
        vec2 uv=(vec2(float(p.x),float(p.y))+0.5)/vec2(float(uColorW),float(uColorH));
        vec3 curRgb=textureLod(uColorGuide,uv,0.0).rgb;
        vec4 ctrl=sampleCtrlClean(uv);
        float dBase=ctrl.x, dFg=ctrl.y, dBg=ctrl.z, conf=ctrl.w;
        float dPre=sampleRemB(uv);
        float invW=1.0/float(uW), invH=1.0/float(uH);
        float dL=sampleRemB(uv-vec2(invW,0.0)), dR=sampleRemB(uv+vec2(invW,0.0));
        float dU=sampleRemB(uv-vec2(0.0,invH)), dD=sampleRemB(uv+vec2(0.0,invH));

        if(conf<0.03){
            bool adjFg=false;
            ivec2 dp=clamp(ivec2(uv*vec2(float(uW),float(uH))),ivec2(0),ivec2(uW-1,uH-1));
            const ivec2 o8[8]=ivec2[8](ivec2(-1,0),ivec2(1,0),ivec2(0,-1),ivec2(0,1),
                                       ivec2(-2,0),ivec2(2,0),ivec2(0,-2),ivec2(0,2));
            if(!isOvAt(uv)){
                for(int k=0;k<8;++k){
                    ivec2 np=clamp(dp+o8[k],ivec2(0),ivec2(uW-1,uH-1));
                    vec4 cn=texelFetch(uCtrlTex,np,0);
                    if(cn.w>=0.03 && dPre>0.5*(cn.y+cn.z)){ adjFg=true; break; }
                }
            }
            imageStore(uBgImg,p,vec4(curRgb,0.0));
            imageStore(uFgImg,p,adjFg?vec4(curRgb,1.0):vec4(0.0));
        }else{
            float alphaGeo=clamp((dPre-dBg)/max(dFg-dBg,0.02),0.0,1.0);
            float aNbMax=max(max(localAlphaAt(uv-vec2(invW,0.0),dFg,dBg),localAlphaAt(uv+vec2(invW,0.0),dFg,dBg)),
                             max(localAlphaAt(uv-vec2(0.0,invH),dFg,dBg),localAlphaAt(uv+vec2(0.0,invH),dFg,dBg)));
            float occScore=max(alphaGeo,0.75*aNbMax);
            vec3 bgCol=curRgb;
            float fillW=0.0;
            int usedTier=0;

            bool bgAffValid=(uHasFlow==0) || (affB[0].z>0.25);
            vec2 uvPrev=applyBg(0,uv);
            bool inPrev=all(greaterThanEqual(uvPrev,vec2(0.0))) && all(lessThanEqual(uvPrev,vec2(1.0)));
            ivec2 pPrev=clamp(ivec2(floor(uvPrev*vec2(float(uColorW),float(uColorH)))),ivec2(0),ivec2(uColorW-1,uColorH-1));
            vec3 l1bCol=inPrev?texelFetch(uBgPoolColPrev,pPrev,0).rgb:vec3(0.0);
            vec4 prevGeom=inPrev?texelFetch(uBgPoolGeomPrev,pPrev,0):vec4(0.0,1000.0,0.0,0.0);
            float maxPoolAge=(uHasFlow!=0 && affB[0].z>0.75)?60.0:4.0;
            bool l1bHit=(uReset==0) && bgAffValid && inPrev && (prevGeom.a>0.5) && (prevGeom.g<=maxPoolAge) &&
                        (prevGeom.b<0.010) && (abs(prevGeom.r-dBg)<0.085) && (prevGeom.r<=dBg+0.045);
            bool dynReject=(uReset==0 && bgAffValid && prevGeom.a>0.5 && prevGeom.b>0.012);

            if(occScore>0.08){
                float occW=sstep(0.08,0.24,occScore);
                bool l1aHit=false;
                bool l1aChainOk=true;
                vec3 l1aCol=curRgb;
                if(uFutCount>0 && !dynReject && !isOvAt(uv)){
                    float invCW=1.0/float(uColorW);
                    vec2 refUv=uv;
                    bool foundRef=false;
                    for(int k=4;k<=64;k+=4){
                        vec2 uvL=uv-vec2(float(k)*invCW,0.0), uvR=uv+vec2(float(k)*invCW,0.0);
                        bool okL=(uvL.x>0.0) && !isOvAt(uvL) && (localAlphaAt(uvL,dFg,dBg)<=0.06);
                        bool okR=(uvR.x<1.0) && !isOvAt(uvR) && (localAlphaAt(uvR,dFg,dBg)<=0.06);
                        if(okL || okR){
                            refUv=(okL && (!okR || (dR-dL>=0.0)))?uvL:uvR;
                            foundRef=true;
                            break;
                        }
                    }
                    if(!foundRef) refUv=clamp(uv+vec2((uv.x>0.5)?-12.0*invCW:12.0*invCW,0.0),vec2(0.01),vec2(0.99));
                    vec3 cRefCur=sampleGuideUv(refUv);
                    vec2 uvFut=uv, refUvFut=refUv;
                    PILI_L1A_TRY(0, uFutGuide0, uFutDepth0, uFutOverlay0)
                    PILI_L1A_TRY(1, uFutGuide1, uFutDepth1, uFutOverlay1)
                    PILI_L1A_TRY(2, uFutGuide2, uFutDepth2, uFutOverlay2)
                }

                if(l1aHit){
                    bgCol=l1aCol;
                    usedTier=1;
                    fillW=occW;
                }else if(l1bHit){
                    bgCol=l1bCol;
                    usedTier=2;
                    fillW=occW;
                }else{
                    bool found=false;
                    float invCW=1.0/float(uColorW), invCH=1.0/float(uColorH);
                    // Pure background depth predicate for the L2 inpainting search:
                    // the pixel must be demonstrably on the background layer, not just
                    // un-covered (localAlphaAt alone is 0 on masked/conflict/unknown pixels).
                    vec4 ctrlHere=texelFetch(uCtrlTex,clamp(ivec2(uv*vec2(float(uW),float(uH))),ivec2(0),ivec2(uW-1,uH-1)),0);
                    bool hereConf=(ctrlHere.w>=0.03) && (ctrlHere.w<=1.0);
                    // Horizontal clean-BG search. Step 2 color pixels deeper into clean BG
                    // so foreground-contaminated rim pixels are never sampled.
                    int hitX=p.x;
                    bool goLeft=(dR-dL>=0.0);
                    int hDist=0;
                    vec3 hCol=curRgb;
                    float vertStruct=0.0;
                    for(int k=1;k<=64 && !found;++k){
                        int qL=p.x-k, qR=p.x+k;
                        vec2 candUvL=vec2((float(qL)+0.5)*invCW,uv.y);
                        vec2 candUvR=vec2((float(qR)+0.5)*invCW,uv.y);
                        bool okL=(qL>=0) && !isOvAt(candUvL) && (localAlphaAt(candUvL,dFg,dBg)<=0.06);
                        bool okR=(qR<uColorW) && !isOvAt(candUvR) && (localAlphaAt(candUvR,dFg,dBg)<=0.06);
                        if(okL || okR){
                            bool useLeft=okL && (!okR || (dR-dL>=0.0));
                            if(qL<0 && useLeft) continue;
                            if(qR>=uColorW && !useLeft) continue;
                            goLeft=useLeft;
                            hitX=useLeft?qL:qR;
                            hDist=k;
                            int hDir=goLeft?-1:1;
                            int ax=clamp(hitX+hDir*2,0,uColorW-1);
                            float axUv=(float(ax)+0.5)*invCW;
                            vec2 a0=vec2(axUv,uv.y);
                            vec2 a2=vec2((float(clamp(ax+hDir*2,0,uColorW-1))+0.5)*invCW,uv.y);
                            vec2 a4=vec2((float(clamp(ax+hDir*4,0,uColorW-1))+0.5)*invCW,uv.y);
                            vec2 a6=vec2((float(clamp(ax+hDir*6,0,uColorW-1))+0.5)*invCW,uv.y);
                            float vy1=max(uv.y-invCH,0.0), vy0=uv.y, vy3=min(uv.y+invCH,1.0);
                            if(isOvAt(a0) || isOvAt(a2) || isOvAt(a4) || isOvAt(a6)) continue;
                            if(isOvAt(vec2(a0.x,vy1)) || isOvAt(vec2(a0.x,vy3)) ||
                               isOvAt(vec2(a2.x,vy1)) || isOvAt(vec2(a2.x,vy3))) continue;
                            vec3 c1=0.25*sampleGuideUv(vec2(a0.x,vy1))+0.50*sampleGuideUv(vec2(a0.x,vy0))+0.25*sampleGuideUv(vec2(a0.x,vy3));
                            vec3 c2=0.25*sampleGuideUv(vec2(a2.x,vy1))+0.50*sampleGuideUv(vec2(a2.x,vy0))+0.25*sampleGuideUv(vec2(a2.x,vy3));
                            // Pure-BG depth gate for clean-background taps (stops FG-rim or
                            // overlay/unknown depth from bleeding into the inpainted background).
                            if(hereConf){
                                if(sampleRemB(a0)>dBg+0.045 || sampleRemB(a2)>dBg+0.045) continue;
                            }
                            // Tight anchor (preserves crisp horizontal lines)
                            vec3 hTight=0.60*c1+0.40*c2;
                            // Local background structure anisotropy: prefer vertical continuation
                            // over horizontal continuation across vertical stripes/edges.
                            int sxM2=clamp(ax+hDir*2-2,0,uColorW-1);
                            int sxP2=clamp(ax+hDir*2+2,0,uColorW-1);
                            int sx0 =clamp(ax+hDir*2,0,uColorW-1);
                            vec3 sL=sampleGuideUv(vec2((float(sxM2)+0.5)*invCW,uv.y));
                            vec3 sR=sampleGuideUv(vec2((float(sxP2)+0.5)*invCW,uv.y));
                            vec3 sU=sampleGuideUv(vec2((float(sx0)+0.5)*invCW,max(uv.y-2.0*invCH,0.0)));
                            vec3 sD=sampleGuideUv(vec2((float(sx0)+0.5)*invCW,min(uv.y+2.0*invCH,1.0)));
                            float gx2=dot(sR-sL,sR-sL);
                            float gy2=dot(sD-sU,sD-sU);
                            vertStruct=sstep(0.60,2.20,(gx2+1e-4)/(gy2+1e-4));
                            // Smooth 4-tap deep-BG anchor for vertical-stripe structure
                            vec3 hSmooth=c1;
                            int tapX1=clamp(ax+hDir*1,0,uColorW-1);
                            int tapX3=clamp(ax+hDir*3,0,uColorW-1);
                            int tapX5=clamp(ax+hDir*5,0,uColorW-1);
                            int tapX7=clamp(ax+hDir*7,0,uColorW-1);
                            vec2 t1=vec2((float(tapX1)+0.5)*invCW,uv.y);
                            vec2 t3=vec2((float(tapX3)+0.5)*invCW,uv.y);
                            vec2 t5=vec2((float(tapX5)+0.5)*invCW,uv.y);
                            vec2 t7=vec2((float(tapX7)+0.5)*invCW,uv.y);
                            if(!isOvAt(t1) && !isOvAt(t3) && !isOvAt(t5) && !isOvAt(t7) &&
                               localAlphaAt(t1,dFg,dBg)<=0.08 && localAlphaAt(t3,dFg,dBg)<=0.08 &&
                               localAlphaAt(t5,dFg,dBg)<=0.08 && localAlphaAt(t7,dFg,dBg)<=0.08 &&
                               (!hereConf || (sampleRemB(t1)<=dBg+0.045 && sampleRemB(t3)<=dBg+0.045 &&
                                              sampleRemB(t5)<=dBg+0.045 && sampleRemB(t7)<=dBg+0.045))){
                                hSmooth=0.25*(sampleGuideUv(t1)+sampleGuideUv(t3)+sampleGuideUv(t5)+sampleGuideUv(t7));
                            }
                            hCol=mix(hTight,hSmooth,0.70*vertStruct);
                            found=true;
                        }
                    }
                    // Vertical continuation search along the exact column uv.x.
                    // Runs whenever horizontal failed, or vertical structure / long horizontal gap.
                    bool vFound=false;
                    bool vUp=false, vDn=false;
                    vec3 vCol=curRgb;
                    int vDist=0;
                    float vConfBest=0.0;
                    if(!found || vertStruct>0.18 || hDist>4){
                        vec3 cUp=vec3(0.0), cDn=vec3(0.0);
                        int dUp=0, dDn=0;
                        float vConfUp=0.0, vConfDn=0.0;
                        for(int sgn=-1;sgn<=1;sgn+=2){
                            float qyHit=0.0;
                            bool hit=false;
                            for(int k=2;k<=88 && !hit;k+=2){
                                float qy=uv.y+float(sgn)*float(k)*invCH;
                                if(qy<0.0 || qy>1.0) continue;
                                vec2 candUv=vec2(uv.x,qy);
                                if(localAlphaAt(candUv,dFg,dBg)>0.06) continue;
                                if(abs(sampleRemB(candUv)-dBg)>=0.065) continue;
                                if(isOvAt(candUv)) continue;
                                if(isOvAt(candUv+vec2(-2.0*invCW,0.0)) || isOvAt(candUv+vec2(2.0*invCW,0.0))) continue;
                                vec2 candUvV=candUv+vec2(0.0,float(sgn)*2.0*invCH);
                                if(candUvV.y<0.0 || candUvV.y>1.0 || isOvAt(candUvV)) continue;
                                qyHit=qy;
                                hit=true;
                            }
                            if(!hit) continue;
                            float qyDeep=clamp(qyHit+float(sgn)*2.0*invCH,0.0,1.0);
                            if(isOvAt(vec2(uv.x,qyDeep)) || localAlphaAt(vec2(uv.x,qyDeep),dFg,dBg)>0.08) continue;
                            vec3 cHitSharp=sampleGuideUv(vec2(uv.x,qyDeep));
                            vec3 cHitBlur=0.25*sampleGuideUv(vec2(uv.x-invCW,qyDeep))+
                                          0.50*cHitSharp+
                                          0.25*sampleGuideUv(vec2(uv.x+invCW,qyDeep));
                            vec3 cHit=mix(cHitBlur,cHitSharp,vertStruct);
                            float qyRef=clamp(qyDeep+float(sgn)*3.0*invCH,0.0,1.0);
                            vec3 cRefSharp=sampleGuideUv(vec2(uv.x,qyRef));
                            vec3 cRefBlur=0.25*sampleGuideUv(vec2(uv.x-invCW,qyRef))+
                                         0.50*cRefSharp+
                                         0.25*sampleGuideUv(vec2(uv.x+invCW,qyRef));
                            vec3 cRef=mix(cRefBlur,cRefSharp,vertStruct);
                            float vErr=length(cHit-cRef);
                            float vConf=1.0-sstep(0.04,0.16,vErr);
                            if(sgn<0){ cUp=cHit; vUp=true; dUp=int(abs(qyHit-uv.y)/invCH); vConfUp=vConf; }
                            else      { cDn=cHit; vDn=true; dDn=int(abs(qyHit-uv.y)/invCH); vConfDn=vConf; }
                        }
                        if(vUp && vDn){
                            vCol=mix(cUp,cDn,float(dUp)/float(dUp+dDn));
                            vDist=min(dUp,dDn);
                            vConfBest=max(vConfUp,vConfDn);
                            vFound=true;
                        }else if(vUp){
                            vCol=cUp; vDist=dUp; vConfBest=vConfUp; vFound=true;
                        }else if(vDn){
                            vCol=cDn; vDist=dDn; vConfBest=vConfDn; vFound=true;
                        }
                    }
                    if(found && vFound){
                        float proxW=sstep(0.65,1.50,float(hDist)/max(float(vDist),1.0));
                        float wVert=clamp(max(vertStruct,proxW)*vConfBest,0.0,1.0);
                        bgCol=mix(hCol,vCol,wVert);
                    }else if(vFound){
                        bgCol=vCol;
                        found=true;
                    }else if(found){
                        bgCol=hCol;
                    }
                    if(found){
                        usedTier=3;
                        fillW=occW;
                    }else{
                        usedTier=0;
                        bgCol=curRgb;
                        fillW=0.0;
                    }
                }
            }
            imageStore(uBgImg,p,vec4(bgCol,fillW));

            vec2 grad2=vec2(dR-dL,dD-dU);
            float g2Len=length(grad2);
            vec2 nDir=(g2Len>1e-4)?(grad2/g2Len):vec2(1.0,0.0);
            float rimW=sstep(0.04,0.20,alphaGeo)*(1.0-sstep(0.70,0.88,alphaGeo));
            float alpha=sstep(0.14,0.80,alphaGeo);
            vec3 fgClean=curRgb;
            if(rimW>0.01){
                vec2 o1=vec2(nDir.x*3.0/float(uW),nDir.y*3.0/float(uH));
                vec2 o2=vec2(nDir.x*4.5/float(uW),nDir.y*4.5/float(uH));
                vec3 fRef=0.5*(sampleGuideUv(uv+o1)+sampleGuideUv(uv+o2));
                vec3 bAnc=0.5*(sampleGuideUv(uv-o1)+sampleGuideUv(uv-o2));
                vec3 bRef=mix(bAnc,bgCol,0.70*fillW);
                vec3 v=fRef-bRef;
                float v2=dot(v,v);
                float sepConf=sstep(0.014,0.055,v2);
                float aCol=(v2>1e-5)?clamp(dot(curRgb-bRef,v)/v2,0.0,1.0):alphaGeo;
                float resid=length(curRgb-mix(bRef,fRef,aCol));
                float lineConf=1.0-sstep(0.05,0.16,resid);
                float wCol=sepConf*lineConf*rimW;
                // Cleanly trim outer background halo while protecting textured interior
                // foreground pixels from collapsing into alpha=0 edge holes.
                float aFloor=mix(max(0.0,alphaGeo-0.38),max(0.52,alphaGeo-0.16),sstep(0.45,0.65,alphaGeo));
                float aSafe=clamp(aCol,aFloor,min(1.0,alphaGeo+0.38));
                float aMix=mix(alphaGeo,aSafe,wCol);
                float aLo=mix(0.12,0.24,wCol);
                float aHi=mix(0.80,0.72,wCol);
                alpha=sstep(aLo,aHi,aMix);
                vec3 fInv=clamp((curRgb-(1.0-alpha)*bRef)/max(alpha,0.30),0.0,1.0);
                float invGate=sstep(0.22,0.68,alpha);
                vec3 fEst=clamp(mix(fRef,fInv,invGate),0.0,1.0);
                fgClean=clamp(mix(curRgb,fEst,wCol*(1.0-sstep(0.75,0.96,alpha))),0.0,1.0);
            }
            imageStore(uFgImg,p,vec4(fgClean*alpha,alpha));

            if(fillW>0.0){
                nOcc=1u;
                if(usedTier==1) nL1a=1u;
                else if(usedTier==2) nL1b=1u;
                else if(usedTier==3) nL2=1u;
            }
        }
    }

    sOcc[lid]=nOcc; sL1a[lid]=nL1a; sL1b[lid]=nL1b; sL2[lid]=nL2;
    barrier();
    for(uint s=32u;s>0u;s>>=1u){
        if(lid<s){
            sOcc[lid]+=sOcc[lid+s]; sL1a[lid]+=sL1a[lid+s];
            sL1b[lid]+=sL1b[lid+s]; sL2[lid]+=sL2[lid+s];
        }
        barrier();
    }
    if(lid==0u){
        atomicAdd(stats[4],sOcc[0]);
        atomicAdd(stats[5],sL1a[0]);
        atomicAdd(stats[6],sL1b[0]);
        atomicAdd(stats[7],sL2[0]);
    }
}
#undef PILI_L1A_TRY
)glsl","ldiBgFgSparse");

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
    const float kFarKnee=0.20;
    const float kFarHeadroom=0.14;
    const float kNearKnee=0.28;
    float t=clamp((absOff-0.032)/0.030,0.0,1.0);
    float s=t*t*(3.0-2.0*t);
    float nearHeadroom=0.22-0.06*s;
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
    float absL=max(abs(sL),uOffset);
    float absR=max(abs(sR),uOffset);
    float fW=float(uW);
    int row=y*uW;

    for(int u=lx;u<uW-1;u+=64){
        vec4 c0=finalLdi[row+u];
        vec4 c1=finalLdi[row+u+1];
        if(max(c0.w,c1.w)<0.03) continue;
        float u0=float(u)+0.5;
        float u1=float(u+1)+0.5;
        float a0=textureLod(uFgTex,vec2((float(u)+0.5)/float(uW),(float(y)+0.5)/float(uH)),0.0).a;
        float a1=textureLod(uFgTex,vec2((float(u+1)+0.5)/float(uW),(float(y)+0.5)/float(uH)),0.0).a;
        // Foreground continuous interval projection (only where FG actually has coverage)
        if(max(a0,a1)>0.01 && abs(c1.y-c0.y)<=0.24){
            float d0L=comfortableDisp(c0.y-0.5-uConvBase,absL);
            float d1L=comfortableDisp(c1.y-0.5-uConvBase,absL);
            float d0R=comfortableDisp(c0.y-0.5-uConvBase,absR);
            float d1R=comfortableDisp(c1.y-0.5-uConvBase,absR);
            splatL(u0-sL*fW*d0L,u1-sL*fW*d1L,u);
            splatR(u0-sR*fW*d0R,u1-sR*fW*d1R,u);
        }
        // Background continuous interval projection (captures disoccluded BG zones too)
        if(abs(c1.z-c0.z)<=0.12){
            float d0L=comfortableDisp(c0.z-0.5-uConvBase,absL);
            float d1L=comfortableDisp(c1.z-0.5-uConvBase,absL);
            float d0R=comfortableDisp(c0.z-0.5-uConvBase,absR);
            float d1R=comfortableDisp(c1.z-0.5-uConvBase,absR);
            splatL(u0-sL*fW*d0L,u1-sL*fW*d1L,u);
            splatR(u0-sR*fW*d0R,u1-sR*fW*d1R,u);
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

        // Midpoint (2x interpolation) temporal depth blend: warps pre-Lipschitz
        // depth & base control from frames A/B by the midpoint guide flow, then
        // blends by occluded-background weight wb.
        pMidDepthInterp=compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(std430,binding=0) writeonly buffer MidPre { float midPre[]; };
layout(std430,binding=1) writeonly buffer MidBase { float midBase[]; };
layout(rgba16f,binding=0) writeonly uniform highp image2D uMidPreImg;
uniform highp sampler2D uPreDepthA;
uniform highp sampler2D uPreDepthB;
uniform highp sampler2D uCtrlA;
uniform highp sampler2D uCtrlB;
uniform highp sampler2D uMidGuide;
uniform int uW,uH;
uniform float uPhase;
void main(){
    int x=int(gl_GlobalInvocationID.x);
    int y=int(gl_GlobalInvocationID.y);
    if(x>=uW||y>=uH) return;
    int i=y*uW+x;
    vec2 uv=(vec2(float(x),float(y))+0.5)/vec2(float(uW),float(uH));
    vec4 g=textureLod(uMidGuide,uv,0.0);
    vec2 travel=g.xy;
    float wb=clamp(g.z,0.0,1.0);
    vec2 uvA=clamp(uv-2.0*uPhase*travel,vec2(0.0),vec2(1.0));
    vec2 uvB=clamp(uv+2.0*(1.0-uPhase)*travel,vec2(0.0),vec2(1.0));
    float pA=textureLod(uPreDepthA,uvA,0.0).r;
    float pB=textureLod(uPreDepthB,uvB,0.0).r;
    float bA=textureLod(uCtrlA,uvA,0.0).r;
    float bB=textureLod(uCtrlB,uvB,0.0).r;
    if(isnan(pA)||isinf(pA)) pA=0.5;
    if(isnan(pB)||isinf(pB)) pB=0.5;
    if(isnan(bA)||isinf(bA)) bA=0.5;
    if(isnan(bB)||isinf(bB)) bB=0.5;
    float dPre=clamp(mix(pA,pB,wb),0.0,1.0);
    float dBase=clamp(mix(bA,bB,wb),0.0,1.0);
    midPre[i]=dPre;
    midBase[i]=dBase;
    imageStore(uMidPreImg,ivec2(x,y),vec4(dPre,0.0,0.0,1.0));
}
)glsl","midDepthInterp");

        // Midpoint affine pool: derives M->B / M->A slots from the real BG affine B->A.
        pScaleMidAffine=compileCompute(R"glsl(#version 310 es
layout(local_size_x=1,local_size_y=1,local_size_z=1) in;
layout(std430,binding=0) readonly buffer SrcAffine { vec4 srcA[4]; vec4 srcB[4]; };
layout(std430,binding=1) writeonly buffer DstAffine { vec4 dstA[4]; vec4 dstB[4]; };
uniform float uPhase;
uniform int uHasBaseAff;
void main(){
    if(uHasBaseAff!=0 && srcB[0].z>=0.25){
        float a00=srcA[0].x, a01=srcA[0].y, tx=srcA[0].z;
        float a10=srcA[0].w, a11=srcB[0].x, ty=srcB[0].y;
        float valid=srcB[0].z, tier=srcB[0].w;
        float s=1.0-clamp(uPhase,0.0,1.0);
        float mb00=1.0-s*(a00-1.0), mb01=-s*a01, mbTx=-s*tx;
        float mb10=-s*a10, mb11=1.0-s*(a11-1.0), mbTy=-s*ty;
        // Slot 0: M->B (current causal pool lives here)
        dstA[0]=vec4(mb00,mb01,mbTx,mb10);
        dstB[0]=vec4(mb11,mbTy,valid,tier);
        // Slot 1: M->B, L1a J=0 = future real frame B
        dstA[1]=vec4(mb00,mb01,mbTx,mb10);
        dstB[1]=vec4(mb11,mbTy,valid,tier);
        // Slot 2: B->A chained after slot 1 -> (B->A)((M->B)(uv)) = (M->A)(uv)
        dstA[2]=srcA[0];
        dstB[2]=srcB[0];
        // Slot 3: identity, invalid
        dstA[3]=vec4(1.0,0.0,0.0,0.0);
        dstB[3]=vec4(1.0,0.0,0.0,0.0);
    }else{
        dstA[0]=vec4(1.0,0.0,0.0,0.0); dstB[0]=vec4(1.0,0.0,1.0,0.0);
        dstA[1]=vec4(1.0,0.0,0.0,0.0); dstB[1]=vec4(1.0,0.0,1.0,0.0);
        dstA[2]=vec4(1.0,0.0,0.0,0.0); dstB[2]=vec4(1.0,0.0,1.0,0.0);
        dstA[3]=vec4(1.0,0.0,0.0,0.0); dstB[3]=vec4(1.0,0.0,0.0,0.0);
    }
}
)glsl","scaleMidAffine");

        hasLdi = hasImgStore && pLdiDecompose && pLdiVertCtrl && pUpdateBgPool && pBuildActiveTiles
              && pLdiBgFgSparse && pFitBgAffine && pBuildBandRange && pStorePreDepth && pClearLdiOut;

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

            if(pStorePreDepth){
                lStorePreDepth=cacheLoc(pStorePreDepth);
            }
            if(hasLdi){
                lLdiDecomp.uW=glGetUniformLocation(pLdiDecompose,"uW");
                lLdiDecomp.uH=glGetUniformLocation(pLdiDecompose,"uH");
                lLdiDecomp.uDx=glGetUniformLocation(pLdiDecompose,"uDx");
                lLdiDecomp.uShift=glGetUniformLocation(pLdiDecompose,"uShift");
                lLdiDecomp.uHasOverlay=glGetUniformLocation(pLdiDecompose,"uHasOverlay");
                lLdiDecomp.uReset=glGetUniformLocation(pLdiDecompose,"uReset");
                lLdiDecomp.uHasFlow=glGetUniformLocation(pLdiDecompose,"uHasFlow");
                lLdiDecomp.uHasFwdFlow=glGetUniformLocation(pLdiDecompose,"uHasFwdFlow");
                lLdiDecomp.uOverlayMask=glGetUniformLocation(pLdiDecompose,"uOverlayMask");
                lLdiDecomp.uRevFlow=glGetUniformLocation(pLdiDecompose,"uRevFlow");
                lLdiDecomp.uFwdFlow=glGetUniformLocation(pLdiDecompose,"uFwdFlow");

                lFitBgAffine.uSlot=glGetUniformLocation(pFitBgAffine,"uSlot");
                lFitBgAffine.uHasFlowA=glGetUniformLocation(pFitBgAffine,"uHasFlowA");
                lFitBgAffine.uHasFlowB=glGetUniformLocation(pFitBgAffine,"uHasFlowB");
                lFitBgAffine.uUseDepthTex=glGetUniformLocation(pFitBgAffine,"uUseDepthTex");
                lFitBgAffine.uHasOverlay=glGetUniformLocation(pFitBgAffine,"uHasOverlay");
                lFitBgAffine.uW=glGetUniformLocation(pFitBgAffine,"uW");
                lFitBgAffine.uH=glGetUniformLocation(pFitBgAffine,"uH");
                lFitBgAffine.uFlowA=glGetUniformLocation(pFitBgAffine,"uFlowA");
                lFitBgAffine.uFlowB=glGetUniformLocation(pFitBgAffine,"uFlowB");
                lFitBgAffine.uDepthTex=glGetUniformLocation(pFitBgAffine,"uDepthTex");
                lFitBgAffine.uOverlayMask=glGetUniformLocation(pFitBgAffine,"uOverlayMask");
                lFitBgAffine.uAllowStaticId=glGetUniformLocation(pFitBgAffine,"uAllowStaticId");

                lLdiVertCtrl.uW=glGetUniformLocation(pLdiVertCtrl,"uW");
                lLdiVertCtrl.uH=glGetUniformLocation(pLdiVertCtrl,"uH");

                lClearLdiOut.uColorW=glGetUniformLocation(pClearLdiOut,"uColorW");
                lClearLdiOut.uColorH=glGetUniformLocation(pClearLdiOut,"uColorH");

                lUpdateBgPool.uW=glGetUniformLocation(pUpdateBgPool,"uW");
                lUpdateBgPool.uH=glGetUniformLocation(pUpdateBgPool,"uH");
                lUpdateBgPool.uColorW=glGetUniformLocation(pUpdateBgPool,"uColorW");
                lUpdateBgPool.uColorH=glGetUniformLocation(pUpdateBgPool,"uColorH");
                lUpdateBgPool.uHasOverlay=glGetUniformLocation(pUpdateBgPool,"uHasOverlay");
                lUpdateBgPool.uReset=glGetUniformLocation(pUpdateBgPool,"uReset");
                lUpdateBgPool.uHasFlow=glGetUniformLocation(pUpdateBgPool,"uHasFlow");
                lUpdateBgPool.uColorGuide=glGetUniformLocation(pUpdateBgPool,"uColorGuide");
                lUpdateBgPool.uCtrlTex=glGetUniformLocation(pUpdateBgPool,"uCtrlTex");
                lUpdateBgPool.uOverlayMask=glGetUniformLocation(pUpdateBgPool,"uOverlayMask");
                lUpdateBgPool.uBgPoolColPrev=glGetUniformLocation(pUpdateBgPool,"uBgPoolColPrev");
                lUpdateBgPool.uBgPoolGeomPrev=glGetUniformLocation(pUpdateBgPool,"uBgPoolGeomPrev");
                lUpdateBgPool.uPreDepthTex=glGetUniformLocation(pUpdateBgPool,"uPreDepthTex");

                lBuildTiles.uW=glGetUniformLocation(pBuildActiveTiles,"uW");
                lBuildTiles.uH=glGetUniformLocation(pBuildActiveTiles,"uH");
                lBuildTiles.uColorW=glGetUniformLocation(pBuildActiveTiles,"uColorW");
                lBuildTiles.uColorH=glGetUniformLocation(pBuildActiveTiles,"uColorH");
                lBuildTiles.uTileW=glGetUniformLocation(pBuildActiveTiles,"uTileW");
                lBuildTiles.uTileH=glGetUniformLocation(pBuildActiveTiles,"uTileH");
                lBuildTiles.uCtrlTex=glGetUniformLocation(pBuildActiveTiles,"uCtrlTex");

                lLdiSparse.uW=glGetUniformLocation(pLdiBgFgSparse,"uW");
                lLdiSparse.uH=glGetUniformLocation(pLdiBgFgSparse,"uH");
                lLdiSparse.uColorW=glGetUniformLocation(pLdiBgFgSparse,"uColorW");
                lLdiSparse.uColorH=glGetUniformLocation(pLdiBgFgSparse,"uColorH");
                lLdiSparse.uHasOverlay=glGetUniformLocation(pLdiBgFgSparse,"uHasOverlay");
                lLdiSparse.uHasFlow=glGetUniformLocation(pLdiBgFgSparse,"uHasFlow");
                lLdiSparse.uReset=glGetUniformLocation(pLdiBgFgSparse,"uReset");
                lLdiSparse.uFutCount=glGetUniformLocation(pLdiBgFgSparse,"uFutCount");
                lLdiSparse.uFutOvMask=glGetUniformLocation(pLdiBgFgSparse,"uFutOvMask");
                lLdiSparse.uColorGuide=glGetUniformLocation(pLdiBgFgSparse,"uColorGuide");
                lLdiSparse.uCtrlTex=glGetUniformLocation(pLdiBgFgSparse,"uCtrlTex");
                lLdiSparse.uOverlayMask=glGetUniformLocation(pLdiBgFgSparse,"uOverlayMask");
                lLdiSparse.uBgPoolColPrev=glGetUniformLocation(pLdiBgFgSparse,"uBgPoolColPrev");
                lLdiSparse.uBgPoolGeomPrev=glGetUniformLocation(pLdiBgFgSparse,"uBgPoolGeomPrev");
                lLdiSparse.uPreDepthTex=glGetUniformLocation(pLdiBgFgSparse,"uPreDepthTex");
                for(int j=0;j<3;++j){
                    char nm[24];
                    std::snprintf(nm,sizeof(nm),"uFutGuide%d",j);
                    lLdiSparse.uFutGuide[j]=glGetUniformLocation(pLdiBgFgSparse,nm);
                    std::snprintf(nm,sizeof(nm),"uFutDepth%d",j);
                    lLdiSparse.uFutDepth[j]=glGetUniformLocation(pLdiBgFgSparse,nm);
                    std::snprintf(nm,sizeof(nm),"uFutOverlay%d",j);
                    lLdiSparse.uFutOverlay[j]=glGetUniformLocation(pLdiBgFgSparse,nm);
                }

                lBandRange.uW=glGetUniformLocation(pBuildBandRange,"uW");
                lBandRange.uH=glGetUniformLocation(pBuildBandRange,"uH");
                lBandRange.uOffset=glGetUniformLocation(pBuildBandRange,"uOffset");
                lBandRange.uConvBase=glGetUniformLocation(pBuildBandRange,"uConvBase");
                lBandRange.uHpX=glGetUniformLocation(pBuildBandRange,"uHpX");
                lBandRange.uFgTex=glGetUniformLocation(pBuildBandRange,"uFgTex");
            }
            if(pMidDepthInterp){
                lMidInterp.uW=glGetUniformLocation(pMidDepthInterp,"uW");
                lMidInterp.uH=glGetUniformLocation(pMidDepthInterp,"uH");
                lMidInterp.uPhase=glGetUniformLocation(pMidDepthInterp,"uPhase");
                lMidInterp.uPreDepthA=glGetUniformLocation(pMidDepthInterp,"uPreDepthA");
                lMidInterp.uPreDepthB=glGetUniformLocation(pMidDepthInterp,"uPreDepthB");
                lMidInterp.uCtrlA=glGetUniformLocation(pMidDepthInterp,"uCtrlA");
                lMidInterp.uCtrlB=glGetUniformLocation(pMidDepthInterp,"uCtrlB");
                lMidInterp.uMidGuide=glGetUniformLocation(pMidDepthInterp,"uMidGuide");
            }
            if(pScaleMidAffine){
                lScaleMidAffine.uPhase=glGetUniformLocation(pScaleMidAffine,"uPhase");
                lScaleMidAffine.uHasBaseAff=glGetUniformLocation(pScaleMidAffine,"uHasBaseAff");
            }
        }
        LOGI("DisparityGpu init %s (GLES %d.%d, GPU temporal=ON, imgStore=%s, LDI=%s)",
             ok?"OK":"FAILED",maj,min,hasImgStore?"ON":"OFF",hasLdi?"ON":"OFF");
        return ok;
    }

    static void clearPoolTex(GLuint tex){
        if(!tex) return;
        GLuint fbo=0;
        glGenFramebuffers(1,&fbo);
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE){
            glClearColor(0.f,0.f,0.f,0.f);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glDeleteFramebuffers(1,&fbo);
    }

    bool ensureLdiSize(int w,int h){
        if(w==ldiAllocW&&h==ldiAllocH&&tPreDepth) return true;
        while(glGetError()!=GL_NO_ERROR){}
        ldiAllocW=w; ldiAllocH=h;
        const size_t n=size_t(w)*size_t(h);
        allocBuf(bLdiState[0],n*4*sizeof(float));
        allocBuf(bLdiState[1],n*4*sizeof(float));
        allocBuf(bLdiTmp,n*4*sizeof(float));
        allocBuf(bMidPre,n*sizeof(float));
        allocBuf(bMidBase,n*sizeof(float));
        allocBuf(bMidLdiTmp,n*4*sizeof(float));
        allocBuf(bMidLdiFinal,n*4*sizeof(float));
        allocBuf(bMidAffine,8*4*sizeof(float));
        allocBuf(bMidStats,16*sizeof(uint32_t));
        if(tPreDepth){ glDeleteTextures(1,&tPreDepth); tPreDepth=0; }
        glGenTextures(1,&tPreDepth);
        glBindTexture(GL_TEXTURE_2D,tPreDepth);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,w,h);
        if(tMidPreDepth){ glDeleteTextures(1,&tMidPreDepth); tMidPreDepth=0; }
        glGenTextures(1,&tMidPreDepth);
        glBindTexture(GL_TEXTURE_2D,tMidPreDepth);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,w,h);
        glBindTexture(GL_TEXTURE_2D,0);
        ldiSlot=0; bgPoolSlot=0; ldiHasHistory=false; poolColorFresh=false;
        lastRangeSerial=0;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR){
            ldiAllocW=ldiAllocH=0;
            return false;
        }
        return true;
    }

    bool ensureLdiColorSize(int colorW,int colorH){
        if(colorW<=0 || colorH<=0) return false;
        const int tileW=(colorW+31)/32, tileH=(colorH+31)/32;
        if(colorW==colorAllocW && colorH==colorAllocH && tBgPoolCol[0] && bBgAffine && bStatsCopy[0] && bStatsCopy[1]) return true;
        while(glGetError()!=GL_NO_ERROR){}
        for(int i=0;i<2;++i){
            if(tBgPoolCol[i]) glDeleteTextures(1,&tBgPoolCol[i]);
            if(tBgPoolGeom[i]) glDeleteTextures(1,&tBgPoolGeom[i]);
            tBgPoolCol[i]=0; tBgPoolGeom[i]=0;
            glGenTextures(1,&tBgPoolCol[i]);
            glBindTexture(GL_TEXTURE_2D,tBgPoolCol[i]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,colorW,colorH);
            glGenTextures(1,&tBgPoolGeom[i]);
            glBindTexture(GL_TEXTURE_2D,tBgPoolGeom[i]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,colorW,colorH);
            clearPoolTex(tBgPoolCol[i]);
            clearPoolTex(tBgPoolGeom[i]);
        }
        glBindTexture(GL_TEXTURE_2D,0);
        allocBuf(bActiveTiles,size_t(tileW)*size_t(tileH)*2*sizeof(uint32_t));
        allocBuf(bIndirectArgs,4*sizeof(uint32_t));
        allocBuf(bBgAffine,8*4*sizeof(float));
        allocBuf(bLdiStats,16*sizeof(uint32_t));
        for(int i=0;i<2;++i) allocBuf(bStatsCopy[i],9*sizeof(uint32_t));
        colorAllocW=colorW; colorAllocH=colorH;
        poolColorFresh=false;
        lastRangeSerial=0;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()!=GL_NO_ERROR){
            colorAllocW=colorAllocH=0;
            return false;
        }
        return true;
    }

    static void unpackLdiStats(const uint32_t v[9],LdiStats& out){
        out.activeBandPx=v[0];
        out.conflictFallbackPx=v[1];
        out.activeTiles=v[2];
        out.totalTiles=v[3];
        out.occPx=v[4];
        out.l1aHits=v[5];
        out.l1bHits=v[6];
        out.l2Hits=v[7];
        out.bgAffineTier=v[8];
    }

    // On-demand tiny 9-uint telemetry readback (never called/mapped inside run()).
    bool readLdiStats(LdiStats& out){
        while(glGetError()!=GL_NO_ERROR){}
        if(!bLdiStats) return false;
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bLdiStats);
        void* ptr=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,9*sizeof(uint32_t),GL_MAP_READ_BIT);
        if(!ptr){ glBindBuffer(GL_SHADER_STORAGE_BUFFER,0); return false; }
        uint32_t v[9];
        std::memcpy(v,ptr,sizeof(v));
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        unpackLdiStats(v,out);
        return glGetError()==GL_NO_ERROR;
    }

    // Non-blocking async telemetry poll: never waits on an unsignaled fence.
    bool pollLdiStats(LdiStats& out){
        for(int i=0;i<2;++i){
            if(!statsInFlight[i]) continue;
            if(!statsFence[i]){ statsInFlight[i]=false; continue; }
            GLenum st=glClientWaitSync(statsFence[i],0,0);
            if(st==GL_ALREADY_SIGNALED || st==GL_CONDITION_SATISFIED){
                glBindBuffer(GL_COPY_READ_BUFFER,bStatsCopy[i]);
                void* ptr=glMapBufferRange(GL_COPY_READ_BUFFER,0,9*sizeof(uint32_t),GL_MAP_READ_BIT);
                if(ptr){
                    uint32_t v[9];
                    std::memcpy(v,ptr,sizeof(v));
                    glUnmapBuffer(GL_COPY_READ_BUFFER);
                    unpackLdiStats(v,lastPolledStats);
                    hasPolledStats=true;
                }
                glBindBuffer(GL_COPY_READ_BUFFER,0);
                glDeleteSync(statsFence[i]);
                statsFence[i]=nullptr;
                statsInFlight[i]=false;
            }else if(st==GL_WAIT_FAILED){
                glDeleteSync(statsFence[i]);
                statsFence[i]=nullptr;
                statsInFlight[i]=false;
            }
        }
        if(!statsInFlight[statsSlot] && lastRunHadLdi && bLdiStats && bStatsCopy[statsSlot]){
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            glBindBuffer(GL_COPY_READ_BUFFER,bLdiStats);
            glBindBuffer(GL_COPY_WRITE_BUFFER,bStatsCopy[statsSlot]);
            glCopyBufferSubData(GL_COPY_READ_BUFFER,GL_COPY_WRITE_BUFFER,0,0,9*sizeof(uint32_t));
            glBindBuffer(GL_COPY_READ_BUFFER,0);
            glBindBuffer(GL_COPY_WRITE_BUFFER,0);
            statsFence[statsSlot]=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
            statsInFlight[statsSlot]=true;
            statsSlot^=1;
            glFlush();
        }
        if(hasPolledStats){ out=lastPolledStats; return true; }
        return false;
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
        ldiHasHistory=false; lastRangeSerial=0;
    }
    void resetLdi(){ ldiHasHistory=false; lastRangeSerial=0; }

    // Check submission before publishing a frame. No GPU readback or fence wait.
    bool dispatchSucceeded(){
        const GLenum error=glGetError();
        if(error==GL_NO_ERROR) return true;
        LOGE("Disparity dispatch GL error 0x%x", unsigned(error));
        while(glGetError()!=GL_NO_ERROR){}
        resetTemporal();
        poolColorFresh=false;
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
             bool ldiEnabled=false, GLuint overlayMaskTex=0,
             GLuint outBgTex=0, GLuint outFgTex=0,
             const LdiLookaheadInputs* lookahead=nullptr,
             GLuint colorGuideTex=0, int colorW=0, int colorH=0,
             GLuint anchorFwd=0, GLuint anchorRev=0,
             GLuint outPreDepthTex=0,GLuint outPointBorderTex=0){
        lastRunHadLdi=false;
        if(!init()||!rawDepth||!outDepthTex||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(outRgba16f&&!hasImgStore) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        if(!ensureSize(w,h)) return false;
        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const GLuint gh=(GLuint(h)+63u)/64u;
        const GLuint gw=(GLuint(w)+63u)/64u;

        // Allocation helpers check/clear GL errors. Finish them before dispatch
        // so that resizing an LDI buffer cannot mask an earlier shader failure.
        const bool useColorHalf = (colorGuideTex!=0 && colorW>0 && colorH>0);
        const GLuint cGuide = useColorHalf ? colorGuideTex : guideTex;
        const int cw = useColorHalf ? colorW : w;
        const int ch = useColorHalf ? colorH : h;
        const bool runLdi = ldiEnabled && hasLdi && outRgba16f && outBgTex!=0 && outFgTex!=0 && w<=648
                         && ensureLdiSize(w,h) && ensureLdiColorSize(cw,ch);
        const bool projected = outRgba16f && !runLdi;
        const bool stabilize = temporal && temporal->enabled;
        if(lookahead && ldiEnabled && !runLdi){
            resetTemporal();
            poolColorFresh=false;
            return false;
        }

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
        const GLuint refined = projected ? bAB : bClean;
        const GLuint scalarRem = projected ? bABTmp : bBoxTmp;
        bindProg(pChromaBilat,lChromaBilat);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bDRD);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,refined);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*h*aspect);
        const float halfLimit=std::min(.5f,.068f/std::max(shift,1.e-6f));

        // 7. Shared-tile 15x15 box mean + relief + S-curve + remap -> bV (upper), bOut (surf), scalarRem
        bindProg(pBox7Relief,lBox7Relief);
        glUniform1f(lBox7Relief.uExtra1,halfLimit);
        glUniform1f(lBox7Relief.uExtra2,preset.depthScale);
        glUniform1f(lBox7Relief.uExtra3,preset.reliefGain);
        glUniform1f(lBox7Relief.uExtra4,preset.sCurveGain);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,refined);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bV);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bOut);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,scalarRem);
        glDispatchCompute((GLuint(w)+31u)/32u,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7b. Produce camera depth before reconstruction overwrites bClean.
        if(projected){
            bindProg(pCameraDepth,lCameraDepth);
            glUniform1f(lCameraDepth.uExtra1,halfLimit);
            glUniform1f(lCameraDepth.uExtra2,preset.depthScale);
            glUniform1f(lCameraDepth.uExtra3,preset.sCurveGain);
            glUniform1i(lCameraDepth.uExtra4,outPointBorderTex!=0);
            // Keep a valid image descriptor even with writes disabled (SwiftShader).
            glBindImageTexture(0,outPointBorderTex?outPointBorderTex:outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bClean);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,scalarRem);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,despikeSrc);
            glDispatchCompute(gw,GLuint(h),1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | (outPointBorderTex?GL_TEXTURE_FETCH_BARRIER_BIT:0));
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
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
        // On the LDI path the two layers are separated downstream, so width-cap
        // flattening is unnecessary and would crush narrow limbs. On the
        // single-layer fallback use projected support so Enhanced is not canceled.
        if(!runLdi) reconstruct(Disparity::projectedSupportShift(shift),bOut);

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

        // Track material before scalar reconstruction and width limiting.
        if(projected){
            const bool track=temporal && temporal->enabled;
            const bool reuse=track && surfaceValid && !temporal->reset && !temporal->sceneCut;
            const bool flow=reuse && forward && reverse;
            glUseProgram(pSurfaceHistory);
            glUniform2i(0,w,h);
            glUniform1i(1,reuse);
            glUniform1i(2,flow);
            glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,flow?forward:guideTex);
            glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,flow?reverse:guideTex);
            glActiveTexture(GL_TEXTURE0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bSurfaceHistory[surfaceSlot]);
            surfaceSlot^=1;
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bSurfaceHistory[surfaceSlot]);
            glDispatchCompute(gw,GLuint(h),1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            surfaceValid=track;
        }else surfaceValid=false;

        // 9c. Adaptive bilateral narrow-foreground lift target -> bV (bBoxTmp stays untouched)
        bindProg(pNarrowProtect,lNarrowProtect);
        glUniform4i(lNarrowProtect.uExtra1,rads[0],rads[1],rads[2],rads[3]);
        glUniform1i(lNarrowProtect.uExtra2,1);
        glUniform1f(lNarrowProtect.uExtra3,runLdi?Disparity::kNarrowLiftGainLdi:Disparity::kNarrowLiftGain);
        glUniform1f(lNarrowProtect.uExtra4,projected?dx:0.f);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,runLdi?bBoxTmp:bClean);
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
            if(ldiEnabled){ ldiHasHistory=false; poolColorFresh=false; }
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
        }else if(runLdi){
            // Compute final d_base into bOut (SSBO only; pLdiVertCtrl writes packed RGBA16F uLdiCtrl).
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
            const int poolReset = (ldiReset || !poolColorFresh) ? 1 : 0;
            const int useFlow = (reverse!=0) ? 1 : 0;
            const int useFwdFlow = (forward!=0 && reverse!=0) ? 1 : 0;
            const int hasOv = (overlayMaskTex!=0) ? 1 : 0;

            int futCount=0;
            GLuint futGuide[3]={guideTex,guideTex,guideTex};
            GLuint futDepth[3]={outDepthTex,outDepthTex,outDepthTex};
            if(lookahead && lookahead->count>0){
                const int req=std::min(3,lookahead->count);
                for(int j=0;j<req;++j){
                    if(!lookahead->guideTex[j] || !lookahead->preDepthTex[j]) break;
                    futGuide[j]=lookahead->guideTex[j];
                    futDepth[j]=lookahead->preDepthTex[j];
                    futCount=j+1;
                }
            }

            // Reset tiny stats + indirect dispatch args buffers (orphan upload; never mapped in run()).
            {
                uint32_t zStats[16]{};
                glBindBuffer(GL_SHADER_STORAGE_BUFFER,bLdiStats);
                glBufferData(GL_SHADER_STORAGE_BUFFER,sizeof(zStats),zStats,GL_DYNAMIC_DRAW);
                uint32_t indInit[4]={0u,4u,4u,0u};
                glBindBuffer(GL_SHADER_STORAGE_BUFFER,bIndirectArgs);
                glBufferData(GL_SHADER_STORAGE_BUFFER,sizeof(indInit),indInit,GL_DYNAMIC_DRAW);
            }

            // L0: BG-locked affine fit (slot 0 = cur->prev, slots 1..3 = future forward steps).
            glUseProgram(pFitBgAffine);
            glUniform1i(lFitBgAffine.uW,w);
            glUniform1i(lFitBgAffine.uH,h);
            glUniform1i(lFitBgAffine.uFlowA,0);
            glUniform1i(lFitBgAffine.uFlowB,1);
            glUniform1i(lFitBgAffine.uDepthTex,2);
            glUniform1i(lFitBgAffine.uOverlayMask,3);
            glUniform1i(lFitBgAffine.uUseDepthTex,0);
            glUniform1i(lFitBgAffine.uHasOverlay,hasOv);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bBgAffine);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiStats);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,hasOv?overlayMaskTex:guideTex);
            for(int s=0;s<4;++s){
                GLuint fA=0, fB=0;
                int hasA=0, hasB=0;
                int useDTex=0;
                int slotHasOv=hasOv;
                GLuint dTex=outDepthTex;
                GLuint slotOv=hasOv?overlayMaskTex:guideTex;
                if(s==0){
                    fA=reverse; hasA=useFlow;
                    fB=forward; hasB=useFwdFlow;
                }else{
                    const int j=s-1;
                    if(j<futCount && lookahead){
                        fA=lookahead->fwdFlowTex[j];
                        hasA=(fA!=0)?1:0;
                        fB=lookahead->revFlowTex[j];
                        hasB=(fB!=0)?1:0;
                        if(j>=1){
                            useDTex=1;
                            dTex=futDepth[j-1];
                            if(lookahead->overlayMaskTex[j-1]!=0){
                                slotOv=lookahead->overlayMaskTex[j-1];
                                slotHasOv=1;
                            }
                        }
                    }
                }
                const int allowStaticId=(s==0)?1:((lookahead && lookahead->requireFlow)?0:1);
                glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,fA?fA:guideTex);
                glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,fB?fB:guideTex);
                glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,dTex);
                glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,slotOv);
                glUniform1i(lFitBgAffine.uSlot,s);
                glUniform1i(lFitBgAffine.uHasFlowA,hasA);
                glUniform1i(lFitBgAffine.uHasFlowB,hasB);
                glUniform1i(lFitBgAffine.uUseDepthTex,useDTex);
                glUniform1i(lFitBgAffine.uHasOverlay,slotHasOv);
                glUniform1i(lFitBgAffine.uAllowStaticId,allowStaticId);
                glDispatchCompute(1,1,1);
            }
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            for(int u=3;u>=0;--u){
                glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0);
            }
            glActiveTexture(GL_TEXTURE0);

            // L1: Source-space narrow-band decomposition + conflict gating (conflict packs w=-1).
            if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,overlayMaskTex); }
            if(useFlow){ glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,reverse); }
            if(useFwdFlow){ glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,forward); }
            glUseProgram(pLdiDecompose);
            glUniform1i(lLdiDecomp.uW,w);
            glUniform1i(lLdiDecomp.uH,h);
            glUniform1f(lLdiDecomp.uDx,dx);
            glUniform1f(lLdiDecomp.uShift,shift);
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
            if(useFwdFlow){ glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,0); }
            if(useFlow){ glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,0); }
            if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,0); }
            glActiveTexture(GL_TEXTURE0);

            // L2a: Vertical coherence + feather -> final uLdiCtrl texture, bLdiState[cur], stats[0..1], tPreDepth.
            glUseProgram(pLdiVertCtrl);
            glUniform1i(lLdiVertCtrl.uW,w);
            glUniform1i(lLdiVertCtrl.uH,h);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bLdiTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bLdiState[curLdiIdx]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiStats);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bBoxTmp);
            glBindImageTexture(0,outDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(1,tPreDepth,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(gx,gy,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);

            // Optional pre-depth export for the following midpoint frame (bBoxTmp is still un-flattened remB).
            if(outPreDepthTex!=0 && pStorePreDepth!=0){
                glUseProgram(pStorePreDepth);
                glUniform1i(lStorePreDepth.uW,w);
                glUniform1i(lStorePreDepth.uH,h);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBoxTmp);
                glBindImageTexture(0,outPreDepthTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
                glDispatchCompute(gx,gy,1);
                glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
                glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            }

            // L2b: BG-locked causal pool update at colorW x colorH (prev pool -> cur pool).
            glUseProgram(pUpdateBgPool);
            glUniform1i(lUpdateBgPool.uW,w);
            glUniform1i(lUpdateBgPool.uH,h);
            glUniform1i(lUpdateBgPool.uColorW,cw);
            glUniform1i(lUpdateBgPool.uColorH,ch);
            glUniform1i(lUpdateBgPool.uHasOverlay,hasOv);
            glUniform1i(lUpdateBgPool.uReset,poolReset);
            glUniform1i(lUpdateBgPool.uHasFlow,useFlow);
            glUniform1i(lUpdateBgPool.uColorGuide,0);
            glUniform1i(lUpdateBgPool.uCtrlTex,1);
            glUniform1i(lUpdateBgPool.uOverlayMask,2);
            glUniform1i(lUpdateBgPool.uBgPoolColPrev,3);
            glUniform1i(lUpdateBgPool.uBgPoolGeomPrev,4);
            glUniform1i(lUpdateBgPool.uPreDepthTex,5);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,cGuide);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,hasOv?overlayMaskTex:guideTex);
            glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,tBgPoolCol[prevPoolIdx]);
            glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D,tBgPoolGeom[prevPoolIdx]);
            glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D,tPreDepth);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bLdiTmp);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bBgAffine);
            glBindImageTexture(0,tBgPoolCol[curPoolIdx],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(1,tBgPoolGeom[curPoolIdx],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute((GLuint(cw)+7u)/8u,(GLuint(ch)+7u)/8u,1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            for(int u=5;u>=2;--u){
                glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0);
            }
            glActiveTexture(GL_TEXTURE0);

            // Always clear sparse LDI output textures before indirect tile dispatch so
            // inactive 32x32 tiles never retain stale foreground shreds from prior frames.
            if(pClearLdiOut!=0){
                glUseProgram(pClearLdiOut);
                glUniform1i(lClearLdiOut.uColorW,cw);
                glUniform1i(lClearLdiOut.uColorH,ch);
                glBindImageTexture(0,outBgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
                glBindImageTexture(1,outFgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
                glDispatchCompute((GLuint(cw)+7u)/8u,(GLuint(ch)+7u)/8u,1);
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
                glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
                glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            }

            // L2c: Scan 32x32 color tiles -> active tile list + indirect args {numGroupsX, 4, 4}.
            const GLuint tileW=(GLuint(cw)+31u)/32u, tileH=(GLuint(ch)+31u)/32u;
            glUseProgram(pBuildActiveTiles);
            glUniform1i(lBuildTiles.uW,w);
            glUniform1i(lBuildTiles.uH,h);
            glUniform1i(lBuildTiles.uColorW,cw);
            glUniform1i(lBuildTiles.uColorH,ch);
            glUniform1i(lBuildTiles.uTileW,(GLint)tileW);
            glUniform1i(lBuildTiles.uTileH,(GLint)tileH);
            glUniform1i(lBuildTiles.uCtrlTex,0);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bActiveTiles);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bIndirectArgs);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiStats);
            glDispatchCompute((tileW+7u)/8u,(tileH+7u)/8u,1);
            glMemoryBarrier(GL_COMMAND_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,0);

            // L2d: Sparse LDI color evaluation via glDispatchComputeIndirect over active tiles only.
            glUseProgram(pLdiBgFgSparse);
            glUniform1i(lLdiSparse.uW,w);
            glUniform1i(lLdiSparse.uH,h);
            glUniform1i(lLdiSparse.uColorW,cw);
            glUniform1i(lLdiSparse.uColorH,ch);
            glUniform1i(lLdiSparse.uHasOverlay,hasOv);
            glUniform1i(lLdiSparse.uHasFlow,useFlow);
            glUniform1i(lLdiSparse.uReset,poolReset);
            glUniform1i(lLdiSparse.uFutCount,futCount);
            int futOvMask=0;
            for(int j=0;j<3;++j){
                if(j<futCount && lookahead && lookahead->overlayMaskTex[j]!=0) futOvMask|=(1<<j);
            }
            glUniform1i(lLdiSparse.uFutOvMask,futOvMask);
            glUniform1i(lLdiSparse.uColorGuide,0);
            glUniform1i(lLdiSparse.uCtrlTex,1);
            glUniform1i(lLdiSparse.uOverlayMask,2);
            glUniform1i(lLdiSparse.uBgPoolColPrev,3);
            glUniform1i(lLdiSparse.uBgPoolGeomPrev,4);
            glUniform1i(lLdiSparse.uPreDepthTex,11);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,cGuide);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,outDepthTex);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,hasOv?overlayMaskTex:guideTex);
            glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,tBgPoolCol[prevPoolIdx]);
            glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D,tBgPoolGeom[prevPoolIdx]);
            for(int j=0;j<3;++j){
                glUniform1i(lLdiSparse.uFutGuide[j],5+j);
                glUniform1i(lLdiSparse.uFutDepth[j],8+j);
                glActiveTexture(GL_TEXTURE5+j); glBindTexture(GL_TEXTURE_2D,futGuide[j]);
                glActiveTexture(GL_TEXTURE8+j); glBindTexture(GL_TEXTURE_2D,futDepth[j]);
                glUniform1i(lLdiSparse.uFutOverlay[j],12+j);
                glActiveTexture(GL_TEXTURE12+j);
                glBindTexture(GL_TEXTURE_2D,(j<futCount && lookahead && lookahead->overlayMaskTex[j]!=0)?lookahead->overlayMaskTex[j]:guideTex);
            }
            glActiveTexture(GL_TEXTURE11); glBindTexture(GL_TEXTURE_2D,tPreDepth);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bBgAffine);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bActiveTiles);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bLdiStats);
            glBindImageTexture(0,outBgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(1,outFgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,bIndirectArgs);
            glDispatchComputeIndirect(0);
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,0);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            for(int u=14;u>=0;--u){
                glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0);
            }
            glActiveTexture(GL_TEXTURE0);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
            glUseProgram(0);

            if(!dispatchSucceeded()) return false;
            lastRunHadLdi = true;
            ldiSlot = curLdiIdx;
            bgPoolSlot = curPoolIdx;
            ldiHasHistory = true;
            poolColorFresh = true;
            ++ldiSerial;
            return true;
        }else{
            if(ldiEnabled){ ldiHasHistory=false; poolColorFresh=false; }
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

    // Stateless remapped pre-Lipschitz depth (stages 1..7 only, bBoxTmp -> outPreDepthTex RGBA16F R).
    // Never reads or mutates temporal/LDI/pool history or bOutLast.
    bool computePreDepth(const float* rawDepth, GLuint guideTex, GLuint outPreDepthTex,
                         int w, int h, float shift, float aspect,
                         DisparityPreset preset = DisparityPreset::standard(),
                         GLuint anchorFwd=0, GLuint anchorRev=0, GLuint overlayMaskTex=0){
        if(!init()||!pStorePreDepth||!rawDepth||!guideTex||!outPreDepthTex||w<=0||h<=0||!std::isfinite(shift)||shift<=0.f) return false;
        if(!std::isfinite(aspect)||aspect<=0.f) aspect=float(w)/float(std::max(1,h));
        while(glGetError()!=GL_NO_ERROR){}
        if(!ensureSize(w,h)) return false;
        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const int savedRawSlot=rawSlot;
        GLuint bRaw=bRawRing[rawSlot];
        rawSlot=(rawSlot+1)%kRawSlots;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,bRaw);
        glBufferData(GL_SHADER_STORAGE_BUFFER,GLsizeiptr(size_t(w)*size_t(h)*sizeof(float)),rawDepth,GL_STREAM_DRAW);
        bRaw=alignDepth(bRaw,w,h,anchorFwd,anchorRev,guideTex,overlayMaskTex);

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
        const float halfLimit=std::min(.5f,.068f/std::max(shift,1.e-6f));
        bindProg(pBox7Relief,lBox7Relief);
        glUniform1f(lBox7Relief.uExtra1,halfLimit);
        glUniform1f(lBox7Relief.uExtra2,preset.depthScale);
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
    bool buildLdiBandRange(GLuint outRangeTex,GLuint fgTex,int w,int h,float shift,float convBase,float hpX,float rectScale=1.0f){
        if(!hasLdi||!ldiHasHistory||!outRangeTex||!fgTex||w<=0||h<=0||w>648||w!=ldiAllocW||h!=ldiAllocH) return false;
        if(!std::isfinite(shift)||shift<=0.f) return false;
        if(!std::isfinite(rectScale)||rectScale<=0.f) rectScale=1.0f;
        if(outRangeTex==lastRangeTex && fgTex==lastRangeFgTex && ldiSerial==lastRangeSerial && w==lastRangeW && h==lastRangeH &&
           std::abs(shift-lastRangeShift)<1e-6f && std::abs(convBase-lastRangeConv)<1e-6f &&
           std::abs(hpX-lastRangeHpX)<1e-5f && std::abs(rectScale-lastRangeRectScale)<1e-6f){
            return true;
        }
        glUseProgram(pBuildBandRange);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,fgTex);
        glUniform1i(lBandRange.uFgTex,0);
        glUniform1i(lBandRange.uW,w);
        glUniform1i(lBandRange.uH,h);
        glUniform1f(lBandRange.uOffset,shift*rectScale);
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
        if(glGetError()!=GL_NO_ERROR){
            lastRangeSerial=0;
            return false;
        }
        lastRangeTex=outRangeTex; lastRangeFgTex=fgTex; lastRangeSerial=ldiSerial;
        lastRangeW=w; lastRangeH=h;
        lastRangeShift=shift; lastRangeConv=convBase; lastRangeHpX=hpX; lastRangeRectScale=rectScale;
        return true;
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

    // Midpoint 2x interpolation LDI: warps pre-Lipschitz depth A/B by the midpoint
    // guide, builds a fresh two-layer decomposition, inpaints colors and band range.
    // Strictly stateless w.r.t. real-frame temporal/LDI/pool state (bLdiState,
    // tBgPool*, ldiSlot, bgPoolSlot, bOutLast, bBgAffine, bLdiStats, lastRange*).
    bool runMidLdi(GLuint preDepthA, GLuint preDepthB,
                   GLuint ctrlA, GLuint ctrlB,
                   GLuint rgbA, GLuint rgbB,
                   GLuint midGuideTex, GLuint midColorTex,
                   GLuint outCtrlTex, GLuint outBgTex, GLuint outFgTex, GLuint outRangeTex,
                   int w, int h, int colorW, int colorH,
                   float shift, float convBase, float hpX, float phase,
                   GLuint overlayMaskTex = 0, float rectScale = 1.0f){
        if(!init()||!hasLdi||!pMidDepthInterp||!pScaleMidAffine
           ||!preDepthA||!preDepthB||!ctrlA||!ctrlB||!rgbA||!rgbB
           ||!midGuideTex||!midColorTex||!outCtrlTex||!outBgTex||!outFgTex||!outRangeTex
           ||w<=0||h<=0||w>648||colorW<=0||colorH<=0
           ||!std::isfinite(shift)||shift<=0.f||!std::isfinite(phase)) return false;
        if(!std::isfinite(convBase)) convBase=0.f;
        if(phase<0.f) phase=0.f;
        if(phase>1.f) phase=1.f;
        if(!std::isfinite(rectScale)||rectScale<=0.f) rectScale=1.0f;
        if(!ensureSize(w,h)||!ensureLdiSize(w,h)||!ensureLdiColorSize(colorW,colorH)) return false;

        const GLuint gx=(GLuint(w)+7u)/8u;
        const GLuint gy=(GLuint(h)+7u)/8u;
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*w);
        const int hasOv=(overlayMaskTex!=0)?1:0;

        while(glGetError()!=GL_NO_ERROR){}

        // 1. Midpoint pre-depth / base blend -> bMidPre, bMidBase, tMidPreDepth.
        glUseProgram(pMidDepthInterp);
        glUniform1i(lMidInterp.uW,w);
        glUniform1i(lMidInterp.uH,h);
        glUniform1f(lMidInterp.uPhase,phase);
        glUniform1i(lMidInterp.uPreDepthA,0);
        glUniform1i(lMidInterp.uPreDepthB,1);
        glUniform1i(lMidInterp.uCtrlA,2);
        glUniform1i(lMidInterp.uCtrlB,3);
        glUniform1i(lMidInterp.uMidGuide,4);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,preDepthA);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,preDepthB);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,ctrlA);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,ctrlB);
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D,midGuideTex);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bMidPre);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bMidBase);
        glBindImageTexture(0,tMidPreDepth,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        for(int u=4;u>=0;--u){ glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0); }
        glActiveTexture(GL_TEXTURE0);

        // 2. Midpoint affine pool (bBgAffine B->A -> bMidAffine M->B/M->A).
        glUseProgram(pScaleMidAffine);
        glUniform1f(lScaleMidAffine.uPhase,phase);
        glUniform1i(lScaleMidAffine.uHasBaseAff,ldiHasHistory?1:0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bBgAffine);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bMidAffine);
        glDispatchCompute(1,1,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // Reset midpoint-only stats + indirect args (real bLdiStats untouched).
        {
            uint32_t zStats[16]{};
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,bMidStats);
            glBufferData(GL_SHADER_STORAGE_BUFFER,sizeof(zStats),zStats,GL_DYNAMIC_DRAW);
            uint32_t indInit[4]={0u,4u,4u,0u};
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,bIndirectArgs);
            glBufferData(GL_SHADER_STORAGE_BUFFER,sizeof(indInit),indInit,GL_DYNAMIC_DRAW);
        }

        // 3. Fresh two-layer decomposition of the blended midpoint depth.
        if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,overlayMaskTex); }
        glUseProgram(pLdiDecompose);
        glUniform1i(lLdiDecomp.uW,w);
        glUniform1i(lLdiDecomp.uH,h);
        glUniform1f(lLdiDecomp.uDx,dx);
        glUniform1f(lLdiDecomp.uShift,shift);
        glUniform1i(lLdiDecomp.uHasOverlay,hasOv);
        glUniform1i(lLdiDecomp.uReset,1);
        glUniform1i(lLdiDecomp.uHasFlow,0);
        glUniform1i(lLdiDecomp.uHasFwdFlow,0);
        glUniform1i(lLdiDecomp.uOverlayMask,hasOv?1:0);
        glUniform1i(lLdiDecomp.uRevFlow,0);
        glUniform1i(lLdiDecomp.uFwdFlow,0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bMidPre);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bMidBase);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bLdiState[0]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bMidLdiTmp);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        if(hasOv){ glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,0); }
        glActiveTexture(GL_TEXTURE0);

        // 4. Vertical coherence + feather -> bMidLdiFinal, outCtrlTex, tMidPreDepth.
        glUseProgram(pLdiVertCtrl);
        glUniform1i(lLdiVertCtrl.uW,w);
        glUniform1i(lLdiVertCtrl.uH,h);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bMidLdiTmp);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bMidLdiFinal);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bMidStats);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bMidPre);
        glBindImageTexture(0,outCtrlTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindImageTexture(1,tMidPreDepth,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glDispatchCompute(gx,gy,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);

        // Clear midpoint sparse outputs before indirect tile dispatch so inactive tiles
        // never retain stale foreground strips from earlier midpoint frames.
        if(pClearLdiOut!=0){
            glUseProgram(pClearLdiOut);
            glUniform1i(lClearLdiOut.uColorW,colorW);
            glUniform1i(lClearLdiOut.uColorH,colorH);
            glBindImageTexture(0,outBgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(1,outFgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glDispatchCompute((GLuint(colorW)+7u)/8u,(GLuint(colorH)+7u)/8u,1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        }

        // 5. Active tile list from outCtrlTex.
        const GLuint tileW=(GLuint(colorW)+31u)/32u, tileH=(GLuint(colorH)+31u)/32u;
        glUseProgram(pBuildActiveTiles);
        glUniform1i(lBuildTiles.uW,w);
        glUniform1i(lBuildTiles.uH,h);
        glUniform1i(lBuildTiles.uColorW,colorW);
        glUniform1i(lBuildTiles.uColorH,colorH);
        glUniform1i(lBuildTiles.uTileW,(GLint)tileW);
        glUniform1i(lBuildTiles.uTileH,(GLint)tileH);
        glUniform1i(lBuildTiles.uCtrlTex,0);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,outCtrlTex);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bActiveTiles);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bIndirectArgs);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bMidStats);
        glDispatchCompute((tileW+7u)/8u,(tileH+7u)/8u,1);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,0);

        // 6. Sparse LDI color evaluation (L1a uses real frame B/A, L1b uses the
        //    current causal bg pool warped by bMidAffine).
        const int poolReset=(ldiHasHistory && poolColorFresh)?0:1;
        const int useFlow=ldiHasHistory?1:0;
        glUseProgram(pLdiBgFgSparse);
        glUniform1i(lLdiSparse.uW,w);
        glUniform1i(lLdiSparse.uH,h);
        glUniform1i(lLdiSparse.uColorW,colorW);
        glUniform1i(lLdiSparse.uColorH,colorH);
        glUniform1i(lLdiSparse.uHasOverlay,hasOv);
        glUniform1i(lLdiSparse.uHasFlow,useFlow);
        glUniform1i(lLdiSparse.uReset,poolReset);
        glUniform1i(lLdiSparse.uFutCount,2);
        glUniform1i(lLdiSparse.uFutOvMask,0);
        glUniform1i(lLdiSparse.uColorGuide,0);
        glUniform1i(lLdiSparse.uCtrlTex,1);
        glUniform1i(lLdiSparse.uOverlayMask,2);
        glUniform1i(lLdiSparse.uBgPoolColPrev,3);
        glUniform1i(lLdiSparse.uBgPoolGeomPrev,4);
        glUniform1i(lLdiSparse.uPreDepthTex,11);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,midColorTex);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,outCtrlTex);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D,hasOv?overlayMaskTex:midGuideTex);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,tBgPoolCol[bgPoolSlot]);
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D,tBgPoolGeom[bgPoolSlot]);
        const GLuint futGuide[3]={rgbB,rgbA,midGuideTex};
        const GLuint futDepth[3]={preDepthB,preDepthA,tMidPreDepth};
        for(int j=0;j<3;++j){
            glUniform1i(lLdiSparse.uFutGuide[j],5+j);
            glUniform1i(lLdiSparse.uFutDepth[j],8+j);
            glActiveTexture(GL_TEXTURE5+j); glBindTexture(GL_TEXTURE_2D,futGuide[j]);
            glActiveTexture(GL_TEXTURE8+j); glBindTexture(GL_TEXTURE_2D,futDepth[j]);
            glUniform1i(lLdiSparse.uFutOverlay[j],12+j);
            glActiveTexture(GL_TEXTURE12+j);
            glBindTexture(GL_TEXTURE_2D,hasOv?overlayMaskTex:midGuideTex);
        }
        glActiveTexture(GL_TEXTURE11); glBindTexture(GL_TEXTURE_2D,tMidPreDepth);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,bMidAffine);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,bActiveTiles);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,bMidStats);
        glBindImageTexture(0,outBgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindImageTexture(1,outFgTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,bIndirectArgs);
        glDispatchComputeIndirect(0);
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER,0);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        for(int u=14;u>=0;--u){ glActiveTexture(GL_TEXTURE0+u); glBindTexture(GL_TEXTURE_2D,0); }
        glActiveTexture(GL_TEXTURE0);

        // 7. Band range for the midpoint (bMidLdiFinal + outFgTex -> outRangeTex).
        glUseProgram(pBuildBandRange);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,outFgTex);
        glUniform1i(lBandRange.uFgTex,0);
        glUniform1i(lBandRange.uW,w);
        glUniform1i(lBandRange.uH,h);
        glUniform1f(lBandRange.uOffset,shift*rectScale);
        glUniform1f(lBandRange.uConvBase,convBase);
        glUniform1f(lBandRange.uHpX,hpX);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,bMidLdiFinal);
        glBindImageTexture(0,outRangeTex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glDispatchCompute(1,GLuint(h),1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        glBindTexture(GL_TEXTURE_2D,0);
        glUseProgram(0);
        if(glGetError()!=GL_NO_ERROR){
            while(glGetError()!=GL_NO_ERROR){}
            return false;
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
        GLuint progs[]={pAlignDepth,pTemporal,pSurfaceHistory,pDespike,pGuidedInitH4,pGuidedV4AB,pBoxR2AB,
                        pChromaDistBlend,pChromaBilat,pBox7Relief,pCameraDepth,pSeed,pReconstruct,pShape,pLipH,pLipV,
                        pNarrowProtect,pLipProtH,pLipProtV,pLipProtVImg,
                        pDepthPropagate,pLipVImg,
                        pLdiDecompose,pLdiVertCtrl,pUpdateBgPool,pBuildActiveTiles,pLdiBgFgSparse,
                        pFitBgAffine,pBuildBandRange,pStorePreDepth,pClearLdiOut,
                        pMidDepthInterp,pScaleMidAffine};
        for(GLuint p:progs) if(p) glDeleteProgram(p);
        for(int i=0;i<2;++i) if(statsFence[i]) glDeleteSync(statsFence[i]);
        for(GLuint b:bStatsCopy) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bRawRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bOutRing) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bSurfaceHistory) if(b) glDeleteBuffers(1,&b);
        for(GLuint b:bTempState) if(b) glDeleteBuffers(1,&b);
        if(bTempPersist) glDeleteBuffers(1,&bTempPersist);
        if(bTempOut) glDeleteBuffers(1,&bTempOut);
        for(GLuint b:bLdiState) if(b) glDeleteBuffers(1,&b);
        if(bLdiTmp) glDeleteBuffers(1,&bLdiTmp);
        for(GLuint t:tBgPoolCol) if(t) glDeleteTextures(1,&t);
        for(GLuint t:tBgPoolGeom) if(t) glDeleteTextures(1,&t);
        if(tPreDepth) glDeleteTextures(1,&tPreDepth);
        if(tMidPreDepth) glDeleteTextures(1,&tMidPreDepth);
        GLuint ldiBufs[]={bActiveTiles,bIndirectArgs,bBgAffine,bLdiStats,
                          bMidPre,bMidBase,bMidLdiTmp,bMidLdiFinal,bMidAffine,bMidStats};
        for(GLuint b:ldiBufs) if(b) glDeleteBuffers(1,&b);
        GLuint bufs[]={bClean,bVec4,bVec4Tmp,bAB,bABTmp,bDRD,bV,bBoxTmp};
        for(GLuint b:bufs) if(b) glDeleteBuffers(1,&b);
    }
};
