// Linux host-only capture of the player's regular (non-interpolated) video path.
#include "Da2GlesReplay.cpp"
#include "stereo_projector.h"
#include "projected_bg_cache.h"
#include <GLES2/gl2ext.h>
#include <stdexcept>
#include <string>
#include "qnn_rgb.h"
#include "depth_normalization.h"
static void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
#include "generated.h"
#include "caption_gl.h"
#include "Da2Contour.h"

struct Source {
    GLuint rgb=0, fbo=0;
    Source(){
        rgb=makeTexture(1920,1080,GL_RGB8);
        glGenFramebuffers(1,&fbo);
    }
    void upload(const uint8_t* frame){
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,rgb);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1920,1080,GL_RGB,GL_UNSIGNED_BYTE,frame);
    }
    ~Source(){glDeleteTextures(1,&rgb);glDeleteFramebuffers(1,&fbo);}
};

extern "C" int reduceRgb(const uint8_t* frame,uint8_t* dst,int w,int h) try {
    static Source source;
    static GLuint reduce=program(reduce2dSrc);
    GLuint small=makeTexture(w,h);
    source.upload(frame);
    attach(source.fbo,small);
    glUseProgram(reduce);
    glUniform1i(glGetUniformLocation(reduce,"src"),0);
    glViewport(0,0,w,h);
    glDrawArrays(GL_TRIANGLES,0,3);
    std::vector<uint8_t> rgba(4*w*h);
    glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
    glDeleteTextures(1,&small);
    glcheck("reduce");
    pilivr_qnn::packRgb(rgba.data(),dst,w*h,pilivr_qnn::RgbLayout::NHWC);
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

struct OfflineZip : pilivr::DepthNormalization {
    using DepthNormalization::DepthNormalization;
    GLuint small=0,depth=0;
};

struct Replay {
    OfflineZip zip;
    DisparityGpu gpu;
    pilivr::StereoProjector projector;
    pilivr::ProjectedBgCache bgCache{true};
    int64_t nextPts=0;
    ContourProbe contour;
    Source source;
    CaptionLayers layers;
    GLuint soft=0;
    int W,H;
    GLuint output=0,diagnostic=0,mainProgram=0;
    Replay(int w,int h,int width,bool audit):zip(w,h),W(width),H(width*9/16){
        require(gpu.init(),"DisparityGpu init failed");
        zip.small=makeTexture(w,h);
        // The ordinary player projects source layers from G/B. A
        // scalar texture here silently benchmarks the fallback instead.
        zip.depth=makeTexture(w,h,GL_RGBA16F);
        output=makeTexture(2*W,H);
        mainProgram=program(stereo2dSrc);
        attach(source.fbo,output);
        if(audit)diagnostic=program(auditSrc);
    }
    ~Replay(){
        GLuint textures[]={zip.small,zip.depth,output};
        glDeleteTextures(3,textures);
        glDeleteProgram(mainProgram);glDeleteProgram(diagnostic);glDeleteTextures(1,&soft);
    }
    void pass(GLuint stereo,float shift,float conv,uint8_t* pixels){
        GLuint surface=contour.texture?contour.texture:zip.depth;
        GLuint reach=0;
        if(!contour.texture && shift>0.f){
            surface=projector.resolve(zip.depth,shift,conv,0,0,0.f,1.f,source.rgb);
            require(surface!=0,"source projection failed");
            reach=projector.reachTexture();
        }
        glBindFramebuffer(GL_FRAMEBUFFER,source.fbo);
        glUseProgram(stereo);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source.rgb);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D,surface);
        glActiveTexture(GL_TEXTURE5);glBindTexture(GL_TEXTURE_2D,reach);
        glUniform1i(glGetUniformLocation(stereo,"reachMap"),5);
        glUniform1i(glGetUniformLocation(stereo,"hasReachMap"),reach?1:0);
        const GLuint left=reach?projector.donorTexture(0):0;
        const GLuint right=reach?projector.donorTexture(1):0;
        glActiveTexture(GL_TEXTURE7);glBindTexture(GL_TEXTURE_2D,left);
        glActiveTexture(GL_TEXTURE8);glBindTexture(GL_TEXTURE_2D,right);
        glUniform1i(glGetUniformLocation(stereo,"donorL"),7);
        glUniform1i(glGetUniformLocation(stereo,"donorR"),8);
        glUniform1i(glGetUniformLocation(stereo,"hasDonorMap"),left && right);
        const bool hasBgCache=reach && bgCache.valid();
        glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,hasBgCache?bgCache.colorTex():0);
        glActiveTexture(GL_TEXTURE3);glBindTexture(GL_TEXTURE_2D,hasBgCache?bgCache.geomTex():0);
        glUniform1i(glGetUniformLocation(stereo,"bgCacheCol"),2);
        glUniform1i(glGetUniformLocation(stereo,"bgCacheGeom"),3);
        glUniform1i(glGetUniformLocation(stereo,"hasBgCache"),hasBgCache);
        glUniform1i(glGetUniformLocation(stereo,"movie"),0);
        glUniform1i(glGetUniformLocation(stereo,"depthMap"),1);
        glUniform1f(glGetUniformLocation(stereo,"convBase"),conv);
        glUniform1i(glGetUniformLocation(stereo,"sbs"),0);
        glUniform4f(glGetUniformLocation(stereo,"sourceRect"),0,0,1,1);
        glUniform1f(glGetUniformLocation(stereo,"offset"),shift);
        for(int eye=0;eye<2;eye++){
            glViewport(eye*W,0,W,H);
            glUniform1i(glGetUniformLocation(stereo,"eye"),eye);
            glUniform2f(glGetUniformLocation(stereo,"eyeOrigin"),float(eye*W),0.f);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glReadPixels(0,0,2*W,H,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
        for(int unit:{8,7,5,3,2}){
            glActiveTexture(GL_TEXTURE0+unit);
            glBindTexture(GL_TEXTURE_2D,0);
        }
        glActiveTexture(GL_TEXTURE0);
        glcheck("stereo2d");
    }
    void draw(float shift,float conv,uint8_t* pixels,uint8_t* audit){
        pass(mainProgram,shift,conv,pixels);
        if(audit)pass(diagnostic,shift,conv,audit);
    }
};
static Replay* replay=nullptr;
extern "C" int startReplay(int w,int h,int W,int audit) try{
    require(!replay,"Already started");
    replay=new Replay(w,h,W,audit);
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}
extern "C" void stopReplay(){delete replay;replay=nullptr;}

// The caller owns the pre-limit capture buffer for the entire replay.
extern "C" int enableContour(int mode,float* capture) try {
    require(replay && replay->contour.mode<0 && capture,"Bad contour probe");
    require(mode==0 || (mode>=1 && mode<=3 && replay->zip.w==448 && replay->zip.h==252),
            "Expected E4 448 for the contour candidate");
    replay->contour.init(mode,capture);
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

// Exercise the actual player normalization with and without keeping the dense
// motion history. The grid is continuous across rows (518 % 16 != 0).
extern "C" int checkLumaHistory(int w,int h) try {
    OfflineZip compact(w,h),full(w,h),alternating(w,h);
    std::vector<float> raw(w*h);
    for(int frame=0;frame<12;++frame){
        const int barX=(frame%3)*12,barY=(frame%4)*10;
        for(int i=0;i<w*h;++i){
            const int x=i%w,y=i/w;
            const bool bar=x<barX||x>=w-barX||y<barY||y>=h-barY;
            raw[i]=float((7*x+3*y+frame)%401)/400.f;
            for(int c=0;c<3;++c)
                compact.rgba[4*i+c]=bar?0:32+(x+y+3*c+frame)%90+(frame>=5?100:0);
        }
        if(frame==7)raw[0]=NAN; // invalid prediction hidden under the bars
        alternating.rgba=full.rgba=compact.rgba;
        const bool cut=compact.normalize(raw.data(),false,false,true,false);
        require(cut==full.normalize(raw.data(),false,false,true,true),"scene-cut mismatch");
        require(cut==alternating.normalize(raw.data(),false,false,true,frame%2!=0) &&
                alternating.framing.conv==full.framing.conv &&
                alternating.framing.scale==full.framing.scale,"luma layout transition");
        require(full.smooth==compact.smooth&&full.framing.conv==compact.framing.conv&&
                full.framing.scale==compact.framing.scale,"normalization mismatch");
        if(frame==7){
            require(cut&&!compact.history&&!full.history,"invalid depth retained history");
            continue;
        }
        for(int y=0;y<h;++y)for(int i=pilivr::firstSceneSample(w,y);i<(y+1)*w;i+=16)
            require(compact.lastLuma[i/16]==full.lastLuma[i],"luma sample drift");
    }
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

extern "C" int renderFrame(const uint8_t* rgb,const uint8_t* input,const float* raw,
                            uint8_t* result,uint8_t* audit,float* values,
                            const int* bounds,const uint8_t* layer) try {
    auto& r=*replay;
    auto& z=r.zip;
    r.source.upload(rgb);
    for(int i=0;i<z.n;i++){
        std::memcpy(&z.rgba[4*i],input+3*i,3);
        z.rgba[4*i+3]=255;
    }
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D,z.small);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,z.w,z.h,GL_RGBA,GL_UNSIGNED_BYTE,z.rgba.data());
    bool cut=z.normalize(raw,false,false,true,false);
    const auto optics=stereoProjection(2,10000,100,z.history?z.framing.scale:0.f,z.framing.conv,0,5.2f,3.1f,true);
    const float shift=optics.shift,conv=optics.conv;
    const auto preset=DisparityPreset::fromInt(0);
    auto* params=z.lastTempParams.enabled?&z.lastTempParams:nullptr;
    if(!params)r.gpu.resetTemporal();
    if(z.history)
        require(r.gpu.run(z.smooth.data(),z.small,z.depth,z.w,z.h,shift,16.f/9,params,0,0,true,preset),"DisparityGpu failed");
    if(z.history && shift>0.f && r.contour.mode<0){
        pilivr::ProjectedBgInputs bg;
        bg.rgb=r.source.rgb;bg.layeredDepth=z.depth;
        bg.rgbW=1920;bg.rgbH=1080;bg.depthW=z.w;bg.depthH=z.h;
        // The replay API supplies ordered frames without media timestamps.
        bg.pts=r.nextPts;
        r.nextPts+=33333333;
        bg.cut=cut;
        const auto& active=z.lastActiveRect;
        if(active.valid())bg.active={float(active.x0)/z.w,float(active.y0)/z.h,
                                     float(active.x1)/z.w,float(active.y1)/z.h};
        require(r.bgCache.update(bg),"ProjectedBgCache update failed");
    }else r.bgCache.reset();
    if(!z.history && r.contour.mode>=0){
        r.contour.valid=false;
        std::fill_n(r.contour.capture,r.contour.mode?ContourProbe::W*ContourProbe::H:z.n,.5f);
    }else if(r.contour.mode>=0)
        r.contour.run(r.gpu,r.source.rgb,shift,cut||!params||params->reset);
    r.pass(r.mainProgram,shift,conv,result);
    const CaptionBox box=bounds?CaptionBox{bounds[0],bounds[1],bounds[2],bounds[3]}:CaptionBox{};
    if(box)r.layers.protect(r.source.rgb,box,z.w,z.h,shift,r.W,r.H,r.W,r.H);
    if(layer){
        if(!r.soft)r.soft=makeTexture(1920,1080);
        glBindTexture(GL_TEXTURE_2D,r.soft);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1920,1080,GL_RGBA,GL_UNSIGNED_BYTE,layer);
        const float transform[]={1,0,0,0,0,-1,0,0,0,0,1,0,0,1,0,1};
        r.layers.overlay2D(r.soft,transform,r.W,r.H,r.W,r.H);
    }
    if(box||layer)glReadPixels(0,0,2*r.W,r.H,GL_RGBA,GL_UNSIGNED_BYTE,result);
    if(audit)r.pass(r.diagnostic,shift,conv,audit);
    glcheck("readback");
    values[0]=shift;values[1]=conv;values[2]=float(cut);
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

// A top-left marker and a centered foreground stripe test the actual shader,
// both eye viewports and the GL-to-video row order independently of QNN.
extern "C" int checkEyes() try {
    Replay r(448,252,960,false);
    std::vector<uint8_t> rgb(1920*1080*3), out(1920*540*4);
    for(int y=0;y<1080;y++)for(int x=0;x<1920;x++){
        const auto p=3*(y*1920+x);
        if(x>=944&&x<976)rgb[p]=255;
        if(x<128&&y<128)rgb[p+1]=255;
    }
    r.source.upload(rgb.data());
    glBindTexture(GL_TEXTURE_2D,r.zip.depth);
    std::vector<float> dep(448*252*4,0.f);
    for(size_t i=0;i<dep.size();i+=4){dep[i]=.8f;dep[i+3]=1.f;}
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,448,252,GL_RGBA,GL_FLOAT,dep.data());
    for(float shift:{0.f,.03f}){
        r.draw(shift,.1f,out.data(),nullptr);
        for(int j=0;j<2;j++){
            int base=j*960;
            require(out[4*(530*1920+base+10)+1]==255 && out[4*(10*1920+base+10)+1]==0,"Vertical orientation");
            double s=0,n=0;
            for(int x=0;x<960;x++)if(out[4*(270*1920+base+x)]>128){s+=x+.5;n++;}
            double expected=480+(j?-1:1)*shift*960*.2;
            require(n>0&&std::abs(s/n-expected)<1.,"Eye order or displacement");
        }
    }
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

extern "C" int checkOverlay2D() try {
    const int W=64,H=64,LW=128,LH=128;
    GLuint fbo=0,dst=makeTexture(2*W,H),layer=makeTexture(LW,LH);
    glGenFramebuffers(1,&fbo);
    attach(fbo,dst);
    std::vector<uint8_t> px(LW*LH*4,0);
    for(int y=56;y<72;y++)for(int x=56;x<72;x++){
        uint8_t* p=&px[4*(y*LW+x)];
        p[0]=255;p[1]=235;p[2]=30;p[3]=255;
    }
    glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,layer);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,LW,LH,GL_RGBA,GL_UNSIGNED_BYTE,px.data());
    const float ident[]={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    CaptionLayers layers;
    auto centroid=[&](float disparityShift){
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glViewport(0,0,2*W,H);
        glClearColor(0,0,0,0);glClear(GL_COLOR_BUFFER_BIT);
        layers.overlay2D(layer,ident,W,H,W,H,disparityShift);
        std::vector<uint8_t> out(4*2*W*H);
        glReadPixels(0,0,2*W,H,GL_RGBA,GL_UNSIGNED_BYTE,out.data());
        double sx[2]={0,0},n[2]={0,0};
        for(int eye=0;eye<2;eye++)for(int y=0;y<H;y++)for(int x=0;x<W;x++){
            const uint8_t a=out[4*(y*2*W+eye*W+x)+3];
            if(a>128){sx[eye]+=x+.5;n[eye]+=1;}
        }
        require(n[0]>0&&n[1]>0,"overlay2D missing subtitle texels");
        return std::array<double,2>{sx[0]/n[0],sx[1]/n[1]};
    };
    // Starting with blending disabled must leave it disabled.
    glDisable(GL_BLEND);
    const auto base=centroid(0.f);
    require(!glIsEnabled(GL_BLEND),"overlay2D leaked GL_BLEND enable");
    // Non-default blend state must survive intact.
    glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    const auto shifted=centroid(.1f);
    require(glIsEnabled(GL_BLEND)==GL_TRUE,"overlay2D clobbered GL_BLEND enable");
    GLint sRGB=0,dRGB=0;
    glGetIntegerv(GL_BLEND_SRC_RGB,&sRGB);glGetIntegerv(GL_BLEND_DST_RGB,&dRGB);
    require(sRGB==GL_SRC_ALPHA&&dRGB==GL_ONE_MINUS_SRC_ALPHA,"overlay2D clobbered blend func");
    glDisable(GL_BLEND);
    // eye==0 uses -disparityShift and eye==1 uses +disparityShift in sampled UV.x:
    // the left feature moves right by +0.1*w and the right feature left by -0.1*w on screen.
    require(std::abs((shifted[0]-base[0])-0.1*W)<0.6,"overlay2D left eye shift wrong");
    require(std::abs((shifted[1]-base[1])+0.1*W)<0.6,"overlay2D right eye shift wrong");
    require(std::abs((shifted[0]+shifted[1])*.5-(base[0]+base[1])*.5)<0.3,"overlay2D lost stereo parity");
    // Also verify protect() restores blend state with default arguments.
    layers.protect(dst,CaptionBox{8,8,24,20},32,32,0.f,W,H,W,H);
    require(!glIsEnabled(GL_BLEND),"protect leaked GL_BLEND");
    glDeleteProgram(layers.hard);glDeleteProgram(layers.soft2d);
    layers.hard=layers.soft2d=0;
    glBindFramebuffer(GL_FRAMEBUFFER,0);
    GLuint texs[2]={dst,layer};glDeleteTextures(2,texs);
    glDeleteFramebuffers(1,&fbo);
    glcheck("checkOverlay2D");
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

extern "C" int checkStereoModes() try {
    const int W=64,H=36;
    GLuint fbo=0,dst=makeTexture(2*W,H),src=makeTexture(64,32),depth=makeTexture(16,16,GL_R16F);
    glGenFramebuffers(1,&fbo);attach(fbo,dst);
    std::vector<float> dep(16*16,.5f);
    glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depth);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,16,16,GL_RED,GL_FLOAT,dep.data());
    const GLuint shader=program(stereo2dSrc);
    auto draw=[&](int sbs,float off,int edge=-1,float fade=-1,bool setInv=false,bool setRect=true){
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glUseProgram(shader);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,src);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depth);
        glUniform1i(glGetUniformLocation(shader,"movie"),0);
        glUniform1i(glGetUniformLocation(shader,"depthMap"),1);
        glUniform1f(glGetUniformLocation(shader,"offset"),off);
        glUniform1f(glGetUniformLocation(shader,"convBase"),.06f);
        glUniform1i(glGetUniformLocation(shader,"sbs"),sbs);
        if(setRect)glUniform4f(glGetUniformLocation(shader,"sourceRect"),0,0,1,1);
        if(setInv)glUniform2f(glGetUniformLocation(shader,"invMovieSize"),1.f/64,1.f/32);
        if(edge>=0){
            glUniform1i(glGetUniformLocation(shader,"edgeMode"),edge);
            glUniform1f(glGetUniformLocation(shader,"fadeStrength"),fade>0?fade:.16f);
        }
        for(int eye=0;eye<2;eye++){
            glViewport(eye*W,0,W,H);
            glUniform1i(glGetUniformLocation(shader,"eye"),eye);
            glUniform2f(glGetUniformLocation(shader,"eyeOrigin"),float(eye*W),0.f);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        std::vector<uint8_t> out(4*2*W*H);
        glReadPixels(0,0,2*W,H,GL_RGBA,GL_UNSIGNED_BYTE,out.data());
        return out;
    };
    auto upload=[&](int mode){ // 0: L|R, 1: top=L bottom=R, 2: solid white
        std::vector<uint8_t> p(64*32*4,255);
        for(int y=0;y<32;y++)for(int x=0;x<64;x++){
            uint8_t* q=&p[4*(y*64+x)];
            if(mode==0){q[0]=x<32?200:40;q[1]=x<32?40:200;q[2]=40;}
            else if(mode==1){q[0]=y<16?200:40;q[1]=y<16?40:200;q[2]=40;}
            else {q[0]=200;q[1]=180;q[2]=160;}
        }
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,src);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,64,32,GL_RGBA,GL_UNSIGNED_BYTE,p.data());
    };
    auto at=[&](const std::vector<uint8_t>& b,int x,int y){
        return std::array<int,4>{b[4*(y*2*W+x)],b[4*(y*2*W+x)+1],b[4*(y*2*W+x)+2],b[4*(y*2*W+x)+3]};
    };
    upload(0);
    const auto fallback=draw(0,.03f),explicitU=draw(0,.03f,0,.16f,true);
    require(fallback==explicitU,"stereo2d unset-uniform fallback changed pixels");
    for(int mode:{1,2}){
        const auto out=draw(mode,0.f);
        const auto l=at(out,W/2,H/2),r=at(out,W+W/2,H/2);
        require(l[0]>180&&l[1]<80&&r[1]>180&&r[0]<80,"SBS L|R eye assignment wrong");
    }
    upload(1);
    const auto ou=draw(3,0.f);
    require(at(ou,W/2,3*H/4)[0]>180&&at(ou,W/2,H/4)[0]>180,"Over-Under L must sample top");
    require(at(ou,W+W/2,3*H/4)[1]>180&&at(ou,W+W/2,H/4)[1]>180,"Over-Under R must sample bottom");
    upload(2);
    const auto plain=draw(0,0.f,0,.16f,true),faded=draw(0,0.f,1,.16f,true);
    for(int eye=0;eye<2;eye++){
        const auto pc=at(plain,eye*W+W/2,H/2),fc=at(faded,eye*W+W/2,H/2);
        require(pc[3]==255&&fc[3]==255&&fc[0]==200,"edgeMode fade changed opaque center");
        const auto ec=at(faded,eye*W,0);
        require(ec[3]<64&&ec[0]<=ec[3]+1,"edgeMode border must fade premultiplied alpha");
        const auto oc=at(faded,eye*W+W-1,H-1);
        require(std::abs(ec[3]-oc[3])<=1,"edgeMode fade not symmetric");
    }
    glDeleteProgram(shader);
    glDeleteFramebuffers(1,&fbo);
    GLuint texs[3]={dst,src,depth};glDeleteTextures(3,texs);
    glcheck("checkStereoModes");
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}

#include "caption.h"
extern "C" void protectText(uint8_t* input,int w,int h,int* box){
    std::vector<uint8_t> pixels(4*w*h,255);
    for(int i=0;i<w*h;i++)std::memcpy(&pixels[i*4],input+i*3,3);
    CaptionFilter detector;
    auto b=detector.apply(pixels.data(),w,h);
    box[0]=b.left;box[1]=b.top;box[2]=b.right;box[3]=b.bottom;
    if(b)pilivr_qnn::packRgb(pixels.data(),input,w*h,pilivr_qnn::RgbLayout::NHWC);
}

// Exercise the actual interpolation shader with deterministic zero flow.
// Blend on a single surface. At a disocclusion either endpoint can
// supply the farther visible layer, independent of time ordering.
extern "C" int checkMidpoint() try {
    const GLuint shader=program(intermediateSrc);
    GLuint fbo=0, textures[7]{};
    glGenFramebuffers(1,&fbo);
    textures[6]=makeTexture(32,32);
    attach(fbo,textures[6]);
    glUseProgram(shader);
    const char* names[]={"A","B","DA","DB","F","R"};
    uint8_t texels[6][4]={{255,0,0,255},{0,0,255,255},{180},{180},{0},{0}};
    for(int i=0;i<6;i++){
        textures[i]=makeTexture(1,1);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1,1,GL_RGBA,GL_UNSIGNED_BYTE,texels[i]);
        glUniform1i(glGetUniformLocation(shader,names[i]),i);
    }
    for(int i=0;i<6;i++){
        glActiveTexture(GL_TEXTURE0+i);
        glBindTexture(GL_TEXTURE_2D,textures[i]);
    }
    glViewport(0,0,32,32);
    glUniform1i(glGetUniformLocation(shader,"mid"),1);
    glUniform1f(glGetUniformLocation(shader,"offset"),.03f);
    for(int depth : {180,245,130}){
        glActiveTexture(GL_TEXTURE3);
        texels[3][0]=uint8_t(depth);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1,1,GL_RGBA,GL_UNSIGNED_BYTE,texels[3]);
        for(int eye=0;eye<2;eye++){
            glUniform1i(glGetUniformLocation(shader,"eye"),eye);
            glDrawArrays(GL_TRIANGLES,0,3);
            uint8_t rgba[4]{};
            glReadPixels(16,16,1,1,GL_RGBA,GL_UNSIGNED_BYTE,rgba);
            const int red=depth==180?128:depth>180?255:0;
            require(std::abs(rgba[0]-red)<=1 && std::abs(rgba[2]-(255-red))<=1,
                    "Midpoint layer rejection");
        }
    }
    glActiveTexture(GL_TEXTURE0);
    glDeleteProgram(shader);
    glDeleteTextures(7,textures);
    glDeleteFramebuffers(1,&fbo);
    glcheck("midpoint");
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}
