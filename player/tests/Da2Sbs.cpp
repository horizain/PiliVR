// Linux host-only capture of the player's regular (non-interpolated) video path.
#include "Da2GlesReplay.cpp"
#include <GLES2/gl2ext.h>
#include <stdexcept>
#include <string>
#include "qnn_rgb.h"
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

struct Replay {
    OfflineZip zip;
    DisparityGpu gpu;
    ContourProbe contour;
    Source source;
    CaptionLayers layers;
    GLuint soft=0;
    int W,H;
    GLuint output=0,diagnostic=0,mainProgram=0;
    Replay(int w,int h,int width,bool audit):zip(w,h),W(width),H(width*9/16){
        require(gpu.init(),"DisparityGpu init failed");
        zip.small=makeTexture(w,h);
        zip.depth=makeTexture(w,h,GL_R16F);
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
        glBindFramebuffer(GL_FRAMEBUFFER,source.fbo);
        glUseProgram(stereo);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,source.rgb);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D,contour.texture ? contour.texture : zip.depth);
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
    OfflineZip compact(w,h),full(w,h);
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
        full.rgba=compact.rgba;
        const bool cut=compact.normalize(raw.data());
        require(cut==full.normalize(raw.data(),false,false,true,true),"scene-cut mismatch");
        require(full.smooth==compact.smooth&&full.convState==compact.convState&&
                full.sceneScale==compact.sceneScale,"normalization mismatch");
        if(frame==7){
            require(cut&&!compact.history&&!full.history,"invalid depth retained history");
            continue;
        }
        for(int i=0;i<w*h;i+=16)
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
    bool cut=z.normalize(raw);
    const float shift=effectiveShift(2,10000,z.sceneScale,100);
    const float conv=computeSafeConv(z.convState,shift,5.2f,3.1f);
    auto* params=z.lastTempParams.enabled?&z.lastTempParams:nullptr;
    if(!params)r.gpu.resetTemporal();
    require(r.gpu.run(z.smooth.data(),z.small,z.depth,z.w,z.h,shift,16.f/9,params),"DisparityGpu failed");
    if(r.contour.mode>=0)
        r.contour.run(r.gpu,r.source.rgb,shift,cut||!params||params->reset);
    r.pass(r.mainProgram,shift,conv,result);
    const CaptionBox box{bounds[0],bounds[1],bounds[2],bounds[3]};
    if(box)r.layers.protect(r.source.rgb,box,z.w,z.h,shift,r.W,r.H,r.W,r.H);
    if(layer){
        if(!r.soft)r.soft=makeTexture(1920,1080);
        glBindTexture(GL_TEXTURE_2D,r.soft);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,1920,1080,GL_RGBA,GL_UNSIGNED_BYTE,layer);
        const float transform[]={1,0,0,0,0,-1,0,0,0,0,1,0,0,1,0,1};
        r.layers.overlay(r.soft,transform,r.W,r.H,r.W,r.H);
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
    std::vector<float> dep(448*252,0.8f);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,448,252,GL_RED,GL_FLOAT,dep.data());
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
// A red sample can blend with blue on the same surface, never across a cut in depth.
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
            require(depth==180 ? (std::abs(rgba[0]-128)<=1 && std::abs(rgba[2]-128)<=1)
                               : (rgba[0]>=254 && rgba[2]<=1), "Midpoint layer rejection");
        }
    }
    glActiveTexture(GL_TEXTURE0);
    glDeleteProgram(shader);
    glDeleteTextures(7,textures);
    glDeleteFramebuffers(1,&fbo);
    glcheck("midpoint");
    return 0;
} catch(const std::exception& e){LOGE("%s",e.what());return -1;}
