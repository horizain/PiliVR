#pragma once
#include "common.h"

// An OpenXR sub-image keeps referring to the most recently released image.
// Reuse static quads across head poses instead of copying them at the HMD rate.
struct Swap {
    XrSwapchain handle{};
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    int w=0,h=0;
    GLuint fbo=0;
    bool valid=false;
    Swap()=default;
    Swap(const Swap&)=delete;
    Swap& operator=(const Swap&)=delete;
    void init(XrSession session,int width,int height,int64_t format,bool transfer=false) {
        w=width;h=height;
        XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        ci.usageFlags=XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT|XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        if(transfer)ci.usageFlags|=XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
        ci.format=format;ci.width=w;ci.height=h;
        ci.sampleCount=ci.faceCount=ci.arraySize=ci.mipCount=1;
        XR(xrCreateSwapchain(session,&ci,&handle));
        uint32_t n;
        XR(xrEnumerateSwapchainImages(handle,0,&n,nullptr));
        images.resize(n,{XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
        XR(xrEnumerateSwapchainImages(handle,n,&n,reinterpret_cast<XrSwapchainImageBaseHeader*>(images.data())));
        glGenFramebuffers(1,&fbo);
    }
    XrSwapchainSubImage image() const {return {handle,{{0,0},{w,h}},0};}
    GLuint begin(){
        uint32_t idx=0;
        XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
        XR(xrAcquireSwapchainImage(handle,&ai,&idx));
        XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        wi.timeout=XR_INFINITE_DURATION;
        XR(xrWaitSwapchainImage(handle,&wi));
        GLuint tex=images.at(idx).image;
        attach(fbo,tex);
        glViewport(0,0,w,h);
        return tex;
    }
    void end(){
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glFlush();
        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        XR(xrReleaseSwapchainImage(handle,&ri));
        valid=true;
    }
    ~Swap(){
        if(fbo)glDeleteFramebuffers(1,&fbo);
        if(handle)xrDestroySwapchain(handle);
    }
};

// Allocate a complete replacement before retiring the old set. The film and
// UI use the system's quad image limit, independent of the projection limit.
struct RenderSet {
    // Browse and playback controls have different logical heights. Keeping
    // separate swapchains prevents the 640px transport HUD from being
    // stretched into the taller browse layer.
    Swap eye[2],film[2],ui[2],browse[2];
    GLuint high=0,highFbo=0,hud=0;
    int size=0,projection=0,hudWidth=0,hudHeight=0;
    bool hadPointer=false;
    uint64_t filmId=0,hudVersion=0,drawnVersion=0;
    int drawnPanel=HIDDEN;
    int lastHover=-1;
    void init(XrSession session,int width,int maxEye,int64_t format){
        size=width;
        projection=std::min(width,maxEye);
        for(int i=0;i<2;i++){
            eye[i].init(session,projection,projection,format);
            film[i].init(session,width,videoHeight(width),format,true);
            ui[i].init(session,width,panelPixels(width,BAR),format);
            browse[i].init(session,width,panelPixels(width,BROWSE),format);
        }
        if(width>projection){
            high=makeTexture(width,width,format);
            glGenFramebuffers(1,&highFbo);
            attach(highFbo,high);
            glBindFramebuffer(GL_FRAMEBUFFER,0);
        }
        glcheck("render targets");
    }
    void upload(const App& app){
        glActiveTexture(GL_TEXTURE0);
        int rows=panelPixels(app.uiWidth,app.panel);
        if(hudWidth!=app.uiWidth||hudHeight!=rows){
            if(hud)glDeleteTextures(1,&hud);
            hudWidth=app.uiWidth;
            hudHeight=rows;
            hud=makeTexture(hudWidth,hudHeight);
        }
        glBindTexture(GL_TEXTURE_2D,hud);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,hudWidth,hudHeight,GL_RGBA,GL_UNSIGNED_BYTE,app.ui.data());
        glcheck("UI upload");
        hudVersion=app.uiVersion;
    }
    // Browse has its own UI swapchain. The movie quads remain available beside it.
    Swap& panelSwap(int kind,int i){
        return isBrowseKind(kind)?browse[i]:ui[i];
    }
    void beginEye(int i){
        eye[i].begin();
        if(high){
            glBindFramebuffer(GL_FRAMEBUFFER,highFbo);
            glViewport(0,0,size,size);
        }
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0,0,0,0);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    void endEye(int i){
        if(high){
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER,eye[i].fbo);
            glBlitFramebuffer(0,0,size,size,0,0,projection,projection,GL_COLOR_BUFFER_BIT,GL_LINEAR);
        }
        glcheck("controller projection");
        eye[i].end();
    }
    ~RenderSet(){
        if(highFbo)glDeleteFramebuffers(1,&highFbo);
        if(high)glDeleteTextures(1,&high);
        if(hud)glDeleteTextures(1,&hud);
    }
};

// Keep all structures and their pointers alive through xrEndFrame. There are
// two film quads + one UI quad, or two calibration quads without a film.
struct LayerList {
    XrCompositionLayerProjectionView views[2]{};
    XrCompositionLayerProjection projection{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerQuad quads[12]{};
    const XrCompositionLayerBaseHeader* headers[13]{};
    uint32_t count=0;
    void quad(XrSpace local,const Swap& sw,const XrPosef& pose,float width,XrEyeVisibility eye,bool alpha){
        require(count<12&&sw.valid,"invalid quad submission");
        auto& q=quads[count];
        q.type=XR_TYPE_COMPOSITION_LAYER_QUAD;
        q.space=local;q.eyeVisibility=eye;
        if(alpha)q.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        q.subImage=sw.image();q.pose=pose;q.size={width,width*sw.h/sw.w};
        headers[count++]=reinterpret_cast<const XrCompositionLayerBaseHeader*>(&q);
    }
    void pointers(XrSpace local){
        projection.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        projection.space=local;projection.viewCount=2;projection.views=views;
        headers[count++]=reinterpret_cast<const XrCompositionLayerBaseHeader*>(&projection);
    }
};
