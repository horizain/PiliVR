#pragma once
#include <cstdlib>
#include "controls.h"
#include "refresh.h"
#include "disparity.h"

#include "pointing.h"
#include "glass.h"

#include "layers.h"
#include "lake.h"

struct Theater {
    App& app;
    JNIEnv* env;
    GLContext gl;
    XrInstance instance{};
    XrSystemId system{};
    XrSession session{};
    XrSpace local{},view{};
    bool running=false,focused=false,anchored=false,srgb=false;
    bool show=false,menu=false,latchedMenuActive=false;
    bool requireProjection=false;
    uint32_t maxLayerCount=16;
    int panelKind=HIDDEN,lastEyes=0;
    float previewNear=0;
    float previewFar = 0;
    Pointing pointing;
    Glass glass;
    std::vector<Target> targets,playlistTargets,settingsTargets;
    bool playlistVisible=false,settingsVisible=false,dockVisible=true;
    int testX=-1,testY=-1,testClick=0;
    int displayedStream=0,displayedMode=0,displayedStrength=-1;
    pilivr::MovieLatch movie;
    pilivr::ConsumerFenceTracker consumerFence;
    std::unique_ptr<Controls> controls;
    Refresh refresh;
    int maxEye=0;
    std::unique_ptr<RenderSet> renderSet;
    std::unique_ptr<Lake> lake;
    Screen screen;
    GLuint scene=0;
    GLint sceneTex=-1,sceneSrgb=-1,scenePanelKind=-1,sceneEye=-1,sceneHover=-1;
    GLint sceneLensCount=-1,sceneLenses=-1,sceneLightPoint=-1,sceneGuide=-1;
    GLint scenePanelSize=-1,sceneEdgeMode=-1,sceneFadeStrength=-1,sceneHoverStyle=-1;
    using CopyImage=void(*)(GLuint,GLenum,GLint,GLint,GLint,GLint,GLuint,GLenum,GLint,GLint,GLint,GLint,GLsizei,GLsizei,GLsizei);
    CopyImage copyImage=nullptr;
    int lastRate=0,lastLayerCount=-1,lastPanel=-1,displayedWidth=0;
    int drawnEdgeMode=-1;
    float drawnFadeStrength=-1.f;
    bool geometryChanged=true;
    bool cylinderSupported=false,lastCurvedFilm=false;
    HeadParallaxState parallaxState{};
    Clock::time_point lastParallaxAt=Clock::now();
    XrPosef origin{{0,0,0,1},{0,0,0}};
    Clock::time_point stats=Clock::now();
    int submitted=0,changes=0;
    Frame submittedFilm{};
    int requestedFilm=0,visibleFilm=0;
    bool submittedPair=false;
    pilivr::MotionDelivery delivery;
    std::vector<double> deliveryMs;
    std::thread worker;

    // Mixed-Reality Passthrough & smooth fade transition state (0.0=MR, 1.0=VR Lake)
    XrEnvironmentBlendMode blendMode=XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    XrEnvironmentBlendMode mrBlendMode=XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    bool supportsOpaqueBlend=true;
    bool hasPassthroughExt=false,passthroughActive=false,ptRunning=false;
    float envAnimT=1.f,envAlpha=1.f;
    Clock::time_point lastEnvTick=Clock::now();
    XrPassthroughFB passthroughHandle=XR_NULL_HANDLE;
    XrPassthroughLayerFB passthroughLayer=XR_NULL_HANDLE;
    PFN_xrCreatePassthroughFB pfnCreatePassthrough=nullptr;
    PFN_xrDestroyPassthroughFB pfnDestroyPassthrough=nullptr;
    PFN_xrPassthroughStartFB pfnPassthroughStart=nullptr;
    PFN_xrPassthroughPauseFB pfnPassthroughPause=nullptr;
    PFN_xrCreatePassthroughLayerFB pfnCreatePassthroughLayer=nullptr;
    PFN_xrDestroyPassthroughLayerFB pfnDestroyPassthroughLayer=nullptr;
    PFN_xrPassthroughLayerResumeFB pfnPassthroughLayerResume=nullptr;

    explicit Theater(App& a,JNIEnv* env):app(a),env(env){}
    void initPassthrough(){
        uint32_t bmCount=0;
        bool supportsOpaque=false,supportsAlphaBlend=false;
        if(XR_SUCCEEDED(xrEnumerateEnvironmentBlendModes(instance,system,
                XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,0,&bmCount,nullptr)) && bmCount>0){
            std::vector<XrEnvironmentBlendMode> modes(bmCount);
            if(XR_SUCCEEDED(xrEnumerateEnvironmentBlendModes(instance,system,
                    XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,bmCount,&bmCount,modes.data()))){
                std::string list;
                for(uint32_t i=0;i<bmCount;i++){
                    if(i)list+=",";
                    list+=std::to_string(int(modes[i]));
                    if(modes[i]==XR_ENVIRONMENT_BLEND_MODE_OPAQUE)supportsOpaque=true;
                    if(modes[i]==XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND)supportsAlphaBlend=true;
                }
                LOGI("BLEND_MODES count=%u [%s] opaque=%d alphaBlend=%d",
                     bmCount,list.c_str(),supportsOpaque?1:0,supportsAlphaBlend?1:0);
                supportsOpaqueBlend=supportsOpaque;
            }
        }
        const bool startPt=app.passthrough.load();
        envAnimT=startPt?0.f:1.f;
        envAlpha=envAnimT;
        if(hasPassthroughExt){
            XrSystemPassthroughPropertiesFB ptProps{XR_TYPE_SYSTEM_PASSTHROUGH_PROPERTIES_FB};
            XrSystemProperties sysProps{XR_TYPE_SYSTEM_PROPERTIES};
            sysProps.next=&ptProps;
            XrResult propRes=xrGetSystemProperties(instance,system,&sysProps);
            LOGI("PASSTHROUGH propRes=%d supportsPassthrough=%d",int(propRes),int(ptProps.supportsPassthrough));
            xrGetInstanceProcAddr(instance,"xrCreatePassthroughFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnCreatePassthrough));
            xrGetInstanceProcAddr(instance,"xrDestroyPassthroughFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnDestroyPassthrough));
            xrGetInstanceProcAddr(instance,"xrPassthroughStartFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnPassthroughStart));
            xrGetInstanceProcAddr(instance,"xrPassthroughPauseFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnPassthroughPause));
            xrGetInstanceProcAddr(instance,"xrCreatePassthroughLayerFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnCreatePassthroughLayer));
            xrGetInstanceProcAddr(instance,"xrDestroyPassthroughLayerFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnDestroyPassthroughLayer));
            xrGetInstanceProcAddr(instance,"xrPassthroughLayerResumeFB",reinterpret_cast<PFN_xrVoidFunction*>(&pfnPassthroughLayerResume));
            if(pfnCreatePassthrough && pfnCreatePassthroughLayer){
                XrPassthroughCreateInfoFB ptci{XR_TYPE_PASSTHROUGH_CREATE_INFO_FB};
                ptci.flags=startPt?XR_PASSTHROUGH_IS_RUNNING_AT_CREATION_BIT_FB:0;
                XrResult r=pfnCreatePassthrough(session,&ptci,&passthroughHandle);
                if(XR_SUCCEEDED(r)){
                    XrPassthroughLayerCreateInfoFB lci{XR_TYPE_PASSTHROUGH_LAYER_CREATE_INFO_FB};
                    lci.passthrough=passthroughHandle;
                    lci.flags=startPt?XR_PASSTHROUGH_IS_RUNNING_AT_CREATION_BIT_FB:0;
                    lci.purpose=XR_PASSTHROUGH_LAYER_PURPOSE_RECONSTRUCTION_FB;
                    r=pfnCreatePassthroughLayer(session,&lci,&passthroughLayer);
                    if(XR_SUCCEEDED(r)){
                        if(startPt){
                            if(pfnPassthroughStart)pfnPassthroughStart(passthroughHandle);
                            if(pfnPassthroughLayerResume)pfnPassthroughLayerResume(passthroughLayer);
                            ptRunning=true;
                        }
                        passthroughActive=true;
                        mrBlendMode=supportsOpaque?XR_ENVIRONMENT_BLEND_MODE_OPAQUE:
                                    (supportsAlphaBlend?XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND:XR_ENVIRONMENT_BLEND_MODE_OPAQUE);
                        blendMode=startPt?mrBlendMode:(supportsOpaqueBlend?XR_ENVIRONMENT_BLEND_MODE_OPAQUE:mrBlendMode);
                        LOGI("MR_MODE=XR_FB_passthrough startPt=%d blendMode=%d",startPt?1:0,int(blendMode));
                        return;
                    }else{
                        LOGE("xrCreatePassthroughLayerFB failed=%d",int(r));
                        if(pfnDestroyPassthrough)pfnDestroyPassthrough(passthroughHandle);
                        passthroughHandle=XR_NULL_HANDLE;
                    }
                }else{
                    LOGE("xrCreatePassthroughFB failed=%d",int(r));
                }
            }
        }
        if(supportsAlphaBlend){
            mrBlendMode=XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND;
            blendMode=startPt?mrBlendMode:(supportsOpaqueBlend?XR_ENVIRONMENT_BLEND_MODE_OPAQUE:mrBlendMode);
            LOGI("MR_MODE=ALPHA_BLEND startPt=%d blendMode=%d",startPt?1:0,int(blendMode));
        }else{
            mrBlendMode=XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
            blendMode=mrBlendMode;
            LOGI("MR_MODE=OPAQUE_ONLY");
        }
    }
    void setPassthroughRunning(bool run){
        if(!passthroughActive||run==ptRunning)return;
        ptRunning=run;
        if(run){
            if(pfnPassthroughStart)pfnPassthroughStart(passthroughHandle);
            if(pfnPassthroughLayerResume)pfnPassthroughLayerResume(passthroughLayer);
        }else{
            if(pfnPassthroughPause)pfnPassthroughPause(passthroughHandle);
        }
        geometryChanged=true;
        LOGI("PASSTHROUGH running=%d",run?1:0);
    }
    void init() {
        PFN_xrInitializeLoaderKHR load=nullptr;
        XR(xrGetInstanceProcAddr(XR_NULL_HANDLE,"xrInitializeLoaderKHR",reinterpret_cast<PFN_xrVoidFunction*>(&load)));
        require(load,"no OpenXR Android loader");
        XrLoaderInitInfoAndroidKHR loader{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
        loader.applicationVM=app.vm;loader.applicationContext=app.activity;
        XR(load(reinterpret_cast<XrLoaderInitInfoBaseHeaderKHR*>(&loader)));
        uint32_t n=0;
        XR(xrEnumerateInstanceExtensionProperties(nullptr,0,&n,nullptr));
        std::vector<XrExtensionProperties> exts(n,{XR_TYPE_EXTENSION_PROPERTIES});
        XR(xrEnumerateInstanceExtensionProperties(nullptr,n,&n,exts.data()));
        std::vector<const char*> names{XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME,XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME};
        auto enable=[&](const char* extension){
            for(auto& item:exts) if(!strcmp(item.extensionName,extension)){
                names.push_back(extension);return true;
            }
            return false;
        };
        bool bd=enable(XR_BD_CONTROLLER_INTERACTION_EXTENSION_NAME);
        bool ultra=enable(XR_BD_ULTRA_CONTROLLER_INTERACTION_EXTENSION_NAME);
        bool rateControl=enable(XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
        int skyType=enable(XR_KHR_COMPOSITION_LAYER_EQUIRECT2_EXTENSION_NAME)?2:
            enable(XR_KHR_COMPOSITION_LAYER_EQUIRECT_EXTENSION_NAME)?1:0;
        cylinderSupported = enable(XR_KHR_COMPOSITION_LAYER_CYLINDER_EXTENSION_NAME);
        hasPassthroughExt = enable(XR_FB_PASSTHROUGH_EXTENSION_NAME);
        LOGI("Extensions=%u bd=%d ultra=%d cylinder=%d fbPassthrough=%d",n,bd,ultra,cylinderSupported,hasPassthroughExt?1:0);
        XrInstanceCreateInfoAndroidKHR android{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
        android.applicationVM=app.vm;android.applicationActivity=app.activity;
        XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
        ci.next=&android;ci.applicationInfo.apiVersion=XR_MAKE_VERSION(1,0,27);
        strcpy(ci.applicationInfo.applicationName,"PiliVR 3D");
        strcpy(ci.applicationInfo.engineName,"PiliVR");
        ci.applicationInfo.engineVersion=1;ci.applicationInfo.applicationVersion=6;
        ci.enabledExtensionCount=uint32_t(names.size());ci.enabledExtensionNames=names.data();
        XR(xrCreateInstance(&ci,&instance));
        XrInstanceProperties props{XR_TYPE_INSTANCE_PROPERTIES};
        XR(xrGetInstanceProperties(instance,&props));
        LOGI("OpenXR runtime %s",props.runtimeName);
        XrSystemGetInfo si{XR_TYPE_SYSTEM_GET_INFO};
        si.formFactor=XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        XR(xrGetSystem(instance,&si,&system));
        XrSystemProperties device{XR_TYPE_SYSTEM_PROPERTIES};
        XR(xrGetSystemProperties(instance,system,&device));
        auto limits=device.graphicsProperties;
        maxLayerCount=limits.maxLayerCount;
        LOGI("LIMIT layers=%u maxSwap=%ux%u",limits.maxLayerCount,limits.maxSwapchainImageWidth,limits.maxSwapchainImageHeight);
        require(maxLayerCount>=4,"four OpenXR layers required");
        PFN_xrGetOpenGLESGraphicsRequirementsKHR requirements=nullptr;
        XR(xrGetInstanceProcAddr(instance,"xrGetOpenGLESGraphicsRequirementsKHR",reinterpret_cast<PFN_xrVoidFunction*>(&requirements)));
        XrGraphicsRequirementsOpenGLESKHR g{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
        XR(requirements(instance,system,&g));
        XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
        binding.display=gl.d;binding.config=gl.cfg;binding.context=gl.ctx;
        XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
        sci.systemId=system;sci.next=&binding;
        XR(xrCreateSession(instance,&sci,&session));
        initPassthrough();
        refresh.init(instance,session,rateControl);
        XrReferenceSpaceCreateInfo ref{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
        ref.poseInReferenceSpace.orientation.w=1;
        ref.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_LOCAL;
        XR(xrCreateReferenceSpace(session,&ref,&local));
        ref.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_VIEW;
        XR(xrCreateReferenceSpace(session,&ref,&view));
        controls=std::make_unique<Controls>(app,env,instance,session,bd,ultra);
        XR(xrEnumerateSwapchainFormats(session,0,&n,nullptr));
        std::vector<int64_t> formats(n);
        XR(xrEnumerateSwapchainFormats(session,n,&n,formats.data()));
        auto has=[&](GLenum x){return std::find(formats.begin(),formats.end(),x)!=formats.end();};
        srgb=has(GL_SRGB8_ALPHA8);
        require(srgb||has(GL_RGBA8),"no GLES8 XR color format");
        XrViewConfigurationView cfg[2]={{XR_TYPE_VIEW_CONFIGURATION_VIEW},{XR_TYPE_VIEW_CONFIGURATION_VIEW}};
        XR(xrEnumerateViewConfigurationViews(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,2,&n,cfg));
        require(n==2,"no stereo views");
        maxEye=int(std::min({limits.maxSwapchainImageWidth,limits.maxSwapchainImageHeight,
            cfg[0].maxImageRectWidth,cfg[0].maxImageRectHeight,cfg[1].maxImageRectWidth,cfg[1].maxImageRectHeight}));
        LOGI("LIMIT eye=%d recommended=%ux%u",maxEye,cfg[0].recommendedImageRectWidth,cfg[0].recommendedImageRectHeight);
        GLint major=0,minor=0;
        glGetIntegerv(GL_MAJOR_VERSION,&major);glGetIntegerv(GL_MINOR_VERSION,&minor);
        if(major>3||(major==3&&minor>=2))
            copyImage=reinterpret_cast<CopyImage>(eglGetProcAddress("glCopyImageSubData"));
        configure();
        lake=std::make_unique<Lake>();
        lake->init(app,env,session,skyType,srgb,maxLayerCount);
        pointing.init();
        pointing.window.distance=.001f*app.windowMm;
        pointing.window.width=.001f*app.windowWidthMm;
        scene=program(R"glsl(#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform highp sampler2D tex;
uniform bool srgb;
uniform int panelKind;
uniform vec2 panelSize;
uniform int edgeMode;
uniform float fadeStrength;
uniform int hoverStyle;
uniform vec4 hover;
uniform int lensCount;
uniform vec4 lenses[8];
uniform vec2 lightPoint;
uniform int eye;
uniform vec3 guide;
// Thin clear glass. Preserve the alpha of the independent XR layer rather
// than blurring the movie, so its moving light shows through the control.
vec4 lensAt(vec2 p, vec4 a, vec4 c) {
    vec2 r=p-a.xy;
    if(any(greaterThan(abs(r),a.zw+vec2(1.5))))return c;
    float radius=min(a.z,a.w);
    vec2 axis=r-clamp(r,-a.zw+radius,a.zw-radius);
    float d=length(axis)-radius;
    if(d>1.3)return c;
    vec2 n=axis/max(1.,length(axis));
    vec2 beam=(lightPoint-a.xy)*vec2(.004,.006);
    vec2 shine=normalize(vec2(-.36,-.75)+beam/(1.+length(beam)) * .81);
    float face=dot(n,shine);
    float glint=pow(max(face,0.),8.)+.57*pow(max(-face,0.),12.);
    float bend=1.-smoothstep(.2,6.,abs(d+2.3));
    float lip=1.-smoothstep(.20,1.4,abs(d+.8));
    float inside=1.-smoothstep(-1.,.5,d);
    vec2 local=r/a.zw;
    vec2 spark=local-shine*vec2(.7,.92);
    float sweep=1./(1.+dot(spark,spark)*4.);
    // Keep the glyphs crisp when a lens crosses a label.
    float ink=smoothstep(.4,.92,min(c.r,min(c.g,c.b)));
    float f=1.-ink;
    c*=1.-f*inside*(.092+.105*bend);
    float spec=(.24+.51*glint+.18*sweep)*lip;
    float sheen=(.055-.021*local.y+.075*sweep+.038*bend)*inside;
    return mix(c,vec4(1.),clamp((spec+sheen)*f,0.,1.));
}
float roundedSdf(vec2 p, vec2 center, vec2 halfSize, float radius){
    vec2 q=abs(p-center)-(halfSize-vec2(radius));
    return length(max(q,vec2(0.)))+min(max(q.x,q.y),0.)-radius;
}
void main(){
    vec2 coord=panelKind>0?vec2(uv.x,1.-uv.y):
        (panelKind<0?uv:vec2((float(eye)+uv.x)*.5,uv.y));
    vec4 c=texture(tex,coord);
    if(panelKind>0){
        vec2 p=coord*panelSize;
        for(int k=0;k<lensCount;k++)c=lensAt(p,lenses[k],c);
        if(hover.z>hover.x&&hover.w>hover.y&&all(greaterThan(p,hover.xy))&&all(lessThan(p,hover.zw))){
            if(hoverStyle==1){
                vec2 hs=(hover.zw-hover.xy)*.5, hc=(hover.xy+hover.zw)*.5;
                float sd=roundedSdf(p,hc,hs,18.);
                float card=1.-smoothstep(-1.,1.,sd);
                float rim=(1.-smoothstep(.8,2.6,abs(sd+1.2)))*card;
                c.rgb=mix(c.rgb,vec3(.90,.96,1.)*max(c.a,.65),.14*card);
                c.a=clamp(c.a+.10*card,0.,1.);
                c.rgb=mix(c.rgb,vec3(1.)*c.a,.42*rim);
                float indY=1.-smoothstep(2.,4.,abs(p.y-(hover.w-10.)));
                float lx0=hover.x+hs.x*.65,lx1=hover.z-hs.x*.65;
                float indX=smoothstep(lx0,lx0+10.,p.x)*(1.-smoothstep(lx1-10.,lx1,p.x));
                float ind=indY*indX;
                c=mix(c,vec4(.62,.85,.89,1.),ind);
            }else{
                // Brighten existing glyphs only. Hover is never a second button.
                float white=min(c.r,min(c.g,c.b));
                c=mix(c,vec4(1.),.28*smoothstep(.42,.80,white));
            }
        }
        if(panelKind==3){
            vec2 center=vec2(768.,274.);
            vec2 s=p-center;
            float halfLine=abs(s.x);
            if(s.y*guide.x>6.&&s.y*guide.x<72.){
                vec3 tint=guide.x<0.?vec3(.45,.96,.86):vec3(1.,.73,.36);
                c=mix(c,vec4(tint,1.),1.-smoothstep(2.5,3.5,halfLine));
            }
            if(s.x<0.){
                vec2 nearCenter=vec2(-178.+guide.y,0.);
                float dist=length(s-nearCenter);
                float ring=1.-smoothstep(1.2,2.2,abs(dist-22.));
                float dotMask=1.-smoothstep(4.,5.,dist);
                c=mix(c,vec4(.35,.95,.85,1.),max(ring,dotMask));
            }else if(s.x>0.){
                vec2 farCenter=vec2(178.+guide.z,0.);
                float dist=length(s-farCenter);
                float ring=1.-smoothstep(1.2,2.2,abs(dist-22.));
                float dotMask=1.-smoothstep(4.,5.,dist);
                c=mix(c,vec4(1.,.96,.86,1.),max(ring,dotMask));
            }
        }
        bool fadeTarget=panelKind==6||panelKind==8||panelKind==9;
        if(edgeMode==0&&fadeTarget){
            float d=roundedSdf(p,panelSize*.5,panelSize*.5,28.);
            float inside=1.-smoothstep(-.5,.5,d);
            float rim=(1.-smoothstep(2.,4.5,abs(d+3.)))*inside;
            c.a*=inside;
            c.rgb=c.rgb*inside+vec3(.78,.92,1.)*c.a*.22*rim;
        }else if(edgeMode==1&&fadeTarget){
            float k=clamp(fadeStrength/.16,0.,8.);
            float fx=smoothstep(0.,max(.025*k,1e-5),min(coord.x,1.-coord.x));
            float fy=smoothstep(0.,max(.03*k,1e-5),min(coord.y,1.-coord.y));
            float feather=fx*fy;
            c=vec4(c.rgb*feather,c.a*feather);
        }
    }else if(panelKind==0 && edgeMode==0){
        vec2 fp=vec2(uv.x,1.-uv.y)*panelSize;
        float d=roundedSdf(fp,panelSize*.5,panelSize*.5,36.);
        float inside=1.-smoothstep(-.5,.5,d);
        float rim=(1.-smoothstep(2.,4.5,abs(d+3.)))*inside;
        c.a*=inside;
        c.rgb=c.rgb*inside+vec3(.78,.92,1.)*c.a*.18*rim;
    }
    if(srgb) {
        // Android's Canvas premultiplies in sRGB. OpenXR expects linear
        // premultiplied values before the GLES sRGB attachment encodes them.
        vec3 rgb=c.rgb/max(c.a,1./255.);
        c.rgb=c.a*mix(rgb/12.92,pow((rgb+.055)/1.055,vec3(2.4)),greaterThan(rgb,vec3(.04045)));
    }
    color=c;
}
)glsl");
        glUseProgram(scene);
        sceneTex=glGetUniformLocation(scene,"tex");
        sceneSrgb=glGetUniformLocation(scene,"srgb");
        scenePanelKind=glGetUniformLocation(scene,"panelKind");
        sceneEye=glGetUniformLocation(scene,"eye");
        sceneHover=glGetUniformLocation(scene,"hover");
        sceneLensCount=glGetUniformLocation(scene,"lensCount");
        sceneLenses=glGetUniformLocation(scene,"lenses[0]");
        sceneLightPoint=glGetUniformLocation(scene,"lightPoint");
        sceneGuide=glGetUniformLocation(scene,"guide");
        scenePanelSize=glGetUniformLocation(scene,"panelSize");
        sceneEdgeMode=glGetUniformLocation(scene,"edgeMode");
        sceneFadeStrength=glGetUniformLocation(scene,"fadeStrength");
        sceneHoverStyle=glGetUniformLocation(scene,"hoverStyle");
        glUniform2f(scenePanelSize,1536,640);
        glUniform1i(sceneEdgeMode,1);
        glUniform1f(sceneFadeStrength,.16f);
        glUniform1i(sceneHoverStyle,0);
        glUniform1i(sceneTex,0);
        glUniform1i(sceneSrgb,srgb);
        glcheck("XR init");
    }
    void report(int rejected=0){
        lastRate=int(std::lround(refresh.actual*10));
        env->CallVoidMethod(app.activity,app.display,jint(renderSet->size),jint(renderSet->projection),jint(lastRate),jint(rejected));
        app.checkJNI(env);
    }
    void configure(){
        Screen next;
        {
            std::lock_guard lock(app.uiMutex);
            next=app.screen;
        }
        bool resize=!renderSet||next.eye!=renderSet->size;
        int rejected=0;
        if(resize){
            auto start=Clock::now();
            auto create=[this](int w){
                auto set=std::make_unique<RenderSet>();
                set->init(session,w,maxEye,srgb?GL_SRGB8_ALPHA8:GL_RGBA8);
                if(renderSet)glFinish();
                renderSet.swap(set);
            };
            try{create(next.eye);}
            catch(const std::exception& e){
                rejected=next.eye;
                LOGI("EYE-SET rejected=%d reason=%s",rejected,e.what());
                if(!renderSet)create(1920);
                next.eye=renderSet->size;
                std::lock_guard lock(app.uiMutex);
                if(app.screen.eye==rejected)app.screen.eye=next.eye;
            }
            if(app.renderWidth.exchange(next.eye)!=next.eye)app.refresh();
            const auto& r=*renderSet;
            LOGI("EYE-SET render=%dx%d projection=%dx%d film=%dx%d ui=%dx%d srgb=%d copy=%d elapsed=%.1f",
                r.size,r.size,r.projection,r.projection,r.film[0].w,r.film[0].h,r.ui[0].w,r.ui[0].h,srgb,copyImage!=nullptr,millis(start));
        }
        if(resize||next.width!=screen.width||next.distance!=screen.distance){
            screen=next;geometryChanged=true;
            pointing.film.width=.1f*screen.width;
            pointing.film.distance=.1f*screen.distance;
            pointing.film.move(0,0,0,true);
            LOGI("SCREEN eye=%d width=%.1f distance=%.1f angle=%.1f",next.eye,next.width*.1f,
                next.distance*.1f,2.f*atanf(.5f*next.width/next.distance)*57.29578f);
        }
        if(resize||lastRate!=int(std::lround(refresh.actual*10)))report(rejected);
    }
    void focusedState(bool v) {
        app.xrFocused=v;
        if(focused==v)return;
        focused=v;
        app.refresh();
        if(!v){controls->clear();pointing.cancelDrag();}
        if(v){
            app.center++;refresh.resume(session);stats=Clock::now();submitted=changes=0;
            deliveryMs.clear();delivery={};
            movie.stream=-1; // Reset under frameMutex after protecting any pending eye copies.
        }
        env->CallVoidMethod(app.activity,app.focus,jboolean(v));
        app.checkJNI(env);
    }
    void events() {
        XrEventDataBuffer buf{XR_TYPE_EVENT_DATA_BUFFER};
        while(xrPollEvent(instance,&buf)==XR_SUCCESS){
            if(buf.type==XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED){
                auto state=reinterpret_cast<XrEventDataSessionStateChanged*>(&buf)->state;
                LOGI("XR session state=%d",state);
                focusedState(state==XR_SESSION_STATE_FOCUSED);
                if(state==XR_SESSION_STATE_READY&&!running){
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XR(xrBeginSession(session,&bi));running=true;
                }else if(state==XR_SESSION_STATE_STOPPING&&running){
                    XR(xrEndSession(session));running=false;
                }else if(state==XR_SESSION_STATE_EXITING||state==XR_SESSION_STATE_LOSS_PENDING){
                    app.requestStop();
                }
            }else if(buf.type==XR_TYPE_EVENT_DATA_DISPLAY_REFRESH_RATE_CHANGED_FB){
                refresh.changed(*reinterpret_cast<XrEventDataDisplayRefreshRateChangedFB*>(&buf));
            }else if(buf.type==XR_TYPE_EVENT_DATA_PASSTHROUGH_STATE_CHANGED_FB){
                auto flags=reinterpret_cast<XrEventDataPassthroughStateChangedFB*>(&buf)->flags;
                LOGI("PASSTHROUGH event flags=0x%llx",(unsigned long long)flags);
            }else if(buf.type==XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING)app.requestStop();
            else if(buf.type==XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING)app.center++;
            else if(buf.type==XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED)controls->profile();
            buf={XR_TYPE_EVENT_DATA_BUFFER};
        }
    }
#if PILI_TEST
    std::array<std::array<unsigned,4>,4> fenceReadiness{};
    XrTime fenceReportAt=0;
    void recordFence(pilivr::MovieFrame fenceKind,GLenum status,XrTime when){
        using Kind=pilivr::MovieFrame;
        constexpr Kind kinds[]={Kind::Direct,Kind::Source,Kind::Midpoint,Kind::Predicted};
        constexpr const char* names[]={"Direct","Source","Midpoint","Predicted"};
        for(size_t i=0;i<std::size(kinds);++i){
            if(fenceKind!=kinds[i])continue;
            switch(status){
                case GL_ALREADY_SIGNALED: ++fenceReadiness[i][0]; break;
                case GL_CONDITION_SATISFIED: ++fenceReadiness[i][1]; break;
                case GL_TIMEOUT_EXPIRED: ++fenceReadiness[i][2]; break;
                case GL_WAIT_FAILED: ++fenceReadiness[i][3]; break;
            }
        }
        if(!fenceReportAt)fenceReportAt=when;
        if(when-fenceReportAt>=5000000000LL){
            for(size_t i=0;i<std::size(kinds);++i){
                auto& count=fenceReadiness[i];
                LOGI("PRESENT fence %s already=%u satisfied=%u timeout=%u failed=%u",
                     names[i],count[0],count[1],count[2],count[3]);
                count={};
            }
            fenceReportAt=when;
        }
    }
#endif
    void latch(XrTime when,XrDuration displayPeriod) {
        {
            std::lock_guard lock(app.uiMutex);
            panelKind=app.panel;
            latchedMenuActive=app.menuActive.load();
            show=panelKind!=HIDDEN;menu=panelKind>=LIST&&panelKind!=TOOLS;
            previewNear=app.previewNear;
            previewFar=app.previewFar;
            playlistVisible=app.playlistVisible;
            settingsVisible=app.settingsVisible;
            dockVisible=app.dockVisible;
#if PILI_TEST
            testX=app.aimX;testY=app.aimY;testClick=app.aimClick;
            if(testClick==1)app.aimClick=2;
#endif
            if(!show){targets.clear();glass.reset();}
            if(show&&renderSet->hudVersion!=app.uiVersion&&!app.ui.empty()){
                targets=app.targets;
                glass.assign(app.lenses,panelKind,when);
                renderSet->upload(app);
            }
            if(app.playlistVisible&&renderSet->playlistVersion!=app.playlistVersion&&!app.playlistUi.empty()){
                playlistTargets=app.playlistTargets;
                renderSet->uploadPlaylist(app);
            }else if(!app.playlistVisible){
                playlistTargets.clear();
            }
            if(app.settingsVisible&&renderSet->settingsVersion!=app.settingsVersion&&!app.settingsUi.empty()){
                settingsTargets=app.settingsTargets;
                renderSet->uploadSettings(app);
            }else if(!app.settingsVisible){
                settingsTargets.clear();
            }
        }
        // A failed reader fence pins app.reading, even across a seek or menu.
        // A later fence on this context covers both of the original eye copies.
        if(consumerFence.pending()&&!fenceFilmRead())return;
        GLsync waitFence=nullptr;
        GLenum status=0;
        uint64_t failedId=0;
#if PILI_TEST
        auto fenceKind=pilivr::MovieFrame::Direct;
#endif
        bool shouldLog=false;
        Frame logFrame{};
        {
            std::lock_guard lock(app.frameMutex);
            if(!movie.canLatch(app))return;
            const bool motion=app.latest>=0&&app.frames[app.latest].kind!=pilivr::MovieFrame::Direct&&app.playing;
            int64_t period=app.outputPeriodNs.load();
            const float fps=app.trackFps.load();
            if(motion&&period<=0&&fps>1.f)period=std::llround(5.e8/fps);
            const bool buffered=motion&&app.orderedSurface&&app.normalRate&&
                !app.isLiveStream&&!app.depthLayout()&&fps>=23.f&&fps<=30.1f;
            const bool fastDirect=!motion&&!app.interpolate&&!app.isLiveStream&&app.strength>0;
            const pilivr::MovieTick tick{when,displayPeriod,period,motion,buffered,fastDirect};
            const bool selected=movie.latch(app,tick,delivery,waitFence,[&](const Frame& next){
#if PILI_TEST
                fenceKind=next.kind;
#endif
                if(next.fence){
                    status=glClientWaitSync(next.fence,0,0);
                    if(status==GL_TIMEOUT_EXPIRED)return pilivr::MovieFence::Pending;
                    if(status==GL_ALREADY_SIGNALED||status==GL_CONDITION_SATISFIED)
                        return pilivr::MovieFence::Ready;
                }
                failedId=next.id;
                return pilivr::MovieFence::Failed;
            });
            if(selected){
                const auto& cur=app.frames[movie.slot];
                if(cur.mode!=displayedMode||cur.stream!=displayedStream||cur.strength!=displayedStrength||cur.width!=displayedWidth){
                    shouldLog=true;
                    logFrame.stream=cur.stream;logFrame.id=cur.id;logFrame.mode=cur.mode;
                    logFrame.strength=cur.strength;logFrame.timestamp=cur.timestamp;logFrame.width=cur.width;
                    displayedWidth=cur.width;
                    displayedMode=cur.mode;displayedStream=cur.stream;displayedStrength=cur.strength;
                }
            }
        }
#if PILI_TEST
        if(status)recordFence(fenceKind,status,when);
#endif
        if(status==GL_TIMEOUT_EXPIRED)return;
        if(status==GL_ALREADY_SIGNALED||status==GL_CONDITION_SATISFIED){
            // GLES 3.0 D.3.1 / 3.2 5.3.1 specify FenceSync + WaitSync for
            // shared objects. The producer has already completed. Rebind at copy.
            glWaitSync(waitFence,0,GL_TIMEOUT_IGNORED);
            glDeleteSync(waitFence);
        }else if(failedId){
            // Consume the poll error here so the next unrelated glcheck won't throw.
            const GLenum error=waitFence?glGetError():GL_NO_ERROR;
            LOGE("PRESENT discarded id=%llu producerFence=%s status=%u GL=%u",
                (unsigned long long)failedId,waitFence?"failed":"missing",status,error);
            if(waitFence&&glIsSync(waitFence))glDeleteSync(waitFence);
            return;
        }
        if(shouldLog){
            LOGI("PRESENT left+right stream=%d id=%llu mode=%d level=%d pts=%lld eye=%dx%d",
                 logFrame.stream,(unsigned long long)logFrame.id,logFrame.mode,logFrame.strength,(long long)logFrame.timestamp,logFrame.width,videoHeight(logFrame.width));
        }
    }
#if PILI_TEST
    static void proof(const Swap& sw,const std::string& base,const char* layer,int index,int renderWidth=0){
        if(base.empty())return;
        int w=renderWidth?renderWidth:sw.w,h=renderWidth?renderWidth:sw.h;
        std::vector<uint8_t> pixels(w*h*4);
        glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        auto path=base+"-"+layer+std::to_string(index)+".rgba";
        if(auto* f=std::fopen(path.c_str(),"wb")){
            std::fwrite(pixels.data(),1,pixels.size(),f);std::fclose(f);
            LOGI("PROOF layer=%s index=%d size=%dx%d",layer,index,w,h);
        }
    }
#endif
    bool fenceFilmRead(){
        GLsync newFence=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
        glFlush();
        if(!newFence){
            const GLenum error=glGetError();
            if(!consumerFence.pending())LOGE("FILM consumer fence GL=%u, retaining slot %d",error,movie.slot);
            std::lock_guard lock(app.frameMutex);
            app.consumerFencePending=true;
            if(consumerFence.failure()==pilivr::ConsumerFenceTracker::Status::Exhausted||app.frameRingClosing)
                throw std::runtime_error("FILM consumer fence failed");
            return false;
        }
        {
            std::lock_guard lock(app.frameMutex);
            if(movie.slot>=0&&(!app.frameRingClosing||app.frameCopyInFlight||app.consumerFencePending))
                std::swap(newFence,app.frames[movie.slot].consumerFence);
            consumerFence.success();
            app.consumerFencePending=false;
            app.frameCv.notify_all();
        }
        // Delete the superseded fence, or the new one if the ring has retired.
        if(newFence)glDeleteSync(newFence);
        return true;
    }
    void updateFilm(const Frame& cur,int i,GLuint dest,int eMode,const std::string& sample){
        auto& sw=renderSet->film[i];
        bool copied=false;
        if(copyImage&&cur.width==sw.w&&eMode!=0){
            while(glGetError()!=GL_NO_ERROR){}
            // Bitwise transfer. Input RGBA8 already contains display sRGB codes.
            copyImage(cur.tex,GL_TEXTURE_2D,0,i*cur.width,0,0,dest,GL_TEXTURE_2D,0,0,0,0,sw.w,sw.h,1);
            GLenum error=glGetError();
            if(error==GL_NO_ERROR)copied=true;
            else{copyImage=nullptr;LOGI("FILM copy GL=%u, using shader",error);}
        }
        if(!copied){
            sw.bind(dest);
            glUseProgram(scene);
            glUniform1i(scenePanelKind,0);
            glUniform1i(sceneEye,i);
            glUniform2f(scenePanelSize,float(sw.w),float(sw.h));
            glUniform1i(sceneEdgeMode,eMode);
            glUniform1f(sceneFadeStrength,app.fadeStrength.load());
            glUniform1i(sceneHoverStyle,0);
            glUniform1i(sceneLensCount,0);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        // Draw only within the inset. A paused toggle reuses the immutable
        // pair, including its pose, history and source/midpoint identity.
        if(cur.inset.valid){
            if(copied)sw.bind(dest);
            const auto& v=cur.inset;
            const int w=std::max(1,v.w*sw.w/cur.width);
            const int h=std::max(1,v.h*sw.h/videoHeight(cur.width));
            glViewport(sw.w-w-sw.w/55,sw.h-h-sw.h/32,w,h);
            glBindTexture(GL_TEXTURE_2D,v.tex);
            glUseProgram(scene);
            glUniform1i(scenePanelKind,-1);
            glDrawArrays(GL_TRIANGLES,0,3);
            glBindTexture(GL_TEXTURE_2D,cur.tex);
        }
#if PILI_TEST
        if(copied&&!sample.empty())sw.bind(dest);
        proof(sw,sample,"film",i);
#else
        (void)sample;
#endif
        glcheck("film quad");
    }
    void updateUI(int i,const std::string& sample){
        auto& sw=renderSet->panelSwap(panelKind,i);
        sw.begin();
        glUseProgram(scene);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,renderSet->hud);
        const bool dockPass=isTheaterKind(panelKind);
        const auto& box=dockPass?pointing.dockHover:pointing.hover;
        const bool isCardHover=isBrowseKind(panelKind)&&(box.right-box.left)>=260&&(box.bottom-box.top)>=190;
        glUniform1i(scenePanelKind,dockPass?BAR:panelKind);
        glUniform2f(scenePanelSize,float(PW),float(dockPass?PH:panelRows(panelKind)));
        glUniform1i(sceneEdgeMode,app.edgeMode.load());
        glUniform1f(sceneFadeStrength,app.fadeStrength.load());
        glUniform1i(sceneHoverStyle,isCardHover?1:0);
        glUniform4f(sceneHover,box.left,box.top,box.right,box.bottom);
        glUniform1i(sceneLensCount,dockPass?0:glass.active);
        if(!dockPass&&glass.active){
            glUniform4fv(sceneLenses,glass.active,glass.rects.data());
            glUniform2f(sceneLightPoint,glass.x,glass.y);
        }
        glUniform3f(sceneGuide,i?1.f:-1.f,(i?-1.f:1.f)*previewNear,(i?-1.f:1.f)*previewFar);
        glDrawArrays(GL_TRIANGLES,0,3);
#if PILI_TEST
        proof(sw,sample,"ui",i);
#else
        (void)sample;
#endif
        glcheck("UI quad");
        sw.end();
    }
    void updatePlaylist(){
        auto& sw=renderSet->playlist;
        if(!sw.valid&&renderSet->playlistTex==0)return;
        sw.begin();
        glUseProgram(scene);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,renderSet->playlistTex);
        glUniform1i(scenePanelKind,THEATER_DUAL);
        glUniform2f(scenePanelSize,PLAYLIST_W,PLAYLIST_H);
        glUniform1i(sceneEdgeMode,app.edgeMode.load());
        glUniform1f(sceneFadeStrength,app.fadeStrength.load());
        glUniform1i(sceneHoverStyle,1);
        const auto& box=pointing.playlistHover;
        glUniform4f(sceneHover,box.left,box.top,box.right,box.bottom);
        glUniform1i(sceneLensCount,0);
        glUniform3f(sceneGuide,0,0,0);
        glDrawArrays(GL_TRIANGLES,0,3);
        glcheck("playlist quad");
        sw.end();
    }
    void updateSettings(){
        auto& sw=renderSet->settings;
        if(!sw.valid&&renderSet->settingsTex==0)return;
        sw.begin();
        glUseProgram(scene);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,renderSet->settingsTex);
        glUniform1i(scenePanelKind,THEATER_DUAL);
        glUniform2f(scenePanelSize,SETTINGS_W,SETTINGS_H);
        glUniform1i(sceneEdgeMode,app.edgeMode.load());
        glUniform1f(sceneFadeStrength,app.fadeStrength.load());
        glUniform1i(sceneHoverStyle,1);
        const auto& box=pointing.settingsHover;
        glUniform4f(sceneHover,box.left,box.top,box.right,box.bottom);
        glUniform1i(sceneLensCount,0);
        glUniform3f(sceneGuide,0,0,0);
        glDrawArrays(GL_TRIANGLES,0,3);
        glcheck("settings quad");
        sw.end();
    }
    bool render(XrTime when,XrDuration displayPeriod,LayerList& layers){
        submittedFilm.id=0;
        requestedFilm=0;
        submittedPair=false;
        XrViewLocateInfo loc{XR_TYPE_VIEW_LOCATE_INFO};
        loc.viewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        loc.displayTime=when;loc.space=local;
        XrViewState state{XR_TYPE_VIEW_STATE};
        XrView views[2]={{XR_TYPE_VIEW},{XR_TYPE_VIEW}};
        uint32_t count=0;
        XR(xrLocateViews(session,&loc,&state,2,&count,views));
        if(count!=2||!(state.viewStateFlags&XR_VIEW_STATE_ORIENTATION_VALID_BIT))return false;
        if(state.viewStateFlags&XR_VIEW_STATE_POSITION_VALID_BIT){
            auto delta=add(views[0].pose.position,mul(views[1].pose.position,-1));
            // Recover the inter-view distance before display rounding. For example
            // 67.75 mm can alternate between 67.7 and 67.8 as the head rotates.
            int hundredths=int(std::lround(100000.f*std::sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z)));
            int tenths=(hundredths+5)/10;
            if(tenths>=500&&tenths<=800&&std::abs(hundredths-10*lastEyes)>=9){
                lastEyes=tenths;
                LOGI("EYES OpenXR spacing=%.1fmm",tenths/10.f);
                env->CallVoidMethod(app.activity,app.eyes,jint(tenths));app.checkJNI(env);
            }
        }
        if(!anchored||app.center.load()){
            XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
            if(XR_SUCCEEDED(xrLocateSpace(view,local,when,&head))&&(head.locationFlags&XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)){
                origin=head.pose;
                if(!(head.locationFlags&XR_SPACE_LOCATION_POSITION_VALID_BIT))origin.position=views[0].pose.position;
                if(anchored){
                    pointing.window.x=pointing.window.y=pointing.film.x=pointing.film.y=0;
                    pointing.cancelDrag();
                }
                anchored=true;app.center=0;
                LOGI("Screen centered, view flags=%lld",(long long)state.viewStateFlags);
            }
        }
        latch(when,displayPeriod);
        const int slot=consumerFence.pending()?-1:movie.slot;
        std::string sample;
#if PILI_TEST
        {
            std::lock_guard lock(app.uiMutex);
            if(slot>=0&&movie.stream==app.sampleStream&&!app.sampleDirectory.empty()){
                const char* name=panelKind==CALIBRATION?"calibration":panelKind==DISPLAY?"display":menu?"menu":"video";
                sample=app.sampleDirectory+"/"+name;
                app.sampleDirectory.clear();
            }
        }
#endif
        RenderSet& r=*renderSet;
        const bool theaterMode=isTheaterKind(panelKind);
        const bool plOpen=playlistVisible&&panelKind==THEATER_DUAL;
        const bool setOpen=settingsVisible;
        // Home, browse and playlist pages own the frame: never leave a stale movie quad
        // behind them, even across transient frames before menuActive settles.
        const bool filmAllowed=!latchedMenuActive&&windowSpec(panelKind).filmVisible;
        if(slot>=0&&!filmAllowed&&(isBrowseKind(panelKind)||panelKind==LIST||latchedMenuActive)){
            std::lock_guard lock(app.frameMutex);
            movie.slot=app.reading=-1;
        }
        if(filmAllowed)requestedFilm=app.presentation.load();
        r.picture.retain(requestedFilm);
        auto room=[&](uint32_t n){
            return layers.count+n<=12&&layers.count+n+1<=maxLayerCount;
        };
        const bool panel=show&&r.hudVersion!=0;
        const bool dockOpen=theaterMode&&panel&&dockVisible;
        const float dtSec=float(millis(lastParallaxAt))*0.001f;
        lastParallaxAt=Clock::now();
        const bool parallaxOn=app.headParallax.load()&&anchored&&(state.viewStateFlags&XR_VIEW_STATE_POSITION_VALID_BIT);
        if(parallaxOn){
            const XrVector3f headPos=mul(add(views[0].pose.position,views[1].pose.position),0.5f);
            const XrVector3f rel=rotate(inverse(origin.orientation),add(headPos,mul(origin.position,-1)));
            const float base=baseStereoShift(app.strength.load(),app.baseline.load(),app.spaceDepth.load());
            const float baseOff=sceneShift(computeFovSafeShift(base,pointing.film.width,pointing.film.distance),1.f,true);
            parallaxState=updateHeadParallax(rel.x,rel.y,pointing.film.distance,baseOff,dtSec,true,parallaxState);
        }else{
            parallaxState={0.f,0.f};
        }
        app.headParallaxX.store(parallaxState.x);
        app.headParallaxY.store(parallaxState.y);
        const bool curvedFilmNow=cylinderSupported&&app.curvedScreen.load();
        if(curvedFilmNow!=lastCurvedFilm){lastCurvedFilm=curvedFilmNow;geometryChanged=true;}
        const std::vector<Target> noPlaylistTargets;
        pointing.update(*controls,origin,screen,panelKind,targets,testX,testY,testClick,
                        plOpen?playlistTargets:noPlaylistTargets,plOpen,dockOpen,
                        setOpen?settingsTargets:noPlaylistTargets,setOpen,curvedFilmNow);
        const bool pointers=(panel||theaterMode)&&(pointing.rays[0].visible||pointing.rays[1].visible);
        const int curEdge=app.edgeMode.load();
        const float curFade=app.fadeStrength.load();
        const bool edgeChanged=curEdge!=drawnEdgeMode||std::abs(curFade-drawnFadeStrength)>1e-4f;
        const bool filmAlpha=true;
        const auto visibility=[](int i){return i?XR_EYE_VISIBILITY_RIGHT:XR_EYE_VISIBILITY_LEFT;};
        // Smooth gradual fade transition between VR Lake (envAlpha=1) and MR Passthrough (envAlpha=0).
        const auto envNow=Clock::now();
        const float envDt=std::clamp(float(std::chrono::duration<double>(envNow-lastEnvTick).count()),0.f,0.05f);
        lastEnvTick=envNow;
        const bool wantPt=app.passthrough.load();
        const float targetT=wantPt?0.f:1.f;
        constexpr float kEnvFadeSec=0.55f;
        if(envAnimT<targetT)envAnimT=std::min(targetT,envAnimT+envDt/kEnvFadeSec);
        else if(envAnimT>targetT)envAnimT=std::max(targetT,envAnimT-envDt/kEnvFadeSec);
        envAlpha=envAnimT*envAnimT*(3.f-2.f*envAnimT);
        const bool needPt=(wantPt||envAlpha<0.999f);
        if(passthroughActive)setPassthroughRunning(needPt);
        blendMode=needPt?mrBlendMode:(supportsOpaqueBlend?XR_ENVIRONMENT_BLEND_MODE_OPAQUE:mrBlendMode);
        if(needPt && passthroughActive && passthroughLayer!=XR_NULL_HANDLE && room(1)){
            layers.passthrough(passthroughLayer);
        }
        if(lake && envAlpha>0.002f){
            const uint32_t skyLayers=lake->layout==0?uint32_t(std::max(lake->faces,1)):1u;
            if(room(skyLayers)){
                const bool blending=needPt && envAlpha<0.999f;
                lake->renderAlpha(blending?envAlpha:1.f);
                lake->submit(layers,local,views,blending);
            }
        }
        if(requestedFilm&&(slot>=0||r.picture.id)){
            auto pose=pointing.film.pose(origin);
            auto submitFilm=[&](int eyeIdx){
                if(curvedFilmNow)layers.cylinder(local,r.film[eyeIdx],pose,pointing.film.width,pointing.film.distance,visibility(eyeIdx),filmAlpha);
                else layers.quad(local,r.film[eyeIdx],pose,pointing.film.width,visibility(eyeIdx),filmAlpha);
            };
            if(slot>=0){
                Frame snap{};
                bool submitSnap=false,copy=false;
                {
                    std::lock_guard lock(app.frameMutex);
                    if(!app.frameRingClosing){
                        const auto& cur=app.frames[slot];
                        snap.id=cur.id;
                        snap.tex=cur.tex;
                        if(app.inspection.load()==2)snap.inset=cur.inset;
                        snap.width=cur.width;
                        snap.stream=cur.stream;
                        snap.epoch=cur.epoch;
                        snap.timestamp=cur.timestamp;
                        snap.kind=cur.kind;
                        snap.latchedAt=cur.latchedAt;
                    }
                    const bool validSnap=!app.frameRingClosing&&snap.id&&snap.tex&&snap.width>0&&
                        snap.stream==app.stream.load()&&snap.epoch==app.epoch.load()&&requestedFilm==app.presentation.load();
                    if(!validSnap)movie.slot=app.reading=-1;
                    submitSnap=validSnap&&room(2);
                    copy=submitSnap&&(r.picture.id!=snap.id||r.picture.depthInset!=snap.inset.valid||
                                     edgeChanged||!sample.empty());
                    if(copy)app.frameCopyInFlight=true;
                }
                if(submitSnap){
                    if(copy){
                        struct CopyGuard {
                            App& app;
                            pilivr::MovieLatch& movie;
                            ~CopyGuard(){
                                std::lock_guard lock(app.frameMutex);
                                app.frameCopyInFlight=false;
                                if(app.frameRingClosing)movie.slot=app.reading=-1;
                                app.frameCv.notify_all();
                            }
                        } guard{app,movie};
                        // Queue both eyes before releasing either swapchain.
                        // One flush covers both copies and the reader fence.
                        const GLuint dst[]={r.film[0].acquire(),r.film[1].acquire()};
                        // GLES 3.2 5.3.3 rule 4 also applies to the by-name copy path.
                        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,snap.tex);
                        for(int i=0;i<2;i++)updateFilm(snap,i,dst[i],curEdge,sample);
                        glBindFramebuffer(GL_FRAMEBUFFER,0);
                        fenceFilmRead();
                        for(auto& sw:r.film)sw.release();
                        r.picture={snap.id,requestedFilm,snap.inset.valid};
                    }
                    // Closing may have raced a failed fence during swapchain release.
                    if(consumerFence.pending()&&movie.slot<0)
                        throw std::runtime_error("FILM consumer fence failed");
                    submittedFilm=snap;
                }
            }
            if(r.picture.id&&requestedFilm==app.presentation.load()&&room(2)){
                for(int i=0;i<2;i++)submitFilm(i);
                submittedPair=true;
            }else submittedFilm.id=0;
        }
        if(panel&&theaterMode){
            if(dockOpen&&room(1)){
                if(panelKind!=r.drawnPanel||r.hudVersion!=r.drawnVersion||
                   r.lastHover!=pointing.dockHover.id||edgeChanged||!r.ui[0].valid||!sample.empty()){
                    updateUI(0,sample);
                    r.drawnVersion=r.hudVersion;r.drawnPanel=panelKind;r.lastHover=pointing.dockHover.id;
                }
                layers.quad(local,r.ui[0],dockPose(origin,pointing.film),pointing.film.width,XR_EYE_VISIBILITY_BOTH,true);
            }
        }
        if(theaterMode&&panelKind==THEATER_DUAL&&plOpen&&r.playlistVersion!=0&&room(1)){
            if(r.playlistVersion!=r.drawnPlaylistVersion||r.lastPlaylistHover!=pointing.playlistHover.id||
               edgeChanged||!r.playlist.valid){
                updatePlaylist();
                r.drawnPlaylistVersion=r.playlistVersion;r.lastPlaylistHover=pointing.playlistHover.id;
            }
            float plW,plH;playlistDimensions(pointing.film.width,plW,plH);
            layers.quad(local,r.playlist,playlistPose(origin,pointing.film),plW,XR_EYE_VISIBILITY_BOTH,true);
        }
        if(theaterMode&&setOpen&&r.settingsVersion!=0&&room(1)){
            if(r.settingsVersion!=r.drawnSettingsVersion||r.lastSettingsHover!=pointing.settingsHover.id||
               edgeChanged||!r.settings.valid){
                updateSettings();
                r.drawnSettingsVersion=r.settingsVersion;r.lastSettingsHover=pointing.settingsHover.id;
            }
            float setW,setH;playlistDimensions(pointing.film.width,setW,setH);
            layers.quad(local,r.settings,settingsPose(origin,pointing.film),setW,XR_EYE_VISIBILITY_BOTH,true);
        }
        if(panel&&!theaterMode){
            bool stereo=panelKind==CALIBRATION;
            bool moving=glass.update(when,pointing.rays[pointing.owner],!pointing.stick);
            for(int i=0;i<(stereo?2:1);i++){
                if(moving||panelKind!=r.drawnPanel||r.hudVersion!=r.drawnVersion||
                   r.lastHover!=pointing.hover.id||edgeChanged||!sample.empty())updateUI(i,sample);
                if(!room(1))break;
                auto pose=pointing.planeFor(origin,panelKind,screen);
                float w=pointing.width(panelKind);
                layers.quad(local,r.panelSwap(panelKind,i),pose,w,
                    stereo?visibility(i):XR_EYE_VISIBILITY_BOTH,true);
            }
            r.drawnVersion=r.hudVersion;r.drawnPanel=panelKind;r.lastHover=pointing.hover.id;
        }
        drawnEdgeMode=curEdge;drawnFadeStrength=curFade;
        // The full-size projection is transparent when there are no rays.
        // Leave the film and environment at native resolution, without
        // asking the compositor to blend two empty eye buffers every tick.
        bool filmOnly=app.interpActive.load();
#ifdef PILI_HYBRID_518
        // Direct stereo also presents two complete film layers. Once the
        // last pointer has been erased, the projection contributes nothing.
        // A runtime that rejects film-only submission sets requireProjection.
        filmOnly=filmOnly || (app.mode==518 && app.strength>0 && !app.isLiveStream);
#endif
        const bool projection=requireProjection||!submittedFilm.id||!filmOnly||
            panel||plOpen||setOpen||pointers||r.hadPointer||needPt||!sample.empty();
        for(int i=0;projection&&i<2;i++){
            if(pointers||r.hadPointer||!r.eye[i].valid||!sample.empty()){
                r.beginEye(i);
                if(pointers)pointing.draw(views[i]);
#if PILI_TEST
                // Cross-check the quad's eyeVisibility against projection view order.
                if(testClick==-7&&panelKind==CALIBRATION){
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(r.size*47/100,r.size*64/100,r.size*6/100,r.size*2/100);
                    if(i)glClearColor(1,.38f,.01f,1);
                    else glClearColor(.03f,1,.80f,1);
                    glClear(GL_COLOR_BUFFER_BIT);
                    glDisable(GL_SCISSOR_TEST);
                }
                if(pointers)proof(r.eye[i],sample,"ray",i,r.size);
#endif
                r.endEye(i);
            }
            auto& pv=layers.views[i];
            pv={XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
            pv.pose=views[i].pose;pv.fov=views[i].fov;pv.subImage=r.eye[i].image();
        }
        r.hadPointer=pointers;
        if(projection)layers.pointers(local);
        if(lastLayerCount!=int(layers.count)||lastPanel!=panelKind||geometryChanged){
            LOGI("LAYERS count=%u film=%d ui=%d projection=%d panel=%d eye=%d width=%.1f distance=%.1f",
                layers.count,submittedPair?2:0,panel?(panelKind==CALIBRATION?2:1):0,projection,panelKind,r.size,screen.width*.1f,screen.distance*.1f);
            lastLayerCount=layers.count;lastPanel=panelKind;geometryChanged=false;
        }
        return true;
    }
    void recorded(XrTime when,XrDuration period){
        ++submitted;
        // Count only the stereo images actually included in this successful
        // xrEndFrame. A selected slot may have been hidden by a menu.
        const auto& f=submittedFilm;
        // A held pair is visible, but is not a newly submitted video frame.
        if(submittedPair){
            visibleFilm=requestedFilm;
            ++app.filmTicks;
            if(!f.id)++app.heldTicks;
        }else if(requestedFilm&&requestedFilm==visibleFilm)++app.missingTicks;
        else visibleFilm=0;
#if PILI_TEST
        if(f.id&&f.id<delivery.lastId&&f.stream==delivery.stream&&f.epoch==delivery.epoch)
            LOGE("XR nonmonotonic video ID %llu after %llu",
                (unsigned long long)f.id,(unsigned long long)delivery.lastId);
#endif
        if(delivery.record(f.id,f.stream,f.epoch,f.kind,when,period)){
            ++changes;
            ++app.presentedFrames;
            if(app.playing)deliveryMs.push_back(millis(f.latchedAt));
        }
        if(!app.playing)delivery.lastKind=pilivr::MovieFrame::Direct;
        if(millis(stats)>=3000){
            const double window=millis(stats);
            LOGI("XR focused=%d display=%.1f newVideo=%.1f stereoViews=2 HUD=%d menu=%d rate=%.1f eye=%d fenceDeferredTicks=%u",
                focused,1000.*submitted/window,1000.*changes/window,show,menu,refresh.actual,screen.eye,delivery.fenceDeferredTicks);
            if(!deliveryMs.empty()){
                // Counts worker publications missed by the XR loop. The timing ends
                // at xrEndFrame, before compositor scan-out and optical display.
                double sum=0;
                for(double value:deliveryMs)sum+=value;
                std::sort(deliveryMs.begin(),deliveryMs.end());
                size_t n=deliveryMs.size();
                LOGI("DELIVERY samples=%zu omitted=%llu latchToEndAvg=%.2f p95=%.2f max=%.2f pts=%lld",
                    n,(unsigned long long)delivery.omitted,sum/n,deliveryMs[(n*95-1)/100],deliveryMs.back(),
                    (long long)(f.id?f.timestamp:0));
            }
            if(delivery.sources||delivery.midpoints){
                LOGI("MOTION stream=%d src=%d mid=%d predicted=%d pairs=%d cuts=%d unpaired=%d omitted=%llu maxReady=%llu maxGapMs=%.2f windowMs=%.2f oneTick=%d twoTicks=%d threePlus=%d withXrGap=%d fourPlus=%d repeatedSpan=%d",
                    delivery.stream,delivery.sources,delivery.midpoints,delivery.predicted,delivery.pairs,delivery.cuts,
                    delivery.unpaired,(unsigned long long)delivery.omitted,(unsigned long long)delivery.maxReady,
                    delivery.maxGap*1.e-6,window,delivery.oneTick,delivery.twoTicks,delivery.threePlus,delivery.withXrGap,
                    delivery.fourPlus,delivery.repeatedSpan);
            }
            delivery.nextWindow();deliveryMs.clear();
            submitted=changes=0;stats=Clock::now();
        }
    }
    void pump(){
        struct PumpGuard {
            App& app;
            pilivr::MovieLatch& movie;
            PumpGuard(App& a,pilivr::MovieLatch& m):app(a),movie(m){
                std::lock_guard lock(app.frameMutex);
                app.xrActive=true;
            }
            ~PumpGuard(){
                // Stop the producer before dropping a potentially unfenced pin.
                if(!app.quit)app.requestStop();
                std::lock_guard lock(app.frameMutex);
                app.xrActive=false;
                app.frameCopyInFlight=false;
                movie.slot=app.reading=-1;
                app.frameCv.notify_all();
            }
        } guard{app,movie};
        while(!app.quit){
            events();
            if(consumerFence.pending()){
                bool closing;
                {
                    std::lock_guard lock(app.frameMutex);
                    closing=app.consumerFencePending&&app.frameRingClosing;
                }
                if(closing)fenceFilmRead();
            }
            if(!running||app.quit){std::this_thread::sleep_for(10ms);continue;}
            configure();
            XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO}; XrFrameState state{XR_TYPE_FRAME_STATE};
            XR(xrWaitFrame(session,&wi,&state));
            const bool videoPlaying = app.playing.load() && app.stream.load() != 0 && !isBrowseKind(panelKind) && panelKind != CALIBRATION;
            const bool eco=app.ecoActive.load();
            const bool interpolated=!eco&&app.interpActive.load();
            float sourceFps=eco?40.f:app.trackFps.load();
            if(videoPlaying&&!eco&&!interpolated&&sourceFps==0.f&&app.normalRate&&!app.isLiveStream)
                sourceFps=Refresh::filmRate(sourceFps,app.outputPeriodNs.load(),app.realFps.load());
            refresh.tick(session,state.predictedDisplayPeriod,focused,sourceFps,
                         videoPlaying,interpolated,app.playbackHz.load());
            XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};XR(xrBeginFrame(session,&bi));
            if(focused)controls->poll(local,state.predictedDisplayTime,panelKind);
            LayerList layers;
            XrFrameEndInfo end{XR_TYPE_FRAME_END_INFO};
            end.displayTime=state.predictedDisplayTime;
            end.environmentBlendMode=blendMode;
            if(state.shouldRender&&render(state.predictedDisplayTime,state.predictedDisplayPeriod,layers)){
                end.layerCount=layers.count;end.layers=layers.headers;
            }
            const auto result=xrEndFrame(session,&end);
            if((result==XR_ERROR_LAYER_INVALID||result==XR_ERROR_VALIDATION_FAILURE)&&
               end.layerCount&&!layers.projection.viewCount&&!requireProjection){
                requireProjection=true;
                LOGI("Restoring controller projection after xrEndFrame result=%d",result);
                continue;
            }
            xcheck(result,"xrEndFrame");
            if(end.layerCount)recorded(state.predictedDisplayTime,state.predictedDisplayPeriod);
        }
    }
    ~Theater(){
        app.requestStop();
        if(worker.joinable())worker.join();
        if(running&&session){
            try{
                xrRequestExitSession(session);
                const auto deadline=Clock::now()+500ms;
                while(running&&Clock::now()<deadline){
                    events();
                    if(running)std::this_thread::sleep_for(5ms);
                }
            }catch(const std::exception& e){
                LOGE("teardown drain: %s",e.what());
            }catch(...){}
        }
        controls.reset();
        lake.reset();
        renderSet.reset();
        if(passthroughLayer!=XR_NULL_HANDLE && pfnDestroyPassthroughLayer)
            pfnDestroyPassthroughLayer(passthroughLayer);
        if(passthroughHandle!=XR_NULL_HANDLE && pfnDestroyPassthrough)
            pfnDestroyPassthrough(passthroughHandle);
        if(scene)glDeleteProgram(scene);
        if(view)xrDestroySpace(view);
        if(local)xrDestroySpace(local);
        if(session)xrDestroySession(session);
        if(instance)xrDestroyInstance(instance);
    }
};


