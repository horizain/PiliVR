#pragma once
#include <cstdlib>
#include "controls.h"
#include "refresh.h"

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
    bool show=false,menu=false;
    int panelKind=HIDDEN,lastEyes=0;
    float previewShift=0;
    Pointing pointing;
    Glass glass;
    std::vector<Target> targets;
    int testX=-1,testY=-1,testClick=0;
    int slot=-1,displayedStream=0,displayedMode=0,displayedStrength=-1;
    XrTime base=0;
    uint64_t baseProduced=0,displayedId=0;
    int baseStream=-1;
    int64_t basePeriod=0;
    std::unique_ptr<Controls> controls;
    Refresh refresh;
    int maxEye=0;
    std::unique_ptr<RenderSet> renderSet;
    std::unique_ptr<Lake> lake;
    Screen screen;
    GLuint scene=0;
    GLint sceneTex=-1,sceneSrgb=-1,scenePanelKind=-1,sceneEye=-1,sceneHover=-1;
    GLint sceneLensCount=-1,sceneLenses=-1,sceneLightPoint=-1,sceneGuide=-1;
    using CopyImage=void(*)(GLuint,GLenum,GLint,GLint,GLint,GLint,GLuint,GLenum,GLint,GLint,GLint,GLint,GLsizei,GLsizei,GLsizei);
    CopyImage copyImage=nullptr;
    int lastRate=0,lastLayerCount=-1,lastPanel=-1,displayedWidth=0;
    bool geometryChanged=true;
    XrPosef origin{{0,0,0,1},{0,0,0}};
    Clock::time_point stats=Clock::now();
    int submitted=0,changes=0;
    uint64_t submittedMovieId=0,omitted=0;
    std::vector<double> deliveryMs;
    std::thread worker;

    explicit Theater(App& a,JNIEnv* env):app(a),env(env){}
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
        LOGI("Extensions=%u bd=%d ultra=%d",n,bd,ultra);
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
        LOGI("LIMIT layers=%u maxSwap=%ux%u",limits.maxLayerCount,limits.maxSwapchainImageWidth,limits.maxSwapchainImageHeight);
        require(limits.maxLayerCount>=4,"four OpenXR layers required");
        PFN_xrGetOpenGLESGraphicsRequirementsKHR requirements=nullptr;
        XR(xrGetInstanceProcAddr(instance,"xrGetOpenGLESGraphicsRequirementsKHR",reinterpret_cast<PFN_xrVoidFunction*>(&requirements)));
        XrGraphicsRequirementsOpenGLESKHR g{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
        XR(requirements(instance,system,&g));
        XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
        binding.display=gl.d;binding.config=gl.cfg;binding.context=gl.ctx;
        XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
        sci.systemId=system;sci.next=&binding;
        XR(xrCreateSession(instance,&sci,&session));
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
        lake->init(app,env,session,skyType,srgb,limits.maxLayerCount);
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
uniform vec4 hover;
uniform int lensCount;
uniform vec4 lenses[8];
uniform vec2 lightPoint;
uniform int eye;
uniform vec2 guide;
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
void main(){
    vec2 coord=panelKind>0?vec2(uv.x,1.-uv.y):vec2((float(eye)+uv.x)*.5,uv.y);
    vec4 c=texture(tex,coord);
    if(panelKind>0){
        vec2 p=coord*vec2(1536.,(panelKind==6||panelKind==8)?1152.:640.);
        for(int k=0;k<lensCount;k++)c=lensAt(p,lenses[k],c);
        if(all(greaterThan(p,hover.xy))&&all(lessThan(p,hover.zw))){
            // Brighten existing glyphs only. Hover is never a second button.
            float white=min(c.r,min(c.g,c.b));
            c=mix(c,vec4(1.),.28*smoothstep(.42,.80,white));
        }
        if(panelKind==3){
            // The centre is on the panel. Only the two side markers have disparity.
            vec2 s=p-vec2(768.,280.);
            float halfLine=abs(s.x);
            if(s.y*guide.x>5.&&s.y*guide.x<75.){
                vec3 tint=guide.x<0.?vec3(.45,.96,.86):vec3(1.,.73,.36);
                c=mix(c,vec4(tint,1.),1.-smoothstep(2.5,3.5,halfLine));
            }
            vec2 target=s-vec2(sign(s.x)*(192.+guide.y),0.);
            float dist=length(target);
            float ring=1.-smoothstep(1.4,2.7,abs(dist-21.));
            c=mix(c,vec4(.93,.98,1.,1.),max(ring,1.-smoothstep(4.,5.,dist)));
        }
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
        if(focused==v)return;
        focused=v;
        if(!v){controls->clear();pointing.cancelDrag();}
        if(v){
            app.center++;refresh.resume(session);stats=Clock::now();submitted=changes=0;
            deliveryMs.clear();submittedMovieId=omitted=0;
            base=0;baseProduced=0;baseStream=-1;basePeriod=0;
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
            }else if(buf.type==XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING)app.requestStop();
            else if(buf.type==XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING)app.center++;
            else if(buf.type==XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED)controls->profile();
            buf={XR_TYPE_EVENT_DATA_BUFFER};
        }
    }
    void latch(XrTime when) {
        {
            std::lock_guard lock(app.uiMutex);
            panelKind=app.panel;
            show=panelKind!=HIDDEN;menu=panelKind>=LIST&&panelKind!=TOOLS;
            previewShift=app.previewShift;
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
        }
        const int stream=app.stream;
        GLsync waitFence=nullptr;
        bool shouldLog=false;
        Frame logFrame{};
        {
        std::lock_guard lock(app.frameMutex);
        const uint64_t total=app.produced.load();
        if(!total){slot=-1;app.reading=-1;return;}
        const int64_t period=app.outputPeriodNs.load();
        // Only re-anchor the presentation clock on stream change or a genuine >5%
        // cadence change (e.g. toggling interpolation). Small EMA jitter in frame
        // period previously reset baseProduced=total almost every frame and skipped
        // queued interpolated mid-frames.
        const bool periodChanged=period>0 && (basePeriod<=0 || std::llabs(period-basePeriod) > basePeriod/20);
        if(baseStream!=stream)displayedId=0;
        if(base==0||baseStream!=stream||period<=0||periodChanged){
            base=when;baseProduced=total;baseStream=stream;basePeriod=period;
        }
        uint64_t wanted=total;
        if(basePeriod>0 && when>=base) {
            const uint64_t elapsed=uint64_t(when-base);
            wanted=std::min(total,baseProduced+elapsed/uint64_t(basePeriod));
            wanted=std::max(wanted,baseProduced);
            // When the producer publishes an interpolated (mid, cur) pair back-to-back
            // after an inference interval, advance one frame at a time and re-anchor
            // the cadence clock so mid frames are paced evenly instead of skipped.
            if(displayedId>0 && wanted>displayedId+1 && total>displayedId && total-displayedId<=4){
                wanted=displayedId+1;
                base=when;
                baseProduced=wanted;
            }
            // Keep audio-video latency bounded (~2-3 frames) without skipping
            // alternating interpolated frames when the clock slightly lags.
            if(total>wanted+3){
                wanted=total-3;
                base=when;
                baseProduced=wanted;
            }
        }
        int wantedSlot=int((wanted-1)%app.frames.size());
        if(app.frames[wantedSlot].id!=wanted||app.frames[wantedSlot].stream!=stream)
            wantedSlot=app.latest;
        if(wantedSlot<0||app.frames[wantedSlot].stream!=stream){
            slot=-1;
            app.reading=-1;
            base=0;baseStream=-1;baseProduced=0;basePeriod=0;
            return;
        }
        if(slot==wantedSlot)return;
        slot=wantedSlot;
        app.reading=slot;
        if(slot>=0){
            auto& cur=app.frames[slot];
            if(cur.fence){
                waitFence=cur.fence;
                cur.fence=nullptr;
            }
            app.consumed=cur.id;
            displayedId=cur.id;
            if(cur.mode!=displayedMode||cur.stream!=displayedStream||cur.strength!=displayedStrength||cur.width!=displayedWidth){
                shouldLog=true;
                logFrame.stream=cur.stream;logFrame.id=cur.id;logFrame.mode=cur.mode;
                logFrame.strength=cur.strength;logFrame.timestamp=cur.timestamp;logFrame.width=cur.width;
                displayedWidth=cur.width;
                displayedMode=cur.mode;displayedStream=cur.stream;displayedStrength=cur.strength;
            }
        }
        }
        if(waitFence){
            glWaitSync(waitFence,0,GL_TIMEOUT_IGNORED);
            glDeleteSync(waitFence);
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
    void updateFilm(const Frame& cur,int i,const std::string& sample){
        auto& sw=renderSet->film[i];
        GLuint dest=sw.begin();
        bool copied=false;
        if(copyImage&&cur.width==sw.w){
            while(glGetError()!=GL_NO_ERROR){}
            // Bitwise transfer. Input RGBA8 already contains display sRGB codes.
            copyImage(cur.tex,GL_TEXTURE_2D,0,i*cur.width,0,0,dest,GL_TEXTURE_2D,0,0,0,0,sw.w,sw.h,1);
            GLenum error=glGetError();
            if(error==GL_NO_ERROR)copied=true;
            else{copyImage=nullptr;LOGI("FILM copy GL=%u, using shader",error);}
        }
        if(!copied){
            glUseProgram(scene);
            glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,cur.tex);
            glUniform1i(scenePanelKind,0);
            glUniform1i(sceneEye,i);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
#if PILI_TEST
        proof(sw,sample,"film",i);
#else
        (void)sample;
#endif
        glcheck("film quad");
        sw.end();
    }
    void updateUI(int i,const std::string& sample){
        auto& sw=renderSet->panelSwap(panelKind,i);
        sw.begin();
        glUseProgram(scene);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,renderSet->hud);
        glUniform1i(scenePanelKind,panelKind);
        const auto& box=pointing.hover;
        glUniform4f(sceneHover,box.left,box.top,box.right,box.bottom);
        glUniform1i(sceneLensCount,glass.active);
        if(glass.active){
            glUniform4fv(sceneLenses,glass.active,glass.rects.data());
            glUniform2f(sceneLightPoint,glass.x,glass.y);
        }
        glUniform2f(sceneGuide,i?1.f:-1.f,(i?1.f:-1.f)*previewShift);
        glDrawArrays(GL_TRIANGLES,0,3);
#if PILI_TEST
        proof(sw,sample,"ui",i);
#else
        (void)sample;
#endif
        glcheck("UI quad");
        sw.end();
    }
    bool render(XrTime when,LayerList& layers){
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
        latch(when);
        pointing.update(*controls,origin,screen,panelKind,targets,testX,testY,testClick);
        std::string sample;
#if PILI_TEST
        {
            std::lock_guard lock(app.uiMutex);
            if(slot>=0&&app.frames[slot].stream==app.sampleStream&&!app.sampleDirectory.empty()){
                const char* name=panelKind==CALIBRATION?"calibration":panelKind==DISPLAY?"display":menu?"menu":"video";
                sample=app.sampleDirectory+"/"+name;
                app.sampleDirectory.clear();
            }
        }
#endif
        RenderSet& r=*renderSet;
        // Browsing pauses the movie and keeps the film quad visible behind the
        // list panel, including the home page. Returning from playback therefore
        // leaves the last stereo frame on screen beside the browse window.
        const bool film=(slot>=0&&panelKind!=CALIBRATION) ||
                        (isBrowseKind(panelKind)&&r.filmId!=0);
        const bool panel=show&&r.hudVersion!=0;
        const bool pointers=panel&&(pointing.rays[0].visible||pointing.rays[1].visible);
        const auto visibility=[](int i){return i?XR_EYE_VISIBILITY_RIGHT:XR_EYE_VISIBILITY_LEFT;};
        if(lake)lake->submit(layers,local,views);
        if(film){
            auto pose=pointing.film.pose(origin);
            if(slot>=0){
                Frame& cur=app.frames[slot];
                Frame snap{};
                bool validSnap=false;
                const int activeStream=app.stream.load();
                {
                    std::lock_guard lock(app.frameMutex);
                    snap.id=cur.id;
                    snap.tex=cur.tex;
                    snap.width=cur.width;
                    snap.stream=cur.stream;
                    validSnap=(snap.id!=0&&snap.tex!=0&&snap.width>0&&snap.stream==activeStream);
                    if(!validSnap)app.reading=-1;
                }
                if(!validSnap){
                    slot=-1;
                    if(snap.stream!=activeStream&&!isBrowseKind(panelKind)){
                        r.filmId=0;
                    }else if(r.filmId!=0){
                        for(int i=0;i<2;i++)
                            layers.quad(local,r.film[i],pose,pointing.film.width,visibility(i),false);
                    }
                }else{
                    bool filmUpdated=false;
                    for(int i=0;i<2;i++){
                        // Browsing pauses the movie. Keep the last film swapchain image
                        // stable while the list UI is active so the two composition
                        // layers cannot flash during UI repaints. Refresh it once when
                        // the film swapchain is new.
                        if(r.filmId==0||(!isBrowseKind(panelKind)&&r.filmId!=snap.id)||!sample.empty()){
                            updateFilm(snap,i,sample);
                            filmUpdated=true;
                        }
                        layers.quad(local,r.film[i],pose,pointing.film.width,visibility(i),false);
                    }
                    if(filmUpdated){
                        r.filmId=snap.id;
                        GLsync newFence=glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE,0);
                        glFlush();
                        GLsync oldFence=nullptr;
                        {
                            std::lock_guard lock(app.frameMutex);
                            oldFence=cur.consumerFence;
                            cur.consumerFence=newFence;
                        }
                        if(oldFence)glDeleteSync(oldFence);
                    }
                }
            }else{
                for(int i=0;i<2;i++)
                    layers.quad(local,r.film[i],pose,pointing.film.width,visibility(i),false);
            }
        }
        if(panel){
            bool stereo=panelKind==CALIBRATION;
            bool moving=glass.update(when,pointing.rays[pointing.owner],!pointing.stick);
            for(int i=0;i<(stereo?2:1);i++){
                if(moving||panelKind!=r.drawnPanel||r.hudVersion!=r.drawnVersion||
                   r.lastHover!=pointing.hover.id||!sample.empty())updateUI(i,sample);
                layers.quad(local,r.panelSwap(panelKind,i),pointing.planeFor(origin,panelKind,screen),pointing.width(panelKind),
                    stereo?visibility(i):XR_EYE_VISIBILITY_BOTH,true);
            }
            r.drawnVersion=r.hudVersion;r.drawnPanel=panelKind;r.lastHover=pointing.hover.id;
        }
        // The last, transparent projection holds only the 3D controller beams.
        // Film and UI never pass through its eye buffers.
        for(int i=0;i<2;i++){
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
        layers.pointers(local);
        if(lastLayerCount!=int(layers.count)||lastPanel!=panelKind||geometryChanged){
            LOGI("LAYERS count=%u film=%d ui=%d projection=1 panel=%d eye=%d width=%.1f distance=%.1f",
                layers.count,film?2:0,panel?(panelKind==CALIBRATION?2:1):0,panelKind,r.size,screen.width*.1f,screen.distance*.1f);
            lastLayerCount=layers.count;lastPanel=panelKind;geometryChanged=false;
        }
        return true;
    }
    void recorded(){
        ++submitted;
        if(slot>=0&&panelKind!=CALIBRATION&&!isBrowseKind(panelKind)){
            uint64_t fid=0;
            Clock::time_point latchedAt{};
            {
                std::lock_guard lock(app.frameMutex);
                const Frame& f=app.frames[slot];
                fid=f.id;
                latchedAt=f.latchedAt;
            }
            if(fid!=0&&fid!=submittedMovieId){
                ++changes;
                if(submittedMovieId&&fid>submittedMovieId+1)omitted+=fid-submittedMovieId-1;
                submittedMovieId=fid;
                if(app.playing)deliveryMs.push_back(millis(latchedAt));
            }
        }
        if(millis(stats)>=3000){
            const double window=millis(stats);
            LOGI("XR focused=%d display=%.1f newVideo=%.1f stereoViews=2 HUD=%d menu=%d rate=%.1f eye=%d",
                focused,1000.*submitted/window,1000.*changes/window,show,menu,refresh.actual,screen.eye);
            if(!deliveryMs.empty()){
                // Counts worker publications missed by the XR loop. The timing ends
                // at xrEndFrame, before compositor scan-out and optical display.
                double sum=0;
                for(double value:deliveryMs)sum+=value;
                std::sort(deliveryMs.begin(),deliveryMs.end());
                size_t n=deliveryMs.size();
                LOGI("DELIVERY samples=%zu omitted=%llu latchToEndAvg=%.2f p95=%.2f max=%.2f",
                    n,(unsigned long long)omitted,sum/n,deliveryMs[(n*95-1)/100],deliveryMs.back());
            }
            omitted=0;deliveryMs.clear();
            submitted=changes=0;stats=Clock::now();
        }
    }
    void pump(){
        while(!app.quit){
            events();
            if(!running||app.quit){std::this_thread::sleep_for(10ms);continue;}
            configure();
            XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO}; XrFrameState state{XR_TYPE_FRAME_STATE};
            XR(xrWaitFrame(session,&wi,&state));
            refresh.tick(session,state.predictedDisplayPeriod,focused);
            XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};XR(xrBeginFrame(session,&bi));
            if(focused)controls->poll(local,state.predictedDisplayTime,panelKind);
            LayerList layers;
            XrFrameEndInfo end{XR_TYPE_FRAME_END_INFO};
            end.displayTime=state.predictedDisplayTime;
            end.environmentBlendMode=XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
            if(state.shouldRender&&render(state.predictedDisplayTime,layers)){
                end.layerCount=layers.count;end.layers=layers.headers;
            }
            XR(xrEndFrame(session,&end));
            if(end.layerCount)recorded();
        }
    }
    ~Theater(){
        app.requestStop();
        if(worker.joinable())worker.join();
        if(running)xrRequestExitSession(session);
        controls.reset();
        lake.reset();
        renderSet.reset();
        if(scene)glDeleteProgram(scene);
        if(view)xrDestroySpace(view);
        if(local)xrDestroySpace(local);
        if(session)xrDestroySession(session);
        if(instance)xrDestroyInstance(instance);
    }
};


