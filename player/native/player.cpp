#include "theater.h"
#include "video.h"

// Only one OpenXR session may own the runtime. Let any previous instance finish
// on its own thread before the next one enters the loader.
static std::mutex currentMutex,runtimeMutex;
static std::shared_ptr<App> current;
static std::shared_ptr<App> get(JNIEnv* env,jobject activity) {
    std::lock_guard lock(currentMutex);
    auto a=current;
    return a && env->IsSameObject(a->activity,activity) ? a:nullptr;
}
static void runSession(std::shared_ptr<App> a,int launchDepth) {
    std::lock_guard sessionLock(runtimeMutex);
    try{
        Env j(a->vm);
        try{
            if(!a->quit){
                // Overlap model setup for a direct 3D launch with OpenXR
                // initialization. Theater joins the movie worker before the
                // depth queue leaves scope. All QNN work stays on its thread.
                pilivr::DepthStream<pilivr::DepthPacket> depth([&]{
                    return pilivr::DepthBackend(a->assets,a->cachePath,launchDepth);
                });
                Theater theater(*a,j.e);
                theater.init();
                theater.worker=std::thread([&]{
                    try{
                        Env worker(a->vm);
                        try{
                            GLContext gc(&theater.gl);
                            Movie video(*a,worker.e,depth,launchDepth!=0);
                            video.run();
                        }catch(const std::exception& e){if(!a->quit)a->fail(worker.e,e.what());a->requestStop();}
                    }catch(const std::exception& e){LOGE("worker Env failed: %s",e.what());a->requestStop();}
                });
                theater.pump();
            }
        }catch(const std::exception& e){a->fail(j.e,e.what());}
        // Theater has joined the video worker, including on exception paths.
        // Signal the owning activity even if another session replaced current.
        j.e->CallVoidMethod(a->activity,a->stopped);
        if(j.e->ExceptionCheck()){j.e->ExceptionDescribe();j.e->ExceptionClear();}
        LOGI("Session shutdown");
        jobject ref=nullptr;
        {
            std::lock_guard lock(currentMutex);
            if(current==a)current.reset();
            ref=a->activity;
            a->activity=nullptr;
        }
        if(ref)j.e->DeleteGlobalRef(ref);
    }catch(const std::exception& e){
        LOGE("session Env failed: %s",e.what());
        std::lock_guard lock(currentMutex);
        if(current==a)current.reset();
    }
}

#define JNI_FN(name) extern "C" JNIEXPORT void JNICALL Java_dev_pilivr_zipplayer_MainActivity_##name
static Screen screenSpec(int eye,int width,int distance){
    return {eyeSize(eye)?eye:2400,std::clamp(width,32,72),std::clamp(distance,22,50)};
}
JNI_FN(boot)(JNIEnv* env,jobject activity,jobject assets,jstring path,jint eye,jint width,jint distance,jint windowMm,jint windowWidthMm,jint launchDepth){
    std::lock_guard lock(currentMutex);
    if(current && env->IsSameObject(current->activity,activity) && !current->quit)return;
    if(!path)return;
    const char* dir=env->GetStringUTFChars(path,nullptr);
    if(!dir)return;
    std::string cachePath;
    try{
        cachePath=std::string(dir)+"/zip-20261020-512.cache";
    }catch(const std::exception& e){
        env->ReleaseStringUTFChars(path,dir);
        LOGE("boot cachePath alloc failed: %s",e.what());
        return;
    }
    env->ReleaseStringUTFChars(path,dir);
    std::shared_ptr<App> next;
    try{
        next=std::make_shared<App>(env,activity,assets);
    }catch(const std::exception& e){
        LOGE("boot App init failed: %s",e.what());
        return;
    }
    if(current)current->requestStop();
    current=std::move(next);
    current->screen=screenSpec(eye,width,distance);
    current->renderWidth=current->screen.eye;
    current->windowMm=std::clamp(int(windowMm),1550,3650);
    current->windowWidthMm=std::clamp(int(windowWidthMm),1650,4850);
    current->cachePath=std::move(cachePath);
    pilivr_qnn::QnnDepth::initAdspLibraryPath();
    try{
        std::thread(runSession,current,int(launchDepth)).detach();
    }catch(const std::exception& e){
        LOGE("boot thread launch failed: %s",e.what());
        current->requestStop();
        if(current->activity){env->DeleteGlobalRef(current->activity);current->activity=nullptr;}
        current.reset();
    }
}
JNI_FN(screen)(JNIEnv* env,jobject self,jint eye,jint width,jint distance,jint playbackHz){
    if(auto app=get(env,self)){
        std::lock_guard lock(app->uiMutex);
        app->screen=screenSpec(eye,width,distance);
        app->playbackHz=playbackHz;
    }
}
JNI_FN(shutdown)(JNIEnv* env,jobject self){
    // Never block the UI thread while OpenXR or the decoder drains.
    if(auto app=get(env,self))app->requestStop();
}
extern "C" JNIEXPORT jboolean JNICALL
Java_dev_pilivr_zipplayer_MainActivity_interpolationCapability(JNIEnv* env,jobject self){
    if(auto app=get(env,self))return app->interpolationAvailable?JNI_TRUE:JNI_FALSE;
    return JNI_FALSE;
}
JNI_FN(recenter)(JNIEnv* env,jobject self){
    if(auto app=get(env,self))app->center++;
}
JNI_FN(newFrame)(JNIEnv* env,jobject self,jint stream){
    if(auto app=get(env,self)) {
        {
            std::lock_guard lock(app->workMutex);
            if(stream!=app->stream.load())return;
            app->signaled++;
        }
        app->cv.notify_one();
    }
}
JNI_FN(frameCounters)(JNIEnv* env,jobject self,jlongArray out){
    if(auto app=get(env,self);app && out && env->GetArrayLength(out)>=4){
        const auto visible=app->filmTicks.load(),missing=app->missingTicks.load();
        const jlong values[]={jlong(app->signaled.load()),jlong(app->latchedFrames.load()),
                              jlong(app->produced.load()),jlong(app->presentedFrames.load()),
                              jlong(app->motionLeadUs.load()),jlong(app->acceptedDepthFrames.load()),
                              jlong(app->ecoActive.load()),jlong(visible+missing),jlong(visible),
                              jlong(app->heldTicks.load()),jlong(missing)};
        env->SetLongArrayRegion(out,0,std::min<jsize>(env->GetArrayLength(out),std::size(values)),values);
    }
}
JNI_FN(subtitles)(JNIEnv* env,jobject self,jint mode){
    if(auto app=get(env,self)){
        app->captionMode=std::clamp(int(mode),0,2);
        app->refresh();
    }
}
JNI_FN(newSubtitle)(JNIEnv* env,jobject self){
    if(auto app=get(env,self)){
        app->subtitleSerial++;
        if(!app->playing.load()&&app->captionMode.load()==2){std::lock_guard lock(app->workMutex);app->revision++;}
        app->cv.notify_one();
    }
}
JNI_FN(danmakuMode)(JNIEnv* env,jobject self,jboolean enabled){
    if(auto app=get(env,self)){
        app->danmakuEnabled=enabled;
        app->refresh();
    }
}
JNI_FN(newDanmaku)(JNIEnv* env,jobject self){
    if(auto app=get(env,self)){
        app->danmakuSerial++;
        app->cv.notify_one();
    }
}
JNI_FN(passthroughMode)(JNIEnv* env,jobject self,jboolean enabled){
    if(auto app=get(env,self)){
        app->passthrough=enabled;
        LOGI("PASSTHROUGH requested=%d",enabled?1:0);
    }
}
JNI_FN(activeVideo)(JNIEnv* env,jobject self,jboolean active){
    if(auto app=get(env,self)) app->playing=active;
}
#if PILI_TEST
JNI_FN(testAim)(JNIEnv* env,jobject self,jint x,jint y,jint click){
    if(auto app=get(env,self)){
        std::lock_guard lock(app->uiMutex);
        app->aimX=x;app->aimY=y;app->aimClick=click;
    }
}
JNI_FN(proof)(JNIEnv* env,jobject self,jstring directory){
    if(!directory)return;
    if(auto app=get(env,self)){
        const char* s=env->GetStringUTFChars(directory,nullptr);
        if(!s)return;
        try{
            std::lock_guard lock(app->uiMutex);
            app->sampleDirectory=s;
            app->sampleStream=app->stream.load();
        }catch(const std::exception& e){
            LOGE("proof alloc failed: %s",e.what());
        }
        env->ReleaseStringUTFChars(directory,s);
    }
}
#endif
JNI_FN(config)(JNIEnv* env,jobject self,jint mode,jint strength,jint baseline,jint spaceDepth,jint convBias){
    if(auto app=get(env,self)){
#ifdef PILI_DA2_VARIANT
        app->mode=(mode==448||mode==518)?mode:518;
#else
        app->mode=(mode==320||mode==384||mode==512)?mode:384;
#endif
        app->strength=std::clamp(int(strength),0,3);
        app->baseline=std::clamp(int(baseline),8000,12500);
        app->spaceDepth=std::clamp(int(spaceDepth),75,135);
        app->convBias=std::clamp(int(convBias),-30,30);
        LOGI("CONFIG mode=%d level=%d baseline=%.4f space=%d",int(app->mode),int(app->strength),app->baseline/10000.f,int(app->spaceDepth));
        app->refresh();
    }
}
JNI_FN(interpolation)(JNIEnv* env,jobject self,jboolean enabled,jboolean eco){
    if(auto app=get(env,self)){
        app->ecoMotion=enabled&&eco;
        app->interpolate=enabled;
        app->refresh();
        LOGI("INTERPOLATE requested=%d eco=%d",enabled?1:0,enabled&&eco?1:0);
        LOGI("INTERPOLATE active=%d requested=%d capability=%d",
             (enabled&&app->interpolationAvailable)?1:0,enabled?1:0,
             app->interpolationAvailable?1:0);
    }
}
JNI_FN(inspectDepth)(JNIEnv* env,jobject self,jint presentation){
    if(auto app=get(env,self)){
        int view=std::clamp(int(presentation),0,2);
        if(app->inspection.exchange(view)!=view)app->refresh();
        LOGI("DEPTH view=%d",view);
    }
}
JNI_FN(movie)(JNIEnv* env,jobject self,jint stream,jfloat aspect,jint presentation){
    if(auto app=get(env,self)){
        std::scoped_lock lock(app->workMutex,app->frameMutex);
        if(stream==0||stream!=app->stream.load()){
            app->inputStart=app->signaled.load();
            app->trackFps=0.f;
            app->orderedSurface=false;
            app->normalRate=true;
            app->motionLeadUs=0;
            app->motionDelayMs=0;
            app->sourceWidth=1920;
            app->sourceHeight=1080;
        }
        app->aspect=(aspect>.05f&&aspect<20.f?aspect:16.f/9);
        app->subtitleResetSerial=app->subtitleSerial.load();
        app->danmakuResetSerial=app->danmakuSerial.load();
        app->presentation=presentation;
        app->stream=stream;
        app->epoch++;
        app->preview=stream!=0;
        app->revision++;
        app->cv.notify_one();
    }
}
JNI_FN(trackRate)(JNIEnv* env,jobject self,jint stream,jfloat fps,jboolean ordered,jfloat rate){
    if(auto app=get(env,self);app && app->stream.load()==stream){
        app->normalRate=rate==1.f;
        app->orderedSurface=ordered;
        app->trackFps=fps>0.f && fps<1000.f?fps:0.f;
    }
}
JNI_FN(sourceSize)(JNIEnv* env,jobject self,jint stream,jint width,jint height){
    if(auto app=get(env,self); app && (stream==0 || app->stream.load()==stream)){
        const int w=(width>=64&&width<=8192)?int(width):1920;
        const int h=(height>=64&&height<=8192)?int(height):1080;
        const bool changed=(app->sourceWidth.exchange(w)!=w)|(app->sourceHeight.exchange(h)!=h);
        if(changed)app->refresh();
    }
}
JNI_FN(stereoVideo)(JNIEnv* env,jobject self,jboolean enabled){
    if(auto app=get(env,self)){
        app->videoSbs=enabled;
        app->refresh();
        LOGI("VIDEO_SBS enabled=%d",enabled?1:0);
    }
}
JNI_FN(panel)(JNIEnv* env,jobject self,jobject bitmap,jint kind,jintArray targets,jint previewLevel,jint previewBaseline,jint previewBias) {
    auto app=get(env,self);if(!app)return;
    if(!bitmap||kind==HIDDEN){
        std::lock_guard lock(app->uiMutex);
        app->panel=HIDDEN;app->targets.clear();app->lenses.clear();app->menuActive=false;
        app->uiVersion++;
        return;
    }
    AndroidBitmapInfo info{};
    if(AndroidBitmap_getInfo(env,bitmap,&info)!=ANDROID_BITMAP_RESULT_SUCCESS){LOGI("PANEL reject bitmap info");return;}
    const bool validWidth=eyeSize(info.width)||(isTallPanel(kind)&&int(info.width)==PW);
    if(!validWidth||int(info.height)!=panelPixels(info.width,kind)||info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888){LOGI("PANEL reject kind=%d size=%ux%u expected=%d format=%d",kind,info.width,info.height,panelPixels(info.width,kind),info.format);return;}
    void* ptr=nullptr;
    if(AndroidBitmap_lockPixels(env,bitmap,&ptr)!=ANDROID_BITMAP_RESULT_SUCCESS||!ptr)return;
    const size_t rowBytes=size_t(info.width)*4;
    if(size_t(info.stride)<rowBytes){AndroidBitmap_unlockPixels(env,bitmap);LOGI("PANEL reject stride");return;}
    std::vector<uint8_t> pixels;
    {
        std::lock_guard lock(app->uiMutex);
        pixels.swap(app->uiStaging);
    }
    std::vector<Target> nextTargets,nextLenses;
    bool ok=false;
    try{
        pixels.resize(rowBytes*size_t(info.height));
        if(size_t(info.stride)==rowBytes)std::memcpy(pixels.data(),ptr,pixels.size());
        else for(uint32_t row=0;row<info.height;row++)
            std::memcpy(pixels.data()+size_t(row)*rowBytes,static_cast<unsigned char*>(ptr)+size_t(row)*size_t(info.stride),rowBytes);
        ok=true;
    }catch(const std::exception& e){
        LOGE("PANEL alloc failed: %s",e.what());
    }
    AndroidBitmap_unlockPixels(env,bitmap);
    if(!ok){
        std::lock_guard lock(app->uiMutex);
        app->uiStaging.swap(pixels);
        return;
    }
    if(targets){
        try{
            jsize n=env->GetArrayLength(targets);
            if(n<0||n>4096){LOGE("PANEL targets length rejected: %d",int(n));return;}
            std::vector<jint> v(n);
            if(n){
                env->GetIntArrayRegion(targets,0,n,v.data());
                if(env->ExceptionCheck()){
                    env->ExceptionDescribe();env->ExceptionClear();
                    return;
                }
            }
            for(int i=0;i+4<n;i+=5){
                auto& out=v[i]<0?nextLenses:nextTargets;
                out.push_back({v[i],v[i+1],v[i+2],v[i+3],v[i+4]});
            }
        }catch(const std::exception& e){
            LOGE("PANEL targets alloc failed: %s",e.what());
            return;
        }
    }
    std::lock_guard lock(app->uiMutex);
    app->ui.swap(pixels);
    app->uiStaging.swap(pixels);
    app->uiWidth=int(info.width);
    app->targets=std::move(nextTargets);
    app->lenses=std::move(nextLenses);
    if(kind==CALIBRATION){
        // Reference shot at unit scale. Express each ring's signed per-eye
        // displacement on the angular scale of the calibration panel.
        const float w=.1f*app->screen.width,d=.1f*app->screen.distance;
        const auto ref=stereoProjection(previewLevel,previewBaseline,app->spaceDepth.load(),1.f,
                                        .16f,previewBias,w,d,app->headParallax.load());
        const float px=(w/d)*(PANEL_DISTANCE/PANEL_WIDTH)*PW;
        app->previewNear=px*ref.leftOffset(1.f);
        app->previewFar=px*ref.leftOffset(.5f);
    }
    app->panel=kind;
    if(kind==BROWSE||kind==BROWSE_HOME||kind==LIST){
        app->menuActive=true;app->playlistVisible=false;app->settingsVisible=false;app->dockVisible=false;
    }else if(kind==BAR||kind==TOOLS||kind==THEATER_DUAL||kind==THEATER_SINGLE||kind==DISPLAY||kind==HIDDEN){
        app->menuActive=false;
    }
    app->uiVersion++;
}
JNI_FN(edgeStyle)(JNIEnv* env,jobject self,jint mode,jfloat strength){
    if(auto app=get(env,self)){
        app->edgeMode=mode==0?0:1;
        app->fadeStrength=std::isfinite(strength)?std::clamp(strength,0.f,1.f):.16f;
        app->refresh();
    }
}
JNI_FN(immersiveConfig)(JNIEnv* env,jobject self,jboolean curvedScreen,jboolean headParallax,jboolean decoupledDepth){
    if(auto app=get(env,self)){
        app->curvedScreen=curvedScreen;
        app->headParallax=headParallax;
        app->decoupledDepth=decoupledDepth;
        if(!headParallax){ app->headParallaxX=0.f; app->headParallaxY=0.f; }
        LOGI("IMMERSIVE curved=%d parallax=%d decoupled=%d",curvedScreen?1:0,headParallax?1:0,decoupledDepth?1:0);
        app->refresh();
    }
}
JNI_FN(stereoMode)(JNIEnv* env,jobject self,jint mode){
    if(auto app=get(env,self)){
        app->videoStereoMode=std::clamp(int(mode),0,3);
        app->refresh();
    }
}
JNI_FN(contentPreset)(JNIEnv* env,jobject self,jint preset){
    if(auto app=get(env,self)){
        app->contentPreset=std::clamp(int(preset),0,1);
        LOGI("CONTENT_PRESET=%d",int(app->contentPreset.load()));
        app->refresh();
    }
}
JNI_FN(hudMask)(JNIEnv* env,jobject self,jboolean enabled){
    if(auto app=get(env,self)){
        app->hudMaskEnabled=enabled;
        LOGI("HUD_MASK=%d",enabled?1:0);
        app->refresh();
    }
}
JNI_FN(ldiMode)(JNIEnv* env,jobject self,jint mode){
    if(auto app=get(env,self)){
        const int clamped=std::clamp(int(mode),0,1);
        app->ldiMode=clamped;
        if(clamped==0) app->ldiLookaheadDelayMs=0;
        LOGI("LDI_MODE=%d",clamped);
        app->refresh();
    }
}
JNI_FN(streamLive)(JNIEnv* env,jobject self,jboolean isLive){
    if(auto app=get(env,self)){
        app->isLiveStream=isLive;
        if(isLive) app->ldiLookaheadDelayMs=0;
        LOGI("STREAM_LIVE=%d",isLive?1:0);
        app->refresh();
    }
}
extern "C" JNIEXPORT jint JNICALL Java_dev_pilivr_zipplayer_MainActivity_lookaheadDelayMs(JNIEnv* env,jobject self){
    if(auto app=get(env,self)){
        if(app->isLiveStream)return 0;
        return jint(std::max(app->motionDelayMs.load(),app->ldiLookaheadDelayMs.load()));
    }
    return 0;
}
JNI_FN(theaterLayout)(JNIEnv* env,jobject self,jboolean dualPane,jboolean playlistOpen,jboolean settingsOpen,jboolean dockOpen,jboolean coverFit){
    if(auto app=get(env,self)){
        bool fitChanged;
        {
            std::lock_guard lock(app->uiMutex);
            app->playlistVisible=playlistOpen;
            app->settingsVisible=settingsOpen;
            app->dockVisible=dockOpen;
            fitChanged = app->coverFit.exchange(coverFit != 0) != (coverFit != 0);
            if(isTheaterKind(app->panel))app->panel=dualPane?THEATER_DUAL:THEATER_SINGLE;
            if(dualPane||playlistOpen||settingsOpen||dockOpen)app->menuActive=false;
        }
        // Only the crop affects the movie texture. Panels have their own XR updates.
        if(fitChanged) app->refresh();
    }
}
static bool readPanelBitmap(JNIEnv* env,jobject bitmap,jintArray targets,const char* tag,
                            std::vector<uint8_t>& pixels,AndroidBitmapInfo& info,std::vector<Target>& parsed){
    if(!bitmap||AndroidBitmap_getInfo(env,bitmap,&info)!=ANDROID_BITMAP_RESULT_SUCCESS||
       info.format!=ANDROID_BITMAP_FORMAT_RGBA_8888||info.width==0||info.height==0||
       info.width>8192||info.height>8192||size_t(info.stride)<size_t(info.width)*4){
        LOGE("%s bitmap rejected",tag);return false;
    }
    void* ptr=nullptr;
    if(AndroidBitmap_lockPixels(env,bitmap,&ptr)!=ANDROID_BITMAP_RESULT_SUCCESS||!ptr)return false;
    bool ok=true;
    try{
        pixels.resize(size_t(info.width)*info.height*4);
        const size_t rowBytes=size_t(info.width)*4;
        for(uint32_t row=0;row<info.height;row++)
            std::memcpy(pixels.data()+size_t(row)*rowBytes,static_cast<unsigned char*>(ptr)+size_t(row)*info.stride,rowBytes);
        if(targets){
            jsize n=env->GetArrayLength(targets);
            if(n<0||n>4096)ok=false;
            else{
                std::vector<jint> v(n);
                if(n){
                    env->GetIntArrayRegion(targets,0,n,v.data());
                    if(env->ExceptionCheck()){env->ExceptionDescribe();env->ExceptionClear();ok=false;}
                }
                if(ok)for(int i=0;i+4<n;i+=5)if(v[i]>0)parsed.push_back({v[i],v[i+1],v[i+2],v[i+3],v[i+4]});
            }
        }
    }catch(const std::exception& e){
        LOGE("%s alloc failed: %s",tag,e.what());ok=false;
    }
    AndroidBitmap_unlockPixels(env,bitmap);
    return ok;
}
// The XR thread uploads these UI textures on version changes. Neither
// panel changes movie pixels, so neither should advance the video revision.
JNI_FN(playlistPanel)(JNIEnv* env,jobject self,jobject bitmap,jintArray targets){
    auto app=get(env,self);if(!app||!bitmap)return;
    AndroidBitmapInfo info{};
    std::vector<uint8_t> pixels;
    std::vector<Target> parsed;
    if(!readPanelBitmap(env,bitmap,targets,"PLAYLIST",pixels,info,parsed))return;
    {
        std::lock_guard lock(app->uiMutex);
        app->playlistUi=std::move(pixels);
        app->playlistUiW=int(info.width);app->playlistUiH=int(info.height);
        app->playlistTargets=std::move(parsed);
        app->playlistVersion++;
    }
}
JNI_FN(settingsPanel)(JNIEnv* env,jobject self,jobject bitmap,jintArray targets){
    auto app=get(env,self);if(!app||!bitmap)return;
    AndroidBitmapInfo info{};
    std::vector<uint8_t> pixels;
    std::vector<Target> parsed;
    if(!readPanelBitmap(env,bitmap,targets,"SETTINGS",pixels,info,parsed))return;
    {
        std::lock_guard lock(app->uiMutex);
        app->settingsUi=std::move(pixels);
        app->settingsUiW=int(info.width);app->settingsUiH=int(info.height);
        app->settingsTargets=std::move(parsed);
        app->settingsVersion++;
    }
}
