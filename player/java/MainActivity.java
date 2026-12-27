package dev.pilivr.zipplayer;

import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.SurfaceTexture;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import android.view.KeyEvent;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Toast;
import java.util.ArrayList;

public final class MainActivity extends Activity {
    static final String TAG="PiliPlayer";
    static final int QUALITY=1,MENU=2,FLAT=3,CENTER=4,OK=5,LEFT=6,RIGHT=7,UP=8,DOWN=9,TOOLBAR=10;
    static final int CONFIRM=13,APP_MENU=14;
    static final int BAR=1,LIST=2,CALIBRATION=3,LOADING=4,DISPLAY=5,BROWSE=6,TOOLS=7,BROWSE_HOME=8,
        THEATER_DUAL=9,THEATER_SINGLE=10;
    static final int SEEK_BAR=100,OPTICS=101,IPD_SETTINGS=102,LESS=103,MORE=104,AUTO=105,SAVE=106,
        CANCEL=107,PREV=108,NEXT=109,SCREEN=110,NARROW=111,WIDE=112,NEAR=113,FAR=114,
        DEFAULTS=115,WIDTH_TRACK=116,DIST_TRACK=117,DISPLAY_HZ=182,PLAYLIST_SCROLL=193,
        EDGE_FADE_TRACK=198,SPACE_DEPTH_TRACK=199,ROW=1000;
    static final int IPD_TRACK = 197, CAL_PRESET_SOFT = 121, CAL_PRESET_AUTO = 122, CAL_PRESET_CINEMA = 123, CONV_LESS = 125, CONV_MORE = 126;
    static final int[] CAL_ACTIONS = {CAL_PRESET_SOFT, CAL_PRESET_AUTO, CAL_PRESET_CINEMA, IPD_SETTINGS, LESS, MORE, CONV_LESS, CONV_MORE, SAVE, CANCEL};
    static final int PICK_FILE=71, PICK_FOLDER=72;
    static {
        System.loadLibrary("openxr_loader");
        if(!Flags.STAGE_A)System.loadLibrary("ncnn");
        System.loadLibrary("pilivr");
    }
    private native void boot(AssetManager am,String cachePath,int eye,int width,int distance,int windowMm,int windowWidthMm,int launchDepth);
    private native void subtitles(int mode);
    private native void screen(int eye,int width,int distance,int playbackHz);
    private native void activeVideo(boolean enabled);
    private native void shutdown();
    private native void recenter();
    private native void newFrame(int sequence);
    native void frameCounters(long[] counts);
    private native void newSubtitle();
    private native void danmakuMode(boolean enabled);
    native void newDanmaku();
    private native void passthroughMode(boolean enabled);
    private native void config(int width,int strength,int baseline,int spaceDepth,int convBias);
    private native void inspectDepth(int presentation);
    private native void interpolation(boolean enabled,boolean eco);
    private native boolean interpolationCapability();
    native void movie(int sequence,float aspect,int presentation);
    native void trackRate(int sequence,float fps,boolean orderedSurface,float playbackRate);
    native void sourceSize(int sequence, int width, int height);
    native void stereoVideo(boolean enabled);
    native void stereoMode(int mode);
    private native void edgeStyle(int mode,float strength);
    private native void immersiveConfig(boolean curvedScreen,boolean headParallax,boolean decoupledDepth);
    private native void ldiMode(int mode);
    private native void contentPreset(int preset);
    private native void hudMask(boolean enabled);
    native void streamLive(boolean isLive);
    private native int lookaheadDelayMs();
    private native void theaterLayout(boolean dualPane,boolean playlistOpen,boolean settingsOpen,boolean dockOpen,boolean coverFit);
    private native void playlistPanel(Bitmap bitmap,int[] targets);
    private native void settingsPanel(Bitmap bitmap,int[] targets);
    private native void panel(Bitmap b,int kind,int[] targets,float previewShift,float previewConv);
    private native void proof(String directory);
    private native void testAim(int x,int y,int click);
    final Handler ui=new Handler(Looper.getMainLooper());
    final HandlerThread frames=new HandlerThread("PiliVideoEvents");
    Library library;
    AndroidPortal browser;
    SearchInput searchInput;
    Playback video;
    Hud hud;
    volatile SurfaceTexture texture,subtitleTexture;
    private SurfaceTexture attachedTexture;
    private int textureStream;
    private SurfaceTexture danmakuTexture;
    private Surface danmakuSurface;
    private DanmakuOverlay danmakuOverlay;
    // Guard creation and both sides of teardown with the activity monitor.
    private boolean nativeUsesTextures, releaseRequested;
    Surface subtitleSurface;
    volatile boolean dead;
    boolean booted,resumed,focused,ready,paused,menu,hidden,picking,ended,muted;
    boolean calibration,returnToList;
    boolean interpolationEnabled,interpolationAvailable,ecoMotion;
    boolean temporaryEye;
    boolean curvedScreen=false, headParallax=true, decoupledDepth=true;
    int ldiMode=0; // 0=OFF (default gray-release), 1=Source-Space Local Two-Layer LDI
    int contentPreset=0;
    boolean hudMaskEnabled=false;
    boolean quickSettings;
    int captionMode;
    int inspection=0,playFocus=0;
    ScreenSettings display=new ScreenSettings(),beforeScreen;
    int screenIndex,rateTenths,actualEye,projection;
    int systemTenths,virtualTenths,draftTenths,calIndex;
    int convBiasSteps=0,draftConvSteps=0;
    long seekPreview=-1;
    long stickSeekDeltaMs=0;
    long stickSeekOriginMs=-1;
    boolean stickSeekActive=false;
    final Runnable stickSeekCommit=()->{if(!dead&&seekPreview>=0)commitSeek();};
    int mode=Flags.STAGE_A?518:384,strength=2,savedStrength=2,spaceDepth=100,selected=0;
    int lastLookaheadDelayMs=-1;
    long until=0,noteUntil=0,saveAt=0,statsAt=0;
    int testStream=-1;
    int previousCommand=-1;
    long previousInput=0;
    String pending,playingKey,note="",failure="";
    Video pendingItem;
    Tracks pendingTracks;
    long pendingTime=-1;
    int externalRequest=PICK_FILE;
    boolean resumeFile=true;
    final ArrayList<String> rows=new ArrayList<>();
    final Runnable ticker=new Runnable(){
        public void run(){
            if(dead)return;
            long now=SystemClock.uptimeMillis();
            if(video!=null&&booted)video.pollFrames(now);
            if(resumed){
                if(video!=null&&!menu&&now>=saveAt){video.save();saveAt=now+10000;}
                if(video!=null&&now>=statsAt&&(Flags.TEST||allowed())){
                    video.stats();statsAt=now+(Flags.TEST?1000:3000);
                }
                if(video!=null&&video.started&&booted&&!dead){
                    int curDelay=(ldiMode!=0&&!video.isLive)?Math.max(0,Math.min(150,lookaheadDelayMs())):0;
                    if(curDelay!=lastLookaheadDelayMs) syncAudioSync();
                }
                if(!menu&&!hidden)repaint();
            }
            ui.postDelayed(this,400);
        }
    };

    @Override protected void onCreate(Bundle state){
        super.onCreate(state);
        frames.start();
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        library=new Library(this);
        curvedScreen=library.prefs.getBoolean("curvedScreen",false);
        headParallax=library.prefs.getBoolean("headParallax",true);
        decoupledDepth=library.prefs.getBoolean("decoupledDepth",true);
        ldiMode=Math.max(0,Math.min(1,library.prefs.getInt("ldiMode",0)));
        if(getIntent().hasExtra("ldiMode"))
            ldiMode=Math.max(0,Math.min(1,getIntent().getIntExtra("ldiMode",ldiMode)));
        contentPreset=Math.max(0,Math.min(1,library.prefs.getInt("contentPreset",0)));
        hudMaskEnabled=library.prefs.getBoolean("hudMask",false);
        if(getIntent().hasExtra("contentPreset"))
            contentPreset=Math.max(0,Math.min(1,getIntent().getIntExtra("contentPreset",contentPreset)));
        if(getIntent().hasExtra("hudMask"))
            hudMaskEnabled=getIntent().getBooleanExtra("hudMask",hudMaskEnabled);
        browser=new AndroidPortal(this);
        danmakuOverlay=new DanmakuOverlay();
        danmakuOverlay.setConfig(browser.danmakuConfig());
        display=new ScreenSettings(library.prefs.getInt("eye",2400),library.prefs.getInt("screenWidth",52),
            library.prefs.getInt("screenDistance",31),library.prefs.getInt("playbackHz",0));
        hud=new Hud();
        Cinema.configureDepths(Flags.STAGE_A);
        mode=library.prefs.getInt("mode",Flags.STAGE_A?518:384);
        if(!Cinema.supportsDepth(mode))mode=Flags.STAGE_A?518:384;
        strength=savedStrength=Math.min(3,Math.max(1,library.prefs.getInt("level",2)));
        virtualTenths=library.prefs.getInt("virtualTenths",0);
        convBiasSteps=Math.max(-3,Math.min(3,library.prefs.getInt("convBias",0)));
        // Default motion interpolation OFF so 384/512 depth budgets go to real
        // inference frames instead of heavy optical-flow overhead.
        if(!library.prefs.getBoolean("interpolationDefaultV3",false)){
            interpolationEnabled=false;
            library.prefs.edit().putBoolean("interpolation",false)
                .putBoolean("interpolationDefaultV3",true).apply();
        }else interpolationEnabled=library.prefs.getBoolean("interpolation",false);
        spaceDepth=Math.max(75,Math.min(135,library.prefs.getInt("spaceDepth",100)));
        ecoMotion=getIntent().getBooleanExtra("ecoMotion",library.prefs.getBoolean("ecoMotion",false));
        if(getIntent().hasExtra("interpolation"))
            interpolationEnabled=getIntent().getBooleanExtra("interpolation",interpolationEnabled);
        // Explicit per-session opt-in. Avoid carrying caption guesses to another launch.
        captionMode=getIntent().getBooleanExtra("embeddedSubtitles",false)?2:
            getIntent().getBooleanExtra("protectCaptions",false)&&!interpolationEnabled?1:0;
        if(getIntent().hasExtra("depth")){
            int requested=getIntent().getIntExtra("depth",mode);
            if(Cinema.supportsDepth(requested))mode=requested;
        }
        if(virtualTenths<580||virtualTenths>720)virtualTenths=0;
        readIntent(getIntent());
        if(Flags.TEST&&muted){
            if(!getIntent().hasExtra("testWidth"))mode=Flags.STAGE_A?518:384;
            strength=savedStrength=Math.min(3,Math.max(1,getIntent().getIntExtra("testStrength",2)));virtualTenths=0;
            ldiMode=Math.max(0,Math.min(1,getIntent().getIntExtra("ldiMode",0)));
            contentPreset=Math.max(0,Math.min(1,getIntent().getIntExtra("contentPreset",0)));
            hudMaskEnabled=getIntent().getBooleanExtra("hudMask",false);
        }
        SurfaceView view=new SurfaceView(this);
        view.getHolder().addCallback(new SurfaceHolder.Callback(){
            @Override public void surfaceCreated(SurfaceHolder h){
                // OpenXR XR_FB_display_refresh_rate owns the display cadence.
                if(!booted&&!dead){
                    booted=true;
                    int launchDepth=pending!=null&&interpolationEnabled&&strength>0?mode:0;
                    boot(getAssets(),getCacheDir().getPath(),display.eye,display.width,display.distance,
                        library.prefs.getInt("windowMm",2050),library.prefs.getInt("windowWidthMm",2895),launchDepth);
                    screen(display.eye,display.width,display.distance,display.playbackHz);
                    subtitles(captionMode);
                    applyConfig();
                    applyLdiMode();
                    applyContentPreset();
                    applyHudMask();
                    applyInterpolation();
                    syncEdgeNative();
                    syncPassthroughNative();
                    syncTheaterNative();
                    reveal(8500);
                }
            }
            @Override public void surfaceChanged(SurfaceHolder h,int f,int w,int height){}
            @Override public void surfaceDestroyed(SurfaceHolder h){}
        });
        searchInput=new SearchInput(this,view);
        ui.post(ticker);
    }
    private void readIntent(Intent intent){
        quickSettings=false;
        muted=Flags.TEST&&intent.getBooleanExtra("testMuted",false);
        if(beforeScreen!=null)endScreen(false);
        // Session-only comparisons use the same paths as the screen editor.
        DisplayPreset preset=Cinema.displayPresetForEye(intent.getIntExtra("displayPreset",0));
        if(preset!=null){
            selectDisplayPreset(preset,false);
        }else if(intent.hasExtra("renderEye")||intent.hasExtra("playbackHz")){
            if(intent.hasExtra("renderEye"))temporaryEye=true;
            display=new ScreenSettings(intent.getIntExtra("renderEye",display.eye),display.width,display.distance,
                intent.getIntExtra("playbackHz",display.playbackHz));
            if(booted)applyScreen();
        }
        if(video!=null)video.muted=muted;
        String key=null;
        if(Intent.ACTION_VIEW.equals(intent.getAction())&&intent.getData()!=null){
            key=library.add(intent);
            if(key==null)error("媒体读取失败，请在片单中重新选择");
        }else if(intent.getBooleanExtra("demo",false))key=Library.DEMO;
        if(Flags.TEST&&muted){
            display=new ScreenSettings(intent.getIntExtra("testEye",2400),52,31);
            if(booted)applyScreen();
            int slot=intent.getIntExtra("testSlot",-1);
            String slotKey=library.fileAt(slot);
            if(slotKey!=null)key=slotKey;
            int width=intent.getIntExtra("testWidth",0);
            if(Cinema.supportsDepth(width)){
                mode=width;strength=savedStrength=2;virtualTenths=0;
                if(booted)applyConfig();
            }
        }
        if(key!=null){
            browser.hide();
            pendingItem=null;pendingTracks=null;pendingTime=-1;
            pending=key;paused=false;menu=calibration=false;ended=false;seekPreview=-1;
            resumeFile=!intent.getBooleanExtra("fromStart",false);
            if(!muted&&!intent.getBooleanExtra("preserveProgress",false))
                library.prefs.edit().putString("last",key).apply();
            failure="";
        }else if(playingKey==null&&pending==null){
            if(muted)pending=Flags.TEST&&intent.hasExtra("testBvid")?null:library.last();
            else {menu=true;browser.open();}
        }
        sync();
    }
    @Override protected void onNewIntent(Intent intent){
        super.onNewIntent(intent);setIntent(intent);
        if(intent.hasExtra("interpolation")||intent.hasExtra("ecoMotion")){
            interpolationEnabled=intent.getBooleanExtra("interpolation",interpolationEnabled);
            ecoMotion=intent.getBooleanExtra("ecoMotion",ecoMotion);
            if(booted)applyInterpolation();
        }
        readIntent(intent);reveal(7000);
    }
    @Override protected void onResume(){
        super.onResume();resumed=true;
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_HIDE_NAVIGATION|
            View.SYSTEM_UI_FLAG_FULLSCREEN|View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY|View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        Log.i(TAG,"RESUME");sync();reveal(6500);
    }
    @Override protected void onPause(){
        if(searchInput!=null)searchInput.hide();
        cancelStickSeek();
        resumed=false;seekPreview=-1;if(video!=null)video.save();
        if(browser!=null&&video!=null&&!video.isLive&&video.started)browser.reportCloudHistory(video.item,video.time());
        sync();Log.i(TAG,"PAUSE");super.onPause();
    }
    @Override protected void onDestroy(){
        if(searchInput!=null)searchInput.hide();
        dead=true;ui.removeCallbacksAndMessages(null);
        if(video!=null)video.release();
        if(danmakuOverlay!=null){danmakuOverlay.detachSurface();danmakuOverlay.close();danmakuOverlay.shutdown();}
        browser.close();
        shutdown();
        if(subtitleSurface!=null)subtitleSurface.release();
        if(danmakuSurface!=null){danmakuSurface.release();danmakuSurface=null;}
        synchronized(this){
            if(texture!=null)texture.setOnFrameAvailableListener(null);
            if(subtitleTexture!=null)subtitleTexture.setOnFrameAvailableListener(null);
            if(danmakuTexture!=null)danmakuTexture.setOnFrameAvailableListener(null);
            frames.quitSafely();
            releaseRequested=true;
            releaseTexturesIfIdle();
        }
        super.onDestroy();
    }
    // Called after the GL worker exits. Either side may finish first.
    @SuppressWarnings("unused") private synchronized void onSessionStopped(){
        nativeUsesTextures=false;
        releaseTexturesIfIdle();
    }
    private void releaseTexturesIfIdle(){
        if(nativeUsesTextures||!releaseRequested)return;
        releaseTextures();
    }
    private void releaseTextures(){
        if(danmakuOverlay!=null)danmakuOverlay.detachSurface();
        if(danmakuSurface!=null){danmakuSurface.release();danmakuSurface=null;}
        if(danmakuTexture!=null){danmakuTexture.release();danmakuTexture=null;}
        if(attachedTexture!=null&&attachedTexture!=texture)attachedTexture.release();
        attachedTexture=null;
        if(texture!=null){texture.release();texture=null;}
        if(subtitleTexture!=null){subtitleTexture.release();subtitleTexture=null;}
    }
    // A VLC software output can retain the CPU producer connection on its
    // BufferQueue. A new Surface wrapper around the same queue is not enough.
    synchronized Surface createVideoSurface(int sequence){
        SurfaceTexture st=new SurfaceTexture(false);
        st.setDefaultBufferSize(1920,1080);
        st.setOnFrameAvailableListener(t->{
            if(dead||t!=texture)return;
            danmakuOverlay.onVideoFrame(SystemClock.uptimeMillis());
            newFrame(sequence);
        },new Handler(frames.getLooper()));
        textureStream=sequence;
        texture=st;
        return new Surface(st);
    }
    synchronized void retireVideoSurface(){
        if(texture==null)return;
        texture.setOnFrameAvailableListener(null);
        // The GL worker still owns the attached consumer. Rapid switches can
        // also retire a new, detached queue before the worker has seen it.
        if(texture!=attachedTexture)texture.release();
        texture=null;
    }
    // Only the video worker may bind a queue to its current EGL context.
    @SuppressWarnings("unused") private synchronized SurfaceTexture attachVideoTexture(int sequence,int id){
        if(dead||sequence!=textureStream||texture==null)return null;
        texture.attachToGLContext(id);
        if(attachedTexture!=null)attachedTexture.release();
        attachedTexture=texture;
        return texture;
    }
    @SuppressWarnings("unused") private synchronized SurfaceTexture makeSubtitleTexture(int id){
        if(dead)return null;
        nativeUsesTextures=true;
        SurfaceTexture st=new SurfaceTexture(id);
        st.setDefaultBufferSize(1920,1080);
        st.setOnFrameAvailableListener(t->{if(!dead)newSubtitle();},new Handler(frames.getLooper()));
        subtitleTexture=st;
        return st;
    }
    @SuppressWarnings("unused") private synchronized SurfaceTexture makeDanmakuTexture(int tex){
        if(dead)return null;
        if(danmakuSurface!=null){danmakuSurface.release();danmakuSurface=null;}
        SurfaceTexture st=new SurfaceTexture(tex);
        st.setDefaultBufferSize(1280,720);
        st.setOnFrameAvailableListener(s->{if(booted&&!dead)newDanmaku();},new Handler(frames.getLooper()));
        danmakuTexture=st;
        danmakuSurface=new Surface(st);
        if(danmakuOverlay!=null)danmakuOverlay.attachSurface(danmakuSurface);
        return st;
    }
    @SuppressWarnings("unused") private Bitmap lakeTexture(){
        try(java.io.InputStream stream=getAssets().open("dusk-lake.png")){
            android.graphics.BitmapFactory.Options opts=new android.graphics.BitmapFactory.Options();
            opts.inScaled=false;
            opts.inPreferredConfig=Bitmap.Config.ARGB_8888;
            return android.graphics.BitmapFactory.decodeStream(stream,null,opts);
        }catch(java.io.IOException ignored){return null;}
    }
    @SuppressWarnings("unused") private void onReady() {
        ui.post(()->{
            if(dead)return;
            interpolationAvailable=interpolationCapability();
            if(!interpolationAvailable)interpolationEnabled=false;
            applyInterpolation();
            Log.i(TAG,"INTERPOLATE available="+interpolationAvailable+" enabled="+interpolationEnabled);
            if(subtitleTexture!=null)subtitleSurface=new Surface(subtitleTexture);
            try{
                video=new Playback(this,library);
                video.muted=muted;
                video.setStereoOverride(browser.stereoFormatCode());
                syncAudioSync();
                ready=true;Log.i(TAG,"READY focused="+focused);sync();syncDanmakuNative();reveal(8500);
                if(Flags.TEST&&muted&&getIntent().hasExtra("testBvid")){
                    String id=getIntent().getStringExtra("testBvid");
                    if(id!=null&&id.matches("BV[a-zA-Z0-9]{10}")){
                        menu=true;
                        browser.open();
                        final int quality=getIntent().getIntExtra("testQuality",browser.getUi().getShelf().getPreference());
                        browser.background(()->{
                            try{
                                Video item=browser.api().detail(id).getVideo();
                                Tracks tracks=browser.api().stream(id,item.getCid(),quality);
                                ui.post(()->{
                                    if(!dead&&muted&&ready){
                                        startFromPage(item,tracks,true,0);
                                        // javac also emits this callback as a separate method.
                                        if(Flags.TEST&&getIntent().hasExtra("testInspection"))
                                            setInspection(getIntent().getIntExtra("testInspection",0));
                                    }
                                });
                            }catch(Exception e){
                                Log.e(TAG,"Test stream failed "+e.getClass().getSimpleName());
                            }
                            return kotlin.Unit.INSTANCE;
                        });
                    }
                }
            }catch(RuntimeException e){Log.e(TAG,"VLC init",e);error("播放器加载失败");}
        });
    }
    @SuppressWarnings("unused") private void onFocus(boolean active) {
        ui.post(()->{
            if(dead)return;
            focused=active;
            if(!active){cancelStickSeek();seekPreview=-1;}
            Log.i(TAG,"FOCUS "+active);sync();
            if(active)reveal(6500);
        });
    }
    @SuppressWarnings("unused") private void onFailure(String detail) {
        ui.post(()->{
            if(dead)return;
            error("初始化失败，请退出后重试");
            Toast.makeText(this,"PiliVR 3D · "+detail,Toast.LENGTH_LONG).show();
        });
    }
    @SuppressWarnings("unused") private void onCommand(int key) {
        ui.post(()->{if(!dead)command(key);});
    }
    @SuppressWarnings("unused") private void onEyeSpacing(int tenths) {
        ui.post(()->{
            if(dead||tenths==systemTenths)return;
            systemTenths=tenths;
            if(virtualTenths!=0)applyConfig();
            if(calibration)repaint();
        });
    }
    @SuppressWarnings("unused") private void onDisplay(int eye,int submitted,int hz10,int rejected){
        ui.post(()->{
            if(dead)return;
            actualEye=eye;projection=submitted;rateTenths=hz10;
            if(rejected!=0&&display.eye==rejected){
                display.eye=eye;
                if(beforeScreen!=null&&beforeScreen.eye==rejected)beforeScreen.eye=eye;
                if(beforeScreen==null&&!muted&&!temporaryEye)
                    library.prefs.edit().putInt("eye",eye).apply();
                message("当前设备未能分配 "+rejected+" 档，已保留 "+eye);
            }else if(!hidden)repaint();
        });
    }
    boolean browsing(){return menu&&beforeScreen==null&&!calibration&&browser!=null&&browser.active();}
    boolean theaterActive(){return ready&&video!=null&&!muted&&!menu&&beforeScreen==null&&!calibration&&browser!=null&&browser.theaterActive();}
    private int panelKind(){
        if(beforeScreen!=null)return DISPLAY;
        if(calibration)return CALIBRATION;
        if(browsing())return browser.getUi().getPage().getRoute()==Route.HOME?BROWSE_HOME:BROWSE;
        if(menu)return LIST;
        if(!ready)return LOADING;
        if(quickSettings)return TOOLS;
        if(theaterActive()){
            SceneSnapshot snap=browser.snapshot();
            return snap.getMode()==AppMode.THEATER_DUAL?THEATER_DUAL:THEATER_SINGLE;
        }
        return BAR;
    }
    private void syncEdgeNative(){
        if(booted&&!dead&&browser!=null)edgeStyle(browser.edgeModeCode(),browser.fadeStrength());
    }
    private void syncPassthroughNative(){
        if(booted&&!dead&&browser!=null)passthroughMode(browser.passthroughMode());
    }
    private void syncTheaterNative(){
        if(!booted||dead||browser==null)return;
        if(theaterActive()){
            SceneSnapshot snap=browser.snapshot();
            danmakuOverlay.setViewport(video.aspect,snap.getCoverFit());
            theaterLayout(snap.getMode()==AppMode.THEATER_DUAL,snap.getPlaylistVisible(),snap.getSettingsVisible(),snap.getDockVisible(),snap.getCoverFit());
        }else{
            if(video!=null)danmakuOverlay.setViewport(video.aspect,false);
            theaterLayout(false,false,false,false,false);
        }
    }
    void onVideoPosition(long ms){danmakuOverlay.onPosition(ms);}
    void onVideoSeek(long ms){danmakuOverlay.onSeek(ms);}
    private void syncAudioSync(){
        if(video==null||browser==null)return;
        boolean active3d=strength>0&&video.resolvedStereoMode()==0&&video.stereoOverride!=Playback.STEREO_2D;
        int extraDelayMs=(active3d&&booted&&!dead&&ldiMode!=0&&!video.isLive)?Math.max(0,Math.min(150,lookaheadDelayMs())):0;
        lastLookaheadDelayMs=extraDelayMs;
        video.setAudioSync(active3d,65,browser.audioOffsetMs(),extraDelayMs);
        if(danmakuOverlay!=null)danmakuOverlay.setDisplayDelayMs(extraDelayMs);
    }
    private void syncDanmakuNative(){
        if(booted&&!dead&&browser!=null){
            boolean on=!ended&&browser.danmakuEnabled()&&video!=null&&video.item!=null&&(!video.item.getLocal());
            Log.i(TAG,"DANMAKU sync on="+on+" enabled="+browser.danmakuEnabled()+" hasItem="+(video!=null&&video.item!=null)
                +" cid="+(video!=null&&video.item!=null?video.item.getCid():0L));
            danmakuMode(on);
            if(danmakuOverlay!=null)danmakuOverlay.setConfig(browser.danmakuConfig());
        }
    }
    private void exitTheater(Route targetRoute){
        if(video!=null)video.save();
        if(browser!=null&&video!=null&&!video.isLive&&video.started)browser.reportCloudHistory(video.item,video.time());
        if(danmakuOverlay!=null)danmakuOverlay.close();
        cancelStickSeek();
        quickSettings=false;seekPreview=-1;playFocus=0;
        browser.getUi().closeTheater();
        activeVideo(false);
        theaterLayout(false,false,false,false,false);
        menu=true;
        browser.open();
        if(targetRoute!=null)browser.getUi().go(targetRoute);
        sync();
        syncTheaterNative();
        repaint();
        reveal(4800);
    }
    private void exitTheaterToHome(){
        exitTheater(Route.HOME);
    }
    private void exitTheaterToRoute(Route route){
        exitTheater(route);
    }
    private void hidePlayback(){
        quickSettings=false;playFocus=0;
        if(!ready || video==null || !video.started || !failure.isEmpty() || ended || seekPreview>=0)return;
        hidden=true;until=0;panel(null,0,null,0,0f);
        Log.i(TAG,"HUD hidden paused="+paused);
    }
    private void setInspection(int next){
        inspection=Math.max(0,Math.min(2,next));
        inspectDepth(inspection);
        if(!quickSettings)message(inspection==0?"深度图已关闭":(inspection==1?"并排":"画中画")+"    ·    近亮远暗");
        else repaint();
    }
    // Receives hits against the exact bounds uploaded with the displayed bitmap.
    @SuppressWarnings("unused") private void onPointer(int kind,int action,int x,int phase) {
        ui.post(()->{
            if(action==192&&!dead&&!menu&&beforeScreen==null&&playingKey!=null){
                display.width=ScreenSettings.clamp(x,ScreenSettings.WIDTH_MIN,ScreenSettings.WIDTH_MAX);
                display.distance=ScreenSettings.clamp(phase,ScreenSettings.DIST_MIN,ScreenSettings.DIST_MAX);
                screen(display.eye,display.width,display.distance,display.playbackHz);
                if(!muted)library.prefs.edit().putInt("screenWidth",display.width).putInt("screenDistance",display.distance).apply();
                if(!hidden)message(String.format(java.util.Locale.ROOT,"银幕宽 %.1f m    ·    距离 %.1f m",x*.1f,phase*.1f));
                return;
            }
            if(dead||!resumed||(!focused&&!muted)||picking||kind!=panelKind())return;
            if(hidden&&kind!=THEATER_DUAL&&kind!=THEATER_SINGLE)return;
            if(phase==0&&(kind==TOOLS||kind==THEATER_DUAL||kind==THEATER_SINGLE)){
                if(action==Cinema.NIGHT_MODE){
                    browser.getUi().setNightMode(!browser.nightMode());
                    // The standalone playback panel is drawn while the browser is hidden.
                    if(kind==TOOLS)repaint();
                    return;
                }
                DisplayPreset preset=Cinema.displayPreset(action);
                if(preset!=null){selectDisplayPreset(preset,true);return;}
            }
            if(kind==THEATER_DUAL||kind==THEATER_SINGLE){
                if(action==PLAYLIST_SCROLL){browser.scrollPlaylist(x);return;}
                if(action==SEEK_BAR){
                    cancelStickSeek();
                    if(phase==3){seekPreview=-1;reveal(3000);return;}
                    if(video==null||video.duration()<=0)return;
                    seekPreview=Math.round(video.duration()*Hud.seekRatio(x,true));
                    if(phase==2)commitSeek();
                    reveal(4500);return;
                }
                if(phase!=0)return;
                if(action==Cinema.REWIND||action==Cinema.FORWARD){
                    cancelStickSeek();
                    if(video!=null){video.seek(action==Cinema.FORWARD?10000:-5000);}
                    reveal(4500);return;
                }
                if(action>=5000){
                    if(video!=null&&!video.isLive&&video.started){
                        video.save();
                        browser.reportCloudHistory(video.item,video.time());
                    }
                    browser.selectTheaterItem(action-5000,strength>0);return;
                }
                if(action==Cinema.DOCK_HOME){exitTheaterToHome();return;}
                if(action==Cinema.DOCK_TOGGLE_LIST){browser.getUi().togglePlaylist();syncTheaterNative();reveal(6500);return;}
                if(action==Cinema.DOCK_EDGE_GLASS){browser.getUi().setEdgeMode(EdgeMode.GLASS);syncEdgeNative();message("全局玻璃框模式");return;}
                if(action==Cinema.DOCK_EDGE_FADE){browser.getUi().setEdgeMode(EdgeMode.FADE);syncEdgeNative();message("全局渐隐模式");return;}
                if(action==Cinema.DOCK_PASSTHROUGH){
                    boolean next=!browser.passthroughMode();
                    browser.getUi().setPassthroughMode(next);
                    syncPassthroughNative();
                    message(next?"通透模式已开启":"沉浸星空已开启");
                    repaint();return;
                }
                if(action==Cinema.DOCK_LOCAL){exitTheaterToRoute(Route.LOCAL);return;}
                if(action==Cinema.DOCK_FOCUS){browser.getUi().setFocusMode(true);syncTheaterNative();hidePlayback();return;}
                if(action==Cinema.DOCK_DECODER){if(video!=null)video.switchDecoder();return;}
                if(action==Cinema.DOCK_DANMAKU){
                    boolean next=!browser.danmakuEnabled();
                    browser.getUi().setDanmakuEnabled(next);
                    syncDanmakuNative();
                    message(next?"弹幕已开启":"弹幕已关闭");
                    repaint();return;
                }
                if(action>=Cinema.PLAYBACK_RATE_BASE&&action<Cinema.PLAYBACK_RATE_BASE+5){
                    if(video!=null&&video.isLive)message("直播不支持倍速");
                    else{
                        float r=Cinema.playbackRates[action-Cinema.PLAYBACK_RATE_BASE];
                        browser.getUi().setPlaybackRate(r);
                        if(video!=null)video.setPlaybackRate(r);
                        if(danmakuOverlay!=null)danmakuOverlay.setPlaybackRate(r);
                        message("倍速 "+r+"x");
                    }
                    repaint();return;
                }
                if(action>=Cinema.DANMAKU_AREA_BASE&&action<Cinema.DANMAKU_AREA_BASE+4){
                    int idx=action-Cinema.DANMAKU_AREA_BASE;
                    if(idx==0){browser.getUi().setDanmakuEnabled(false);message("弹幕已关闭");}
                    else{
                        browser.getUi().setDanmakuEnabled(true);
                        browser.getUi().setDanmakuArea(Cinema.danmakuAreas[idx]);
                        message("弹幕区域已切换");
                    }
                    syncDanmakuNative();repaint();return;
                }
                if(action==Cinema.OPTIONS){playFocus=0;browser.getUi().toggleSettings(null);syncTheaterNative();reveal(6500);return;}
                if(action>=Cinema.STRENGTH&&action<Cinema.STRENGTH+4){
                    strength=action-Cinema.STRENGTH;
                    if(strength>0){
                        savedStrength=strength;
                        if(!muted)library.prefs.edit().putInt("level",strength).apply();
                    }
                    applyConfig();syncAudioSync();repaint();return;
                }
                if(Cinema.supportsDepth(action)){setQuality(action);repaint();return;}
                if(action>=Cinema.STEREO_FORMAT_BASE&&action<Cinema.STEREO_FORMAT_BASE+5){
                    int fmt=action-Cinema.STEREO_FORMAT_BASE;
                    browser.getUi().setStereoFormat(fmt);
                    return;
                }
                if(action>=Cinema.INSPECT&&action<Cinema.INSPECT+3){setInspection(action-Cinema.INSPECT);return;}
                if(action>=Cinema.INTERPOLATE&&action<Cinema.INTERPOLATE+3){
                    chooseInterpolation(action-Cinema.INTERPOLATE);
                    repaint();return;
                }
                if(action==Cinema.LDI_MODE||action==Cinema.LDI_MODE+1){
                    ldiMode=(action==Cinema.LDI_MODE+1)?1:(ldiMode==0?1:0);
                    if(!muted)library.prefs.edit().putInt("ldiMode",ldiMode).apply();
                    applyLdiMode();
                    syncAudioSync();
                    message(ldiMode!=0?"双层轮廓 LDI：开（灰度）":"双层轮廓 LDI：关");
                    repaint();return;
                }
                if(action==Cinema.CONTENT_PRESET){
                    contentPreset=contentPreset==0?1:0;
                    if(!muted)library.prefs.edit().putInt("contentPreset",contentPreset).apply();
                    applyContentPreset();
                    message(contentPreset!=0?"动漫优化：开":"动漫优化：关");
                    repaint();return;
                }
                if(action==Cinema.HUD_MASK){
                    hudMaskEnabled=!hudMaskEnabled;
                    if(!muted)library.prefs.edit().putBoolean("hudMask",hudMaskEnabled).apply();
                    applyHudMask();
                    message(hudMaskEnabled?"HUD 隔离：开":"HUD 隔离：关");
                    repaint();return;
                }
                if(action>=Cinema.CAPTIONS&&action<Cinema.CAPTIONS+3){
                    int next=action-Cinema.CAPTIONS;
                    if(next==1&&interpolationEnabled){message("硬字幕保护需要关闭插帧");return;}
                    if(next!=captionMode){
                        boolean reopen=next==2||captionMode==2;
                        captionMode=next;
                        subtitles(next);
                        if(reopen&&video!=null&&video.hasMedia()&&!ended){
                            long at=video.started?video.time():video.startAt;
                            video.open(video.key,false,video.item,video.network,at);
                        }
                        Log.i(TAG,"SUBTITLE mode="+next);
                    }
                    repaint();return;
                }
                if(action==Cinema.AUDIO_OFFSET_LESS||action==Cinema.AUDIO_OFFSET_MORE){
                    int next=Math.max(-100,Math.min(100,browser.audioOffsetMs()+(action==Cinema.AUDIO_OFFSET_MORE?10:-10)));
                    browser.getUi().setAudioOffsetMs(next);
                    syncAudioSync();repaint();return;
                }
                if(action==Cinema.SCREEN){startScreen();return;}
                if(action==Cinema.CALIBRATE){startCalibration();return;}
                if(action==Cinema.FLAT){
                    strength=strength==0?savedStrength:0;
                    applyConfig();syncAudioSync();
                    message(strength==0?"2D 原画":"实时 3D 已开启");
                    repaint();return;
                }
                if(action==Cinema.MAP){setInspection((inspection+1)%3);return;}
                if(action==Cinema.HIDE){browser.getUi().toggleDock(false);syncTheaterNative();repaint();return;}
                command(action);
                return;
            }
            if(action==Cinema.HIDE && phase==0){
                if(kind==BROWSE||kind==BROWSE_HOME){
                    if(!browser.getUi().getPage().getDialog().isEmpty()){browser.getUi().back();return;}
                    if(browser.getUi().getPage().getRoute()!=Route.SETTINGS || playingKey==null)return;
                    portalAction(Action.RESUME,0);return;
                }
                if(kind==DISPLAY){endScreen(false);return;}
                if(kind==CALIBRATION){endCalibration(false);return;}
                if(!menu)hidePlayback();
                return;
            }
            if((kind==TOOLS||kind==BAR)&&phase==0){
                playFocus=0;
                if(action==Cinema.OPTIONS){playFocus=0;quickSettings=!quickSettings;reveal(5500);return;}
                // The 2D/3D transport control is a real pointer target. Do not
                // route it through the keyboard command path, which could be
                // ignored while the quick-settings panel is being rebuilt.
                if(action==Cinema.FLAT){
                    strength=strength==0?savedStrength:0;
                    applyConfig();syncAudioSync();
                    message(strength==0?"2D 原画":"实时 3D 已开启");
                    repaint();
                    return;
                }
                if(action==Cinema.MAP){setInspection((inspection+1)%3);return;}
                if(action>=Cinema.INSPECT && action<Cinema.INSPECT+3){setInspection(action-Cinema.INSPECT);return;}
                if(action>=Cinema.CAPTIONS && action<Cinema.CAPTIONS+3){
                    int next=action-Cinema.CAPTIONS;
                    if(next==1&&interpolationEnabled){message("硬字幕保护需要关闭插帧");return;}
                    if(next!=captionMode){
                        boolean reopen=next==2||captionMode==2;
                        captionMode=next;
                        subtitles(next);
                        // VLC binds its subtitle surface at attachViews time.
                        if(reopen&&video!=null&&video.hasMedia()&&!ended){
                            long at=video.started?video.time():video.startAt;
                            video.open(video.key,false,video.item,video.network,at);
                        }
                        Log.i(TAG,"SUBTITLE mode="+next);
                    }
                    reveal(5500);return;
                }
                if(action>=Cinema.INTERPOLATE&&action<Cinema.INTERPOLATE+3){
                    chooseInterpolation(action-Cinema.INTERPOLATE);
                    reveal(5500);return;
                }
                if(action==Cinema.LDI_MODE || action==Cinema.LDI_MODE+1){
                    ldiMode=(action==Cinema.LDI_MODE+1)?1:(ldiMode==0?1:0);
                    if(!muted)library.prefs.edit().putInt("ldiMode",ldiMode).apply();
                    applyLdiMode();
                    syncAudioSync();
                    message(ldiMode!=0?"双层轮廓 LDI：开（灰度）":"双层轮廓 LDI：关");
                    reveal(5500);return;
                }
                if(action==Cinema.CONTENT_PRESET){
                    contentPreset=contentPreset==0?1:0;
                    if(!muted)library.prefs.edit().putInt("contentPreset",contentPreset).apply();
                    applyContentPreset();
                    message(contentPreset!=0?"动漫优化：开":"动漫优化：关");
                    reveal(5500);return;
                }
                if(action==Cinema.HUD_MASK){
                    hudMaskEnabled=!hudMaskEnabled;
                    if(!muted)library.prefs.edit().putBoolean("hudMask",hudMaskEnabled).apply();
                    applyHudMask();
                    message(hudMaskEnabled?"HUD 隔离：开":"HUD 隔离：关");
                    reveal(5500);return;
                }
                if(action>=Cinema.SPACE_DEPTH && action<Cinema.SPACE_DEPTH+4){
                    int[] values={75,100,125,135};
                    spaceDepth=values[action-Cinema.SPACE_DEPTH];
                    if(strength==0)strength=savedStrength;
                    if(!muted)library.prefs.edit().putInt("spaceDepth",spaceDepth).apply();
                    applyConfig();syncAudioSync();
                    Log.i(TAG,"SPACE_DEPTH value="+spaceDepth+" action="+action);
                    message("视差深度 "+spaceDepth+"%");
                    repaint();return;
                }
                if(action>=Cinema.STRENGTH && action<Cinema.STRENGTH+4){
                    strength=action-Cinema.STRENGTH;
                    if(strength>0){
                        savedStrength=strength;
                        if(!muted)library.prefs.edit().putInt("level",strength).apply();
                    }
                    applyConfig();syncAudioSync();repaint();return;
                }
                if(action==Cinema.FORWARD || action==Cinema.REWIND){
                    cancelStickSeek();
                    if(video!=null)video.seek(action==Cinema.FORWARD?10000:-5000);
                    reveal(4500);return;
                }
            }
            if(kind==BROWSE||kind==BROWSE_HOME){
                if(browser.getUi().drag(action,x,phase))return;
                if(action==190){browser.scroll(x);return;}
                if(action==191){
                    if(!muted)library.prefs.edit().putInt("windowMm",x).putInt("windowWidthMm",phase).apply();
                    browser.getUi().hint(String.format(java.util.Locale.ROOT,"窗口宽 %.2f m    ·    距离 %.2f m",phase*.001f,x*.001f));return;
                }
                if(phase==0){searchInput.hide();browser.getUi().click(action);}
                return;
            }
            if(kind==DISPLAY){
                if(action==WIDTH_TRACK||action==DIST_TRACK){
                    if(phase==3)return;
                    screenIndex=action==WIDTH_TRACK?1:2;
                    int old=screenIndex==1?display.width:display.distance;
                    display.slide(screenIndex,x);
                    if(phase==0||old!=(screenIndex==1?display.width:display.distance))applyScreen();
                }else if(phase==0)screenAction(action);
                return;
            }
            if(kind==CALIBRATION&&action==IPD_TRACK){
                if(phase!=0&&phase!=1&&phase!=2)return;
                float f=(Math.max(Hud.IPD_TRACK_L,Math.min(Hud.IPD_TRACK_R,x))-Hud.IPD_TRACK_L)/
                    (float)(Hud.IPD_TRACK_R-Hud.IPD_TRACK_L);
                draftTenths=Math.max(580,Math.min(720,580+Math.round(f*140f/5f)*5));
                noteUntil=0;repaint();
                return;
            }
            if(action==SEEK_BAR&&kind==BAR){
                cancelStickSeek();
                if(phase==3){seekPreview=-1;reveal(3000);return;}
                if(video==null||video.duration()<=0)return;
                float scale=(float)Math.sqrt((display.width/52f)*(31f/display.distance));
                scale=Math.max(.72f,Math.min(1.18f,scale));
                int unscaledX=Math.round(768f+(x-768f)/scale);
                seekPreview=Math.round(video.duration()*Hud.seekRatio(unscaledX));
                if(phase==2)commitSeek();
                reveal(4500);return;
            }
            if(phase!=0)return;
            if(action>=ROW&&menu&&!calibration){
                selected=action-ROW;
                if(selected>=0&&selected<rows.size())pickRow();
            }else if(action==PREV||action==NEXT){
                int size=libraryEntryCount()+2;
                selected=Math.min(size-1,Math.max(0,firstRow()+(action==NEXT?5:-5)));
                repaint();
            }else if(action==SCREEN)startScreen();
            else if(action==OPTICS)startCalibration();
            else if(calibration)calAction(action);
            else if(Cinema.supportsDepth(action))setQuality(action);
            else command(action);
        });
    }
    int firstRow(){
        int nf=libraryEntryCount()+2;
        int row=selected<nf?selected:Math.max(0,libraryEntryIndex(playingKey));
        return Math.max(0,Math.min(row/5*5,Math.max(0,(nf-1)/5*5)));
    }
    private void cancelStickSeek(){
        ui.removeCallbacks(stickSeekCommit);
        seekPreview=-1;
        stickSeekDeltaMs=0;
        stickSeekOriginMs=-1;
        stickSeekActive=false;
    }
    private void stickSeek(long deltaMs){
        if(video==null||(!video.started&&!ended))return;
        if(video.isLive){message("直播不支持快进/回退");return;}
        long dur=video.duration();
        if((ended||video.ended)&&dur<=0)return;
        if(!stickSeekActive||seekPreview<0){
            stickSeekOriginMs=(ended||video.ended)?dur:video.time();
        }
        long base=(stickSeekActive&&seekPreview>=0)?seekPreview:stickSeekOriginMs;
        long target=PlaybackTiming.stickSeekTarget(base,deltaMs,dur);
        seekPreview=target;
        stickSeekDeltaMs=target-stickSeekOriginMs;
        stickSeekActive=true;
        playFocus=0;
        ui.removeCallbacks(stickSeekCommit);
        ui.postDelayed(stickSeekCommit,280);
        reveal(3500);
    }
    private void commitSeek(){
        long target=seekPreview;
        long origin=stickSeekOriginMs;
        boolean fromStick=stickSeekActive;
        cancelStickSeek();
        if(video==null||video.isLive||target<0)return;
        if(fromStick&&target==origin)return;
        if(ended||video.ended){
            ended=false;
            video.open(video.key,false,video.item,video.network,target);
            onVideoSeek(target);
            syncDanmakuNative();
            sync();
        }else video.seekTo(target);
    }
    private int baseline(int tenths){
        // The runtime controls the projection cameras and physical lenses. This ratio
        // affects only binocular video disparity. 0 means follow the runtime.
        if(tenths==0||systemTenths==0)return 10000;
        return Math.max(8000,Math.min(12500,Math.round(tenths*10000f/systemTenths)));
    }
    private void applyConfig(){
        // The depth view requests inference even at zero disparity. Switch back to
        // plain playback on entering 2D; the depth button can still opt in explicitly.
        if(strength==0&&inspection!=0){inspection=0;inspectDepth(0);}
        config(mode,strength,baseline(virtualTenths),spaceDepth,convBiasSteps*6);
        applyImmersiveConfig();
    }
    void applyImmersiveConfig(){ if(booted&&!dead) immersiveConfig(curvedScreen,headParallax,decoupledDepth); }
    void applyLdiMode(){ if(booted&&!dead) ldiMode(ldiMode); }
    void applyContentPreset(){ if(booted&&!dead) contentPreset(contentPreset); }
    void applyHudMask(){ if(booted&&!dead) hudMask(hudMaskEnabled); }
    synchronized void updateSurfaceSize(int w,int h){
        if(dead||texture==null)return;
        int cw=Math.max(64,Math.min(3840,w));
        int ch=Math.max(64,Math.min(2160,h));
        try{ texture.setDefaultBufferSize(cw,ch); }catch(Exception ignored){}
    }
    float comfortDisparityDeg(int virtTenths,int convSteps){
        float screenWidthM=display.width/10f,viewDistM=Math.max(0.5f,display.distance/10f);
        float[] ranges={0f,.014f,.021f,.027f};
        float shift=ranges[Math.max(0,Math.min(3,strength))]*(baseline(virtTenths)/10000f)*
            (Math.max(75,Math.min(135,spaceDepth))/100f);
        float refRatio=5.2f/3.1f; float curRatio=screenWidthM/viewDistM;
        if(curRatio>refRatio) shift*=Math.max(0.55f,refRatio/curRatio);
        float convFraction=Math.max(0.01f,0.10f+convSteps*0.006f);
        double separationM=2.0*shift*convFraction*screenWidthM;
        return (float)Math.toDegrees(2.0*Math.atan(separationM/(2.0*viewDistM)));
    }
    private void chooseInterpolation(int value){
        if(value!=0&&!interpolationAvailable){message("当前设备不支持插帧");return;}
        interpolationEnabled=value!=0;
        ecoMotion=value==2;
        if(!muted)library.prefs.edit().putBoolean("interpolation",interpolationEnabled)
            .putBoolean("ecoMotion",ecoMotion).apply();
        applyInterpolation();
        message(ecoMotion?"省电插帧 · 常速 23–30 帧片源目标 40 帧":interpolationEnabled?"已开启 2 倍插帧":"插帧已关闭");
    }
    private void applyInterpolation(){
        if(interpolationEnabled&&captionMode==1){captionMode=0;subtitles(0);}
        interpolation(interpolationEnabled&&(!ready||interpolationAvailable),ecoMotion);
    }
    private void setQuality(int next){
        if(!Cinema.supportsDepth(next))return;
        mode=next;
        if(strength==0)strength=savedStrength;
        if(!muted)library.prefs.edit().putInt("mode",mode).apply();
        applyConfig();syncAudioSync();message("实时 3D  ·  "+Hud.resolution(mode));
    }
    private void selectDisplayPreset(DisplayPreset preset,boolean save){
        // A display shortcut never selects a motion profile or changes the film's geometry.
        display.eye=preset.getEye();
        display.playbackHz=preset.getHz();
        temporaryEye=!save;
        if(save&&!muted)library.prefs.edit().putInt("eye",display.eye)
            .putInt("playbackHz",display.playbackHz).apply();
        if(booted)screen(display.eye,display.width,display.distance,display.playbackHz);
        if(save)message("显示档位  "+preset.getLabel());
        Log.i(TAG,"DISPLAY preset="+display.eye+" playbackHz="+display.playbackHz+" saved="+(save&&!muted));
    }
    private void applyScreen(){
        screen(display.eye,display.width,display.distance,display.playbackHz);
        repaint();
    }
    private void startScreen(){
        returnToList=menu;
        cancelStickSeek();
        menu=true;beforeScreen=display.copy();screenIndex=0;
        seekPreview=-1;note="";noteUntil=0;
        sync();reveal(5000);
        Log.i(TAG,"DISPLAY open eye="+display.eye);
    }
    private void endScreen(boolean save){
        if(beforeScreen==null)return;
        if(!save)display=beforeScreen;
        else if(!muted)library.prefs.edit().putInt("eye",display.eye).putInt("screenWidth",display.width)
            .putInt("screenDistance",display.distance).putInt("playbackHz",display.playbackHz).apply();
        if(save)temporaryEye=false;
        beforeScreen=null;menu=returnToList&&(!save||browser.active());
        screen(display.eye,display.width,display.distance,display.playbackHz);
        Log.i(TAG,"DISPLAY "+(save?"saved":"cancelled")+" eye="+display.eye+" width="+display.width+" distance="+display.distance);
        sync();message(save?"已保存银幕设置":"已撤销银幕调整");
    }
    private void screenAction(int action){
        switch(action){
            case SAVE:case CANCEL:endScreen(action==SAVE);return;
            case DEFAULTS:display.reset();screenIndex=0;break;
            case 1920:case 2400:case 2880:display.eye=action;screenIndex=0;break;
            case NARROW:case WIDE:screenIndex=1;display.adjust(1,action==WIDE?1:-1);break;
            case NEAR:case FAR:screenIndex=2;display.adjust(2,action==FAR?1:-1);break;
            case DISPLAY_HZ:case DISPLAY_HZ+1:case DISPLAY_HZ+2:
                screenIndex=3;display.playbackHz=ScreenSettings.RATES[action-DISPLAY_HZ];break;
            default:return;
        }
        applyScreen();
    }
    private void screenKey(int key){
        if(key==UP||key==DOWN){
            screenIndex=Math.floorMod(screenIndex+(key==UP?-1:1),6);repaint();
        }else if(key==LEFT||key==RIGHT){
            if(screenIndex>=4){screenIndex=screenIndex==4?5:4;repaint();}
            else{display.adjust(screenIndex,key==LEFT?-1:1);applyScreen();}
        }else if(key==OK)screenAction(screenIndex==4?DEFAULTS:SAVE);
        else if(key==QUALITY)setQuality(Cinema.nextDepth(mode));
    }
    private void startCalibration(){
        cancelStickSeek();
        returnToList=menu;
        menu=calibration=true;seekPreview=-1;draftTenths=virtualTenths;draftConvSteps=convBiasSteps;calIndex=0;
        note="";noteUntil=0;
        sync();reveal(5000);
        Log.i(TAG,"CALIBRATION open");
    }
    private void endCalibration(boolean save){
        if(save){
            virtualTenths=draftTenths;
            convBiasSteps=Math.max(-3,Math.min(3,draftConvSteps));
            if(!muted)library.prefs.edit().putInt("virtualTenths",virtualTenths)
                .putInt("convBias",convBiasSteps).apply();
            applyConfig();
        }
        calibration=false;menu=returnToList&&(!save||browser.active());
        Log.i(TAG,"CALIBRATION "+(save?"saved":"cancelled")+" scale="+baseline(virtualTenths)+" conv="+convBiasSteps);
        sync();message(save?"已保存瞳距与立体舒适度设置":"已取消标定");
    }
    private void applyIpdPreset(int preset,boolean commit){
        int sys=systemTenths>0?systemTenths:640,vt,cb;
        if(preset==0){
            vt=Math.max(580,Math.min(720,Math.round(sys*0.85f/5f)*5));cb=-2;
        }else if(preset==2){
            vt=Math.max(580,Math.min(720,Math.round(sys*1.10f/5f)*5));cb=1;
        }else{
            vt=0;cb=0;
        }
        if(commit){
            virtualTenths=vt;convBiasSteps=cb;
            if(!muted)library.prefs.edit().putInt("virtualTenths",virtualTenths)
                .putInt("convBias",convBiasSteps).apply();
            applyConfig();
        }else{
            draftTenths=vt;draftConvSteps=cb;
        }
    }
    private void openIpdSettings(){
        Intent settings=new Intent("pui.settings.action.IPD_SETTINGS").setPackage("com.picovr.settings");
        try{
            if(settings.resolveActivity(getPackageManager())!=null){
                if(video!=null)video.save();
                startActivity(settings);
                Log.i(TAG,"IPD_SETTINGS launched");
                return;
            }
        }catch(RuntimeException e){Log.w(TAG,"IPD settings unavailable "+e.getClass().getSimpleName());}
        message("请在 PICO 快捷设置中打开瞳距调节");
    }
    private void calAction(int action){
        for(int i=0;i<CAL_ACTIONS.length;i++)if(CAL_ACTIONS[i]==action)calIndex=i;
        if(action==IPD_SETTINGS){openIpdSettings();return;}
        if(action==SAVE||action==CANCEL){endCalibration(action==SAVE);return;}
        if(action==CAL_PRESET_SOFT)applyIpdPreset(0,false);
        else if(action==CAL_PRESET_AUTO)applyIpdPreset(1,false);
        else if(action==CAL_PRESET_CINEMA)applyIpdPreset(2,false);
        else if(action==AUTO){draftTenths=0;draftConvSteps=0;}
        else if(action==CONV_LESS)draftConvSteps=Math.max(-3,draftConvSteps-1);
        else if(action==CONV_MORE)draftConvSteps=Math.min(3,draftConvSteps+1);
        else if(action==LESS||action==MORE){
            if(draftTenths==0)draftTenths=systemTenths==0?640:systemTenths;
            draftTenths=Math.max(580,Math.min(720,draftTenths+(action==MORE?5:-5)));
        }
        noteUntil=0;repaint();
    }

    boolean allowed(){return ready&&resumed&&(focused||muted)&&playingKey!=null&&!paused&&!menu&&!picking&&!ended&&failure.isEmpty();}
    void sync(){
        if(video==null||dead){if(danmakuOverlay!=null)danmakuOverlay.setPlaying(false);return;}
        if(ready&&resumed&&pending!=null&&!picking&&!menu){
            String key=pending;
            pending=null;playingKey=key;ended=false;
            boolean resume=resumeFile;resumeFile=true;
            Video info=pendingItem!=null?pendingItem:browser.local(key);
            Tracks tracks=pendingTracks;
            long start=pendingTime;
            pendingItem=null;pendingTracks=null;pendingTime=-1;
            activeVideo(allowed());
            video.open(key,resume,info,tracks,start);
            if(info==null||info.getLocal()){
                danmakuOverlay.close();
                syncDanmakuNative();
            }
        }
        boolean run=allowed();
        activeVideo(run);
        video.active(run);
        if(danmakuOverlay!=null)danmakuOverlay.setPlaying(run&&!paused&&!ended);
    }
    void open(String key,boolean resume){
        cancelStickSeek();
        if(video!=null&&video.network!=null&&key.equals(video.key)&&video.item!=null){
            menu=true;sync();browser.restart(video.item,strength!=0);reveal(4500);return;
        }
        browser.hide();
        pendingItem=null;pendingTracks=null;pendingTime=-1;
        failure="";calibration=menu=paused=ended=false;seekPreview=-1;pending=key;resumeFile=resume;
        sync();reveal(5000);
    }
    void startFromPage(Video item,Tracks tracks,boolean stereo,long ms){
        if(dead||(!browsing()&&!theaterActive()))return;
        if(!item.getLocal()&&tracks==null)return;
        if(item.getLocal()&&!Library.DEMO.equals(item.getId())&&!library.containsFile(item.getId())){
            browser.getUi().hint("请从本地片库重新选择该文件");return;
        }
        cancelStickSeek();
        if(!muted){
            boolean keepList=browser.theaterActive()&&browser.getUi().getTheater().getPlaylistOpen();
            browser.getUi().ensureTheater(item,keepList);
        }
        browser.hide();
        pendingItem=item;pendingTracks=tracks;pendingTime=ms;
        pending=item.getKey();resumeFile=ms>0;
        strength=stereo?savedStrength:0;
        failure="";note="";noteUntil=0;seekPreview=-1;
        calibration=menu=paused=ended=false;
        if(video!=null)video.setPlaybackRate(browser.playbackRate());
        applyConfig();syncAudioSync();syncTheaterNative();sync();
        if(danmakuOverlay!=null){
            danmakuOverlay.setPlaybackRate(item.isLive()?1.0f:browser.playbackRate());
            long startPos=video!=null?video.startAt:Math.max(0L,ms);
            if(item.isLive())danmakuOverlay.openLive(item,browser.api());
            else if(!item.getLocal()&&item.getCid()>0)danmakuOverlay.openVod(item,browser.api(),startPos);
            else if(!item.getLocal())danmakuOverlay.close();
            danmakuOverlay.setPlaying(allowed()&&!paused&&!ended);
        }
        syncDanmakuNative();reveal(5200);
    }
    void ended(){
        danmakuOverlay.setPlaying(false);
        danmakuMode(false);
        if(browser!=null&&video!=null&&!video.isLive&&video.started)browser.reportCloudHistory(video.item,video.time());
        if(video!=null&&!video.isLive&&browser!=null&&browser.autoNext()&&browser.getUi().playNextInTheater()){
            message("自动连播下一集");return;
        }
        if(Library.DEMO.equals(playingKey)){
            ui.post(()->{if(!dead&&Library.DEMO.equals(playingKey)&&pending==null)open(Library.DEMO,false);});
        }else{ended=true;activeVideo(false);if(video!=null)video.active(false);reveal(5000);}
    }
    void playing(){
        if(dead)return;
        if(video!=null)syncAudioSync();
        reveal(5200);
        if(Flags.TEST&&muted&&video!=null&&testStream!=video.stream){
            testStream=video.stream;
            String plan=getIntent().getStringExtra("testPlan");
            final int stream=video.stream;
            if("demo".equals(plan)&&Library.DEMO.equals(playingKey)&&stream==1){
                testPoint(stream,600,898,521,0);
                testStep(stream,1030,0);
                testStep(stream,1340,MENU);
                testPoint(stream,1600,1200,160,0);
                testStep(stream,1860,0);
                testPoint(stream,2120,1200,160,1);
                testPoint(stream,2370,1340,303,0);
                testPoint(stream,2580,1340,303,1);
                testPoint(stream,2780,1410,371,0);
                testStep(stream,3000,0);
                testPoint(stream,3280,1290,567,1);
                testPoint(stream,3500,-1,-1,0);
                testStep(stream,3890,OK);
                testStep(stream,4300,QUALITY);
                testStep(stream,4690,QUALITY);
                testStep(stream,5080,QUALITY);
                testStep(stream,5470,FLAT);
                testStep(stream,5860,FLAT);
                testStep(stream,6240,OK);
                testPoint(stream,6600,460,384,1);
                testPoint(stream,6800,768,385,2);
                testPoint(stream,7000,768,384,0);
                testPoint(stream,7330,856,506,1);
                testPoint(stream,7540,-1,-1,0);
            }else if("display".equals(plan)&&Library.DEMO.equals(playingKey)&&stream==1){
                testPoint(stream,500,1374,508,1);
                testPoint(stream,840,1275,175,1);
                testPoint(stream,1250,1220,293,1);
                testPoint(stream,1530,1220,377,1);
                testPoint(stream,1800,603,293,1);
                testPoint(stream,2050,930,293,2);
                testPoint(stream,2240,930,293,0);
                testPoint(stream,2470,732,377,1);
                testPoint(stream,2680,822,377,0);
                testStep(stream,2900,0);
                testPoint(stream,3390,1312,560,1);
                testPoint(stream,3620,-1,-1,0);
                testStep(stream,3850,MENU);
                testPoint(stream,4160,1211,216,1);
                testPoint(stream,4480,460,175,1);
                testPoint(stream,4860,1060,559,1);
                testPoint(stream,5240,-1,-1,0);
                testStep(stream,5490,MENU);
                testStep(stream,5820,MENU);
                testPoint(stream,6190,1374,508,1);
                testPoint(stream,6440,-1,-1,0);
                testStep(stream,6620,LEFT);
                testStep(stream,6990,LEFT);
                testStep(stream,7320,DOWN);
                testStep(stream,7600,LEFT);
                testStep(stream,7900,OK);
            }else if("preview".equals(plan)&&Library.DEMO.equals(playingKey)){
                testPoint(stream,720,1370,506,1);
                testPoint(stream,1050,1233,293,0);
                testPoint(stream,1300,1233,293,1);
                testPoint(stream,1560,900,170,0);
            }else if("guide".equals(plan)&&Library.DEMO.equals(playingKey)){
                testPoint(stream,710,1202,510,1);
                testPoint(stream,1060,1322,375,-7);
            }else if("ipd".equals(plan)&&Library.DEMO.equals(playingKey)){
                testPoint(stream,800,1202,510,1);
                testPoint(stream,1140,252,441,0);
                testPoint(stream,1560,252,441,1);
                testPoint(stream,1800,-1,-1,0);
            }else if("movie".equals(plan)){
                testStep(stream,3570,QUALITY);
                testStep(stream,7090,QUALITY);
                testStep(stream,10700,RIGHT);
                testStep(stream,11500,-1);
                testStep(stream,12000,OK);
                testStep(stream,12500,QUALITY);
                testStep(stream,13100,OK);
            }else if("picker".equals(plan)){
                testStep(stream,1400,-2);
                testStep(stream,3700,-3);
            }else if("files".equals(plan)&&library.fileCount()>=2){
                if(stream==1){
                    testStep(stream,1800,MENU);
                    testStep(stream,2150,DOWN);
                    testStep(stream,2600,OK);
                }else if(stream==2){
                    testStep(stream,1700,QUALITY);
                    testStep(stream,2400,MENU);
                    testStep(stream,2700,UP);
                    testStep(stream,3100,OK);
                }
            }
        }
    }
    private void testPoint(int stream,int delay,int x,int y,int phase){
        if(!Flags.TEST)return;
        ui.postDelayed(()->{
            if(!dead&&muted&&video!=null&&video.stream==stream)testAim(x,y,phase);
        },delay);
    }
    private void testStep(int stream,int delay,int code){
        if(!Flags.TEST)return;
        ui.postDelayed(()->{
            if(dead||!muted||video==null||video.stream!=stream||!resumed)return;
            if(code==0){
                if(Flags.TEST&&Library.DEMO.equals(playingKey)&&getIntent().getBooleanExtra("testProof",false)
                        &&getExternalCacheDir()!=null)proof(getExternalCacheDir().getPath());
            }else if(code==-1)video.cycleAudio();
            else if(code==-2){toggleMenu();selected=libraryEntryCount()+1;pickRow();}
            else if(code==-3&&picking)finishActivity(PICK_FILE);
            else command(code);
        },delay);
    }
    void error(String message){
        failure=message;paused=true;
        Log.e(TAG,message);
        if(danmakuOverlay!=null)danmakuOverlay.setPlaying(false);
        if(theaterActive())browser.getUi().setFocusMode(false);
        activeVideo(false);
        if(video!=null)video.active(false);
        reveal(10000);
    }
    void message(String s){
        if(browsing()){browser.getUi().hint(s);return;}
        note=s; noteUntil=SystemClock.uptimeMillis()+3000;reveal(4000);
    }
    void reveal(int ms){
        until=SystemClock.uptimeMillis()+ms;
        hidden=false;
        if(booted&&!dead)repaint();
    }
    void repaint(){
        if(!booted||dead)return;
        if(searchInput!=null)searchInput.sync();
        if(theaterActive()&&!quickSettings){
            browser.beginFrame();
            SceneSnapshot snap=browser.snapshot();
            danmakuOverlay.setViewport(video.aspect,snap.getCoverFit());
            theaterLayout(snap.getMode()==AppMode.THEATER_DUAL,snap.getPlaylistVisible(),snap.getSettingsVisible(),snap.getDockVisible(),snap.getCoverFit());
            if(snap.getPlaylistVisible()){
                playlistPanel(hud.drawPlaylist(this),hud.playlistTargets());
            }
            if(snap.getSettingsVisible()){
                settingsPanel(hud.drawSideSettings(this),hud.sideSettingsTargets());
            }
            if(snap.getMode()==AppMode.FOCUS||!snap.getDockVisible()){
                if(!hidden)panel(null,0,null,0,0f);
                hidden=true;return;
            }
        }else{
            syncTheaterNative();
            if(!menu&&!quickSettings&&ready&&video.started&&video.buffering>=100&&(focused||muted)&&failure.isEmpty()&&!ended&&seekPreview<0&&SystemClock.uptimeMillis()>until){
                if(!hidden)panel(null,0,null,0,0f);
                hidden=true;return;
            }
        }
        // Same near/far displacement as a film at the current strength, projected onto the guide.
        int level=strength==0?savedStrength:strength;
        float shift=(display.width/(float)display.distance)*(2.95f/3.72f)*1536*.5f*
            (level==3?.044f:level==2?.035f:.022f)*baseline(calibration?draftTenths:virtualTenths)/10000f;
        float previewConv=calibration?(draftConvSteps*0.006f*1536f*0.5f):0f;
        panel(hud.draw(this),panelKind(),hud.targets(),shift,previewConv);
        hidden=false;
    }
    private void choose(){
        Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE).setType("video/*")
            .putExtra(Intent.EXTRA_MIME_TYPES,new String[]{"video/*"})
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true)
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        externalRequest=PICK_FILE;picking=true;sync();
        try{startActivityForResult(intent,PICK_FILE);}
        catch(RuntimeException ex){
            picking=false;
            if(browsing())message("系统文件选择器不可用，可从文件管理打开");
            else {menu=false;error("系统文件选择器不可用，可从文件管理打开");}
        }
    }
    private void chooseFolder(){
        Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION|Intent.FLAG_GRANT_PREFIX_URI_PERMISSION);
        externalRequest=PICK_FOLDER;picking=true;sync();
        try{startActivityForResult(intent,PICK_FOLDER);}
        catch(RuntimeException ex){
            picking=false;
            if(browsing())message("系统文件夹选择器不可用");
            else {menu=false;error("系统文件夹选择器不可用");}
        }
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request==PICK_FOLDER){
            picking=false;
            if(result==RESULT_OK&&data!=null&&data.getData()!=null){
                browser.getUi().hint("正在扫描文件夹…");
                final Intent selected=data;
                new Thread(()->{
                    int count=library.scanTree(selected);
                    ui.post(()->{
                        if(dead)return;
                        if(browser.getUi().getPage().getRoute()==Route.LOCAL)browser.getUi().refresh();
                        browser.getUi().hint(count>0?"已加入 "+count+" 个视频（可继续添加多个文件夹）":"文件夹中没有可播放的视频");
                        Toast.makeText(this,"可继续添加多个文件夹，在本地片库按文件夹浏览",Toast.LENGTH_LONG).show();
                        sync();reveal(5000);
                    });
                },"PiliMediaScan").start();
            }else{sync();reveal(5000);}
            return;
        }
        if(request!=PICK_FILE)return;
        picking=false;
        Log.i(TAG,"PICKER returned result="+result);
        if(result==RESULT_OK&&data!=null){
            if(data.getClipData()!=null&&data.getClipData().getItemCount()>1){
                final Intent selected=data;
                new Thread(()->{
                    int count=library.addMultiple(selected);
                    ui.post(()->{
                        if(dead)return;
                        if(browser.getUi().getPage().getRoute()==Route.LOCAL)browser.getUi().refresh();
                        if(browsing())browser.getUi().hint("已添加 "+count+" 个视频");
                        else Toast.makeText(this,"已添加 "+count+" 个媒体文件",Toast.LENGTH_LONG).show();
                        sync();reveal(5000);
                    });
                },"PiliMultiAdd").start();
                return;
            }
            String key=library.add(data);
            if(key!=null){open(key,true);return;}
            if(browsing()){message("无法读取该文件，请重新选择");return;}
            menu=false;error("文件读取失败，按 B 重新选择");return;
        }
        sync();reveal(5000);
    }
    void portalAction(Action action,int value){
        if(dead||(!browsing()&&!theaterActive())||picking)return;
        switch(action){
            case PICK:choose();return;
            case PICK_FOLDER:chooseFolder();return;
            case CLEAR_HISTORY:
                android.content.SharedPreferences.Editor clear=library.prefs.edit();
                for(String key:library.snapshotFiles())clear.remove("time."+key);
                clear.apply();return;
            case KEYBOARD:
                searchInput.show();return;
            case DISPLAY:startScreen();return;
            case DISPLAY_PRESET:
                DisplayPreset preset=Cinema.displayPreset(value);
                if(preset!=null)selectDisplayPreset(preset,true);
                return;
            case IPD:startCalibration();return;
            case IPD_PRESET:
                applyIpdPreset(value,true);
                message(value==0?"已应用护眼柔和预设":value==2?"已应用影院立体预设":"已跟随系统瞳距");
                repaint();return;
            case CONV_BIAS:
                convBiasSteps=Math.max(-3,Math.min(3,value));
                if(!muted)library.prefs.edit().putInt("convBias",convBiasSteps).apply();
                applyConfig();repaint();return;
            case IPD_SYSTEM:
                openIpdSettings();return;
            case QUALITY:if(Cinema.supportsDepth(value))setQuality(value);return;
            case LEVEL:
                strength=Math.min(3,Math.max(0,value));
                if(strength>0){
                    savedStrength=strength;
                    library.prefs.edit().putInt("level",strength).apply();
                }
                applyConfig();syncAudioSync();repaint();return;
            case SPACE_DEPTH:
                spaceDepth=Math.max(75,Math.min(135,value));
                if(strength==0)strength=savedStrength;
                if(!muted)library.prefs.edit().putInt("spaceDepth",spaceDepth).apply();
                applyConfig();syncAudioSync();repaint();return;
            case INTERPOLATE:
                chooseInterpolation(!interpolationEnabled?1:ecoMotion?0:2);
                repaint();return;
            case EDGE_MODE:
            case FADE_STRENGTH:
                syncEdgeNative();repaint();return;
            case STEREO_FORMAT:
                if(video!=null){
                    video.setStereoOverride(value);
                    if(value==Playback.STEREO_2D){strength=0;applyConfig();}
                    else if(value==Playback.STEREO_AUTO&&strength==0){strength=savedStrength;applyConfig();}
                }
                syncAudioSync();repaint();return;
            case AUDIO_OFFSET:
                syncAudioSync();repaint();return;
            case PLAYBACK_RATE:
                if(video!=null)video.setPlaybackRate(value/100f);
                if(danmakuOverlay!=null)danmakuOverlay.setPlaybackRate(value/100f);
                repaint();return;
            case PASSTHROUGH:
                syncPassthroughNative();
                browser.getUi().hint(value!=0?"通透模式已开启":"沉浸星空已开启");
                repaint();return;
            case CURVED_SCREEN:
                curvedScreen=value!=0;
                library.prefs.edit().putBoolean("curvedScreen",curvedScreen).apply();
                applyImmersiveConfig();
                message(curvedScreen?"曲面巨幕":"平面银幕");
                repaint();return;
            case HEAD_PARALLAX:
                headParallax=value!=0;
                library.prefs.edit().putBoolean("headParallax",headParallax).apply();
                applyImmersiveConfig();
                message(headParallax?"空间微视差：开":"空间微视差：关");
                repaint();return;
            case DECOUPLED_DEPTH:
                decoupledDepth=value!=0;
                library.prefs.edit().putBoolean("decoupledDepth",decoupledDepth).apply();
                applyImmersiveConfig();
                message(decoupledDepth?"异步估深，高帧视频隔帧提交":"异步估深，逐帧提交");
                repaint();return;
            case LDI_MODE:
                ldiMode=value!=0?1:0;
                if(!muted)library.prefs.edit().putInt("ldiMode",ldiMode).apply();
                applyLdiMode();
                syncAudioSync();
                message(ldiMode!=0?"双层轮廓 LDI：开（灰度）":"双层轮廓 LDI：关");
                repaint();return;
            case CONTENT_PRESET:
                contentPreset=value!=0?1:0;
                if(!muted)library.prefs.edit().putInt("contentPreset",contentPreset).apply();
                applyContentPreset();
                message(contentPreset!=0?"动漫优化：开":"动漫优化：关");
                repaint();return;
            case HUD_MASK:
                hudMaskEnabled=value!=0;
                if(!muted)library.prefs.edit().putBoolean("hudMask",hudMaskEnabled).apply();
                applyHudMask();
                message(hudMaskEnabled?"HUD 隔离：开":"HUD 隔离：关");
                repaint();return;
            case AUTO_NEXT:
                repaint();return;
            case DANMAKU_CONFIG:
                syncDanmakuNative();repaint();return;
            case TOGGLE_DUAL:
                if(value==0&&!menu){menu=true;browser.open();sync();}
                syncTheaterNative();repaint();return;
            case TOGGLE_PLAYLIST:
            case TOGGLE_DOCK:
            case FOCUS_MODE:
            case TOGGLE_SETTINGS:
                syncTheaterNative();repaint();return;
            case RESCAN_FOLDERS:
                new Thread(()->{
                    final int found=library.rescanAllFolders();
                    ui.post(()->{
                        if(dead)return;
                        if(browser.getUi().getPage().getRoute()==Route.LOCAL){
                            browser.getUi().refresh();
                            browser.getUi().hint("已重新扫描全部文件夹，发现 "+found+" 个视频");
                        }
                        repaint();
                    });
                },"PiliFolderRescan").start();
                return;
            case REMOVE_FOLDER:
                final java.util.List<Library.FolderInfo> folderSnap=library.snapshotFolders();
                if(value>=0&&value<folderSnap.size()){
                    final String folderId=folderSnap.get(value).id;
                    if(!folderId.isEmpty()&&!folderId.equals("ungrouped")){
                        new Thread(()->{
                            library.removeFolder(folderId);
                            ui.post(()->{
                                if(dead)return;
                                if(browser.getUi().getPage().getRoute()==Route.LOCAL){
                                    browser.getUi().refresh();
                                    browser.getUi().hint("已移除文件夹");
                                }
                                repaint();
                            });
                        },"PiliFolderRemove").start();
                    }
                }
                return;
            case CENTER:recenter();message("银幕已居中");return;
            case RESUME:
                // The browse window can be left while VLC is still opening a
                // file. Always dismiss the browse layer in that state too.
                boolean wasTheater=browser.theaterActive();
                if(wasTheater)browser.getUi().closeTheater();
                browser.hide();
                quickSettings=false;
                menu=false;
                if(video!=null&&video.started)failure="";
                if(wasTheater&&video!=null&&video.item!=null){
                    browser.getUi().ensureTheater(video.item,null);
                }
                syncTheaterNative();
                sync();
                reveal(4500);
                return;
            case AUDIO:if(video!=null)video.cycleAudio();return;
            case RESTART:if(playingKey!=null)open(playingKey,false);return;
            case EXIT:finish();return;
        }
    }
    private void toggleMenu(){
        if(beforeScreen!=null){endScreen(false);return;}
        if(calibration){endCalibration(false);return;}
        if(quickSettings){playFocus=0;quickSettings=false;reveal(4500);return;}
        cancelStickSeek();
        seekPreview=-1;
        if(browsing()){browser.getUi().back();return;}
        if(theaterActive()){
            if(browser.snapshot().getMode()==AppMode.FOCUS){
                browser.getUi().setFocusMode(false);
                syncTheaterNative();
                reveal(6500);
                return;
            }
            exitTheater(null);
            return;
        }
        playFocus=0;
        if(!muted&&!menu){
            if(video!=null)video.save();
            activeVideo(false);
            theaterLayout(false,false,false,false,false);
            menu=true;
            browser.open();
            sync();
            repaint();
            reveal(4800);
            return;
        }
        menu=!menu;
        if(menu){
            rows.clear();
            for(String key:library.snapshotFiles())rows.add(library.title(key));
            rows.add("1080P 测试片");rows.add("打开其他视频");rows.add("瞳距与标定");rows.add("银幕设置");rows.add("切换音轨");
            rows.add(strength==0?"恢复 3D":"对比 2D 原画");rows.add("从头播放");rows.add("退出播放器");
            selected=Library.DEMO.equals(playingKey)?libraryEntryCount():Math.max(0,libraryEntryIndex(playingKey));
        }
        sync();reveal(4800);
    }
    private void pickRow(){
        int n=libraryEntryCount();
        if(selected<0||selected>=rows.size())return;
        if(selected<n){open(libraryEntry(selected),true);return;}
        switch(selected-n){
            case 0:open(Library.DEMO,false);return;
            case 1:choose();return;
            case 2:startCalibration();return;
            case 3:startScreen();return;
            case 4:toggleMenu();if(video!=null)video.cycleAudio();return;
            case 5:toggleMenu();command(FLAT);return;
            case 6:open(playingKey==null?library.last():playingKey,false);return;
            case 7:finish();return;
            default:break;
        }
    }
    private int libraryEntryCount(){return library.fileCount();}
    private String libraryEntry(int index){
        String file=library.fileAt(index);
        return file!=null?file:Library.DEMO;
    }
    private int libraryEntryIndex(String key){
        return Math.max(0,library.indexOfFile(key));
    }
    void command(int key){
        if(key==MENU && searchInput!=null && searchInput.hide())return;
        if(key==CONFIRM && searchInput!=null && searchInput.shown()){searchInput.submit();return;}
        if(picking){
            if(key==MENU){picking=false;finishActivity(externalRequest);reveal(4000);}
            return;
        }
        long now=SystemClock.uptimeMillis();
        if(previousCommand==key&&now-previousInput<130)return;
        previousInput=now;previousCommand=key;
        Log.i(TAG,"KEY "+key+" menu="+menu+" selected="+selected);
        if(key==APP_MENU){
            if(beforeScreen!=null||calibration){toggleMenu();return;}
            if(browsing()){
                if(browser.getUi().getPage().getRoute()==Route.SETTINGS)browser.getUi().back();
                else browser.settings();
            }else if(theaterActive()){
                browser.getUi().toggleSettings(null);syncTheaterNative();reveal(6500);
            }else if(!menu&&ready){
                playFocus=0;quickSettings=!quickSettings;reveal(6000);
            }
            return;
        }
        if(key==CONFIRM){
            if(!menu&&ready){
                if(hidden){playFocus=0;reveal(6000);return;}
                int action=theaterActive()
                    ?Cinema.navigate(browser.snapshot().getSettingsVisible(),playFocus,0,strength,true,video.localDecoderAvailable())
                    :Cinema.navigate(quickSettings,playFocus,0,strength);
                onPointer(panelKind(),action,0,0);
                return;
            }
            key=OK;
        }
        if(key==MENU){toggleMenu();return;}
        if(key==CENTER){recenter();message("银幕已居中");return;}
        if(browsing()){
            if(browser.getUi().getPage().getRoute()==Route.SETTINGS){
                if(key==QUALITY){setQuality(Cinema.nextDepth(mode));return;}
                if(key==FLAT){portalAction(Action.LEVEL,strength==0?savedStrength:0);return;}
            }
            browser.getUi().key(key);return;
        }
        if(key==TOOLBAR){
            if(menu)return;
            if(theaterActive()){
                if(browser.snapshot().getMode()==AppMode.FOCUS){
                    browser.getUi().setFocusMode(false);
                    syncTheaterNative();
                    reveal(6500);
                }else{
                    browser.getUi().toggleDock(null);
                    syncTheaterNative();
                    reveal(6500);
                }
                return;
            }
            if(hidden)reveal(6500);
            else hidePlayback();
            return;
        }
        if(beforeScreen!=null){screenKey(key);return;}
        if(calibration){
            if(key==OK)calAction(CAL_ACTIONS[calIndex]);
            else if(key==LEFT||key==RIGHT)calAction(key==LEFT?LESS:MORE);
            else if(key==UP||key==DOWN){
                calIndex=Math.floorMod(calIndex+(key==UP?-1:1),CAL_ACTIONS.length);repaint();
            }
            return;
        }
        if(menu&&key==OK){pickRow();return;}
        if(menu&&key>=LEFT&&key<=DOWN){
            int nf=libraryEntryCount()+2;
            if(key==LEFT)selected=selected>=nf?Math.min(nf-1,firstRow()+selected-nf):Math.max(0,selected-5);
            else if(key==RIGHT)selected=nf;
            else selected=Math.floorMod(selected+(key==UP?-1:1),rows.size());
            repaint();return;
        }
        if(key==QUALITY){
            setQuality(Cinema.nextDepth(mode));
        }else if(key==FLAT){
            strength=strength==0?savedStrength:0;applyConfig();syncAudioSync();
            message(strength==0?"2D 原画":"实时 3D 已开启");
        }else if(key>=LEFT&&key<=DOWN){
            boolean settingsOpen=quickSettings||(theaterActive()&&browser.snapshot().getSettingsVisible());
            if(!settingsOpen&&(key==LEFT||key==RIGHT)&&video!=null&&(video.started||ended)){
                stickSeek(key==RIGHT?10000L:-5000L);
                return;
            }
            if(theaterActive())playFocus=Cinema.navigate(browser.snapshot().getSettingsVisible(),hidden?0:playFocus,key,strength,true,video.localDecoderAvailable());
            else playFocus=Cinema.navigate(quickSettings,hidden?0:playFocus,key,strength);
            reveal(6500);
        }else if(key==OK){
            if(!failure.isEmpty()){toggleMenu();return;}
            if(ended){open(playingKey,false);return;}
            // Resume at the visible selection even inside the stick repeat window.
            if(paused&&stickSeekActive)commitSeek();
            paused=!paused;sync();reveal(3500);
        }
        if(menu&&(key==FLAT||key==QUALITY)){
            rows.set(libraryEntryCount()+5,strength==0?"恢复 3D":"对比 2D 原画");
            repaint();
        }
    }
    // Keyboard and media remotes use exactly the same commands as OpenXR controllers.
    @Override public boolean dispatchKeyEvent(KeyEvent event){
        if(searchInput!=null && searchInput.isEditing()){
            int code=event.getKeyCode();
            if(code==KeyEvent.KEYCODE_ENTER)return super.dispatchKeyEvent(event);
            if(code==KeyEvent.KEYCODE_BACK||code==KeyEvent.KEYCODE_ESCAPE||code==KeyEvent.KEYCODE_BUTTON_B||code==KeyEvent.KEYCODE_BUTTON_Y){
                if(event.getAction()==KeyEvent.ACTION_UP)searchInput.hide();
                return true;
            }
            if(code==KeyEvent.KEYCODE_BUTTON_A||code==KeyEvent.KEYCODE_BUTTON_X){
                if(event.getAction()==KeyEvent.ACTION_UP)searchInput.submit();
                return true;
            }
            return super.dispatchKeyEvent(event);
        }
        if(browsing()&&!picking&&event.getDevice()!=null&&event.getDevice().getKeyboardType()==android.view.InputDevice.KEYBOARD_TYPE_ALPHABETIC){
            int code=event.getKeyCode(),ch=event.getUnicodeChar();
            String text=code==KeyEvent.KEYCODE_DEL?"\b":code==KeyEvent.KEYCODE_ENTER?"\n":
                ch>=32&&Character.isValidCodePoint(ch)?new String(Character.toChars(ch)):null;
            if(text!=null&&browser.getUi().getPage().getRoute()==Route.SEARCH){
                if(event.getAction()==KeyEvent.ACTION_DOWN)browser.input(text);
                return true;
            }
        }
        int key;
        switch(event.getKeyCode()){
            case KeyEvent.KEYCODE_A:case KeyEvent.KEYCODE_BUTTON_A:
            case KeyEvent.KEYCODE_X:case KeyEvent.KEYCODE_BUTTON_X:key=CONFIRM;break;
            case KeyEvent.KEYCODE_B:case KeyEvent.KEYCODE_BUTTON_B:
            case KeyEvent.KEYCODE_Y:case KeyEvent.KEYCODE_BUTTON_Y:key=MENU;break;
            case KeyEvent.KEYCODE_MENU:key=APP_MENU;break;
            case KeyEvent.KEYCODE_DPAD_LEFT:key=LEFT;break;
            case KeyEvent.KEYCODE_DPAD_RIGHT:key=RIGHT;break;
            case KeyEvent.KEYCODE_DPAD_UP:key=UP;break;
            case KeyEvent.KEYCODE_DPAD_DOWN:key=DOWN;break;
            case KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE:case KeyEvent.KEYCODE_SPACE:
            case KeyEvent.KEYCODE_ENTER:case KeyEvent.KEYCODE_DPAD_CENTER:key=OK;break;
            default:return super.dispatchKeyEvent(event);
        }
        if(event.getAction()==KeyEvent.ACTION_DOWN&&event.getRepeatCount()==0)command(key);
        return true;
    }
    @Override public void onBackPressed(){
        if(searchInput!=null && searchInput.hide())return;
        if(picking){picking=false;finishActivity(externalRequest);reveal(4000);}
        else toggleMenu();
    }
}
