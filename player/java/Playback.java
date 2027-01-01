package dev.pilivr.zipplayer;

import android.content.res.AssetFileDescriptor;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import android.view.Surface;
import org.videolan.libvlc.LibVLC;
import org.videolan.libvlc.Media;
import org.videolan.libvlc.MediaPlayer;
import org.videolan.libvlc.interfaces.IMedia;
import org.videolan.libvlc.interfaces.IVLCVout;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Locale;

// Only the UI thread calls into the player. The GL worker owns SurfaceTexture.updateTexImage.
final class Playback implements Av1Video.Listener {
    final MainActivity app;
    final LibVLC engine;
    Surface surface;
    final Library library;
    MediaPlayer player;
    private Av1Video av1;
    private boolean av1Ready;
    AssetFileDescriptor fd;
    String key=null;
    Video item;
    Tracks network;
    private Tracks audioFallback;
    int buffering=100;
    boolean started=false,ended=false,muted=false,wantPlay=false,silent=true;
    private boolean preserveProgress=false;
    boolean isLive=false;
    float playbackRate=1.0f;
    int width=1920,height=1080;
    int rawWidth=1920,rawHeight=1080,lastSarNum=0,lastSarDen=0;
    float aspect=16f/9;
    static final int STEREO_AUTO=0,STEREO_2D=1,STEREO_FULL_SBS=2,STEREO_HALF_SBS=3,STEREO_OU=4;
    boolean fullSbs=false;
    int stereoOverride=STEREO_AUTO;
    private boolean detectedFullSbs=false;
    long basePipelineDelayUs=65000L;
    long lookaheadDelayUs=0L;
    int userAudioOffsetMs=0;
    private long appliedAudioDelayUs=Long.MIN_VALUE;
    private long appliedSpuDelayUs=Long.MIN_VALUE;
    int stream=0;
    // Decoder instances change on a retry. The visible film only changes
    // when the viewer leaves the movie or opens another item.
    private int presentation;
    long startAt=0,lastGoodTimeMs=0L;
    private long priorDashDurationMs;
    private final PlaybackTiming.DashSeek dashSeek=new PlaybackTiming.DashSeek();
    private final PlaybackTiming.DashStall dashStall=new PlaybackTiming.DashStall();
    private final PlaybackTiming.VideoOutput videoOutput=new PlaybackTiming.VideoOutput();
    private final PlaybackTiming.LocalStartup startup=new PlaybackTiming.LocalStartup();
    private final long[] counts=new long[7], baseline=new long[7];
    private long sampleAt=-1, initialFrames;
    private int sampleLevel, samplePreview, sampleMotion;
    private float trackFps;
    private boolean software, retryPending;
    String cadence="";
    int audio=0;
    Playback(MainActivity app,Library library) {
        this.app=app;this.library=library;
        ArrayList<String> options=new ArrayList<>();
        Collections.addAll(options,"--no-video-title-show","--no-osd","--no-sub-autodetect-file",
                "--quiet","--http-user-agent="+Web.USER_AGENT,"--http-referrer="+Web.REFERRER,
                "--network-caching=750",
                "--file-caching=350","--aout=android_audiotrack","--vout=android-opaque,android-display,any",
                "--android-display-chroma=RV32");
        engine=new LibVLC(app,options);
        Log.i(MainActivity.TAG,"LibVLC "+LibVLC.version());
    }
    void open(String newKey,boolean resume,Video content,Tracks tracks,long offsetMs) {
        boolean keepSoftware=software&&tracks==null&&newKey.equals(key)&&player!=null&&!ended;
        open(newKey,resume,content,tracks,offsetMs,keepSoftware);
    }
    boolean hasMedia(){return player!=null||av1!=null;}
    boolean hasPausedSeek(){return dashSeek.pending();}
    private boolean dashVod(){return network!=null&&!isLive&&network.isDash();}
    boolean localDecoderAvailable(){return hasMedia()&&network==null&&!Library.DEMO.equals(key)&&!ended;}
    boolean softwareDecoder(){return software;}
    void switchDecoder(){
        if(!localDecoderAvailable()||retryPending)return;
        long position=started?time():0;
        long at=position>0?position:Math.max(lastGoodTimeMs,startAt);
        boolean next=!software;
        if(!app.failure.isEmpty()){app.failure="";app.paused=false;}
        open(key,false,item,null,at,next);
        app.sync();
        if(hasMedia())app.message(next?"已切换至软件解码":"已恢复自动解码");
    }
    private void open(String newKey,boolean resume,Video content,Tracks tracks,long offsetMs,boolean useSoftware) {
        boolean retry=offsetMs>=0&&newKey.equals(key);
        // Keep the progress bar scale while the replacement input discovers its length.
        long previousDuration=retry&&content==item&&dashVod()?duration():0L;
        basePipelineDelayUs=65000L;
        lookaheadDelayUs=0L;
        appliedAudioDelayUs=Long.MIN_VALUE;
        appliedSpuDelayUs=Long.MIN_VALUE;
        // Consecutive seeks can replace the input again before its Playing
        // event. The last visible pair still belongs to this same movie.
        close(retry&&content==item&&!isLive&&presentation!=0);
        priorDashDurationMs=previousDuration;
        // Replaying the same local clip for a timing comparison must not
        // overwrite the viewer's bookmark. Consume this opt-in on one open,
        // retaining it only for a decoder retry of that same item.
        preserveProgress=tracks==null&&((retry&&preserveProgress)||
                (newKey.equals(app.getIntent().getDataString())&&
                 app.getIntent().getBooleanExtra("preserveProgress",false)));
        app.getIntent().removeExtra("preserveProgress");
        software=useSoftware;
        retryPending=false;
        sampleAt=-1;cadence="";trackFps=0;
        key=newKey;
        item=content;network=tracks;buffering=network==null?100:0;
        isLive=(item!=null&&item.isLive())||(tracks!=null&&tracks.isLive());
        audioFallback=dashVod()?network.fallbackAudio():null;
        stream++;
        if(presentation==0)presentation=stream;
        startAt=offsetMs>=0?offsetMs:resume&&!Library.DEMO.equals(key)&&!muted?library.prefs.getLong("time."+key,0):0;
        if(Flags.TEST&&muted&&!Library.DEMO.equals(key)&&("movie".equals(app.getIntent().getStringExtra("testPlan"))
                ||"sustain".equals(app.getIntent().getStringExtra("testPlan"))))
            startAt=300000;
        ended=started=false;
        width=1920;height=1080;aspect=16f/9;
        rawWidth=1920;rawHeight=1080;lastSarNum=0;lastSarDen=0;
        lastGoodTimeMs=dashVod()?startAt:0L;
        fullSbs=app.getIntent().getBooleanExtra("fullSbs",false)||
                app.getIntent().getBooleanExtra("sbs",false)||looksLikeFullSbs(newKey,tracks)||
                looksLikeFullSbsName(library.title(newKey));
        if(network!=null&&network.getWidth()>0&&network.getHeight()>0){
            width=network.getWidth();height=network.getHeight();
            rawWidth=width;rawHeight=height;aspect=(float)width/height;
            fullSbs=fullSbs||looksLikeFullSbs(width,height);
        }
        detectedFullSbs=fullSbs;
        if(stereoOverride!=STEREO_AUTO)fullSbs=stereoOverride==STEREO_FULL_SBS;
        basePipelineDelayUs=65000L;
        if(fullSbs)aspect*=.5f;
        try{
            surface=app.createVideoSurface(stream);
        }catch(RuntimeException e){
            Log.e(MainActivity.TAG,"Video surface failed "+e.getClass().getSimpleName());
            close();app.error("无法创建视频画面，请重新打开影片");
            return;
        }
        app.movie(stream,aspect,presentation);
        app.streamLive(isLive);
        app.sourceSize(stream,width,height);
        app.stereoVideo(fullSbs);
        app.stereoMode(resolvedStereoMode());
        // VLC needs its video output for embedded SPU. Leave that mode, explicit
        // software decoding and all network sources on the original path.
        if(network==null&&!software&&app.captionMode!=2&&(!Library.DEMO.equals(key)||Flags.TEST)){
            resetStartup();
            // MediaCodec chooses the Surface queue policy at configure time.
            // Let a viewer turn on either motion profile during 3D playback.
            // Actual lookahead remains zero until the renderer stages depth.
            av1=new Av1Video(()->library.open(newKey),app.ui,surface,stream,startAt,this,
                    app.interpolationAvailable&&app.strength>0&&resolvedStereoMode()==0);
            av1.start();
        }else openPlayer();
    }
    private void resetStartup(){
        app.frameCounters(counts);
        initialFrames=counts[1];
        startup.reset(initialFrames);
    }
    @Override public void prepared(Av1Video video){
        if(app.dead||av1!=video||retryPending)return;
        av1Ready=true;
        trackFps=video.fps;
        app.trackRate(stream,trackFps,video.orderedSurface,playbackRate);
        if(stereoOverride==STEREO_AUTO&&looksLikeFullSbs(video.width,video.height)){
            fullSbs=detectedFullSbs=true;
            app.stereoVideo(true);
            app.stereoMode(resolvedStereoMode());
        }
        size(video.width,video.height,video.sarNum,video.sarDen);
        Log.i(MainActivity.TAG,"TRACK stream="+stream+" video=av01 size="+width+"x"+height+
                " fps="+trackFps+" length="+video.lengthMs+" decoder="+video.name);
        if(video.hasAudio)openPlayer();
        else{
            resetStartup();
            playing();
        }
    }
    @Override public void fallback(Av1Video video){
        if(app.dead||av1!=video||retryPending||ended)return;
        if(av1Ready){recoverLocal(true);return;}
        av1=null;
        if(video.matched){
            software=true;
            app.message("AV1 硬解不可用，已切换至软件解码");
        }
        openPlayer();
    }
    @Override public void completed(Av1Video video){
        if(!app.dead&&av1==video)finishPlayback();
    }
    private void playing(){
        if(!started){
            started=true;
            if(!muted&&!preserveProgress){
                if(network==null)library.prefs.edit().putString("last",key).apply();
                app.browser.record(item,startAt,duration(),false);
            }
        }
        active(app.allowed());
        Log.i(MainActivity.TAG,"PLAYING stream="+stream+" ms="+time()+" audio="+
                (player==null?-1:player.getAudioTrack())+" allowed="+app.allowed());
        app.playing();
    }
    private void finishPlayback(){
        if(retryPending||ended)return;
        ended=true;
        if(av1!=null)av1.play(false,playbackRate);
        if(!muted&&!preserveProgress){
            if(network==null)library.prefs.edit().putLong("time."+key,0).apply();
            app.browser.record(item,0,duration(),true);
        }
        app.ended();
    }
    private void openPlayer(){
        int seq=stream;
        Media film=null;
        try {
            if(network==null){
                fd=library.open(key);
                if(fd==null)throw new IOException("file is unavailable");
                film=fd.getStartOffset()>0?new Media(engine,fd):new Media(engine,fd.getFileDescriptor());
                film.addOption(":file-caching=350");
            }else{
                film=new Media(engine,Uri.parse(network.getVideo()));
                film.addOption(":http-referrer="+Web.REFERRER);
                film.addOption(":http-user-agent="+Web.USER_AGENT);
                if(isLive){
                    film.addOption(":network-caching=500");
                    film.addOption(":live-caching=500");
                }else{
                    film.addOption(":network-caching=750");
                    // The default MP4 demuxer can resume at the start of the
                    // fragment. Prefer accurate preroll only for DASH VOD.
                    if(dashVod())film.addOption(":demux=avformat,any");
                }
                if(!network.getAudio().isEmpty()){
                    film.addSlave(new IMedia.Slave(IMedia.Slave.Type.Audio,4,network.getAudio()));
                }
                Log.i(MainActivity.TAG,"DASH stream="+stream+" qn="+network.getQuality()+" codec="+network.getCodec()+
                    " tracks="+(network.getAudio().isEmpty()?1:2));
            }
            if(!isLive&&startAt>0&&(startAt>1000||av1Ready||dashVod()))
                film.addOption(":start-time="+(startAt/1000.0));
            film.addOption(":no-sub-autodetect-file");
            // Keep SPU off the movie surface even when an embedded track is requested.
            boolean separate=app.captionMode==2 && app.subtitleSurface!=null;
            film.addOption(!separate?":no-spu":":sub-track=0");
            // Prefer direct MediaCodec surfaces for video. Decode the AC-3 track to PCM for the headset.
            if(av1Ready){
                film.addOption(":no-video");
            }else if(software){
                film.setHWDecoderEnabled(false,false);
                film.addOption(":vout=android-display,any");
            }else film.addOption(":codec=mediacodec_ndk,avcodec,all");
            MediaPlayer p=player=new MediaPlayer(engine);
            p.setAudioOutputDevice("stereo");
            if(!av1Ready){
                IVLCVout out=p.getVLCVout();
                out.setVideoSurface(surface,null);
                if(separate)out.setSubtitlesSurface(app.subtitleSurface,null);
                int[] sdim=fitSurfaceDims(width,height);
                app.updateSurfaceSize(sdim[0],sdim[1]);
                out.setWindowSize(sdim[0],sdim[1]);
                out.attachViews((vout,w,h,vw,vh,sn,sd)->{
                    if(player!=p||seq!=stream)return;
                    size(vw>0?vw:w,vh>0?vh:h,sn,sd);
                });
            }
            p.setEventListener(event->{
                if(player!=p||seq!=stream)return;
                switch(event.type){
                    case MediaPlayer.Event.TimeChanged:
                        if(av1Ready)av1.audioTime(event.getTimeChanged());
                        if(!isLive&&network!=null){
                            long ms=reportedPosition(event.getTimeChanged());
                            if(ms>0)lastGoodTimeMs=ms;
                            app.onVideoPosition(ms);
                        }
                        break;
                    case MediaPlayer.Event.Buffering:
                        if(network!=null){
                            int prev=buffering;
                            buffering=Math.max(0,Math.min(100,Math.round(event.getBuffering())));
                            if(prev==100&&buffering<100&&!app.menu)app.reveal(3500);
                        }
                        break;
                    case MediaPlayer.Event.Playing:
                        p.setRate(isLive?1.0f:playbackRate);
                        applyMediaDelays(p,true);
                        playing();
                        break;
                    case MediaPlayer.Event.Paused:
                        Log.i(MainActivity.TAG,"PAUSED stream="+stream+" ms="+p.getTime());
                        app.repaint();break;
                    case MediaPlayer.Event.EndReached:
                        if(dashVod())dashEnd(p);
                        else finishPlayback();
                        break;
                    case MediaPlayer.Event.EncounteredError:
                        if(retryPending||ended)break;
                        if(network==null){
                            recoverLocal(true);
                            break;
                        }
                        Tracks alt=network.fallback();
                        if(!app.dead&&alt!=null){
                            app.ui.post(()->{
                                if(app.dead||seq!=stream||p!=player)return;
                                long current=started?time():startAt;
                                long at=isLive?0L:(current>0?current:lastGoodTimeMs);
                                open(key,false,item,alt,at);
                            });
                        }else app.error("网络播放失败，按 B 返回后重试");
                        break;
                    case MediaPlayer.Event.Vout:
                        if(!av1Ready&&event.getVoutCount()>0)metadata();
                        break;
                }
            });
            p.setMedia(film);film.release();film=null;
            silent=muted||!app.allowed();
            if(silent)p.setVolume(0);
            wantPlay=true;
            p.setRate(isLive?1.0f:playbackRate);
            resetStartup();
            Log.i(MainActivity.TAG,"OPEN stream="+stream+" slot="+library.indexOfFile(key)+" resume="+startAt+" live="+isLive+" software="+software);
            p.play();
        }catch(SecurityException denied){
            if(film!=null)film.release();
            Log.e(MainActivity.TAG,"Local access denied stream="+stream);
            close();app.error(network==null?"读取权限已失效，请从系统文件选择器重新打开":"网络播放权限受限");
        }catch(Exception ex) {
            if(film!=null)film.release();
            Log.e(MainActivity.TAG,"Open failed "+ex.getClass().getSimpleName());
            close();app.error("无法读取影片，按 B 重新选取");
        }
    }
    private void dashEnd(MediaPlayer source){
        if(retryPending||ended||app.dead||source!=player)return;
        app.frameCounters(counts);
        long at=time(),length=duration();
        boolean rendered=counts[1]>initialFrames;
        int action=dashStall.end(at,length,rendered);
        if(action==PlaybackTiming.DashStall.WAIT)return;
        // Both retry and auto-next may release the current player. Leave
        // its VLC callback before either can replace the video surface.
        retryPending=true;
        app.ui.post(()->{
            if(app.dead||source!=player)return;
            retryPending=false;
            if(action==PlaybackTiming.DashStall.COMPLETE){
                finishPlayback();
                return;
            }
            boolean retry=action==PlaybackTiming.DashStall.RETRY;
            Log.i(MainActivity.TAG,"DASH early end stream="+stream+" ms="+at+
                    " length="+length+" rendered="+rendered+" retry="+retry);
            if(retry){
                Tracks backup=network.fallback();
                reopenDash(backup!=null?backup:network,at);
            }else app.error("视频加载中断，按 B 返回后重试");
        });
    }
    private void recoverLocal(boolean decoderError){
        if(network!=null||retryPending||ended||!hasMedia()||app.dead)return;
        app.frameCounters(counts);
        Log.i(MainActivity.TAG,"LOCAL stream="+stream+" software="+software+" decoderError="+decoderError+
                " started="+started+" latched="+(counts[1]-initialFrames));
        if(software||(av1==null&&Library.DEMO.equals(key))){
            app.error(decoderError?"本地解码失败，请检查文件或编码格式":"未收到连续视频帧，请换片或重新打开");
            return;
        }
        // Reopen the descriptor and rebuild the VLC output once. Do not destroy the
        // player inside its own event callback, or reopen a movie after a user switch.
        final int seq=stream;
        final MediaPlayer failed=player;
        final long current=time();
        final long at=counts[1]-initialFrames>=2?(current>0?current:lastGoodTimeMs):startAt;
        retryPending=true;
        app.ui.post(()->{
            if(app.dead||player!=failed||stream!=seq||ended)return;
            open(key,false,item,null,at,true);
            if(player!=null)app.message("正在使用软件解码重试");
        });
    }
    void pollFrames(long now){
        if(!hasMedia()||ended||retryPending)return;
        app.frameCounters(counts);
        boolean running=app.allowed();
        long target=dashSeek.checkTarget(now,running,buffering);
        if(target>=0&&player!=null&&player.getTime()==target){
            Log.i(MainActivity.TAG,"DASH seek stalled stream="+stream+" target="+target);
            reopenDash(network.retrySeek(),target);
            return;
        }
        if(av1Ready&&av1!=null&&av1.orderedSurface)av1.setMotionLeadUs(running?(int)counts[4]:0);
        if(network==null&&startup.timedOut(now,counts[1],running,started)){
            recoverLocal(false);
            return;
        }
        if(dashVod()&&player!=null){
            int action=dashStall.observe(now,running&&wantPlay&&!dashSeek.pending(),started,
                    counts[1],player.getTime(),buffering);
            if(action==PlaybackTiming.DashStall.RETRY){
                long at=time();
                Tracks other=network.fallback();
                Log.i(MainActivity.TAG,"DASH no progress stream="+stream+" ms="+at+" alternate="+(other!=null));
                reopenDash(other!=null?other:network,at);
                return;
            }
            if(action==PlaybackTiming.DashStall.FAILED){
                app.error("视频加载超时，按 B 返回后重试");
                return;
            }
        }
        if(dashVod()&&videoOutput.needsSample(now,counts[1],running&&started&&wantPlay&&buffering==100)){
            IMedia.Stats s=mediaStats();
            if(s!=null&&videoOutput.stalled(now,s.displayedPictures)){
                // VLC is outputting pictures but the GL consumer has stopped.
                // Replace the queue once, keeping both the current time and CDN.
                long at=time();
                Log.i(MainActivity.TAG,"DASH video output stalled stream="+stream+" ms="+at);
                reopenDash(network,at);
                return;
            }
        }
        if(!started||!running){sampleAt=-1;cadence="";return;}
        // A failed external audio input can leave VLC playing video without
        // an error event. Wait for decoded frames, then try only the audio CDN.
        if(audioFallback!=null&&buffering==100&&counts[1]-initialFrames>=12){
            Tracks backup=audioFallback;
            audioFallback=null;
            if(player.getAudioTrack()<0&&player.getAudioTracksCount()<=0){
                Log.i(MainActivity.TAG,"DASH missing audio stream="+stream);
                reopenDash(backup,time());
                return;
            }
        }
        int motion=!app.interpolationEnabled?0:app.ecoMotion?(counts[6]!=0?2:3):1;
        if(sampleAt<0||sampleLevel!=app.strength||samplePreview!=app.inspection||sampleMotion!=motion){
            sampleAt=now;sampleLevel=app.strength;samplePreview=app.inspection;
            sampleMotion=motion;
            cadence="";
            System.arraycopy(counts,0,baseline,0,counts.length);
            return;
        }
        if(now-sampleAt<2000)return;
        float scale=1000f/(now-sampleAt);
        float input=(counts[0]-baseline[0])*scale, latched=(counts[1]-baseline[1])*scale;
        float output=(counts[2]-baseline[2])*scale, shown=(counts[3]-baseline[3])*scale;
        float depth=(counts[5]-baseline[5])*scale;
        sampleAt=now;
        System.arraycopy(counts,0,baseline,0,counts.length);
        String source=trackFps>0?String.format(Locale.ROOT,"%.1f",trackFps):"–";
        String decode=av1Ready?"AV1 硬解 ":software?"软解 ":"";
        String profile=motion==2?"省电 ":motion==3?"省电未启用 ":"";
        String stage=app.strength>0&&resolvedStereoMode()==0?
                String.format(Locale.ROOT,"估深 %.1f",depth):String.format(Locale.ROOT,"到帧 %.1f",input);
        cadence=String.format(Locale.ROOT,"%s%s片源 %s · %s · 生成 %.1f · 提交 %.1f FPS",
                decode,profile,source,stage,output,shown);
        Log.i(MainActivity.TAG,String.format(Locale.ROOT,
                "CADENCE stream=%d level=%d view=%d trackFps=%.2f signalFps=%.2f latchFps=%.2f outputFps=%.2f presentFps=%.2f software=%b acceptedDepthFps=%.2f eco=%b",
                stream,sampleLevel,samplePreview,trackFps,input,latched,output,shown,software,depth,counts[6]!=0));
    }
    void metadata() {
        if(player==null)return;
        IMedia.VideoTrack t=player.getCurrentVideoTrack();
        if(t!=null){
            trackFps=t.frameRateDen>0?(float)t.frameRateNum/t.frameRateDen:0.f;
            app.trackRate(stream,trackFps,false,playbackRate);
            boolean rotated=t.orientation==IMedia.VideoTrack.Orientation.LeftTop
                    ||t.orientation==IMedia.VideoTrack.Orientation.LeftBottom
                    ||t.orientation==IMedia.VideoTrack.Orientation.RightTop
                    ||t.orientation==IMedia.VideoTrack.Orientation.RightBottom;
            int tw=rotated?t.height:t.width;
            int th=rotated?t.width:t.height;
            int tsn=rotated?t.sarDen:t.sarNum;
            int tsd=rotated?t.sarNum:t.sarDen;
            boolean detected=false;
            if(stereoOverride==STEREO_AUTO&&!fullSbs && looksLikeFullSbs(tw,th)){
                fullSbs=true;detectedFullSbs=true;
                detected=true;
                app.stereoVideo(true);
                app.stereoMode(resolvedStereoMode());
            }
            if(th!=1088||detected)size(tw,th,tsn,tsd);
            if(dashVod()&&player.getLength()>0)priorDashDurationMs=player.getLength();
            Log.i(MainActivity.TAG,"TRACK stream="+stream+" video="+t.codec+" size="+t.width+"x"+t.height+
                " orient="+t.orientation+" disp="+tw+"x"+th+
                " fps="+t.frameRateNum+"/"+t.frameRateDen+" length="+player.getLength()+
                " audio="+player.getAudioTrack()+" total="+player.getAudioTracksCount());
        }
        if(!isActive3d())lookaheadDelayUs=0L;
        applyMediaDelays(player,true);
    }
    void size(int w,int h,int sn,int sd){
        rawWidth=w;rawHeight=h;
        if(sn>0&&sd>0){lastSarNum=sn;lastSarDen=sd;}
        VideoLayout layout=VideoLayout.resolve(w,h,lastSarNum,lastSarDen,network==null?0:network.getWidth(),
                network==null?0:network.getHeight());
        if(layout==null)return;
        float nextAspect=fullSbs?layout.aspect*.5f:layout.aspect;
        if(width==layout.width && height==layout.height && Math.abs(aspect-nextAspect)<.001f)return;
        width=layout.width;height=layout.height;aspect=nextAspect;
        int[] sdim = fitSurfaceDims(width, height);
        app.updateSurfaceSize(sdim[0], sdim[1]);
        if(player!=null&&!av1Ready)player.getVLCVout().setWindowSize(sdim[0],sdim[1]);
        app.stereoVideo(fullSbs);
        Log.i(MainActivity.TAG,"LAYOUT "+width+"x"+height+" aspect="+aspect);
        app.movie(stream,aspect,presentation);
        app.sourceSize(stream, width, height);
        app.repaint();
    }
    private static int[] fitSurfaceDims(int w, int h){
        if(w<64||h<64)return new int[]{1920,1080};
        final int maxW=3840, maxH=2160;
        if(w<=maxW&&h<=maxH)return new int[]{w,h};
        float scale=Math.min((float)maxW/w,(float)maxH/h);
        int sw=Math.max(64,Math.min(maxW,(Math.round(w*scale)+1)&~1));
        int sh=Math.max(64,Math.min(maxH,(Math.round(h*scale)+1)&~1));
        return new int[]{sw,sh};
    }
    private static boolean looksLikeFullSbs(String key,Tracks tracks){
        if(key!=null&&hasFullSbsToken(key.toLowerCase(java.util.Locale.ROOT)))return true;
        return tracks!=null&&looksLikeFullSbs(tracks.getWidth(),tracks.getHeight());
    }
    private static boolean looksLikeFullSbs(int w,int h){
        return w>0&&h>0&&((float)w/h)>=2.50f;
    }
    private static boolean looksLikeFullSbsName(String name){
        return name!=null&&hasFullSbsToken(name.toLowerCase(java.util.Locale.ROOT));
    }
    private static boolean hasFullSbsToken(String lower){
        if(lower.contains("full-sbs")||lower.contains("full_sbs")||lower.contains("fsbs")||
                lower.contains("3d-sbs")||lower.contains("3d_sbs"))return true;
        int from=0;
        while(true){
            int i=lower.indexOf("sbs",from);
            if(i<0)return false;
            from=i+3;
            int end=i+3;
            if(i>0&&Character.isLetterOrDigit(lower.charAt(i-1)))continue;
            if(end<lower.length()&&Character.isLetterOrDigit(lower.charAt(end)))continue;
            int j=i-1;
            while(j>=0&&!Character.isLetterOrDigit(lower.charAt(j)))j--;
            int wordEnd=j+1;
            while(j>=0&&Character.isLetterOrDigit(lower.charAt(j)))j--;
            String prev=lower.substring(j+1,wordEnd);
            if(prev.equals("half")||prev.equals("h")||prev.equals("ou"))continue;
            return true;
        }
    }
    void active(boolean run){
        if(ended)return;
        if(av1Ready&&started)av1.play(run,playbackRate);
        if(player==null)return;
        boolean off=muted||!run;
        if(off!=silent){player.setVolume(off?0:100);silent=off;}
        if(!started)return;
        if(wantPlay==run)return;
        wantPlay=run;
        if(run){
            long reopen=dashSeek.reopenTarget(SystemClock.elapsedRealtime());
            if(reopen>=0){
                // close() saves the selection before clearing it. Do not
                // briefly resume the old input or seek the new input twice.
                reopenDash(network,reopen);
                return;
            }
            player.play();
            long target=dashSeek.take();
            if(target>=0)applySeek(target);
        }else{
            videoOutput.reset(false);
            if(dashVod())dashSeek.pause(SystemClock.elapsedRealtime());
            player.pause();
        }
    }
    private long reportedPosition(long raw){
        // VLC can still report zero after buffering reaches 100%. Explicit
        // jumps to the beginning reset lastGoodTimeMs before seeking.
        if(raw<=0&&player!=null&&dashVod())raw=lastGoodTimeMs;
        return dashSeek.position(raw);
    }
    long time(){
        long now=reportedPosition(player!=null?Math.max(0,player.getTime()):av1Ready?av1.positionMs():0);
        if(now>0)lastGoodTimeMs=now;
        return now;
    }
    long duration(){
        long length=player==null?0:Math.max(0,player.getLength());
        if(length==0&&player!=null&&dashVod())return priorDashDurationMs;
        return length==0&&av1Ready?av1.lengthMs:length;
    }
    void seek(long by){
        seekTo(time()+by);
    }
    void seekTo(long target){
        if(isLive||!hasMedia()||!started||(player!=null&&!player.isSeekable()))return;
        long ms=Math.max(0,target);
        if(duration()>0)ms=Math.min(ms,Math.max(0,duration()-500));
        if(dashVod()){
            dashStall.reset(true);
            lastGoodTimeMs=ms;
            // Zero is a real bookmark here, unlike a transient startup tick.
            if(ms==0&&!muted)app.browser.record(item,0,duration(),false);
            if(!wantPlay){
                // Seeking a paused DASH stream and seeking it again on resume
                // can leave the decoded picture behind the audio clock.
                dashSeek.select(ms);
                app.onVideoPosition(ms);
                return;
            }
        }
        applySeek(ms);
    }
    private void reopenDash(Tracks tracks,long ms){
        open(key,false,item,tracks,ms);
        app.onVideoSeek(ms);
    }
    private void applySeek(long ms){
        videoOutput.reset(false);
        if(dashVod())dashSeek.submitted(ms,SystemClock.uptimeMillis());
        if(av1Ready)av1.seek(ms);
        if(player!=null)player.setTime(ms,false);
        app.onVideoSeek(ms);
        app.movie(stream,aspect,presentation);
        Log.i(MainActivity.TAG,"SEEK "+ms);
    }
    void cycleAudio() {
        if(player==null){if(av1Ready)app.message("没有其他音轨");return;}
        MediaPlayer.TrackDescription[] tracks=player.getAudioTracks();
        if(tracks==null)return;
        ArrayList<Integer> ids=new ArrayList<>();
        for(MediaPlayer.TrackDescription t:tracks)if(t.id>=0)ids.add(t.id);
        if(ids.size()<2){app.message("没有其他音轨");return;}
        audio=(ids.indexOf(player.getAudioTrack())+1)%ids.size();
        boolean changed=player.setAudioTrack(ids.get(audio));
        if(changed){
            applyMediaDelays(player,true);
        }
        app.message(changed?"音轨 "+(audio+1)+" / "+ids.size():"音轨切换失败");
        Log.i(MainActivity.TAG,"AUDIO active="+player.getAudioTrack()+" index="+audio+" ok="+changed);
    }
    void setAudioSync(boolean active3d,int pipelineDelayMs,int userOffsetMs) {
        int base=pipelineDelayMs>=65?65:pipelineDelayMs;
        int la=pipelineDelayMs>65?(pipelineDelayMs-65):0;
        setAudioSync(active3d,base,userOffsetMs,la);
    }
    void setAudioSync(boolean active3d,int basePipelineMs,int userOffsetMs,int lookaheadDelayMs) {
        int baseMs=basePipelineMs>=0?basePipelineMs:65;
        basePipelineDelayUs=active3d?baseMs*1000L:0L;
        userAudioOffsetMs=Math.max(-200,Math.min(200,userOffsetMs));
        lookaheadDelayUs=(active3d&&!isLive)?Math.max(0,Math.min(200,lookaheadDelayMs))*1000L:0L;
        if(player!=null&&started)applyMediaDelays(player,false);
    }
    long effectiveAudioDelayUs() {
        return (isActive3d()?(basePipelineDelayUs+lookaheadDelayUs):0L)+userAudioOffsetMs*1000L;
    }
    long effectiveSpuDelayUs() {
        return (isActive3d()&&!isLive)?lookaheadDelayUs:0L;
    }
    private void applyMediaDelays(MediaPlayer p,boolean force) {
        if(p==null)return;
        long a=effectiveAudioDelayUs(),s=effectiveSpuDelayUs();
        if(force||a!=appliedAudioDelayUs){p.setAudioDelay(a);appliedAudioDelayUs=a;}
        if(force||s!=appliedSpuDelayUs){p.setSpuDelay(s);appliedSpuDelayUs=s;}
    }
    boolean isActive3d(){
        return app.strength>0&&resolvedStereoMode()==0&&stereoOverride!=STEREO_2D;
    }
    void setStereoOverride(int mode) {
        stereoOverride=mode>=STEREO_AUTO&&mode<=STEREO_OU?mode:STEREO_AUTO;
        fullSbs=stereoOverride==STEREO_FULL_SBS||(stereoOverride==STEREO_AUTO&&detectedFullSbs);
        app.stereoVideo(fullSbs);
        app.stereoMode(resolvedStereoMode());
        VideoLayout layout=VideoLayout.resolve(rawWidth,rawHeight,lastSarNum,lastSarDen,
                network==null?0:network.getWidth(),network==null?0:network.getHeight());
        if(layout!=null){
            width=layout.width;height=layout.height;
            aspect=layout.aspect*(fullSbs?.5f:1f);
            app.movie(stream,aspect,presentation);
        }
        if(!isActive3d())lookaheadDelayUs=0L;
        applyMediaDelays(player,true);
        app.repaint();
    }
    int resolvedStereoMode() {
        switch(stereoOverride){
            case STEREO_2D:return 0;
            case STEREO_FULL_SBS:return 1;
            case STEREO_HALF_SBS:return 2;
            case STEREO_OU:return 3;
            default:return fullSbs?1:0;
        }
    }
    void setPlaybackRate(float rate){
        playbackRate=Math.max(0.5f,Math.min(2.0f,rate));
        app.trackRate(stream,trackFps,av1Ready&&av1!=null&&av1.orderedSurface,playbackRate);
        if(player!=null&&started&&!isLive)player.setRate(playbackRate);
        if(av1Ready&&started&&!ended)av1.play(app.allowed(),playbackRate);
    }
    void save(){
        if(isLive||preserveProgress)return;
        if(!muted&&hasMedia()&&started&&!ended&&!Library.DEMO.equals(key)){
            long t=time();
            if(t==0&&!dashSeek.pending())return;
            long length=duration();
            lastGoodTimeMs=t;
            if(network==null)library.prefs.edit().putLong("time."+key,length>0&&t>length-3000?0:t).apply();
            app.browser.record(item,t,length,false);
        }
    }
    private IMedia.Stats mediaStats(){
        IMedia m=player.getMedia();
        if(m==null)return null;
        try{return m.getStats();}finally{m.release();}
    }
    void stats(){
        if(av1Ready&&started)Log.i(MainActivity.TAG,"AV1 stream="+stream+" decoder="+av1.name+
                " shown="+av1.rendered+" skipped="+av1.dropped+" clockMs="+av1.positionMs()+" time="+time());
        if(player==null||!started)return;
        IMedia.Stats s=mediaStats();
        if(s!=null)Log.i(MainActivity.TAG,"STATS stream="+stream+" time="+time()+" playing="+player.isPlaying()+
            " audio="+player.getAudioTrack()+" decodedAudio="+s.decodedAudio+" played="+s.playedAbuffers+
            " video="+s.decodedVideo+" shown="+s.displayedPictures+" lost="+s.lostPictures);
    }
    void close(){close(false);}
    private void close(boolean keepPicture){
        basePipelineDelayUs=65000L;
        lookaheadDelayUs=0L;
        appliedAudioDelayUs=Long.MIN_VALUE;
        appliedSpuDelayUs=Long.MIN_VALUE;
        if(!retryPending)save();
        dashSeek.clear();
        dashStall.reset(!keepPicture);
        videoOutput.reset(!keepPicture);
        audioFallback=null;
        if(!keepPicture)presentation=0;
        app.movie(0,keepPicture?aspect:16f/9,presentation);
        app.streamLive(false);
        if(player!=null){
            MediaPlayer p=player;
            player=null;
            p.setEventListener(null);
            p.stop();
            if(!av1Ready)p.getVLCVout().detachViews();
            p.release();
        }
        if(av1!=null){
            av1.close();
            av1=null;
            av1Ready=false;
        }
        if(surface!=null){surface.release();surface=null;}
        app.retireVideoSurface();
        if(fd!=null) {
            try{fd.close();}catch(IOException ignored){}
            fd=null;
        }
        started=false;
    }
    void release(){close();engine.release();}
}
