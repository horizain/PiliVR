package dev.pilivr.zipplayer;

import android.content.res.AssetFileDescriptor;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.net.Uri;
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

// Only the UI thread calls into the player. The GL worker owns SurfaceTexture.updateTexImage.
final class Playback {
    final MainActivity app;
    final LibVLC engine;
    final Surface surface;
    final Library library;
    MediaPlayer player;
    AssetFileDescriptor fd;
    String key=null;
    Video item;
    Tracks network;
    int buffering=100;
    boolean started=false,ended=false,muted=false,wantPlay=false,silent=true;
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
    long startAt=0,lastGoodTimeMs=0L;
    int audio=0;
    Playback(MainActivity app,Surface surface,Library library) {
        this.app=app;this.surface=surface;this.library=library;
        ArrayList<String> options=new ArrayList<>();
        Collections.addAll(options,"--no-video-title-show","--no-osd","--no-sub-autodetect-file",
                "--quiet","--http-user-agent="+Web.USER_AGENT,"--http-referrer="+Web.REFERRER,
                "--network-caching=1500",
                "--file-caching=350","--aout=android_audiotrack","--vout=android-opaque,android-display,any",
                "--android-display-chroma=RV32");
        engine=new LibVLC(app,options);
        Log.i(MainActivity.TAG,"LibVLC "+LibVLC.version());
    }
    void open(String newKey,boolean resume,Video content,Tracks tracks,long offsetMs) {
        basePipelineDelayUs=65000L;
        lookaheadDelayUs=0L;
        appliedAudioDelayUs=Long.MIN_VALUE;
        appliedSpuDelayUs=Long.MIN_VALUE;
        close();
        key=newKey;
        item=content;network=tracks;buffering=network==null?100:0;
        isLive=(item!=null&&item.isLive())||(tracks!=null&&tracks.isLive());
        stream++;
        startAt=offsetMs>=0?offsetMs:resume&&!Library.DEMO.equals(key)&&!muted?library.prefs.getLong("time."+key,0):0;
        if(Flags.TEST&&muted&&!Library.DEMO.equals(key)&&("movie".equals(app.getIntent().getStringExtra("testPlan"))
                ||"sustain".equals(app.getIntent().getStringExtra("testPlan"))))
            startAt=300000;
        ended=started=false;
        width=1920;height=1080;aspect=16f/9;
        rawWidth=1920;rawHeight=1080;lastSarNum=0;lastSarDen=0;lastGoodTimeMs=0L;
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
                film.addOption(":network-caching=1500");
                if(!network.getAudio().isEmpty()){
                    film.addSlave(new IMedia.Slave(IMedia.Slave.Type.Audio,4,network.getAudio()));
                }
                Log.i(MainActivity.TAG,"DASH stream="+stream+" qn="+network.getQuality()+" codec="+network.getCodec()+
                    " tracks="+(network.getAudio().isEmpty()?1:2));
            }
            app.movie(seq,aspect,true);
            app.streamLive(isLive);
            app.sourceSize(seq,width,height);
            app.stereoVideo(fullSbs);
            app.stereoMode(resolvedStereoMode());
            if(startAt>1000&&!isLive)film.addOption(":start-time="+(startAt/1000.0));
            film.addOption(":no-sub-autodetect-file");
            // Keep SPU off the movie surface even when an embedded track is requested.
            boolean separate=app.captionMode==2 && app.subtitleSurface!=null;
            film.addOption(!separate?":no-spu":":sub-track=0");
            // Prefer direct MediaCodec surfaces for video. Decode the AC-3 track to PCM for the headset.
            film.addOption(":codec=mediacodec_ndk,avcodec,all");
            MediaPlayer p=player=new MediaPlayer(engine);
            p.setAudioOutputDevice("stereo");
            IVLCVout out=p.getVLCVout();
            out.setVideoSurface(surface,null);
            if(separate)out.setSubtitlesSurface(app.subtitleSurface,null);
            int[] sdim = fitSurfaceDims(width, height);
            app.updateSurfaceSize(sdim[0], sdim[1]);
            out.setWindowSize(sdim[0], sdim[1]);
            out.attachViews((vout,w,h,vw,vh,sn,sd)->{
                if(player!=p||seq!=stream)return;
                size(vw>0?vw:w,vh>0?vh:h,sn,sd);
            });
            p.setEventListener(event->{
                if(player!=p||seq!=stream)return;
                switch(event.type){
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
                        if(!started) {
                            started=true;
                            if(!muted){
                                if(network==null)library.prefs.edit().putString("last",key).apply();
                                app.browser.record(item,startAt,duration(),false);
                            }
                        }
                        active(app.allowed());
                        Log.i(MainActivity.TAG,"PLAYING stream="+stream+" ms="+p.getTime()+" audio="+p.getAudioTrack()+" allowed="+app.allowed());
                        app.playing();
                        break;
                    case MediaPlayer.Event.Paused:
                        Log.i(MainActivity.TAG,"PAUSED stream="+stream+" ms="+p.getTime());
                        app.repaint();break;
                    case MediaPlayer.Event.EndReached:
                        ended=true;
                        if(!muted){
                            if(network==null)library.prefs.edit().putLong("time."+key,0).apply();
                            app.browser.record(item,0,duration(),true);
                        }
                        app.ended();
                        break;
                    case MediaPlayer.Event.EncounteredError:
                        if(network!=null&&!app.dead&&(!network.getBackupVideo().isEmpty()||!network.getBackupAudio().isEmpty())){
                            Tracks t=network;
                            Tracks alt=new Tracks(t.getBackupVideo().isEmpty()?t.getVideo():t.getBackupVideo(),
                                t.getBackupAudio().isEmpty()?t.getAudio():t.getBackupAudio(),
                                t.getQuality(),t.getWidth(),t.getHeight(),t.getCodec(),"","",t.isLive());
                            long at=isLive?0L:(started?(time()>0?time():lastGoodTimeMs):startAt);
                            app.ui.post(()->{
                                if(!app.dead&&seq==stream&&p==player)open(key,false,item,alt,at);
                            });
                        }else app.error(network==null?"打开失败，按 B 换一部影片":"网络播放失败，按 B 返回后重试");
                        break;
                    case MediaPlayer.Event.Vout:
                        if(event.getVoutCount()>0)metadata();
                        break;
                }
            });
            p.setMedia(film);film.release();film=null;
            silent=muted||!app.allowed();
            if(silent)p.setVolume(0);
            wantPlay=true;
            p.setRate(isLive?1.0f:playbackRate);
            Log.i(MainActivity.TAG,"OPEN stream="+stream+" slot="+library.indexOfFile(key)+" resume="+startAt+" live="+isLive);
            p.play();
        }catch(Exception ex) {
            if(film!=null)film.release();
            Log.e(MainActivity.TAG,"Open failed "+ex.getClass().getSimpleName());
            close();app.error("无法读取影片，按 B 重新选取");
        }
    }
    void metadata() {
        if(player==null)return;
        IMedia.VideoTrack t=player.getCurrentVideoTrack();
        if(t!=null){
            app.trackRate(stream,t.frameRateDen>0?(float)t.frameRateNum/t.frameRateDen:0.f);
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
        if(player!=null) player.getVLCVout().setWindowSize(sdim[0], sdim[1]);
        app.stereoVideo(fullSbs);
        Log.i(MainActivity.TAG,"LAYOUT "+width+"x"+height+" aspect="+aspect);
        app.movie(stream,aspect,true);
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
        if(player==null||ended)return;
        boolean off=muted||!run;
        if(off!=silent){player.setVolume(off?0:100);silent=off;}
        if(!started)return;
        if(wantPlay==run)return;
        wantPlay=run;
        if(run)player.play();else player.pause();
    }
    long time(){long now=player==null?0:Math.max(0,player.getTime());if(now>0)lastGoodTimeMs=now;return now;}
    long duration(){return player==null?0:Math.max(0,player.getLength());}
    void seek(long by){
        seekTo(time()+by);
    }
    void seekTo(long target){
        if(isLive||player==null||!started||!player.isSeekable())return;
        long ms=Math.max(0,target);
        if(duration()>0)ms=Math.min(ms,Math.max(0,duration()-500));
        player.setTime(ms);
        app.movie(stream,aspect,true);
        Log.i(MainActivity.TAG,"SEEK "+ms);
    }
    void cycleAudio() {
        if(player==null)return;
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
            app.movie(stream,aspect,true);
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
        if(player!=null&&started&&!isLive)player.setRate(playbackRate);
    }
    void save(){
        if(isLive)return;
        if(!muted&&player!=null&&started&&!ended&&!Library.DEMO.equals(key)&&time()>0){
            long t=time(),length=duration();
            lastGoodTimeMs=t;
            if(network==null)library.prefs.edit().putLong("time."+key,length>0&&t>length-3000?0:t).apply();
            app.browser.record(item,t,length,false);
        }
    }
    void stats(){
        if(player==null||!started)return;
        IMedia m=player.getMedia();
        if(m==null)return;
        IMedia.Stats s=m.getStats();m.release();
        if(s!=null)Log.i(MainActivity.TAG,"STATS stream="+stream+" time="+time()+" playing="+player.isPlaying()+
            " audio="+player.getAudioTrack()+" decodedAudio="+s.decodedAudio+" played="+s.playedAbuffers+
            " video="+s.decodedVideo+" shown="+s.displayedPictures+" lost="+s.lostPictures);
    }
    void close(){
        basePipelineDelayUs=65000L;
        lookaheadDelayUs=0L;
        appliedAudioDelayUs=Long.MIN_VALUE;
        appliedSpuDelayUs=Long.MIN_VALUE;
        save();
        app.movie(0,16f/9,true);
        app.streamLive(false);
        if(player!=null){
            MediaPlayer p=player;
            player=null;
            p.setEventListener(null);
            p.stop();
            p.getVLCVout().detachViews();
            p.release();
        }
        if(fd!=null) {
            try{fd.close();}catch(IOException ignored){}
            fd=null;
        }
        started=false;
    }
    void release(){close();engine.release();}
}
