package dev.pilivr.zipplayer;

import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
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
    Bitmap photoBitmap;
    MediaPlayer player;
    AssetFileDescriptor fd;
    String key=null;
    Video item;
    Tracks network;
    int buffering=100;
    boolean started=false,ended=false,muted=false,wantPlay=false,silent=true;
    int width=1920,height=1080;
    float aspect=16f/9;
    boolean fullSbs=false;
    int stream=0;
    long startAt=0;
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
        close();
        key=newKey;
        item=content;network=tracks;buffering=network==null?100:0;
        stream++;
        startAt=offsetMs>=0?offsetMs:resume&&!Library.DEMO.equals(key)&&!muted?library.prefs.getLong("time."+key,0):0;
        if(Flags.TEST&&muted&&!Library.DEMO.equals(key)&&("movie".equals(app.getIntent().getStringExtra("testPlan"))
                ||"sustain".equals(app.getIntent().getStringExtra("testPlan"))))
            startAt=300000;
        ended=started=false;
        width=1920;height=1080;aspect=16f/9;
        fullSbs=app.getIntent().getBooleanExtra("fullSbs",false)||
                app.getIntent().getBooleanExtra("sbs",false)||looksLikeFullSbs(newKey,tracks)||
                looksLikeFullSbsName(library.title(newKey));
        if(network!=null&&network.getWidth()>0&&network.getHeight()>0){
            width=network.getWidth();height=network.getHeight();aspect=(float)width/height;
            fullSbs=fullSbs||looksLikeFullSbs(width,height);
        }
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
            app.stereoVideo(fullSbs);
            if(startAt>1000)film.addOption(":start-time="+(startAt/1000.0));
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
            out.setWindowSize(1920,1080);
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
                        if(!started) {
                            started=true;
                            p.setAudioDelay(40000L);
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
                                t.getQuality(),t.getWidth(),t.getHeight(),t.getCodec(),"","");
                            long at=started?time():startAt;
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
            Log.i(MainActivity.TAG,"OPEN stream="+stream+" slot="+library.files.indexOf(key)+" resume="+startAt);
            p.play();
        }catch(Exception ex) {
            if(film!=null)film.release();
            Log.e(MainActivity.TAG,"Open failed "+ex.getClass().getSimpleName());
            close();app.error("无法读取影片，按 B 重新选取");
        }
    }
    void openPhoto(String newKey,Bitmap bitmap,boolean sbs) {
        close();
        photoBitmap=bitmap;
        key=newKey;item=null;network=null;buffering=100;stream++;
        startAt=0;ended=false;started=true;wantPlay=true;silent=true;
        width=bitmap.getWidth();height=bitmap.getHeight();
        aspect=sbs?((float)width*.5f/height):(float)width/height;
        int seq=stream;
        // Static images are copied to the GL worker through JNI. Keeping them
        // out of the SurfaceTexture producer queue avoids stale-buffer reuse
        // when two stills are selected back-to-back.
        app.photo(photoBitmap,seq,aspect,sbs);
        Log.i(MainActivity.TAG,"PHOTO stream="+stream+" key="+newKey+" size="+width+"x"+height+
            " sbs="+sbs+" aspect="+aspect);
    }
    void metadata() {
        if(player==null)return;
        IMedia.VideoTrack t=player.getCurrentVideoTrack();
        if(t!=null){
            app.trackRate(stream,t.frameRateDen>0?(float)t.frameRateNum/t.frameRateDen:0.f);
            boolean detected=false;
            if(!fullSbs && looksLikeFullSbs(t.width,t.height)){
                fullSbs=true;
                detected=true;
                app.stereoVideo(true);
            }
            if(t.height!=1088||detected)size(t.width,t.height,t.sarNum,t.sarDen);
            Log.i(MainActivity.TAG,"TRACK stream="+stream+" video="+t.codec+" size="+t.width+"x"+t.height+
                " fps="+t.frameRateNum+"/"+t.frameRateDen+" length="+player.getLength()+
                " audio="+player.getAudioTrack()+" total="+player.getAudioTracksCount());
        }
    }
    void size(int w,int h,int sn,int sd){
        VideoLayout layout=VideoLayout.resolve(w,h,sn,sd,network==null?0:network.getWidth(),
                network==null?0:network.getHeight());
        if(layout==null)return;
        float nextAspect=fullSbs?layout.aspect*.5f:layout.aspect;
        if(width==layout.width && height==layout.height && Math.abs(aspect-nextAspect)<.001f)return;
        width=layout.width;height=layout.height;aspect=nextAspect;
        app.stereoVideo(fullSbs);
        Log.i(MainActivity.TAG,"LAYOUT "+width+"x"+height+" aspect="+aspect);
        app.movie(stream,aspect,true);
        app.repaint();
    }
    private static boolean looksLikeFullSbs(String key,Tracks tracks){
        if(key!=null){
            String name=key.toLowerCase(java.util.Locale.ROOT);
            if(name.contains("sbs")||name.contains("full-sbs")||name.contains("full_sbs")||name.contains("side-by-side")||
                    name.contains("side_by_side")||name.contains("stereo"))return true;
        }
        return tracks!=null&&looksLikeFullSbs(tracks.getWidth(),tracks.getHeight());
    }
    private static boolean looksLikeFullSbs(int w,int h){
        return w>0&&h>0&&((float)w/h)>=2.50f;
    }
    private static boolean looksLikeFullSbsName(String name){
        if(name==null)return false;
        String lower=name.toLowerCase(java.util.Locale.ROOT);
        return lower.contains("sbs")||lower.contains("full-sbs")||lower.contains("full_sbs")||
            lower.contains("side-by-side")||lower.contains("side_by_side")||lower.contains("stereo");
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
    long time(){return player==null?0:Math.max(0,player.getTime());}
    long duration(){return player==null?0:Math.max(0,player.getLength());}
    void seek(long by){
        seekTo(time()+by);
    }
    void seekTo(long target){
        if(player==null||!started||!player.isSeekable())return;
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
        if(changed)player.setAudioDelay(40000L);
        app.message(changed?"音轨 "+(audio+1)+" / "+ids.size():"音轨切换失败");
        Log.i(MainActivity.TAG,"AUDIO active="+player.getAudioTrack()+" index="+audio+" ok="+changed);
    }
    void save(){
        if(!muted&&player!=null&&started&&!ended&&!Library.DEMO.equals(key)&&time()>0){
            long t=time(),length=duration();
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
        save();
        app.movie(0,16f/9,true);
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
        if(photoBitmap!=null){photoBitmap.recycle();photoBitmap=null;}
        started=false;
    }
    void release(){close();engine.release();}
}
