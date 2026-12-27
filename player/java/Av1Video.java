package dev.pilivr.zipplayer;

import android.content.res.AssetFileDescriptor;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.os.Handler;
import android.util.Log;
import android.view.Surface;
import java.io.IOException;
import java.nio.ByteBuffer;

/** Local AV1 only. The codec is the sole producer of the existing movie Surface.
 * The worker owns the extractor and decoder, including flush and release. */
final class Av1Video implements Runnable {
    interface Source { AssetFileDescriptor open() throws IOException; }
    interface Listener {
        void prepared(Av1Video video);
        void fallback(Av1Video video);
        void completed(Av1Video video);
    }
    private static final String TAG="PiliPlayer";
    private static final String MIME=MediaFormat.MIMETYPE_VIDEO_AV1;
    private final Source source;
    private final Handler ui;
    private final Surface surface;
    private final Listener listener;
    private final int stream;
    private final boolean allowOrderedSurface;
    private final Thread worker;
    private final Av1Clock clock=new Av1Clock();
    private volatile boolean closed;
    private boolean running,usingSurface;
    private int motionLeadUs;
    private long generation,seekUs;
    private MediaCodec codec;
    // Published to the UI thread by the prepared or fallback callback.
    boolean matched,hasAudio,orderedSurface;
    int width,height,sarNum,sarDen;
    long lengthMs;
    float fps;
    String name;
    volatile long rendered,dropped;

    Av1Video(Source source,Handler ui,Surface surface,int stream,long startMs,Listener listener,boolean allowOrderedSurface){
        this.source=source;
        this.ui=ui;
        this.surface=surface;
        this.stream=stream;
        this.listener=listener;
        this.allowOrderedSurface=allowOrderedSurface;
        worker=new Thread(this,"PiliAV1");
        seek(startMs);
    }
    private static long now(){return System.nanoTime()/1000L;}
    void start(){worker.start();}
    synchronized void play(boolean active,float rate){
        clock.play(active,rate,now());
        if(!active)motionLeadUs=0;
        running=active;
        notifyAll();
    }
    synchronized void setMotionLeadUs(int lead){
        if(motionLeadUs==lead)return;
        motionLeadUs=lead;
        notifyAll();
    }
    synchronized void audioTime(long ms){
        clock.audio(ms*1000L,now());
        notifyAll();
    }
    synchronized long positionMs(){return clock.position(now())/1000;}
    synchronized void seek(long ms){
        motionLeadUs=0;
        seekUs=Math.max(0,ms)*1000L;
        clock.seek(seekUs,now());
        generation++;
        notifyAll();
    }
    void close(){
        synchronized(this){
            closed=true;
            notifyAll();
            // A slow document provider may still be probing. It can no longer
            // connect to the Surface, so switching movies need not wait for it.
            if(!usingSurface)return;
        }
        try{worker.join(500);}
        catch(InterruptedException e){Thread.currentThread().interrupt();}
    }
    @Override public void run(){
        MediaExtractor input=null;
        boolean fallback=true;
        String stage="probe";
        try{
            input=new MediaExtractor();
            try(AssetFileDescriptor fd=source.open()){
                if(fd==null||fd.getLength()<0)return;
                input.setDataSource(fd.getFileDescriptor(),fd.getStartOffset(),fd.getLength());
            }
            int video=-1;
            for(int i=0;i<input.getTrackCount();i++){
                String type=input.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
                if(type==null)continue;
                if(type.startsWith("audio/"))hasAudio=true;
                if(type.startsWith("video/")&&video<0){
                    if(!MIME.equals(type))return;
                    video=i;
                }
            }
            if(video<0||closed)return;
            matched=true;
            MediaFormat format=input.getTrackFormat(video);
            readFormat(format);
            // This is a non-View SurfaceTexture. Keep each frame available for
            // its adjacent pair, even while the first stereo frames are drawn.
            orderedSurface=allowOrderedSurface&&fps>=23f&&fps<=30.1f;
            if(orderedSurface)format.setInteger(MediaFormat.KEY_ALLOW_FRAME_DROP,0);
            input.selectTrack(video);
            stage="configure";
            if(!configure(format)){
                // Retain hardware playback if the optional queue policy is
                // rejected. A seek must reconfigure with the accepted format.
                if(!orderedSurface||closed)return;
                orderedSurface=false;
                format=input.getTrackFormat(video);
                if(!configure(format))return;
            }
            stage="decode";
            ui.post(()->{if(!closed)listener.prepared(this);});
            decode(input,format);
            fallback=false;
        }catch(InterruptedException e){
            Thread.currentThread().interrupt();
        }catch(IOException|RuntimeException e){
            // Provider exceptions can include private file paths.
            if(!closed)Log.w(TAG,"AV1 stream="+stream+" stage="+stage+" error="+e.getClass().getSimpleName());
        }finally{
            releaseCodec();
            if(input!=null)input.release();
            if(fallback&&!closed)ui.post(()->{if(!closed)listener.fallback(this);});
        }
    }
    private void readFormat(MediaFormat f){
        width=f.getInteger(MediaFormat.KEY_WIDTH);
        height=f.getInteger(MediaFormat.KEY_HEIGHT);
        sarNum=f.getInteger(MediaFormat.KEY_PIXEL_ASPECT_RATIO_WIDTH,1);
        sarDen=f.getInteger(MediaFormat.KEY_PIXEL_ASPECT_RATIO_HEIGHT,1);
        if(f.getInteger(MediaFormat.KEY_ROTATION,0)%180!=0){
            int swap=width;width=height;height=swap;
            swap=sarNum;sarNum=sarDen;sarDen=swap;
        }
        lengthMs=f.getLong(MediaFormat.KEY_DURATION,0L)/1000;
        fps=f.getNumber(MediaFormat.KEY_FRAME_RATE,0).floatValue();
    }
    private boolean configure(MediaFormat format){
        for(MediaCodecInfo info:new MediaCodecList(MediaCodecList.REGULAR_CODECS).getCodecInfos()){
            if(closed)return false;
            if(info.isEncoder()||info.isAlias()||info.isSoftwareOnly()||!info.isHardwareAccelerated())continue;
            boolean av1=false;
            for(String type:info.getSupportedTypes())if(MIME.equalsIgnoreCase(type))av1=true;
            if(!av1)continue;
            try{
                MediaCodecInfo.CodecCapabilities caps=info.getCapabilitiesForType(MIME);
                if(!caps.isFormatSupported(format))continue;
                name=info.getName();
                synchronized(this){
                    if(closed)return false;
                    usingSurface=true;
                }
                codec=MediaCodec.createByCodecName(name);
                codec.configure(format,surface,null,0);
                codec.start();
                Log.i(TAG,"AV1 stream="+stream+" decoder="+name+" hardware=true size="+width+"x"+height+
                        " fps="+fps+" audio="+hasAudio+" paced="+orderedSurface);
                return true;
            }catch(IOException|RuntimeException e){
                Log.w(TAG,"AV1 stream="+stream+" decoder="+info.getName()+" configure="+e.getClass().getSimpleName());
                releaseCodec();
            }
        }
        if(!closed)Log.w(TAG,"AV1 stream="+stream+(orderedSurface?
                " retrying default surface queue":" no compatible hardware decoder"));
        return false;
    }
    private void releaseCodec(){
        if(codec!=null){
            try{codec.release();}catch(RuntimeException ignored){}
            codec=null;
        }
        synchronized(this){usingSurface=false;}
    }
    private void decode(MediaExtractor input,MediaFormat format)throws IOException,InterruptedException{
        MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();
        long serial=-1,target=0;
        boolean inputEnd=false,outputEnd=false,haveOutput=false;
        while(!closed){
            boolean changed,initial=serial<0;
            synchronized(this){
                while(!closed&&(!running||(outputEnd&&serial==generation)))wait();
                if(closed)return;
                changed=serial!=generation;
                if(changed){
                    target=seekUs;
                    serial=generation;
                }
            }
            if(changed){
                if(!initial){
                    // A flush before the first output can lose codec-specific data.
                    if(haveOutput)codec.flush();
                    else{
                        codec.stop();
                        codec.configure(format,surface,null,0);
                        codec.start();
                    }
                }
                // The extractor is already at the first sample on open.
                if(!initial||target>0)input.seekTo(target,MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                inputEnd=outputEnd=false;
            }
            // Never block feeding the decoder while output buffers are pending.
            if(!inputEnd){
                int index=codec.dequeueInputBuffer(0);
                if(index>=0){
                    ByteBuffer buffer=codec.getInputBuffer(index);
                    if(buffer==null)throw new IOException("missing input buffer");
                    int count=input.readSampleData(buffer,0);
                    if(count<0){
                        inputEnd=true;
                        codec.queueInputBuffer(index,0,0,0,MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    }else{
                        if((input.getSampleFlags()&MediaExtractor.SAMPLE_FLAG_ENCRYPTED)!=0)
                            throw new IOException("encrypted track");
                        int offset=Av1Sample.offset(buffer,count);
                        codec.queueInputBuffer(index,offset,count-offset,input.getSampleTime(),0);
                        input.advance();
                    }
                }
            }
            int index=codec.dequeueOutputBuffer(info,2_000);
            if(index<0)continue;
            haveOutput=true;
            outputEnd=(info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0;
            boolean frame=(info.flags&MediaCodec.BUFFER_FLAG_CODEC_CONFIG)==0&&(!outputEnd||info.size>0);
            boolean show=frame&&info.presentationTimeUs>=target-15_000&&awaitFrame(serial,info.presentationTimeUs);
            codec.releaseOutputBuffer(index,show);
            if(show){
                if(orderedSurface)synchronized(this){
                    if(serial==generation&&running)clock.released(info.presentationTimeUs,now());
                }
                if(++rendered==1)Log.i(TAG,"AV1 stream="+stream+" firstFrameUs="+info.presentationTimeUs+" decoder="+name);
            }else if(frame)dropped++;
            if(outputEnd&&!hasAudio){
                final long atEnd=serial;
                ui.post(()->{if(!closed&&atEnd==generation)listener.completed(this);});
            }
        }
    }
    private synchronized boolean awaitFrame(long serial,long ptsUs)throws InterruptedException{
        while(!closed&&serial==generation){
            if(!running){wait();continue;}
            long remaining=orderedSurface?clock.motionWaitUs(ptsUs,now(),motionLeadUs):clock.waitUs(ptsUs,now());
            if(remaining<=1_000)return remaining>=-100_000;
            wait(Math.min(40,remaining/1_000));
        }
        return false;
    }
}
