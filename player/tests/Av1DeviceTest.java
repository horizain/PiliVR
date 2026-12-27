package dev.pilivr.zipplayer;

import android.content.res.AssetFileDescriptor;
import android.graphics.ImageFormat;
import android.hardware.HardwareBuffer;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import java.io.File;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

// Runs only in the temporary Android test VM. The test generator supplies
// synthetic clips. Count Surface output without reading pixels or opening audio.
public final class Av1DeviceTest implements Av1Video.Listener {
    private final CountDownLatch opened=new CountDownLatch(1);
    private volatile boolean failed,ready;
    public void prepared(Av1Video video){ready=true;opened.countDown();}
    public void fallback(Av1Video video){failed=true;opened.countDown();}
    public void completed(Av1Video video){}
    private static void check(boolean ok,String message){
        if(!ok)throw new AssertionError(message);
    }
    private void run(Handler handler,String path,boolean av1,boolean audio)throws Exception{
        File clip=new File(path);
        AtomicInteger frames=new AtomicInteger();
        AtomicLong pts=new AtomicLong();
        AtomicLong first=new AtomicLong(-1);
        try(ImageReader sink=ImageReader.newInstance(1280,720,ImageFormat.PRIVATE,4,HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE)){
            sink.setOnImageAvailableListener(reader->{
                try(Image frame=reader.acquireLatestImage()){
                    if(frame!=null){
                        pts.set(frame.getTimestamp()/1000);
                        first.compareAndSet(-1,pts.get());
                        frames.incrementAndGet();
                    }
                }
            },handler);
            Av1Video video=new Av1Video(()->new AssetFileDescriptor(
                    ParcelFileDescriptor.open(clip,ParcelFileDescriptor.MODE_READ_ONLY),0,clip.length()),
                    handler,sink.getSurface(),1,0,this,true);
            try{
                video.start();
                check(opened.await(6,TimeUnit.SECONDS),"probe timeout");
                if(!av1){
                    check(failed&&!ready&&!video.matched,"non-AV1 must use VLC");
                    System.out.println("PASS AVC delegated to VLC");
                    return;
                }
                check(ready&&!failed&&video.matched&&video.hasAudio==audio,"AV1 track/hardware");
                video.play(true,1f);
                // Exercise native-style lookahead on MP4 and unshifted MKV
                // startup, then switch both paths across pause and seek.
                int lead=audio&&video.orderedSurface?53_333:0;
                video.setMotionLeadUs(lead);
                long start=System.nanoTime();
                while(frames.get()<25&&System.nanoTime()-start<3_000_000_000L)Thread.sleep(10);
                check(frames.get()>=25,"no continuous AV1 Surface frames");
                check(first.get()>=0&&first.get()<150_000,"missing opening GOP pts="+first.get());
                long ahead=pts.get()-video.positionMs()*1_000;
                check(ahead<lead+12_000,"AV1 release exceeded the requested lead and scheduling tolerance: "+ahead);
                if(lead>0)check(ahead>0,"no AV1 stereo lookahead: "+ahead);
                video.play(false,1f);
                Thread.sleep(120);
                int paused=frames.get();
                Thread.sleep(200);
                check(frames.get()==paused,"pause did not hold");
                video.seek(5100);
                video.play(true,1.5f);
                Thread.sleep(850);
                long forward=pts.get();
                check(forward>=5_100_000&&forward<7_000_000,"forward seek pts="+forward);
                video.seek(800);
                video.play(true,1f);
                if(video.orderedSurface)video.setMotionLeadUs(53_333);
                Thread.sleep(720);
                long back=pts.get();
                check(back>=800_000&&back<2_000_000,"backward seek pts="+back);
                video.setMotionLeadUs(0);
                Thread.sleep(160);
                check(pts.get()>back,"output stalled when lookahead stopped");
                check(!failed,"unexpected software fallback");
                System.out.println("PASS AV1 codec="+video.name+" audioTrack="+audio+" firstUs="+first+" frames="+frames+
                        " paused="+paused+" forwardUs="+forward+" backUs="+back+" aheadUs="+ahead+" leadUs="+lead);
            }finally{video.close();}
        }
    }
    public static void main(String[] args)throws Exception{
        HandlerThread thread=new HandlerThread("Av1Test");
        thread.start();
        try{
            Handler handler=new Handler(thread.getLooper());
            new Av1DeviceTest().run(handler,args[0],false,true);
            new Av1DeviceTest().run(handler,args[1],true,true);
            new Av1DeviceTest().run(handler,args[2],true,false);
        }catch(Throwable e){
            e.printStackTrace();
            System.exit(1);
        }finally{thread.quitSafely();}
    }
}
