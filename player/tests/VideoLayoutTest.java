package dev.pilivr.zipplayer;

final class VideoLayoutTest {
    static int tested;
    private static void check(int w,int h,int sn,int sd,int sourceW,int sourceH,
                              int visibleW,int visibleH,double expected){
        VideoLayout layout=VideoLayout.resolve(w,h,sn,sd,sourceW,sourceH);
        if(layout==null || layout.width!=visibleW || layout.height!=visibleH ||
                Math.abs(layout.aspect-expected)>.00001)
            throw new AssertionError("Layout "+w+"x"+h+" from "+sourceW+"x"+sourceH+
                    " SAR "+sn+"/"+sd+" expected "+visibleW+"x"+visibleH+" aspect "+expected);
        tested++;
    }
    public static void main(String[] args){
        // Alternate the track and buffer dimensions in the order seen on the PICO.
        // 640/639 (and its inverse) reproduces the observed display aspect in the trace.
        check(852,480,640,639,852,480,852,480,16./9);
        check(864,480,1,1,852,480,852,480,852./480);
        check(852,480,640,639,852,480,852,480,16./9);
        check(864,480,640,639,852,480,852,480,16./9);
        check(480,864,1,1,480,852,480,852,480./852);
        check(480,852,639,640,480,852,480,852,9./16);
        check(480,864,639,640,480,852,480,852,9./16);

        check(864,480,1,1,864,480,864,480,1.8);
        check(864,480,0,0,0,0,864,480,1.8);
        check(864,480,1,1,852,360,864,480,1.8);
        check(854,480,1,1,852,480,854,480,854./480);
        check(1280,720,0,0,852,480,1280,720,16./9);
        check(480,864,0,1,852,480,480,864,480./864);
        check(1920,1088,1,1,0,0,1920,1080,16./9);
        check(1920,1088,1,1,1920,1080,1920,1080,16./9);
        check(1920,1080,1,1,0,0,1920,1080,16./9);
        check(1920,816,1,1,0,0,1920,816,1920./816);
        check(720,576,16,15,720,576,720,576,4./3);
        if(VideoLayout.resolve(0,480,1,1,852,480)!=null ||
                VideoLayout.resolve(852,-1,1,1,852,480)!=null)
            throw new AssertionError("Transient empty layouts must be ignored");
        System.out.println("Video layout: "+tested+" source, crop and aspect checks plus empty buffers passed.");
    }
}
