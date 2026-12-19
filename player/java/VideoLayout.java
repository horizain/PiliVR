package dev.pilivr.zipplayer;

// MediaCodec may report its buffer's aligned dimensions after VLC already
// supplied the visible rectangle. SurfaceTexture handles the actual crop.
// Size the quad and HUD from the rendition, applying pixel aspect only once.
final class VideoLayout {
    final int width,height;
    final float aspect;

    private VideoLayout(int w,int h,int sn,int sd){
        width=w;
        height=h;
        aspect=(float)w/h*(sn>0 && sd>0?(float)sn/sd:1f);
    }
    private static boolean fits(int actual,int visible){
        return visible>0 && (actual==visible || (actual%16==0 && actual>visible && actual-visible<16));
    }
    static VideoLayout resolve(int w,int h,int sn,int sd,int trackW,int trackH){
        if(w<=0 || h<=0)return null;
        // Both axes must agree. A different rendition or orientation wins
        // over stale metadata, and a real 864-pixel source stays 864.
        if(fits(w,trackW) && fits(h,trackH)){
            w=trackW;
            h=trackH;
        }
        if(w==1920 && h==1088)h=1080;
        return new VideoLayout(w,h,sn,sd);
    }
}
