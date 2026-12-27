package dev.pilivr.zipplayer;

// Distances use tenths of a metre. The three eye sizes are independent of ZipDepth.
final class ScreenSettings {
    static final int[] EYES={1920,2400,2880};
    static final int[] RATES={0,72,90};
    static final int WIDTH_MIN=32,WIDTH_MAX=72,DIST_MIN=22,DIST_MAX=50;
    static final int TRACK_L=467,TRACK_R=1131;
    int eye,width,distance,playbackHz;
    ScreenSettings(){reset();}
    ScreenSettings(int eye,int width,int distance){
        this(eye,width,distance,0);
    }
    ScreenSettings(int eye,int width,int distance,int playbackHz){
        this.eye=eye==1920||eye==2880?eye:2400;
        this.width=clamp(width,WIDTH_MIN,WIDTH_MAX);
        this.distance=clamp(distance,DIST_MIN,DIST_MAX);
        this.playbackHz=playbackHz==72||playbackHz==90?playbackHz:0;
    }
    ScreenSettings copy(){return new ScreenSettings(eye,width,distance,playbackHz);}
    void reset(){eye=2400;width=52;distance=31;playbackHz=0;}
    static int clamp(int value,int low,int high){return Math.max(low,Math.min(high,value));}
    int angle(){return (int)Math.round(Math.toDegrees(2*Math.atan(.5*width/distance)));}
    void adjust(int row,int step){
        if(row==0)eye=EYES[clamp((eye-1920)/480+step,0,2)];
        if(row==1)width=clamp(width+2*step,WIDTH_MIN,WIDTH_MAX);
        if(row==2)distance=clamp(distance+step,DIST_MIN,DIST_MAX);
        if(row==3)playbackHz=RATES[clamp((playbackHz==0?0:playbackHz==72?1:2)+step,0,2)];
    }
    float position(int row){
        return row==1?(width-WIDTH_MIN)/(float)(WIDTH_MAX-WIDTH_MIN):(distance-DIST_MIN)/(float)(DIST_MAX-DIST_MIN);
    }
    void slide(int row,int x){
        float f=(clamp(x,TRACK_L,TRACK_R)-TRACK_L)/(float)(TRACK_R-TRACK_L);
        if(row==1)width=WIDTH_MIN+2*Math.round(f*(WIDTH_MAX-WIDTH_MIN)/2);
        if(row==2)distance=DIST_MIN+Math.round(f*(DIST_MAX-DIST_MIN));
    }
}
