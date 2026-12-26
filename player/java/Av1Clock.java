package dev.pilivr.zipplayer;

// Video timestamps and the audio player's clock are both in media microseconds.
// VLC reports coarse position events. Interpolate between them, without resetting
// frame pacing on every event. The decoder owns the lock around these calls.
final class Av1Clock {
    private long mediaUs, anchorUs, seekAtUs, lastAudioUs;
    private boolean seeking, running, following;
    private float speed=1f;

    long position(long nowUs){
        if(!running)return mediaUs;
        // A stalled audio source must not let video run off on its own.
        if(following)nowUs=Math.min(nowUs,lastAudioUs+850_000);
        return mediaUs+Math.round(Math.max(0,nowUs-anchorUs)*(double)speed);
    }
    void play(boolean run,float rate,long nowUs){
        mediaUs=position(nowUs);
        anchorUs=nowUs;
        if(run&&!running)lastAudioUs=nowUs;
        speed=rate;
        running=run;
    }
    void seek(long targetUs,long nowUs){
        mediaUs=Math.max(0,targetUs);
        seekAtUs=anchorUs=lastAudioUs=nowUs;
        seeking=true;
        following=false;
    }
    void audio(long sampleUs,long nowUs){
        if(!running||sampleUs<0)return;
        long predicted=position(nowUs),error=sampleUs-predicted;
        // TimeChanged from the abandoned GOP can still be queued after setTime.
        if(seeking&&nowUs-seekAtUs<1_200_000&&Math.abs(error)>700_000)return;
        boolean reset=!following||Math.abs(error)>180_000;
        mediaUs=reset?sampleUs:predicted+Math.max(-5_000,Math.min(5_000,error/4));
        anchorUs=lastAudioUs=nowUs;
        following=true;
        seeking=false;
    }
    long waitUs(long ptsUs,long nowUs){
        return Math.round((ptsUs-position(nowUs))/(double)speed);
    }
}
