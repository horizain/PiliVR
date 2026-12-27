package dev.pilivr.zipplayer;

// Video timestamps and the audio player's clock are both in media microseconds.
// VLC reports coarse position events. Interpolate between them, without resetting
// frame pacing on every event. The decoder owns the lock around these calls.
final class Av1Clock {
    private long mediaUs, anchorUs, seekAtUs, lastAudioUs;
    private long releasedPtsUs=-1, releasedAtUs;
    private boolean seeking, running, following;
    private float speed=1f;

    long position(long nowUs){
        if(!running)return mediaUs;
        // A stalled audio source must not let video run off on its own.
        if(following)nowUs=Math.min(nowUs,lastAudioUs+850_000);
        return mediaUs+Math.round(Math.max(0,nowUs-anchorUs)*(double)speed);
    }
    void play(boolean run,float rate,long nowUs){
        if(!run||speed!=rate)releasedPtsUs=-1;
        mediaUs=position(nowUs);
        anchorUs=nowUs;
        if(run&&!running)lastAudioUs=nowUs;
        speed=rate;
        running=run;
    }
    void seek(long targetUs,long nowUs){
        releasedPtsUs=-1;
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
    void released(long ptsUs,long nowUs){
        releasedPtsUs=ptsUs;
        releasedAtUs=nowUs;
    }
    // A cold decoder can be several frames behind at its first output. A
    // short catch-up interval protects SurfaceTexture without moving the audio
    // clock or defeating the existing 100 ms late-frame discard.
    long motionWaitUs(long ptsUs,long nowUs){
        return motionWaitUs(ptsUs,nowUs,0);
    }
    long motionWaitUs(long ptsUs,long nowUs,int leadUs){
        long audioWait=waitUs(ptsUs,nowUs);
        long delta=ptsUs-releasedPtsUs;
        if(releasedPtsUs<0||delta<29_000||delta>46_000||speed!=1f||audioWait<-100_000)
            return audioWait;
        // The ordered video worker can hold one input for matching depth
        // and the XR thread can reserve up to 20 ms for the stereo copy.
        // The late-frame decision above always uses the real audio deadline.
        long paced=audioWait-Math.max(0L,Math.min(delta+20_000L,leadUs));
        return Math.max(Math.max(-100_000L,paced),releasedAtUs+delta*9/10-nowUs);
    }
}
