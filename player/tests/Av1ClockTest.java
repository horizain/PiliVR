package dev.pilivr.zipplayer;

import java.nio.ByteBuffer;

final class Av1ClockTest {
    static void check(long actual,long expected,String what){
        if(actual!=expected)throw new AssertionError(what+": "+actual+" != "+expected);
    }
    public static void main(String[] args){
        Av1Clock clock=new Av1Clock();
        clock.seek(9_000_000,100_000);
        clock.play(true,1f,200_000);
        check(clock.position(315_000),9_115_000,"resume from saved time");
        clock.audio(0,320_000);
        check(clock.position(320_000),9_120_000,"ignore old audio");
        clock.audio(9_140_000,350_000);
        check(clock.position(400_000),9_190_000,"first audio timestamp");
        clock.audio(9_360_000,600_000);
        check(clock.position(600_000),9_385_000,"bounded clock correction");
        clock.play(false,1f,620_000);
        clock.audio(9_700_000,900_000);
        check(clock.position(5_000_000),9_405_000,"pause");
        clock.seek(500_000,5_000_000);
        clock.play(true,2f,5_010_000);
        clock.audio(9_405_000,5_015_000);
        check(clock.waitUs(700_000,5_060_000),50_000,"double speed after backwards seek");
        clock.audio(800_000,5_160_000);
        check(clock.position(8_000_000),2_500_000,"audio stall");
        clock.audio(900_000,8_000_000);
        check(clock.position(8_020_000),940_000,"resynchronize after buffering");
        Av1Clock silent=new Av1Clock();
        silent.seek(0,0);
        silent.play(true,.5f,0);
        check(silent.position(10_000_000),5_000_000,"video-only file");
        Av1Clock motion=new Av1Clock();
        motion.seek(0,0);
        motion.play(true,1f,0);
        motion.released(0,60_000);
        check(motion.motionWaitUs(33_333,60_000),29_999,"cold decoder catch-up spacing");
        check(motion.motionWaitUs(33_333,140_000),-106_667,"late-frame guard");
        check(motion.motionWaitUs(16_667,60_000),-43_333,"high fps unmodified");
        motion.released(33_333,90_000);
        check(motion.motionWaitUs(66_667,120_000),0,"second paced frame");
        motion.seek(66_667,91_000);
        check(motion.motionWaitUs(66_667,91_000),0,"clear handoff on seek");
        motion.released(66_667,91_000);
        motion.play(false,1f,92_000);
        motion.play(true,1f,93_000);
        check(motion.motionWaitUs(100_000,93_000),32_333,"resume from audio clock");
        motion.play(true,2f,93_000);
        check(motion.motionWaitUs(100_000,93_000),16_167,"playback speed change");
        check(motion.motionWaitUs(100_000,93_000,33_333),16_167,"no lead at other speeds");
        Av1Clock staged=new Av1Clock();
        staged.play(true,1f,0);
        check(staged.motionWaitUs(33_333,0,33_333),33_333,"no lead before first output");
        staged.released(33_333,0);
        check(staged.motionWaitUs(66_666,33_333,33_333),0,"release next frame for depth");
        check(staged.motionWaitUs(66_666,33_333,53_333),-3_334,"limit handoff during initial lead");
        staged.released(66_666,13_333);
        check(staged.motionWaitUs(99_999,46_666,53_333),0,"compensate bounded display reserve");
        check(staged.motionWaitUs(99_999,46_666,99_000),0,"cap display reserve");
        staged.released(33_333,0);
        check(staged.motionWaitUs(66_666,33_333,0),33_333,"return to ordinary scheduling");
        check(staged.motionWaitUs(66_666,150_000,33_333),-100_000,"lead cannot create late drops");
        check(staged.motionWaitUs(66_666,170_000,33_333),-103_334,"genuinely late frame");
        check(staged.motionWaitUs(166_666,33_333,33_333),133_333,"no lead across PTS gap");
        check(staged.position(33_333),33_333,"unchanged audio time");
        ByteBuffer sample=ByteBuffer.allocate(160);
        sample.put(0,(byte)0x0a);
        check(Av1Sample.offset(sample,145),0,"ordinary MP4 sample");
        sample.put(0,(byte)0x81).put(4,(byte)0x0a).put(5,(byte)11);
        check(Av1Sample.offset(sample,50),4,"retain an unpaired sequence header");
        sample.put(17,(byte)0x0a);
        check(Av1Sample.offset(sample,50),17,"prefer in-band sequence header");
        check(Av1Sample.offset(sample,17),4,"do not read past sample");
        sample.put(5,(byte)0x86).put(6,(byte)1).put(141,(byte)0x0a);
        check(Av1Sample.offset(sample,150),141,"multi-byte OBU size");
        for(int i=5;i<=12;i++)sample.put(i,(byte)0xff);
        check(Av1Sample.offset(sample,150),4,"unterminated OBU size");
        System.out.println("PASS AV1 clock, seek, pause, rate, audio stall, silent playback and sample headers");
    }
}
