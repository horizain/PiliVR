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
