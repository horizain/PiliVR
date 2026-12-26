package dev.pilivr.zipplayer;

import java.nio.ByteBuffer;

final class Av1Sample {
    // Some Android Matroska extractors prepend CodecPrivate (av1C) to a
    // sync sample. Its marker/version byte cannot start a valid AV1 OBU.
    // Two adjacent sequence headers can make the QTI decoder skip a GOP.
    // Prefer the in-band header, but retain a lone configuration header.
    static int offset(ByteBuffer sample,int size){
        if(size<=4||(sample.get(0)&255)!=0x81)return 0;
        int header=sample.get(4)&255;
        if((header&0xfb)!=0x0a)return 4; // sequence header, explicit OBU size
        int p=(header&4)==0?5:6;
        long bytes=0;
        for(int shift=0;p<size&&shift<56;shift+=7){
            int b=sample.get(p++)&255;
            bytes|=(long)(b&127)<<shift;
            if((b&128)!=0)continue;
            if(bytes>0&&bytes<size-p){
                int next=p+(int)bytes;
                if((sample.get(next)&0xfb)==0x0a)return next;
            }
            break;
        }
        return 4;
    }
}
