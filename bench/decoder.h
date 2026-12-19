#pragma once
#include "engine.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <media/NdkMediaExtractor.h>
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaFormat.h>

// The probe only accepts 8-bit AVC, no B-frames, full-frame NV12 or I420.
// Reject opaque, tiled, or cropped buffers instead of measuring invalid frames.
struct Decoder {
    AMediaExtractor* ext = nullptr;
    AMediaCodec* codec = nullptr;
    AMediaFormat* format = nullptr;
    int fd=-1, w=0,h=0,stride=0,slice=0,color=0;
    bool eos=false;
    int64_t pts=0;
    ssize_t held=-1;
    uint8_t* data=nullptr;
    explicit Decoder(const char* path) {
        fd=open(path,O_RDONLY);
        struct stat st{};
        require(fd>=0 && fstat(fd,&st)==0,"open mp4 failed");
        ext=AMediaExtractor_new();
        require(AMediaExtractor_setDataSourceFd(ext,fd,0,st.st_size)==AMEDIA_OK,"setDataSourceFd failed");
        for (size_t i=0;i<AMediaExtractor_getTrackCount(ext);i++) {
            auto* f=AMediaExtractor_getTrackFormat(ext,i);
            const char* mime=nullptr;
            if (AMediaFormat_getString(f,AMEDIAFORMAT_KEY_MIME,&mime) && std::string(mime)=="video/avc") {
                require(AMediaExtractor_selectTrack(ext,i)==AMEDIA_OK,"select track failed");
                format=f;
                codec=AMediaCodec_createDecoderByType(mime);
                break;
            }
            AMediaFormat_delete(f);
        }
        require(codec && format,"no AVC decoder");
        char* name=nullptr;
        if (AMediaCodec_getName(codec,&name)==AMEDIA_OK) {
            fprintf(stderr,"decoder=%s\n",name);
            AMediaCodec_releaseName(codec,name);
        }
        AMediaFormat_setInt32(format,AMEDIAFORMAT_KEY_COLOR_FORMAT,21);
        require(AMediaCodec_configure(codec,format,nullptr,nullptr,0)==AMEDIA_OK,"configure failed");
        require(AMediaCodec_start(codec)==AMEDIA_OK,"start decoder failed");
    }
    void release() {
        if (held>=0) AMediaCodec_releaseOutputBuffer(codec,held,false);
        held=-1;
        data=nullptr;
    }
    ~Decoder() {
        release();
        if (codec) { AMediaCodec_stop(codec); AMediaCodec_delete(codec); }
        if (format) AMediaFormat_delete(format);
        if (ext) AMediaExtractor_delete(ext);
        if (fd>=0) close(fd);
    }
    void output_format() {
        auto* out=AMediaCodec_getOutputFormat(codec);
        fprintf(stderr,"format=%s\n",AMediaFormat_toString(out));
        AMediaFormat_getInt32(out,"width",&w);
        AMediaFormat_getInt32(out,"height",&h);
        AMediaFormat_getInt32(out,"stride",&stride);
        AMediaFormat_getInt32(out,"slice-height",&slice);
        AMediaFormat_getInt32(out,"color-format",&color);
        AMediaFormat_delete(out);
        if (stride==0) stride=w;
        if (slice==0) slice=h;
        require(w==1920 && h==1080 && stride>=w && slice>=h,"expected 1920x1080 frame");
        require(color==21 || color==19,"unexpected YUV color format");
    }
    bool next() {
        release();
        for (int attempt=0;attempt<1000;attempt++) {
            if (!eos) {
                ssize_t in=AMediaCodec_dequeueInputBuffer(codec,0);
                if (in>=0) {
                    size_t capacity=0;
                    uint8_t* dst=AMediaCodec_getInputBuffer(codec,in,&capacity);
                    ssize_t size=AMediaExtractor_readSampleData(ext,dst,capacity);
                    eos=(size<0);
                    int64_t t=eos?0:AMediaExtractor_getSampleTime(ext);
                    require(AMediaCodec_queueInputBuffer(codec,in,0,eos?0:size,t,
                           eos?AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM:0)==AMEDIA_OK,"queue failed");
                    if (!eos) AMediaExtractor_advance(ext);
                }
            }
            AMediaCodecBufferInfo info{};
            ssize_t out=AMediaCodec_dequeueOutputBuffer(codec,&info,1000);
            if (out==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) output_format();
            if (out<0) continue;
            held=out;
            if (!info.size) {
                release();
                if (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) return false;
                continue;
            }
            if (!w) output_format();
            size_t capacity=0;
            auto* ptr=AMediaCodec_getOutputBuffer(codec,out,&capacity);
            require(ptr && info.offset>=0 && capacity>=size_t(info.offset+stride*(slice+h/2)),
                    "short YUV buffer");
            data=ptr+info.offset;
            pts=info.presentationTimeUs;
            return true;
        }
        throw std::runtime_error("timeout waiting for decode");
    }
    const uint8_t* chroma() const {return data+stride*slice;}
    void nv12(uint8_t* dst) const {
        for(int y=0;y<h;y++) std::copy_n(data+y*stride,w,dst+w*y);
        dst+=w*h;
        for(int y=0;y<h/2;y++) {
            if (color==21) std::copy_n(chroma()+y*stride,w,dst+w*y);
            else for(int x=0;x<w/2;x++) {
                dst[y*w+2*x]=chroma()[y*stride/2+x];
                dst[y*w+2*x+1]=chroma()[stride*slice/4+y*stride/2+x];
            }
        }
    }
};
