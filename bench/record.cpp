// Export a playable sample from the exact same depth and rendering code.
// Encoding and PNG snapshots are intentionally separate from performance runs.
#include "processor.h"
#include "stereo.h"
#include <android/native_window.h>
#include <media/NdkMediaMuxer.h>

struct Recorder {
    Stereo& stereo;
    AMediaCodec* enc=nullptr;
    ANativeWindow* win=nullptr;
    EGLSurface out=EGL_NO_SURFACE;
    PFNEGLPRESENTATIONTIMEANDROIDPROC pts=nullptr;
    AMediaMuxer* mux=nullptr;
    ssize_t track=-1;
    int fd=-1,frames=0;

    explicit Recorder(Stereo& renderer):stereo(renderer){
        enc=AMediaCodec_createEncoderByType("video/avc");
        require(enc,"No AVC encoder");
        char* name=nullptr;
        if (AMediaCodec_getName(enc,&name)==AMEDIA_OK) {
            fprintf(stderr,"encoder=%s\n",name);
            AMediaCodec_releaseName(enc,name);
        }
        auto fmt=AMediaFormat_new();
        AMediaFormat_setString(fmt,"mime","video/avc");
        AMediaFormat_setInt32(fmt,"width",3840);
        AMediaFormat_setInt32(fmt,"height",1080);
        AMediaFormat_setInt32(fmt,"frame-rate",25);
        AMediaFormat_setInt32(fmt,"bitrate",32000000);
        AMediaFormat_setInt32(fmt,"i-frame-interval",1);
        AMediaFormat_setInt32(fmt,"color-format",0x7f000789);
        AMediaFormat_setInt32(fmt,"color-standard",1);
        AMediaFormat_setInt32(fmt,"color-range",2);
        AMediaFormat_setInt32(fmt,"color-transfer",3);
        AMediaFormat_setInt32(fmt,"max-bframes",0);
        auto ret=AMediaCodec_configure(enc,fmt,nullptr,nullptr,AMEDIACODEC_CONFIGURE_FLAG_ENCODE);
        AMediaFormat_delete(fmt);
        require(ret==AMEDIA_OK,"AVC encoder configure failed");
        require(AMediaCodec_createInputSurface(enc,&win)==AMEDIA_OK,"encoder window failed");
        require(AMediaCodec_start(enc)==AMEDIA_OK,"encoder start failed");
        out=eglCreateWindowSurface(stereo.display,stereo.config,win,nullptr);
        require(out!=EGL_NO_SURFACE && eglMakeCurrent(stereo.display,out,out,stereo.context),"encoder EGL failed");
        pts=(PFNEGLPRESENTATIONTIMEANDROIDPROC)eglGetProcAddress("eglPresentationTimeANDROID");
        require(pts,"missing EGL presentation time");
        fd=open("sample.mp4",O_CREAT | O_RDWR | O_TRUNC,0600);
        require(fd>=0,"cannot open sample file");
        mux=AMediaMuxer_new(fd,AMEDIAMUXER_OUTPUT_FORMAT_MPEG_4);
        require(mux,"muxer initialization failed");
    }
    void drain(bool final) {
        int wait=0;
        for (;;) {
            AMediaCodecBufferInfo info{};
            ssize_t id=AMediaCodec_dequeueOutputBuffer(enc,&info,final?10000:0);
            if (id==AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) {
                auto format=AMediaCodec_getOutputFormat(enc);
                track=AMediaMuxer_addTrack(mux,format);
                AMediaFormat_delete(format);
                require(track>=0 && AMediaMuxer_start(mux)==AMEDIA_OK,"muxer track failed");
            } else if (id>=0) {
                if (info.size>0 && !(info.flags&AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG)) {
                    size_t capacity=0;
                    auto* p=AMediaCodec_getOutputBuffer(enc,id,&capacity);
                    require(p && track>=0 && AMediaMuxer_writeSampleData(mux,track,p,&info)==AMEDIA_OK,
                            "muxer sample failed");
                    frames++;
                }
                AMediaCodec_releaseOutputBuffer(enc,id,false);
                if (info.flags&AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) return;
            } else if (!final) return;
            else require(++wait<500,"encoder timeout");
        }
    }
    void submit(int index) {
        drain(false);
        glBindFramebuffer(GL_READ_FRAMEBUFFER,stereo.fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,0);
        glBlitFramebuffer(0,0,3840,1080,0,1080,3840,0,GL_COLOR_BUFFER_BIT,GL_NEAREST);
        require(!glGetError(),"blit failed");
        require(pts(stereo.display,out,int64_t(index)*40000000LL) && eglSwapBuffers(stereo.display,out),
                "encoder swap failed");
        glBindFramebuffer(GL_FRAMEBUFFER,stereo.fbo);
    }
    void finish() {
        require(AMediaCodec_signalEndOfInputStream(enc)==AMEDIA_OK,"encoder EOS failed");
        drain(true);
        require(AMediaMuxer_stop(mux)==AMEDIA_OK,"muxer stop failed");
    }
    ~Recorder() {
        eglMakeCurrent(stereo.display,stereo.surface,stereo.surface,stereo.context);
        eglDestroySurface(stereo.display,out);
        AMediaCodec_stop(enc);
        AMediaCodec_delete(enc);
        ANativeWindow_release(win);
        AMediaMuxer_delete(mux);
        close(fd);
    }
};

int main(int argc,char**argv) try {
    require(argc>=5,"record model W H input1.mp4 ...");
    int w=atoi(argv[2]), h=atoi(argv[3]);
    Engine e("vk",argv[1],w,h,2);
    require(e.zip,"expect ZipDepth");
    Processor p(w,h);
    Stereo stereo(w,h,false,.015f,true);
    Recorder recorder(stereo);
    int index=0;
    for(int arg=4;arg<argc;arg++) {
        Decoder video(argv[arg]);
        int i=0;
        while(video.next()) {
            auto in=p.input(e,video);
            e.run(in,p.raw.data());
            p.post(i>0);
            stereo.render(video,p.dl.data());
            video.release();
            recorder.submit(index++);
            i++;
        }
        require(i==100,"incomplete source clip");
    }
    recorder.finish();
    printf("Encoded %d of %d full SBS frames\n",recorder.frames,index);
    require(recorder.frames==index,"encoder dropped frames");
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"ERROR: %s\n",e.what());
    return 2;
}
