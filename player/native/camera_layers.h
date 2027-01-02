#pragma once
#include "camera_shaders.h"
#ifdef PILI_HYBRID_518
#include "camera_warp.h"
#endif
#include "stereo_projector.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pilivr {

struct CameraInput {
    GLuint rgb=0,depth=0;
    int width=0,height=0,depthW=0,depthH=0;
    int64_t pts=-1;
    uint64_t version=0;
    bool cut=false;
    GLuint overlay=0;
    std::array<float,4> active{0.f,0.f,1.f,1.f};
    bool interpolating=false;
    bool captionOnly=false;
};

class CameraLayers {
    // 960 -> 480 -> ... -> 15. Keep the true observations apart from all
    // levels of inferred colour, including the full-size completed layer.
    static constexpr int maxLevels=7;
    struct Level {int w=0,h=0;GLuint down=0,up=0;};
    std::array<Level,maxLevels> image{};
    int levels=0;
    GLuint observations[2]{},pending[2]{},field=0,coarse=0,interior=0,front=0,fit=0;
    // A midpoint can borrow the spare observation slot. Its registration
    // must never advance the real history.
    static constexpr GLsizeiptr referenceBytes=32+128*32,fitBytes=referenceBytes+13*13*8;
    GLuint scratchFit=0,drawFit=0;
    GLuint pBounds=0,pExtend=0,pStabilize=0,pMatte=0,pSearch=0,pRegister=0,pObserve=0,pPull=0,pPush=0,pEyes=0;
    int slot=0;
    int W=0,H=0,w=0,h=0;
    bool failed=false;
#ifdef PILI_HYBRID_518
    // The physical surface is independent of the preset, eye and pose.
    // prepare() advances it once per real picture, draw() only samples it.
    struct Warp {
        GLuint horizontal=0,support=0,envelope=0,temporal=0;
        GLuint surface=0,scratch=0,history[2]{},intermediate=0,current=0;
        bool historyValid=false;
        // Frame-rate conversion can send one exposure at several timestamps.
        // Compare with the last picture that built the surface, not the last
        // sample received, so small changes cannot accumulate unnoticed.
        std::vector<uint8_t> reference;
        std::array<float,4> referenceRect{};
        bool repeated(const CameraInput& frame,const std::vector<uint8_t>& rgba,bool valid){
            if(rgba.size()!=4u*frame.depthW*frame.depthH){
                reference.clear();
                return false;
            }
            // Sample the emitted guide (already on the CPU). One code value
            // RMS per colour channel allows for rounding after compression.
            constexpr size_t stride=16*4;
            const size_t count=(rgba.size()+stride-1)/stride;
            if(valid && referenceRect==frame.active && reference.size()==3*count){
                size_t energy=0;
                for(size_t i=0;i<count && energy<=3*count;++i){
                    for(int c=0;c<3;++c){
                        const int d=int(rgba[stride*i+c])-reference[3*i+c];
                        energy+=d*d;
                    }
                }
                if(energy<=3*count)return true;
            }
            referenceRect=frame.active;
            reference.resize(3*count);
            for(size_t i=0;i<count;++i)
                for(int c=0;c<3;++c)reference[3*i+c]=rgba[stride*i+c];
            return false;
        }
        bool compile(){
            auto cs=DisparityGpu::compileCompute;
            horizontal=cs(camera::warpHorizontal,"camera horizontal",nullptr);
            support=cs(camera::warpSupport,"camera surface support",nullptr);
            envelope=cs(camera::warpEnvelope,"camera surface envelope",nullptr);
            temporal=cs(camera::warpTemporal,"camera temporal",nullptr);
            return horizontal && support && envelope && temporal;
        }
        void release(){
            for(auto id:{horizontal,support,envelope,temporal})
                if(id)glDeleteProgram(id);
            horizontal=support=envelope=temporal=0;
        }
        bool allocate(int w,int h){
            for(auto dst:{&surface,&scratch,&history[0],&history[1]})
                if(!(*dst=make(w/2,h/2,GL_RGBA16F)))return false;
            return true;
        }
        void clear(){
            glDeleteTextures(1,&surface);
            glDeleteTextures(1,&scratch);
            glDeleteTextures(1,&intermediate);
            glDeleteTextures(2,history);
            surface=scratch=intermediate=current=history[0]=history[1]=0;
            historyValid=false;
            reference.clear();
        }
        void prepare(const CameraInput& frame,float elapsed,bool midpoint,
                     const std::vector<uint8_t>& guide){
            // A synthetic picture can read the last observation, but must
            // not replace its timestamp, guide, display map or history.
            // HUD and caption masks are local to the current material.
            // Their presence must not discard history for the whole frame.
            if(!historyValid || elapsed>.085f)elapsed=0.f;
            GLuint& target=midpoint?intermediate:surface;
            if(!midpoint && repeated(frame,guide,elapsed>0.f)){
                current=surface;
                return;
            }
            const int nx=(frame.depthW/2+7)/8,ny=(frame.depthH/2+7)/8;
            auto output=[](GLuint tex){
                glBindImageTexture(1,tex,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            };
            bind(0,frame.depth);
            bind(1,frame.rgb);
            glUseProgram(horizontal);
            glUniform4fv(0,1,frame.active.data());
            write(target,nx,ny,GL_RGBA16F);
            glUseProgram(support);
            bind(0,target);
            write(scratch,nx,ny,GL_RGBA16F);
            // Both vertical sweeps use the same cost per link. The first
            // keeps a narrow object from bending the line next to it. The
            // second keeps horizontal propagation from undoing that work.
            glUseProgram(envelope);
            bind(0,scratch);
            glUniform1i(0,0);
            write(target,nx,ny,GL_RGBA16F);
            bind(0,target);
            glUniform1i(0,1);
            write(scratch,nx,ny,GL_RGBA16F);
            bind(0,scratch);
            glUniform1i(0,0);
            write(target,nx,ny,GL_RGBA16F);
            glUseProgram(temporal);
            bind(0,target);bind(1,frame.rgb);bind(2,history[0]);
            glUniform4fv(0,1,frame.active.data());
            glUniform1f(1,elapsed);
            output(history[1]);
            write(scratch,nx,ny,GL_RGBA16F);
            output(0);
            if(!midpoint){
                std::swap(history[0],history[1]);
                historyValid=true;
            }
            // Keep the projection constraint out of history. It belongs to
            // the displayed surface only, like the one-picture transient.
            glUseProgram(envelope);
            bind(0,scratch);
            glUniform1i(0,3);
            write(target,nx,ny,GL_RGBA16F);
            bind(0,target);
            glUniform1i(0,2);
            write(scratch,nx,ny,GL_RGBA16F);
            std::swap(target,scratch);
            current=target;
        }
    } warp;
    GLuint pSurface=0;
    bool initSurface(){
        if(pSurface)return true;
        if(!warp.compile()){warp.release();return false;}
        std::string src=camera::eyes;
        src.insert(src.find('\n')+1,"#define PILI_CAMERA_SURFACE 1\n");
        pSurface=eyesProgram(src);
        if(!pSurface)warp.release();
        return pSurface!=0;
    }
#endif
    int64_t lastPts=-1;
    uint64_t version=0;
    GLuint source=0,map=0;
    std::array<float,4> activeRect{0.f,0.f,1.f,1.f};

    static GLuint compile(GLenum type,const char* src){
        GLuint shader=glCreateShader(type);
        glShaderSource(shader,1,&src,nullptr);
        glCompileShader(shader);
        GLint ok=0;
        glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        if(ok)return shader;
        char info[2048]{};
        glGetShaderInfoLog(shader,sizeof(info),nullptr,info);
        LOGE("CameraLayers shader: %s",info);
        glDeleteShader(shader);
        return 0;
    }
    static GLuint eyesProgram(std::string shader=camera::eyes){
        if(shader.empty())return 0;
        const std::string marker="// PILI PROJECTION MATH";
        shader.replace(shader.find(marker),marker.size(),StereoProjector::projectionMath);
        GLuint vs=compile(GL_VERTEX_SHADER,camera::vertex),fs=compile(GL_FRAGMENT_SHADER,shader.c_str());
        GLuint result=0;
        if(vs && fs){
            result=glCreateProgram();
            glAttachShader(result,vs);
            glAttachShader(result,fs);
            glLinkProgram(result);
            GLint ok=0;
            glGetProgramiv(result,GL_LINK_STATUS,&ok);
            if(!ok){
                char info[2048]{};
                glGetProgramInfoLog(result,sizeof(info),nullptr,info);
                LOGE("CameraLayers link: %s",info);
                glDeleteProgram(result);
                result=0;
            }
        }
        if(vs)glDeleteShader(vs);
        if(fs)glDeleteShader(fs);
        return result;
    }
    bool init(){
        if(failed)return false;
        if(pEyes)return true;
        auto cs=DisparityGpu::compileCompute;
        pBounds=cs(camera::bounds,"camera bounds",nullptr);
        pExtend=cs(camera::extend,"camera extend",nullptr);
        pStabilize=cs(camera::stabilize,"camera stabilize",nullptr);
        pMatte=cs(camera::matte,"camera matte",nullptr);
        pSearch=cs(camera::search,"camera search",nullptr);
        pRegister=cs(camera::registration,"camera registration",nullptr);
        pObserve=cs(camera::observe,"camera observations",nullptr);
        pPull=cs(camera::pull,"camera pull",nullptr);
        pPush=cs(camera::push,"camera push",nullptr);
        pEyes=eyesProgram();
        failed=!(pBounds && pExtend && pStabilize && pMatte && pSearch && pRegister && pObserve && pPull && pPush && pEyes);
        return !failed;
    }
    static void bind(int unit,GLuint tex){
        glActiveTexture(GL_TEXTURE0+unit);
        glBindTexture(GL_TEXTURE_2D,tex);
    }
    static GLuint make(int width,int height,GLenum format=GL_RGBA8){
        GLuint t=0;
        glGenTextures(1,&t);
        bind(0,t);
        glTexStorage2D(GL_TEXTURE_2D,1,format,width,height);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        return t;
    }
    void clearImages(){
        reset();
        glDeleteTextures(2,observations);
        glDeleteTextures(2,pending);
        glDeleteTextures(1,&field);
        glDeleteTextures(1,&coarse);
#ifdef PILI_HYBRID_518
        warp.clear();
#endif
        glDeleteTextures(1,&interior);
        glDeleteTextures(1,&front);
        glDeleteBuffers(1,&fit);
        glDeleteBuffers(1,&scratchFit);
        scratchFit=drawFit=0;
        for(auto& level:image){
            if(level.down)glDeleteTextures(1,&level.down);
            if(level.up)glDeleteTextures(1,&level.up);
            level={};
        }
        fit=field=coarse=interior=front=observations[0]=observations[1]=0;
        pending[0]=pending[1]=0;
        W=H=w=h=slot=levels=0;
    }
    bool allocate(const CameraInput& frame){
        if(W==frame.width && H==frame.height && w==frame.depthW && h==frame.depthH)return true;
        clearImages();
        W=frame.width;H=frame.height;w=frame.depthW;h=frame.depthH;
#ifdef PILI_HYBRID_518
        if(usesSurface(w)){
            // Do not allocate the full-resolution matte, background pyramid
            // or registration buffers for a continuous video.
            const bool ok=!(h%2) && h<=294 && initSurface() && warp.allocate(w,h);
            bind(0,0);
            if(glGetError()!=GL_NO_ERROR || !ok){
                LOGE("CameraLayers surface allocation failed");
                clearImages();
                return false;
            }
            LOGI("CameraLayers continuous rgb=%dx%d depth=%dx%d",W,H,w,h);
            return true;
        }
#endif
        if(!init()){clearImages();return false;}
        field=make(w,h,GL_RGBA16F);
        coarse=make(w,h,GL_RGBA16F);
        interior=make(w,h,GL_RGBA16F);
        front=make(W,H);
        int x=std::min(960,(W+1)/2),y=std::min(540,(H+1)/2);
        for(GLuint& t:observations)t=make(x,y);
        for(GLuint& t:pending)t=make(x,y);
        for(int i=0;i<maxLevels;++i){
            bool end=i+1==maxLevels || (x==1 && y==1);
            image[i]={x,y,i?make(x,y):0,end?0:make(x,y,GL_RGBA16F)};
            levels=i+1;
            if(end)break;
            x=(x+1)/2;y=(y+1)/2;
        }
        bind(0,0);
        // std430 Fit: phase and offset, 128 source anchors (position
        // and colour), then 13x13 score pairs. Draw reads the prefix.
        DisparityGpu::allocBuf(fit,fitBytes);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        const auto error=glGetError();
        failed=error!=GL_NO_ERROR || !fit || !field || !interior || !front || !pending[0] || !pending[1];
        if(failed){
            LOGE("CameraLayers allocation %dx%d failed 0x%x",W,H,error);
            clearImages();
        }else{
            LOGI("CameraLayers ready rgb=%dx%d depth=%dx%d background=%dx%d",W,H,w,h,image[0].w,image[0].h);
        }
        return !failed;
    }
    static void write(GLuint dest,int nx,int ny,GLenum type=GL_RGBA8){
        glBindImageTexture(0,dest,0,GL_FALSE,0,GL_WRITE_ONLY,type);
        glDispatchCompute(nx,ny,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
    static void store(GLuint dest,int width,int height){
        write(dest,(width+7)/8,(height+7)/8);
    }
    void fill(){
        glUseProgram(pPull);
        for(int i=1;i<levels;++i){
            bind(0,i==1?observations[slot]:image[i-1].down);
            store(image[i].down,image[i].w,image[i].h);
        }
        glUseProgram(pPush);
        bind(3,pending[slot]);
        bind(2,field);
        for(int i=levels-2;i>=0;--i){
            bind(0,i?image[i].down:observations[slot]);
            bind(1,i==levels-2?image[i+1].down:image[i+1].up);
            glUniform1i(0,i==0);
            write(image[i].up,(image[i].w+7)/8,(image[i].h+7)/8,GL_RGBA16F);
        }
    }
public:
    // A property of the selected depth model. Width and frame rate of the
    // decoded movie, captions, and motion cannot change it during playback.
    static constexpr bool usesSurface(int depthWidth){
#ifdef PILI_HYBRID_518
        return depthWidth==518;
#else
        (void)depthWidth;
        return false;
#endif
    }
    CameraLayers()=default;
    ~CameraLayers(){release();}
    CameraLayers(const CameraLayers&)=delete;
    CameraLayers& operator=(const CameraLayers&)=delete;
    // Compile on the owning GL thread before attaching the decoder. The
    // first frame still chooses the sizes and owns all history allocation.
    void prewarm(int width){
#ifdef PILI_HYBRID_518
        if(usesSurface(width)){initSurface();return;}
#else
        (void)width;
#endif
        init();
    }
    void reset(){
        lastPts=-1;source=map=0;version=0;
#ifdef PILI_HYBRID_518
        warp.historyValid=false;
        warp.current=0;
#endif
    }
    void release(){
        clearImages();
        for(GLuint id:{pBounds,pExtend,pStabilize,pMatte,pSearch,pRegister,pObserve,pPull,pPush,pEyes})
            if(id)glDeleteProgram(id);
        pBounds=pExtend=pStabilize=pMatte=pSearch=pRegister=pObserve=pPull=pPush=pEyes=0;
#ifdef PILI_HYBRID_518
        if(pSurface)glDeleteProgram(pSurface);
        pSurface=0;
        warp.release();
#endif
        failed=false;
    }
    bool matches(GLuint rgb,GLuint depth,uint64_t key)const{
        return source && source==rgb && map==depth && version==key;
    }
    // Can be checked before choosing a depth pipeline. A failed allocation
    // must never send a material-only depth map to the legacy scalar pass.
    bool available(const CameraInput& frame){
        return frame.rgb && frame.depth && frame.width>=4 && frame.height>=4 &&
               frame.depthW>=4 && frame.depthH>=4 && allocate(frame);
    }
    // available() allocates the representation before depth preparation.
    // Frame rate, HUD, cuts and motion never change the projection model.
    bool continuousMaterial(const CameraInput& frame)const{
#ifdef PILI_HYBRID_518
        return warp.surface && frame.depthW==w && frame.depthH==h &&
               frame.width==W && frame.height==H;
#else
        (void)frame;
        return false;
#endif
    }
    bool reserveMidpoint(){
#ifdef PILI_HYBRID_518
        if(warp.surface){
            if(warp.intermediate)return true;
            warp.intermediate=make(w/2,h/2,GL_RGBA16F);
            bind(0,0);
            if(glGetError()==GL_NO_ERROR && warp.intermediate)return true;
            glDeleteTextures(1,&warp.intermediate);
            warp.intermediate=0;
            return false;
        }
#endif
        if(scratchFit)return true;
        DisparityGpu::allocBuf(scratchFit,fitBytes);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        if(glGetError()==GL_NO_ERROR && scratchFit)return true;
        glDeleteBuffers(1,&scratchFit);
        scratchFit=0;
        return false;
    }
private:
    void geometry(const CameraInput& frame){
        // Physical camera depth (independent of convergence and eye pose).
        // The band covers the maximum comfort-limited displacement,
        // including tracked head motion, plus the reconstruction footprint.
        const int radius=std::clamp((w+24)/25+1,5,32);
        bind(0,frame.depth);
        bind(1,frame.rgb);
        glUseProgram(pBounds);
        glUniform1i(0,radius);
        write(coarse,(w+63)/64,h,GL_RGBA16F);
        glUseProgram(pExtend);
        bind(0,coarse);
        glUniform2i(0,radius,5);
        glUniform1i(1,1);
        write(field,(w+7)/8,(h+7)/8,GL_RGBA16F);
        bind(0,field);
        glUniform2i(0,2*radius,10);
        glUniform1i(1,0);
        write(coarse,(w+7)/8,(h+7)/8,GL_RGBA16F);
        bind(0,coarse);
        glUseProgram(pStabilize);
        glBindImageTexture(1,interior,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glUniform1i(0,radius);
        write(field,(w+7)/8,(h+7)/8,GL_RGBA16F);
        glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    }
public:
    bool prepare(const CameraInput& frame,bool midpoint=false,
                 [[maybe_unused]] const std::vector<uint8_t>& guide={}){
        if(!available(frame) || (midpoint && !reserveMidpoint())){reset();return false;}
        const bool reuse=!frame.cut && lastPts>=0 && frame.pts>lastPts && frame.pts-lastPts<=450000000;
        const float elapsed=reuse?float(frame.pts-lastPts)*1.e-9f:0.f;
#ifdef PILI_HYBRID_518
        if(warp.surface){
            warp.prepare(frame,elapsed,midpoint,guide);
            finish(frame,midpoint);
            return true;
        }
#endif
        const auto& bg=image[0];
        geometry(frame);
        glUseProgram(pMatte);
        bind(0,frame.rgb);
        bind(1,field);
        store(front,W,H);

        // Synthetic pictures can use the preceding real observations, but
        // their colours, motion anchors and age must never reach the next
        // source frame. Keep the registered reference at source cadence.
        drawFit=midpoint?scratchFit:fit;
        if(midpoint && reuse){
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            glBindBuffer(GL_COPY_READ_BUFFER,fit);
            glBindBuffer(GL_COPY_WRITE_BUFFER,drawFit);
            glCopyBufferSubData(GL_COPY_READ_BUFFER,GL_COPY_WRITE_BUFFER,0,0,referenceBytes);
            glBindBuffer(GL_COPY_READ_BUFFER,0);
            glBindBuffer(GL_COPY_WRITE_BUFFER,0);
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,drawFit);
        bind(1,frame.depth);
        bind(4,frame.overlay?frame.overlay:frame.depth);
        for(int pass=reuse?1:0;pass<=(reuse?2:0);++pass){
            if(pass){
                glUseProgram(pSearch);
                glUniform1i(0,pass==1);
                glUniform4fv(2,1,frame.active.data());
                glUniform1i(3,frame.overlay?1:0);
                const int side=pass==1?13:7;
                glDispatchCompute(side,side,1);
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
            glUseProgram(pRegister);
            glUniform4f(0,float(W),float(H),float(bg.w),float(bg.h));
            glUniform1i(1,pass);
            glUniform4fv(2,1,frame.active.data());
            glUniform1i(3,frame.overlay?1:0);
            glDispatchCompute(1,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT|GL_UNIFORM_BARRIER_BIT);
        }

        glUseProgram(pObserve);
        bind(1,observations[slot]);
        bind(2,front);
        bind(3,field);
        glUniform4fv(0,1,frame.active.data());
        glUniform1f(1,std::max(1.f/255.f,elapsed));
        glUniform1i(2,frame.overlay?1:0);
        bind(5,pending[slot]);
        slot^=1;
        glBindImageTexture(1,pending[slot],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        store(observations[slot],bg.w,bg.h);
        glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        fill();
        if(midpoint)slot^=1;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,0);
        finish(frame,midpoint);
        return true;
    }
private:
    void finish(const CameraInput& frame,bool midpoint){
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        for(int unit=5;unit>=0;--unit)bind(unit,0);
        if(!midpoint)lastPts=frame.pts;
        source=frame.rgb;map=frame.depth;version=frame.version;
        // Detection samples the depth grid. Only the detected bar edges
        // need a half-cell guard against rounding into the original bars.
        activeRect=frame.active;
        for(int axis=0;axis<2;++axis){
            const float guard=.5f/float(axis?h:w);
            if(activeRect[axis]>0.f)activeRect[axis]+=guard;
            if(activeRect[axis+2]<1.f)activeRect[axis+2]-=guard;
        }
    }

public:
    // The caller owns the render target. Raw RGB is used for the matte
    // regardless of whether a pre-sharpened source is available here.
    // Return whether this program already projected a protected caption.
    bool draw(GLuint rgb,int slotWidth,int height,int viewW,int viewH,
              const std::array<float,4>& crop,float shift,float conv,
              float hpX=0.f,float hpY=0.f,int edgeMode=0,float fadeStrength=.16f,
              const std::array<float,4>& caption={})const{
        bool protectedText=false;
#ifdef PILI_HYBRID_518
        if(warp.surface){
            glUseProgram(pSurface);
            bind(1,warp.current);
            glUniform4fv(6,1,caption.data());
            protectedText=caption[2]>caption[0];
        }else
#else
        (void)caption;
#endif
        {
            glUseProgram(pEyes);
            bind(1,field);bind(2,front);bind(3,image[0].up);bind(5,interior);
            glBindBufferBase(GL_UNIFORM_BUFFER,1,drawFit);
        }
        bind(0,rgb);bind(4,source);
        glUniform4fv(0,1,crop.data());
        glUniform4fv(5,1,activeRect.data());
        glUniform2f(2,hpX,std::clamp(hpY,-.25f*shift,.25f*shift));
        const float fade=edgeMode==1?std::clamp(fadeStrength/.16f,0.f,8.f):0.f;
        glUniform2f(3,std::max(.025f*fade,1.e-5f),std::max(.03f*fade,1.e-5f));
        for(int eye=0;eye<2;++eye){
            int x=eye*slotWidth+(slotWidth-viewW)/2,y=(height-viewH)/2;
            glViewport(x,y,viewW,viewH);
            glUniform4f(1,eye?shift:-shift,conv,shift,0.f);
            glUniform2f(4,float(x),float(y));
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glBindBufferBase(GL_UNIFORM_BUFFER,1,0);
        for(int unit=5;unit>=0;--unit)bind(unit,0);
        return protectedText;
    }
};

} // namespace pilivr
