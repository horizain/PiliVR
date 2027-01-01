#pragma once
#include "../native/camera_layers.h"

// Uses the production camera passes and the same pixel order as wavePixel.
namespace cameraTest {
using pilivr::CameraLayers;
inline std::vector<uint8_t> draw(CameraLayers& renderer,GLuint rgb,int width,int height,
                                 float shift,float conv,float headY=0.f,
                                 std::array<float,4> crop={0,0,1,1},int edgeMode=0){
    Target target(width*2,height);
    glDisable(GL_BLEND);
    renderer.draw(rgb,width,height,width,height,crop,shift,conv,0.f,headY,edgeMode);
    std::vector<uint8_t> rows(width*height*8);
    glReadPixels(0,0,width*2,height,GL_RGBA,GL_UNSIGNED_BYTE,rows.data());
    checkGl("camera eye readback");
    const int stride=8*width;
    for(int y=0;y<height/2;++y){
        std::swap_ranges(rows.begin()+y*stride,rows.begin()+(y+1)*stride,
                         rows.begin()+(height-1-y)*stride);
    }
    return rows;
}

inline void activeFrame(){
    // Depth extends across the bars at a bright vertical occlusion. The
    // detector sees one sample per four source pixels, missing the last
    // black row. Keep the dim bar and the embedded caption at zero disparity.
    constexpr int W=512,H=288,w=W/4,h=H/4;
    CameraLayers layers;
    const auto depth=layeredDepth(w,h,[](int x,int){return x<w/2?.50f:.94f;});
    for(bool pillar:{false,true}){
        const int bar=(pillar?W:H)/8+1;
        const int cut=pillar?W/16:0,outW=W-2*cut;
        const std::array<float,4> crop{float(cut)/W,0.f,float(outW)/W,1.f};
        const std::array<float,4> active=pillar?std::array<float,4>{.125f,0,.875f,1}
                                               :std::array<float,4>{0,.125f,1,.875f};
        auto outside=[&](int x,int y){return pillar?(x<bar || x>=W-bar):(y<bar || y>=H-bar);};
        std::vector<uint8_t> src(W*H*4,255);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            const bool caption=x>W/2-5 && x<W/2+6 && y>H-22 && y<H-15;
            const int shade=(pillar?x<W/2:y<H/2)?0:12;
            const int v=outside(x,y)?(caption?212:shade):(x<W/2?230:80);
            for(int c=0;c<3;++c)src[4*(y*W+x)+c]=uint8_t(v);
        }
        const auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
        require(layers.prepare({rgb,depth,W,H,w,h,0,1,true,0,active}),"bar prepare");
        for(float headY:{-.012f,.012f}){
            const auto out=draw(layers,rgb,outW,H,.0625f,.125f,headY,crop);
            int worst=0,count=0;
            for(int eye:{0,1})for(int y=0;y<H;++y)for(int x=cut;x<W-cut;++x){
                if(!outside(x,y))continue;
                auto px=wavePixel(out,outW,eye,x-cut,y);
                int error=0;
                for(int c=0;c<3;++c)error=std::max(error,std::abs(px[c]-src[4*(y*W+x)+c]));
                worst=std::max(worst,error);
                count+=error>1;
            }
            require(count==0,"bar leakage pixels="+std::to_string(count)+" max="+std::to_string(worst));
            require(wavePixel(out,outW,0,outW/2,H/2)[0]>wavePixel(out,outW,1,outW/2,H/2)[0]+80,
                    "active frame lost stereo separation");
        }
        // draw() can receive a separate sharpened texture. Its edge ringing
        // must not replace the decoded pixels, even with edge fading enabled.
        std::fill(src.begin(),src.end(),255);
        const auto sharp=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
        const auto faded=draw(layers,sharp,outW,H,.0625f,.125f,0.f,crop,1);
        for(int eye:{0,1}){
            const int x=pillar?outW-6:outW/2,y=pillar?H/2:H-4;
            const int a=faded[4*(y*2*outW+eye*outW+x)+3];
            const int grey=wavePixel(faded,outW,eye,x,y)[1];
            require(a>0 && a<255 && std::abs(grey*255-12*a)<=255,"bar fade or raw RGB lost");
        }
        require(layers.prepare({rgb,depth,W,H,w,h,33333333,2,false}),"full frame after bars");
        const auto full=draw(layers,sharp,W,H,.0625f,.125f);
        require(wavePixel(full,W,0,W/12,8)[0]>=254,"stale bar mask after the detector returned full");
        glDeleteTextures(1,&sharp);
        glDeleteTextures(1,&rgb);
    }
    glDeleteTextures(1,&depth);
    std::puts("PASS camera letterbox, caption, crop, pillarbox, vertical head motion, raw RGB and fade");
}

inline void registeredMotion(){
    // A coloured card covers a thin black stripe on a light, textured wall.
    // Motion changes the sampling phase. Use both directions, a 2D pan, an
    // ordinary frame drop, a cut and stale GL object identities.
    constexpr int W=1024,H=192,w=256,h=48;
    struct Shot {int dx;float shift,conv,zf,zb;};
    // No foreground/background classification by an absolute scene depth.
    // Include a low-contrast static background and fast non-grid pans.
    for(auto shot:std::array<Shot,5>{{
        {-1,.0390625f,.125f,.875f,.5f},{0,.0390625f,.125f,.875f,.5f},
        {1,.0390625f,.125f,.875f,.5f},{17,.0625f,.0625f,.640625f,.5f},
        {-21,.046875f,.265625f,.953125f,.703125f}
    }}){
        const int vx=shot.dx;
        const float shift=shot.shift,conv=shot.conv,zf=shot.zf,zb=shot.zb;
        const int frontShift=std::lround(W*shift*(zf-.5f-conv));
        const int wallShift=std::lround(W*shift*(.5f+conv-zb));
        CameraLayers layers;
        auto hash=[](int x,int y){
            unsigned n=unsigned((x+1024)/4)*314159u+unsigned((y+256)/3)*271828u;
            return 124+int(((n^(n>>3))*7919u>>20)%125);
        };
        std::vector<uint8_t> src(W*H*4);
        const double slope=-.25;
        int64_t pts=0;
        for(int f=0;f<=15;++f){
            const int dx=f*vx,dy=vx?f:0,line=W/2+dx;
            const bool cut=f==15;
            const int edge=line+(f<6?-22:2);
            auto end=[&](double y){return edge+slope*(y-H/2);};
            auto depth=layeredDepth(w,h,[&](int x,int y){
                const auto b=end((y+.5)*H/h-.5);
                double column=(x+.5)*W/w;
                return column>b-115. && column<b?zf:zb;
            });
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                int bg=std::abs(x-line)<55?(x>=line-5 && x<line && !cut?26:191):(vx?hash(x-dx,y-dy):191);
                double a=std::clamp(end(y)-x,0.,1.)-std::clamp(end(y)-115.-x,0.,1.);
                for(int c=0;c<3;c++){
                    int channel=c==2?212:40;
                    src[4*(y*W+x)+c]=uint8_t(std::lround(a*channel+(1.-a)*bg));
                }
                src[4*(y*W+x)+3]=255;
            }
            auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
            const auto key=uint64_t(f+1000);
            // A stationary camera still expires unobserved material.
            bool ageStep=vx==0 && f>=12;
            pts+=ageStep?380000000:(f==6?66666666:33333333);
            require(layers.prepare({rgb,depth,W,H,w,h,pts,key,cut}),"camera prepare");
            require(layers.matches(rgb,depth,key) && !layers.matches(rgb,depth,key+1),
                    "camera output reused after a depth write");
            checkGl("camera prepare");
            if(f>=6){
                auto out=draw(layers,rgb,W,H,shift,conv);
                // Camera-space wall stripe remains fixed relative to its background.
                const auto at=[&](int x,int y){return wavePixel(out,W,1,x,y);};
                const int y=H/2;
                int minimum=255;
                for(int x=line+wallShift-4;x<line+wallShift;++x)minimum=std::min(minimum,at(x,y)[1]);
                require((cut || (ageStep && f>=14))?minimum>=178:minimum<75,
                        "camera stripe lost or ghosted at vx="+std::to_string(vx)+
                        " frame="+std::to_string(f)+" min="+std::to_string(minimum));
                for(int eye:{0,1}){
                    auto chroma=[&](int x,int row){
                        auto p=wavePixel(out,W,eye,x,row);
                        return p[2]-p[0];
                    };
                    for(int j=y-7;j<=y+7;++j){
                        double body=end(j)+(eye?-frontShift:frontShift);
                        int x=int(body);
                        require(chroma(x-2,j)>160 && chroma(x+2,j)<10,"camera projection or vertical flip");
                    }
                }
                const auto wall=at(52,70);
                require(std::abs(wall[1]-(vx?hash(52-wallShift-dx,70-dy):191))<=2,"visible wall blurred or misregistered");
            }
            glDeleteTextures(1,&depth);glDeleteTextures(1,&rgb);
        }
        layers.reset();
        checkGl("camera reset");
    }
    std::printf("PASS camera layers, static wall, 2D pans to 21 px, relative depth, dropped input, observed stripe, cut and original RGB\n");
}

// A plane supplies no disocclusion band and no fresh colour cache samples.
// It must still be possible to register it, and a failed fit, a cut or a
// time discontinuity must not reapply any older transform.
inline void independentMotion(){
    constexpr int W=512,H=192,w=W/4,h=H/4;
    const auto depth=layeredDepth(w,h,[](int,int){return .71875f;});
    CameraLayers layers;
    std::vector<uint8_t> src(W*H*4,255);
    auto frame=[&](int ms,int value,bool cut,bool masked,bool want){
        std::fill(src.begin(),src.end(),uint8_t(value));
        auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
        pilivr::CameraInput in{rgb,depth,W,H,w,h,ms*1000000LL,uint64_t(ms),cut};
        if(masked)in.overlay=rgb;
        lastStorage0=0;
        require(layers.prepare(in) && lastStorage0,"camera motion reference");
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,lastStorage0);
        auto* fit=static_cast<const float*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,32,GL_MAP_READ_BIT));
        require(fit!=nullptr,"camera fit readback");
        const bool valid=fit[2]>.5f;
        const bool phase=fit[0]==0.f && fit[1]==0.f;
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
        glDeleteTextures(1,&rgb);
        require(valid==want && phase,"camera flat motion/reset at "+std::to_string(ms));
    };
    frame(0,188,true,false,false);
    frame(33,188,false,false,true);
    frame(66,13,false,false,false);    // no credible translation
    frame(99,13,false,false,true);     // use the new reference
    frame(132,13,true,false,false);
    frame(165,13,false,false,true);
    frame(616,13,false,false,false);   // >450 ms
    frame(600,13,false,false,false);   // seek backwards
    frame(633,13,false,true,false);    // current picture masked
    frame(666,13,false,false,false);   // previous picture masked
    frame(699,13,false,false,true);
    layers.reset();
    frame(732,13,false,false,false);
    glDeleteTextures(1,&depth);
    checkGl("independent camera motion");
    std::puts("PASS camera registration on a flat plane, bad fit, cut, seek, gap, overlays and reset");
}

inline void horizontalContour(){
    constexpr int W=768,H=384,w=192,h=96;
    constexpr float shift=.0625f,conv=.125f;
    std::vector<uint8_t> src(W*H*4,255);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        auto* c=src.data()+4*(y*W+x);
        c[0]=c[1]=uint8_t(y<H/2?188:25);
        c[2]=uint8_t(y<H/2?188:225);
    }
    const auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
    const auto depth=layeredDepth(w,h,[](int,int y){return y<h/2?.5f:.875f;});
    CameraLayers layers;
    require(layers.prepare({rgb,depth,W,H,w,h,10000000LL,42,true}),"horizontal contour prepare");
    for(float hp:{-.015625f,.015625f}){
        auto out=draw(layers,rgb,W,H,shift,conv,hp);
        for(int eye:{0,1})for(int x:{W/4,W/2,3*W/4}){
            int transitions=0;
            for(int y=H/2-18;y<H/2+18;++y){
                auto c=wavePixel(out,W,eye,x,y);
                auto next=wavePixel(out,W,eye,x,y+1);
                if(c[2]-c[1]<100 && next[2]-next[1]>=100)++transitions;
                float alpha=std::clamp(1.f+y-(H*.5f+hp*.25f*H),0.f,1.f);
                require(std::abs(c[1]-(188.f-163.f*alpha))<=3.f,"horizontal foreground split or wrong vertical pose");
            }
            require(transitions==1,"horizontal duplicate");
        }
    }
    glDeleteTextures(1,&depth);glDeleteTextures(1,&rgb);
    std::puts("PASS camera layers, horizontal contour and both directions of vertical parallax");
}

// In a cold, disoccluded strip the first visible material is the wall.
// A second, opposite-contrast stripe is close enough to pollute an
// isotropic pyramid. Keep it sharp in view, not in the occlusion. Include
// true zero (valid black), both directions and partial compute groups.
inline void coldContact(){
    constexpr int W=1032,H=132,w=W/4,h=H/4,edge=520;
    constexpr float shift=32.f/W,conv=.125f;
    CameraLayers layers;
    for(int eye:{0,1})for(int wall:{0,255}){
        auto mirror=[&](int x,int width){return eye?x:width-1-x;};
        std::vector<uint8_t> image(W*H*4,255);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            auto* c=image.data()+4*(y*W+mirror(x,W));
            if(x<edge){
                c[0]=180;c[1]=60;c[2]=30;
            }else{
                c[0]=c[1]=c[2]=uint8_t(x>=edge+9 && x<edge+17?255-wall:wall);
            }
        }
        auto depth=layeredDepth(w,h,[&](int x,int){
            return 4*mirror(x,w)<edge?.875f:.5f;
        });
        auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,image.data());
        require(layers.prepare({rgb,depth,W,H,w,h,0,1,true}),"cold contact prepare");
        auto out=draw(layers,rgb,W,H,shift,conv);
        for(int y:{1,H/2,H-2}){
            for(int x=edge-6;x<edge+22;++x){
                auto c=wavePixel(out,W,eye,mirror(x,W),y);
                // Far projection moves exactly four pixels in this view.
                int expected=x>=edge+13 && x<edge+21?255-wall:wall;
                for(int k=0;k<3;++k)require(std::abs(c[k]-expected)<=2,
                    "cold wall or stripe changed, eye "+std::to_string(eye)+
                    " wall "+std::to_string(wall)+" x "+std::to_string(x)+
                    " y "+std::to_string(y)+" got "+std::to_string(c[k]));
            }
        }
        glDeleteTextures(1,&depth);glDeleteTextures(1,&rgb);
    }
    checkGl("cold contact");
    std::puts("PASS camera cold wall, mirrored true black and white, nearby stripe, partial groups");
}

inline void singleSurface(){
    // No observed background exists on a constant plane. A smooth depth
    // ramp through convergence should retain the same crossing, even with
    // subpixel variation in the slope from row to row.
    constexpr int W=928,H=124,w=W/4,h=H/4;
    std::vector<uint8_t> image(W*H*4,255);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        auto* c=image.data()+4*(y*W+x);
        c[0]=c[1]=c[2]=x<W/2?215:20;
    }
    auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,image.data());
    CameraLayers layers;
    for(bool ramp:{false,true}){
        auto depth=layeredDepth(w,h,[&](int x,int y){
            float slope=ramp?.046875f+.002f*std::sin(.7f*y):0.f;
            return .625f+std::clamp(x+.5f-w*.5f,-4.f,4.f)*slope;
        });
        require(layers.prepare({rgb,depth,W,H,w,h,0,1,true}),"single surface prepare");
        auto out=draw(layers,rgb,W,H,32.f/W,.125f);
        for(int eye:{0,1})for(int y=1;y<H-1;++y){
            for(int x=W/2-20;x<W/2+20;++x){
                auto c=wavePixel(out,W,eye,x,y);
                require((c[1]>=118)==(x<W/2),"single surface split or shifted");
                if(!ramp)require(std::abs(c[1]-(x<W/2?215:20))<=1,"empty history polluted plane");
            }
        }
        glDeleteTextures(1,&depth);
    }
    glDeleteTextures(1,&rgb);
    checkGl("single surface");
    std::puts("PASS camera no background evidence and textured ramp through convergence");
}

// Two photographic features on a small foreground card. Local relief
// should not resize the card differently in the two eyes. A flat result
// would also have equal widths, so check the mean displacement as well.
inline void smallSubject(){
    constexpr int W=1024,H=128,w=W/4,h=H/4;
    constexpr float shift=.05f,conv=.125f,nearZ=.84375f;
    std::vector<uint8_t> src(W*H*4,255);
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        const int dx=std::abs(2*x+1-W);
        auto* c=src.data()+4*(y*W+x);
        c[0]=c[1]=c[2]=dx<112?80:185;
        if(std::abs(dx-32)<6)c[0]=235;
    }
    const GLuint rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
    CameraLayers layers;
    for(int sign:{-1,1}){
        GLuint map=layeredDepth(w,h,[&](int x,int){
            const float p=x+.5f-w/2;
            return std::abs(p)<14.f?nearZ+sign*.024f*std::sin(p*.39269908f):.5f;
        });
        require(layers.prepare({rgb,map,W,H,w,h,0,1,true}),"small subject prepare");
        const auto out=draw(layers,rgb,W,H,shift,conv);
        double widths[2]{},centres[2]{};
        for(int eye:{0,1})for(int side:{-1,1}){
            const int expected=W/2+side*16+(eye?-11:11);
            double total=0.,sum=0.;
            for(int x=expected-8;x<=expected+8;x++){
                auto c=wavePixel(out,W,eye,x,H/2);
                const double t=std::max(0,int(c[0])-int(c[1]));
                sum+=t*(x+.5);
                total+=t;
            }
            require(total>700,"missing feature on narrow foreground");
            widths[eye]+=side*sum/total;
            centres[eye]+=.5*sum/total;
        }
        const double disparity=centres[0]-centres[1];
        std::printf("camera small subject widths %.3f / %.3f disparity %.3f\n",widths[0],widths[1],disparity);
        require(std::abs(widths[0]-widths[1])<1.,"narrow subject stretched between eyes");
        require(std::abs(disparity-2.*W*shift*(nearZ-.5f-conv))<1.,"lost small subject depth");
        glDeleteTextures(1,&map);
    }
    glDeleteTextures(1,&rgb);
    checkGl("small subject");
}

// Feed the first extension pass a camera field with known plateau fits.
// A single bad row used to generate five horizontal teeth. The reverse
// failure was a split in a coherent silhouette halfway between good rows.
inline void spatialSupport(){
    constexpr int w=43,h=35,mid=h/2;
    const SurfacePixel pair{.5f,.8125f,.625f,1.f};
    std::vector<SurfacePixel> input(w*h,pair);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto& p=input[y*w+x];
        if(x<10)p[3]=(y==0 || y==mid || y==h-1)?1.f:0.f;
        else if(x<20)p[3]=std::abs(y-mid)<=5?0.f:1.f;
        else if(x<30)p[3]=(x==25 || x==29)?0.f:1.f;
        else if(x<33)p[3]=0.f;
        else if(y==mid)p[3]=0.f;
        else p[0]=.25f; // Only the near plateau agrees with the centre.
    }
    glActiveTexture(GL_TEXTURE0);
    const GLuint result=cameraMap(w,h),interior=cameraMap(w,h);
    auto run=[&](const char* shader,bool extend){
        GLuint program=DisparityGpu::compileCompute(shader,"camera spatial support");
        require(program!=0,"camera spatial shader");
        GLuint src=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,input.data());
        glUseProgram(program);
        if(extend){
            glUniform2i(0,22,5);
            glUniform1i(1,1);
        }else{
            glUniform1i(0,22);
            glBindImageTexture(1,interior,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        }
        glBindImageTexture(0,result,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        checkGl("spatial support images");
        glDispatchCompute((w+7)/8,(h+7)/8,1);
        auto out=readSurface(result,w,h);
        glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glDeleteTextures(1,&src);
        glUseProgram(0);
        glDeleteProgram(program);
        return out;
    };
    auto out=run(pilivr::camera::extend,true);
    for(int y=0;y<h;++y){
        require(out[y*w+4][3]==0.f,"isolated row propagated to camera field");
        require(out[y*w+15]==pair,"paired silhouette collapsed across scanlines");
        require(out[y*w+25]==pair,"single-column dropout in paired silhouette");
        require(out[y*w+29][3]==0.f,"one-sided evidence extended a silhouette");
    }
    require(out[mid*w+38][3]==0.f,"incompatible background promoted a ramp");
    // With independent weights the compatible far samples pulled R past G.
    std::fill(input.begin(),input.end(),SurfacePixel{.53125f,.8125f,.625f,1.f});
    input[mid*w]={.5f,.5f,.5f,.125f};
    input[mid*w+1]={.5f,.50390625f,.5f,.125f};
    out=run(pilivr::camera::stabilize,false);
    require(out[mid*w]==input[mid*w],"zero span reopened during stabilization");
    for(const auto& p:out)require(p[0]<=p[1],"camera depth order inverted");
    // A ripple on a foreground card should alter the interior lookup
    // without shifting either contour or modifying the coverage field.
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        const float fg=x==20?.84375f:.8125f;
        input[y*w+x]={.5f,fg,x>=10 && x<=30?fg:.5f,1.f};
    }
    out=run(pilivr::camera::stabilize,false);
    auto offset=readSurface(interior,w,h);
    require(offset[mid*w+20][0]<-.01f,"missing interior correction");
    for(int x:{9,10,30,31}){
        require(offset[mid*w+x]==SurfacePixel{},"interior correction crossed a silhouette");
        require(out[mid*w+x]==input[mid*w+x],"interior correction changed a silhouette");
    }
    // Remove one boundary, then put an incompatible surface inside it.
    // Neither configuration is a compact subject on a single plateau.
    for(int y=0;y<h;y++)for(int x=31;x<w;x++)input[y*w+x][2]=.8125f;
    run(pilivr::camera::stabilize,false);
    require(readSurface(interior,w,h)[mid*w+20]==SurfacePixel{},"open slope flattened");
    for(int y=0;y<h;y++){
        for(int x=31;x<w;x++)input[y*w+x][2]=.5f;
        input[y*w+25]={.5f,.96875f,.96875f,1.f};
    }
    run(pilivr::camera::stabilize,false);
    require(readSurface(interior,w,h)[mid*w+20]==SurfacePixel{},"unrelated foreground joined");
    glBindImageTexture(1,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    glDeleteTextures(1,&interior);
    glDeleteTextures(1,&result);
    checkGl("spatial support");
    std::puts("PASS camera spatial support, isolated rows, matched gaps and incompatible plateaux");
}

// A moving object across a trough must not pull the stationary edge
// towards it, even when the ray starts on the floor of the trough. Use
// both polarities, a mirrored layout and a slot spanning a group boundary.
inline void connectedSurfaces(){
    constexpr int w=131,h=9,c=64,row=h/2,at=row*w+c;
    GLuint result=0;
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1,&result);
    glBindTexture(GL_TEXTURE_2D,result);
    glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA16F,w,h);
    glBindImageTexture(0,result,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    GLuint bounds=DisparityGpu::compileCompute(pilivr::camera::bounds,"camera connected fit");
    GLuint extend=DisparityGpu::compileCompute(pilivr::camera::extend,"camera extension continuity");
    require(bounds && extend,"camera connectivity programs");
    glUseProgram(bounds);
    glUniform1i(0,22);
    glActiveTexture(GL_TEXTURE1);
    const std::vector<uint8_t> plain(w*h*4,127);
    GLuint rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,plain.data());
    glActiveTexture(GL_TEXTURE0);
    float worst=0;
    for(int sign:{-1,1})for(bool inverse:{false,true})for(int reach:{32,18,9,0}){
        const auto depth=layeredDepth(w,h,[&](int x,int){
            int j=(x-c)*sign;
            float d=j>0?.75f:j<=-reach?.9375f:.5f;
            if(!reach){
                // The two immediate lips agree. A third surface behind
                // another valley still must not enter at the symmetry axis.
                int r=std::abs(j);
                d=r>=10?.9375f:r>=7?.5f:r>=2?.75f:.5f;
            }
            return inverse?1.f-d:d;
        });
        glDispatchCompute((w+63)/64,h,1);
        const auto v=readSurface(result,w,h);
        for(int j=-3;j<=5;++j){
            const auto& s=v[at+sign*j];
            worst=std::max({worst,std::abs(s[0]-(inverse?.25f:.5f)),
                            std::abs(s[1]-(inverse?.5f:.75f)),1.f-s[3]});
        }
        glDeleteTextures(1,&depth);
    }
    // A depth overshoot in a sloped silhouette must not disconnect the
    // two actual plateaux. A true single-column feature must still
    // participate in the fit even if it cannot define the scan direction.
    for(int sign:{-1,1})for(bool inverse:{false,true})for(bool thin:{false,true}){
        auto depth=layeredDepth(w,h,[&](int x,int){
            const int j=(x-c)*sign;
            const float ramp=j<0?.5f:j==0?.8125f:j==1?.6875f:j==2?.75f:.875f;
            const float d=thin?(j==0?.875f:.5f):ramp;
            return inverse?1.f-d:d;
        });
        glDispatchCompute((w+63)/64,h,1);
        const auto p=readSurface(result,w,h)[at+(thin?0:4*sign)];
        glDeleteTextures(1,&depth);
        const float lo=inverse?1.f-p[1]:p[0],hi=inverse?1.f-p[0]:p[1];
        require(lo<.56f && hi>.82f && p[2]==(inverse?.125f:.875f),
                "camera lost an actual plateau or filtered physical depth");
    }
    // A sustained dip within one lip can cross the onset before the
    // actual edge. A real return across the centre must still hide the
    // third surface, also when the overall scene has lower contrast.
    for(int sign:{-1,1})for(bool inverse:{false,true}){
        auto fit=[&](auto profile){
            auto depth=layeredDepth(w,h,[&](int x,int){
                float z=profile((x-c)*sign);
                return inverse?1.f-z:z;
            });
            glDispatchCompute((w+63)/64,h,1);
            auto p=readSurface(result,w,h)[at];
            glDeleteTextures(1,&depth);
            if(inverse)p={1.f-p[1],1.f-p[0],1.f-p[2],p[3]};
            return p;
        };
        auto dip=fit([](int j){
            return j<=-5?.5f:j<2?.8125f:j<7?.75f:.875f;
        });
        require(dip[0]<.56f && dip[1]>.79f && dip[2]==.8125f && dip[3]>.9f,
                "shallow dip excluded the background");
        for(float step:{.125f,.25f}){
            auto edge=[&](int reach){
                return fit([&](int j){
                    return j<=-reach?.5f+1.75f*step:j<=-2?.5f:
                           j>=2?.5f+step:.5f+.5f*step;
                });
            };
            auto control=edge(32),occluded=edge(14);
            require(control[3]>.5f && control==occluded,
                    "camera lost a return spanning the centre");
        }
    }
    glUseProgram(extend);
    glUniform2i(0,6,2);
    glUniform1i(1,0);
    const SurfacePixel flat{.625f,.625f,.625f,0.f};
    const SurfacePixel paired{.4375f,.625f,.625f,1.f};
    auto sample=[&](SurfacePixel left,SurfacePixel right,bool intervening=false){
        std::vector<SurfacePixel> input(w*h,flat);
        input[at-6]=left;
        input[at+6]=right;
        if(intervening)input[at-3]={.25f,.25f,.25f,0.f};
        GLuint src=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,input.data());
        glDispatchCompute((w+7)/8,(h+7)/8,1);
        const auto v=readSurface(result,w,h);
        glDeleteTextures(1,&src);
        return v[at];
    };
    auto competing=[&](float e){
        return sample({.4375f,.675f+e,.675f+e,1.f},{.575f,.8125f,.575f,1.f});
    };
    auto a=competing(-.001f),b=competing(.001f);
    float jump=std::max(std::abs(a[0]-b[0]),std::abs(a[1]-b[1]));
    auto weak=sample({.4375f,.70f,.70f,1.f},flat);
    bool clear=sample(paired,flat)[0]==paired[0] && sample(flat,paired)[0]==paired[0];
    bool blocked=sample(paired,flat,true)==flat;
    // At the midpoint the visible material may have already crossed to the
    // other lip. Keep that link in both directions, including a diagonal,
    // but never allow a third depth (outside or between the two lips).
    bool connected=true;
    for(int sign:{-1,1})for(bool inverse:{false,true})for(int dy:{0,2}){
        auto z=[&](float x){return inverse?1.f-x:x;};
        const float centre=z(.625f),other=z(.4375f);
        const SurfacePixel plane{centre,centre,centre,0.f};
        const SurfacePixel donor{std::min(centre,other),std::max(centre,other),other,1.f};
        const int dx=sign*6;
        for(float middle:{other,z(.25f),z(.53125f)}){
            std::vector<SurfacePixel> input(w*h,plane);
            input[at+dx+dy*w]=donor;
            input[at+dx/2+(dy/2)*w]={middle,middle,middle,0.f};
            GLuint src=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,input.data());
            glDispatchCompute((w+7)/8,(h+7)/8,1);
            auto v=readSurface(result,w,h)[at];
            glDeleteTextures(1,&src);
            auto want=plane;
            if(middle==other){want[0]=donor[0];want[1]=donor[1];}
            connected=connected && v==want;
        }
    }
    glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    glDeleteTextures(1,&rgb);
    glDeleteTextures(1,&result);
    glUseProgram(0);
    glDeleteProgram(bounds);
    glDeleteProgram(extend);
    checkGl("camera connectivity");
    std::printf("camera connected fit max=%.5f, vote step=%.5f, weak=%.5f, clear=%d, blocked=%d\n",
                worst,jump,weak[0],int(clear),int(blocked));
    require(worst<.002f,"disconnected depth affected a local plateau");
    require(jump<.01f && weak[0]>.59f,"camera flank flipped or weak evidence took over");
    require(clear && blocked,"camera flank crossed a third surface or lost a clear match");
    require(connected,"camera lost the opposite lip or crossed an unrelated surface");
    std::puts("PASS camera connected surfaces, reversed depth, slots and conflicting flank votes");
}


// Calibrated rays for both counterexamples. A 1024-wide eye at 1/16
// shift and 1/8 convergence samples the near and far planes 24 px apart.
template<class Near, class Colour>
std::vector<uint8_t> historyFrame(CameraLayers& camera,int frame,bool cut,Near nearPlane,Colour colour,
                                  bool midpoint=false){
    constexpr int W=1024,H=192;
    // Additional stationary edges supply independent registration anchors.
    auto fixed=[](int x){return x%128<48;};
    auto depth=layeredDepth(W/4,H/4,[&](int i,int){
        int x=4*i+2;
        bool close=std::abs(x-W/2)>128?fixed(x):nearPlane(x);
        return close?.875f:.5f;
    });
    std::vector<uint8_t> src(W*H*4,255);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        // Non-periodic texture outside the card disambiguates 2-D translation.
        unsigned n=unsigned((x+1024)/4)*314159u+unsigned((y+256)/3)*271828u;
        int texture=124+int(((n^(n>>3))*7919u>>20)%125);
        int v=std::abs(x-W/2)>128?(fixed(x)?60:texture):colour(x,y);
        for(int c=0;c<3;++c)src[4*(y*W+x)+c]=uint8_t(v);
    }
    auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
    require(camera.prepare({rgb,depth,W,H,W/4,H/4,33333333LL*(frame+1),uint64_t(frame+1),cut},midpoint),
            "background evidence prepare");
    auto out=draw(camera,rgb,W,H,.0625f,.125f);
    glDeleteTextures(1,&depth);
    glDeleteTextures(1,&rgb);
    return out;
}

inline void midpointHistory(){
    auto sequence=[](bool motion){
        CameraLayers camera;
        auto wall=[](int x,int){return std::abs(x-512)<6?35:185;};
        auto occluder=[](int x){return x<524;};
        historyFrame(camera,0,true,[](int x){return x<476;},wall);
        if(motion){
            // Two grid samples between the same pair of real frames.
            // They must not overwrite either the wall or its reference.
            for(int i:{1,2})
                historyFrame(camera,i,false,[](int x){return x<480;},
                             [](int,int){return 220;},true);
        }
        return historyFrame(camera,3,false,occluder,[&](int x,int y){
            return occluder(x)?70:wall(x,y);
        });
    };
    const auto plain=sequence(false),motion=sequence(true);
    require(wavePixel(plain,1024,1,520,96)[1]<50,"missing reference stripe");
    require(plain==motion,"synthetic samples altered the next source frame");
    std::puts("PASS camera real-frame history independent of interpolation");
}

inline void materialNotch(){
    for(int sign:{-1,1})for(bool continuous:{false,true}){
        CameraLayers camera;
        auto pos=[&](int x){return sign>0?x:1023-x;};
        auto nearPlane=[&](int x){return pos(x)>=520;};
        historyFrame(camera,0,true,[](int){return false;},[](int,int){return 180;});
        auto out=historyFrame(camera,1,false,nearPlane,[&](int x,int){
            return pos(x)>=(continuous?504:520)?24:180;
        });
        int eye=sign>0?0:1;
        auto c=wavePixel(out,1024,eye,pos(528),96);
        require(std::abs(c[1]-(continuous?24:180))<4,"material notch or real disocclusion");
    }
    std::puts("PASS camera mirrored material notches and open edges");
}

// The same apparent dip can be a real opening or a depth error. A visible
// opening must still uncover the old wall stripe on either eye.
inline void enclosedMaterial(){
    for(int fg:{20,225})for(bool opening:{true,false}){
        int wall=255-fg,line=fg==20?156:98;
        CameraLayers camera;
        auto background=[&](int x){return std::abs(std::abs(x-512)-24)<6?line:wall;};
        auto old=[](int x){return std::abs(x-512)>=40;};
        historyFrame(camera,0,true,old,[&](int x,int){return old(x)?fg:background(x);});
        auto dip=[](int x){return std::abs(x-512)>=12;};
        const auto image=historyFrame(camera,1,false,dip,[&](int x,int){
            return opening && !dip(x)?wall:fg;
        });
        for(int eye:{0,1})for(int dx=-1;dx<=1;++dx){
            int x=512+(eye?-16:16)+dx;
            int pixel=wavePixel(image,1024,eye,x,96)[1];
            require(std::abs(pixel-(opening?line:fg))<=3,
                std::string(opening?"registered stripe erased in true gap":"old wall inside continuous foreground")+
                " eye="+std::to_string(eye)+" sample="+std::to_string(pixel));
        }
    }
    std::puts("PASS camera enclosed material and true openings, mirrored contrast and eyes");
}

// A brief false background observation must age the old sample. The
// second consistent exposure may replace it. Black is valid evidence.
inline void observationReplacement(){
    CameraLayers camera;
    int index=0;
    auto frame=[&](int colour,bool cover=false,bool cut=false){
        auto object=[&](int x){return x<(cover?524:492);};
        const auto out=historyFrame(camera,index++,cut,object,[&](int x,int y){
            if(object(x))return 44;
            return std::abs(x-512)<6 && std::abs(y-96)<8?colour:180;
        });
        return int(wavePixel(out,1024,1,520,96)[1]);
    };
    auto expect=[&](int target,const char* detail){
        int value=frame(180,true);
        require(std::abs(value-target)<=3,std::string(detail)+" sample="+std::to_string(value));
    };
    frame(180,false,true);
    frame(71);
    expect(180,"single exposure replaced a stable background");
    frame(71);
    expect(180,"covered frame did not cancel replacement");
    frame(71);
    frame(0);
    expect(180,"unrelated colours confirmed each other");
    frame(71);
    frame(74);
    expect(74,"consistent replacement never admitted");
    frame(0,false,true);
    expect(0,"cut or first black exposure was delayed");
    std::puts("PASS camera transient, interrupted, conflicting, confirmed and first observations");
}


// A motion-blurred hand briefly changes the colour of a visible wall.
// Display this frame immediately, but do not reuse its colour in the
// disocclusion when a different object crosses it on the following frame.
inline void visibleReplacement(){
    for(int sign:{-1,1})for(int previous:{30,200}){
        CameraLayers camera;
        auto pos=[&](int x){return sign>0?x:1023-x;};
        auto frame=[&](int n,int colour,bool hidden,bool midpoint=false){
            auto near=[&](int x){return pos(x)<(hidden?524:476);};
            return historyFrame(camera,n,n==0,near,[&](int x,int y){
                if(near(x))return 84;
                return std::abs(pos(x)-512)<6 && std::abs(y-96)<8?colour:128;
            },midpoint);
        };
        const int current=230-previous;
        frame(0,previous,false);
        for(bool midpoint:{true,false}){
            const auto changed=frame(midpoint?1:2,current,false,midpoint);
            for(int eye:{0,1}){
                int x=(eye?520:504);
                require(std::abs(wavePixel(changed,1024,eye,x,96)[1]-current)<=3,
                        "old colour painted onto an exposed background");
            }
        }
        const auto covered=frame(3,84,true);
        require(std::abs(wavePixel(covered,1024,sign>0?1:0,pos(520),96)[1]-previous)<=3,
                "unconfirmed colour persisted behind a new occluder");
    }
    std::puts("PASS camera visible changes are immediate, occluded history needs confirmation");
}

#ifdef PILI_HYBRID_518
// Test the production compute shader directly, including a partial group
// on both axes and a nonzero original offset. A visibility estimate may
// occupy the spare BA pair but cannot change RG or the physical field.
struct EdgePass {
    static constexpr int w=79,h=35,mid=w/2,at=h/2*w+mid;
    std::vector<SurfacePixel> depth=std::vector<SurfacePixel>(w*h);
    std::vector<SurfacePixel> old=std::vector<SurfacePixel>(w*h,{.68f,1.f,.20f,.80f});
    std::vector<uint8_t> rgb=std::vector<uint8_t>(w*h*4,60);
    GLuint program=0,planes=0,augmented=0,ribbons=0;
    EdgePass(){
        program=DisparityGpu::compileCompute(pilivr::camera::structure,"edge evidence");
        require(program!=0,"structure shader");
        planes=cameraMap(w,h);augmented=cameraMap(w,h);
        glGenTextures(1,&ribbons);
        glBindTexture(GL_TEXTURE_2D,ribbons);
        glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,w,h);
        glUseProgram(program);
        glBindImageTexture(0,planes,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
        glBindImageTexture(1,ribbons,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glBindImageTexture(2,augmented,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    }
    ~EdgePass(){
        for(int i=0;i<3;++i)glBindImageTexture(i,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        glActiveTexture(GL_TEXTURE0);glUseProgram(0);glDeleteProgram(program);
        glDeleteTextures(1,&planes);glDeleteTextures(1,&augmented);glDeleteTextures(1,&ribbons);
    }
    void run(bool ready=false,float dt=0.f,float x0=0.f){
        glActiveTexture(GL_TEXTURE0);
        auto field=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,depth.data());
        glActiveTexture(GL_TEXTURE1);
        auto color=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,rgb.data());
        glActiveTexture(GL_TEXTURE2);
        auto history=createTexture2D(w,h,GL_RGBA16F,GL_RGBA,GL_FLOAT,old.data());
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D,field); // also use field.rg as the two reference offsets
        glUniform1f(0,pilivr::camera::structureInterval(ready,dt));
        glUniform4f(1,x0,0.f,1.f,1.f);
        glDispatchCompute((w+7)/8,(h+7)/8,1);
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glDeleteTextures(1,&field);glDeleteTextures(1,&color);glDeleteTextures(1,&history);
        checkGl("edge pass");
    }
};
inline void edgeEvidence(){
    EdgePass p;
    constexpr int w=p.w,h=p.h,mid=p.mid,at=p.at;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const int r=std::abs(x-mid);
        p.depth[y*w+x]={.25f,.75f,r>1 && r<=20?.75f:.25f,1.f};
    }
    p.run();
    auto v=readSurface(p.augmented,w,h);
    for(int i=0;i<w*h;++i){
        require(v[i][0]==.25f && v[i][1]==.75f,"visibility overwrote interior");
        require(std::abs(v[i][2]+v[w*h-1-i][2])<.002f,"mirrored opening mismatch");
    }
    require(v[0][2]==0.f && v[at-20][2]>.2f,"edge direction or flat field");
    require(v[at][3]>.95f && v[at-21][3]==0,"open and closed material");
    for(int y=0;y<h;++y)p.rgb[4*(y*w+mid+1)]=224;
    p.run();
    require(readSurface(p.augmented,w,h)[at][3]==0,"notch bridged across visible colour edge");
    std::puts("PASS camera edge direction, reflection, offset isolation and open notch");
}

// Two objects can have identical chroma. Only a shallow continuation of
// the near surface is an extension. A distant patch or an intervening gap
// must not borrow the anchor, even with an unbroken band of the same RGB.
inline void separatedObjects(){
    EdgePass p;
    constexpr int w=p.w,h=p.h,mid=p.mid,at=p.at;
    for(int sign:{-1,1})for(int channel:{0,1,2}){
        auto weight=[&](float tip,bool gap,bool flat=false,bool highlight=false){
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                int i=y*w+x,u=(x-mid)*sign;
                bool patch=u>=0 && u<3 && y==h/2;
                bool body=u>=3 && u<=22;
                for(int k=0;k<3;k++)p.rgb[i*4+k]=patch||body?(k==channel?184:128):113;
                if(highlight && patch)
                    for(int k=0;k<3;k++)p.rgb[i*4+k]-=92;
                float z=flat?tip:.50f;
                if(patch)z=tip;
                if(body)z=u>=12?.92f:(gap?.50f:tip+(.92f-tip)*u/12.f);
                p.depth[i]={.50f,.92f,z,1.f};
            }
            p.run();
            return readCacheColor(p.ribbons,w,h)[at][3];
        };
        require(weight(.76f,false)>200,"connected tip rejected");
        require(weight(.51f,false)==0,"distant object pulled to the near plane");
        require(weight(.76f,true)==0,"gap in depth ignored");
        require(weight(.76f,false,true)==0,"paint on flat surface pulled forward");
        require(weight(.76f,false,false,true)==0,"reflection with matching hue pulled forward");
    }
    std::puts("PASS camera same-colour separation, depth gap, flat paint, reflection and connected control");
}

inline void structureEvidence(){
    EdgePass p;
    constexpr int w=p.w,h=p.h,mid=p.mid,at=p.at;
    auto run=[&](bool ready,float dt,int left=51,int right=204,bool stripe=false,float x0=0.f){
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int i=y*w+x;
            bool bright=x>=mid && (!stripe || x<mid+8);
            p.depth[i]={.54f,.72f,bright?.72f:.54f,1.f};
            for(int c=0;c<3;++c)p.rgb[4*i+c]=uint8_t(bright?right:left);
        }
        p.run(ready,dt,x0);
        auto map=readSurface(p.planes,w,h);
        require(map[at-20][1]==0.f && map[mid][1]==0.f,"interior or border treated as a plate");
        return map[at];
    };
    auto cold=run(false,.033f),warm=run(true,.033f);
    require(cold[1]>.99f && std::abs(cold[0]-.72f)<.002f,"upright edge missing");
    require(warm[1]>.99f && warm[0]>.68f && warm[0]<.70f,"static edge history ignored");
    for(float dt:{-.01f,0.f,.10f})require(run(true,dt)==cold,"history survived a discontinuity");
    require(run(true,.033f,102)[0]==cold[0],"stale depth after colour change");
    require(run(true,.033f,51,51)[1]==0.f,"flat colour activated edge");
    require(run(true,.033f,51,204,true)[1]==0.f,"thin stripe treated as a plate");
    require(run(true,.033f,51,204,false,.42f)[1]==0.f,"plate sampled a picture bar");
    std::puts("PASS camera edge support, history, colour change, stripe and bar rejection");
}

// A narrow coloured bar projects out of an opaque object, across a two-tone
// wall. The depth grid loses the end of the bar. Measure both eyes against
// the known foreground projection and repeat for mirrored and permuted RGB.
inline void thinProjection(){
    constexpr int w=518,h=294,W=2*w,H=2*h,mid=W/2;
    constexpr float nearZ=.91f,conv=.1454f;
    CameraLayers layers;
    int missing[2]={},extra[2]={},total[2]={},worst[2]={};
    for(bool mirror:{false,true})for(int key:{0,1,2}){
        auto position=[&](int x){return (mirror?W-1-x:x)-mid;};
        std::vector<uint8_t> src(W*H*4,255);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            const int u=position(x),v=y-H/2;
            const bool body=u>=-80 && u<0 && std::abs(v)<27;
            const bool tip=u>=0 && u<25 && std::abs(v)<=3;
            for(int k=0;k<3;k++)
                src[4*(y*W+x)+k]=body||tip?(k==key?170:126):(u<9?102:192);
        }
        auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
        auto d=layeredDepth(w,h,[&](int x,int y){
            const int u=position(2*x+1);
            if(u>=-80 && u<0 && std::abs(2*y+1-H/2)<27)return nearZ;
            if(u>=0 && u<25 && std::abs(2*y+1-H/2)<=4)
                return nearZ-.18f*std::min(1.f,u/16.f);
            return u<9?.57f:.72f;
        });
        for(int enabled:{0,1}){
            pilivr::CameraInput frame{rgb,d,W,H,w,h,0,1,true};
            frame.interpolating=!enabled;
            require(layers.prepare(frame),"colour projection prepare");
            for(float shift:{.023f,.03708f}){
                const auto eyes=draw(layers,rgb,W,H,shift,conv);
                for(int eye:{0,1}){
                    const float delta=(eye?-1.f:1.f)*(mirror?-1.f:1.f)*W*shift*(nearZ-.5f-conv);
                    int miss=0,leak=0;
                    for(int u=0;u<48;++u){
                        const int x=mid+u;
                        const auto px=wavePixel(eyes,W,eye,mirror?W-1-x:x,H/2);
                        const bool present=px[key]-px[(key+1)%3]>22;
                        if(u-delta<23.f && !present)++miss;
                        if(u-delta>=26.f && present)++leak;
                    }
                    missing[enabled]+=miss;extra[enabled]+=leak;
                    worst[enabled]=std::max(worst[enabled],miss+leak);
                    total[enabled]++;
                }
            }
        }
        glDeleteTextures(1,&rgb);glDeleteTextures(1,&d);
    }
    for(int i:{0,1})
        std::printf("Thin projection %d eyes=%d missing=%d extra=%d worst=%d\n",
                    i,total[i],missing[i],extra[i],worst[i]);
    require(total[0]==24 && total[1]==24,"incomplete thin projection");
    require(missing[0]>0 && extra[0]>0,"thin control lost sensitivity");
    require(missing[1]==0 && extra[1]==0,"coloured tip truncated or duplicated");
    checkGl("thin projection");
    std::puts("PASS camera thin foreground, both eyes, mirrored RGB and two strengths");
}

inline void edgeDispatch(){
    constexpr int W=512,H=288;
    std::vector<uint8_t> pixels(W*H*4,140);
    auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
    CameraLayers layers;
    for(auto w:{518,448}){
        int h=w==518?294:252;
        auto depth=layeredDepth(w,h,[&](int x,int){return x<w/2?.25f:.75f;});
        pilivr::CameraInput frame{rgb,depth,W,H,w,h,0,1,true};
        auto render=[&](bool midpoint,bool expected){
            require(layers.prepare(frame,midpoint),"edge dispatch prepare");
            draw(layers,rgb,W,H,.035f,.04f);
            GLint program=0,bound=-1;
            glGetIntegerv(GL_CURRENT_PROGRAM,&program);
            bool enabled=glGetUniformLocation(program,"structureMap")!=-1;
            require(enabled==expected,"edge assist enabled on the wrong path");
            for(auto unit:{GL_TEXTURE6,GL_TEXTURE7,GL_TEXTURE8}){
                glActiveTexture(unit);glGetIntegerv(GL_TEXTURE_BINDING_2D,&bound);
                require(!bound,"visibility texture leaked from eye pass");
            }
            glActiveTexture(GL_TEXTURE0);
            frame.cut=false;frame.pts+=33333333;frame.version++;
        };
        render(false,w==518);
        frame.interpolating=true;
        render(false,false);render(true,false);
        frame.interpolating=false;
        frame.overlay=rgb;render(false,false);
        frame.overlay=0;render(false,w==518);
        layers.reset();render(false,w==518);
        frame.cut=true;render(false,w==518);
        frame.pts+=200000000;render(false,w==518);
        glDeleteTextures(1,&depth);
    }
    glDeleteTextures(1,&rgb);
    checkGl("edge dispatch");
    std::puts("PASS camera 518 eligibility, overlay, interpolation, 448 and texture cleanup");
}
#endif

inline void unit(){
#ifdef PILI_HYBRID_518
    edgeEvidence();
    separatedObjects();
    structureEvidence();
    thinProjection();
    edgeDispatch();
#endif
    smallSubject();
    midpointHistory();
    materialNotch();
    activeFrame();
    registeredMotion();
    independentMotion();
    horizontalContour();
    coldContact();
    singleSurface();
    spatialSupport();
    connectedSurfaces();
    enclosedMaterial();
    observationReplacement();
    visibleReplacement();
}

inline void captured(const std::string& video){
    using namespace r55;
    const char* dir=std::getenv("PILIVR_XRAY_DIR");
    require(dir && *dir,"--camera-accept requires the original 518 recording");
    const std::string prefix=std::string(dir)+"/xray_real_";
    std::vector<float> smooth(w*h);
    std::vector<uint8_t> src(sw*sh*4);
    XrayFrame::read(prefix+"smooth.bin",smooth.data(),smooth.size()*sizeof(float));
    XrayFrame::read(prefix+"src.rgba",src.data(),src.size());
    DisparityGpu gpu;
    require(gpu.init() && gpu.pCameraHistory,"R55 camera material compute");
    const auto rgb=createTexture2D(sw,sh,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
    const auto nearest=silhouetteRgb(w,h,[&](int x,int y){
        int i=4*(int((y+.5f)*sh/h)*sw+int((x+.5f)*sw/w));
        return std::array<uint8_t,4>{src[i],src[i+1],src[i+2],src[i+3]};
    });
    Target sharp(sw,sh);
    cameraBlit(rgb,video,"kSharpenSrc",sw,sh);
    Target reduced(w,h);
    cameraBlit(rgb,video,"reduce2d",w,h);
    auto map=cameraMap(w,h);
    auto points=cameraMap(DisparityGpu::pointBorderWidth,h);
    CameraLayers layers;
    for(GLuint guide:{nearest,reduced.tex})for(float shift:r55Shifts){
        auto material=[&](bool direct){
            gpu.resetTemporal();
            require(gpu.run(smooth.data(),guide,map,w,h,shift,16.f/9,nullptr,0,0,true,
                            DisparityPreset::standard(),0,0,0,direct?0:points,direct),
                    "R55 camera surface run");
            return readSurface(map,w,h);
        };
        const auto reference=material(false),current=material(true);
        for(int i=0;i<w*h;++i)
            require(reference[i][2]==current[i][2],"R55 camera-only physical material changed");
        std::printf("Camera R55 %s %.5f physical matches %d/%d\n",
                    guide==nearest?"nearest":"reduced",shift,w*h,w*h);
        require(layers.prepare({rgb,map,sw,sh,w,h,0,1,true}),"R55 camera prepare");
        const auto save=[&](const std::vector<uint8_t>& eyes,const char* mode){
            if(const char* path=std::getenv("PILIVR_XRAY_DUMP_PREFIX")){
                std::string file=std::string(path)+"_camera_"+(guide==nearest?"nearest_":"reduced_")+
                    (shift==r55Shifts[0]?"std_":"enh_")+mode+".rgba";
                std::ofstream out(file,std::ios::binary);
                out.write(reinterpret_cast<const char*>(eyes.data()),eyes.size());
                require(out.good(),"failed to save "+file);
            }
        };
        if(guide==nearest){
            const auto cold=draw(layers,rgb,sw,sh,shift,conv);
            save(cold,"cold");
            checkColdReveal(cold,shift);
        }
        const auto eyes=draw(layers,sharp.tex,W,H,shift,conv);
        save(eyes,"sharp");
        checkTemple(eyes);
        checkSpans(eyes,shift);
    }
    const GLuint textures[]={rgb,nearest,map,points};
    glDeleteTextures(4,textures);
    checkGl("R55 camera");
    std::puts("PASS camera R55 recorded foreground and background controls");
}
} // namespace cameraTest
