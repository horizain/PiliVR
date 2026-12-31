// Shared with StereoJbuTest.cpp. The observed and unobserved backgrounds have
// different oracles. An invisible wall marking must not be a required guess.
#pragma once
namespace revealCases {
constexpr int W=1920, H=180, center=960;
constexpr float front=.84375f, back=.53125f, convergence=.145399f;
enum class Kind { Vertical, Sloped, Hidden };
struct Totals { int rows=0,bad=0; double worstBody=0; };

inline int wall(int x,int y){
    if(x>=center-120&&x<center+120)return x>=center?184:72;
    unsigned seed=unsigned(99999+x)/5u*49463u+unsigned(y)/5u*83129u;
    seed=(seed^(seed>>5))*3173219u;
    return 120+int((seed>>15)%99);
}

inline void shot(GLuint program,int w,int eye,float shift,int pan,Kind kind,Totals& totals){
    const bool hidden=kind==Kind::Hidden;
    const int h=w==518?48:42,first=hidden?-6:-66;
    const double slope=kind==Kind::Sloped?.31:0.;
    pilivr::ProjectedBgCache cache(true);
    pilivr::StereoProjector projector;
    std::vector<uint8_t> src(W*H*4,255);
    const auto mirror=[&](int x){return eye?x:W-1-x;};
    for(int i=first;i<=8;++i){
        const int motion=std::max(i+(hidden?0:18),0);
        const int dx=pan*motion;
        const double edge=center+dx+std::max(i,hidden?0:-60)+(slope?.36*std::cos(.87*i):0.);
        for(int y=0;y<H;++y){
            const double end=edge+slope*(y-H/2);
            for(int x=0;x<W;++x){
                const double alpha=std::clamp(end-x,0.,1.)-std::clamp(end-240.-x,0.,1.);
                const int v=wall(x-dx,y);
                // Two different hidden textures, identical cameras and depth.
                if(hidden && x-dx>=center-120 && x-dx<center)
                    require(alpha==1. && v!=184,"R57 unexpectedly observed a hidden texel");
                const int t=4*(W*y+mirror(x));
                const auto color=[&](int c){return uint8_t(std::lround(c*alpha+(1.-alpha)*v));};
                src[t]=color(223);src[t+1]=color(35);src[t+2]=color(32);
            }
        }
        auto depth=layeredDepth(w,h,[&](int x,int y){
            const double u=(eye?x+.5:w-x-.5)*W/w;
            const double limit=edge+slope*((y+.5)*H/h-(H/2+.5));
            return u>=limit-240 && u<limit?front:back;
        });
        auto rgb=createTexture2D(W,H,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,src.data());
        auto view=projector.resolve(depth,shift,convergence,0,0,0,1.f,rgb);
        require(view!=0,"R57 projection failed");
        pilivr::ProjectedBgInputs in{rgb,depth,0,0,W,H,w,h,(i-first)*33333333LL};
        require(cache.update(in),"R57 background cache failed");
        if(i>=(hidden?0:-18)){
            const double line=center+dx+W*shift*(.5+convergence-back);
            const double body=edge-W*shift*(front-.5-convergence);
            require(line-body>5,"R57 invalid visibility setup");
            glEnable(GL_SCISSOR_TEST);
            glScissor(eye*W+center-120,H/2-4,240,8);
            auto img=drawWaveProjection(program,W,H,rgb,view,shift,convergence,projector,
                                         cache.colorTex(),cache.geomTex());
            glDisable(GL_SCISSOR_TEST);
            auto pixel=[&](int x){return wavePixel(img,W,eye,mirror(x),H/2);};
            int masks=0,lines=0;
            double mask=-1,crossing=-1;
            for(int x=int(body)-5;x<line+12;++x){
                const auto a=pixel(x),b=pixel(x+1);
                const int ac=a[0]-a[1],bc=b[0]-b[1];
                if(ac>=94 && bc<94){
                    mask=x+.5+(94.-ac)/(bc-ac);
                    ++masks;
                }
                if(x>=int(body)-4 && a[1]<128 && b[1]>=128){
                    if(!lines)crossing=x+.5+(128.-a[1])/(b[1]-a[1]);
                    ++lines;
                }
            }
            ++totals.rows;
            require(masks==1 && std::abs(mask-body)<=.5,"R57 foreground lost or duplicated");
            totals.worstBody=std::max(totals.worstBody,std::abs(mask-body));
            if(!hidden && (lines!=1 || std::abs(crossing-line)>2))++totals.bad;
        }
        glDeleteTextures(1,&rgb);
        glDeleteTextures(1,&depth);
    }
}
inline void run(const std::string& fs,bool acceptance){
    const GLuint program=buildProgram(fs);
    int bad=0;
    for(auto kind:{Kind::Vertical,Kind::Sloped,Kind::Hidden}){
        Totals t;
        for(int w:{518,448})for(int pan:{0,1})for(int eye:{1,0})for(float shift:r55Shifts)
            shot(program,w,eye,shift,pan,kind,t);
        if(kind==Kind::Hidden){
            require(t.rows==144,"R57 incomplete hidden set");
            std::printf("R57 hidden %d rows, foreground max error %.4f px, unknown wall not scored\n",t.rows,t.worstBody);
        }else{
            std::printf("R57 %s %d/%d wrong wall edges, foreground max error %.4f px\n",
                        kind==Kind::Sloped?"sloped":"vertical",t.bad,t.rows,t.worstBody);
            require(t.rows==432 && t.bad<=170,"R57 regression from v18");
            bad+=t.bad;
        }
    }
    glDeleteProgram(program);
    std::printf("R57 release gate %s (%d/864)\n",bad?"FAIL":"PASS",bad);
    if(acceptance)require(bad==0,"R57 observed wall still moves with the foreground");
}
} // namespace revealCases
