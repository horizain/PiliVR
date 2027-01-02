#include "caption.h"
#include <cassert>
#include <cstdio>

namespace {
constexpr int w=518,h=294;
using Guide=std::vector<uint8_t>;

Guide background(){
    Guide v(w*h*4);
    for(int i=0;i<w*h;i++){
        int x=i%w,y=i/w;
        // A bright, varying background and isolated white reflections.
        int c=105+((x/19+y/17)%4)*29;
        if((x+17*y)%293==1)c=232;
        v[i*4]=v[i*4+1]=v[i*4+2]=c;
        v[i*4+3]=231;
    }
    return v;
}

void block(Guide& v,int x,int y,int width,int height,int value){
    for(int row=y;row<y+height;row++)for(int i=x;i<x+width;i++){
        assert(i>=0&&i<w&&row>=0&&row<h);
        for(int k=0;k<3;k++)v[4*(row*w+i)+k]=uint8_t(value);
    }
}

// Model-resolution strokes with a one-pixel outline at 518. Use a value
// below the thick-outline detector's threshold for the thin-letter test.
void title(Guide& v,int center,int y,int glyphs,int high){
    for(int i=0;i<glyphs;i++){
        int start=center+(2*i-glyphs)*8;
        block(v,start,y,15,15,34);
        for(int x:{1,7,12})block(v,start+x,y+1,2,13,high);
        for(int row:{2,6,12})block(v,start+1,y+row,13,1,high);
    }
}

void checkBackground(CaptionFilter& detector,Guide v){
    const auto before=v;
    assert(!detector.apply(v.data(),w,h));
    assert(v==before);
}

void test(){
    CaptionFilter detector;
    assert(!detector.apply(nullptr,w,h));
    checkBackground(detector,background());

    auto logo=background();
    title(logo,w-73,232,5,224);
    checkBackground(detector,logo);
    auto solid=background();
    block(solid,150,234,220,8,242);
    checkBackground(detector,solid);

    // The white middle of a stroke can vanish against a white slide.
    // Only the dark outline survives the downsample. Reject isolated
    // rules and page grids, even at the same contrast as the text.
    auto slide=background();
    block(slide,0,0,w,h,242);
    auto grid=slide;
    for(int x=32;x<w;x+=32)block(grid,x,182,1,100,99);
    for(int y=186;y<282;y+=16)block(grid,112,y,288,1,99);
    checkBackground(detector,grid);
    auto outlines=slide;
    for(int x=w/2-64;x<w/2+64;x+=16){
        for(int offset:{0,5,11})block(outlines,x+offset,252,1,14,99);
        for(int y:{253,257,263})block(outlines,x,y,13,1,99);
    }
    auto dark=detector.apply(outlines.data(),w,h);
#ifdef PILI_HYBRID_518
    assert(dark && dark.left<=w/2-64 && dark.right>=w/2+60);
    assert(dark.top<=252 && dark.bottom>=266 && outlines==slide);
#else
    assert(!dark && outlines!=slide);
#endif
    checkBackground(detector,slide);

#ifdef PILI_HYBRID_518
    // The same two words stay on screen as a glint crosses either side.
    // No history is available when the clip starts or after a seek.
    Guide words(w*h*4,36);
    for(int x:{w/2-24,w/2+24})title(words,x,228,2,239);
    auto baseline=words;
    const auto clean=detector.apply(baseline.data(),w,h);
    assert(clean && clean.left<=w/2-40 && clean.right>=w/2+40);
    for(int side:{-1,1})for(int length:{1,2}){
        auto frame=words;
        const int x=w/2+side*180;
        block(frame,x,236,length,1,238);
        const auto found=detector.apply(frame.data(),w,h);
        assert(found.left==clean.left && found.right==clean.right);
        assert(found.top==clean.top && found.bottom==clean.bottom);
        block(frame,x,236,length,1,36);
        assert(frame==baseline);
        Guide empty(w*h*4,36);
        block(empty,x,236,length,1,238);
        checkBackground(detector,empty);
    }

    // Broad, outlined two-line writing can briefly turn into three
    // lines while the middle line scrolls through. Gaps between
    // characters should not turn protection off for just that frame.
    for(int count:{2,3}){
        auto subtitles=background();
        for(int row=0;row<count;row++){
            const int y=214+row*(count==3?22:43);
            title(subtitles,w/2,y,20,224);
        }
        const auto band=detector.apply(subtitles.data(),w,h);
        assert(band && band.left<=w/2-156 && band.right>=w/2+156);
        assert(band.top<=215 && band.bottom>=270);
        checkBackground(detector,background());
    }
    // A speaker change often swaps white for yellow without moving
    // the line. Only erase a complete row of outlined letters.
    auto dialogue=background();
    title(dialogue,w/2,226,12,244);
    for(int i=0;i<w*h;++i){
        if(dialogue[4*i]!=244)continue;
        dialogue[4*i+1]=201;
        dialogue[4*i+2]=42;
    }
    const auto colored=detector.apply(dialogue.data(),w,h);
    assert(colored && colored.left<=w/2-91 && colored.right>=w/2+91);
    assert(colored.top<=227 && colored.bottom>=240);
    checkBackground(detector,background());
    auto stripes=background();
    block(stripes,76,218,366,48,35);
    for(int y=222;y<262;y+=13)for(int x=84;x<436;++x){
        for(int row=y;row<y+3;++row){
            auto* pixel=stripes.data()+4*(row*w+x);
            pixel[0]=250;pixel[1]=208;pixel[2]=34;
        }
    }
    checkBackground(detector,stripes);
    auto dashboard=background();
    title(dashboard,w/2,192,5,174);
    checkBackground(detector,dashboard);
    title(dashboard,w/2,265,10,174);
    auto road=detector.apply(dashboard.data(),w,h);
    assert(road && road.top>250 && road.bottom>=279);
    checkBackground(detector,background());
#endif

    for(int lines:{1,2}){
        for(int value:{241,174}){
            auto v=background();
            for(int row=0;row<lines;row++)title(v,w/2,252-24*row,8,value);
            const auto before=v;
            auto box=detector.apply(v.data(),w,h);
#ifndef PILI_HYBRID_518
            if(value<180){assert(!box&&v==before);continue;}
#endif
            assert(box && box.left<=w/2-62 && box.right>=w/2+62);
            assert(box.top<=253-24*(lines-1) && box.bottom>=266);
            assert(v!=before);
            for(int i=0;i<w*h;i++){
                assert(v[4*i+3]==before[4*i+3]);
                if(i/w>=box.top && i/w<box.bottom && i%w>=box.left && i%w<box.right)continue;
                for(int k=0;k<3;k++)assert(v[4*i+k]==before[4*i+k]);
            }
            // Disappearance must be immediate, even after a strong detection.
            checkBackground(detector,background());
        }
    }
    auto clutter=background();
    for(int y:{184,212,240})title(clutter,w/2,y,7,172);
    checkBackground(detector,clutter);
}
}

int main(){
    test();
    std::puts("PASS caption guide, thin outlines, two lines, removal and ambiguity");
}
