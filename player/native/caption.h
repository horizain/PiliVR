#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Optional protection for centered, high-contrast outlined hard subtitles.
// Coordinates are top-first, with exclusive right/bottom. Fail open on ambiguous
// content. Never reuse a detected box after the text disappears or a seek.
struct CaptionBox {
    int left=0,top=0,right=0,bottom=0;
    explicit operator bool() const {return right>left&&bottom>top;}
};

class CaptionFilter {
    std::vector<uint8_t> ink;
    std::vector<int> rows,columns;
public:
    CaptionBox apply(uint8_t* rgba,int w,int h){
        if(!rgba||w<240||h<128)return {};
        const int first=h*60/100,last=h*97/100;
        const int radius=std::max(2,h/105);
        rows.assign(h,0);
        ink.assign(w*(last-first),0);
        for(int y=first;y<last;y++){
            for(int x=w/12;x<w-w/12;x++){
                const auto* p=rgba+4*(y*w+x);
                if(std::min({p[0],p[1],p[2]})<180)continue;
                // Bright stroke with local dark outline on opposite sides.
                auto dark=[&](int k){return p[4*k+1]<88 && p[4*k]<112 && p[4*k+2]<112;};
                if(!((dark(-radius)&&dark(radius))||(dark(-radius*w)&&dark(radius*w))))continue;
                ink[(y-first)*w+x]=1;
                rows[y]++;
            }
        }
        CaptionBox box{};
        int lines=0;
        for(int y=first;y<last;){
            if(rows[y]<w/56){++y;continue;}
            int a=y,b=y;
            for(;y<last&&y<=b+2;y++)if(rows[y]>=w/56)b=y;
            const int height=b-a+1;
            if(height<std::max(5,h/52)||height>h/11)continue;
            columns.assign(w,0);
            for(int j=a;j<=b;j++)for(int x=0;x<w;x++)
                columns[x]+=ink[(j-first)*w+x];
            int l=w,r=0,active=0,runs=0,dots=0;
            for(int x=0;x<w;x++)if(columns[x]){
                if(!x||!columns[x-1])runs++;
                l=std::min(l,x);r=x+1;
                active++; dots+=columns[x];
            }
            if(r-l<w/8 || std::abs(l+r-w)>w/6 || active*2<r-l || runs<3 ||
               dots*10<(r-l)*height || dots*10>6*(r-l)*height)continue;
            if(++lines>2 || (box && a-box.bottom>h/16))return {};
            if(!box)box={l,a,r,b+1};
            else {box.left=std::min(box.left,l);box.right=std::max(box.right,r);box.bottom=b+1;}
        }
        if(!box)return {};
        const int pad=radius+2;
        box.left=std::max(0,box.left-pad);box.right=std::min(w,box.right+pad);
        box.top=std::max(1,box.top-pad);box.bottom=std::min(h-1,box.bottom+pad);
        // Fill only text-bearing columns in the low-res QNN/guide image.
        // The original full-resolution movie is never modified.
        const int span=box.bottom-box.top+1;
        for(int x=box.left;x<box.right;x++){
            bool glyph=false;
            for(int y=std::max(first,box.top);y<std::min(last,box.bottom)&&!glyph;y++)
                for(int i=std::max(0,x-pad);i<std::min(w,x+pad+1);i++)
                    if(ink[(y-first)*w+i]){glyph=true;break;}
            if(!glyph)continue;
            auto* top=rgba+4*((box.top-1)*w+x);
            auto* bottom=rgba+4*(box.bottom*w+x);
            for(int t=1;t<span;t++)for(int k=0;k<3;k++)
                top[4*t*w+k]=uint8_t(((span-t)*top[k]+t*bottom[k]+span/2)/span);
        }
        return box;
    }
};
