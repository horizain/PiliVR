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
    static bool appendLine(CaptionBox& box,int& lines,CaptionBox next,int w,int h){
        if(++lines>2)return false;
        if(box && next.top-box.bottom>h/16){
#ifdef PILI_HYBRID_518
            // Instrument panels can contain a second, unrelated string
            // of numbers. Never protect the entire band between them.
            if(w!=518 || h!=294 || box.bottom>=h*5/6 || next.top<h*5/6)return false;
            box={};
#else
            (void)w;
            return false;
#endif
        }
        if(!box)box=next;
        else{
            box.left=std::min(box.left,next.left);
            box.right=std::max(box.right,next.right);
            box.bottom=next.bottom;
        }
        return true;
    }
#ifdef PILI_HYBRID_518
    // In the 518x294 guide, unrelated marks can join two lines of text
    // into one tall component. Count support across each row first.
    static constexpr int lowerBand=210;
    CaptionBox broadLines(int w,int first,int last){
        // Exclude the same side margins as the thin-stroke search.
        // Above the usual subtitle position, demand more text and
        // stronger contrast.
        constexpr int block=25;
        const int pad=w/15,bins=(w-2*pad)/block;
        std::fill(rows.begin(),rows.end(),0);
        for(int y=first;y<last;++y){
            const uint8_t* ptr=ink.data()+(y-first)*w+pad;
            int dense=0,distinct=0,dots=0;
            for(int i=0;i<bins;i++,ptr+=block){
                int strokes=0,bright=0;
                for(int j=0;j<block;++j){
                    strokes+=ptr[j]!=0;
                    bright+=ptr[j]==2;
                }
                dots+=strokes;
                dense+=strokes>=2;distinct+=bright!=0;
            }
            if(dense>=5 && dots>=20 && distinct>=4)rows[y]=dense;
        }
        CaptionBox result{};
        int n=0;
        for(int y=first;y<last;){
            if(!rows[y]){++y;continue;}
            int a=y,b=y,count=0,votes=0;
            for(;y<last && y<=b+2;++y)if(rows[y]){
                b=y;++count;votes+=rows[y];
            }
            if(a==first || count<5 || votes<40 || b-a>23 || count*2<b-a+1)continue;
            int l=w,r=0,active=0,strong=0,dots=0,most=0;
            for(int bin=0;bin<bins;bin++){
                int blockStart=pad+bin*block;
                int amount=0,clear=0;
                for(int j=a;j<=b;j++){
                    const uint8_t* ptr=ink.data()+(j-first)*w+blockStart;
                    for(int x=0;x<block;x++){
                        amount+=ptr[x]!=0;
                        clear+=ptr[x]==2;
                    }
                }
                if(amount<b-a+2 || clear<3)continue;
                l=std::min(l,blockStart);r=blockStart+block;
                ++active;most=std::max(most,amount);
                strong+=clear;dots+=amount;
            }
            const bool distinct=strong*5>=2*dots && dots>=45*(b-a+1);
            if(active<(distinct?6:9) || std::abs(l+r-w)>w/4 || dots<28*(b-a+1) ||
               strong*5<dots || dots*10>6*active*block*(b-a+1) || most*4>dots)continue;
            if(a<lowerBand && !distinct)continue;
            // A rolling line can remain readable during its replacement.
            // Only join distant lines within one compact lower block.
            ++n;
            if(!result){result={l,a,r,b+1};continue;}
            const bool rolling=result.top>=lowerBand && r-l>w/2 && result.right-result.left>w/2;
            if(n>(rolling?3:2) || b-result.top>63 || a-result.bottom>(rolling?37:26))return {};
            result.left=std::min(result.left,l);
            result.right=std::max(result.right,r);
            result.bottom=b+1;
        }
        return result;
    }

    // A thin outline may lose one side at model resolution. Search short
    // bright ridges in four directions. Require a cluster of nearby ridges
    // before counting a row, to keep isolated highlights out of the band.
    // On a bright slide the white strokes may disappear into the
    // background. In that case look for the narrow dark outlines.
    template<bool negative=false>
    CaptionBox thinLetters(const uint8_t* rgba,int w,int h,int first,int last){
        std::fill(ink.begin(),ink.end(),0);
        constexpr int radius=3;
        for(int y=first;y<last;++y){
            for(int x=w/15;x<w-w/15;++x){
                const auto* p=rgba+4*(y*w+x);
                const int low=std::min({p[0],p[1],p[2]});
                // Dialogues often alternate between white and yellow
                // subtitles. Both have a strong green channel against
                // a dark outline. Keep the inverse-polarity pass neutral.
                const bool yellow=!negative && p[0]>=182 && p[1]>=151 &&
                    p[0]+23>=p[1] && int(p[2])+46<p[1];
                if(!yellow && ((negative?low>148:low<157) ||
                               std::max({p[0],p[1],p[2]})-low>37))continue;
                auto value=[](const uint8_t* q){
                    return negative?255-std::min({q[0],q[1],q[2]}):int(q[1]);
                };
                int contrast=0;
                for(int step:{1,w,w+1,w-1}){
                    int l=255,r=255;
                    for(int i=1;i<=radius;++i){
                        l=std::min(l,value(p-4*i*step));
                        r=std::min(r,value(p+4*i*step));
                    }
                    contrast=std::max(contrast,value(p)-std::max(l,r));
                }
                if(contrast>=83)ink[(y-first)*w+x]=contrast>=136?2:1;
            }
        }
        if constexpr(!negative){
            if(auto extensive=broadLines(w,first,last))return extensive;
        }
        // Sliding 11 by 7 window. Reuse both histograms without allocating.
        std::fill(rows.begin(),rows.end(),0);
        columns.assign(w,0);
        for(int y=first-3;y<last;++y){
            if(y+3<last)for(int x=0;x<w;++x)columns[x]+=ink[(y+3-first)*w+x];
            if(y-4>=first)for(int x=0;x<w;++x)columns[x]-=ink[(y-4-first)*w+x];
            if(y<first)continue;
            int count=0;
            for(int x=0;x<w-5;++x){
                if(x>5)count-=columns[x-6];
                count+=columns[x+5];
                if(count>16 && ink[(y-first)*w+x])++rows[y];
            }
        }
        CaptionBox box{};
        int lines=0;
        for(int y=first;y<last;){
            if(rows[y]<4){++y;continue;}
            int a=y,b=y;
            for(;y<last&&y<=b+2;++y)if(rows[y]>=4)b=y;
            const int height=b-a+1;
            if(height<5 || height>h/11)continue;
            std::fill(columns.begin(),columns.end(),0);
            for(int j=a;j<=b;++j)for(int x=0;x<w;++x)
                columns[x]+=ink[(j-first)*w+x]!=0;

            // Walk from the center to the ends of the text. A column of
            // watermarks or another isolated bright patch gets no vote.
            auto end=[&](int step){
                const int gap=std::max(height*5/4,w/32);
                int x=w/2;
                while(std::abs(x-w/2)<gap&&!columns[x])x+=step;
                if(std::abs(x-w/2)>=gap)return -1;
                int lastInk=x,empty=0;
                for(int i=x;i>=0&&i<w;i+=step){
                    empty=columns[i]>1?0:empty+1;
                    if(empty>std::max(3,height/2))break;
                    if(columns[i])lastInk=i;
                }
                return lastInk;
            };
            int l=end(-1),r=end(1)+1;
            const int width=r-l;
            if(l<0 || width<w/14 || width>w*4/5 || std::abs(l+r-w)>w/10)continue;
            int active=0,total=0,strong=0,narrow=0,empty=0,gap=0;
            for(int x=l;x<r;++x){
                total+=columns[x];
                if(columns[x]){
                    ++active;empty=0;
                    if(columns[x]<=height*2/3)++narrow;
                }else gap=std::max(gap,++empty);
                for(int j=a;j<=b;j++)strong+=ink[(j-first)*w+x]==2;
            }
            const int area=width*height;
            if(active*3<width*2 || narrow*2<active || gap>height ||
               total*8<area || total*10>6*area || strong*6<total)continue;
            if(negative){
                if(a<h*7/10 || height<7 || width<w/9)continue;
                int paper=0;
                for(int y=a;y<=b;++y)for(int x=l;x<r;++x){
                    const auto* p=rgba+4*(y*w+x);
                    paper+=std::min({p[0],p[1],p[2]})>191;
                }
                if(paper*10<area*4)continue;
            }
            if(!appendLine(box,lines,{l,a,r,b+1},w,h))return {};
        }
        return box;
    }
#endif
public:
    CaptionBox apply(uint8_t* rgba,int w,int h){
        if(!rgba||w<240||h<128)return {};
#ifdef PILI_HYBRID_518
        bool ambiguous=false;
#endif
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
#ifdef PILI_HYBRID_518
                // Independent highlights can be as bright as a letter.
                // Only let a column set the width of a 518 line if the
                // surrounding glyph-sized region supports a stroke.
                if(w==518 && h==294 && columns[x]<=radius){
                    int support=0;
                    for(int k=std::max(0,x-height);k<=std::min(w-1,x+height) && support<=radius;++k)
                        support+=columns[k];
                    if(support<=radius)continue;
                }
#endif
                if(!x||!columns[x-1])runs++;
                l=std::min(l,x);r=x+1;
                active++; dots+=columns[x];
            }
            if(r-l<w/8 || std::abs(l+r-w)>w/6 || active*2<r-l || runs<3 ||
               dots*10<(r-l)*height || dots*10>6*(r-l)*height)continue;
            if(!appendLine(box,lines,{l,a,r,b+1},w,h)){
#ifdef PILI_HYBRID_518
                if(w==518 && h==294){ambiguous=true;break;}
#endif
                return {};
            }
        }
#ifdef PILI_HYBRID_518
        if(w==518 && h==294){
            auto partial=[&]{return !box || (box.bottom<3*h/4 && box.right-box.left<w/5);};
            const auto candidate=thinLetters(rgba,w,h,first,last);
            if(ambiguous){
                if(!candidate || candidate.right-candidate.left<=w/2 ||
                   candidate.bottom-candidate.top<h/9 || candidate.top<lowerBand)return {};
                box=candidate;
            }else if(partial())box=candidate;
            else if(candidate && candidate.right-candidate.left>w/2 &&
                    candidate.top<=box.bottom && candidate.bottom>=box.top &&
                    std::max(box.bottom,candidate.bottom)-std::min(box.top,candidate.top)<=h/4 &&
                    (candidate.top+4<box.top || candidate.bottom>box.bottom+4)){
                // Preserve the known ends of the existing line. Only
                // grow the box if more writing appeared above or below.
                box={std::min(box.left,candidate.left),std::min(box.top,candidate.top),
                     std::max(box.right,candidate.right),std::max(box.bottom,candidate.bottom)};
            }
            if(partial() || box.top==first){
                // A clipped ridge at the first scanned row can be part
                // of an object. Only accept a complete line. Cheap reject
                // before scanning the opposite polarity on dark footage.
                box={};
                int white=0;
                for(int y=h*7/10;y<last;y+=2)for(int x=w/3;x<2*w/3;x+=2){
                    const auto* p=rgba+4*(y*w+x);
                    white+=std::min({p[0],p[1],p[2]})>191;
                }
                if(white>100)box=thinLetters<true>(rgba,w,h,first,last);
            }
            if(box){
                // A few strong lower strokes can satisfy the original
                // detector even when the upper strokes are faint.
                int margin=std::max(0,(15-(box.bottom-box.top))/2);
                box.top-=margin;box.bottom+=margin;
                // On centered lines the weaker end may be just a dash
                // or punctuation. Include its mirror within one glyph.
                int excess=std::clamp(box.left+box.right-w,-h/14,h/14);
                box.left-=std::max(excess,0);
                box.right-=std::min(excess,0);
            }
        }
#endif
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
