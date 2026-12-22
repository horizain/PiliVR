#include "../native/disparity.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

// Frozen v0.5.1 reference (before the border fade in the old shader).
static void reference(const float* src,float* dst,int w,int h,float shift){
    std::vector<float> up(w);
    float step=.54f/(shift*w);
    for(int y=0;y<h;y++,src+=w,dst+=w){
        float a=0,b=1;
        for(int x=0;x<w;x++){
            float z=src[x]-.5f,d=.5f+z*(1.22f-.88f*z*z);
            up[x]=a=std::max(d,a-step);
            dst[x]=b=std::min(d,b+step);
        }
        a=0;b=1;
        for(int x=w-1;x>=0;x--){
            a=std::max(up[x],a-step);
            b=std::min(dst[x],b+step);
            dst[x]=(a+b)*.5f;
        }
    }
}

struct Stats {
    double sum=0,square=0,mid=0,gradient2=0,risk=0,shear2=0,local=0;
    long long n=0,m=0,pairs=0;
    void add(float offset,float dx,float dy,float raw){
        n++;sum+=offset;square+=offset*offset;
        gradient2+=dx*dx;shear2+=dy*dy;risk+=std::abs(dx)>.2f;
        if(raw>.3f&&raw<.7f){mid+=std::abs(offset);m++;}
    }
    void print(){
        printf(",%.3f,%.3f,%.3f,%.3f,%.3f,%.3f",2*sqrt(square/n-(sum/n)*(sum/n)),
            2*mid/m,100*sqrt(gradient2/n),100*risk/n,100*sqrt(shear2/n),local/pairs);
    }
};

int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    if(argc!=2 && argc!=3)return 2;
    constexpr int w=384,h=224,N=w*h,W=1920,H=1080;
    Disparity filter;
    std::vector<float> raw(N),old(N);
    puts("clip,level,old_sd_px,old_mid_px,old_dx_rms_pct,old_risk_pct,old_dy_rms_pct,old_local_px,new_sd_px,new_mid_px,new_dx_rms_pct,new_risk_pct,new_dy_rms_pct,new_local_px");
    for(auto name:{"pedestrian_area","sunflower","rush_hour"})for(int level:{1,2,3}){
        std::ifstream input(std::string(argv[1])+"/zip_384_"+name+"_hd.f32",std::ios::binary);
        std::ofstream maps;
        if(argc==3 && level==2)maps.open(std::string(argv[2])+"/"+name+".bin",std::ios::binary);
        float shift=eyeShift(level,10000);
        Stats a,b;
        for(int frame=0;frame<100;frame++){
            if(!input.read((char*)raw.data(),N*sizeof(float))) return 3;
            reference(raw.data(),old.data(),w,h,shift);
            auto data=filter.prepare(raw.data(),w,h,shift);
            if(argc==3 && level==2){
                maps.write(reinterpret_cast<const char*>(old.data()),N*sizeof(float));
                maps.write(reinterpret_cast<const char*>(data),N*sizeof(float));
                if(!maps)return 4;
            }
            // Sample at depth texel centres. x spacing = 5 film pixels.
            for(int y=0;y<h;y++){
                float last[2]={};
                for(int x=0;x<w;x++){
                    int i=y*w+x;
                    float t=std::min(1.f,(std::min(x,w-1-x)+.5f)/(.024f*w));
                    float fade=t*t*(3-2*t);
                    for(int k=0;k<2;k++){
                        auto p=k?data:old.data();
                        float scale=(k?1.f:fade)*shift*W;
                        float offset=(p[i]-.5f)*scale;
                        float dx=x?(offset-last[k])*w/W:0;
                        float dy=y?(p[i]-p[i-w])*scale*h/H:0;
                        if(k){
                            assert(std::abs(dx)<.4201f&&std::abs(dy)<.5201f);
                            assert(x+offset*w/W>=0&&x+offset*w/W<=w-1);
                        }
                        Stats& stats=k?b:a;
                        stats.add(offset,dx,dy,raw[i]);
                        // Relative separation of pixels 100 film pixels apart,
                        // excluding the outer 5% and already extreme depth jumps.
                        if(x>=40 && x<w-20 && std::abs(raw[i]-raw[i-20])<.25f){
                            stats.local+=2*scale*std::abs(p[i]-p[i-20]);
                            stats.pairs++;
                        }
                        last[k]=offset;
                    }
                }
            }
        }
        printf("%s,%d",name,level);a.print();b.print();puts("");
        assert(b.gradient2<a.gradient2 && b.shear2<a.shear2 && b.local>a.local);
        assert(b.square/b.n-std::pow(b.sum/b.n,2)>a.square/a.n-std::pow(a.sum/a.n,2));
    }
}
