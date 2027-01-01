#include "../native/depth_normalization.h"
#include "../native/immersive_geometry.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

static void testStrengthChanges(){
    constexpr int64_t ms=1000000;
    for(int a:{1,2,3})for(int b:{1,2,3}){
        StereoLevelTransition ramp;
        const float first=eyeShift(a,10000),last=eyeShift(b,10000);
        assert(ramp.gain(a,0,false)==1.f);
        float prev=first;
        for(int i=0;i<=300;i+=10){
            const float gain=ramp.gain(b,ms*(i+1),true);
            const float cur=gain*last;
            assert((cur-prev)*(last-first)>=-1.e-9f);
            assert(std::abs(cur-prev)<.0015f);
            if(!i)assert(std::abs(cur-first)<1.e-7f);
            if(i>=240)assert(gain==1.f);
            const auto p=stereoProjection(b,12500,135,1.12f,.27f,0,5.2f,3.1f,true,gain);
            assert(p.shift<=.048f && -2.f*p.leftOffset(.5f)*5.2f<=.056001f);
            prev=cur;
        }
        ramp.gain(a,320*ms,true);
        const float midway=first*ramp.gain(a,440*ms,true);
        assert(std::abs(midway-last*ramp.gain(b,440*ms,true))<1.e-7f);
        assert(ramp.gain(a,443*ms,false)==1.f);
        assert(ramp.gain(0,445*ms,true)==1.f);
        assert(ramp.gain(b,450*ms,true)==1.f);
    }
    std::cout<<"PASS stereo level transitions, reversals and history resets\n";
}

static void testProjection(){
    int cases=0;
    for(int level:{0,1,2,3})for(int baseline:{8000,10000,12500})for(int pct:{75,100,115,135})
    for(float w:{3.2f,5.2f,7.2f})for(float d:{2.2f,3.1f,5.f})for(float scale:{0.f,.6f,1.f,1.12f})
    for(float conv:{.13f,.16f,.25f})for(bool tracked:{false,true}){
        float lastNear=-1.f,lastFar=-1.f;
        for(int step=-3;step<=3;++step){
            const auto p=stereoProjection(level,baseline,pct,scale,conv,6*step,w,d,tracked);
            const auto text=stereoProjection(level,baseline,pct,1.f,.16f,0,w,d,tracked);
            assert(p.referenceShift==text.shift);
            const float near=p.leftOffset(1.f),far=p.leftOffset(.5f);
            assert(near>=0.f && far<=0.f && near>=lastNear && far>=lastFar);
            assert(-2.f*far*w<=.056001f && -2.f*far*w/d<=.019551f);
            const float shift=computeFovSafeShift(eyeShift(level,baseline)*pct*.01f,w,d)*scale;
            assert(std::abs(p.shift-(tracked?std::min(.048f,shift):shift))<1.e-6f);
            if(p.shift==0.f)assert(near==0.f && far==0.f);
            else if(step>0)assert(near>lastNear);
            lastNear=near;lastFar=far;++cases;
        }
    }
    const auto p=stereoProjection(3,10000,135,1.f,.16f,0,5.2f,3.1f,true);
    auto head=updateHeadParallax(.08f,0.f,3.1f,p.shift,0.f,true,{});
    float hp=std::min(head.x,std::min(p.shift*.32f,.054f-p.shift));
    const float delta=1920.f*hp*(p.leftOffset(1.f)-p.leftOffset(.5f))/p.shift;
    assert(delta>1.f && p.shift+hp<=.054f);
    std::cout<<"PASS "<<cases<<" projection cases, tracked 135% relative travel "<<delta<<"px\n";
}

static void testFramingAndSmallSubject(){
    int bins[512]{};
    bins[0]=801;bins[511]=199;
    const float before=stereoBandMean(bins,1000,70,90);
    bins[0]=799;bins[511]=201;
    assert(std::abs(stereoBandMean(bins,1000,70,90)-before)<6.f);
    StereoScene normal,close;
    normal.update(.4f,.75f,.6f,0.f,true);
    close.update(.8f,.95f,.6f,0.f,true);
    assert(close.scale<normal.scale);
    StereoScene pumping=normal;
    for(int i=0;i<60;++i)pumping.update(.4f,.75f,i%2?.592f:.608f,0.f,false);
    assert(pumping.scale==normal.scale);
    for(int i=0;i<30;++i){
        const float prev=pumping.scale;
        pumping.update(.4f,.75f,1.f,0.f,false);
        assert(pumping.scale>prev && pumping.scale-prev<=.00301f);
    }
    assert(pumping.scale>normal.scale+.05f);
    StereoScene pan=normal,still=normal;
    for(int i=0;i<10;++i){
        pan.update(.8f,.95f,.6f,1.f,false);
        still.update(.8f,.95f,.6f,0.f,false);
    }
    assert(pan.conv<still.conv);
    pan.update(.8f,.95f,.6f,1.f,true);
    assert(pan.conv==close.conv && pan.scale==close.scale);

    // Indoor room with angled side walls (~0.50..0.68), deep doorway (0.12),
    // and a narrow standing person (~10% / ~5% width at 0.90) must soften
    // pop-out while close-ups and gradual corridors retain full depth.
    constexpr int W=518,H=294;
    auto makeRoom=[&](float personWidth,float personHeight,float yTop){
        std::vector<float> img(size_t(W)*H,0.52f);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            if(y>(H*76)/100) img[y*W+x]=0.76f;
            else if(x<(W*48)/100) img[y*W+x]=0.68f-0.22f*(float(x)/float((W*48)/100));
            else if(x<(W*68)/100) img[y*W+x]=0.12f;
            else img[y*W+x]=0.46f+0.24f*(float(x-(W*68)/100)/float(W-(W*68)/100));
        }
        const int cx=W/2,hw=std::max(2,int(0.5f*personWidth*W));
        const int y0=int(yTop*H),y1=std::min(H,int((yTop+personHeight)*H));
        for(int y=y0;y<y1;++y)for(int x=std::max(0,cx-hw);x<std::min(W,cx+hw);++x) img[y*W+x]=0.90f;
        return img;
    };
    const auto fullBody=makeRoom(0.10f,0.72f,0.18f);
    const auto distant=makeRoom(0.05f,0.42f,0.34f);
    const auto closeup=makeRoom(0.48f,0.85f,0.10f);
    std::vector<float> corridor(size_t(W)*H);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        const float dx=std::abs(float(x)/W-0.5f)*2.f;
        const float dy=std::max(0.f,(float(y)/H-0.5f)*2.f);
        corridor[y*W+x]=0.15f+0.65f*std::max(dx,dy);
    }
    Disparity disp;
    auto depth=[&](const std::vector<float>& img,float shift,int x=W/2){
        return disp.prepare(img.data(),W,H,shift)[H/2*W+x];
    };
    const float wide=depth(fullBody,.027f),small=depth(distant,.027f);
    const float closeUp=depth(closeup,.027f),gradual=depth(corridor,.027f,W/4);
    assert(small>.64f && small<wide-.05f);
    assert(std::abs(wide-closeUp)<.025f && closeUp>.90f);
    assert(std::abs(gradual-Disparity::remap(corridor[H/2*W+W/4]))<.025f);
    // Below Standard shift, projectedSupportShift scales inversely with shift;
    // above Standard shift, it holds the Standard width budget so Enhanced is not canceled out.
    assert(depth(distant,.014f)>depth(distant,.023f));
    const float smallEnh=depth(distant,.036f);
    assert(smallEnh>.80f && smallEnh<=depth(distant,.023f)+1e-5f);
    // The active fallback must still gain visible separation in Enhanced,
    // even after limiting the slope on a narrow subject.
    const float smallStd=depth(distant,.023f);
    assert(.036f*(smallEnh-.5f)>1.25f*.023f*(smallStd-.5f));
    // A small isolated subject can be width-limited on the single-layer fallback.
    // Measure projected separation, not the unscaled value in the map.
    auto separation=[&](float shift){
        float row[64]={},marker[64],dst[64];
        std::fill_n(row+20,10,.5f);
        Disparity::seedRow(row,marker,64,Disparity::kWidthFraction/(518*Disparity::projectedSupportShift(shift)));
        Disparity::reconstructRow(row,marker,dst,64);
        return shift*(dst[24]-dst[10])*2*518;
    };
    const float standard=eyeShift(2,10000),enhanced=eyeShift(3,10000);
    assert(std::abs(separation(standard)-10*Disparity::kWidthFraction)<1.e-4f);
    assert(std::abs(separation(enhanced)/separation(standard)-enhanced/standard)<1.e-4f);
    assert(separation(enhanced)>separation(standard)*1.50f);
    float previous=0.f;
    for(int k=1;k<=60;k++){
        const float sh=.001f*k;
        const float current=separation(sh);
        assert(current+1.e-5f>=previous);
        assert(current<=10*Disparity::kWidthFraction*std::max(1.f,sh/standard)+1.e-5f);
        previous=current;
    }
    // A distant change in a different foreground component must not
    // re-scale the subject, even when that component is much larger.
    auto sideWall=distant;
    for(int y=0;y<H;++y)std::fill_n(sideWall.begin()+y*W,W/3,.96f);
    assert(std::abs(depth(sideWall,.027f)-small)<1.e-5f);
    std::cout<<"PASS framing, pan damping, cut reset and local indoor depth ("
             <<wide<<", "<<small<<", close="<<closeUp<<", corridor="<<gradual<<")\n";
}

static void testNormalization(){
    const int w=96,h=64;
    pilivr::DepthNormalization z(w,h),clean(w,h);
    std::vector<float> raw(w*h);
    // Similar luma, different chroma and depth range. The second stage
    // must detect the edit, and the first displayed map must match a cold start.
    auto shot=[&](bool next,int dx){
        for(int i=0;i<w*h;++i){
            int stripe=(((i%w+dx)/8)&1)*72;
            z.rgba[i*4]=next?32+stripe:176+stripe;
            z.rgba[i*4+1]=next?88+stripe:46+stripe;
            z.rgba[i*4+2]=32+stripe;
            z.rgba[i*4+3]=255;
            raw[i]=(next?2.f:0.f)+float(i%w)/w;
        }
    };
    shot(false,0);
    z.normalize(raw.data(),false,true,true,false);
    shot(false,8);
    assert(!z.normalize(raw.data(),false,false,true,false,nullptr,20.f));
    assert(!z.lastTempParams.reset && !z.lastTempParams.affineApplied);
    shot(true,8);
    clean.rgba=z.rgba;
    clean.normalize(raw.data(),false,true,true,false);
    assert(z.normalize(raw.data(),false,false,true,false));
    assert(z.lastTempParams.reset && z.smooth==clean.smooth && z.framing.conv==clean.framing.conv);
    assert(z.normalize(raw.data(),false,true,true,false,nullptr,20.f));
    assert(z.lastTempParams.reset);
    raw[10]=NAN;
    assert(z.normalize(raw.data(),false,false,true,false));
    assert(!z.history && z.smooth[0]==.5f);
    std::cout<<"PASS pan continuity, equal-luma edit, explicit cut and invalid prediction\n";
}

static void testBimodalNormalization(){
    // Perturb the foreground by one sample around both quartiles and
    // across the whole shoulder. Test cold starts and streaming separately.
    for(int w:{448,518}){
        const int h=w==448?252:294,n=w*h;
        pilivr::DepthNormalization z(w,h);
        std::vector<float> raw(n);
        for(int i=0;i<n;++i){
            std::fill_n(&z.rgba[4*i],3,((i%w/3+i/w/11)%2)?155:110);
            z.rgba[4*i+3]=255;
        }
        float worst=0;
        for(int percent=18;percent<=32;++percent)for(int count:{n*percent/100,n-n*percent/100}){
            std::fill_n(raw.begin(),count,.89f);
            std::fill(raw.begin()+count,raw.end(),.34f);
            for(bool reset:{true,false}){
                float prev=0;
                StereoScene previous;
                for(int t=0;t<4;++t){
                    raw[count-1]=t==0?.34f:.89f;
                    raw[count]=t==2?.89f:.34f;
                    z.normalize(raw.data(),false,reset || !t,true,false);
                    const float current=z.smooth[w];
                    assert(std::isfinite(current) && current>.70f);
                    if(t){
                        worst=std::max(worst,std::abs(current-prev));
                        assert(std::abs(z.framing.scale-previous.scale)<.001f);
                        assert(std::abs(z.framing.conv-previous.conv)<.001f);
                    }
                    prev=current;
                    previous=z.framing;
                }
            }
        }
        assert(worst<.001f);
        std::cout<<"PASS "<<w<<" one-pixel quartile sweep, max depth change "<<worst<<"\n";
    }
    // A late chroma cut must seed the same upper bound as an explicit cut.
    constexpr int w=448,h=252;
    pilivr::DepthNormalization z(w,h),cold(w,h);
    std::vector<float> raw(w*h);
    for(int i=0;i<w*h;++i){
        const int x=i%w,y=i/w;
        std::fill_n(&z.rgba[4*i],3,(x<100 || x>=340) && (x/3+y/11)%2?155:110);
        z.rgba[4*i+3]=255;
        raw[i]=x<64?.30f:.34f;
    }
    for(int i=0;i<4;++i)z.normalize(raw.data(),false,!i,true,false);
    for(int i=0;i<w*h;++i){
        const int x=i%w;
        if(x>=134 && x<310){
            z.rgba[4*i]=250;
            z.rgba[4*i+1]=z.rgba[4*i+2]=67;
            if(x<218)raw[i]=.89f;
        }
    }
    cold.rgba=z.rgba;
    cold.normalize(raw.data(),false,true,true,false);
    assert(z.normalize(raw.data(),false,false,true,false));
    assert(cold.smooth[150]>.73f && cold.smooth[150]<.76f);
    assert(z.smooth==cold.smooth && z.hiState==cold.hiState);
    std::cout<<"PASS bimodal one-pixel continuity and late-cut parity\n";
}

int main(){
  testStrengthChanges();
  testBimodalNormalization();
  testProjection();
  testFramingAndSmallSubject();
  testNormalization();
  for(float space: {.75f,1.f,1.15f,1.35f}){
    float prev=-1;
    for(int i=0;i<=10000;i++){
      float d=Disparity::remap(i/10000.f,space);
      assert(std::isfinite(d)&&d>=0.f&&d<=1.f&&d>=prev);
      prev=d;
    }
    assert(Disparity::remap(.5f,space)>.5f);
    assert(std::abs(Disparity::remap(0.f,space)-.5f)<1e-6f);
    assert(std::abs(Disparity::remap(1.f,space)-1.f)<1e-6f);
  }
  assert(std::abs(Disparity::remap(.72f,1.35f)-Disparity::remap(.72f,1.f))<1e-6f);
  assert(std::abs(Disparity::remap(.9f,1.35f)-Disparity::remap(.9f,1.f))<1e-6f);
  // The depth-map preview undoes the fixed remap() curve on 3D frames.
  for(float space: {.75f,1.f,1.35f})for(int i=0;i<=10000;i+=97){
    float t=i/10000.f;
    assert(std::abs(Disparity::unmap(Disparity::remap(t,space),space)-t)<2e-3f);
  }
  Disparity d; std::vector<float> z(384*224,0.f);
  for(float space: {.75f,1.f,1.35f}){ auto out=d.prepare(z.data(),384,224,.01f,16.f/9,space); for(float v:std::vector<float>(out,out+384*224)) assert(v==.5f); }
  std::cout<<"PASS monotone spaceDepth 75..135, fixed screen endpoints, total shift gain\n";
}
