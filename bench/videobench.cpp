#include "stereo.h"
#include "processor.h"
#include <sys/resource.h>
#include <thread>

int main(int argc,char** argv) try {
    require(argc==11,"videobench model W H video.mp4 repeats guided smooth paceHz span dump");
    int w=atoi(argv[2]),h=atoi(argv[3]),repeats=atoi(argv[5]);
    bool guided=atoi(argv[6]),smooth=atoi(argv[7]),dump=atoi(argv[10]);
    double rate=atof(argv[8]);
    float span=atof(argv[9]);
    require(repeats>0 && repeats<=200 && rate>=0 && rate<=120 && span>=0 && span<=.04f,"bad run parameters");
    auto begin=Clock::now();
    Engine e("vk",argv[1],w,h,2);
    require(e.zip,"videobench currently supports ZipDepth");
    Processor p(w,h);
    Stereo stereo(w,h,guided,span);
    fprintf(stderr,"init_ms=%.3f\n",ms(begin));
    std::vector<float> depths;
    if(dump) depths.resize(size_t(w)*h*100);
    struct Row {int pass,frame; int64_t pts; double start,decode,prep,infer,post,draw,finish; };
    std::vector<Row> rows;
    rows.reserve(100*repeats);
    for(int pass=0;pass<repeats;pass++) {
        Decoder decoder(argv[4]);
        auto origin=Clock::now();
        int i=0;
        while (true) {
            if (i>0 && rate>0) std::this_thread::sleep_until(origin+std::chrono::nanoseconds(int64_t(i*1e9/rate)));
            auto a=Clock::now();
            if(!decoder.next()) break;
            auto b=Clock::now();
            auto x=p.input(e,decoder);
            auto c=Clock::now();
            e.run(x,p.raw.data());
            auto d=Clock::now();
            p.post(smooth && i>0);
            auto f=Clock::now();
            stereo.render(decoder,p.dl.data());
            decoder.release();
            auto g=Clock::now();
            rows.push_back({pass,i,decoder.pts,ms(origin,a),ms(a,b),ms(b,c),ms(c,d),ms(d,f),ms(f,g),ms(origin,g)});
            if (dump && pass==0 && i<100) {
                for(int j=0;j<p.n;j++) depths[size_t(i)*p.n+j]=p.dl[2*j];
            }
            i++;
        }
        require(dump ? i==100 : i>0,"unexpected AVC clip length");
    }
    if (dump) {
        // Capture the actual final two 1920x1080 views outside the timed interval.
        stereo.snapshot();
        FILE* fp=fopen("video.f32","wb");
        require(fp && fwrite(depths.data(),sizeof(float),depths.size(),fp)==depths.size(),"write failed");
        fclose(fp);
    }
    struct rusage u{};
    getrusage(RUSAGE_SELF,&u);
    fprintf(stderr,"maxrss_kib=%ld\n",u.ru_maxrss);
    puts("pass,i,pts_us,start_ms,decode_ms,prep_ms,infer_ms,post_ms,draw_ms,finish_ms");
    for(const auto& r:rows)
        printf("%d,%d,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",r.pass,r.frame,(long long)r.pts,
               r.start,r.decode,r.prep,r.infer,r.post,r.draw,r.finish);
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"ERROR: %s\n",e.what());
    return 2;
}
