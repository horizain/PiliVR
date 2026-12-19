#include "engine.h"
#include <sys/resource.h>
#include <thread>

// Output storage is allocated before the loop and written after it. No ADB transfers
// or file writes occur in the timed part of a sample. VK extraction includes readback.
int main(int argc, char** argv) try {
    require(argc == 13, "depthbench backend model W H threads rgbFile sourceW sourceH warmup iterations dumpFile|- rateHz");
    const int w = atoi(argv[3]), h = atoi(argv[4]), threads = atoi(argv[5]);
    const int sw = atoi(argv[7]), sh = atoi(argv[8]), warmup = atoi(argv[9]), count = atoi(argv[10]);
    const bool dump = std::string(argv[11]) != "-";
    const double rate = atof(argv[12]);
    require(sw > 0 && sw <= 4096 && sh > 0 && sh <= 4096 && count > 0 && count <= 20000 &&
            warmup >= 0 && rate >= 0, "invalid input parameters");
    size_t bytes = size_t(sw)*sh*3;
    FILE* f = fopen(argv[6], "rb");
    require(f, "cannot open RGB");
    fseek(f,0,SEEK_END);
    size_t size = ftell(f);
    rewind(f);
    require(size > 0 && size < (1ull<<30) && size % bytes == 0, "invalid RGB file size");
    std::vector<unsigned char> rgb(size);
    require(fread(rgb.data(), 1, size, f) == size, "short read");
    fclose(f);
    int frames = size / bytes;
    auto init = Clock::now();
    Engine e(argv[1], argv[2], w, h, threads);
    fprintf(stderr, "init_ms=%.3f frames=%d\n", ms(init), frames);
    size_t npix = size_t(w)*h;
    require(npix*(dump ? count : 1) < (1u<<27), "output exceeds 512 MiB");
    std::vector<float> results(npix*(dump ? count : 1));
    struct Row { int i, frame; double start, prep, run, finish; float low, high; };
    std::vector<Row> rows;
    rows.reserve(warmup+count);
    auto origin = Clock::now();
    for (int i = -warmup; i < count; ++i) {
        if (i == 0) origin = Clock::now();
        if (i > 0 && rate > 0)
            std::this_thread::sleep_until(origin + std::chrono::nanoseconds(int64_t(i*1e9/rate)));
        int frame = (i < 0 ? -i : i) % frames;
        float* d = results.data() + (dump && i > 0 ? size_t(i)*npix : 0);
        auto start = Clock::now();
        auto m = e.prepare(rgb.data() + frame*bytes, sw, sh);
        auto prepped = Clock::now();
        e.run(m,d);
        auto inferred = Clock::now();
        float lo = d[0], hi = lo;
        for (size_t k=0; k<npix; ++k) {
            if (!std::isfinite(d[k])) throw std::runtime_error("nonfinite depth");
            lo = std::min(lo,d[k]);
            hi = std::max(hi,d[k]);
        }
        require(hi-lo > 1e-6f, "flat depth");
        auto done = Clock::now();
        rows.push_back({i,frame,ms(origin,start),ms(start,prepped),ms(prepped,inferred),ms(origin,done),lo,hi});
    }
    struct rusage u{};
    getrusage(RUSAGE_SELF, &u);
    fprintf(stderr, "maxrss_kib=%ld\n", u.ru_maxrss);
    if (dump) {
        FILE* out = fopen(argv[11],"wb");
        require(out && fwrite(results.data(),sizeof(float),results.size(),out) == results.size(),
                "write output failed");
        fclose(out);
    }
    puts("i,frame,start_ms,prep_ms,infer_ms,finish_ms,min,max");
    for (const auto& r : rows) printf("%d,%d,%.4f,%.4f,%.4f,%.4f,%.7g,%.7g\n",
        r.i,r.frame,r.start,r.prep,r.run,r.finish,r.low,r.high);
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"ERROR: %s\n",e.what());
    return 2;
}
