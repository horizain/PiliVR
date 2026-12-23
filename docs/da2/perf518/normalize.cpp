// The two Zip implementations come from the exact commits in reproduce.py.
#include "zip.inc"
#include <fstream>
#include <string>
#include <stdexcept>

void compare(int width, int height, int mode) {
    Before a(width, height);
    After b(width, height);
    std::vector<float> raw(a.n);
    std::vector<uint16_t> fw(120 * 67 * 4), bw(fw);
    for (size_t i = 0; i < fw.size(); i += 4) {
        fw[i] = 0x4000;
        bw[i] = 0xc000;
    }
    int pairs = 0;
    for (int j = 0; j < 24; ++j) {
        for (int i = 0; i < a.n; ++i) {
            int x = i % width, y = i / width;
            raw[i] = (x + j * .25f) / width + .002f * (y % 20);
            for (int k = 0; k < 3; ++k)
                a.rgba[4 * i + k] = (j == 8 || y < j % 8 * 4 || y >= height - j % 8 * 4 ||
                                     x < j % 5 * 6 || x >= width - j % 5 * 6)
                                        ? 0
                                        : ((x + y + k + j) % 100 + (j >= 12 ? 128 : 8));
        }
        if (j == 20)
            raw[3] = NAN;
        b.rgba = a.rgba;
        const bool cut = j == 5;
        if (cut)
            a.history = b.history = false;
        const bool motion = mode == 2 && a.history;
        bool ca = a.normalize(raw.data(), motion, cut, mode == 1, mode == 2);
        bool cb = b.normalize(raw.data(), motion, cut, mode == 1, mode == 2);
        assert(ca == cb && a.history == b.history && a.convState == b.convState &&
               a.sceneScale == b.sceneScale);
        if (motion && !ca) {
            assert(a.previousDepth == b.previousDepth && a.previousLuma == b.previousLuma);
            a.blendMotion(fw, bw);
            b.blendMotion(fw, bw);
            ++pairs;
        }
        assert(a.smooth == b.smooth && (mode != 2 || a.lastLuma == b.lastLuma));
        if (mode != 2)
            assert(b.previousDepth.empty() && b.previousLuma.empty());
    }
    if (mode == 2)
        assert(pairs > 12);
    printf("PASS %dx%d mode=%d frames=24 motionPairs=%d\n", width, height, mode, pairs);
}

struct Input {
    std::vector<uint8_t> rgba;
    std::vector<float> depth;
};

template <class Zip> double timed(Zip &z, Input &in, bool &cut) {
    z.rgba = in.rgba;
    auto begin = Clock::now();
    cut = z.normalize(in.depth.data(), false, false, true, false);
    return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::ceil(v.size() * p) - 1];
}

template <typename T> void readFile(const std::string &path, std::vector<T> &data) {
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T)))
        throw std::runtime_error("Cannot read " + path);
}

void measure(std::string manifest, int w, int h) {
    Before a(w, h);
    After b(w, h);
    std::vector<Input> seq;
    std::vector<double> bs, as;
    std::ifstream list(manifest);
    std::string rgbPath, depthPath;
    const int n = w * h;
    while (std::getline(list, rgbPath) && std::getline(list, depthPath)) {
        Input in;
        std::vector<uint8_t> rgb(3 * n);
        in.rgba.assign(4 * n, 255);
        in.depth.resize(n);
        readFile(rgbPath, rgb);
        for (int i = 0; i < n; ++i)
            std::copy_n(rgb.data() + 3 * i, 3, in.rgba.data() + 4 * i);
        readFile(depthPath, in.depth);
        seq.push_back(std::move(in));
    }
    assert(seq.size() == (w == 518 ? 36 : 16));
    // Keep history across passes, alternate order, discard two warm-ups.
    for (int j = 0; j < 32; ++j) {
        for (auto &in : seq) {
            double t1, t2;
            bool ca, cb;
            if (j % 2) {
                t1 = timed(a, in, ca);
                t2 = timed(b, in, cb);
            } else {
                t2 = timed(b, in, cb);
                t1 = timed(a, in, ca);
            }
            assert(a.smooth == b.smooth && a.convState == b.convState && a.sceneScale == b.sceneScale &&
                   ca == cb && a.lastTempParams.affineScale == b.lastTempParams.affineScale &&
                   a.lastTempParams.affineShift == b.lastTempParams.affineShift);
            if (j >= 2) {
                bs.push_back(t1);
                as.push_back(t2);
            }
        }
    }
    printf("MATCH %d x %d realFrames=%zu timed=%zu before p50/p95 %.1f/%.1f us after %.1f/%.1f us\n", w,
           h, seq.size(), bs.size(), pct(bs, .5), pct(bs, .95), pct(as, .5), pct(as, .95));
}

int main(int argc, char **argv) {
    if (argc == 3) {
        measure(argv[1], 448, 252);
        measure(argv[2], 518, 294);
    } else {
        for (int m = 0; m < 3; ++m) {
            compare(448, 252, m);
            compare(518, 294, m);
        }
    }
}
