#include <cstdlib>
#include <iostream>
#include "video_source_sizing.h"

static void expect(SourceTexSize actual, int w, int h, const char* label) {
    if (actual.w != w || actual.h != h) {
        std::cerr << label << ": got " << actual.w << "x" << actual.h
                  << ", expected " << w << "x" << h << '\n';
        std::exit(1);
    }
    if (actual.w < 64 || actual.h < 64 || (actual.w & 1) || (actual.h & 1)) {
        std::cerr << label << ": dimensions are below 64 or odd: "
                  << actual.w << "x" << actual.h << '\n';
        std::exit(1);
    }
}

int main() {
    expect(resolveSourceTexSize(3840, 2160, 1920, 0), 3840, 2160, "4K UHD");
    expect(resolveSourceTexSize(2560, 1440, 1920, 0), 2560, 1440, "1440P");
    expect(resolveSourceTexSize(1920, 1080, 1920, 0), 1920, 1080, "1080P");
    expect(resolveSourceTexSize(1280, 720, 3840, 0), 1280, 720, "720P no upscale");
    expect(resolveSourceTexSize(7680, 4320, 1920, 0), 3840, 2160, "8K downscale");
    expect(resolveSourceTexSize(3840, 1080, 1920, 1), 3840, 1080, "Full-SBS");
    expect(resolveSourceTexSize(1080, 1920, 1920, 0), 1080, 1920, "Portrait phone");
    expect(resolveSourceTexSize(2160, 3840, 1920, 0), 1216, 2160, "Portrait 4K");
    expect(resolveSourceTexSize(3840, 2160, 1920, 0, 2048), 2048, 1152, "GL max 2048");
    expect(resolveSourceTexSize(0, 2160, 1920, 0), 1920, 1080, "Zero width");
    expect(resolveSourceTexSize(3840, 0, 1920, 0), 1920, 1080, "Zero height");
    expect(resolveSourceTexSize(-100, 2160, 1920, 0), 1920, 1080, "Negative width");
    expect(resolveSourceTexSize(3840, -100, 1920, 0), 1920, 1080, "Negative height");
    expect(resolveSourceTexSize(3840, 2160, 1920, 1), 3840, 2160, "Full-SBS 4K");
    expect(resolveSourceTexSize(3840, 2160, 1920, 2), 3840, 2160, "Half-SBS 4K");
    expect(resolveSourceTexSize(3840, 2160, 1920, 3), 3840, 2160, "Over-Under 4K");
    expect(resolveSourceTexSize(1280, 720, 3840, 1), 1280, 720, "Small source eyeW independence");
    expect(resolveSourceTexSize(3840, 2160, 1920, 0, 1024), 1024, 576, "GL max 1024");
    expect(resolveSourceTexSize(3840, 2160, 1920, 0, 0), 3840, 2160, "Nonpositive GL max fallback");
    expect(resolveSourceTexSize(0, 0, 1920, 0, 1024), 1024, 576, "Fallback capped to GL max");
    std::cout << "VideoSourceSizingTest passed\n";
    return 0;
}
