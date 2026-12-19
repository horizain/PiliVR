#include "decoder.h"
int main(int argc,char** argv) try {
    require(argc==2,"decodecheck MP4");
    Decoder d(argv[1]);
    int n=0;
    auto t=Clock::now();
    while (d.next()) {
        if (!n) {
            std::vector<uint8_t> frame(d.w*d.h*3/2);
            d.nv12(frame.data());
            FILE* f=fopen("first.nv12","wb");
            require(f && fwrite(frame.data(),1,frame.size(),f)==frame.size(),"dump error");
            fclose(f);
        }
        ++n;
    }
    printf("%d frames in %.2f ms, last pts=%lld us\n",n,ms(t),(long long)d.pts);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr,"ERROR: %s\n",e.what());
    return 2;
}
