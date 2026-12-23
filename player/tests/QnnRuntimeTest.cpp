// Linux host test. The real QnnDepth sees fake assets, QNN entry points and
// FastRPC functions. The mock checks input bytes and returns a cached depth map.
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct AAssetManager {};
using AAsset = AAssetManager;
enum { AASSET_MODE_BUFFER, ANDROID_LOG_INFO, ANDROID_LOG_WARN, ANDROID_LOG_ERROR };
static AAsset* AAssetManager_open(AAssetManager* assets,const char*,int){return assets;}
static int AAsset_getLength64(AAsset*){return 1;}
static int AAsset_read(AAsset*,void*,size_t){return 1;}
static void AAsset_close(AAsset*){}
static void __android_log_print(int,const char*,const char*,...){}
static void __android_log_vprint(int,const char*,const char*,va_list){}
static void* lookup(void*,const char*);
#define dlopen(name,flags) ((void*)1)
#define dlclose(handle) ((void)0)
#define dlsym lookup
#define PILI_TEST 0
#include "qnn_depth.h"
#undef dlsym
#undef dlclose
#undef dlopen

using namespace pilivr_qnn;
using Error = Qnn_ErrorHandle_t;
static AAssetManager assets;
static QnnInterface_t backend{};
static QnnSystemInterface_t systemApi{};
static Qnn_Tensor_t in{}, out{};
static uint32_t rgbShape[4], mapShape[4];
static size_t pixels;
static std::vector<uint8_t> rgb, rgba;
static std::vector<float> depth;
static int live, registrations, executions, samples, profiles;
static bool registered;
enum Mode { Enabled, Missing, AllocError, FdError, RegisterError, ExecuteError,
            NoProfile, ProfileError, ProfileRejected, NoEvents, Fatal };
static Mode mode;

static void* allocate(int heap,uint32_t flags,int size){
    assert(heap==25 && flags==1 && size==int(pixels*(live?4:3)));
    if(mode==AllocError && live)return nullptr;
    ++live;
    return std::malloc(size);
}
static void* pointers[2];
static int descriptor(void* p){
    pointers[live-1]=p;
    return mode==FdError ? -1 : live-1; // fd zero is valid
}
static void release(void* p){
    assert(!registered && live>0);
    --live;
    std::free(p);
}

static Error getProviders(const QnnInterface_t*** providers,uint32_t* count){
    static const QnnInterface_t* p=&backend;
    *providers=&p; *count=1;
    return QNN_SUCCESS;
}
static Error getSystem(const QnnSystemInterface_t*** providers,uint32_t* count){
    static const QnnSystemInterface_t* p=&systemApi;
    *providers=&p; *count=1;
    return QNN_SUCCESS;
}
static void* lookup(void*,const char* key){
    if(!std::strcmp(key,"QnnInterface_getProviders"))return (void*)&getProviders;
    if(!std::strcmp(key,"QnnSystemInterface_getProviders"))return (void*)&getSystem;
    if(!std::strcmp(key,"rpcmem_alloc"))return (void*)&allocate;
    if(!std::strcmp(key,"rpcmem_free"))return (void*)&release;
    if(!std::strcmp(key,"rpcmem_to_fd") && mode!=Missing)return (void*)&descriptor;
    return nullptr;
}

static void init(uint32_t w,uint32_t h,bool v2){
    assert(!registered && !live && !profiles);
    pixels=w*h;
    rgb.resize(pixels*3); rgba.resize(pixels*4); depth.resize(pixels);
    for(size_t i=0;i<rgb.size();++i)rgb[i]=uint8_t(i*13);
    for(size_t i=0;i<pixels;++i)depth[i]=float(i)/pixels;
    rgbShape[0]=mapShape[0]=1; rgbShape[1]=mapShape[1]=h;
    rgbShape[2]=mapShape[2]=w; rgbShape[3]=3; mapShape[3]=1;
    in.version=out.version=v2?QNN_TENSOR_VERSION_2:QNN_TENSOR_VERSION_1;
    auto config=[](auto& x,auto& y){
        x.name="image_rgb_u8"; y.name="depth_map";
        x.rank=y.rank=4; x.dimensions=rgbShape; y.dimensions=mapShape;
        x.dataType=QNN_DATATYPE_UFIXED_POINT_8; y.dataType=QNN_DATATYPE_FLOAT_32;
        x.quantizeParams.quantizationEncoding=QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        x.quantizeParams.scaleOffsetEncoding={1.f,0};
    };
    if(v2)config(in.v2,out.v2); else config(in.v1,out.v1);
    auto& sys=systemApi.QNN_SYSTEM_INTERFACE_VER_NAME;
    sys.systemContextCreate=[](auto* p)->Error{*p=&assets;return 0;};
    sys.systemContextFree=[](auto)->Error{return 0;};
    sys.systemContextGetBinaryInfo=[](auto,auto,auto,auto* info,auto* size)->Error{
        static QnnSystemContext_GraphInfo_t g{};
        g.version=QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
        g.graphInfoV1.graphName="e4";
        g.graphInfoV1.numGraphInputs=g.graphInfoV1.numGraphOutputs=1;
        g.graphInfoV1.graphInputs=&in; g.graphInfoV1.graphOutputs=&out;
        static QnnSystemContext_BinaryInfo_t b{};
        b.version=QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
        b.contextBinaryInfoV1.numGraphs=1; b.contextBinaryInfoV1.graphs=&g;
        *info=&b; *size=sizeof(b);return 0;
    };
    auto& api=backend.QNN_INTERFACE_VER_NAME;
    api.backendCreate=[](auto,auto,auto* p)->Error{*p=&assets;return 0;};
    api.contextCreateFromBinary=[](auto,auto,auto,auto,auto,auto* p,auto)->Error{*p=&assets;return 0;};
    api.graphRetrieve=[](auto,auto,auto* p)->Error{*p=&assets;return 0;};
    api.contextFree=[](auto,auto)->Error{assert(!registered && !live && !profiles);return 0;};
    api.memRegister=[](auto,auto* d,auto n,auto* handles)->Error{
        assert(n==2 && !registered);
        for(int i=0;i<2;++i){
            assert(d[i].memType==QNN_MEM_TYPE_ION && d[i].ionInfo.fd==i);
            assert(d[i].memShape.numDim==4);
            assert(!std::memcmp(d[i].memShape.dimSize,i?mapShape:rgbShape,16));
            assert(d[i].dataType==(i?QNN_DATATYPE_FLOAT_32:QNN_DATATYPE_UFIXED_POINT_8));
        }
        if(mode==RegisterError)return 1;
        handles[0]=pointers[0];handles[1]=pointers[1];registered=true;++registrations;
        return 0;
    };
    api.memDeRegister=[](auto* handles,auto n)->Error{
        assert(registered && n==2 && handles[0]==pointers[0] && handles[1]==pointers[1]);
        registered=false;return 0;
    };
    api.graphExecute=[](auto,auto* x,auto,auto* y,auto,auto prof,auto)->Error{
        ++executions;
        if(prof){++samples;if(mode==ProfileRejected)return 1;}
        if(mode==Fatal || (mode==ExecuteError && registered))return 1;
        auto execute=[](const auto& a,const auto& b){
            const auto type=registered?QNN_TENSORMEMTYPE_MEMHANDLE:QNN_TENSORMEMTYPE_RAW;
            assert(a.memType==type && b.memType==type);
            if(!registered)assert(a.clientBuf.dataSize==3*pixels && b.clientBuf.dataSize==pixels*4);
            assert(!std::memcmp(registered?a.memHandle:a.clientBuf.data,rgb.data(),pixels*3));
            std::memcpy(registered?b.memHandle:b.clientBuf.data,depth.data(),pixels*4);
        };
        if(x->version==QNN_TENSOR_VERSION_2)execute(x->v2,y->v2);else execute(x->v1,y->v1);
        return 0;
    };
    api.profileCreate=[](auto,auto level,auto* p)->Error{
        if(mode==NoProfile)return 1;
        assert(level==QNN_PROFILE_LEVEL_BASIC && !profiles);
        ++profiles;*p=&assets;return 0;
    };
    api.profileFree=[](auto)->Error{assert(profiles==1);--profiles;return 0;};
    api.profileGetEvents=[](auto,auto* ids,auto* n)->Error{
        static const QnnProfile_EventId_t roots[]={1};
        *ids=roots;*n=mode==NoEvents?0:1;return mode==ProfileError?1:0;
    };
    api.profileGetSubEvents=[](auto id,auto* ids,auto* n)->Error{
        static const QnnProfile_EventId_t events[]={3001,3002,3004,3010,3011,3012,3003};
        *ids=events; *n=id==1?7:0;return 0;
    };
    api.profileGetEventData=[](auto id,auto* e)->Error{
        e->type=id;e->unit=QNN_PROFILE_EVENTUNIT_MICROSEC;
        e->value=id==3004?29000:id==3012?27000:id==3010?0:31000;return 0;
    };
}

static void replay(QnnDepth& q,bool inspect){
    for(size_t i=0;i<pixels;++i)std::memcpy(&rgba[4*i],&rgb[3*i],3);
    const auto* result=q.infer(rgba.data(),inspect);
    if(mode==Fatal){assert(!result && q.executeMs()<0);return;}
    assert(result && !std::memcmp(result,depth.data(),pixels*4));
    if(q.sharedIo())assert(result==pointers[1]);
}

int main(){
    for(bool v2:{false,true}){
        init(17,7,v2);
        for(Mode m:{Enabled,Missing,AllocError,FdError,RegisterError,ExecuteError,
                    NoProfile,ProfileError,ProfileRejected,NoEvents,Fatal}){
            mode=m; registrations=executions=samples=0;
            QnnDepth q(&assets,17,7,"test","e4",false,true);
            assert(q.ok());
            replay(q,false);
            assert(!samples && !profiles);
            if(m==Fatal)continue;
            assert(q.sharedIo()==(m==Enabled || m>=NoProfile));
            HtpWindow window;
            for(int i=0;i<16;++i){
                replay(q,true);
                auto& s=q.htpSample();
                bool present=m<NoProfile && i%8==0;
                assert((s.npuMs>=0)==present);
                if(present)assert(std::abs(s.waitMs()-2.f)<.001f && s.vtcmMs==0 && s.hostRpcMs>30);
                window.add(s,i+1,q.sharedIo());
            }
            assert(window.p95()==16 && window.npu.n==(m<NoProfile?2u:0u));
            assert(samples==(m==NoProfile?0:(m==ProfileRejected||m==ProfileError)?1:2));
            assert(executions==17+(m==ExecuteError||m==ProfileRejected));
            assert(registrations<=1);
        }
    }
    // Registration is accepted but even an unprofiled MEMHANDLE execute
    // fails. Profiling should still work on subsequent RAW calls.
    mode=ExecuteError;
    {
        QnnDepth q(&assets,17,7,"test","e4",false,true);
        replay(q,true);
        assert(!q.sharedIo());
        for(int i=0;i<8;++i)replay(q,true);
        assert(q.htpSample().npuMs>0);
    }
    assert(!registered && !live && !profiles);
    std::cout<<"23 mock driver cases passed\n";
    std::string a,b;
    int count=0;
    mode=Enabled;
    while(std::getline(std::cin,a) && std::getline(std::cin,b)){
        if(!count)init(518,294,true);
        assert(std::ifstream(a,std::ios::binary).read((char*)rgb.data(),rgb.size()));
        assert(std::ifstream(b,std::ios::binary).read((char*)depth.data(),depth.size()*4));
        for(Mode m:{Enabled,Missing}){
            mode=m;
            QnnDepth q(&assets,518,294,"test","e4",false,true);
            assert(q.ok() && q.sharedIo()==(m==Enabled));
            replay(q,false);
        }
        ++count;
    }
    if(count)std::cout<<count<<" cached RGB/depth pairs passed on both mock I/O paths\n";
}
