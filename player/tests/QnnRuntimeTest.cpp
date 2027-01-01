// Host test. The real QnnDepth sees fake assets, QNN entry points and
// FastRPC functions. The mock checks input bytes and returns a cached depth map.
#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef __APPLE__
using off64_t=int64_t;
#endif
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

#define PILI_DA2_VARIANT "a16"
#define PILI_DA2_R1 1
#define LOGI PILIVR_QNN_LOGI
#define LOGE PILIVR_QNN_LOGE
static void require(bool ok,const std::string& message){
    if(!ok) throw std::runtime_error(message);
}
#include "depth_backend.h"
static std::atomic<bool> holdGraph{false},inGraph{false};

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
static bool registered, r1, invalidState, failStateAlloc;
static uint32_t stateShape[]={1,21,37,16};
static float expectedState;
static constexpr int stateSize=pilivr_r1::State::elements;
enum Mode { Enabled, Missing, AllocError, FdError, RegisterError, ExecuteError,
            NoProfile, ProfileError, ProfileRejected, NoEvents, Fatal };
static Mode mode;
static bool mockPerfInfra, powerConfigCreated, powerConfigDestroyed;
static int createPowerCalls, destroyPowerCalls, setPowerCalls;
static QnnHtpPerfInfrastructure_PowerConfig_t lastPowerCfg;
static QnnHtpDevice_Infrastructure_t htpInfra;
static Qnn_Tensor_t* overrideIns;
static Qnn_Tensor_t* overrideOuts;
static QnnSystemContext_GraphInfo_t* overrideGraphs;
static uint32_t overrideNumGraphs = 1;
static bool overrideBinaryInfo;

static void* allocate(int heap,uint32_t flags,int size){
    assert(heap==25 && flags==1 && size==(live>=2 ? stateSize*4 : int(pixels*(live?4:3))));
    if((mode==AllocError && live) || (failStateAlloc && live==3))return nullptr;
    ++live;
    return std::malloc(size);
}
static void* pointers[4];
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
        if(overrideBinaryInfo){
            g.graphInfoV1.graphInputs=overrideIns; g.graphInfoV1.graphOutputs=overrideOuts;
            b.contextBinaryInfoV1.numGraphs=overrideNumGraphs; b.contextBinaryInfoV1.graphs=overrideGraphs;
        } else {
            g.graphInfoV1.graphInputs=&in; g.graphInfoV1.graphOutputs=&out;
            b.contextBinaryInfoV1.numGraphs=1; b.contextBinaryInfoV1.graphs=&g;
        }
        b.version=QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
        *info=&b; *size=sizeof(b);return 0;
    };
    auto& api=backend.QNN_INTERFACE_VER_NAME;
    overrideIns=&in; overrideOuts=&out; overrideBinaryInfo=false;
    overrideGraphs=nullptr; overrideNumGraphs=1;
    {
        static QnnSystemContext_GraphInfo_t g{};
        g.version=QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
        g.graphInfoV1.graphName="e4";
        g.graphInfoV1.numGraphInputs=g.graphInfoV1.numGraphOutputs=1;
        overrideGraphs=&g;
    }
    api.deviceGetInfrastructure=[](const QnnDevice_Infrastructure_t* p)->Error{
        if(!mockPerfInfra)return 1;
        *const_cast<QnnDevice_Infrastructure_t*>(p)=reinterpret_cast<QnnDevice_Infrastructure_t>(&htpInfra);return 0;
    };
    api.backendCreate=[](auto,auto,auto* p)->Error{*p=&assets;return 0;};
    api.contextCreateFromBinary=[](auto,auto,auto,auto,auto,auto* p,auto)->Error{*p=&assets;return 0;};
    api.graphRetrieve=[](auto,auto,auto* p)->Error{*p=&assets;return 0;};
    api.contextFree=[](auto,auto)->Error{assert(!registered && !live && !profiles);return 0;};
    api.memRegister=[](auto,auto* d,auto n,auto* handles)->Error{
        assert(n==(r1?4u:2u) && !registered);
        for(int i=0;i<int(n);++i){
            assert(d[i].memType==QNN_MEM_TYPE_ION && d[i].ionInfo.fd==i);
            assert(d[i].memShape.numDim==4);
            assert(!std::memcmp(d[i].memShape.dimSize,i>=2?stateShape:(i?mapShape:rgbShape),16));
            assert(d[i].dataType==(i?QNN_DATATYPE_FLOAT_32:QNN_DATATYPE_UFIXED_POINT_8));
        }
        if(mode==RegisterError)return 1;
        std::copy_n(pointers,n,handles);
        registered=true;++registrations;
        return 0;
    };
    api.memDeRegister=[](auto* handles,auto n)->Error{
        assert(registered && n==(r1?4u:2u) && std::equal(handles,handles+n,pointers));
        registered=false;return 0;
    };
    api.graphExecute=[](auto,auto* x,auto nx,auto* y,auto ny,auto prof,auto)->Error{
        if(holdGraph.load()){
            inGraph.store(true);
            while(holdGraph.load()) std::this_thread::yield();
            inGraph.store(false);
        }
        ++executions;
        assert(nx==ny && nx==(r1?2u:1u));
        if(r1){
            const auto& si=x[1].v2;
            const auto& so=y[0].v2;
            assert(!std::strcmp(si.name,"state_in") && !std::strcmp(so.name,"state_out"));
            assert(!std::strcmp(x[0].v2.name,"image_rgb_u8") && !std::strcmp(y[1].v2.name,"depth_map"));
            const auto type=registered?QNN_TENSORMEMTYPE_MEMHANDLE:QNN_TENSORMEMTYPE_RAW;
            assert(si.memType==type && so.memType==type);
            if(!registered)assert(si.clientBuf.dataSize==stateSize*4 && so.clientBuf.dataSize==stateSize*4);
            auto* src=static_cast<const float*>(registered?si.memHandle:si.clientBuf.data);
            auto* dst=static_cast<float*>(registered?so.memHandle:so.clientBuf.data);
            assert(src!=dst);
            for(int i=0;i<stateSize;++i)assert(std::abs(src[i]-expectedState)<1e-6f);
            std::fill_n(dst,stateSize,.5f);
            if(invalidState)dst[stateSize-1]=NAN;
            if(mode==ExecuteError && registered)expectedState=0.f; // RAW retry is cold
            ++y;
        }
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

static void testR1(){
    // Propagated frames must neither overwrite the state nor advance its PTS.
    pilivr_r1::State state;
    std::vector<float> buffer(stateSize,.5f);
    DepthCadenceInput f;
    f.ptsNs=100000000;
    assert(state.begin(DepthAction::InferFull,f,buffer.data()));
    std::fill(buffer.begin(),buffer.end(),.5f);
    assert(state.finish(true,buffer.data()));
    f.ptsNs+=16666667;
    assert(!state.begin(DepthAction::PropagateFlow,f,buffer.data()));
    assert(state.pts()==100000000 && buffer.front()==.5f);
    f.ptsNs=150000000;
    assert(state.begin(DepthAction::InferFull,f,buffer.data()));
    assert(std::abs(buffer.front()-.5f*std::exp(-50.f/180.f))<1e-6f);
    assert(!state.finish(false,buffer.data()) && state.pts()==0);

    init(518,294,true);
    r1=overrideBinaryInfo=true;
    Qnn_Tensor_t inputs[]={in,in},outputs[]={out,out};
    inputs[0].v2.type=inputs[1].v2.type=QNN_TENSOR_TYPE_APP_WRITE;
    outputs[0].v2.type=outputs[1].v2.type=QNN_TENSOR_TYPE_APP_READ;
    inputs[1].v2.name="state_in";
    inputs[1].v2.dataType=QNN_DATATYPE_FLOAT_32;
    outputs[0].v2.name="state_out";
    inputs[1].v2.dimensions=outputs[0].v2.dimensions=stateShape;
    QnnSystemContext_GraphInfo_t g{};
    g.version=QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3;
    g.graphInfoV3.graphName=pilivr_r1::graphName;
    g.graphInfoV3.numGraphInputs=g.graphInfoV3.numGraphOutputs=2;
    g.graphInfoV3.graphInputs=inputs;
    g.graphInfoV3.graphOutputs=outputs;
    overrideGraphs=&g;
    for(size_t i=0;i<pixels;++i)std::memcpy(&rgba[4*i],&rgb[3*i],3);
    auto create=[](){return QnnDepth(&assets,518,294,"r1",pilivr_r1::graphName,false,true);};
    stateShape[3]=8;
    assert(!create().ok());
    stateShape[3]=16;
    outputs[0].v2.name="depth_map";
    assert(!create().ok());
    outputs[0].v2.name="state_out";
    g.graphInfoV3.numGraphInputs=1;
    assert(!create().ok());
    g.graphInfoV3.numGraphInputs=2;
    for(int fallback=0;fallback<3;++fallback){
        mode=fallback==2?RegisterError:Enabled;
        failStateAlloc=fallback==1;
        auto q=create();
        assert(q.ok() && q.recurrent() && q.sharedIo()==(fallback==0));
        assert(live==(fallback?0:4));
        DepthCadenceInput frame;
        auto run=[&](int ms,int carryMs,bool inspect=false){
            frame.ptsNs=int64_t(ms)*1000000;
            expectedState=carryMs?.5f*std::exp(-carryMs/180.f):0.f;
            auto* d=q.infer(rgba.data(),inspect,frame);
            if(invalidState || mode==Fatal){assert(!d);return;}
            assert(d && !std::memcmp(d,depth.data(),pixels*4));
        };
        run(100,0);
        mode=ProfileRejected;
        run(133,33,true);
        mode=Enabled;
        run(213,80);
        run(294,0);
        run(294,0);
        run(285,0);
        frame.sceneCut=true;
        run(300,0);
        frame.sceneCut=false;
        run(350,50);
        frame.pausedOrPreview=true;
        run(380,0);
        frame.pausedOrPreview=false;
        run(400,0);
        frame.settingsChanged=true;
        run(433,0);
        frame.settingsChanged=false;
        invalidState=true;
        run(450,17);
        invalidState=false;
        run(466,0);
        if(q.sharedIo()){
            mode=ExecuteError;
            run(500,34);
            assert(!q.sharedIo() && !live);
            mode=Enabled;
            run(533,33);
        }
        mode=Fatal;
        run(550,fallback?0:17);
        mode=Enabled;
        run(570,0);
        q.resetState();
        run(600,0);
    }
    // Exercise the actual mailbox, backend and R1 QNN wrapper. The driver
    // cannot return until the video side finishes the seek and 120 submits.
    {
        using namespace std::chrono_literals;
        using Queue=pilivr::DepthMailbox<pilivr::DepthPacket>;
        mode=Enabled;
        expectedState=0;
        failStateAlloc=false;
        const std::string path;
        const int before=executions;
        {
            std::atomic<int> selected{518};
            pilivr::DepthBackend fromLibrary(&assets,path,0,&selected);
            fromLibrary.power(false);
            assert(!live && executions==before);
            fromLibrary.power(true);
            assert(live==4 && executions==before);
            fromLibrary.power(false);
            fromLibrary.power(true);
            assert(live==4 && executions==before);
        }
        assert(!live);
        {
            pilivr::DepthBackend lazy(&assets,path);
            assert(!live && executions==before);
            pilivr::DepthBackend prepared(&assets,path,518);
            assert(live==4 && executions==before);
        }
        assert(!live);
        Queue queue([&]{ return pilivr::DepthBackend(&assets,path,518); });
        auto submit=[&](int seq){
            return queue.submit([&](pilivr::DepthPacket& p){
                p.w=518; p.h=294; p.sequence=seq;
                p.pts=100000000+seq*100000; p.rgba=rgba;
                p.inspect=false; p.paused=false;
            });
        };
        auto waitFor=[&](auto predicate){
            const auto limit=std::chrono::steady_clock::now()+3s;
            while(!predicate()){
                assert(std::chrono::steady_clock::now()<limit);
                std::this_thread::sleep_for(1ms);
            }
        };
        pilivr::DepthPacket result;
        holdGraph=true;
        queue.power(true);
        assert(submit(1)==Queue::Submitted::New);
        waitFor([]{return inGraph.load();});
        submit(2);
        queue.invalidate();
        queue.power(false);
        for(int i=3;i<=122;++i){
            assert(submit(i)==(i==3?Queue::Submitted::New:Queue::Submitted::Replaced));
            assert(!queue.take(result));
        }
        holdGraph=false;
        waitFor([&]{return queue.take(result);});
        assert(result.ok && result.sequence==122 && result.generation==2);
        assert(result.raw==depth && result.raw.data()!=depth.data());
        assert(executions-before==2);
        auto saved=result.raw;
        expectedState=.5f*std::exp(-.1f/180.f);
        depth[0]+=1.f;
        submit(123);
        waitFor([&]{return queue.available();});
        assert(result.raw==saved);
        assert(queue.take(result) && result.ok && result.raw==depth);
        queue.invalidate();
        expectedState=0;
        mode=Fatal;
        submit(124);
        waitFor([&]{return queue.take(result);});
        assert(!result.ok);
        mode=Enabled;
        submit(125);
        waitFor([&]{return queue.take(result);});
        assert(result.ok && result.sequence==125);
        std::cout<<"[PASS] blocked R1 graph, 120 submissions, seek, latest-only, failure and recovery\n";
    }
    r1=overrideBinaryInfo=failStateAlloc=false;
    overrideGraphs=nullptr;
    assert(!registered && !live && !profiles);
}

int main(){
    testR1();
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

    QnnDepth::initAdspLibraryPath();
    QnnDepth::initAdspLibraryPath();

    // extractBinaryMeta must reject null or malformed graph/tensor metadata cleanly.
    for(int bad=0;bad<6;++bad){
        init(17,7,true);
        static QnnSystemContext_GraphInfo_t savedG{};
        savedG.version=QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
        savedG.graphInfoV1.graphName="e4";
        savedG.graphInfoV1.graphInputs=&in; savedG.graphInfoV1.graphOutputs=&out;
        savedG.graphInfoV1.numGraphInputs=savedG.graphInfoV1.numGraphOutputs=1;
        overrideBinaryInfo=true;
        overrideGraphs=&savedG;
        overrideNumGraphs=1;
        in.v2.type=QNN_TENSOR_TYPE_APP_WRITE; out.v2.type=QNN_TENSOR_TYPE_APP_READ;
        in.v2.dimensions=rgbShape; in.v2.rank=4;
        if(bad==0)overrideGraphs=nullptr;
        if(bad==1)savedG.graphInfoV1.graphInputs=nullptr;
        if(bad==2)savedG.graphInfoV1.graphOutputs=nullptr;
        if(bad==3)in.v2.dimensions=nullptr;
        if(bad==4)in.v2.type=QNN_TENSOR_TYPE_NATIVE;
        if(bad==5)overrideNumGraphs=0;
        QnnDepth q(&assets,17,7,"test","e4",false,true);
        assert(!q.ok());
        assert(!registered && !live && !profiles);
    }
    init(17,7,false);
    in.v1.type=QNN_TENSOR_TYPE_APP_WRITE; out.v1.type=QNN_TENSOR_TYPE_APP_READ;
    overrideBinaryInfo=true; overrideNumGraphs=1; overrideGraphs=nullptr;
    { QnnDepth q(&assets,17,7,"test","e4",false,true); assert(!q.ok()); }
    overrideBinaryInfo=false;

    // Without perf infrastructure, setPowerMode is a safe no-op/failure and never crashes.
    mockPerfInfra=false;
    {
        mode=Enabled;
        QnnDepth q(&assets,17,7,"test","e4",false,true);
        assert(q.ok() && !q.isHighPerf());
        assert(q.setPowerMode(false));
        assert(!q.isHighPerf());
        assert(!q.setPowerMode(true));
        assert(!q.isHighPerf());
    }

    // With mock HTP perf infrastructure, verify highPerf <-> powerSaver transitions and idempotency.
    init(17,7,true);
    mode=Enabled; mockPerfInfra=true;
    createPowerCalls=destroyPowerCalls=setPowerCalls=0;
    powerConfigCreated=powerConfigDestroyed=false;
    std::memset(&htpInfra,0,sizeof(htpInfra));
    htpInfra.infraType=QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF;
    auto& pf=htpInfra.perfInfra;
    pf.createPowerConfigId=[](uint32_t,uint32_t,uint32_t* id)->Error{
        ++createPowerCalls; powerConfigCreated=true; *id=77; return QNN_SUCCESS;
    };
    pf.destroyPowerConfigId=[](uint32_t id)->Error{
        assert(id==77 && powerConfigCreated); ++destroyPowerCalls; powerConfigDestroyed=true; return QNN_SUCCESS;
    };
    pf.setPowerConfig=[](uint32_t id,const QnnHtpPerfInfrastructure_PowerConfig_t** cfgs)->Error{
        assert(id==77 && cfgs && cfgs[0] && !cfgs[1]);
        lastPowerCfg=*cfgs[0]; ++setPowerCalls; return QNN_SUCCESS;
    };
    {
        QnnDepth q(&assets,17,7,"test","e4",false,true);
        assert(q.ok() && q.isHighPerf());
        assert(createPowerCalls==1 && setPowerCalls==1 && !powerConfigDestroyed);
        auto& c=lastPowerCfg.dcvsV3Config;
        assert(c.powerMode==QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE);
        assert(c.dcvsEnable==0 && c.sleepLatency==40);
        assert(c.busVoltageCornerMin==DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER &&
               c.busVoltageCornerTarget==DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER &&
               c.busVoltageCornerMax==DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);

        assert(q.setPowerMode(true) && setPowerCalls==1);

        assert(q.setPowerMode(false) && !q.isHighPerf() && setPowerCalls==2);
        assert(c.powerMode==QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE);
        assert(c.dcvsEnable==1 && c.sleepLatency==2000);
        assert(c.busVoltageCornerMin==DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER &&
               c.busVoltageCornerTarget==DCVS_VOLTAGE_VCORNER_SVS &&
               c.busVoltageCornerMax==DCVS_VOLTAGE_VCORNER_NOM);
        assert(c.coreVoltageCornerMin==DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER &&
               c.coreVoltageCornerTarget==DCVS_VOLTAGE_VCORNER_SVS &&
               c.coreVoltageCornerMax==DCVS_VOLTAGE_VCORNER_NOM);

        assert(q.setPowerMode(false) && setPowerCalls==2);
        assert(q.setPowerMode(true) && q.isHighPerf() && setPowerCalls==3);
        assert(c.powerMode==QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE && c.dcvsEnable==0);
        assert(q.setPowerMode(true) && setPowerCalls==3);
        assert(q.setPowerMode(true,true) && setPowerCalls==4);
        assert(c.coreVoltageCornerTarget==DCVS_VOLTAGE_VCORNER_NOM_PLUS &&
               c.busVoltageCornerMax==DCVS_VOLTAGE_VCORNER_NOM_PLUS);
        assert(q.setPowerMode(true,true) && setPowerCalls==4);
        assert(q.setPowerMode(true) && setPowerCalls==5);
        assert(c.coreVoltageCornerTarget==DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
        assert(q.setPowerMode(true,true) && setPowerCalls==6);
        assert(q.setPowerMode(false) && setPowerCalls==7 && !q.isHighPerf());
        assert(c.powerMode==QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE);
    }
    assert(destroyPowerCalls==1 && powerConfigDestroyed);
    mockPerfInfra=false;
    assert(!registered && !live && !profiles);

    std::cout<<"QNN single-frame and R1 mock driver cases passed\n";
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
