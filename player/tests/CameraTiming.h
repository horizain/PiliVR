#pragma once
// Installed by camera_diagnostics.py only in the measurement copy.
// One non-overlapping hardware query per source frame, on the movie GL
// context. Whole-frame samples are measured directly, never added up.
#include <GLES2/gl2ext.h>
#include <chrono>
#include <cstring>

struct CameraTiming {
    using Time=std::chrono::steady_clock;
    static long long tick(Time::time_point t=Time::now()){
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    }
    struct Scope {const char* name;int first,last;};
    static constexpr Scope scopes[]={{"total",0,7},{"depth",0,1},{"layers",1,2},
        {"registration",2,3},{"fill",3,4},{"sharpen",5,6},{"eyes",6,7}};
    struct Entry {
        GLuint id[2]{};
        long long seq=0,pts=0,start=0;
        int scope=0;
        bool pending=false,open=false;
    } ring[16];
    Entry* frame=nullptr;
    PFNGLGENQUERIESEXTPROC gen=nullptr;
    PFNGLDELETEQUERIESEXTPROC remove=nullptr;
    PFNGLGETQUERYIVEXTPROC query=nullptr;
    PFNGLBEGINQUERYEXTPROC begin=nullptr;
    PFNGLENDQUERYEXTPROC end=nullptr;
    PFNGLQUERYCOUNTEREXTPROC stamp=nullptr;
    PFNGLGETQUERYOBJECTUIVEXTPROC available=nullptr;
    PFNGLGETQUERYOBJECTUI64VEXTPROC value=nullptr;
    int ids=0;
    long long sequence=0;
    bool initialized=false;

    void init(){
        initialized=true;
        GLint count=0,elapsed=0,timestamp=0;
        glGetIntegerv(GL_NUM_EXTENSIONS,&count);
        for(int i=0;i<count;++i){
            auto ext=reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS,i));
            if(!ext || std::strcmp(ext,"GL_EXT_disjoint_timer_query"))continue;
            gen=reinterpret_cast<decltype(gen)>(eglGetProcAddress("glGenQueriesEXT"));
            remove=reinterpret_cast<decltype(remove)>(eglGetProcAddress("glDeleteQueriesEXT"));
            query=reinterpret_cast<decltype(query)>(eglGetProcAddress("glGetQueryivEXT"));
            begin=reinterpret_cast<decltype(begin)>(eglGetProcAddress("glBeginQueryEXT"));
            end=reinterpret_cast<decltype(end)>(eglGetProcAddress("glEndQueryEXT"));
            stamp=reinterpret_cast<decltype(stamp)>(eglGetProcAddress("glQueryCounterEXT"));
            available=reinterpret_cast<decltype(available)>(eglGetProcAddress("glGetQueryObjectuivEXT"));
            value=reinterpret_cast<decltype(value)>(eglGetProcAddress("glGetQueryObjectui64vEXT"));
            if(gen && remove && query && available && value){
                if(begin && end)query(GL_TIME_ELAPSED_EXT,GL_QUERY_COUNTER_BITS_EXT,&elapsed);
                if(stamp)query(GL_TIMESTAMP_EXT,GL_QUERY_COUNTER_BITS_EXT,&timestamp);
                ids=elapsed>0?1:timestamp>0?2:0;
                if(ids){
                    // Start the observation interval before issuing any samples.
                    GLint initialDisjoint=0;
                    glGetIntegerv(GL_GPU_DISJOINT_EXT,&initialDisjoint);
                    LOGI("GPU_TIMER initialDisjoint=%d",initialDisjoint);
                    for(auto& q:ring)gen(ids,q.id);
                }
            }
            break;
        }
        LOGI("GPU_TIMER camera=1 elapsedBits=%d timestampBits=%d ids=%d",elapsed,timestamp,ids);
    }
    static void report(const Entry& q,const char* state,GLuint64 ns=0){
        LOGI("GPU_TIMING n=%lld pts=%lld stage=%s at=%lld ns=%llu result=%s",
             q.seq,q.pts,scopes[q.scope].name,q.start,(unsigned long long)ns,state);
    }
    void poll(){
        if(!ids)return;
        // Consume only results reported available. Read the disjoint flag
        // after retrieval, before publishing any of this interval's batch.
        GLuint64 result[16]{};
        bool done[16]{};
        for(int i=0;i<16;++i){
            auto& q=ring[i];
            if(!q.pending)continue;
            GLuint ready=0;
            available(q.id[ids-1],GL_QUERY_RESULT_AVAILABLE_EXT,&ready);
            if(!ready)continue;
            GLuint64 a=0,b=0;
            if(ids==2){
                available(q.id[0],GL_QUERY_RESULT_AVAILABLE_EXT,&ready);
                if(!ready)continue;
                value(q.id[0],GL_QUERY_RESULT_EXT,&a);
            }
            value(q.id[ids-1],GL_QUERY_RESULT_EXT,&b);
            result[i]=b>a?b-a:0;
            done[i]=true;
        }
        GLint discontinuity=0;
        glGetIntegerv(GL_GPU_DISJOINT_EXT,&discontinuity);
        if(discontinuity)LOGI("GPU_TIMER disjoint=1 n=%lld",sequence);
        for(int i=0;i<16;++i){
            auto& q=ring[i];
            if(!q.pending || (!done[i] && !discontinuity))continue;
            auto ns=result[i];
            constexpr long long toleranceNs=5'000'000LL;
            bool sane=ns>0 && ns<=GLuint64(tick()-q.start+toleranceNs);
            report(q,discontinuity?"disjoint":sane?"ok":"invalid",ns);
            q.pending=false;
        }
    }
    void cancel(){
        if(!frame)return;
        if(frame->open && ids==1)end(GL_TIME_ELAPSED_EXT);
        frame->open=false;
        if(!frame->pending)report(*frame,"cancel");
        frame=nullptr;
    }
    void start(int64_t pts){
        if(!initialized)init();
        if(!ids)return;
        cancel();
        poll();
        ++sequence;
        // Two full frames followed by a rotating individual stage. Avoid
        // nested queries and measuring every stage barrier on every frame.
        int part=sequence%3?0:1+int((sequence/3-1)%6);
        for(auto& q:ring)if(!q.pending && q.id[0] && q.id[ids-1]){
            q.seq=sequence;
            q.pts=pts;
            q.scope=part;
            q.start=0;
            frame=&q;
            point(0);
            return;
        }
        Entry lost{};
        lost.seq=sequence;lost.pts=pts;lost.scope=part;
        report(lost,"busy");
    }
    void point(int k){
        if(!frame)return;
        auto& q=*frame;
        auto range=scopes[q.scope];
        if(k==range.first && !q.open){
            q.start=tick();
            if(ids==1)begin(GL_TIME_ELAPSED_EXT,q.id[0]);
            else stamp(q.id[0],GL_TIMESTAMP_EXT);
            q.open=true;
        }
        if(k==range.last && q.open){
            if(ids==1)end(GL_TIME_ELAPSED_EXT);
            else stamp(q.id[1],GL_TIMESTAMP_EXT);
            q.open=false;
            q.pending=true;
            frame=nullptr;
        }
    }
    ~CameraTiming(){
        cancel();
        poll();
        if(ids)for(auto& q:ring){
            if(q.pending)report(q,"pending");
            remove(ids,q.id);
        }
        if(initialized)LOGI("GPU_TIMER end=%lld",sequence);
    }
};
