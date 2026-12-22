#pragma once

// Test builds only. Called on the movie GL context, never the compositor.
struct VideoDiagnostics {
    PFNGLGENQUERIESEXTPROC gen=nullptr;
    PFNGLDELETEQUERIESEXTPROC destroy=nullptr;
    PFNGLBEGINQUERYEXTPROC beginQuery=nullptr;
    PFNGLENDQUERYEXTPROC endQuery=nullptr;
    PFNGLGETQUERYIVEXTPROC getQuery=nullptr;
    PFNGLGETQUERYOBJECTUIVEXTPROC getObject=nullptr;
    PFNGLGETQUERYOBJECTUI64VEXTPROC getTime=nullptr;
    struct Query {
        GLuint id=0;
        const char* stage=nullptr;
        int width=0;
        Clock::time_point started{};
    } slots[8];
    Query* active=nullptr;
    bool enabled=false;
    GLuint sampledBuffer=0;
    int w=0,h=0;
    float shift=0,conv=0;
    std::vector<float> surface;

    void init(){
        GLint count=0;
        glGetIntegerv(GL_NUM_EXTENSIONS,&count);
        for(int i=0;i<count;i++){
            auto ext=reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS,i));
            if(!ext||std::strcmp(ext,"GL_EXT_disjoint_timer_query"))continue;
            gen=reinterpret_cast<decltype(gen)>(eglGetProcAddress("glGenQueriesEXT"));
            destroy=reinterpret_cast<decltype(destroy)>(eglGetProcAddress("glDeleteQueriesEXT"));
            beginQuery=reinterpret_cast<decltype(beginQuery)>(eglGetProcAddress("glBeginQueryEXT"));
            endQuery=reinterpret_cast<decltype(endQuery)>(eglGetProcAddress("glEndQueryEXT"));
            getQuery=reinterpret_cast<decltype(getQuery)>(eglGetProcAddress("glGetQueryivEXT"));
            getObject=reinterpret_cast<decltype(getObject)>(eglGetProcAddress("glGetQueryObjectuivEXT"));
            getTime=reinterpret_cast<decltype(getTime)>(eglGetProcAddress("glGetQueryObjectui64vEXT"));
            GLint bits=0;
            if(gen&&destroy&&beginQuery&&endQuery&&getQuery&&getObject&&getTime)
                getQuery(GL_TIME_ELAPSED_EXT,GL_QUERY_COUNTER_BITS_EXT,&bits);
            enabled=bits>0;
            if(enabled)for(auto& q:slots)gen(1,&q.id);
            break;
        }
        LOGI("GPU_TIMER available=%d",int(enabled));
    }
    ~VideoDiagnostics(){
        for(auto& q:slots)if(q.id)destroy(1,&q.id);
    }
    void begin(const char* stage,int width){
        if(!enabled)return;
        for(auto& q:slots)if(!q.stage&&q.id){
            active=&q;
            q.stage=stage;
            q.width=width;
            q.started=Clock::now();
            beginQuery(GL_TIME_ELAPSED_EXT,q.id);
            return;
        }
    }
    void end(bool valid=true){
        if(!active)return;
        endQuery(GL_TIME_ELAPSED_EXT);
        if(!valid)active->stage=nullptr;
        active=nullptr;
    }
    void reset(){
        for(auto& q:slots)q.stage=nullptr;
        sampledBuffer=0;
    }
    void pollTimers(){
        if(!enabled)return;
        GLuint ready[8]{};
        for(size_t i=0;i<std::size(slots);++i)if(slots[i].stage)
            getObject(slots[i].id,GL_QUERY_RESULT_AVAILABLE_EXT,&ready[i]);
        GLint disjoint=0;
        glGetIntegerv(GL_GPU_DISJOINT_EXT,&disjoint);
        if(disjoint){
            for(auto& q:slots)q.stage=nullptr;
            return;
        }
        for(size_t i=0;i<std::size(slots);++i)if(ready[i]){
            auto& q=slots[i];
            GLuint64 ns=0;
            getTime(q.id,GL_QUERY_RESULT_EXT,&ns);
            // Some drivers return a timestamp instead of an interval on
            // the first query. An interval cannot exceed its host lifetime.
            const auto age=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-q.started);
            if(ns && ns<=GLuint64(age.count()))
                LOGI("GPU_TIMING width=%d stage=%s gpuMs=%.6f",q.width,q.stage,double(ns)*1e-6);
            q.stage=nullptr;
        }
    }
    // Order shader writes before the next capture's PBO fence. Consume only
    // after that fence signals and before another disparity dispatch.
    void schedule(GLuint buffer,int width,int height,float effectiveShift,float safeConv){
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        sampledBuffer=buffer;
        w=width;h=height;shift=effectiveShift;conv=safeConv;
    }
    void captureReady(DisparityGpu& gpu){
        pollTimers();
        if(!sampledBuffer)return;
        const GLuint buffer=sampledBuffer;
        sampledBuffer=0;
        if(buffer!=gpu.bOutLast||!gpu.readback(surface,w,h))return;
        const auto dm=Disparity::measure(surface.data(),w,h,shift,conv,surface.size());
        LOGI("DISPARITY width=%d dispP5=%.2f%% dispP50=%.2f%% dispP95=%.2f%% span=%.2f%%",
             w,dm.p5Pct,dm.p50Pct,dm.p95Pct,dm.spanPct);
    }
};
