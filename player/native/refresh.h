#pragma once
#include "common.h"

// Use only the modes advertised to this particular OpenXR session. A request
// is asynchronous, so verify it against the current mode and frame periods.
struct Refresh {
    PFN_xrEnumerateDisplayRefreshRatesFB enumerate=nullptr;
    PFN_xrGetDisplayRefreshRateFB get=nullptr;
    PFN_xrRequestDisplayRefreshRateFB request=nullptr;
    float preferred=0,actual=0;
    bool pending=false,available=false;
    int attempts=0;
    Clock::time_point next{};
    void init(XrInstance instance,XrSession session,bool enabled){
        if(!enabled){LOGI("RATE XR_FB_display_refresh_rate unavailable");return;}
        auto load=[&](const char* name,auto& fn){
            return XR_SUCCEEDED(xrGetInstanceProcAddr(instance,name,reinterpret_cast<PFN_xrVoidFunction*>(&fn)))&&fn;
        };
        if(!load("xrEnumerateDisplayRefreshRatesFB",enumerate)||!load("xrGetDisplayRefreshRateFB",get)||
           !load("xrRequestDisplayRefreshRateFB",request)){
            LOGI("RATE API unavailable");return;
        }
        available=true;
        modes(session);
    }
    void modes(XrSession session){
        preferred=0;
        uint32_t n=0;
        if(XR_FAILED(enumerate(session,0,&n,nullptr))||!n)return;
        std::vector<float> rates(n);
        if(XR_FAILED(enumerate(session,n,&n,rates.data())))return;
        std::string list;
        for(auto rate:rates){
            char str[24];snprintf(str,sizeof(str)," %.2f",rate);list+=str;
            if(std::abs(90.f-rate)<.25f)preferred=rate;
        }
        LOGI("RATE supported=%s target=%.2f",list.c_str(),preferred);
    }
    void resume(XrSession session){if(available)modes(session);pending=true;attempts=0;next={};}
    void changed(const XrEventDataDisplayRefreshRateChangedFB& e){
        LOGI("RATE event from=%.2f to=%.2f",e.fromDisplayRefreshRate,e.toDisplayRefreshRate);
        pending=true;next={};
    }
    void tick(XrSession session,XrDuration period,bool focused){
        if(!pending&&Clock::now()<next)return;
        pending=false;
        float hz=0;
        bool queried=get&&XR_SUCCEEDED(get(session,&hz))&&hz>0;
        if(!queried&&period>0)hz=1.0e9f/float(period);
        if(hz>0&&std::abs(actual-hz)>.1f){
            actual=hz;LOGI("RATE active=%.2f source=%s",actual,queried?"OpenXR":"predictedPeriod");
        }
        bool retry=focused&&available&&preferred>0&&std::abs(actual-preferred)>.25f&&attempts<3;
        if(retry){
            XrResult code=request(session,preferred);++attempts;
            LOGI("RATE request=%.2f result=%d attempt=%d",preferred,code,attempts);
        }
        next=Clock::now()+(retry?700ms:2000ms);
    }
};
