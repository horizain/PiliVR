#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifdef PILI_REFRESH_POLICY_ONLY
using Clock = std::chrono::steady_clock;
#else
#include "common.h"
#endif

// Use only the modes advertised to this particular OpenXR session. A request
// is asynchronous, so verify it against the current mode and frame periods.
struct Refresh {
#ifndef PILI_REFRESH_POLICY_ONLY
    PFN_xrEnumerateDisplayRefreshRatesFB enumerate=nullptr;
    PFN_xrGetDisplayRefreshRateFB get=nullptr;
    PFN_xrRequestDisplayRefreshRateFB request=nullptr;
#endif
    std::vector<float> supported;
    float preferred=0,actual=0;
    float candidate=0;
    bool pending=false,available=false;
    int attempts=0;
    Clock::time_point next{},candidateSince{};

    static float findNear(float target,const std::vector<float>& rates){
        for(float r:rates)if(std::abs(r-target)<=0.35f)return r;
        return 0.f;
    }
    static float highestSupported(const std::vector<float>& rates){
        float best=0.f;
        for(float r:rates)if(r>best)best=r;
        return best;
    }
    static float highestAtLeast(float minRate,const std::vector<float>& rates){
        float best=0.f;
        for(float r:rates)if(r>=minRate&&r>best)best=r;
        return best;
    }
    static float bestMultiple(float effFps,const std::vector<float>& rates){
        float bestRate=0.f,bestErr=1e9f;
        if(std::isfinite(effFps)&&effFps>1.f){
            for(float r:rates){
                if(r<70.f)continue;
                float ratio=r/effFps;
                float err=std::abs(ratio-std::round(ratio));
                if(bestRate<=0.f||err<bestErr-1e-4f||(std::abs(err-bestErr)<=1e-4f&&r>bestRate)){
                    bestRate=r;bestErr=err;
                }
            }
        }
        if(bestRate>0.f)return bestRate;
        float ninety=findNear(90.f,rates);
        return ninety>0.f?ninety:highestSupported(rates);
    }
    static float firstSupported(std::initializer_list<float> targets,const std::vector<float>& rates){
        for(float t:targets){float r=findNear(t,rates);if(r>0.f)return r;}
        return 0.f;
    }
    // Some decoders report 0 fps throughout a 23.976/24 fps film. A 90 Hz
    // screen then alternates 3 and 4 refreshes per picture. Use the decoder
    // timestamps only when the delivered rate independently agrees. This
    // hint is for display selection and never changes the video clock.
    static float filmRate(float track,int64_t periodNs,float delivered){
        if(track!=0.f || periodNs<=0 || !std::isfinite(delivered))return track;
        const double hz=1.e9/double(periodNs);
        return std::abs(hz-24.)<.45 && std::abs(delivered-24.f)<1.1f ? 24.f : track;
    }
    static float selectTargetRate(float videoFps,bool activePlayback,bool interpolating,
                                  const std::vector<float>& supported,int playbackHz=0){
        if(supported.empty())return 0.f;
        // An app preference can only select a mode this session advertises.
        // Keep the normal UI policy while paused or browsing.
        if(activePlayback&&(playbackHz==72||playbackHz==90)){
            if(float hz=findNear(float(playbackHz),supported))return hz;
        }
        if(!activePlayback||!std::isfinite(videoFps)||videoFps<=1.f){
            float r=findNear(90.f,supported);
            return r>0.f?r:highestSupported(supported);
        }
        float effFps=interpolating?videoFps*2.f:videoFps;
        float r=0.f;
        if(effFps>=23.f&&effFps<=24.5f){
            r=firstSupported({72.f,120.f,90.f},supported);
        }else if(effFps>=46.5f&&effFps<=49.5f){
            r=firstSupported({96.f,72.f,90.f},supported);
        }else if(effFps>24.5f&&effFps<=25.6f){
            r=firstSupported({100.f,75.f,90.f},supported);
        }else if(effFps>49.5f&&effFps<=51.f){
            r=firstSupported({100.f,90.f},supported);
        }else if(effFps>=29.f&&effFps<=31.f){
            r=firstSupported({90.f,120.f},supported);
            if(r<=0.f)r=highestAtLeast(72.f,supported);
        }else if(effFps>=39.5f&&effFps<=40.5f){
            // Prefer an exact multiple. At 90 Hz even the shorter hold
            // occupies two refreshes, whereas 72 Hz sometimes holds for one.
            r=firstSupported({80.f,120.f,90.f,72.f},supported);
        }else if(effFps>=58.f&&effFps<=61.5f){
            r=firstSupported({120.f,90.f},supported);
            if(r<=0.f)r=highestSupported(supported);
        }
        return r>0.f?r:bestMultiple(effFps,supported);
    }

    // Returns true when preferred changed. Debounces cadence switches unless no
    // rate has been selected yet (initial selection or after modes/resume).
    bool updateTarget(float videoFps,bool activePlayback,bool interpolating,Clock::time_point now,int playbackHz=0){
        const float desired=selectTargetRate(videoFps,activePlayback,interpolating,supported,playbackHz);
        if(desired<=0.f)return false;
        if(preferred<=0.f){
            preferred=desired;candidate=0.f;
            attempts=0;pending=true;
            return true;
        }
        if(std::abs(desired-preferred)<=0.25f){
            candidate=0.f;
            return false;
        }
        if(std::abs(desired-candidate)>0.25f){
            candidate=desired;candidateSince=now;
            return false;
        }
        if(now-candidateSince>=std::chrono::milliseconds(1200)){
            preferred=desired;candidate=0.f;
            attempts=0;pending=true;
            return true;
        }
        return false;
    }

#ifndef PILI_REFRESH_POLICY_ONLY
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
        preferred=0;candidate=0;supported.clear();
        uint32_t n=0;
        if(XR_FAILED(enumerate(session,0,&n,nullptr))||!n)return;
        std::vector<float> rates(n);
        if(XR_FAILED(enumerate(session,n,&n,rates.data())))return;
        rates.resize(n);
        supported=rates;
        std::string list;
        for(float rate:supported){
            char str[24];snprintf(str,sizeof(str)," %.2f",rate);list+=str;
        }
        LOGI("RATE supported=%s",list.c_str());
    }
    void resume(XrSession session){if(available)modes(session);preferred=0;candidate=0;pending=true;attempts=0;next={};}
    void changed(const XrEventDataDisplayRefreshRateChangedFB& e){
        LOGI("RATE event from=%.2f to=%.2f",e.fromDisplayRefreshRate,e.toDisplayRefreshRate);
        pending=true;next={};
    }
    void tick(XrSession session,XrDuration period,bool focused,float videoFps,bool activePlayback,bool interpolating,int playbackHz){
        updateTarget(videoFps,activePlayback,interpolating,Clock::now(),playbackHz);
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
        next=Clock::now()+(retry?std::chrono::milliseconds(700):std::chrono::milliseconds(2000));
    }
#endif
};
