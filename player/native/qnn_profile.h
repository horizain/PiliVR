#pragma once

#include <QnnInterface.h>
#include <HTP/QnnHtpProfile.h>
#include <algorithm>
#include <cstdint>

namespace pilivr_qnn {

// Times are nested, not additive. Negative values mean absent on this driver.
struct HtpSample {
    float accelMs=-1, npuMs=-1, hostRpcMs=-1, dspRpcMs=-1, vtcmMs=-1, powerMs=-1;
    float waitMs() const {
        return npuMs>=0 && accelMs>=npuMs ? accelMs-npuMs : -1;
    }
    void read(const QnnProfile_EventData_t& e) {
        if (e.unit != QNN_PROFILE_EVENTUNIT_MICROSEC) return;
        const float ms = float(e.value)*0.001f;
        switch (e.type) {
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_ACCEL_TIME_MICROSEC: accelMs=ms; break;
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_ACCEL_EXCL_WAIT_TIME_MICROSEC: npuMs=ms; break;
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_HOST_RPC_TIME_MICROSEC: hostRpcMs=ms; break;
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_HTP_RPC_TIME_MICROSEC: dspRpcMs=ms; break;
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_VTCM_ACQUIRE_TIME: vtcmMs=ms; break;
        case QNN_HTP_PROFILE_EVENTTYPE_GRAPH_EXECUTE_RESOURCE_POWER_UP_TIME: powerMs=ms; break;
        }
    }
};

class HtpProfile {
public:
    HtpProfile() = default;
    HtpProfile(const HtpProfile&) = delete;
    HtpProfile& operator=(const HtpProfile&) = delete;
    ~HtpProfile() { close(); }

    // One synchronous call in eight while inspecting depth. Reuse resets QNN's
    // event list. Don't pass a handle during normal playback.
    Qnn_ProfileHandle_t begin(const QNN_INTERFACE_VER_TYPE& api, Qnn_BackendHandle_t backend,
                              bool enabled) {
        latest = {};
        if (!enabled) { tick_=0; return nullptr; }
        if (disabled_ || tick_++ % 8) return nullptr;
        if (!handle_) {
            if (!api.profileCreate || !api.profileFree || !api.profileGetEvents ||
                !api.profileGetEventData || !api.profileGetSubEvents ||
                api.profileCreate(backend, QNN_PROFILE_LEVEL_BASIC, &handle_) != QNN_SUCCESS ||
                !handle_) {
                handle_=nullptr;
                disabled_=true;
                return nullptr;
            }
            api_=&api;
        }
        return handle_;
    }

    bool collect() {
        const QnnProfile_EventId_t* ids=nullptr;
        uint32_t count=0;
        if (!handle_ || api_->profileGetEvents(handle_, &ids, &count) != QNN_SUCCESS) return false;
        visit(ids, count, 0);
        return true;
    }

    void close() {
        if (handle_) api_->profileFree(handle_);
        handle_=nullptr;
        disabled_=true;
    }

    HtpSample latest;

private:
    void visit(const QnnProfile_EventId_t* ids, uint32_t count, unsigned depth) {
        if (!ids || depth>=12) return;
        for (uint32_t i=0; i<count; ++i) {
            QnnProfile_EventData_t data=QNN_PROFILE_EVENT_DATA_INIT;
            if (api_->profileGetEventData(ids[i], &data)==QNN_SUCCESS) latest.read(data);
            const QnnProfile_EventId_t* children=nullptr;
            uint32_t n=0;
            if (api_->profileGetSubEvents(ids[i], &children, &n)==QNN_SUCCESS)
                visit(children, n, depth+1);
        }
    }

    const QNN_INTERFACE_VER_TYPE* api_=nullptr;
    Qnn_ProfileHandle_t handle_=nullptr;
    unsigned tick_=0;
    bool disabled_=false;
};

struct HtpWindow {
    struct Mean {
        double sum=0;
        unsigned n=0;
        void add(float value) { if (value>=0) { sum+=value; ++n; } }
        float get() const { return n ? float(sum/n) : -1.f; }
    };
    Mean npu, wait, rpc, vtcm;
    float wall[128]{};
    unsigned count=0;
    int io=0; // 1 RAW, 2 shared, 3 mixed (a fallback occurred)
    void add(const HtpSample& s, double ms, bool shared) {
        io |= shared ? 2 : 1;
        npu.add(s.npuMs);
        wait.add(s.waitMs());
        rpc.add(s.hostRpcMs);
        vtcm.add(s.vtcmMs);
        if (count<128) wall[count++]=float(ms);
    }
    float p95() {
        if (!count) return -1.f;
        const unsigned rank=(count*95-1)/100;
        std::nth_element(wall,wall+rank,wall+count);
        return wall[rank];
    }
};
} // namespace pilivr_qnn
