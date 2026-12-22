#pragma once
#include <android/asset_manager.h>
#include <android/log.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "QnnInterface.h"
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnLog.h"
#include "QnnTypes.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

namespace pilivr_qnn {

#ifndef PILIVR_QNN_LOGI
#define PILIVR_QNN_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PiliXR", __VA_ARGS__)
#define PILIVR_QNN_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PiliXR", __VA_ARGS__)
#endif

static void qnnLogCb(const char* fmt, QnnLog_Level_t level, uint64_t ts, va_list args) {
    (void)ts;
    if (level <= QNN_LOG_LEVEL_WARN) {
        __android_log_vprint(level == QNN_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_WARN,
                             "PiliXR-QNN", fmt, args);
    }
}

struct TensorMeta {
    uint32_t id = 0;
    std::string name;
    Qnn_TensorVersion_t version = QNN_TENSOR_VERSION_1;
    Qnn_TensorType_t type = QNN_TENSOR_TYPE_UNDEFINED;
    Qnn_DataType_t dataType = QNN_DATATYPE_UNDEFINED;
    Qnn_QuantizeParams_t quant{};
    std::vector<uint32_t> dims;
    size_t elemCount() const {
        size_t s = 1;
        for (uint32_t d : dims) s *= d;
        return s;
    }
};

class QnnDepth {
public:
    QnnDepth(AAssetManager* assets, int width, int height,
             const std::string& assetPath, const std::string& graphName,
             bool imageNetNorm = false)
        : w_(width), h_(height), imageNetNorm_(imageNetNorm) {
        Dl_info info{};
        if (dladdr((void*)&qnnLogCb, &info) && info.dli_fname) {
            std::string path(info.dli_fname);
            auto slash = path.find_last_of('/');
            if (slash != std::string::npos) {
                std::string dir = path.substr(0, slash);
                const char* cur = getenv("ADSP_LIBRARY_PATH");
                if (!cur || std::string(cur).find(dir) == std::string::npos) {
                    std::string next = dir + ";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp";
                    setenv("ADSP_LIBRARY_PATH", next.c_str(), 1);
                }
            }
        }

        AAsset* asset = AAssetManager_open(assets, assetPath.c_str(), AASSET_MODE_BUFFER);
        if (!asset) {
            PILIVR_QNN_LOGE("QNN asset missing: %s", assetPath.c_str());
            return;
        }
        const size_t binSize = (size_t)AAsset_getLength64(asset);
        std::vector<uint8_t> binBuf(binSize);
        if (AAsset_read(asset, binBuf.data(), binSize) != (int)binSize) {
            AAsset_close(asset);
            PILIVR_QNN_LOGE("QNN asset read failed: %s", assetPath.c_str());
            return;
        }
        AAsset_close(asset);

        if (!extractBinaryMeta(binBuf.data(), binBuf.size(), graphName)) {
            PILIVR_QNN_LOGE("QNN extractBinaryMeta failed for %s", assetPath.c_str());
            return;
        }

        htpLib_ = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
        if (!htpLib_) {
            PILIVR_QNN_LOGE("QNN dlopen libQnnHtp.so failed: %s", dlerror());
            return;
        }
        using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
        auto getProviders = (GetProvidersFn)dlsym(htpLib_, "QnnInterface_getProviders");
        if (!getProviders) {
            PILIVR_QNN_LOGE("QNN dlsym QnnInterface_getProviders failed");
            return;
        }
        const QnnInterface_t** providers = nullptr;
        uint32_t numProviders = 0;
        if (getProviders(&providers, &numProviders) != QNN_SUCCESS || numProviders == 0) {
            PILIVR_QNN_LOGE("QNN getProviders failed");
            return;
        }
        api_ = &providers[0]->QNN_INTERFACE_VER_NAME;

        if (api_->logCreate) api_->logCreate(qnnLogCb, QNN_LOG_LEVEL_WARN, &log_);
        if (api_->backendCreate(log_, nullptr, &backend_) != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN backendCreate failed");
            return;
        }
        if (api_->deviceCreate && api_->deviceCreate(log_, nullptr, &device_) != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN deviceCreate failed");
            return;
        }

        enableBurstPerf();

        if (api_->contextCreateFromBinary(backend_, device_, nullptr,
                                          binBuf.data(), (Qnn_ContextBinarySize_t)binBuf.size(),
                                          &context_, nullptr) != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN contextCreateFromBinary failed for %s", assetPath.c_str());
            return;
        }
        if (api_->graphRetrieve(context_, graphName.c_str(), &graph_) != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN graphRetrieve failed for %s", graphName.c_str());
            return;
        }

        const size_t inElems = inMeta_.elemCount();
        const size_t outElems = outMeta_.elemCount();
        if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            inU8_.resize(inElems);
        } else if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            inU16_.resize(inElems);
        } else {
            inF32_.resize(inElems);
        }
        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            outU8_.resize(outElems);
        } else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            outU16_.resize(outElems);
        }

        if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            const float scale = inMeta_.quant.scaleOffsetEncoding.scale;
            const int32_t offset = inMeta_.quant.scaleOffsetEncoding.offset;
            const float invScale = (scale > 0.f) ? (1.f / scale) : 255.f;
            const float bias = -float(offset) + 0.5f;
            if (imageNetNorm_) {
                static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
                static constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};
                for (int c = 0; c < 3; ++c) {
                    for (int v = 0; v < 256; ++v) {
                        const float f = (float(v) * (1.f / 255.f) - kMean[c]) / kStd[c];
                        inU8Lut_[c][v] = (uint8_t)std::clamp(int(std::floor(f * invScale + bias)), 0, 255);
                    }
                }
            } else {
                for (int v = 0; v < 256; ++v) {
                    const uint8_t q = (uint8_t)std::clamp(int((float(v) * (1.f / 255.f)) * invScale + bias), 0, 255);
                    inU8Lut_[0][v] = inU8Lut_[1][v] = inU8Lut_[2][v] = q;
                }
            }
        }
        ok_ = true;
        PILIVR_QNN_LOGI("QNN HTP V69 ready: %dx%d graph=%s in(id=%u,dt=0x%x) out(id=%u,dt=0x%x) (%.2f MB)",
                        w_, h_, graphName.c_str(),
                        inMeta_.id, (unsigned)inMeta_.dataType,
                        outMeta_.id, (unsigned)outMeta_.dataType,
                        binSize / (1024.0 * 1024.0));
    }

    ~QnnDepth() {
        if (perfInfra_ && powerConfigId_ != 0 && perfInfra_->destroyPowerConfigId) {
            perfInfra_->destroyPowerConfigId(powerConfigId_);
        }
        if (api_) {
            if (context_ && api_->contextFree) api_->contextFree(context_, nullptr);
            if (device_ && api_->deviceFree) api_->deviceFree(device_);
            if (backend_ && api_->backendFree) api_->backendFree(backend_);
            if (log_ && api_->logFree) api_->logFree(log_);
        }
        if (htpLib_) dlclose(htpLib_);
    }

    bool ok() const { return ok_; }

    bool infer(const uint8_t* rgba, float* outDepth) {
        if (!ok_) return false;
        const size_t n = size_t(w_) * h_;

        Qnn_Tensor_t inT = QNN_TENSOR_INIT;
        fillTensorDesc(inT, inMeta_);
        if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            uint8_t* dst = inU8_.data();
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* p = rgba + i * 4;
                dst[i * 3 + 0] = inU8Lut_[0][p[0]];
                dst[i * 3 + 1] = inU8Lut_[1][p[1]];
                dst[i * 3 + 2] = inU8Lut_[2][p[2]];
            }
            if (inT.version == QNN_TENSOR_VERSION_2) { inT.v2.clientBuf.data = inU8_.data(); inT.v2.clientBuf.dataSize = (uint32_t)inU8_.size(); }
            else { inT.v1.clientBuf.data = inU8_.data(); inT.v1.clientBuf.dataSize = (uint32_t)inU8_.size(); }
        } else if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            const float scale = inMeta_.quant.scaleOffsetEncoding.scale;
            const int32_t offset = inMeta_.quant.scaleOffsetEncoding.offset;
            const float mul = (scale > 0.f) ? ((1.f / 255.f) / scale) : 257.f;
            const float bias = -float(offset) + 0.5f;
            uint16_t* dst = inU16_.data();
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* p = rgba + i * 4;
                dst[i * 3 + 0] = (uint16_t)std::clamp(int(p[0] * mul + bias), 0, 65535);
                dst[i * 3 + 1] = (uint16_t)std::clamp(int(p[1] * mul + bias), 0, 65535);
                dst[i * 3 + 2] = (uint16_t)std::clamp(int(p[2] * mul + bias), 0, 65535);
            }
            const uint32_t bytes = (uint32_t)(inU16_.size() * sizeof(uint16_t));
            if (inT.version == QNN_TENSOR_VERSION_2) { inT.v2.clientBuf.data = inU16_.data(); inT.v2.clientBuf.dataSize = bytes; }
            else { inT.v1.clientBuf.data = inU16_.data(); inT.v1.clientBuf.dataSize = bytes; }
        } else {
            const float inv = 1.f / 255.f;
            float* dst = inF32_.data();
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* p = rgba + i * 4;
                dst[i * 3 + 0] = p[0] * inv;
                dst[i * 3 + 1] = p[1] * inv;
                dst[i * 3 + 2] = p[2] * inv;
            }
            if (inT.version == QNN_TENSOR_VERSION_2) { inT.v2.clientBuf.data = inF32_.data(); inT.v2.clientBuf.dataSize = (uint32_t)(inF32_.size() * sizeof(float)); }
            else { inT.v1.clientBuf.data = inF32_.data(); inT.v1.clientBuf.dataSize = (uint32_t)(inF32_.size() * sizeof(float)); }
        }

        Qnn_Tensor_t outT = QNN_TENSOR_INIT;
        fillTensorDesc(outT, outMeta_);
        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            if (outT.version == QNN_TENSOR_VERSION_2) { outT.v2.clientBuf.data = outU8_.data(); outT.v2.clientBuf.dataSize = (uint32_t)outU8_.size(); }
            else { outT.v1.clientBuf.data = outU8_.data(); outT.v1.clientBuf.dataSize = (uint32_t)outU8_.size(); }
        } else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            const uint32_t bytes = (uint32_t)(outU16_.size() * sizeof(uint16_t));
            if (outT.version == QNN_TENSOR_VERSION_2) { outT.v2.clientBuf.data = outU16_.data(); outT.v2.clientBuf.dataSize = bytes; }
            else { outT.v1.clientBuf.data = outU16_.data(); outT.v1.clientBuf.dataSize = bytes; }
        } else {
            if (outT.version == QNN_TENSOR_VERSION_2) { outT.v2.clientBuf.data = outDepth; outT.v2.clientBuf.dataSize = (uint32_t)(n * sizeof(float)); }
            else { outT.v1.clientBuf.data = outDepth; outT.v1.clientBuf.dataSize = (uint32_t)(n * sizeof(float)); }
        }

        auto err = api_->graphExecute(graph_, &inT, 1, &outT, 1, nullptr, nullptr);
        if (err != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN graphExecute failed: %lu", (unsigned long)err);
            return false;
        }

        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            const float scale = outMeta_.quant.scaleOffsetEncoding.scale;
            const int32_t offset = outMeta_.quant.scaleOffsetEncoding.offset;
            const uint8_t* src = outU8_.data();
            for (size_t i = 0; i < n; ++i) {
                outDepth[i] = (float(src[i]) + float(offset)) * scale;
            }
        } else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            const float scale = outMeta_.quant.scaleOffsetEncoding.scale;
            const int32_t offset = outMeta_.quant.scaleOffsetEncoding.offset;
            const uint16_t* src = outU16_.data();
            for (size_t i = 0; i < n; ++i) {
                outDepth[i] = (float(src[i]) + float(offset)) * scale;
            }
        }
        return true;
    }

private:
    static void fillTensorDesc(Qnn_Tensor_t& t, TensorMeta& m) {
        t.version = m.version;
        if (m.version == QNN_TENSOR_VERSION_2) {
            t.v2.id = m.id;
            t.v2.name = m.name.c_str();
            t.v2.type = m.type;
            t.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t.v2.dataType = m.dataType;
            t.v2.quantizeParams = m.quant;
            t.v2.rank = (uint32_t)m.dims.size();
            t.v2.dimensions = m.dims.data();
            t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        } else {
            t.v1.id = m.id;
            t.v1.name = m.name.c_str();
            t.v1.type = m.type;
            t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t.v1.dataType = m.dataType;
            t.v1.quantizeParams = m.quant;
            t.v1.rank = (uint32_t)m.dims.size();
            t.v1.dimensions = m.dims.data();
            t.v1.memType = QNN_TENSORMEMTYPE_RAW;
        }
    }

    static TensorMeta readTensorMeta(const Qnn_Tensor_t& t) {
        TensorMeta m;
        m.version = t.version;
        if (t.version == QNN_TENSOR_VERSION_2) {
            m.id = t.v2.id;
            m.name = t.v2.name ? t.v2.name : "";
            m.type = t.v2.type;
            m.dataType = t.v2.dataType;
            m.quant = t.v2.quantizeParams;
            m.dims.assign(t.v2.dimensions, t.v2.dimensions + t.v2.rank);
        } else {
            m.id = t.v1.id;
            m.name = t.v1.name ? t.v1.name : "";
            m.type = t.v1.type;
            m.dataType = t.v1.dataType;
            m.quant = t.v1.quantizeParams;
            m.dims.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
        }
        return m;
    }

    bool extractBinaryMeta(void* binData, size_t binSize, const std::string& graphName) {
        void* sysLib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
        if (!sysLib) {
            PILIVR_QNN_LOGE("QNN dlopen libQnnSystem.so failed: %s", dlerror());
            return false;
        }
        using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
        auto getSys = (GetSysProvidersFn)dlsym(sysLib, "QnnSystemInterface_getProviders");
        if (!getSys) { dlclose(sysLib); return false; }
        const QnnSystemInterface_t** sysProviders = nullptr;
        uint32_t numSys = 0;
        if (getSys(&sysProviders, &numSys) != QNN_SUCCESS || numSys == 0) {
            dlclose(sysLib); return false;
        }
        const auto& sysApi = sysProviders[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
        QnnSystemContext_Handle_t sysCtx = nullptr;
        if (sysApi.systemContextCreate(&sysCtx) != QNN_SUCCESS) {
            dlclose(sysLib); return false;
        }
        const QnnSystemContext_BinaryInfo_t* info = nullptr;
        Qnn_ContextBinarySize_t infoSize = 0;
        auto err = sysApi.systemContextGetBinaryInfo(sysCtx, binData, (Qnn_ContextBinarySize_t)binSize, &info, &infoSize);
        bool found = false;
        if (err == QNN_SUCCESS && info) {
            uint32_t numGraphs = 0;
            QnnSystemContext_GraphInfo_t* graphs = nullptr;
            if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
                numGraphs = info->contextBinaryInfoV1.numGraphs;
                graphs = info->contextBinaryInfoV1.graphs;
            } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
                numGraphs = info->contextBinaryInfoV2.numGraphs;
                graphs = info->contextBinaryInfoV2.graphs;
            } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
                numGraphs = info->contextBinaryInfoV3.numGraphs;
                graphs = info->contextBinaryInfoV3.graphs;
            }
            for (uint32_t i = 0; i < numGraphs; ++i) {
                const auto& g = graphs[i];
                const char* gName = nullptr;
                const Qnn_Tensor_t* ins = nullptr; uint32_t nIn = 0;
                const Qnn_Tensor_t* outs = nullptr; uint32_t nOut = 0;
                if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
                    gName = g.graphInfoV1.graphName;
                    ins = g.graphInfoV1.graphInputs; nIn = g.graphInfoV1.numGraphInputs;
                    outs = g.graphInfoV1.graphOutputs; nOut = g.graphInfoV1.numGraphOutputs;
                } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
                    gName = g.graphInfoV2.graphName;
                    ins = g.graphInfoV2.graphInputs; nIn = g.graphInfoV2.numGraphInputs;
                    outs = g.graphInfoV2.graphOutputs; nOut = g.graphInfoV2.numGraphOutputs;
                } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
                    gName = g.graphInfoV3.graphName;
                    ins = g.graphInfoV3.graphInputs; nIn = g.graphInfoV3.numGraphInputs;
                    outs = g.graphInfoV3.graphOutputs; nOut = g.graphInfoV3.numGraphOutputs;
                }
                if (gName && graphName == gName && nIn >= 1 && nOut >= 1) {
                    inMeta_ = readTensorMeta(ins[0]);
                    outMeta_ = readTensorMeta(outs[0]);
                    found = true;
                    break;
                }
            }
        }
        sysApi.systemContextFree(sysCtx);
        dlclose(sysLib);
        return found;
    }

    void enableBurstPerf() {
        if (!api_ || !api_->deviceGetInfrastructure) return;
        QnnDevice_Infrastructure_t infra = nullptr;
        if (api_->deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return;
        auto* htpInfra = reinterpret_cast<const QnnHtpDevice_Infrastructure_t*>(infra);
        if (htpInfra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
        perfInfra_ = &htpInfra->perfInfra;
        if (!perfInfra_->createPowerConfigId || !perfInfra_->setPowerConfig) return;
        if (perfInfra_->createPowerConfigId(0, 0, &powerConfigId_) != QNN_SUCCESS) return;

        QnnHtpPerfInfrastructure_PowerConfig_t dcvs{};
        dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        dcvs.dcvsV3Config.contextId = powerConfigId_;
        dcvs.dcvsV3Config.setDcvsEnable = 1;
        dcvs.dcvsV3Config.dcvsEnable = 0;
        dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        dcvs.dcvsV3Config.setSleepLatency = 1;
        dcvs.dcvsV3Config.sleepLatency = 40;
        dcvs.dcvsV3Config.setBusParams = 1;
        dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.setCoreParams = 1;
        dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, nullptr};
        if (perfInfra_->setPowerConfig(powerConfigId_, cfgs) == QNN_SUCCESS) {
            PILIVR_QNN_LOGI("QNN HTP V69 burst power config enabled");
        }
    }

    int w_ = 0, h_ = 0;
    bool imageNetNorm_ = false;
    uint8_t inU8Lut_[3][256]{};
    TensorMeta inMeta_, outMeta_;
    std::vector<uint8_t> inU8_, outU8_;
    std::vector<uint16_t> inU16_, outU16_;
    std::vector<float> inF32_;
    void* htpLib_ = nullptr;
    const QNN_INTERFACE_VER_TYPE* api_ = nullptr;
    Qnn_LogHandle_t log_ = nullptr;
    Qnn_BackendHandle_t backend_ = nullptr;
    Qnn_DeviceHandle_t device_ = nullptr;
    Qnn_ContextHandle_t context_ = nullptr;
    Qnn_GraphHandle_t graph_ = nullptr;
    const QnnHtpDevice_PerfInfrastructure_t* perfInfra_ = nullptr;
    uint32_t powerConfigId_ = 0;
    bool ok_ = false;
};

} // namespace pilivr_qnn
