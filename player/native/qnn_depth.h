#pragma once
#include <android/asset_manager.h>
#include <android/log.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include "qnn_rgb.h"
#include <cstdarg>
#include <cstdlib>
#include <cstdint>
#include <mutex>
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
#include "qnn_io_pack.h"
#include "qnn_shared_io.h"
#include "qnn_profile.h"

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
        if (dims.empty()) return 0;
        size_t s = 1;
        for (uint32_t d : dims) {
            size_t next = 0;
            if (__builtin_mul_overflow(s, size_t(d), &next)) return 0;
            s = next;
        }
        return s;
    }
};

class QnnDepth {
public:
    QnnDepth(const QnnDepth&) = delete;
    QnnDepth& operator=(const QnnDepth&) = delete;
    QnnDepth(QnnDepth&&) = delete;
    QnnDepth& operator=(QnnDepth&&) = delete;

    QnnDepth(AAssetManager* assets, int width, int height,
             const std::string& assetPath, const std::string& graphName,
             bool imageNetNorm = false, bool fusedRgb = false)
        : w_(width), h_(height), imageNetNorm_(imageNetNorm) {
        if (!assets || w_ <= 0 || h_ <= 0) {
            PILIVR_QNN_LOGE("QNN invalid ctor args assets=%p size=%dx%d", (void*)assets, w_, h_);
            return;
        }
        initAdspLibraryPath();

        AAsset* asset = AAssetManager_open(assets, assetPath.c_str(), AASSET_MODE_BUFFER);
        if (!asset) {
            PILIVR_QNN_LOGE("QNN asset missing: %s", assetPath.c_str());
            return;
        }
        const off64_t binLen = AAsset_getLength64(asset);
        if (binLen <= 0 || binLen > (off64_t(512) * 1024 * 1024)) {
            AAsset_close(asset);
            PILIVR_QNN_LOGE("QNN asset invalid size: %s", assetPath.c_str());
            return;
        }
        const size_t binSize = static_cast<size_t>(binLen);
        std::vector<uint8_t> binBuf(binSize);
        size_t total = 0;
        while (total < binSize) {
            const size_t chunk = std::min(binSize - total, size_t(16 * 1024 * 1024));
            const int r = AAsset_read(asset, binBuf.data() + total, chunk);
            if (r <= 0) {
                AAsset_close(asset);
                PILIVR_QNN_LOGE("QNN asset read failed: %s", assetPath.c_str());
                return;
            }
            total += static_cast<size_t>(r);
        }
        AAsset_close(asset);

        if (!extractBinaryMeta(binBuf.data(), binBuf.size(), graphName)) {
            PILIVR_QNN_LOGE("QNN extractBinaryMeta failed for %s", assetPath.c_str());
            return;
        }

        if (fusedRgb) {
            layout_ = rgbLayout(inMeta_.dims, w_, h_);
            const auto& q = inMeta_.quant;
            const bool identity = inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8 &&
                q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
                isRawByteU8Quant(false, true, q.scaleOffsetEncoding.scale, q.scaleOffsetEncoding.offset);
            const uint32_t w = w_, h = h_;
            if (layout_ == RgbLayout::Invalid || imageNetNorm_ ||
                (inMeta_.dataType != QNN_DATATYPE_UINT_8 && !identity) ||
                inMeta_.name != "image_rgb_u8" || outMeta_.name != "depth_map" ||
                outMeta_.dataType != QNN_DATATYPE_FLOAT_32 ||
                (outMeta_.dims != std::vector<uint32_t>{1,h,w,1} &&
                 outMeta_.dims != std::vector<uint32_t>{1,1,h,w})) {
                PILIVR_QNN_LOGE("Invalid fused RGB/depth tensor contract: %s", graphName.c_str());
                return;
            }
            PILIVR_QNN_LOGI("DA2 input RGB uint8 %s", layout_ == RgbLayout::NHWC ? "NHWC" : "NCHW");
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
        if (getProviders(&providers, &numProviders) != QNN_SUCCESS || !providers || numProviders == 0 || !providers[0]) {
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

        if (!enableBurstPerf()) PILIVR_QNN_LOGI("QNN burst request unavailable, using device policy");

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
        if (!validateIoElemCounts(w_, h_, inElems, outElems)) {
            PILIVR_QNN_LOGE("QNN tensor shape mismatch for %s: expected %dx%d (in=%zu out=%zu), got in=%zu out=%zu",
                            graphName.c_str(), w_, h_, size_t(w_) * h_ * 3, size_t(w_) * h_, inElems, outElems);
            return;
        }

        const bool isUint8 = (inMeta_.dataType == QNN_DATATYPE_UINT_8);
        const bool isUfixed8 = (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8);
        const bool hasScaleOffset = (inMeta_.quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
        if ((isUfixed8 || inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) && !hasScaleOffset) {
            PILIVR_QNN_LOGE("QNN missing SCALE_OFFSET quantization encoding for %s (enc=%u)",
                            graphName.c_str(), (unsigned)inMeta_.quant.quantizationEncoding);
            return;
        }
        const float inScale = hasScaleOffset ? inMeta_.quant.scaleOffsetEncoding.scale : 1.0f;
        const int32_t inOffset = hasScaleOffset ? inMeta_.quant.scaleOffsetEncoding.offset : 0;
        if (hasScaleOffset && (!std::isfinite(inScale) || inScale <= 0.0f)) {
            PILIVR_QNN_LOGE("QNN invalid input quant scale=%.6f for %s", inScale, graphName.c_str());
            return;
        }
        if (isRawByteU8Quant(isUint8, isUfixed8, inScale, inOffset)) {
            inPackMode_ = InputPackMode::RawByteU8;
        } else if (isUfixed8) {
            inPackMode_ = InputPackMode::QuantizedU8;
            inU8_.resize(inElems);
            buildU8InputLut(inU8Lut_, /*rawByte=*/false, imageNetNorm_, inScale, inOffset);
        } else if (inMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            inPackMode_ = InputPackMode::QuantizedU16;
            inU16_.resize(inElems);
            buildU16InputLut(inU16Lut_, imageNetNorm_, inScale, inOffset);
        } else if (inMeta_.dataType == QNN_DATATYPE_FLOAT_32) {
            inPackMode_ = InputPackMode::Float32;
            inF32_.resize(inElems);
            buildF32InputLut(inF32Lut_, imageNetNorm_);
        } else {
            PILIVR_QNN_LOGE("QNN unsupported input dataType=0x%x for %s", (unsigned)inMeta_.dataType, graphName.c_str());
            return;
        }

        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8 || outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            if (outMeta_.quant.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ||
                !std::isfinite(outMeta_.quant.scaleOffsetEncoding.scale) ||
                outMeta_.quant.scaleOffsetEncoding.scale <= 0.0f) {
                const bool outHasSO = (outMeta_.quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
                PILIVR_QNN_LOGE("QNN invalid output SCALE_OFFSET quant for %s (enc=%u,scale=%.6f)",
                                graphName.c_str(), (unsigned)outMeta_.quant.quantizationEncoding,
                                outHasSO ? outMeta_.quant.scaleOffsetEncoding.scale : 0.0f);
                return;
            }
        }
        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            outU8_.resize(outElems);
        } else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            outU16_.resize(outElems);
        } else if (outMeta_.dataType != QNN_DATATYPE_FLOAT_32) {
            PILIVR_QNN_LOGE("QNN unsupported output dataType=0x%x for %s", (unsigned)outMeta_.dataType, graphName.c_str());
            return;
        }

#if !defined(PILI_QNN_RAW_ONLY)
        if (fusedRgb) {
            Qnn_Tensor_t input = QNN_TENSOR_INIT, output = QNN_TENSOR_INIT;
            fillTensorDesc(input, inMeta_);
            fillTensorDesc(output, outMeta_);
            if (!shared_.open(*api_, context_, input, output, outElems))
                PILIVR_QNN_LOGI("QNN rpcmem unavailable, using RAW");
        }
#endif
        if (!shared_.active()) prepareRawBuffers();
        ok_ = true;
        PILIVR_QNN_LOGI("QNN HTP V69 ready: %dx%d graph=%s in(id=%u,dt=0x%x,scale=%.5f,off=%d,raw=%d) out(id=%u,dt=0x%x) (%.2f MB)",
                        w_, h_, graphName.c_str(),
                        inMeta_.id, (unsigned)inMeta_.dataType, inScale, inOffset,
                        inPackMode_ == InputPackMode::RawByteU8 ? 1 : 0,
                        outMeta_.id, (unsigned)outMeta_.dataType,
                        binSize / (1024.0 * 1024.0));
    }

    ~QnnDepth() {
        profile_.close();
        shared_.reset();
        if (perfInfra_ && hasPowerConfig_ && perfInfra_->destroyPowerConfigId) {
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

    static void initAdspLibraryPath() {
        static std::once_flag once;
        std::call_once(once, []() {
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
        });
    }

    bool setPowerMode(bool highPerf) {
        if (highPerf == highPerfActive_) return true;
        if (!perfInfra_ || !hasPowerConfig_ || !perfInfra_->setPowerConfig) return false;

        QnnHtpPerfInfrastructure_PowerConfig_t dcvs{};
        dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        auto& c = dcvs.dcvsV3Config;
        c.contextId = powerConfigId_;
        c.setDcvsEnable = 1;
        c.dcvsEnable = highPerf ? 0 : 1;
        c.powerMode = highPerf ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE
                               : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
        c.setSleepLatency = 1;
        c.sleepLatency = highPerf ? 40 : 2000;
        c.setBusParams = 1;
        c.busVoltageCornerMin = highPerf ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
        c.busVoltageCornerTarget = highPerf ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_SVS;
        c.busVoltageCornerMax = highPerf ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_NOM;
        c.setCoreParams = 1;
        c.coreVoltageCornerMin = c.busVoltageCornerMin;
        c.coreVoltageCornerTarget = c.busVoltageCornerTarget;
        c.coreVoltageCornerMax = c.busVoltageCornerMax;

        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, nullptr};
        if (perfInfra_->setPowerConfig(powerConfigId_, cfgs) != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN HTP setPowerConfig failed for highPerf=%d", int(highPerf));
            return false;
        }
        highPerfActive_ = highPerf;
        PILIVR_QNN_LOGI("QNN HTP power mode -> %s", highPerf ? "highPerf" : "powerSaver");
        return true;
    }

    bool isHighPerf() const { return highPerfActive_; }

    bool ok() const { return ok_; }
    double executeMs() const { return executeMs_; }
    double callMs() const { return callMs_; }

    const HtpSample& htpSample() const { return profile_.latest; }
    bool sharedIo() const { return shared_.active(); }

    // Borrowed until the next call. Zip normalizes synchronously on this thread.
    const float* infer(const uint8_t* rgba, bool inspect) {
        executeMs_=callMs_=-1.;
        if (!ok_ || !rgba) return nullptr;
        const size_t n = size_t(w_) * h_;

        using Timer = std::chrono::steady_clock;
#if PILI_TEST
        inspect = true;
#endif
        auto sample = profile_.begin(*api_, backend_, inspect);
        const auto start = Timer::now();
        Qnn_Tensor_t inT = QNN_TENSOR_INIT;
        fillTensorDesc(inT, inMeta_);
        Qnn_Tensor_t outT = QNN_TENSOR_INIT;
        fillTensorDesc(outT, outMeta_);
        if (shared_.active()) {
            packRgb(rgba, shared_.input(), n, layout_);
            shared_.bind(inT, outT);
        } else {
            packRaw(rgba, n, inT, outT);
        }

        const auto packed = Timer::now();
        auto executionStart = packed;
        auto err = api_->graphExecute(graph_, &inT, 1, &outT, 1, sample, nullptr);
        if (err != QNN_SUCCESS && sample) {
            // Diagnostics must not force a switch away from shared I/O.
            PILIVR_QNN_LOGI("QNN sampled execute failed (%lu), retrying without profiling", (unsigned long)err);
            sample=nullptr;
            executionStart = Timer::now();
            err = api_->graphExecute(graph_, &inT, 1, &outT, 1, nullptr, nullptr);
            if (err == QNN_SUCCESS || !shared_.active()) profile_.close();
        }
        if (err != QNN_SUCCESS && shared_.active()) {
            // Some drivers register the buffers but reject MEMHANDLE at execute.
            // Same frame, same context. Don't repeatedly try the unsupported path.
            PILIVR_QNN_LOGI("QNN shared execute failed (%lu), retrying RAW", (unsigned long)err);
            shared_.reset();
            prepareRawBuffers();
            fillTensorDesc(inT, inMeta_);
            fillTensorDesc(outT, outMeta_);
            packRaw(rgba, n, inT, outT);
            executionStart = Timer::now();
            err = api_->graphExecute(graph_, &inT, 1, &outT, 1, nullptr, nullptr);
        }
        const auto end = Timer::now();
        using Ms = std::chrono::duration<double, std::milli>;
        if (err != QNN_SUCCESS) {
            PILIVR_QNN_LOGE("QNN graphExecute failed: %lu", (unsigned long)err);
            return nullptr;
        }
        // Wall time for the successful call only. totalMs also includes retries
        // and sampled profile reads, which should not be attributed to the NPU.
        executeMs_=Ms(end-executionStart).count();
        if (sample && !profile_.collect()) profile_.close();
        callMs_=Ms(Timer::now()-start).count();
#if PILI_TEST
        PILIVR_QNN_LOGI("QNN_TIMING width=%d packMs=%.4f executeMs=%.4f totalMs=%.4f shared=%d",
                        w_, Ms(packed-start).count(), executeMs_, callMs_, int(sharedIo()));
        if (sample) {
            const auto& s=profile_.latest;
            PILIVR_QNN_LOGI("HTP_PROFILE width=%d accelMs=%.4f npuMs=%.4f waitMs=%.4f hostRpcMs=%.4f dspRpcMs=%.4f vtcmMs=%.4f powerMs=%.4f",
                            w_, s.accelMs, s.npuMs, s.waitMs(), s.hostRpcMs, s.dspRpcMs, s.vtcmMs, s.powerMs);
        }
#endif

        if (shared_.active()) return shared_.output();
        float* outDepth = outF32_.data();
        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) {
            if (outMeta_.quant.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) return nullptr;
            dequantizeU8(outU8_.data(), outDepth, n,
                         outMeta_.quant.scaleOffsetEncoding.scale,
                         outMeta_.quant.scaleOffsetEncoding.offset);
        } else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) {
            if (outMeta_.quant.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) return nullptr;
            dequantizeU16(outU16_.data(), outDepth, n,
                          outMeta_.quant.scaleOffsetEncoding.scale,
                          outMeta_.quant.scaleOffsetEncoding.offset);
        }
        return outDepth;
    }

private:
    void prepareRawBuffers() {
        if (inPackMode_ == InputPackMode::RawByteU8) inU8_.resize(inMeta_.elemCount());
        outF32_.resize(outMeta_.elemCount());
    }

    template<typename T>
    static void bindRaw(Qnn_Tensor_t& tensor, std::vector<T>& storage) {
        auto& buf = tensor.version == QNN_TENSOR_VERSION_2 ? tensor.v2.clientBuf : tensor.v1.clientBuf;
        buf.data = storage.data();
        buf.dataSize = uint32_t(storage.size()*sizeof(T));
    }

    void packRaw(const uint8_t* rgba, size_t n, Qnn_Tensor_t& inT, Qnn_Tensor_t& outT) {
        if (inPackMode_ == InputPackMode::RawByteU8) {
            if (layout_ != RgbLayout::Invalid)
                packRgb(rgba, inU8_.data(), n, layout_);
            else
                packRgbaToRawRgbU8(rgba, inU8_.data(), n);
            bindRaw(inT, inU8_);
        } else if (inPackMode_ == InputPackMode::QuantizedU8) {
            packRgbaWithU8Lut(rgba, inU8_.data(), n, inU8Lut_);
            bindRaw(inT, inU8_);
        } else if (inPackMode_ == InputPackMode::QuantizedU16) {
            packRgbaWithU16Lut(rgba, inU16_.data(), n, inU16Lut_);
            bindRaw(inT, inU16_);
        } else {
            packRgbaWithF32Lut(rgba, inF32_.data(), n, inF32Lut_);
            bindRaw(inT, inF32_);
        }
        if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_8) bindRaw(outT, outU8_);
        else if (outMeta_.dataType == QNN_DATATYPE_UFIXED_POINT_16) bindRaw(outT, outU16_);
        else bindRaw(outT, outF32_);
    }

    static void fillTensorDesc(Qnn_Tensor_t& t, TensorMeta& m) {
        t.version = m.version;
        if (m.version == QNN_TENSOR_VERSION_2) {
            t.v2 = QNN_TENSOR_V2_INIT;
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
            t.v1 = QNN_TENSOR_V1_INIT;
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
            if (t.v2.dimensions && t.v2.rank > 0 && t.v2.rank <= 8)
                m.dims.assign(t.v2.dimensions, t.v2.dimensions + t.v2.rank);
        } else if (t.version == QNN_TENSOR_VERSION_1) {
            m.id = t.v1.id;
            m.name = t.v1.name ? t.v1.name : "";
            m.type = t.v1.type;
            m.dataType = t.v1.dataType;
            m.quant = t.v1.quantizeParams;
            if (t.v1.dimensions && t.v1.rank > 0 && t.v1.rank <= 8)
                m.dims.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
        } else {
            PILIVR_QNN_LOGE("QNN unsupported tensor version=%u", (unsigned)t.version);
        }
        return m;
    }

    bool extractBinaryMeta(void* binData, size_t binSize, const std::string& graphName) {
        if (!binData || binSize == 0) return false;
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
        if (getSys(&sysProviders, &numSys) != QNN_SUCCESS || !sysProviders || numSys == 0 || !sysProviders[0]) {
            dlclose(sysLib); return false;
        }
        const auto& sysApi = sysProviders[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
        if (!sysApi.systemContextCreate || !sysApi.systemContextGetBinaryInfo || !sysApi.systemContextFree) {
            dlclose(sysLib); return false;
        }
        QnnSystemContext_Handle_t sysCtx = nullptr;
        if (sysApi.systemContextCreate(&sysCtx) != QNN_SUCCESS || !sysCtx) {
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
                if (!graphs) break;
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
                if (gName && graphName == gName && nIn == 1 && nOut == 1 && ins && outs) {
                    TensorMeta inM = readTensorMeta(ins[0]);
                    TensorMeta outM = readTensorMeta(outs[0]);
                    auto validType = [](Qnn_TensorType_t t) {
                        return t == QNN_TENSOR_TYPE_APP_WRITE || t == QNN_TENSOR_TYPE_APP_READ ||
                               t == QNN_TENSOR_TYPE_UNDEFINED;
                    };
                    if (!inM.dims.empty() && !outM.dims.empty() &&
                        validType(inM.type) && validType(outM.type)) {
                        inMeta_ = std::move(inM);
                        outMeta_ = std::move(outM);
                        found = true;
                        break;
                    }
                }
            }
        }
        sysApi.systemContextFree(sysCtx);
        dlclose(sysLib);
        return found;
    }

    bool enableBurstPerf() {
        if (perfInfra_ && hasPowerConfig_) return setPowerMode(true);
        if (!api_ || !api_->deviceGetInfrastructure) return false;
        QnnDevice_Infrastructure_t infra = nullptr;
        if (api_->deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return false;
        auto* htpInfra = reinterpret_cast<const QnnHtpDevice_Infrastructure_t*>(infra);
        if (htpInfra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return false;
        perfInfra_ = &htpInfra->perfInfra;
        if (!perfInfra_->createPowerConfigId || !perfInfra_->setPowerConfig) {
            perfInfra_ = nullptr;
            return false;
        }
        if (perfInfra_->createPowerConfigId(0, 0, &powerConfigId_) != QNN_SUCCESS) return false;
        hasPowerConfig_ = true;
        return setPowerMode(true);
    }

    double executeMs_=-1.,callMs_=-1.;
    int w_ = 0, h_ = 0;
    bool imageNetNorm_ = false;
    RgbLayout layout_ = RgbLayout::Invalid;
    InputPackMode inPackMode_ = InputPackMode::Unsupported;
    uint8_t inU8Lut_[3][256]{};
    uint16_t inU16Lut_[3][256]{};
    float inF32Lut_[3][256]{};
    TensorMeta inMeta_, outMeta_;
    std::vector<uint8_t> inU8_, outU8_;
    std::vector<uint16_t> inU16_, outU16_;
    std::vector<float> inF32_, outF32_;
    SharedIo shared_;
    HtpProfile profile_;
    void* htpLib_ = nullptr;
    const QNN_INTERFACE_VER_TYPE* api_ = nullptr;
    Qnn_LogHandle_t log_ = nullptr;
    Qnn_BackendHandle_t backend_ = nullptr;
    Qnn_DeviceHandle_t device_ = nullptr;
    Qnn_ContextHandle_t context_ = nullptr;
    Qnn_GraphHandle_t graph_ = nullptr;
    const QnnHtpDevice_PerfInfrastructure_t* perfInfra_ = nullptr;
    uint32_t powerConfigId_ = 0;
    bool hasPowerConfig_ = false;
    bool highPerfActive_ = false;
    bool ok_ = false;
};

} // namespace pilivr_qnn
